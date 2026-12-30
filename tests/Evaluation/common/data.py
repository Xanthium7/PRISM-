"""The two public datasets, in one common form.

BEAM (CC BY-SA 4.0):   .prism/datasets/beam/500K.parquet and 100K.parquet
LongMemEval-S (MIT):   .prism/datasets/longmemeval_s_cleaned.json
"""
from __future__ import annotations

import ast
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ROOT / ".prism" / "datasets"
_TAG = re.compile(r"\s*->->\s*[\d,\sN/A]*$")   # BEAM ends user messages with its own numbering


@dataclass(frozen=True)
class Turn:
    id: int                    # position in the chat, counted from 0
    role: str
    content: str

    @property
    def tokens(self) -> int:   # the same estimate PRISM uses
        return max(1, len(self.content) // 4)


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    text: str
    evidence: tuple[int, ...]  # ids of the messages that hold the answer
    answer: str
    raw: dict


@dataclass(frozen=True)
class Chat:
    id: str
    turns: list[Turn]
    questions: list[Question]
    title: str

    @property
    def tokens(self) -> int:
        return sum(t.tokens for t in self.turns)


def _numbers(x: Any) -> Iterator[int]:
    """Every whole number in a nested label. BEAM groups the ids differently per question type."""
    if isinstance(x, int) and not isinstance(x, bool):
        yield x
    elif isinstance(x, (dict, list, tuple)):
        for v in (x.values() if isinstance(x, dict) else x):
            yield from _numbers(v)


def beam(split: str = "500K") -> list[Chat]:
    import pyarrow.parquet as pq

    chats = []
    table = pq.read_table(DATASETS / "beam" / f"{split}.parquet",
                          columns=["conversation_id", "conversation_seed", "chat", "probing_questions"])
    for row in table.to_pylist():
        messages = [m for session in row["chat"] for m in session]
        place = {m["id"]: i for i, m in enumerate(messages)}
        if len(place) != len(messages):
            raise ValueError(f"BEAM {split} chat {row['conversation_id']}: message ids are not unique")
        turns = [Turn(i, m["role"], _TAG.sub("", m["content"])) for i, m in enumerate(messages)]
        cid = f"beam{split}-{row['conversation_id']}"
        questions = []
        for kind, items in ast.literal_eval(row["probing_questions"]).items():
            for n, q in enumerate(items):
                ids = sorted({place[i] for i in _numbers(q.get("source_chat_ids"))})
                answer = q.get("answer") or q.get("ideal_answer") or q.get("ideal_response") or q.get("expected_compliance") or ""
                questions.append(Question(f"{cid}-{kind}-{n}", kind, q["question"], tuple(ids), str(answer), q))
        chats.append(Chat(cid, turns, questions, row["conversation_seed"]["title"]))
    return chats


def longmemeval(n: int = 60, seed: int = 0, skip: int = 0) -> list[Chat]:
    """n questions, the same number from each type. Each has its own chat. skip=n gives other questions."""
    rows = json.loads((DATASETS / "longmemeval_s_cleaned.json").read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for r in rows:
        if not r["question_id"].endswith("_abs"):
            groups[r["question_type"]].append(r)
    each = n // len(groups)
    start = skip // len(groups)
    chats = []
    for kind in sorted(groups):
        random.Random(seed).shuffle(groups[kind])
        for r in groups[kind][start:start + each]:
            messages = [m for s in r["haystack_sessions"] for m in s]
            turns = [Turn(i, m["role"], m["content"]) for i, m in enumerate(messages)]
            ids = tuple(i for i, m in enumerate(messages) if m.get("has_answer"))
            q = Question(r["question_id"], kind, r["question"], ids, str(r["answer"]), {})
            chats.append(Chat(f"lme-{r['question_id']}", turns, [q], r["question"][:80]))
    return chats


REALMEM_DEV = ("Kenta_Tanaka", "Lin_Wanyu")        # the two shortest; the other eight are for the final test


def realmem(names: tuple[str, ...] | None = None) -> list[tuple[Chat, list[str]]]:
    """RealMem: (chat, project of every message). Question ids end in the message id at which they are asked.

    Evidence: RealMem links each question to remembered facts, and each fact to the message it was taken
    from. Only messages before the question count.
    """
    out = []
    for path in sorted((DATASETS / "realmem").glob("*.json")):
        if names is not None and path.stem not in names:
            continue
        sessions = json.loads(path.read_text(encoding="utf-8"))["dialogues"]
        turns, projects, source, asked = [], [], {}, []
        for s in sessions:
            first, messages = len(turns), s["dialogue_turns"]
            for j, m in enumerate(messages):
                if m.get("is_query"):
                    asked.append((len(turns), m, messages[j + 1]))
                turns.append(Turn(len(turns), "user" if m["speaker"] == "User" else "assistant", m["content"]))
                projects.append(s["session_identifier"].split(":")[0])
            for fact in s["extracted_memory"]:
                source[s["session_uuid"], str(fact["content"])] = first + _source(fact, messages)
        questions = []
        for at, m, reply in asked:
            ids = {source[f["session_uuid"], str(f["content"])] for f in reply["memory_used"]}
            ids = tuple(sorted(i for i in ids if i < at))
            if ids:
                questions.append(Question(f"realmem-{path.stem}-{at}", m["category_name"], m["content"], ids, "", {"at": at}))
        out.append((Chat(f"realmem-{path.stem}", turns, questions, path.stem), projects))
    return out


_COMMON = set("user assistant that this with from have will their they your about would like wants plan".split())


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{4,}", text.lower())} - _COMMON


def realmem_facts(name: str) -> dict[int, tuple[int, ...] | None]:
    """For each question (by the message id at which it is asked), the messages that really hold its facts.

    RealMem often marks the first message of a session instead of the one with the fact. A mark is kept
    if that message has at least half of the fact's words. Otherwise the message of the same session with
    the most of them is taken, if it has half. If a fact has no such message, the question is None.
    """
    sessions = json.loads((DATASETS / "realmem" / f"{name}.json").read_text(encoding="utf-8"))["dialogues"]
    source, out, first = {}, {}, 0
    for s in sessions:
        for fact in s["extracted_memory"]:
            source[s["session_uuid"], str(fact["content"])] = fact, s["dialogue_turns"], first
        first += len(s["dialogue_turns"])
    first = 0
    for s in sessions:
        for j, m in enumerate(s["dialogue_turns"]):
            if not m.get("is_query"):
                continue
            at, found, usable = first + j, set(), True
            for f in s["dialogue_turns"][j + 1]["memory_used"]:
                fact, messages, start = source[f["session_uuid"], str(f["content"])]
                marked, words = _source(fact, messages), _words(str(f["content"]))
                if start + marked >= at:
                    continue
                share = [len(words & _words(x["content"])) / max(1, len(words)) if start + k < at else -1.0
                         for k, x in enumerate(messages)]
                best = marked if share[marked] >= 0.5 else share.index(max(share))
                usable &= share[best] >= 0.5
                found.add(start + best)
            out[at] = tuple(sorted(found)) if usable and found else None
        first += len(s["dialogue_turns"])
    return out


def stretch(chat: Chat, start: int, end: int, facts: dict[int, tuple[int, ...] | None]) -> Chat:
    """Messages start to end as a chat of its own, numbered from 0. Only questions whose marked messages lie
    inside are kept. raw["facts"] holds the corrected places, or None if they are unknown or outside."""
    turns = [Turn(t.id - start, t.role, t.content) for t in chat.turns[start:end]]
    questions = []
    for q in chat.questions:
        at = q.raw["at"]
        if start <= at < end and min(q.evidence) >= start:
            f = facts.get(at)
            raw = {"at": at - start, "facts": tuple(i - start for i in f) if f and min(f) >= start else None}
            questions.append(Question(q.id, q.type, q.text, tuple(i - start for i in q.evidence), q.answer, raw))
    return Chat(f"{chat.id}-{start}-{end}", turns, questions, chat.title)


def _source(fact: dict, messages: list[dict]) -> int:
    """Position of the message a fact was taken from. source_turn usually counts from 1, sometimes from 0,
    so the saved copy of the message's beginning decides."""
    start = (fact.get("source_content_snapshot") or "").rstrip(".…")[:60]
    n = fact.get("source_turn")
    near = [n - 1, n] if isinstance(n, int) else []
    for i in near + list(range(len(messages))):
        if start and 0 <= i < len(messages) and messages[i]["content"].startswith(start):
            return i
    return min(max((n or 1) - 1, 0), len(messages) - 1)
