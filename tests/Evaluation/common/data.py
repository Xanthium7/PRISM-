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
