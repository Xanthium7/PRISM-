"""The methods being compared. Each one is given the whole chat, then says which messages are in
the context when a question is asked.

    NormalWindow   keeps the newest messages and drops the oldest when full
    Prism          PRISM's own ContextManager, unchanged, with the settings of chat.py
    PlainSearch    the best-matching exchanges until the space is full (RAG)
"""
from __future__ import annotations

import copy
import subprocess
import sys
import time
import types
from typing import Any

import numpy as np

from prism import (L1, L1FullError, L2, L3, ContextManager, PageBlock, PageTable, SearchRouter,
                   SearchSegmenter, TopicIndex, TopicTable)
from prism.models import Message, estimate_tokens
from prism.storage.l3 import _chunk_page
from tests.keywords import KeywordCardWriter

from .data import ROOT, Chat, Question


BEFORE_CHANGE_1 = "8ec40bd"        # last commit in which old pages could use only 35% of L1


def old_manager() -> type:
    """ContextManager as it was before change 1, read from git, so that both versions can be compared."""
    name = "prism._before_change_1"
    if name not in sys.modules:
        code = subprocess.run(["git", "show", f"{BEFORE_CHANGE_1}:prism/context_manager.py"], cwd=ROOT,
                              capture_output=True, check=True).stdout.decode("utf-8")
        module = types.ModuleType(name)
        module.__package__ = "prism"
        sys.modules[name] = module
        exec(compile(code, name, "exec"), module.__dict__)
    return sys.modules[name].ContextManager


def _end(chat: Chat, q: Question) -> int:
    """Questions of RealMem are asked during the chat ("at"), those of the other datasets after it."""
    return q.raw.get("at", len(chat.turns))


class NormalWindow:
    def __init__(self, chat: Chat, size: int):
        self.chat, self.size = chat, size

    def ask(self, q: Question) -> dict:
        room = self.size - estimate_tokens(q.text)
        kept, used = [], 0
        for t in reversed(self.chat.turns[:_end(self.chat, q)]):
            if used + t.tokens > room:
                break
            kept.append(t.id)
            used += t.tokens
        return {"ids": sorted(kept), "tokens": used}


class MemoryL3(L3):
    """L3 with its embeddings kept in memory. The real one reads all of them back from Chroma after
    every closed page, which is slow in a long chat. Cutting and scoring are L3's own code."""

    def __init__(self, embedder: Any, **settings: Any):
        super().__init__(embedder=embedder, **settings)
        self._seqs, self._vecs, self._n = np.zeros(1024, dtype=int), np.zeros((1024, 768)), 0

    def add(self, page: PageBlock) -> None:
        if page.is_open:
            raise ValueError(f"page {page.seq} is open and cannot be indexed")
        chunks = _chunk_page(page, self.chunk_size, self.chunk_overlap)
        if not chunks:
            return
        end = self._n + len(chunks)
        while end > len(self._seqs):
            self._seqs, self._vecs = np.concatenate([self._seqs] * 2), np.concatenate([self._vecs] * 2)
        self._vecs[self._n:end] = self._unit(np.asarray(self._embed(chunks), dtype=float))
        self._seqs[self._n:end] = page.seq
        self.cut(end)

    def cut(self, n: int) -> None:
        """Keep only the first n chunks."""
        self._n = n
        self._index = (self._seqs[:n], self._vecs[:n]) if n else None


class Prism:
    """Replays a chat through ContextManager and remembers which page and place every message went to."""

    # what a question changes, and what is therefore put back afterwards
    _STATE = ("l1", "l2", "topics", "page_table", "_tail", "_next_seq", "_open_seq", "_last_scores", "_last_needed",
              "_last_hits", "_top_pages", "_last_real_message", "_moved_this_turn", "events")

    def __init__(self, chat: Chat, size: int, embedder: Any, l3: L3 | None = None,
                 manager: type = ContextManager, writer: Any = None,
                 decider: Any = None, **settings: Any):
        self.chat, self.size = chat, size
        self.index = None if decider else TopicIndex(embedder)
        self.l3 = l3 or MemoryL3(embedder)
        # as in chat.py for Gemma; a decider gives probabilities, so half is its natural limit
        settings = {"needed_threshold": 0.5 if decider else 0.25, "min_score": 0.3, **settings}
        self.m = manager(l1=L1(size), l2=L2(), topics=TopicTable(), page_table=PageTable(),
                         segmenter=decider or SearchSegmenter(self.index), router=decider or SearchRouter(self.index),
                         card_writer=writer or KeywordCardWriter(), l3=self.l3, topic_index=self.index, **settings)
        self.during = {q.raw["at"]: q for q in chat.questions if "at" in q.raw}
        self.answers: dict[str, dict] = {}               # contexts of the questions asked during the chat
        self.place: dict[tuple[int, int], int] = {}      # (page, position in page) -> message id
        self.refused: list[int] = []
        self.actions = {"new": 0, "return": 0}
        self.seconds = 0.0

    def replay(self) -> "Prism":
        start, computing = time.perf_counter(), self._embedding_time()
        skip_reply = False
        for t in self.chat.turns:
            try:
                if t.role == "user":
                    skip_reply = False
                    self.m.prepare_context(t.content)
                    if t.id in self.during:
                        q = self.during[t.id]
                        self.answers[q.id] = self._context(q)
                elif skip_reply:                       # its question was refused, so there was no reply
                    self.refused.append(t.id)
                    continue
                else:
                    self.m.record_reply(t.content, t.role)
            except L1FullError:
                self.refused.append(t.id)
                skip_reply = skip_reply or t.role == "user"
                continue
            self.place[self.m.open_seq, len(self.m.l1.get(self.m.open_seq).data) - 1] = t.id
            for e in self.m.drain_events():
                self.actions["new"] += e.startswith("new topic")
                self.actions["return"] += e.startswith("return to topic")
        self.seconds = time.perf_counter() - start - (self._embedding_time() - computing)
        self.page_of = {mid: seq for (seq, _), mid in self.place.items()}
        self.check()
        return self

    def _embedding_time(self) -> float:
        return getattr(self.l3.embedder, "seconds", 0.0)

    def ask(self, q: Question) -> dict:
        """The context for one question asked after the chat. The chat is put back as it was, so questions don't affect each other."""
        m = self.m
        before = {name: getattr(m, name) for name in self._STATE}
        known, chunks = dict(self.index._known) if self.index is not None else None, self.l3._n if isinstance(self.l3, MemoryL3) else None
        for name, value in before.items():
            setattr(m, name, copy.deepcopy(value))
        m.events = []
        try:
            m.prepare_context(q.text)
            return self._context(q)
        finally:
            for name, value in before.items():
                setattr(m, name, value)
            if self.index is not None:
                self.index._known = known
            if chunks is not None:
                self.l3.cut(chunks)

    def _context(self, q: Question) -> dict:
        m = self.m
        ids = sorted(self.place[p.seq, i] for p in m.l1.pages() for i in range(len(p.data)) if (p.seq, i) in self.place)
        assert m.l1.used_tokens <= m.l1.max_tokens
        return {"ids": ids, "tokens": m.l1.used_tokens - estimate_tokens(q.text), "searched": sorted(m._last_hits),
                "top_topic_pages": len(m._top_pages), "why": self._why(q, set(ids))}

    def topics(self) -> list[int]:
        """PRISM's topic number for every message, 0 if it was refused."""
        of = {s: t.id for t in self.m.topics.all() for s in t.page_seqs}
        return [of[self.page_of[t.id]] if t.id in self.page_of else 0 for t in self.chat.turns]

    def _why(self, q: Question, ids: set[int]) -> dict[int, str]:
        """For every missing evidence message, the step that lost it."""
        page_of = {mid: seq for (seq, _), mid in self.place.items()}
        out, no_room = {}, {int(e.split()[4]) for e in self.m.events if e.startswith("no room for page")}
        scores = self.l3._page_scores(q.text)
        order = sorted(scores, key=lambda s: (-scores[s], -s))
        for i in q.evidence:
            if i in ids:
                continue
            seq = page_of.get(i)
            if seq is None:
                out[i] = "refused: larger than L1"
            elif seq in no_room:
                out[i] = "no room"
            elif scores.get(seq, -1.0) < self.m.min_score:
                out[i] = "search score below the limit"
            elif order.index(seq) >= self.m.max_hits:
                out[i] = "search found it, but not in the top 3"
            else:
                out[i] = "other"
        return out

    def check(self) -> None:
        """Every message is in L1 or L2 exactly once, unless it was refused, and L1 is not over its size."""
        m = self.m
        l1, l2 = set(m.l1.seqs()), {p.seq for p in m.l2.pages()}
        assert not l1 & l2 and l1 | l2 == {s for t in m.topics.all() for s in t.page_seqs}
        assert sorted(list(self.place.values()) + self.refused) == [t.id for t in self.chat.turns]
        for p in m.l1.pages() + m.l2.pages():
            for i, msg in enumerate(p.data):
                assert msg.content == self.chat.turns[self.place[p.seq, i]].content
        assert m.l1.used_tokens <= m.l1.max_tokens


class PlainSearch:
    """Cuts the chat exactly as L3 does, so it needs the same embeddings. Takes whole exchanges (a user
    message and its reply), best match first, until the next one no longer fits.
    keep: the last messages are always included, as any chat needs them."""

    def __init__(self, chat: Chat, size: int, embedder: Any, keep: int = 0):
        self.chat, self.size, self.keep = chat, size, keep
        self.groups: list[list[int]] = []
        for t in chat.turns:
            if t.role == "user" or not self.groups:
                self.groups.append([])
            self.groups[-1].append(t.id)
        self.l3 = MemoryL3(embedder)
        for n, ids in enumerate(self.groups):
            data = [Message(chat.turns[i].role, chat.turns[i].content) for i in ids]
            self.l3.add(PageBlock(seq=n, topic_id=0, data=data, is_open=False))

    def ask(self, q: Question) -> dict:
        end = _end(self.chat, q)
        scores = {n: s for n, s in self.l3._page_scores(q.text).items() if self.groups[n][-1] < end}
        room, used, kept = self.size - estimate_tokens(q.text), 0, []
        last = [n for n in sorted(scores) if self.groups[n][-1] >= end - self.keep]
        for n in last:
            scores[n] = 2.0                             # more than any similarity, so these come first
        for n in sorted(scores, key=lambda s: (-scores[s], -s)):
            need = sum(self.chat.turns[i].tokens for i in self.groups[n])
            if used + need > room:
                break
            kept += self.groups[n]
            used += need
        return {"ids": sorted(kept), "tokens": used}


__all__ = ["MemoryL3", "Message", "NormalWindow", "PlainSearch", "Prism"]
