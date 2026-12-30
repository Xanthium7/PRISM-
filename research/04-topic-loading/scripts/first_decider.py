"""The first version of the Gemini Decision picker, kept only to repeat the first test from its saved answers.
The version in use is prism/deciders/gemini_decider.py.


It answers two things at once:
  where    stay on the current topic, return to an old one, or start a new one (one choice)
  t<id>    does the message need this old topic? (a probability for each topic, for loading pages)
Every answer is saved, so a replay repeats exactly and uses no further requests.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time

import httpx

from prism import SegmentDecision
from prism.deciders.laya_decider import format_topic_card

from common.data import ROOT

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
CACHE = ROOT / ".prism" / "eval_cache" / "decisions"
MODEL = "gemini-decision-2"
TOKENS_PER_MINUTE = 45_000          # the free limit is 50,000
LONG = 3000                         # characters kept of the message
EXCHANGE = 600                      # characters kept of each of the latest messages


def _cut(text: str, n: int) -> str:
    return text if len(text) <= n else f"{text[:n * 2 // 3]} ... {text[-n // 3:]}"


class GeminiDecider:
    """Segmenter and router in one. The router reuses the answers of the same message."""

    def __init__(self, chat_id: str, tries: int = 8):
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(CACHE / f"{chat_id}.db", isolation_level=None)
        self._db.execute("CREATE TABLE IF NOT EXISTS d (k TEXT PRIMARY KEY, reply TEXT)")
        self._http = httpx.Client(headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, timeout=30)
        self.tries, self.asked, self.reused, self.tokens = tries, 0, 0, 0
        self._spent: list[tuple[float, int]] = []
        self.last_scores: dict[str, float] = {}
        self._needed: dict[int, float] = {}

    # ---- PRISM's two interfaces ----
    def decide(self, open_topic, closed_topics, recent, new_msg) -> SegmentDecision:
        self._needed, self.last_scores = {}, {}
        if open_topic is None:
            return SegmentDecision("new")
        cards = "\n\n".join(f"TOPIC t{t.id}: {format_topic_card(t.card)}" for t in closed_topics)
        latest = "\n".join(f"{m.role}: {_cut(m.content, EXCHANGE)}" for m in recent[-4:])
        text = (f"OLD TOPICS\n{cards or '(none)'}\n\nCURRENT TOPIC\n{format_topic_card(open_topic.card)}\n\n"
                f"LATEST MESSAGES OF THE CURRENT TOPIC\n{latest}\n\nNEW USER MESSAGE\n{_cut(new_msg.content, LONG)}")
        where = {"current": "It goes on with the subject of the latest messages, or is a short reply to them.",
                 "new": "It starts a subject that neither the current topic nor any old topic covers.",
                 **{f"t{t.id}": f"It goes back to old topic t{t.id}: {t.card.label}" for t in closed_topics}}
        questions = {"where": {"type": "choice", "criteria": where,
                               "instructions": "A user and an assistant talk about several separate projects. "
                                               "Where does the new user message belong?"},
                     **{f"t{t.id}": {"type": "noul", "instructions": f"Is information from old topic t{t.id} ({t.card.label}) "
                                                                     "needed to answer the new user message?"}
                        for t in closed_topics}}
        answers = self._ask({"model": MODEL, "input": text, "questions": questions})
        self._needed = {t.id: answers[f"t{t.id}"]["noul"] for t in closed_topics}
        self.last_scores = answers["where"]["probabilities"]
        choice, p = answers["where"]["choice"], answers["where"]["confidence"]
        if choice == "current":
            return SegmentDecision("continue", confidence=p)
        if choice == "new":
            return SegmentDecision("new", confidence=p)
        return SegmentDecision("return", int(choice[1:]), p)

    def score(self, topics, recent, new_msg) -> dict[int, float]:
        # The topic that was open until this message has no answer of its own.
        left = self.last_scores.get("current", 0.0)
        return {t.id: self._needed.get(t.id, left) for t in topics}

    # ---- requests ----
    def _ask(self, body: dict) -> dict:
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8", "replace")).hexdigest()
        row = self._db.execute("SELECT reply FROM d WHERE k = ?", (key,)).fetchone()
        if row:
            self.reused += 1
            return json.loads(row[0])
        size = len(json.dumps(body)) // 4
        for n in range(self.tries):
            self._wait_for(size)
            try:
                r = self._http.post(URL, json=body)
            except httpx.TransportError as exc:
                problem = str(exc)
            else:
                if r.status_code == 200:
                    reply = r.json()
                    used = reply["usage"]["total_tokens"]
                    self._spent.append((time.monotonic(), used))
                    self.asked, self.tokens = self.asked + 1, self.tokens + used
                    self._db.execute("INSERT OR REPLACE INTO d VALUES (?, ?)", (key, json.dumps(reply["answers"])))
                    return reply["answers"]
                problem = f"{r.status_code}: {r.text[:300]}"
                if r.status_code in (400, 401, 402, 403, 404):
                    break
            time.sleep(min(60, 5 * 2 ** n))
        raise SystemExit(f"Gemini Decision did not answer: {problem}")

    def _wait_for(self, size: int) -> None:
        """Stay below the free number of tokens per minute."""
        while True:
            now = time.monotonic()
            self._spent = [(t, n) for t, n in self._spent if now - t < 60]
            if not self._spent or sum(n for _, n in self._spent) + size <= TOKENS_PER_MINUTE:
                return
            time.sleep(60 - (now - self._spent[0][0]) + 0.1)
