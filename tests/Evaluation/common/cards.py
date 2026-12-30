"""Topic cards written by an LLM (Gemini), each saved so that a replay repeats exactly and is paid for once."""
from __future__ import annotations

import hashlib
import sqlite3
import sys
import time

from prism import GeminiCardWriter

from .data import ROOT

MODEL = "gemini-3.1-flash-lite"      # on the free tier, with room for a few hundred cards a day
CACHE = ROOT / ".prism" / "eval_cache" / "cards"


def _status(exc: Exception) -> int | None:
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return code if isinstance(code, int) else None


class CachedCards(GeminiCardWriter):
    """PRISM's own Gemini card writer with the same prompt. A call that keeps failing stops the run,
    because a missing card would silently change the topics."""

    def __init__(self, chat_id: str, tries: int = 7, model: str = MODEL, **settings):
        super().__init__(model=model, **{"timeout": 60, **settings})
        CACHE.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(CACHE / f"{chat_id}.db", isolation_level=None)
        self._db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, reply TEXT)")
        self.failed = 0                            # attempts, also those that worked later
        self.tries, self.written, self.reused, self.seconds, self.characters = tries, 0, 0, 0.0, 0

    def _call_llm(self, prompt: str) -> str:
        key = hashlib.sha256(f"{self.model}\0{self.generation_config}\0{prompt}".encode("utf-8", "replace")).hexdigest()
        row = self._db.execute("SELECT reply FROM c WHERE k = ?", (key,)).fetchone()
        if row:
            self.reused += 1
            return row[0]
        start = time.perf_counter()
        for n in range(self.tries):
            try:
                reply = super()._call_llm(prompt)
                self._check(reply)
                break
            except Exception as exc:
                self.failed += 1
                print(f"card attempt {n + 1} of {self.tries} failed: {type(exc).__name__}: {str(exc)[:150]}", file=sys.stderr, flush=True)
                if n == self.tries - 1 or _status(exc) in (400, 401, 402, 403, 404):
                    raise SystemExit(f"Gemini did not write a card: {type(exc).__name__}: {str(exc)[:300]}") from None
                time.sleep(min(60, 5 * 2 ** n))
        self._db.execute("INSERT OR REPLACE INTO c VALUES (?, ?)", (key, reply))
        self.written, self.seconds = self.written + 1, self.seconds + time.perf_counter() - start
        self.characters += len(prompt)
        return reply

    @staticmethod
    def _check(reply: str) -> None:
        import json

        from prism.deciders.llm import _clean_json_text
        data = json.loads(_clean_json_text(reply))
        missing = {"label", "description", "key_facts", "entities"} - set(data)
        if missing:
            raise ValueError(f"the card has no {missing}")
