"""PRISM's own GeminiDecider with every answer saved, so that a replay repeats exactly and asks nothing again."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time

from prism import GeminiDecider

from .data import ROOT

CACHE = ROOT / ".prism" / "eval_cache" / "decisions"
TOKENS_PER_MINUTE = 48_000          # the free limit is 50,000


class CachedDecider(GeminiDecider):
    """One file of answers per chat. Stays below the free limit; run one job at a time."""

    def __init__(self, chat_id: str, tries: int = 8, offline: bool = False):
        super().__init__(tries=tries, timeout=60)
        CACHE.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(CACHE / f"{chat_id}.db", isolation_level=None)
        self._db.execute("CREATE TABLE IF NOT EXISTS d (k TEXT PRIMARY KEY, reply TEXT)")
        self.failed = 0                            # attempts, also those that worked later
        self.offline, self.asked, self.reused, self.tokens = offline, 0, 0, 0
        self._spent: list[tuple[float, int]] = []

    def _key(self) -> str:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=True)
        return super()._key()

    def _request(self, body: dict) -> dict:
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8", "replace")).hexdigest()
        row = self._db.execute("SELECT reply FROM d WHERE k = ?", (key,)).fetchone()
        if row:
            self.reused += 1
            return json.loads(row[0])
        if self.offline:
            raise RuntimeError("this answer is not saved yet")
        answers = super()._request(body)
        self._db.execute("INSERT OR REPLACE INTO d VALUES (?, ?)", (key, json.dumps(answers)))
        return answers

    def _post(self, body: dict):
        self._wait_for(len(json.dumps(body)) // 4)
        status, reply = super()._post(body)
        if status == 200:
            used = reply["usage"]["total_tokens"]
            self._spent.append((time.monotonic(), used))
            self.asked, self.tokens = self.asked + 1, self.tokens + used
        else:
            self.failed += 1
            print(f"decision attempt failed: {status}: {str(reply)[:150]}", file=sys.stderr, flush=True)
            if status == 429:
                time.sleep(15)
        return status, reply

    def _wait_for(self, size: int) -> None:
        while True:
            now = time.monotonic()
            self._spent = [(t, n) for t, n in self._spent if now - t < 60]
            if not self._spent or sum(n for _, n in self._spent) + size <= TOKENS_PER_MINUTE:
                return
            time.sleep(60 - (now - self._spent[0][0]) + 0.1)
