"""EmbeddingGemma with its results kept on disk, so that every method and every rerun reuses them.

One SQLite file per chat in .prism/eval_cache/, so two jobs never write to the same file.
"""
from __future__ import annotations

import hashlib
import sqlite3
import time
from typing import Sequence

import numpy as np

from prism import GemmaEmbedder

from .data import ROOT

CACHE = ROOT / ".prism" / "eval_cache"


class CachedGemma(GemmaEmbedder):
    """The same model and prompts as GemmaEmbedder. Only the memory of past results is different."""

    def __init__(self, chat_id: str, threads: int = 4):
        super().__init__(threads)
        CACHE.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(CACHE / f"{chat_id}.db", isolation_level=None)
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS v (k BLOB PRIMARY KEY, x BLOB) WITHOUT ROWID")
        self._mem = dict(self._db.execute("SELECT k, x FROM v"))
        self.computed, self.seconds = 0, 0.0           # what was not in the cache

    def _embed(self, prompts: list[str]) -> list[np.ndarray]:
        keys = [hashlib.sha256(p.encode("utf-8", "replace")).digest()[:16] for p in prompts]
        missing = sorted({(len(p), k, p) for k, p in zip(keys, prompts) if k not in self._mem})
        start = time.perf_counter()
        for i in range(0, len(missing), 16):
            batch = missing[i:i + 16]
            rows = [(k, np.asarray(v, dtype=np.float32).tobytes())
                    for (_, k, _), v in zip(batch, self._run([p for *_, p in batch]))]
            self._mem.update(rows)
            self._db.executemany("INSERT OR REPLACE INTO v VALUES (?, ?)", rows)
        if missing:
            self.computed += len(missing)
            self.seconds += time.perf_counter() - start
        return [np.frombuffer(self._mem[k], dtype=np.float32) for k in keys]

    def close(self) -> None:
        self._db.close()
