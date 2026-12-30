"""Scores for one question, and 95% ranges."""
from __future__ import annotations

import random
from typing import Callable, Sequence


def present(evidence: Sequence[int], ranges: Sequence[Sequence[int]]) -> list[bool]:
    """For every evidence message: is it in the context? ranges: [[first id, last id], ...]"""
    return [any(a <= i <= b for a, b in ranges) for i in evidence]


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def range95(chats: Sequence[Sequence[float]], runs: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% range of the mean over questions. Whole chats are resampled, because questions about the
    same chat are not independent."""
    rng = random.Random(seed)
    sums = [(sum(c), len(c)) for c in chats if c]
    found = []
    for _ in range(runs):
        picked = rng.choices(sums, k=len(sums))
        found.append(sum(s for s, _ in picked) / sum(n for _, n in picked))
    found.sort()
    return found[int(0.025 * runs)], found[int(0.975 * runs) - 1]


def grouped(chats: Sequence[dict], score: Callable[[dict], float], keep: Callable[[dict], bool] = lambda q: True) -> list[list[float]]:
    return [[score(q) for q in c["questions"] if keep(q)] for c in chats]
