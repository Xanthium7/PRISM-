"""Checks that the test itself is right, on part of one development chat (BEAM 100K).

    python -B tests/Evaluation/check.py
"""
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

from common.data import Chat, beam  # noqa: E402
from common.embed_cache import CachedGemma  # noqa: E402
from common.methods import NormalWindow, PlainSearch, Prism  # noqa: E402
from prism import L3  # noqa: E402

TURNS = 60
failed = 0


def check(name: str, ok: bool) -> None:
    global failed
    failed += not ok
    print("ok  " if ok else "FAIL", name, flush=True)


def same_hits(a, b) -> bool:
    """The same pages in the same order. Chroma rounds what it stores, so scores may differ slightly."""
    return [s for s, _ in a] == [s for s, _ in b] and all(abs(x - y) < 1e-6 for (_, x), (_, y) in zip(a, b))


def share(method, questions) -> float:
    return sum(set(q.evidence) <= set(method.ask(q)["ids"]) for q in questions) / len(questions)


whole = beam("100K")[0]
questions = [q for q in whole.questions if q.evidence and max(q.evidence) < TURNS]
chat = Chat(whole.id, whole.turns[:TURNS], questions, whole.title)
gemma = CachedGemma("pilot-" + chat.id)
print(f"{chat.tokens} tokens, {len(questions)} questions")

everything = NormalWindow(chat, 10 ** 9)
check("a window larger than the chat has all the evidence", share(everything, questions) == 1)
last = NormalWindow(chat, 10_000).ask(questions[0])
first = last["ids"][0]
rest = sum(t.tokens for t in chat.turns[first:])
check("the normal window is the longest ending that fits",
      last["ids"] == list(range(first, TURNS)) and rest <= 10_000 - len(questions[0].text) // 4 < rest + chat.turns[first - 1].tokens)

for size in (4_000, 12_000):
    fast = Prism(chat, size, gemma).replay()       # replay() also checks that no message is lost or duplicated
    real = Prism(chat, size, gemma, l3=L3(gemma)).replay()
    check(f"L1 {size}: keeping embeddings in memory gives the same pages as the real L3",
          fast.m.l1.seqs() == real.m.l1.seqs() and fast.place == real.place
          and all(same_hits(fast.l3.search(q.text, 0.3, 10), real.l3.search(q.text, 0.3, 10)) for q in questions))
    a = {q.id: fast.ask(q) for q in questions}
    b = {q.id: fast.ask(q) for q in reversed(questions)}
    check(f"L1 {size}: the order of the questions changes nothing", a == b)
    fast.check()
    check(f"L1 {size}: the real L3 gives the same context", real.ask(questions[0])["ids"] == a[questions[0].id]["ids"])

search = PlainSearch(chat, 4_000, gemma)
moved = [replace(q, evidence=tuple((i + 20) % TURNS for i in q.evidence)) for q in questions]
check("wrong evidence ids lower the score of plain search", share(search, moved) < share(search, questions))
check("contexts fit their size", all(m.ask(q)["tokens"] <= 4_000 for m in (search, NormalWindow(chat, 4_000)) for q in questions))
sys.exit(bool(failed))
