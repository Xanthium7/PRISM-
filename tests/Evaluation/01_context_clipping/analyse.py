"""Every number of report.md, from data/. Also works while run.py is still going.

    python -B tests/Evaluation/01_context_clipping/analyse.py [data folder]
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]

from common.metrics import grouped, mean, present, range95  # noqa: E402

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data"
LABEL = {"normal": "Normal model", "prism": "PRISM, same size", "prism_small": "PRISM, small", "search_small": "Plain search, small"}
PAIRS = [("prism", "normal"), ("prism_small", "normal"), ("prism_small", "search_small")]


def hits(q: dict, method: str) -> list[bool]:
    return present(q["evidence"], q["results"][method]["ids"])


def everything(method: str):
    return lambda q: float(all(hits(q, method)))


def share(method: str):
    return lambda q: mean(hits(q, method))


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def report(name: str, chats: list[dict]) -> None:
    questions = [q for c in chats for q in c["questions"]]
    big, small = chats[0]["sizes"]
    size = {"normal": big, "prism": big, "prism_small": small, "search_small": small}
    print(f"\n## {name}: {len(chats)} chats, {len(questions)} questions, "
          f"{min(c['tokens'] for c in chats):,} to {max(c['tokens'] for c in chats):,} tokens per chat\n")
    print("| Method | Size | All evidence present | 95% range | Share of evidence present | Tokens used |")
    print("|---|---|---|---|---|---|")
    for m in LABEL:
        low, high = range95(grouped(chats, everything(m)))
        print(f"| {LABEL[m]} | {size[m] // 1000}k | {sum(map(everything(m), questions)):.0f} of {len(questions)} "
              f"({pct(mean([everything(m)(q) for q in questions]))}) | {pct(low)} to {pct(high)} | "
              f"{pct(mean([share(m)(q) for q in questions]))} | {mean([q['results'][m]['tokens'] for q in questions]):,.0f} |")
    print("\n| Difference, all evidence present | Points | 95% range |\n|---|---|---|")
    for a, b in PAIRS:
        def gap(q):
            return everything(a)(q) - everything(b)(q)
        low, high = range95(grouped(chats, gap))
        print(f"| {LABEL[a]} minus {LABEL[b].lower()} | {100 * mean([gap(q) for q in questions]):+.0f} | {100 * low:+.0f} to {100 * high:+.0f} |")

    print("\n| Question type | Questions | " + " | ".join(LABEL.values()) + " |\n|---|---|" + "---|" * len(LABEL))
    for kind in sorted({q["type"] for q in questions}):
        some = [q for q in questions if q["type"] == kind]
        print(f"| {kind} | {len(some)} | " + " | ".join(pct(mean([everything(m)(q) for q in some])) for m in LABEL) + " |")

    print("\nSingle evidence messages, by how far back they are (in sizes of the normal window):\n")
    print("| Distance | Messages | " + " | ".join(LABEL.values()) + " |\n|---|---|" + "---|" * len(LABEL))
    for low, high in ((0, 1), (1, 2), (2, 3), (3, 99)):
        rows = [(q, i) for q in questions for i, a in enumerate(q["age"]) if low < a / big <= high]
        if rows:
            print(f"| {low} to {high if high < 99 else 'more'} | {len(rows)} | "
                  + " | ".join(pct(mean([hits(q, m)[i] for q, i in rows])) for m in LABEL) + " |")

    print("\nWhy PRISM missed evidence messages:\n")
    for m in ("prism", "prism_small"):
        why = Counter(w for q in questions for w in q["results"][m]["why"].values())
        total = sum(why.values())
        print(f"- {LABEL[m]}: {total} missed. " + "; ".join(f"{k}: {v} ({pct(v / total)})" for k, v in why.most_common()))
        info = [c["info"][m] for c in chats]
        turns = sum(c["turns"] for c in chats)
        print(f"  Topics per chat {mean([i['topics']['new'] for i in info]):.1f}, returns {mean([i['topics']['return'] for i in info]):.1f}, "
              f"refused messages {sum(len(i['refused']) for i in info)}, PRISM's own time per message "
              f"{1000 * sum(i['own_seconds'] for i in info) / turns:.1f} ms without the embedding model")
    # a wrong evidence label must score worse, or the measure would mean nothing
    wrong = [mean(present([i + 41 for i in q["evidence"]], q["results"]["search_small"]["ids"])) for q in questions]
    print(f"\nCheck, evidence ids moved by 41 messages: plain search falls from "
          f"{pct(mean([share('search_small')(q) for q in questions]))} to {pct(mean(wrong))} of evidence present.")


for folder, title in (("quick", "Quick test, BEAM 100K development chats"), ("beam", "BEAM 500K"), ("longmemeval", "LongMemEval-S")):
    files = sorted((DATA / folder).glob("*.json"))
    if files:
        report(title, [json.loads(f.read_text(encoding="utf-8")) for f in files])
