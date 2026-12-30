"""RealMem results, from data/realmem_dev or data/realmem.

    python -B tests/Evaluation/01_context_clipping/analyse_realmem.py [realmem_dev | realmem]
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]

from common.metrics import grouped, mean, present, range95  # noqa: E402

METHODS = {"normal": "Normal model", "prism before": "PRISM before change 1", "prism": "PRISM", "search": "Plain search"}


def pct(x: float) -> str:
    return "-" if x != x else f"{100 * x:.0f}%"


def everything(key: str):
    return lambda q: float(all(present(q["evidence"], q["results"][key]["ids"])))


def topic_quality(c: dict) -> tuple[int, float, float]:
    """(PRISM topics, share of tokens whose PRISM topic is mostly their project, share of a project's
    tokens that sit in its largest PRISM topic). Unrelated filler chats are left out."""
    by_topic, by_project = defaultdict(Counter), defaultdict(Counter)
    for project, topic, tokens in zip(c["projects"], c["topics"], c["turn_tokens"]):
        by_topic[topic][project] += tokens
        if project != "Enhanced":
            by_project[project][topic] += tokens
    pure = sum(max(x.values()) for x in by_topic.values()) / sum(c["turn_tokens"])
    whole = sum(max(x.values()) for x in by_project.values()) / sum(sum(x.values()) for x in by_project.values())
    return len(by_topic), pure, whole


def main() -> None:
    folder = HERE / "data" / (sys.argv[1] if len(sys.argv) > 1 else "realmem_dev")
    chats = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("*.json"))]
    print(f"## {folder.name}: {len(chats)} chats, {min(c['tokens'] for c in chats):,} to {max(c['tokens'] for c in chats):,} tokens, "
          f"{sum(len(c['questions']) for c in chats)} questions")
    for size in (32, 64, 128):
        def forgotten(q):                          # needs a message that the normal window no longer holds
            return not everything(f"normal {size}k")(q)
        n_all = sum(len(c["questions"]) for c in chats)
        n = sum(forgotten(q) for c in chats for q in c["questions"])
        print(f"\n### {size}k: all questions ({n_all}), and those that need something the normal window dropped ({n})\n")
        print("| Method | All questions | 95% range | Needs dropped messages | 95% range | Still in the window | Tokens |\n|---|---|---|---|---|---|---|")
        for m, label in METHODS.items():
            k = f"{m} {size}k"
            cells = []
            for keep in (lambda q: True, forgotten):
                g = grouped(chats, everything(k), keep)
                flat = [x for c in g for x in c]
                low, high = range95(g) if flat else (float("nan"),) * 2
                cells += [f"{sum(flat):.0f} ({pct(mean(flat))})", f"{pct(low)} to {pct(high)}"]
            kept = [everything(k)(q) for c in chats for q in c["questions"] if not forgotten(q)]
            tokens = mean([q["results"][k]["tokens"] for c in chats for q in c["questions"]])
            print(f"| {label} | " + " | ".join(cells) + f" | {pct(mean(kept))} | {tokens:,.0f} |")
        for a, b in (("prism", "normal"), ("prism", "prism before"), ("prism", "search")):
            won = [everything(f"{a} {size}k")(q) - everything(f"{b} {size}k")(q) for c in chats for q in c["questions"]]
            print(f"\nPRISM against {METHODS[b]}: better on {won.count(1)}, worse on {won.count(-1)} of {n_all}.", end="")
        why = Counter(w for c in chats for q in c["questions"] for w in q["results"][f"prism {size}k"]["why"].values())
        print("\n\nMessages PRISM missed: " + (", ".join(f"{k} {v}" for k, v in why.most_common()) or "none"))

    print("\n### Did PRISM find the projects?\n\n| Chat | Projects | PRISM topics | New / returns | One project per topic | Project kept in one topic |\n|---|---|---|---|---|---|")
    for c in chats:
        n, pure, whole = topic_quality(c)
        t = c["info"]["prism 32k"]["topics"]
        print(f"| {c['chat'].removeprefix('realmem-')} | {len(set(c['projects']) - {'Enhanced'})} | {n} | {t['new']} / {t['return']} | {pct(pure)} | {pct(whole)} |")


main()
