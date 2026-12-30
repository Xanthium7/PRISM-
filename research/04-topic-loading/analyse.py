"""Every number in report.md: python -B research/04-topic-loading/analyse.py"""
import json
from math import comb
from pathlib import Path

DATA = Path(__file__).parent / "data"
NEW, OLD, SEARCH = "Decision, whole topics", "old picker, old loading", "search"


def table(title: str, rows: list[dict]) -> None:
    """Complete / questions, per method: RealMem's marks, then the corrected places."""
    print(f"\n{title}")
    for m in dict.fromkeys(m for r in rows for m in r["marks"]):
        a = [r["marks"][m] for r in rows if m in r["marks"]]
        b = [r["facts"][m] for r in rows if r["facts"] and m in r["facts"]]
        print(f"  {m:40s} marks {sum(a):3d}/{len(a):<3d} {sum(a) / len(a):4.0%}   corrected {sum(b):3d}/{len(b):<3d} {sum(b) / max(1, len(b)):4.0%}")


def sign_test(rows: list[dict], kind: str, other: str) -> str:
    pairs = [(r[kind][NEW], r[kind][other]) for r in rows if r[kind]]
    won, lost = sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)
    n = won + lost
    p = sum(comb(n, k) for k in range(won, n + 1)) / 2 ** n if n else 1.0
    return f"only new {won}, only the other {lost}, p {p:.3f}"


def first() -> None:
    d = json.loads((DATA / "first_test.json").read_text(encoding="utf-8"))
    print("FIRST TEST: the design was made on these questions")
    for m in d["marks"]:
        print(f"  {m['chat']}: whole chat {m['questions']} questions, all marks confirmed {m['marks_right']}, places known after "
              f"correcting {m['corrected']} | first 250 messages {m['first_part']}, {m['first_part_right']}, {m['first_part_corrected']}")
    for limit in (32_000, 128_000):
        sizes = [t for m in d["marks"] for t in m["project_tokens"].values()]
        print(f"  projects that fit in 85% of {limit}: {sum(t <= .85 * limit for t in sizes)} of {len(sizes)}, largest {max(sizes)}")
    for size in (8_000, 16_000, 32_000):
        rows = [r for r in d["questions"] if r["size"] == size]
        table(f"window {size}, asked after the limit", [r for r in rows if r["after_limit"]])
        early = [r for r in rows if not r["after_limit"]]
        if early:
            print(f"  before the limit: new design {sum(r['marks'][NEW] for r in early)}/{len(early)}")
    print("\ntopics")
    for t in d["topics"]:
        print(f"  {t['chat']} {t['picker']}: {t['topics']} topics, one project per topic {t['one_project_per_topic']:.0%}, "
              f"project in one topic {t['project_in_one_topic']:.0%}")
    for by in ("old score", "same score"):
        x = [r for r in d["removal"] if r["leaving_by"] == by]
        print(f"  pages leaving by {by}: {sum(r['from_lowest_topic'] for r in x)} of {sum(r['moved'] for r in x)} from the lowest topic")


def check() -> None:
    files = sorted(DATA.glob("check_*.json"))
    if len(files) < 2:
        print(f"\nCHECK TEST: {len(files)} of 2 chats finished")
    rows = []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        rows += [r | {"chat": d["chat"]} for r in d["questions"]]
        print(f"\nCHECK TEST {d['chat']} messages {d['messages']}: {d['tokens']} tokens, {d['requests']} requests, "
              f"{d['request_tokens']} request tokens, {d['minutes']} min")
        for t in d["topics"]:
            print(f"  {t['size']} {t['picker']}: {t['topics']} topics, one project per topic {t['one_project_per_topic']:.0%}, "
                  f"project in one topic {t['project_in_one_topic']:.0%}, refused {t['refused']}")
    if not rows:
        return
    late = [r for r in rows if r["after_limit"]]
    for size in (8_000, 16_000, 32_000):
        x = [r for r in late if r["size"] == size]
        table(f"window {size}, asked after the limit", x)
        for kind in ("marks", "facts"):
            print(f"  {kind}: against old PRISM: {sign_test(x, kind, OLD)} | against search: {sign_test(x, kind, SEARCH)}")
    table("all three windows together", late)
    early = [r for r in rows if not r["after_limit"]]
    print(f"  before the limit: new design {sum(r['marks'][NEW] for r in early)}/{len(early)}")
    total = lambda kind, m, x=late: sum(r[kind][m] for r in x if r[kind])
    one = total("marks", NEW) > total("marks", OLD) and total("facts", NEW) > total("facts", OLD)
    two = total("facts", NEW) >= total("facts", SEARCH)
    parts = {(r["chat"], r["size"]) for r in late}
    three = all(total("facts", NEW, y) >= total("facts", OLD, y) - 1
                for c, s in parts for y in [[r for r in late if (r["chat"], r["size"]) == (c, s)]])
    print(f"\nRULE: 1 beats old PRISM {one} | 2 not below search {two} | 3 no chat clearly worse {three} -> {'GO' if one and two and three else 'NO'}")


def misses() -> None:
    x = json.loads((DATA / "misses.json").read_text(encoding="utf-8"))
    print(f"\nMISSED MESSAGES (design, corrected places): {len(x)}, same project as the question {sum(r['same_project'] for r in x)}")
    low = [r for r in x if r["score"] < 0.1]
    print(f"  in a topic that is not the best one {sum(r['rank'] > 1 for r in x)}, topic score below 0.10 {len(low)}")
    print(f"  in the best topic, which did not fit whole {sum(r['rank'] == 1 for r in x)}")
    print(f"  Gemini Decision with the old loading had it {sum(r['old_loading_had_it'] for r in x)}")


def search_first() -> None:
    rows = [r for f in sorted(DATA.glob("search_first_*.json")) for r in json.loads(f.read_text(encoding="utf-8")) if r["after_limit"]]
    print("\nSEARCH HITS FIRST, THEN TOPICS: the questions of the check test, so no longer independent")
    for size in (8_000, 16_000, 32_000):
        table(f"window {size}", [r for r in rows if r["size"] == size])
    table("all three windows together", rows)
    for other in ("0 hits, then topics", "search", "Decision, old loading"):
        x = [(r["facts"]["3 hits, then topics"], r["facts"][other]) for r in rows if r["facts"]]
        print(f"  3 hits against {other}: better {sum(a and not b for a, b in x)}, worse {sum(b and not a for a, b in x)} (corrected)")


def rules() -> None:
    files = [json.loads((DATA / f"rules_{n}.json").read_text(encoding="utf-8")) for n in ("Lin_Wanyu", "Kenta_Tanaka")]
    print("\nCLEARER TOPIC RULES, messages 0 to 250")
    for d in files:
        for t in d["topics"]:
            print(f"  {d['chat']} {t['rules']} rules: {t['topics']} topics, {t['returns']} returns, project in one topic "
                  f"{t['project_in_one_topic']:.1%}, one project per topic {t['one_project_per_topic']:.1%}")
    rows = [r for d in files for r in d["questions"] if r["after_limit"]]
    table("all three windows together", rows)
    for kind in ("marks", "facts"):
        x = [(r[kind]["new rules"], r[kind]["first rules"]) for r in rows if r[kind]]
        print(f"  {kind}: new rules better {sum(a and not b for a, b in x)}, worse {sum(b and not a for a, b in x)}")



def fuller_cards() -> None:
    """Kenta whole; Lin without the last messages, because the free limit ran out."""
    lin = json.loads((DATA / "cards_preview_Lin_Wanyu.json").read_text(encoding="utf-8"))
    kenta, before = (json.loads((DATA / f"{n}_Kenta_Tanaka.json").read_text(encoding="utf-8")) for n in ("cards", "rules"))
    print(f"\nFULLER TOPIC CARDS, Kenta 250 messages, Lin {lin['messages']}")
    for who, old, new in (("Lin", *lin["topics"]), ("Kenta", before["topics"][0], kenta["topics"])):
        for name, t in (("old", old), ("new", new)):
            print(f"  {who} {name} cards: {t['topics']} topics, project in one topic {t['project_in_one_topic']:.1%}, "
                  f"one project per topic {t['one_project_per_topic']:.1%}")
    was = {(r["question"], r["size"]): r for r in before["questions"]}
    rows = [r for r in lin["questions"] if r["after_limit"]]
    for r in kenta["questions"]:
        b = was[r["question"], r["size"]]
        if r["after_limit"]:
            rows.append(r | {k: r[k] and {"normal": b[k]["normal"], "search": b[k]["search"], "old cards": b[k]["first rules"],
                                          "new cards": r[k]["fuller cards"]} for k in ("marks", "facts")})
    table("all three windows together", rows)
    for kind in ("marks", "facts"):
        x = [(r[kind]["new cards"], r[kind]["old cards"]) for r in rows if r[kind]]
        print(f"  {kind}: new cards better {sum(a and not b for a, b in x)}, worse {sum(b and not a for a, b in x)}")



def paper() -> None:
    """Ranges for the paper, on the check test's messages. Whole questions are resampled, because each
    question is counted once per window size."""
    import random
    rows: dict[tuple, dict] = {}
    for name in ("Lin_Wanyu", "Kenta_Tanaka"):
        whole = json.loads((DATA / f"check_{name}.json").read_text(encoding="utf-8"))["questions"]
        for r in whole + json.loads((DATA / f"search_first_{name}.json").read_text(encoding="utf-8")):
            if r["after_limit"]:
                kept = rows.setdefault((name, r["question"], r["size"]), {"marks": {}, "facts": {}})
                for kind in ("marks", "facts"):
                    kept[kind] |= r[kind] or {}
    best = "3 hits, then topics"
    print("\nFOR THE PAPER: difference in complete questions, 95% range from 2000 resamples of questions")
    for new, other in ((best, "normal"), (best, "search"), (best, OLD), (NEW, OLD), (NEW, "search"), ("Decision, old loading", OLD)):
        for kind in ("facts", "marks"):
            groups: dict[tuple, list] = {}
            for (name, q, _), r in rows.items():
                if r[kind]:
                    groups.setdefault((name, q), []).append(r[kind][new] - r[kind][other])
            g, rng = list(groups.values()), random.Random(0)
            share = lambda picked: 100 * sum(map(sum, picked)) / sum(map(len, picked))
            spread = sorted(share(rng.choices(g, k=len(g))) for _ in range(2000))
            print(f"  {new} minus {other}, {kind}: {share(g):+.1f} points [{spread[49]:+.1f}, {spread[1949]:+.1f}], {len(g)} questions")


if __name__ == "__main__":
    first()
    check()
    misses()
    search_first()
    rules()
    fuller_cards()
    paper()
