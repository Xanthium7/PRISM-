"""Test 1: is the message that holds the answer still in the context? No chat model is used.

    python -B tests/Evaluation/01_context_clipping/run.py beam          10 BEAM chats, 128k window
    python -B tests/Evaluation/01_context_clipping/run.py longmemeval   LongMemEval chats, 32k window
    python -B tests/Evaluation/01_context_clipping/run.py quick         2 short development chats, 32k window
    python -B tests/Evaluation/01_context_clipping/run.py realmem_dev   2 RealMem development chats, several projects each
    python -B tests/Evaluation/01_context_clipping/run.py realmem       the 8 other RealMem chats, for the final result
    options: --chats N   how many chats        --threads N   processor threads for the embedding model
             --part 1/2  only every second chat, so that two jobs can share the work

"quick" uses BEAM's 100K set. Its chats are not part of the final test, so PRISM may be improved on them.

Each finished chat is saved to data/, and a rerun continues with the next one. The two datasets can
run at the same time. Chats are in a fixed random order, so any number of them is a fair sample.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent)]

from common.cards import CachedCards  # noqa: E402
from common.data import REALMEM_DEV, beam, longmemeval, realmem  # noqa: E402
from common.embed_cache import CachedGemma  # noqa: E402
from common.methods import NormalWindow, PlainSearch, Prism, old_manager  # noqa: E402

SIZES = {"beam": (128_000, 32_000), "longmemeval": (32_000, 8_000), "quick": (32_000, 8_000)}
CHATS = {"beam": 10, "longmemeval": 60, "quick": 2, "realmem_dev": 2, "realmem": 8}
REALMEM_SIZES = (32_000, 64_000, 128_000)          # every method gets the same size


def chats(name: str) -> list:
    if name == "realmem_dev":
        return realmem(REALMEM_DEV)
    if name == "realmem":
        return [(c, p) for c, p in realmem() if c.title not in REALMEM_DEV]
    if name != "longmemeval":
        found = beam("500K" if name == "beam" else "100K")
        if name == "quick":                        # shortest first, to keep it quick
            return sorted(found, key=lambda c: c.tokens)
        random.Random(0).shuffle(found)
        return found
    found = longmemeval(60)                        # 10 of each type, in order of type
    return [found[t * 10 + i] for i in range(10) for t in range(6)]


def ranges(ids: list[int]) -> list[list[int]]:
    """[1, 2, 3, 7] -> [[1, 3], [7, 7]]"""
    out: list[list[int]] = []
    for i in ids:
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def run_chat(chat, sizes: tuple[int, int], embedder, cards) -> dict:
    big, small = sizes
    start = time.perf_counter()
    methods = {
        "normal": NormalWindow(chat, big),
        "prism": Prism(chat, big, embedder, writer=cards).replay(),
        "prism_small": Prism(chat, small, embedder, writer=cards).replay(),
        "search_small": PlainSearch(chat, small, embedder),
    }
    before, total = [], 0
    for t in chat.turns:
        before.append(total)
        total += t.tokens
    questions = []
    for q in chat.questions:
        if not q.evidence:                         # abstention questions, and one without labels
            continue
        results = {}
        for name, method in methods.items():
            r = method.ask(q)
            r["ids"] = ranges(r["ids"])
            results[name] = r
        questions.append({"id": q.id, "type": q.type, "evidence": list(q.evidence),
                          "age": [total - before[i] for i in q.evidence],       # tokens from there to the end
                          "evidence_tokens": [chat.turns[i].tokens for i in q.evidence], "results": results})
    info = {n: {"topics": methods[n].actions, "pages": len(methods[n].m.page_table._where), "refused": methods[n].refused,
                "own_seconds": round(methods[n].seconds, 2)} for n in ("prism", "prism_small")}
    return {"chat": chat.id, "turns": len(chat.turns), "tokens": total, "sizes": sizes, "info": info,
            "embedded": embedder.computed, "embedding_seconds": round(embedder.seconds, 1),
            "seconds": round(time.perf_counter() - start, 1), "questions": questions}


def run_realmem(chat, projects: list[str], embedder, cards) -> dict:
    """Questions are asked in the middle of the chat, exactly where RealMem has them."""
    start = time.perf_counter()
    found, info = {q.id: {} for q in chat.questions}, {}
    topics = []
    for size in REALMEM_SIZES:
        k = f"{size // 1000}k"
        new = Prism(chat, size, embedder, writer=cards).replay()
        old = Prism(chat, size, embedder, writer=cards, manager=old_manager()).replay()
        topics = new.topics()
        info |= {f"prism {k}": {"topics": new.actions, "refused": new.refused, "own_seconds": round(new.seconds, 2)},
                 f"prism before {k}": {"topics": old.actions, "refused": old.refused, "own_seconds": round(old.seconds, 2)}}
        normal, search = NormalWindow(chat, size), PlainSearch(chat, size, embedder, keep=4)
        for q in chat.questions:
            found[q.id] |= {f"normal {k}": normal.ask(q), f"prism before {k}": old.answers[q.id],
                            f"prism {k}": new.answers[q.id], f"search {k}": search.ask(q)}
    before, total = [], 0
    for t in chat.turns:
        before.append(total)
        total += t.tokens
    questions = [{"id": q.id, "type": q.type, "at": q.raw["at"], "evidence": list(q.evidence),
                  "age": [before[q.raw["at"]] - before[i] for i in q.evidence],
                  "results": {m: {**r, "ids": ranges(r["ids"])} for m, r in found[q.id].items()}} for q in chat.questions]
    return {"chat": chat.id, "turns": len(chat.turns), "tokens": total, "info": info, "projects": projects,
            "topics": topics, "turn_tokens": [t.tokens for t in chat.turns], "embedded": embedder.computed,
            "seconds": round(time.perf_counter() - start, 1), "questions": questions}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=CHATS)
    parser.add_argument("--chats", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--part", default="1/1")
    args = parser.parse_args()
    part, parts = map(int, args.part.split("/"))
    out = HERE / "data" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    todo = chats(args.dataset)[:args.chats or CHATS[args.dataset]]
    for n, item in enumerate(todo, 1):
        chat, projects = item if isinstance(item, tuple) else (item, None)
        file = out / f"{chat.id}.json"
        if file.exists() or n % parts != part % parts:
            continue
        embedder, cards = CachedGemma(chat.id, args.threads), CachedCards(chat.id)
        result = (run_realmem(chat, projects, embedder, cards) if projects
                  else run_chat(chat, SIZES[args.dataset], embedder, cards))
        result["cards"] = {"model": cards.model, "written": cards.written, "reused": cards.reused}
        embedder.close()
        unfinished = file.with_suffix(".part")
        unfinished.write_text(json.dumps(result), encoding="utf-8")
        unfinished.replace(file)
        print(f"{n}/{len(todo)} {chat.id}: {result['tokens']} tokens, {result['seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
