"""Test 1: is the message that holds the answer still in the context? No chat model is used.

    python -B tests/Evaluation/01_context_clipping/run.py beam          10 BEAM chats, 128k window
    python -B tests/Evaluation/01_context_clipping/run.py longmemeval   LongMemEval chats, 32k window
    options: --chats N   how many chats        --threads N   processor threads for the embedding model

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

from common.data import beam, longmemeval  # noqa: E402
from common.embed_cache import CachedGemma  # noqa: E402
from common.methods import NormalWindow, PlainSearch, Prism  # noqa: E402

SIZES = {"beam": (128_000, 32_000), "longmemeval": (32_000, 8_000)}


def chats(name: str) -> list:
    if name == "beam":
        found = beam("500K")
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


def run_chat(chat, sizes: tuple[int, int], embedder) -> dict:
    big, small = sizes
    start = time.perf_counter()
    methods = {
        "normal": NormalWindow(chat, big),
        "prism": Prism(chat, big, embedder).replay(),
        "prism_small": Prism(chat, small, embedder).replay(),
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=SIZES)
    parser.add_argument("--chats", type=int)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    out = HERE / "data" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    todo = chats(args.dataset)[:args.chats or (10 if args.dataset == "beam" else 60)]
    for n, chat in enumerate(todo, 1):
        file = out / f"{chat.id}.json"
        if file.exists():
            continue
        embedder = CachedGemma(chat.id, args.threads)
        result = run_chat(chat, SIZES[args.dataset], embedder)
        embedder.close()
        part = file.with_suffix(".part")
        part.write_text(json.dumps(result), encoding="utf-8")
        part.replace(file)
        print(f"{n}/{len(todo)} {chat.id}: {result['tokens']} tokens, {result['seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
