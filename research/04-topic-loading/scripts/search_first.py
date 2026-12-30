"""The best search hits first, then whole topics. Saved answers only, on the questions of the check test,
which therefore can no longer prove anything about this version. Writes data/search_first.json.

    python -B research/04-topic-loading/scripts/search_first.py
"""
import json
import sys

from check_test import PARTS, SIZES
from shared import DATA, baselines, contexts, records

from common.cards import CachedCards  # noqa: E402
from common.data import realmem, realmem_facts, stretch  # noqa: E402
from common.decision import CachedDecider  # noqa: E402
from common.embed_cache import CachedGemma  # noqa: E402
from common.methods import Prism  # noqa: E402

HITS = (0, 1, 3, 5, 10)


def main(name: str) -> None:
    start, end = next((s, e) for n, s, e in PARTS if n == name)
    chat = stretch(realmem((name,))[0][0], start, end, realmem_facts(name))
    g, rows = CachedGemma(f"realmem-{name}"), []
    run = lambda **how: Prism(chat, size, g, writer=CachedCards(chat.id), decider=CachedDecider(chat.id, offline=True), **how).replay()
    for size in SIZES:
        results = baselines(chat, size, g) | {"Decision, old loading": contexts(run())}
        results |= {f"{n} hits, then topics": contexts(run(load_by_topic=True, max_hits=n)) for n in HITS}
        rows += records(chat, size, results)
    (DATA / f"search_first_{name}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
