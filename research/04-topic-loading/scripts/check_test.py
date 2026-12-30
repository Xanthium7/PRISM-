"""The check test: parts of the two development chats that were not used to make the design.

    python -B research/04-topic-loading/scripts/check_test.py       about 40 minutes the first time, then from saved answers

Sends the text of these two chats to Gemini (cards: Flash-Lite, topics: Decision). Needs GEMINI_API_KEY.
"""
import json
import sys
import time

from shared import DATA, baselines, contexts, first_rules, records, topic_quality

from common.cards import CachedCards  # noqa: E402
from common.data import realmem, realmem_facts, stretch  # noqa: E402
from common.decision import CachedDecider  # noqa: E402
from common.embed_cache import CachedGemma  # noqa: E402
from common.methods import Prism  # noqa: E402

PARTS = (("Lin_Wanyu", 850, 1250), ("Kenta_Tanaka", 950, 1250))
SIZES = (8_000, 16_000, 32_000)
first_rules()


def main() -> None:
    for name, start, end in PARTS:
        file = DATA / f"check_{name}.json"
        if file.exists():
            continue
        begun = time.monotonic()
        whole, projects = realmem((name,))[0]
        chat = stretch(whole, start, end, realmem_facts(name))
        projects = projects[start:end]
        out = {"chat": name, "messages": [start, end], "tokens": chat.tokens, "topics": [], "questions": []}
        g, decider = CachedGemma(whole.id), CachedDecider(chat.id)
        for size in SIZES:
            cards = CachedCards(chat.id)
            run = lambda **how: Prism(chat, size, g, writer=cards, **how).replay()
            old = run()
            new = run(decider=decider, load_by_topic=True, max_hits=0)      # 0: the design as it was then
            results = baselines(chat, size, g) | {
                "old picker, old loading": contexts(old), "Decision, old loading": contexts(run(decider=decider)),
                "Decision, whole topics": contexts(new)}
            out["questions"] += records(chat, size, results)
            out["topics"] += [{"size": size, "picker": p, "refused": len(r.refused), **topic_quality(chat, projects, r.topics())}
                              for p, r in (("old picker", old), ("Decision", new))]
            print(f"{name} {size}: {(time.monotonic() - begun) / 60:.1f} min, {decider.asked} requests, "
                  f"{decider.tokens} tokens, {cards.written} new cards", flush=True)
        out |= {"requests": decider.asked, "request_tokens": decider.tokens, "minutes": round((time.monotonic() - begun) / 60, 1)}
        file.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
