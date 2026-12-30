"""Do cards that keep the whole topic help? Messages 0 to 250 of a development chat, with the first topic rules.

    python -B research/04-topic-loading/scripts/cards_test.py Lin_Wanyu        (and Kenta_Tanaka; both may run at once)

Compared with "first rules" in data/rules_*.json. Sends the messages to Gemini the first time, then uses saved
answers. Rule for the result: rule.md
"""
import json
import sys

from shared import DATA, contexts, records, topic_quality

from common import decision  # noqa: E402
from common.cards import CachedCards  # noqa: E402
from common.data import realmem, realmem_facts, stretch  # noqa: E402
from common.embed_cache import CachedGemma  # noqa: E402
from common.methods import Prism  # noqa: E402

decision.TOKENS_PER_MINUTE = 24_000               # half of the free limit, for two chats at once


def main(name: str) -> None:
    whole, projects = realmem((name,))[0]
    chat = stretch(whole, 0, 250, realmem_facts(name))
    g, decider, cards = CachedGemma(whole.id), decision.CachedDecider(chat.id), CachedCards(chat.id)
    out = {"chat": name, "questions": []}
    for size in (8_000, 16_000, 32_000):
        run = Prism(chat, size, g, writer=cards, decider=decider, load_by_topic=True).replay()
        out["questions"] += records(chat, size, {"fuller cards": contexts(run)})
        if size == 8_000:
            texts = [t.card.as_text() for t in run.m.topics.all() if t.card.covered_through >= 0]
            out |= {"topics": topic_quality(chat, projects[:250], run.topics()), "returns": run.actions["return"],
                    "topic_of_message": run.topics(), "card_tokens": [len(t) // 4 for t in texts]}
        print(name, size, decider.asked, "requests", decider.tokens, "tokens", cards.written, "new cards", flush=True)
    (DATA / f"cards_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
