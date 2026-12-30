"""Do clearer rules for same / old / new topic keep a project together? Messages 0 to 250 of a development chat.

    python -B research/04-topic-loading/scripts/rules_test.py Lin_Wanyu        (and Kenta_Tanaka; both may run at once)

Sends the messages to Gemini the first time, then uses saved answers. Rule for the result: rule.md
"""
import json
import sys

from shared import DATA, baselines, clearer_rules, contexts, records, topic_quality

from common import decision  # noqa: E402
from common.cards import CachedCards  # noqa: E402
from common.data import realmem, realmem_facts, stretch  # noqa: E402
from common.embed_cache import CachedGemma  # noqa: E402
from common.methods import Prism  # noqa: E402
from first_test import Answer, Topics  # noqa: E402

clearer_rules()
decision.TOKENS_PER_MINUTE = 24_000               # half of the free limit, for two chats at once


class HitsFirst(Topics):
    """The first decider's topics with the loading order used now."""

    def _select_pages(self, msg, scores, action):
        hits = self._search(msg, action == "continue")[1][:self.max_hits]
        fit = self._fit
        self._fit = lambda order, m: fit(hits + order, m)
        try:
            return super()._select_pages(msg, scores, action)
        finally:
            del self._fit


def main(name: str) -> None:
    whole, projects = realmem((name,))[0]
    chat = stretch(whole, 0, 250, realmem_facts(name))
    g, decider = CachedGemma(whole.id), decision.CachedDecider(chat.id)
    out = {"chat": name, "topics": [], "questions": []}
    first = type("Chat", (), {"id": whole.id, "questions": chat.questions})
    for size in (8_000, 16_000, 32_000):
        old = Prism(chat, size, g, writer=CachedCards(whole.id), decider=Answer(first), manager=HitsFirst).replay()
        new = Prism(chat, size, g, writer=CachedCards(chat.id), decider=decider, load_by_topic=True).replay()
        out["questions"] += records(chat, size, baselines(chat, size, g) | {"first rules": contexts(old), "new rules": contexts(new)})
        if size == 8_000:
            out["topics"] = [{"rules": r, "returns": x.actions["return"], **topic_quality(chat, projects[:250], x.topics())}
                             for r, x in (("first", old), ("new", new))]
            out["new_rules_topic_of_message"] = new.topics()
        print(name, size, decider.asked, "requests", decider.tokens, "tokens", flush=True)
    (DATA / f"rules_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
