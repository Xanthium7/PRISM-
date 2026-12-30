"""Lin_Wanyu's card test without its last messages: the free limit ran out before the end. Saved answers only.

    python -B research/04-topic-loading/scripts/cards_preview.py

Old and new cards are both cut at the message where the new run stopped.
"""
import json

from shared import DATA, baselines, contexts, first_cards, records, topic_quality

from common import decision  # noqa: E402
from common.cards import CachedCards  # noqa: E402
from common.data import realmem, realmem_facts, stretch  # noqa: E402
from common.embed_cache import CachedGemma  # noqa: E402
from common.methods import Prism  # noqa: E402
from prism.deciders import gemini_decider, llm  # noqa: E402

NEW_PROMPT = llm.CARD_PROMPT
RULES = {k: getattr(gemini_decider, k) for k in ("WHERE", "SAME", "OLD", "NEW", "ANSWER")}
from rules_test import Answer, HitsFirst  # noqa: E402  (switches on the topic rules that did not help)

for k, v in RULES.items():
    setattr(gemini_decider, k, v)

NAME = "Lin_Wanyu"


class Saved(CachedCards):
    """Stops where a card is not saved, instead of asking Gemini."""

    def _get_client(self):
        raise KeyError("this card is not saved")

    def __init__(self, chat_id):
        super().__init__(chat_id, tries=1)


class Watched(decision.CachedDecider):
    def decide(self, open_topic, closed_topics, recent, new_msg):
        self.last = new_msg.content
        return super().decide(open_topic, closed_topics, recent, new_msg)


def main() -> None:
    whole, projects = realmem((NAME,))[0]
    full = stretch(whole, 0, 250, realmem_facts(NAME))
    g = CachedGemma(whole.id)

    def new(chat, size):
        llm.CARD_PROMPT = NEW_PROMPT
        d = Watched(full.id, offline=True)
        run = Prism(chat, size, g, writer=Saved(full.id), decider=d, load_by_topic=True)
        return d, run

    d, run = new(full, 8_000)
    try:
        run.replay()
        end = 250
    except (SystemExit, RuntimeError) as exc:
        end = max(i for i, m in enumerate(full.turns) if m.role == "user" and (m.content == d.last or m.content.startswith(d.last[:200])))
        print("stopped at message", end, "of 250:", str(exc)[:80])
    chat = stretch(whole, 0, end, realmem_facts(NAME))
    first = type("Chat", (), {"id": whole.id, "questions": chat.questions})
    out = {"chat": NAME, "messages": end, "topics": [], "questions": []}
    for size in (8_000, 16_000, 32_000):
        after = new(chat, size)[1].replay()
        first_cards()
        before = Prism(chat, size, g, writer=Saved(whole.id), decider=Answer(first), manager=HitsFirst).replay()
        out["questions"] += records(chat, size, baselines(chat, size, g) | {"old cards": contexts(before), "new cards": contexts(after)})
        if size == 8_000:
            out["topics"] = [{"cards": n, "returns": x.actions["return"], **topic_quality(chat, projects[:end], x.topics())}
                             for n, x in (("old", before), ("new", after))]
    (DATA / f"cards_preview_{NAME}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for t in out["topics"]:
        print(t)
    rows = [r for r in out["questions"] if r["after_limit"]]
    for kind in ("marks", "facts"):
        x = [r[kind] for r in rows if r[kind]]
        print(kind, len(x), {k: sum(r[k] for r in x) for k in x[0]},
              "new better", sum(r["new cards"] and not r["old cards"] for r in x), "worse", sum(r["old cards"] and not r["new cards"] for r in x))


if __name__ == "__main__":
    main()
