"""Questions where one of PRISM and plain search has everything needed and the other does not, with the text.

    python -B research/04-topic-loading/scripts/examples.py       saved answers only

Prints the text for reading. Writes only message numbers and scores to data/examples.json.
"""
import json

from check_test import PARTS, SIZES
from shared import DATA, HIGH_WATER

from common.cards import CachedCards  # noqa: E402
from common.data import realmem, realmem_facts, stretch  # noqa: E402
from common.decision import CachedDecider  # noqa: E402
from common.embed_cache import CachedGemma  # noqa: E402
from common.methods import PlainSearch, Prism, _end  # noqa: E402
from prism import ContextManager  # noqa: E402


def main() -> None:
    out = []
    for name, start, end in PARTS:
        whole, projects = realmem((name,))[0]
        chat = stretch(whole, start, end, realmem_facts(name))
        g = CachedGemma(whole.id)
        for size in SIZES:
            seen = {}

            class Watch(ContextManager):
                def _select_topics(self, msg, scores, action):
                    r = super()._select_topics(msg, scores, action)
                    seen[msg.content] = dict(scores), set(self._last_hits), {t.id: t.card.label for t in self.topics.all()}
                    return r

            run = Prism(chat, size, g, writer=CachedCards(chat.id), decider=CachedDecider(chat.id, offline=True),
                        manager=Watch, load_by_topic=True).replay()
            search = PlainSearch(chat, int(HIGH_WATER * size), g, keep=4)
            topics = run.topics()
            for q in chat.questions:
                facts, at = q.raw["facts"], q.raw["at"]
                if not facts or q.text not in seen or sum(t.tokens for t in chat.turns[:at]) <= HIGH_WATER * size:
                    continue
                mine, theirs = set(run.answers[q.id]["ids"]), set(search.ask(q)["ids"])
                if (set(facts) <= mine) == (set(facts) <= theirs):
                    continue
                scores, hits, labels = seen[q.text]
                ranked = {n: s for n, s in search.l3._page_scores(q.text).items() if search.groups[n][-1] < _end(chat, q)}
                order = sorted(ranked, key=lambda n: (-ranked[n], -n))
                row = {"question": q.id, "size": size, "better": "PRISM" if set(facts) <= mine else "search", "messages": []}
                print(f"\n{'=' * 100}\n{row['better']} better | {q.id} | window {size} | project {projects[start + at]}\nQUESTION: {q.text[:700]}")
                for i in facts:
                    n = next(n for n in ranked if i in search.groups[n])
                    order_t = sorted(scores, key=lambda t: -scores[t])
                    m = {"message": start + i, "in_prism": i in mine, "in_search": i in theirs, "search_rank": order.index(n) + 1,
                         "exchanges": len(order), "topic_rank": order_t.index(topics[i]) + 1, "topic_score": round(scores[topics[i]], 3),
                         "came_as_search_hit": run.page_of[i] in hits, "messages_ago": at - i}
                    row["messages"].append(m)
                    print(f"  NEEDED {m} topic '{labels[topics[i]]}'\n    {chat.turns[i].role}: {chat.turns[i].content[:900]}")
                print(f"  DATASET'S REPLY: {chat.turns[at + 1].content[:500]}")
                out.append(row)
    (DATA / "examples.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
