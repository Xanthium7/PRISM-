"""Why did the design miss something in the check test? Uses saved answers only. Writes data/misses.json.

    python -B research/04-topic-loading/scripts/misses.py
"""
import json

from check_test import PARTS, SIZES
from shared import DATA, HIGH_WATER

from common.cards import CachedCards  # noqa: E402
from common.data import realmem, realmem_facts, stretch  # noqa: E402
from common.decision import CachedDecider  # noqa: E402
from common.embed_cache import CachedGemma  # noqa: E402
from common.methods import Prism  # noqa: E402
from prism import ContextManager  # noqa: E402


def main() -> None:
    out = []
    for name, start, end in PARTS:
        whole, projects = realmem((name,))[0]
        chat = stretch(whole, start, end, realmem_facts(name))
        projects = projects[start:end]
        g = CachedGemma(whole.id)
        for size in SIZES:
            seen = {}

            class Watch(ContextManager):
                def _select_topics(self, msg, scores, action):
                    seen[msg.content] = {t.id: (scores.get(t.id, 0.0), sum(self._page(s).tokens for s in t.page_seqs))
                                         for t in self.topics.all()}
                    return super()._select_topics(msg, scores, action)

            run = lambda **how: Prism(chat, size, g, writer=CachedCards(chat.id), decider=CachedDecider(chat.id, offline=True), **how).replay()
            new, old = run(manager=Watch, load_by_topic=True, max_hits=0), run(manager=ContextManager)
            topics = new.topics()
            for q in chat.questions:
                facts = q.raw["facts"]
                if not facts or q.text not in seen or sum(t.tokens for t in chat.turns[:q.raw["at"]]) <= HIGH_WATER * size:
                    continue
                for i in sorted(set(facts) - set(new.answers[q.id]["ids"])):
                    s, tid = seen[q.text], topics[i]
                    order = sorted(s, key=lambda t: (-s[t][0], -t))
                    out.append({"question": q.id, "size": size, "message": i, "rank": order.index(tid) + 1, "topics": len(order),
                                "score": s[tid][0], "topic_tokens": s[tid][1],
                                "tokens_of_higher_topics": sum(s[t][1] for t in order[:order.index(tid)]),
                                "same_project": projects[i] == projects[q.raw["at"]],
                                "old_loading_had_it": i in old.answers[q.id]["ids"]})
    (DATA / "misses.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
