"""The first test: messages 0 to 250 of the two development chats. The design was made on these questions.

    python -B research/04-topic-loading/scripts/first_test.py       repeats it from saved answers, no request
"""
import dataclasses
import json

import shared
from shared import DATA, baselines, contexts, first_cards, records, topic_quality

from common.cards import CachedCards  # noqa: E402
from common.data import REALMEM_DEV, realmem, realmem_facts  # noqa: E402
from common.embed_cache import CachedGemma  # noqa: E402
from common.methods import PlainSearch, Prism, _end  # noqa: E402
from first_decider import EXCHANGE, LONG, MODEL, GeminiDecider, _cut  # noqa: E402
from prism import ContextManager  # noqa: E402
from prism.deciders.laya_decider import format_topic_card  # noqa: E402

first_cards()
GeminiDecider._wait_for = lambda self, size: (_ for _ in ()).throw(SystemExit("an answer is not saved"))
ASKED: dict[str, dict] = {}                       # question text -> {topic: can it answer?}


class Answer(GeminiDecider):
    """The first decider, plus "which topic can answer this" for the questions."""

    def __init__(self, chat):
        super().__init__(chat.id)
        self.questions = {q.text for q in chat.questions}

    def decide(self, open_topic, closed, recent, msg):
        d = super().decide(open_topic, closed, recent, msg)
        if msg.content in self.questions and open_topic is not None:
            ts = closed + [open_topic]
            latest = "\n".join(f"{m.role}: {_cut(m.content, EXCHANGE)}" for m in recent[-4:])
            text = ("Below are the topics of an earlier conversation, each with its summary and key facts. Decide which topics "
                    "can answer the user's new message.\n\nTOPICS\n"
                    + "\n\n".join(f"TOPIC t{t.id}: {format_topic_card(t.card)}" for t in ts)
                    + f"\n\nLATEST MESSAGES (topic t{open_topic.id})\n{latest}\n\nNEW USER MESSAGE\n{_cut(msg.content, LONG)}")
            asked = {f"t{t.id}": {"type": "noul", "instructions": f"Can topic t{t.id} ({t.card.label}) answer the user's new message, "
                                  "or give facts, decisions or preferences needed for a good answer?"} for t in ts}
            asked["which"] = {"type": "choice", "instructions": "Which of these topics can best answer the user's new message?",
                              "criteria": {**{f"t{t.id}": t.card.label for t in ts},
                                           "zz_none": "No topic holds anything useful for this message."}}
            a = self._ask({"model": MODEL, "input": text, "questions": asked})
            ASKED[msg.content] = {t.id: a[f"t{t.id}"]["noul"] for t in ts}
        return d


class Topics(ContextManager):
    """The design: topics by score, all their pages."""
    leave_by_same_score = True

    def _select_pages(self, msg, scores, action):
        query, _ = self._search(msg, action == "continue")
        self._last_hits, self._top_pages, order = set(), set(), []
        s = ASKED.get(msg.content, scores)
        for t in sorted(self.topics.all(), key=lambda t: (-s.get(t.id, 0), -t.id)):
            order += self._rank(query, [p for p in t.page_seqs if p != self._open_seq])
        return self._fit(order, msg)

    def _route(self, msg):
        scores = super()._route(msg)
        return scores | ASKED.get(msg.content, {}) if self.leave_by_same_score else scores


class TopicsOldLeaving(Topics):
    """As first built: pages came in by the new score but left by the old one."""
    leave_by_same_score = False


class PagesFirst(ContextManager):
    """Best-matching pages first, topics ignored."""

    def _select_pages(self, msg, scores, action):
        query, found = self._search(msg, action == "continue")
        self._last_hits, self._top_pages = set(found[:self.max_hits]), set()
        rest = self._rank(query, [p for t in self.topics.all() for p in t.page_seqs if p != self._open_seq])
        return self._fit(found + rest, msg)


class NoLoading(ContextManager):
    """Pages that left never come back."""

    def _select_pages(self, msg, scores, action):
        self._last_hits, self._top_pages = set(), set()
        return []


def counting(manager, count):
    class Counting(manager):
        def _pick_victim(self, scores, protected):
            v = super()._pick_victim(scores, protected)
            real = ASKED.get(getattr(self, "_text", None))
            if v is not None and real:
                pool = [p.topic_id for p in self.l1.pages() if p.seq not in protected and p.seq not in self._moved_this_turn]
                count["moved"] += 1
                count["from_lowest_topic"] += real.get(self.l1.get(v).topic_id, 0) <= min(real.get(t, 0) for t in pool)
            return v

        def prepare_context(self, text):
            self._text = text
            return super().prepare_context(text)
    return Counting


def reranked(chat, embedder, size: int) -> dict:
    """Plain search whose 40 best exchanges are sorted by Gemini Decision. No topics."""
    s, d, out = PlainSearch(chat, size, embedder, keep=4), GeminiDecider(chat.id + "-rerank"), {}
    turns = chat.turns
    for q in chat.questions:
        end = _end(chat, q)
        score = {n: x for n, x in s.l3._page_scores(q.text).items() if s.groups[n][-1] < end}
        order = sorted(score, key=lambda n: (-score[n], -n))
        shown = order[:40]
        text = "\n\n".join(f"EXCHANGE e{n}\n" + "\n".join(
            f"{turns[i].role}: {_cut(turns[i].content, 400 if turns[i].role == 'user' else 800)}" for i in s.groups[n])
            for n in sorted(shown))
        latest = "\n".join(f"{t.role}: {_cut(t.content, 600)}" for t in turns[max(0, end - 4):end])
        a = d._ask({"model": MODEL, "input": f"EARLIER EXCHANGES\n{text}\n\nLATEST MESSAGES\n{latest}\n\nNEW USER MESSAGE\n{_cut(q.text, 3000)}",
                    "questions": {f"e{n}": {"type": "noul", "instructions": f"Is information from earlier exchange e{n} needed to answer the new user message?"} for n in shown}})
        last = [n for n in sorted(score) if s.groups[n][-1] >= end - 4]
        room, kept = int(size) - max(1, len(q.text) // 4), []
        for n in last + [n for n in sorted(shown, key=lambda n: -a[f"e{n}"]["noul"]) + order[40:] if n not in last]:
            need = sum(turns[i].tokens for i in s.groups[n])
            if need > room:
                break
            room -= need
            kept += s.groups[n]
        out[q.id] = kept
    return out


def main() -> None:
    out = {"questions": [], "topics": [], "removal": [], "marks": []}
    for name in REALMEM_DEV:
        whole, projects = realmem((name,))[0]
        facts = realmem_facts(name)
        size_of = {}
        for t, p in zip(whole.turns, projects):
            size_of[p] = size_of.get(p, 0) + t.tokens
        size_of.pop("Enhanced", None)
        chat = dataclasses.replace(whole, turns=whole.turns[:250],
                                   questions=[q for q in whole.questions if q.raw["at"] < 250])
        for q in whole.questions:
            q.raw["facts"] = facts[q.raw["at"]]
        same = lambda qs: sum(q.raw["facts"] is not None and set(q.raw["facts"]) == set(q.evidence) for q in qs)
        out["marks"].append({"chat": name, "questions": len(whole.questions), "marks_right": same(whole.questions),
                             "corrected": sum(q.raw["facts"] is not None for q in whole.questions),
                             "first_part": len(chat.questions), "first_part_right": same(chat.questions),
                             "first_part_corrected": sum(q.raw["facts"] is not None for q in chat.questions),
                             "project_tokens": size_of})
        g = CachedGemma(chat.id)
        run = lambda size, manager, decider: Prism(chat, size, g, writer=CachedCards(chat.id), decider=decider, manager=manager).replay()
        for size in (8_000, 16_000, 32_000):
            results = baselines(chat, size, g)
            old = run(size, ContextManager, None)
            results["old picker, old loading"] = contexts(old)
            results["Decision, old loading"] = contexts(run(size, ContextManager, Answer(chat)))
            for label, manager in (("same score", Topics), ("old score", TopicsOldLeaving)):
                count = {"moved": 0, "from_lowest_topic": 0}
                r = run(size, counting(manager, count), Answer(chat))
                out["removal"].append({"chat": name, "size": size, "leaving_by": label, **count})
                if manager is Topics:
                    results["Decision, whole topics"] = contexts(r)
                    new = r
            results["Decision, no loading"] = contexts(run(size, NoLoading, Answer(chat)))
            if size == 8_000:
                results["old picker, best pages first"] = contexts(run(size, PagesFirst, None))
                results["Decision, best pages first"] = contexts(run(size, PagesFirst, Answer(chat)))
                full = PlainSearch(chat, size, g, keep=4)
                results["search, 100% of window"] = {q.id: full.ask(q)["ids"] for q in chat.questions}
                results["search + Decision, 100% of window"] = reranked(chat, g, size)
                out["topics"] += [{"chat": name, "picker": p, **topic_quality(chat, projects, r.topics())}
                                  for p, r in (("old picker", old), ("Decision", new))]
            out["questions"] += records(chat, size, results)
            print(name, size, "done", flush=True)
    DATA.mkdir(exist_ok=True)
    (DATA / "first_test.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
