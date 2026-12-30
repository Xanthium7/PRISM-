"""Used by both tests: which needed messages are in the context, for every method and question."""
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(__file__).resolve().parents[1] / "data"
sys.path[:0] = [str(ROOT), str(ROOT / "tests" / "Evaluation")]

from common.methods import NormalWindow, PlainSearch  # noqa: E402

def clearer_rules() -> None:
    """The broader topic rules that were tested and not kept."""
    from prism.deciders import gemini_decider as d
    d.WHERE = ("Which topic does the user's new message belong to? A topic is one project or goal, such as planning one trip or "
             "following one fitness plan. All steps, details and problems of that project belong to the same topic.")
    d.SAME = ("It is about the same project or goal as the current topic, even if it is a new step or detail. "
            "Also choose this for short replies such as \"yes\" or \"continue\".")
    d.OLD = ("It is about the same project or goal as old topic {t}: {label}, even if it asks about a different part "
           "or a long time has passed.")
    d.NEW = ("It is about a project or goal that no topic above covers. "
           "Do not choose this only because the message is about a new detail.")


HIGH_WATER = 0.85                                 # PRISM keeps the rest free for the reply


def baselines(chat, size: int, embedder) -> dict:
    """{method: {question id: ids of the messages in the context}}"""
    normal, search = NormalWindow(chat, size), PlainSearch(chat, int(HIGH_WATER * size), embedder, keep=4)
    return {"normal": {q.id: normal.ask(q)["ids"] for q in chat.questions},
            "search": {q.id: search.ask(q)["ids"] for q in chat.questions}}


def contexts(run) -> dict:
    return {i: a["ids"] for i, a in run.answers.items()}


def records(chat, size: int, results: dict) -> list[dict]:
    """One row per question. marks: RealMem's own places. facts: the corrected ones, None if unknown."""
    before, total = [], 0
    for t in chat.turns:
        before.append(total)
        total += t.tokens
    rows = []
    for q in chat.questions:
        facts, at = q.raw.get("facts"), q.raw["at"]
        rows.append({"question": q.id, "size": size, "history": before[at], "after_limit": before[at] > HIGH_WATER * size,
                     "marks": {m: set(q.evidence) <= set(r[q.id]) for m, r in results.items()},
                     "facts": facts and {m: set(facts) <= set(r[q.id]) for m, r in results.items()}})
    return rows


def topic_quality(chat, projects: list[str], topics: list[int]) -> dict:
    """In tokens: how much of a topic comes from one project, and how much of a project is in one topic."""
    by_topic, by_project = defaultdict(Counter), defaultdict(Counter)
    for turn, p, t in zip(chat.turns, projects, topics):
        by_topic[t][p] += turn.tokens
        by_project[p][t] += turn.tokens
    by_project.pop("Enhanced", None)              # RealMem's unrelated conversations
    share = lambda x: sum(max(c.values()) for c in x.values()) / sum(sum(c.values()) for c in x.values())
    return {"topics": len(by_topic), "one_project_per_topic": share(by_topic), "project_in_one_topic": share(by_project)}
