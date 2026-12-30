"""Topic picking with Gemini Decision: one request per user message that holds every topic card.

It answers two things at once:
  where    go on with the current topic, return to an old one, or start a new one (one choice)
  t<id>    can this topic answer the message? (a probability for each topic, the current one included)
Use it as segmenter and router, with ContextManager(load_by_topic=True).

The topic cards and the latest messages are sent to Google. On the free tier Google may use them.
Why it works this way: research/04-topic-loading/report.md
"""
from __future__ import annotations

import os
import time

from ..models import Message, Topic
from .interfaces import SegmentDecision
from .laya_decider import format_topic_card

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
MODEL = "gemini-decision-2"
MAX_MESSAGE_CHARS = 3000            # kept of the new message
MAX_RECENT_CHARS = 600              # kept of each of the latest messages
# A choice may have 255 options, and two of them are "current" and "new".
MAX_OLD_TOPICS = 253

INTRO = ("A user and an assistant talk about several separate subjects. Below are the topics of their conversation, "
         "each with its summary and key facts, and then the user's new message.")
WHERE = ("Which topic does the user's new message belong to? A topic is one project or goal, such as planning one trip or "
         "following one fitness plan. All steps, details and problems of that project belong to the same topic.")
SAME = ("It is about the same project or goal as the current topic, even if it is a new step or detail. "
        "Also choose this for short replies such as \"yes\" or \"continue\".")
OLD = ("It is about the same project or goal as old topic {t}: {label}, even if it asks about a different part "
       "or a long time has passed.")
NEW = ("It is about a project or goal that no topic above covers. "
       "Do not choose this only because the message is about a new detail.")
ANSWER = ("Can topic {t} answer the user's new message, or does it hold facts, decisions or preferences "
          "needed for a good answer?")


class DecisionError(RuntimeError):
    """Gemini Decision gave no answer."""


def _cut(text: str, n: int) -> str:
    """The beginning and the end, because a question often stands at the end."""
    return text if len(text) <= n else f"{text[:n * 2 // 3]} ... {text[-(n // 3):]}"


class GeminiDecider:
    """Segmenter and router in one: the router uses the answers the segmenter got for the same message."""

    def __init__(self, model: str = MODEL, api_key: str | None = None, tries: int = 3, timeout: float = 30):
        self.model, self.tries, self.timeout = model, tries, timeout
        self._api_key, self._http = api_key, None
        self.last_scores: dict[str, float] = {}        # probabilities behind the last decision, for logs
        self._scores: dict[int, float] = {}

    def decide(self, open_topic: Topic | None, closed_topics: list[Topic], recent: list[Message],
               new_msg: Message) -> SegmentDecision:
        self._scores, self.last_scores = {}, {}
        if open_topic is None:
            return SegmentDecision("new")
        # With more topics than one request can hold, those used last are kept. The others score 0.
        old = sorted(closed_topics, key=lambda t: max(t.page_seqs, default=-1))[-MAX_OLD_TOPICS:]
        answers = self._request(self._body(open_topic, old, recent, new_msg))
        self._scores = {t.id: 0.0 for t in closed_topics} | {t.id: answers[f"t{t.id}"]["noul"] for t in [*old, open_topic]}
        where = answers["where"]
        self.last_scores = where["probabilities"]
        if where["choice"] in ("current", "new"):
            return SegmentDecision("continue" if where["choice"] == "current" else "new", confidence=where["confidence"])
        return SegmentDecision("return", int(where["choice"][1:]), where["confidence"])

    def score(self, topics: list[Topic], recent: list[Message], new_msg: Message) -> dict[int, float]:
        """A topic that was only just started has no score."""
        return {t.id: self._scores[t.id] for t in topics if t.id in self._scores}

    def _body(self, open_topic: Topic, old: list[Topic], recent: list[Message], new_msg: Message) -> dict:
        old = sorted(old, key=lambda t: t.id)
        cards = "\n\n".join(f"TOPIC t{t.id}: {format_topic_card(t.card)}" for t in old)
        latest = "\n".join(f"{m.role}: {_cut(m.content, MAX_RECENT_CHARS)}" for m in recent[-4:])
        text = (f"{INTRO}\n\nOLD TOPICS\n{cards or '(none)'}\n\n"
                f"CURRENT TOPIC t{open_topic.id}: {format_topic_card(open_topic.card)}\n"
                f"Its latest messages:\n{latest}\n\nNEW USER MESSAGE\n{_cut(new_msg.content, MAX_MESSAGE_CHARS)}")
        options = {"current": SAME, "new": NEW, **{f"t{t.id}": OLD.format(t=f"t{t.id}", label=t.card.label) for t in old}}
        return {"model": self.model, "input": text, "questions": {
            "where": {"type": "choice", "instructions": WHERE, "criteria": options},
            **{f"t{t.id}": {"type": "noul", "instructions": ANSWER.format(t=f"t{t.id}")} for t in [*old, open_topic]}}}

    def _request(self, body: dict) -> dict:
        """The answers, by question. Nothing of the conversation has changed yet if this fails."""
        problem = ""
        for n in range(self.tries):
            if n:
                time.sleep(2 ** n)
            status, reply = self._post(body)
            if status == 200:
                return reply["answers"]
            problem = f"{status}: {str(reply)[:300]}"
            if status in (400, 401, 402, 403, 404):    # trying again cannot help
                break
        raise DecisionError(f"Gemini Decision did not answer ({problem})")

    def _post(self, body: dict) -> tuple[int, dict | str]:
        """(HTTP status, reply). Status 0 means there was no connection."""
        import httpx                                   # installed with google-genai
        if self._http is None:
            self._http = httpx.Client(headers={"x-goog-api-key": self._key()}, timeout=self.timeout)
        try:
            r = self._http.post(URL, json=body)
        except httpx.TransportError as exc:
            return 0, str(exc)
        return r.status_code, r.json() if r.status_code == 200 else r.text

    def _key(self) -> str:
        if self._api_key is None and "GEMINI_API_KEY" not in os.environ:
            from dotenv import load_dotenv
            load_dotenv()
        key = self._api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise DecisionError("Set GEMINI_API_KEY to use Gemini Decision.")
        return key


__all__ = ["DecisionError", "GeminiDecider"]
