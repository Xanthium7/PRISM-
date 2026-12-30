"""If Gemini fails, a test must stop with an error. It may never go on with a missing card or topic decision.

    python -B tests/Evaluation/test_errors.py       offline
"""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]

from common import cards, decision  # noqa: E402
from prism import DecisionError, GeminiCardWriter, Message, PageBlock, Topic, TopicCard  # noqa: E402

GOOD = '{"label": "a", "description": "b", "key_facts": [], "entities": []}'
PAGE = [PageBlock(0, 1, [Message("user", "hello")])]


class Errors(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.log = io.StringIO()
        for p in (patch.object(cards, "CACHE", Path(folder.name)), patch.object(decision, "CACHE", Path(folder.name)),
                  patch("time.sleep"), contextlib.redirect_stderr(self.log)):
            p.__enter__()
            self.addCleanup(p.__exit__, None, None, None)

    def write(self, replies):
        writer = cards.CachedCards("x", tries=3)
        self.addCleanup(writer._db.close)
        with patch.object(GeminiCardWriter, "_call_llm", side_effect=replies):
            return writer, writer.write(TopicCard("old"), PAGE)

    def test_card_timeouts_stop_the_test(self):
        with self.assertRaisesRegex(SystemExit, "did not write a card: TimeoutError"):
            self.write([TimeoutError("no reply")] * 3)
        self.assertEqual(self.log.getvalue().count("failed"), 3, "every failed attempt is shown")

    def test_a_card_that_works_later_is_used(self):
        writer, card = self.write([TimeoutError("no reply"), GOOD])
        self.assertEqual((card.label, writer.failed), ("a", 1))

    def test_a_broken_card_is_not_accepted(self):
        with self.assertRaises(SystemExit):
            self.write(['{"label": "a"}'] * 3)

    def test_decision_failures_stop_the_test(self):
        d = decision.CachedDecider("x", tries=3)
        self.addCleanup(d._db.close)
        with patch("prism.GeminiDecider._post", return_value=(0, "timed out")), self.assertRaises(DecisionError):
            d.decide(Topic(1, TopicCard("a"), [0]), [], [], Message("user", "x"))
        self.assertEqual(d.failed, 3)


if __name__ == "__main__":
    unittest.main()
