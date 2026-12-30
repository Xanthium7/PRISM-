"""Gemini Decision as topic picker, and loading whole topics. Offline: no request is sent.

    python -B -m unittest tests.test_gemini_decider
"""
import http.server
import threading
import unittest
import unittest.mock

from prism import (L1, L2, L3, ContextManager, DecisionError, GeminiCardWriter, GeminiDecider, Message, PageTable,
                   SegmentDecision, Topic, TopicCard, TopicTable)
from prism.deciders import gemini_decider
from tests.keywords import KeywordCardWriter
from tests.test_l3 import words_embedder


class Answers(GeminiDecider):
    """Replies with fixed answers and remembers the requests."""

    def __init__(self, where="current", scores=None, statuses=()):
        super().__init__(api_key="test")
        self.where, self.given, self.statuses, self.sent = where, scores or {}, list(statuses), []

    def _post(self, body):
        self.sent.append(body)
        status = self.statuses.pop(0) if self.statuses else 200
        if status != 200:
            return status, "problem"
        noul = {q: {"noul": self.given.get(q, 0.1)} for q in body["questions"] if q != "where"}
        return 200, {"answers": {"where": {"choice": self.where, "confidence": 0.9, "probabilities": {self.where: 0.9}}, **noul}}


def topic(tid, pages=(), is_open=False):
    return Topic(tid, TopicCard(f"subject {tid}", key_facts=[f"fact {tid}"]), list(pages) or [tid], is_open)


class DeciderTests(unittest.TestCase):
    def test_every_topic_is_in_one_request_and_gets_a_score(self):
        d = Answers("t2", {"t1": 0.2, "t2": 0.8, "t9": 0.4})
        got = d.decide(topic(9, is_open=True), [topic(1), topic(2)], [Message("user", "earlier")], Message("user", "hello"))
        self.assertEqual((got.action, got.topic_id, got.confidence), ("return", 2, 0.9))
        self.assertEqual(len(d.sent), 1)
        for text in ("fact 1", "fact 2", "fact 9", "earlier", "hello"):
            self.assertIn(text, d.sent[0]["input"])
        rules = d.sent[0]["questions"]["where"]["criteria"]
        self.assertEqual(list(rules), ["current", "new", "t1", "t2"])
        self.assertIn("t2: subject 2", rules["t2"])
        topics = [topic(i) for i in (1, 2, 9, 10)]
        self.assertEqual(d.score(topics, [], Message("user", "hello")), {1: 0.2, 2: 0.8, 9: 0.4}, "10 was just started")
        self.assertEqual(len(d.sent), 1, "scoring asks nothing more")

    def test_current_new_and_first_message(self):
        for where, action in (("current", "continue"), ("new", "new")):
            self.assertEqual(Answers(where).decide(topic(9), [topic(1)], [], Message("user", "x")).action, action)
        d = Answers()
        self.assertEqual(d.decide(None, [], [], Message("user", "x")).action, "new")
        self.assertEqual((d.sent, d.score([topic(1)], [], Message("user", "x"))), ([], {}))

    def test_more_topics_than_fit_keeps_those_used_last(self):
        d = Answers()
        old = [topic(i, [1000 if i == 1 else i]) for i in range(1, 301)]
        d.decide(topic(999), old, [], Message("user", "x"))
        options = d.sent[0]["questions"]["where"]["criteria"]
        self.assertEqual(len(options), 255)
        self.assertIn("t1", options)
        self.assertNotIn("t2", options)
        self.assertEqual(d.score(old, [], Message("user", "x"))[2], 0.0)

    def test_errors(self):
        with unittest.mock.patch.object(gemini_decider.time, "sleep"):
            busy = Answers(statuses=[503, 0])
            self.assertEqual(busy.decide(topic(9), [], [], Message("user", "x")).action, "continue")
            for statuses, sent in (([402], 1), ([503] * 5, 3)):
                d = Answers(statuses=statuses)
                with self.assertRaises(DecisionError):
                    d.decide(topic(9), [], [], Message("user", "x"))
                self.assertEqual(len(d.sent), sent)


class CardWriterTests(unittest.TestCase):
    def test_requests_have_a_time_limit(self):
        with unittest.mock.patch("google.genai.Client") as client:
            GeminiCardWriter(api_key="test", auto_load_env=False, timeout=7)._get_client()
            GeminiCardWriter(api_key="test", auto_load_env=False)._get_client()
        limits = [c.kwargs["http_options"]["timeout"] for c in client.call_args_list]
        self.assertEqual(limits, [7_000, 120_000])


class Script:
    """Segmenter and router: {user text: (where, {topic: score})}"""

    def __init__(self, plan):
        self.plan, self.now = plan, {}

    def decide(self, open_topic, closed, recent, msg):
        where, self.now = self.plan.get(msg.content.split()[0], ("continue", {}))
        return SegmentDecision("return", where) if isinstance(where, int) else SegmentDecision(where)

    def score(self, topics, recent, msg):
        return {t.id: self.now[t.id] for t in topics if t.id in self.now}


def chat(plan, size=200, **settings):
    s = Script(plan)
    m = ContextManager(l1=L1(size), l2=L2(), topics=TopicTable(), page_table=PageTable(), segmenter=s, router=s,
                       card_writer=KeywordCardWriter(), l3=L3(embedder=words_embedder), load_by_topic=True,
                       protect_recent_pages=1, max_page_tokens=30, **settings)

    def turn(text, words=0):
        return m.prepare_context(text + " " + "word " * words) and m
    return m, turn


def topics_in_l1(m):
    return {p.topic_id for p in m.l1.pages()}


class Flaky(KeywordCardWriter):
    """Fails while `down` is set."""
    down, tries = False, 0

    def write(self, old_card, pages):
        self.tries += 1
        if self.down:
            raise TimeoutError("no reply")
        return super().write(old_card, pages)


class LateCardTests(unittest.TestCase):
    def setUp(self):
        self.m, self.turn = chat({"a": ("new", {}), "b": ("new", {}), "c": ("new", {}), "back": (1, {1: 0.9})}, 1000)
        self.w = self.m.card_writer = Flaky()

    def test_chat_goes_on_and_the_card_is_written_with_the_next_message(self):
        self.turn("a alpha")
        self.turn("b beta")
        self.w.down = True
        with self.assertLogs("prism.context_manager", "WARNING"):
            self.turn("back to alpha")
        self.assertEqual(self.m.open_topic_id, 1, "the return is kept, nothing has to be sent again")
        self.assertTrue(any("CARD NOT WRITTEN for topic 2" in e for e in self.m.events))
        self.assertEqual(self.m.topics.get(2).card.covered_through, -1)
        self.w.down = False
        self.turn("hello")
        self.assertEqual(self.m.topics.get(2).card.covered_through, 1)

    def test_attempts_get_rarer_during_an_outage(self):
        self.turn("a alpha")
        self.w.down = True
        with self.assertLogs("prism.context_manager", "WARNING"):
            self.turn("b beta")
            tried = []
            for _ in range(12):
                before = self.w.tries
                self.turn("hello")
                tried.append(self.w.tries - before)
        self.assertEqual(tried, [1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0])

    def test_every_late_card_is_written_in_the_end(self):
        self.turn("a alpha")
        self.w.down = True
        with self.assertLogs("prism.context_manager", "WARNING"):
            self.turn("b beta")
            self.turn("c gamma")
        self.w.down = False
        for _ in range(8):
            self.turn("hello")
        self.assertTrue(all(t.card.covered_through >= 0 for t in self.m.topics.closed_topics()))

    def test_a_stop_signal_is_not_swallowed(self):
        self.turn("a alpha")
        self.m.card_writer.write = lambda *a: (_ for _ in ()).throw(SystemExit("stop"))
        with self.assertRaises(SystemExit):
            self.turn("b beta")


class LoadingTests(unittest.TestCase):
    def fill(self, last, size=200, **settings):
        """Four topics of about 50 tokens, then the message "ask". Without search hits, unless asked for:
        the filler words match everything, and these tests are about the topics."""
        settings.setdefault("max_hits", 0)
        m, turn = chat({"a": ("new", {}), "b": ("new", {}), "c": ("new", {}), "d": ("new", {}), "ask": last}, size, **settings)
        for name in "abcd":
            turn(name, 39)
        return m, turn

    def test_nothing_moves_while_everything_fits(self):
        m, turn = self.fill(("continue", {1: 0.9, 2: 0.1, 3: 0.1, 4: 0.0}), size=1000)
        turn("ask")
        self.assertEqual((len(m.l2), m._last_needed), (0, []))
        self.assertEqual(topics_in_l1(m), {1, 2, 3, 4})

    def test_best_topic_is_loaded_although_l1_is_below_the_limit(self):
        m, turn = self.fill(("new", {1: 0.9, 2: 0.0, 3: 0.1, 4: 0.2}))
        self.assertTrue(m.l2.has(0))
        self.assertLess(m.l1.utilization(), m.l1.high_water, "there is room, yet topic 1 is missing")
        turn("ask")
        self.assertIn(1, topics_in_l1(m))
        self.assertNotIn(2, topics_in_l1(m), "the lowest topic makes room")

    def test_order_follows_the_scores_not_the_search(self):
        m, turn = self.fill(("new", {1: 0.2, 2: 0.9, 3: 0.8, 4: 0.1}))
        turn("ask")
        order = list(dict.fromkeys(m._page(s).topic_id for s in m._last_needed))
        self.assertEqual(order[:2], [2, 3])

    def test_best_search_hit_goes_before_the_topics(self):
        for hits, loaded in ((3, True), (0, False)):
            with self.subTest(max_hits=hits):
                plan = {"zebra": ("new", {}), "b": ("new", {}), "c": ("new", {}), "d": ("new", {}),
                        "ask": ("new", {1: 0.0, 2: 0.9, 3: 0.8, 4: 0.7})}
                m, turn = chat(plan, max_hits=hits, min_score=0.2)
                turn("zebra " * 30)
                for name in "bcd":
                    turn(name + " " + f"{name}{name} " * 65)
                m.prepare_context("ask zebra zebra")
                self.assertEqual(1 in topics_in_l1(m), loaded, "topic 1 scores 0, only search finds it")
                self.assertIn(2, topics_in_l1(m), "the best topic still fills the rest")

    def test_current_topic_has_a_real_score(self):
        m, turn = self.fill(("continue", {1: 0.9, 2: 0.3, 3: 0.2, 4: 0.05}))
        turn("ask")
        self.assertEqual(m.last_scores[4], 0.05)

    def test_a_new_topic_without_a_score_counts_as_needed(self):
        m, turn = self.fill(("new", {1: 0.9}))
        turn("ask")
        self.assertEqual(m.last_scores[5], 1.0)

    def test_a_topic_larger_than_l1_gets_its_best_pages(self):
        plan = {"a": ("new", {}), "zebra": ("continue", {}), "b": ("new", {}), "ask": ("new", {1: 0.9, 2: 0.1})}
        m, turn = chat(plan)
        turn("a", 30)
        turn("zebra", 30)
        for _ in range(5):
            turn("filler", 30)
        turn("b", 39)
        m.prepare_context("ask about the zebra")
        self.assertTrue(any("zebra" in x.content for p in m.l1.pages() for x in p.data if p.topic_id == 1))
        self.assertLessEqual(m.l1.used_tokens, m.l1.max_tokens)

    def test_bare_followup_keeps_the_pages(self):
        m, turn = self.fill(("new", {1: 0.9, 2: 0.0, 3: 0.1, 4: 0.2}))
        turn("ask")
        before = topics_in_l1(m)
        m.prepare_context("ok continue")
        self.assertIn(1, before & topics_in_l1(m))



class CardWriterLimitTests(unittest.TestCase):
    def test_a_used_up_limit_is_an_error_at_once(self):
        """A server on this computer refuses and says to wait an hour. The card writer must not wait."""
        asked = []

        class Refuses(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["content-length"]))
                asked.append(self.path)
                self.send_response(429)
                self.send_header("retry-after", "3600")
                self.send_header("content-length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Refuses)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with unittest.mock.patch.dict("os.environ", {"GOOGLE_GEMINI_BASE_URL": f"http://127.0.0.1:{server.server_port}"}), \
                unittest.mock.patch("time.sleep", side_effect=AssertionError("it waits")):
            with self.assertRaisesRegex(Exception, "429"):
                GeminiCardWriter(api_key="x")._call_llm("hello")
        self.assertEqual(len(asked), 1)


if __name__ == "__main__":
    unittest.main()
