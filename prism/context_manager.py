"""The context manager: coordinates L1, L2, the topic table, the location book, and deciders.

Your app calls exactly two methods on the hot path:
    messages = manager.prepare_context(user_text)   # app passes `messages` to the LLM
    manager.record_reply(reply_text)                # save what the model said
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import uuid

from .deciders import CardWriter, Router, Segmenter
import logging
import re

from .models import Message, PageBlock, Topic
from .deciders.interfaces import SegmentDecision
from .files import FileManager, FileSelection
from .pastes import PASTE_REFERENCE_HEADER, PasteManager
from .storage import L1, L1FullError, L2, L3, PageTable, StorageProtocol, Store, TopicIndex, TopicTable, reset_all

logger = logging.getLogger(__name__)

# temporary topic label = first 60 characters of first message
PLACEHOLDER_CHARS = 60
# a message with fewer words than this may borrow the previous user message for its search
SHORT_QUERY_WORDS = 6
# with L3, the pages holding this many of the latest messages stay in L1 ...
RECENT_MESSAGES = 4
# ... unless together they are larger than this share of L1
RECENT_SHARE = 0.35
# a message made only of these words asks for more of the same, not for anything old
FILLER_WORDS = {"continue", "go", "on", "ahead", "yes", "ok", "okay", "sure", "next", "more",
                "please", "thanks", "got", "it"}


def is_bare_followup(text: str) -> bool:
    """True for messages like "continue" or "ok, go on!". Needs at least one word."""
    words = re.findall(r"\w+", text.lower())
    return bool(words) and all(w in FILLER_WORDS for w in words)


class ContextManager:
    def __init__(
        self,
        l1: L1,
        l2: L2,
        topics: TopicTable,
        page_table: PageTable,
        segmenter: Segmenter,
        router: Router,
        card_writer: CardWriter,
        needed_threshold: float = 0.5,     # router probability needed to bring a topic in
        protect_recent_pages: int = 2,     # newest N pages in L1 are never demoted
        max_page_tokens: int = 400,        # long topics are split into pages at this size
        recent_window: int = 4,            # how many recent messages the deciders see
        reply_reserve: int = 0,            # tokens reserved in L1 for assistant reply
        l3: L3 | None = None,              # search index over closed pages (optional)
        max_hits: int = 3,                 # with L3: search hits that go before the pages of other topics
        min_score: float = 0.3,            # with L3: lowest similarity that counts as a match
        retrieval_budget: float = 1.0,     # with L3: share of L1 for selected pages; 1.0 = up to high_water
        load_by_topic: bool = False,       # with L3: load whole topics, best topic score first (GeminiDecider)
        topic_index: TopicIndex | None = None,  # embeddings of the topic cards; share it with the deciders
        store: Store | None = None,        # saves the conversation; an existing one is restored
        files: FileManager | None = None,  # shared L4 document library (optional)
        chat_id: str | None = None,        # chat identifier for L4 attachments (defaults to store.conversation_id)
        enable_pastes: bool = False,       # opt-in L4 paste storage
        pastes: PasteManager | None = None,
    ):
        self.l1, self.l2, self.l3 = l1, l2, l3
        self.topics = topics
        self.page_table = page_table
        self.segmenter = segmenter
        self.router = router
        self.card_writer = card_writer
        self.needed_threshold = needed_threshold
        self.protect_recent_pages = protect_recent_pages
        self.max_page_tokens = max_page_tokens
        self.reply_reserve = reply_reserve
        self._tail: deque[Message] = deque(maxlen=recent_window)
        self._next_seq = 0
        self._open_seq: int | None = None
        self._last_scores: dict[int, float] = {}
        self.max_hits, self.min_score = max_hits, min_score
        self.retrieval_budget = retrieval_budget
        self.load_by_topic = load_by_topic and l3 is not None
        self._last_needed: list[int] = []      # pages needed for this turn, most important first
        self._last_hits: set[int] = set()      # the needed pages that L3 search found
        self._top_pages: set[int] = set()      # pages of the most similar topic, not limited by the budget
        self._last_real_message: str | None = None  # last user message that was not a bare follow-up
        self._prev_file_selection_ids: list[str] = []
        self._prev_file_selection_query: str = ""
        self._moved_this_turn: set[int] = set()
        self._card_failures = 0                # failed attempts in a row to write a topic card
        self._card_wait = 0                    # messages to let pass before the next attempt
        self._recent: set[int] = set()         # pages holding the latest messages, chosen when a turn starts
        self.events: list[str] = []
        self.store = store
        self.topic_index = topic_index
        self.files = files
        self.pastes = pastes
        if self.pastes is None and enable_pastes and store is not None and l3 is not None:
            self.pastes = PasteManager(store, l3)
        self.chat_id = chat_id or (store.conversation_id if store is not None else "default")
        self.last_selection: FileSelection | None = None
        self.last_file_notes: list[str] = []
        self.last_paste_notes: list[str] = []
        self.save_error: str | None = None     # why the last save failed, or None
        self._closed = False
        if store is not None:
            self._restore()

    @property
    def open_seq(self) -> int | None:
        """Sequence number of the current open page, or None."""
        return self._open_seq

    @property
    def open_topic_id(self) -> int | None:
        """ID of the current open topic, or None."""
        return self.topics.open_topic_id

    @property
    def last_scores(self) -> dict[int, float]:
        """Router scores from the most recent prepare_context call (topic_id -> probability).
        Returns a copy so callers cannot accidentally mutate internal state."""
        return dict(self._last_scores)

    # ================================================================ public API

    def prepare_context(self, user_text: str) -> list[Message]:
        """Prepare context for the LLM call. Runs segmentation, routing, and layer transfers."""
        self._check_open()
        self._moved_this_turn = set()
        msg = Message("user", user_text)
        paste_data: tuple[str, str, int] | None = None
        if self.pastes is not None and msg.tokens > self.l1.max_tokens * 0.30:
            paste_id = uuid.uuid4().hex
            paste_data = (paste_id, user_text, msg.tokens)
            stub_text = (
                f"[pasted text {paste_id}: about {msg.tokens:,} tokens]\n"
                f"{user_text[:300]}\n[...]\n{user_text[-300:]}"
            )
            stub = Message("user", stub_text)
            if stub.tokens < msg.tokens:
                msg = stub
            else:                                  # with a small L1 the stub can be longer than the message
                paste_data = None
        l4_budget_check = self.files is not None or self.pastes is not None
        effective_msg_limit = (
            self.l1.max_tokens - self.reply_reserve
            if l4_budget_check
            else self.l1.max_tokens
        )
        if msg.tokens > effective_msg_limit:
            raise L1FullError(
                f"User message ({msg.tokens} tokens) "
                f"{'and reply reserve ' if l4_budget_check else ''}"
                f"exceeds L1 max capacity ({self.l1.max_tokens})")

        self._retry_card()
        self._recent = self._recent_pages() if self.l3 is not None else set()
        open_topic = self.topics.open_topic
        # With L3, "continue" or "ok go on" keeps the topic and the pages of the last turn.
        followup = self.l3 is not None and open_topic is not None and is_bare_followup(user_text)
        decision = SegmentDecision("continue") if followup else self.segmenter.decide(
            open_topic, self.topics.closed_topics(), list(self._tail), msg
        )

        if decision.action == "return" and decision.topic_id is not None:
            self.topics.get(decision.topic_id)

        is_split = (
            open_topic is not None
            and decision.action == "continue"
            and self._open_seq is not None
            and (
                self.l1.get(self._open_seq).tokens >= self.max_page_tokens
                or (
                    (self.files is not None or self.pastes is not None)
                    and self.reply_reserve > 0
                    and self.l1.get(self._open_seq).tokens + msg.tokens + self.reply_reserve
                    > self.l1.max_tokens
                )
            )
        )
        will_open_new_page = open_topic is None or decision.action != "continue" or is_split

        if will_open_new_page:
            protected_count = max(0, self.protect_recent_pages - 1)
            protected_seqs = set(
                self.l1.seqs()[-protected_count:]) if protected_count > 0 else set()
            removable_tokens = sum(
                p.tokens for p in self.l1.pages() if p.seq not in protected_seqs)
        else:
            protected_seqs = {
                self._open_seq} if self._open_seq is not None else set()
            if self.protect_recent_pages > 0:
                protected_seqs.update(
                    self.l1.seqs()[-self.protect_recent_pages:])
            removable_tokens = sum(
                p.tokens for p in self.l1.pages() if p.seq not in protected_seqs)

        if self.l1.free_tokens + removable_tokens < msg.tokens:
            raise L1FullError(
                f"User message ({msg.tokens} tokens) cannot fit in L1")

        # 1. same topic, old topic, or new?
        self._apply_segmentation(decision, msg, is_split)
        # 2. which topics are needed?
        scores = {**self._last_scores, open_topic.id: 1.0} if followup else self._route(msg)
        self._last_scores = dict(scores)
        # Decide which pages are needed before adding the message, so that making room
        # for it does not push out a page this turn is about to use.
        if followup:
            # Keep what is still in L1 and still fits: the open page grows every turn.
            in_l1 = [s for s in self._last_needed if self.page_table.where(s) == "L1"]
            self._last_needed = self._fit(in_l1, msg)
        else:
            self._last_hits, self._top_pages = set(), set()
            if self.l3 is None:
                self._last_needed = self._pages_of_wanted_topics(scores)
            elif self.load_by_topic:
                self._last_needed = self._select_topics(msg, scores, decision.action)
            else:
                self._last_needed = self._select_pages(msg, scores, decision.action)
        # 3. save the message
        self._add_to_open_page(msg, is_reply=False)
        # 4. L2 -> L1 for needed pages
        self._bring_in_needed(scores)
        # 5. over high_water? demote down to low_water
        self._relieve_pressure(scores)
        if self.reply_reserve > 0 and not self._make_room(
                self.reply_reserve, scores, self._protected(self._last_needed)):
            if not self._make_room(self.reply_reserve, scores, self._protected(self._last_needed, recent=False)) \
                    and l4_budget_check:
                # With L4 the reserve is a hard limit, so even needed pages give way.
                self._make_room(self.reply_reserve, scores, {self._open_seq})
        # A paste that fits in L1 is sent whole this once, as any message that size would be.
        send_whole = False
        if paste_data is not None and paste_data[2] + self.reply_reserve <= self.l1.max_tokens:
            extra = paste_data[2] - msg.tokens + self.reply_reserve
            send_whole = (self._make_room(extra, scores, self._protected(self._last_needed))
                          or self._make_room(extra, scores, self._protected([], recent=False)))
        self._tail.append(msg)
        previous_message = self._last_real_message
        if not is_bare_followup(user_text):
            self._last_real_message = msg.content
        if paste_data is not None and self.store is not None and self.pastes is not None:
            try:
                self.pastes.enqueue(self.store.add_paste(*paste_data))
            except Exception as exc:               # like _save: the chat goes on
                paste_data = None
                self._log(f"PASTE NOT SAVED: {exc}")
                logger.warning("PRISM could not save a paste: %s", exc)
        self._save()
        # 6. pages sorted by number with gap markers
        rendered = self.l1.render()
        if send_whole:
            whole = rendered[:-1] + [Message("user", user_text)]
            send_whole = sum(m.tokens for m in whole) + self.reply_reserve <= self.l1.max_tokens
            rendered = whole if send_whole else rendered
        injected: list[Message] = []               # reference blocks, in this prompt only
        self.last_selection = None
        self.last_file_notes = []
        self.last_paste_notes = []
        file_reference_count = 0
        if self.files is not None:
            try:
                rendered_tokens = sum(m.tokens for m in rendered)
                file_followup = open_topic is not None and is_bare_followup(user_text)
                topic_section_ids: list[str] = []
                if (
                    decision.action == "return"
                    and decision.topic_id is not None
                    and self.store is not None
                    and self.files.config.topic_links_enabled
                ):
                    topic_section_ids = [
                        section_id
                        for _, section_id, _ in self.store.topic_file_links(decision.topic_id)
                    ]
                selection = self.files.select_for_turn(
                    self.chat_id,
                    user_text,
                    l1_max_tokens=self.l1.max_tokens,
                    l1_used_tokens=max(self.l1.used_tokens, rendered_tokens),
                    reply_reserve=self.reply_reserve,
                    same_topic=decision.action == "continue",
                    previous_message=previous_message,
                    followup=file_followup,
                    previous_section_ids=self._prev_file_selection_ids,
                    topic_section_ids=topic_section_ids,
                )
                self._prev_file_selection_ids = [
                    section.section_id for section in selection.sections
                    if not section.is_card
                ]
                self._prev_file_selection_query = selection.query_used
                self.last_selection = selection
                self.last_file_notes = list(selection.status_notes)
                file_reference_count = len(selection.sections)
                if selection.prompt_message is not None:
                    topic_id = self.open_topic_id
                    if self.store is not None and topic_id is not None:
                        for section in selection.sections:
                            if not section.is_card:
                                self.store.record_topic_file(
                                    topic_id, section.file_id, section.section_id
                                )
                    # Inject just before the user's message for this turn only.
                    # Never added to L1, PageBlock, L2, L3, or SQLite.
                    insert_at = max(0, len(rendered) - 1)
                    rendered.insert(insert_at, selection.prompt_message)
                    injected.append(selection.prompt_message)
            except Exception as exc:
                self._log(f"L4 selection failed: {exc}")
        if self.pastes is not None:
            try:
                available_tokens = (
                    self.l1.max_tokens
                    - self.reply_reserve
                    - sum(message.tokens for message in rendered)
                )
                paste_query = (
                    f"{user_text[:300]} {user_text[-300:]}"
                    if paste_data is not None
                    else previous_message or user_text if is_bare_followup(user_text)
                    else user_text
                )
                matches = [] if send_whole else self.pastes.search(
                    paste_query,
                    limit=min(2, max(0, 4 - file_reference_count)),
                )
                excerpts = []
                for match in matches:
                    label = f"[Paste {match.paste_id}, about {match.token_estimate:,} tokens]\n"
                    prefix = PASTE_REFERENCE_HEADER + "\n"
                    if excerpts:
                        prefix += "\n\n".join(excerpts) + "\n\n"
                    remaining_chars = available_tokens * 4 - len(prefix) - len(label)
                    if remaining_chars <= 0:
                        break
                    excerpt = label + match.text[:remaining_chars]
                    candidate = prefix + excerpt
                    while Message("user", candidate).tokens > available_tokens and len(excerpt) > len(label):
                        excerpt = excerpt[:-4]
                        candidate = prefix + excerpt
                    if Message("user", candidate).tokens <= available_tokens:
                        excerpts.append(excerpt)
                    if len(excerpt) - len(label) < len(match.text):
                        break
                if excerpts:
                    paste_message = Message(
                        "user", PASTE_REFERENCE_HEADER + "\n" + "\n\n".join(excerpts)
                    )
                    rendered.insert(max(0, len(rendered) - 1), paste_message)
                    injected.append(paste_message)
            except Exception as exc:
                self._log(f"paste retrieval failed: {exc}")
            self.last_paste_notes = self.pastes.status_notes()
            if paste_data is not None:
                self.last_paste_notes.insert(
                    0,
                    f"saved paste {paste_data[0][:8]} ({paste_data[2]:,} tokens); "
                    + ("sent whole now, later only matching excerpts" if send_whole
                       else "only matching excerpts are sent to the model"),
                )
        while injected and sum(m.tokens for m in rendered) + self.reply_reserve > self.l1.max_tokens:
            block = injected.pop(0)
            rendered = [m for m in rendered if m is not block]
            self._log("dropped injected file/paste block to preserve reply reserve")
        return rendered

    def record_reply(self, content: str, role: str = "assistant") -> None:
        """Save the model's reply (or a tool result) into the open page."""
        self._check_open()
        msg = Message(role, content)
        self._add_to_open_page(msg, is_reply=True)
        self._tail.append(msg)
        self._save()

    def close(self) -> None:
        """Let go of the saved conversation, so that it can be opened again elsewhere."""
        if self._closed:
            return
        self._closed = True
        if self.pastes is not None:
            self.pastes.close()
        if self.store is not None:
            self.store.close()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("this conversation is closed; open it again to continue")

    def reset(self, backup: bool = True) -> Path | None:
        """Start fresh: forget every page, topic and card of this conversation.

        A saved conversation is copied to a backup file first, and its path is returned.
        If that copy fails, nothing is cleared. L4 documents are never touched.
        """
        saved = None
        if self.store is not None:
            if backup and not self.store.is_empty():
                saved = self.store.backup()
            self.store.clear()
        if self.pastes is not None:
            try:
                self.pastes.clear()
            except Exception as exc:               # the saved text is gone, so old entries match nothing
                self._log(f"paste index could not be cleared: {exc}")
        if self.l3 is not None:
            try:
                self.l3.clear()
            except Exception as exc:
                # The next start notices the old entries and rebuilds the index.
                self.l3 = None
                self._log(f"L3 could not be cleared, so search is off until a restart: {exc}")
        if self.topic_index is not None:
            try:
                self.topic_index.clear()
            except Exception as exc:               # harmless: old entries no longer match any card
                self._log(f"topic embeddings could not be cleared: {exc}")
        for part in (self.l1, self.l2, self.topics, self.page_table, self._tail, self._moved_this_turn):
            part.clear()
        self._next_seq, self._open_seq = 0, None
        self._last_scores, self._last_needed = {}, []
        self._last_hits, self._top_pages, self._recent = set(), set(), set()
        self._last_real_message = self.save_error = None
        self._card_failures = self._card_wait = 0
        self.last_selection = None
        self._prev_file_selection_ids = []
        self._prev_file_selection_query = ""
        self.last_file_notes = []
        self.last_paste_notes = []
        self._log("conversation reset")
        return saved

    def reset_all(self, backup: bool = True) -> list[Path]:
        """Clear every saved conversation, this one included. Returns the backup files."""
        if self.store is None:
            raise RuntimeError("reset_all needs a store; use reset for a conversation that is not saved")
        others = reset_all(self.store.data_dir, backup, skip=[self.store.conversation_id])
        own = self.reset(backup)
        return others + ([own] if own else [])

    def move(self, seq: int, src: StorageProtocol, dst: StorageProtocol) -> None:
        """The ONLY way a page changes layer. Keeps the page table correct."""
        page = src.take(seq)
        try:
            dst.put(page)
        except L1FullError:
            src.put(page)
            raise
        self.page_table.set(seq, dst.name)
        self._moved_this_turn.add(seq)
        self._log(f"move page {seq}: {src.name} -> {dst.name}")

    def snapshot(self) -> str:
        """Human-readable overview of L1 and L2 allocations."""
        l1 = ", ".join(f"p{p.seq}[t{p.topic_id}{'*' if p.is_open else ''}, {p.tokens}tok]"
                       for p in self.l1.pages()) or "-"
        l2 = ", ".join(
            f"p{p.seq}[t{p.topic_id}, {p.tokens}tok]" for p in self.l2.pages()) or "-"
        return (f"L1 {self.l1.used_tokens}/{self.l1.max_tokens} tokens "
                f"({self.l1.utilization():.0%}): {l1}\n"
                f"L2: {l2}")

    def drain_events(self) -> list[str]:
        events, self.events = self.events, []
        return events

    # ================================================================ step 1: segment

    def _apply_segmentation(self, decision: any, msg: Message, is_split: bool) -> None:
        open_topic = self.topics.open_topic
        if open_topic is not None and decision.action == "continue":
            if is_split:
                self._split_open_page()
            return

        self._close_current_topic()
        if decision.action == "return" and decision.topic_id is not None:
            topic = self.topics.reopen(decision.topic_id)
            self._log(f"return to topic {topic.id} ({topic.card.label})")
        else:
            topic = self.topics.new_topic(
                placeholder=msg.content[:PLACEHOLDER_CHARS])
            self._log(f"new topic {topic.id}")
        self._open_page(topic.id)

    def _open_page(self, topic_id: int) -> None:
        page = PageBlock(seq=self._next_seq, topic_id=topic_id)
        self._next_seq += 1
        self.l1.put(page)
        self.topics.add_page(topic_id, page.seq)
        self.page_table.set(page.seq, "L1")
        self._open_seq = page.seq

    def _seal_open_page(self) -> PageBlock:
        page = self.l1.get(self._open_seq)
        page.is_open = False
        self._open_seq = None
        return page

    def _split_open_page(self) -> None:
        """Close the open page and start a new one in the same topic."""
        page = self._seal_open_page()
        self._open_page(page.topic_id)
        self._save()                               # SQLite first: L3 can be rebuilt from it
        self._index(page)

    def _index(self, page: PageBlock) -> None:
        """Copy a closed page into L3. A search problem never fails the turn."""
        if self.l3 is not None:
            try:
                self.l3.add(page)
            except Exception as exc:
                self._log(f"L3 could not index page {page.seq}: {exc}")

    def _close_current_topic(self) -> None:
        topic = self.topics.open_topic
        if topic is None:
            return
        page = self._seal_open_page() if self._open_seq is not None else None
        self.topics.close(topic.id)
        self._save()                               # before the card: writing it can be slow or fail
        if page is not None:
            self._index(page)
        if self._try_card(topic):
            self._log(f"closed topic {topic.id}, card: {topic.card.label}")

    def _try_card(self, topic: Topic) -> bool:
        """Write the card. If that fails the chat goes on with the old card, and a later message tries again."""
        try:
            self._write_card(topic)
        except Exception as exc:
            self._card_failures += 1
            self._card_wait = 2 ** min(self._card_failures - 1, 4) - 1     # next message, then after 2, 4, 8, 16
            self._log(f"CARD NOT WRITTEN for topic {topic.id}, will try again: {type(exc).__name__}: {exc}")
            logger.warning("PRISM could not write the card of topic %s: %s", topic.id, exc)
            return False
        self._card_failures = self._card_wait = 0
        return True

    def _retry_card(self) -> None:
        """Write one card that failed earlier. The waits grow, so that an outage doesn't slow every message."""
        late = [t for t in self.topics.closed_topics() if t.page_seqs and t.card.covered_through < max(t.page_seqs)]
        if not late:
            return
        if self._card_wait > 0:
            self._card_wait -= 1
        elif self._try_card(late[-1]):
            self._log(f"wrote the late card of topic {late[-1].id}: {late[-1].card.label}")

    def _write_card(self, topic: Topic) -> None:
        new_pages = [self._page(
            s) for s in topic.page_seqs if s > topic.card.covered_through]
        # Synchronous card write in v1
        topic.card = self.card_writer.write(topic.card, new_pages)
        if self.store is not None and self.files is not None:
            entities = list(topic.card.entities)
            for file_id in self.store.topic_file_ids(topic.id):
                record = self.files.library.get_file(file_id)
                if record is not None and record.name not in entities:
                    entities.append(record.name)
            topic.card.entities = entities
        if topic.page_seqs:
            topic.card.covered_through = max(topic.page_seqs)
        self._index_topics([topic])

    def _index_topics(self, topics: list[Topic], only: bool = False) -> None:
        """Embed cards that changed. With `only`, also forget every other topic.
        A problem here never fails the turn: the search tries again when it needs the card."""
        if self.topic_index is not None:
            try:
                count = self.topic_index.sync(topics) if only else self.topic_index.update(topics)
                if count:
                    self._log(f"embedded {count} topic card{'s' if count > 1 else ''}")
            except Exception as exc:
                self._log(f"topic cards could not be embedded: {exc}")

    # ================================================================ saving

    def _all_pages(self) -> list[PageBlock]:
        return self.l1.pages() + self.l2.pages()

    def _save(self) -> None:
        """Save what changed. If saving fails the chat goes on, and the next save tries again."""
        if self.store is None:
            return
        try:
            self.store.save(self._all_pages(), self.topics.all(), {
                "next_seq": self._next_seq, "next_topic_id": self.topics.next_id, "open_seq": self._open_seq})
            self.save_error = None
        except Exception as exc:
            self.save_error = str(exc)
            self._log(f"NOT SAVED: {exc}")
            logger.warning("PRISM could not save the conversation: %s", exc)

    def _restore(self) -> None:
        """Rebuild everything from the store. Does nothing for a new conversation."""
        if self._all_pages() or self.topics.all():
            raise ValueError("a saved conversation needs empty L1, L2 and topics to load into")
        pages, topics, meta = self.store.load()
        if meta:
            self.topics.restore(topics, meta["next_topic_id"])
            self._next_seq = meta["next_seq"]
            messages = [m for p in pages for m in p.data]
            self._tail.extend(messages)
            self._last_real_message = next((m.content for m in reversed(messages)
                                            if m.role == "user" and not is_bare_followup(m.content)), None)
            self._place(pages, meta["open_seq"])
            self._log(f"restored {len(pages)} pages and {len(topics)} topics")
        if self.l3 is not None:
            try:
                self.l3.sync(self._all_pages())    # also drops entries left by an unfinished reset
            except Exception as exc:
                self._log(f"L3 could not be updated: {exc}")
        for topic in self.topics.closed_topics():
            if topic.page_seqs and topic.card.covered_through < max(topic.page_seqs):
                try:
                    self._write_card(topic)        # the program stopped before this card was written
                except Exception as exc:
                    self._log(f"card of topic {topic.id} is still outdated: {exc}")
        # Only topics that have closed at least once have a real card.
        self._index_topics([t for t in self.topics.all() if t.card.covered_through >= 0], only=True)
        if meta:
            self._save()

    def _place(self, pages: list[PageBlock], open_seq: int | None) -> None:
        """Put the open page and the newest pages that fit into L1, and the rest into L2."""
        by_seq = {p.seq: p for p in pages}
        current = by_seq.pop(open_seq, None)
        if current is not None and current.tokens > self.l1.max_tokens:
            current.is_open = False                # L1 is smaller than last time
            by_seq[current.seq] = current
            current = None
        if current is not None:
            self.l1.put(current)
            self.page_table.set(current.seq, "L1")
            self._open_seq = current.seq
        full = False
        for seq in sorted(by_seq, reverse=True):
            page = by_seq[seq]
            full = full or self.l1.used_tokens + page.tokens > self.l1.high_water * self.l1.max_tokens
            layer = self.l2 if full else self.l1
            layer.put(page)
            self.page_table.set(seq, layer.name)
        if self._open_seq is None and self.topics.open_topic_id is not None:
            self._open_page(self.topics.open_topic_id)

    # ================================================================ step 2: add

    def _add_to_open_page(self, msg: Message, is_reply: bool = False) -> None:
        try:
            self.l1.append_message(self._open_seq, msg)
        except L1FullError:
            if is_reply:
                if msg.tokens > self.l1.max_tokens:
                    raise                          # bigger than all of L1: nothing can help
                protected = self._protected(self._last_needed)
                scores = self._last_scores
                if not self._make_room(msg.tokens, scores, protected):
                    while self.l1.free_tokens < msg.tokens:
                        candidates = [
                            p for p in self.l1.pages() if p.seq != self._open_seq]
                        if not candidates:
                            # The open page itself is in the way: seal it and carry on
                            # with the same topic on a new page, so the reply is kept.
                            seq = self._open_seq
                            self._split_open_page()
                            self._log(f"split page {seq}: no room for reply")
                            continue
                        fresh = [
                            p for p in candidates if p.seq not in self._moved_this_turn]
                        pool = fresh if fresh else candidates
                        victim = min(pool, key=lambda p: self._keep_value(p, scores)).seq
                        self._log(
                            f"forced demotion of page {victim}: no room for reply")
                        self.move(victim, self.l1, self.l2)
            else:
                scores = self._last_scores
                if not self._make_room(msg.tokens, scores, self._protected(self._last_needed)):
                    # Only needed pages are left. The user's message matters more, so demote
                    # those too. prepare_context already checked that this makes enough room.
                    in_l1 = set(self.l1.seqs())
                    if not self._make_room(msg.tokens, scores, self._protected([], recent=False)):
                        raise
                    for seq in sorted(in_l1 - set(self.l1.seqs())):
                        self._log(f"demoted needed page {seq}: no room for user message")
            self.l1.append_message(self._open_seq, msg)

    # ================================================================ step 3: route

    def _route(self, msg: Message) -> dict[int, float]:
        open_topic = self.topics.open_topic
        closed = self.topics.closed_topics()
        if self.load_by_topic:
            # The current topic gets a real score too, unless this message started it.
            own = {open_topic.id: 1.0} if open_topic is not None else {}
            return own | self.router.score(self.topics.all(), list(self._tail), msg)
        scores = self.router.score(closed, list(
            self._tail), msg) if closed else {}
        if open_topic is not None:
            # the current topic is always needed
            scores[open_topic.id] = 1.0
        return scores

    # ================================================================ step 4: bring in

    def _wanted_topics(self, scores: dict[int, float]) -> list[int]:
        """Topics at or above needed_threshold, most needed first."""
        return [tid for tid, p in sorted(scores.items(), key=lambda kv: -kv[1])
                if p >= self.needed_threshold]

    def _pages_of_wanted_topics(self, scores: dict[int, float]) -> list[int]:
        """Without L3: every page of every wanted topic, newest first within a topic."""
        return [seq for tid in self._wanted_topics(scores)
                for seq in sorted(self.topics.get(tid).page_seqs, reverse=True)]

    def _select_pages(self, msg: Message, scores: dict[int, float], action: str) -> list[int]:
        """With L3: choose closed pages, most important first.

        1. Every page of the most similar topic, whatever its score. The budget does not
           apply to these; they only have to fit in L1.
        2. The best search hits (max_hits), from any topic.
        3. Pages of other closed topics at or above needed_threshold, best topic first.
        4. Older pages of the open topic.
        5. All further search hits, so that free space goes to the next best matches.
        Within a topic, the best-matching page comes first.
        """
        query, found = self._search(msg, action == "continue")
        hits = found[:self.max_hits]
        self._last_hits = set(hits)
        open_id = self.topics.open_topic_id

        def pages(tid: int) -> list[int]:
            return self._rank(query, [s for s in self.topics.get(tid).page_seqs if s != self._open_seq])

        closed = {tid: p for tid, p in scores.items() if tid != open_id and p > 0}
        # After a return, the most similar topic is the one just reopened.
        top = open_id if action == "return" else max(closed, key=closed.get, default=None)
        top_pages = pages(top) if top is not None else []
        self._top_pages = set(top_pages)
        order = top_pages + hits
        for tid in [t for t in self._wanted_topics(scores) if t != open_id] + [open_id]:
            order += pages(tid)
        return self._fit(order + found, msg)

    def _select_topics(self, msg: Message, scores: dict[int, float], action: str) -> list[int]:
        """With load_by_topic: first the best search hits (max_hits) from any topic, in case a topic was
        scored wrongly. Then all pages of the topic that scores highest, then of the next one, until
        L1 is full. Pages leave in the opposite order (_pick_victim), lowest topic first.

        While every page is still in L1 and the message fits below high_water, nothing is chosen,
        because nothing is missing. Being below high_water is not enough: after the first overflow
        L1 has room again, but older pages are in L2.
        If a topic is larger than the space, its best-matching pages go first.
        """
        used = self.l1.used_tokens + msg.tokens + self.reply_reserve
        if not len(self.l2) and used <= self.l1.high_water * self.l1.max_tokens:
            return []
        query, found = self._search(msg, action == "continue")
        order = found[:self.max_hits]
        self._last_hits = set(order)
        for topic in sorted(self.topics.all(), key=lambda t: (-scores.get(t.id, 0.0), -t.id)):
            order += self._rank(query, [s for s in topic.page_seqs if s != self._open_seq])
        return self._fit(order, msg)

    def _fit(self, order: list[int], msg: Message) -> list[int]:
        """The pages from `order` that fit the budget and the room left in L1."""
        # These pages stay in L1 whatever happens, so selecting one costs no extra room.
        always_kept = self._protected([])
        used = sum(self.l1.get(s).tokens for s in always_kept) + msg.tokens + self.reply_reserve
        room = self.l1.high_water * self.l1.max_tokens - used
        budget = self.retrieval_budget * self.l1.max_tokens
        selected: list[int] = []
        for seq in dict.fromkeys(order):
            tokens = self._page(seq).tokens
            extra = 0 if seq in always_kept else tokens
            if seq in self._top_pages:
                if extra <= room:
                    selected.append(seq)
                    room -= extra
                elif self.page_table.where(seq) == "L2":
                    self._log(f"no room for page {seq} of topic {self._page(seq).topic_id}")
                continue
            # Only the best search hit may go over the budget, and never past the room there is.
            may_exceed = seq in self._last_hits and not self._last_hits & set(selected)
            if extra <= room and (tokens <= budget or may_exceed):
                selected.append(seq)
                room -= extra
                budget -= tokens
            elif self.page_table.where(seq) == "L2":
                self._log(f"no room for page {seq} of topic {self._page(seq).topic_id}")
        return selected

    def _search(self, msg: Message, same_topic: bool) -> tuple[str, list[int]]:
        """(query used, every page scoring at least min_score, best first). A short message with no match, such as "and the second
        one?", is searched again together with the last user message that was not a bare
        follow-up, unless the topic just changed: then that message is about something else."""
        queries = [msg.content]
        previous = self._last_real_message
        if same_topic and previous and len(msg.content.split()) < SHORT_QUERY_WORDS:
            queries.append(f"{previous}\n{msg.content}")
        try:
            for query in queries:
                hits = [seq for seq, _ in self.l3.search(query, self.min_score, max(1, self._next_seq))]
                if hits:
                    return query, hits
        except Exception as exc:
            self._log(f"L3 search failed: {exc}")
        return msg.content, []

    def _rank(self, query: str, seqs: list[int]) -> list[int]:
        try:
            return self.l3.rank(query, seqs)
        except Exception as exc:
            self._log(f"L3 ranking failed: {exc}")
            return sorted(seqs, reverse=True)      # newest first

    def _bring_in_needed(self, scores: dict[int, float]) -> None:
        protected = self._protected(self._last_needed)
        full_topics: set[int] = set()
        for seq in self._last_needed:
            if self.page_table.where(seq) == "L1" or seq in self._moved_this_turn:
                continue
            page = self.l2.get(seq)
            if page.topic_id in full_topics:
                continue
            needed = page.tokens
            if self.files is not None or self.pastes is not None:
                needed += self.reply_reserve
            if self._make_room(needed, scores, protected):
                self.move(seq, self.l2, self.l1)
            else:
                self._log(f"no room for page {seq} of topic {page.topic_id}")
                full_topics.add(page.topic_id)     # skip this topic's older pages too

    # ================================================================ step 5: pressure

    def _relieve_pressure(self, scores: dict[int, float]) -> None:
        if not self.l1.over_high_water():
            return
        protected = self._protected(self._last_needed)
        while self.l1.above_low_water():
            victim = self._pick_victim(scores, protected)
            if victim is None:
                break                              # everything left is protected
            self.move(victim, self.l1, self.l2)

    # ================================================================ helpers

    def _recent_pages(self) -> set[int]:
        """Pages in L1 that hold the last RECENT_MESSAGES messages. The conversation makes no sense
        without them, whatever the search finds. Pages that would exceed RECENT_SHARE are left out."""
        found, messages, tokens = set(), 0, 0
        for seq in range(self._next_seq - 1, -1, -1):
            if messages >= RECENT_MESSAGES or self.page_table.where(seq) != "L1":
                break
            page = self.l1.get(seq)
            tokens += page.tokens
            if tokens > RECENT_SHARE * self.l1.max_tokens:
                break
            found.add(seq)
            messages += len(page.data)
        return found

    def _protected(self, needed: list[int], recent: bool = True) -> set[int]:
        """Pages that must stay in L1: the open page, the newest pages, and the needed ones. With L3
        also the latest messages, which only give way (recent=False) when nothing else is left."""
        protected = set(needed)
        if recent:
            protected |= {s for s in self._recent if self.page_table.where(s) == "L1"}
        if self._open_seq is not None:
            protected.add(self._open_seq)
        if self.protect_recent_pages > 0:
            newest = self.l1.seqs()[-self.protect_recent_pages:]
            protected.update(newest)
        return protected

    def _keep_value(self, page: PageBlock, scores: dict[int, float]) -> tuple[float, int]:
        """How much a page is worth keeping: its topic's score, then age. A page that L3
        found is needed even when its topic scores low."""
        return (1.0 if page.seq in self._last_hits else scores.get(page.topic_id, 0.0), page.seq)

    def _pick_victim(self, scores: dict[int, float], protected: set[int]) -> int | None:
        candidates = [p for p in self.l1.pages(
        ) if p.seq not in protected and p.seq not in self._moved_this_turn]
        if not candidates:
            return None
        # least-needed topic first; oldest page first among equals
        return min(candidates, key=lambda p: self._keep_value(p, scores)).seq

    def _make_room(self, needed: int, scores: dict[int, float], protected: set[int]) -> bool:
        while self.l1.free_tokens < needed:
            victim = self._pick_victim(scores, protected)
            if victim is None:
                return False
            self.move(victim, self.l1, self.l2)
        return True

    def _page(self, seq: int) -> PageBlock:
        return self.l1.get(seq) if self.page_table.where(seq) == "L1" else self.l2.get(seq)

    def _log(self, text: str) -> None:
        self.events.append(text)
