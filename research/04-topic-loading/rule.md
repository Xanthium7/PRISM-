# Rule for the check test
Written on 2026-12-30 after the check test was started and before any of its results existed.

**Compared:** PRISM with Gemini Decision and whole-topic loading (new) against PRISM with the EmbeddingGemma picker and the old loading order (old), and against plain search limited to the same 85% of the window. All use the same topic card writer, except plain search, which has no topics.
**Counted:** questions asked after the window has overflowed, at 8k, 16k and 32k, for which every needed message is in the context.

The new design goes into `main` if all three hold, with the three window sizes added together:
1. It beats old PRISM with RealMem's own marks **and** with the corrected ones.
2. It is not below plain search with the corrected marks.
3. It is not more than one question below old PRISM in either chat at any size, with the corrected marks.

A one-sided sign test per size against old PRISM is reported too. If it stays above 0.05, the result counts as encouraging, not proven, because the number of questions is small.

# Rule for the new topic rules
Written on 2026-12-30 before the test was started. Both versions run on messages 0 to 250 of the two development chats, with 3 search hits first and then whole topics. The baseline is the first decider's saved answers, whose wording of the request differs slightly in other places too.

The new rules stay if all three hold:
1. In both chats a larger part of a project is in one topic than before (67% Lin, 74% Kenta).
2. In both chats at least 90% of a topic's text comes from one project.
3. Over the three window sizes together, not fewer complete questions than before, with RealMem's marks and with the corrected ones.
