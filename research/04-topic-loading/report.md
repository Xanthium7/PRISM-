# 04: Loading whole topics, picked by Gemini Decision

**Status:** built, in `main`, and used by `chat.py --decision`. The check test meets the [rule](rule.md) written before its results, but whole-topic loading itself brought no gain over the old loading order.
**Question:** when the window is full, does PRISM keep what the user needs if an LLM scores every topic and the best topics are loaded whole?

Every number comes from `python -B research/04-topic-loading/analyse.py`. A question counts as complete when **every** message it needs is in the context. No chat model answers anything, so this measures what the model could see, not whether it would answer correctly.

## The design
1. For every user message, Gemini Decision gets **all topic cards at once** (label, summary, key facts), the latest four messages and the new message.
2. In that one request it decides whether the message goes on with the current topic, returns to an old one or starts a new one, and gives every topic, the current one included, a probability that it **can answer the message**.
3. The 3 best search hits from any topic are loaded first (added after the check test, see below).
   Then topics are sorted by that score. All pages of the best topic are loaded, then of the next, until L1 is 85% full.
4. Pages leave in the opposite order: the lowest-scoring topic first, its oldest page first, and only as many as needed.
5. Some pages always stay: the latest four messages and the page being written.
6. If a topic is larger than the space, its best-matching pages (EmbeddingGemma) go first.

## Why we changed it
| Finding | Consequence |
|---|---|
| The EmbeddingGemma picker mixed projects: only 62% and 50% of a topic's text came from one project (Kenta, Lin) | A topic could not be trusted to hold one subject |
| With Gemini Decision this rose to 92% and 96% | Whole topics became worth loading |
| The old loading order put the most similar old topic first **however low it scored**, then mixed in search hits, and loaded the current topic's older pages last | Wrong pages used up the space |
| The current topic was never scored | Its older pages could be missed or kept without reason |
| In the first version of the design, pages came in by the new score but left by the old one: 364 of 524 leaving pages came from the lowest topic | One score now decides both: 524 of 524. The number of complete questions did not change |

Laya was not used: its context is 512 tokens, so it reads one topic at a time. Gemini Decision 2 reads 262,144 tokens and up to 1,000 questions per request. It has no thinking setting.

## The catch with the 85% limit
Nothing is removed until L1 would pass 85%. Before that nothing is missing: all 23 questions asked before the limit in the first test were complete.

It is tempting to load topics only while L1 is above 85%. **That loses answers.** After the first overflow PRISM clears L1 down to about 70%, so L1 looks fine while older pages are already in L2.

| State | What PRISM does |
|---|---|
| Everything is still in L1 and the message fits below 85% | Nothing |
| Any page is in L2, or the message would go past 85% | Scores the topics and loads the best |
| A bare follow-up such as "continue" | Keeps the pages of the last turn |

So 85% decides when pages **leave**, not when they come back. "Decision, no loading" below shows what is lost if they never come back.

## First test
The first 250 messages of RealMem's two development chats (`Kenta_Tanaka`, `Lin_Wanyu`), 37 questions. **The design was made on these questions, so they cannot prove it.** Only questions asked after the window overflowed are counted.

| Method | 8k | 16k | 32k | 8k, corrected | 16k, corrected | 32k, corrected |
|---|---|---|---|---|---|---|
| Normal model, drops the oldest | 10/37 | 16/31 | 15/20 | 9/29 | 12/24 | 13/17 |
| Old picker, old loading | 22/37 | 24/31 | 19/20 | 20/29 | 18/24 | 17/17 |
| Gemini Decision, old loading | 32/37 | 30/31 | 20/20 | 26/29 | 24/24 | 17/17 |
| **Gemini Decision, whole topics (the design)** | **34/37** | **30/31** | **20/20** | **27/29** | **23/24** | **17/17** |
| Gemini Decision, pages never come back | 9/37 | 17/31 | 12/20 | 8/29 | 12/24 | 10/17 |
| Plain search, limited to 85% like PRISM | 28/37 | 28/31 | 20/20 | 27/29 | 23/24 | 17/17 |
| Plain search, 100% of the window | 31/37 | | | 27/29 | | |
| Plain search sorted by Gemini Decision, 100% | 34/37 | | | 29/29 | | |

*Each cell is complete questions / all questions. The first three columns use RealMem's own marks, the last three the corrected places (see below). The same questions repeat across window sizes.*

**What it shows**
- Most of the gain comes from the **better topics** (22 to 32 at 8k). Loading whole topics adds little on top (32 to 34 at 8k, and 24 to 23 at 16k with corrected places).
- With the corrected places the design **ties with plain search**. It does not beat it.
- Plain search sorted by Gemini Decision, without any topics, was at least as good. It is the strongest rival and must be in the final comparison. It used the full window, which favours it.

## A problem in the dataset
RealMem marks the message each fact was taken from, but the mark often points to the first message of the session, not to the one with the fact. For example a calorie target is marked at "Hello, I want to lose weight".

We only checked at first that every mark leads to a message, not that the message holds the fact. **All RealMem numbers from before 2026-12-30 have this problem.**

Correction (`realmem_facts` in `tests/Evaluation/common/data.py`): a mark is kept if that message has at least half of the fact's words. Otherwise the message of the same session with the most of them is used, if it has half. If there is none, the question is left out.

| Chat | Questions | Every mark confirmed | Usable after correcting |
|---|---|---|---|
| Kenta_Tanaka | 153 | 24 | 82 |
| Lin_Wanyu | 126 | 26 | 81 |

*"Confirmed" is strict: every fact of the question must share half of its words with its marked message. A reworded fact fails, so this overstates the number of wrong marks.*

The correction uses word overlap, not a human or a model, and has not been checked by hand. It drops many questions, possibly the harder ones.

## Window size
What matters is how far a chat overflows the window, not the window alone. The two development chats have about 260k tokens, so only 5 of their 279 questions are asked after 256k tokens. A test at 256k would need much longer chats.

One project should fit in the window. 85% of 32k holds 6 of the 10 projects in these two chats by the end, 85% of 128k holds all of them (the largest has about 46k tokens).

## Check test
Messages 850 to 1250 of `Lin_Wanyu` and 950 to 1250 of `Kenta_Tanaka`, which were not used to make the design. 44 questions, 35 with corrected places. Only questions asked after the limit are counted.

| Method | 8k | 16k | 32k | All, corrected | All, RealMem's marks |
|---|---|---|---|---|---|
| Normal model | 14/35 | 19/35 | 26/30 | 59/100 | 73/124 |
| Old picker, old loading (PRISM before) | 12/35 | 17/35 | 22/30 | 51/100 | 62/124 |
| Plain search, 85% | 23/35 | 30/35 | 29/30 | 82/100 | 101/124 |
| Gemini Decision, old loading | 25/35 | 32/35 | 29/30 | 86/100 | 103/124 |
| **Gemini Decision, whole topics (the design)** | **25/35** | **28/35** | **30/30** | **83/100** | **102/124** |

*Complete questions / all questions. The size columns use the corrected places. The same questions repeat across sizes, so the 100 are not 100 different questions.*

**Result: the rule is met.**
- Against PRISM before: 32 more of 100, and no question got worse at any size (sign test: p below 0.01 at every size).
- Against plain search: 83 to 82, a tie (p 0.34, 0.89 and 0.50). **The design does not show that topics beat plain search.**
- PRISM before was **worse than a normal model** that drops the oldest messages (51 to 59).
- **Whole-topic loading did not help.** Gemini Decision with the old loading order was as good or slightly better (86 to 83), mostly at 16k. The gain comes from the picker.
- Topics: 95% and 98% of a topic's text comes from one project, but only 53% and 54% of a project is in its largest topic.

**Why it missed messages** (`scripts/misses.py`). 19 needed messages were missing, counted over the three sizes. All were in the question's own project. 17 were not in the best-scoring topic, and 15 of the 19 were in a topic scored below 0.10. So the project had been split into several topics, the part with the answer scored low, and higher topics used the space. Gemini Decision with the old loading had 7 of the 19, because it also loads the three best search hits from any topic. The other 2 were in the best topic, which was too big to fit whole.

**Not tested here:** plain search sorted by Gemini Decision, the strongest rival in the first test.

## Search hits first, then topics
The misses above led to a change: the 3 best search hits from any topic (similarity of at least 0.30) are loaded first, then whole topics by score as before. Search finds a chunk of text, and the whole page holding it is loaded.

| Method | 8k | 16k | 32k | All, corrected | All, RealMem's marks |
|---|---|---|---|---|---|
| Plain search, 85% | 23/35 | 30/35 | 29/30 | 82/100 | 101/124 |
| Gemini Decision, old loading | 25/35 | 32/35 | 29/30 | 86/100 | 103/124 |
| Topics only (the design above) | 25/35 | 28/35 | 30/30 | 83/100 | 102/124 |
| **3 hits, then topics** | **27/35** | **30/35** | **30/30** | **87/100** | **104/124** |
| 5 hits, then topics | 27/35 | 30/35 | 30/30 | 87/100 | 108/124 |
| 10 hits, then topics | 25/35 | 33/35 | 30/30 | 88/100 | 108/124 |

*Read like the table above.* Against topics only, 3 hits completed 4 more questions and lost none. Against plain search it was better on 7 and worse on 2, over all sizes. **These are the questions that suggested the change, so this is not proof.** The number stays at 3, chosen before the run; 1 to 10 hits give 85 to 88, so it matters little.

## Clearer rules for same, old and new topic: tested, not kept
Projects are split over several topics, so we told Gemini Decision that a topic is one project or goal and that a new step or detail does not start a new one (`clearer_rules` in `scripts/shared.py`). Messages 0 to 250 of both chats, 3 search hits first, [rule](rule.md) written before the test.

| | First rules | Clearer rules | Needed | |
|---|---|---|---|---|
| Project in one topic, Lin | 67.4% | 65.7% | higher | failed |
| Project in one topic, Kenta | 74.5% | 75.5% | higher | met |
| One project per topic, Lin / Kenta | 95.9% / 92.2% | 98.0% / 91.9% | at least 90% | met |
| Complete questions, RealMem's marks | 84/88 | 81/88 | not fewer | failed |
| Complete questions, corrected | 67/70 | 65/70 | not fewer | failed |

*Complete questions are added over 8k, 16k and 32k.* Plain search got 76/88 and 67/70. The rules were taken out again. The differences are small, but nothing suggests a gain.

**A likely reason: the cards forget.** We read what Gemini saw where a project was split:

| Message | Old topic it belongs to | What that topic's card said by then |
|---|---|---|
| "I tried that tasting method yesterday, the WSET one" | Wine studies | "Decentralized Blockchain Smart Voting Startup", nothing about wine |
| "I managed to link my main bank account" | Financial planning | Title "Managing Workplace Exhaustion". Salary and costs were still among its facts |

Each time a topic closes, its card is rewritten to the *currently active* state in about 150 tokens. One stray message, or one side remark, can replace the subject of the whole topic. No rule can make Gemini recognise a project that its card no longer mentions.

This does not explain every split. "We did a good job with Anna's character" started a new topic, but Anna is not named anywhere earlier in the chat. And the bank account, the financial documents and a university fund are one project in RealMem, though a person might well call them separate topics. Only a handful of splits were read.

## Fuller topic cards: less splitting, no gain in answers yet
The card prompt now keeps the title of the whole project and a list of every subject covered, in up to about 300 tokens. Same messages and conditions, [rule](rule.md) written before the test. **Lin's chat stops at message 238 of 250**, because the free daily limit ran out. Its old cards are cut at the same place. This cut was decided after the start.

| | Old cards | Fuller cards | Needed | |
|---|---|---|---|---|
| Project in one topic, Lin / Kenta | 66.4% / 74.5% | 74.4% / 88.8% | higher in both | met |
| One project per topic, Lin / Kenta | 95.8% / 92.2% | 97.9% / 89.5% | at least 90% in both | failed in Kenta |
| Complete questions, RealMem's marks | 81/85 | 80/85 | not fewer | failed by one |
| Complete questions, corrected | 67/70 | 66/70 | not fewer | failed by one |

*Complete questions are added over 8k, 16k and 32k, so one question can count up to three times.* Plain search got 73/85 and 67/70. The new cards were better on 3 and worse on 4.

All 4 worse cases are two questions of Lin, at 8k and at 16k. One of them, about daily meals, is marked as needing "I'm ready to create a suspense story", which looks like a wrong mark. The other is a real miss: the user's working hours were in a topic that scored 0.08.

By the rule the test failed. The baseline already completes 95%, so these questions can hardly show a gain.

## Weaknesses
- Few questions, two chats, both AI-generated.
- Topics still split: 66% to 75% of a project is in its largest topic with the old cards, 74% to 89% with the fuller ones.
- Cards are told to stay under about 300 tokens (150 in the tests before the fuller cards), so a long topic may lose facts the picker would need. The current topic's card is only updated when the topic closes.
- Every card is sent with every message, so cost grows with the number of topics. One choice question allows 253 old topics; with more, the ones used longest ago score 0.
- The free tier allows 50,000 tokens per minute, and Google may use the text. PRISM then depends on an outside service: if it fails, the message is not saved and has to be sent again.
- `first_test.py` needs the saved answers in `.prism/eval_cache/`, which are not in git. Without them it asks Gemini again only after its offline guard is removed.

## Reproducing
```
python -B research/04-topic-loading/analyse.py                  the numbers
python -B research/04-topic-loading/scripts/first_test.py       first test, from saved answers
python -B research/04-topic-loading/scripts/check_test.py       check test, sends two chats to Gemini
```
Dataset: RealMem, https://github.com/AvatarMemory/RealMemBench (commit `67afd089`). Gemini Decision: https://ai.google.dev/gemini-api/docs/decisions
