# Timeline: what we tested, what came out, what we chose

For writing the paper. Each step gives the question, the data, the result, the choice and where the numbers come from. The details and weaknesses are in the linked reports.

**How to read the scores.** Steps 1 to 3 measure whether the right topic or chat was found. From step 4 on, a question is **complete** when every message it needs is in the context. No chat model answers anything, so no step yet shows better *answers*.

## Overview

| Step | Date | Question | Choice |
|---|---|---|---|
| 1 | 2026-12-26 | How should PRISM find an old topic? | Search on topic cards, not Laya |
| 2 | 2026-12-26 | MiniLM or EmbeddingGemma? | EmbeddingGemma |
| 3 | 2026-12-26 | Same topic or a new one? | Limit 0.14, no Laya |
| 4 | before 2026-12-30 | Does PRISM keep more than a normal model? | Yes on BEAM, but behind plain search: find out why |
| 5 | 2026-12-30 | Which data shows the value of topics? | RealMem as main dataset |
| 6 | 2026-12-30 | Do unused space and lost recent messages explain it? | Change 1: fill L1, keep the last 4 messages |
| 7 | 2026-12-30 | Can the test be trusted? | Fixed random cards, real LLM cards, corrected answer marks |
| 8 | 2026-12-30 | Can one request judge all topics? | Gemini Decision picks the topics |
| 9 | 2026-12-30 | Whole topics, best first? | Built; passed its rule, but tied with plain search |
| 10 | 2026-12-30 | Why were messages still missed? | 3 best search hits first, then topics |
| 11 | 2026-12-30 | Can clearer rules stop projects from splitting? | No, taken out again. Likely cause: the topic cards forget |
| 12 | 2026-12-30 | Do fuller topic cards stop the splitting? | Much less splitting, but the rule failed narrowly. Kept for now, to be tested on other messages |

## 1. Finding an old topic
- **Data:** our own 124 messages, written by an AI assistant. 76 to choose limits, 48 to check.
- **Result:** Laya as used then got 22 of the 48 right. Letting search pick the topic, with Laya only judging follow-ups, got 43.
- **Choice:** search picks the topic, on short topic cards, because long pages did not hurt cards.
- **Source:** [01](01-topic-picking/report.md)

## 2. Which embedding model, and is Laya needed?
- **Data:** TopiOCQA (205 test conversations, written by people) and LongMemEval-S (40 questions).
- **Result:** the right old topic ranked first in 120 of 126 cases with Gemma, 118 with MiniLM and 91 with Laya. All needed chats were in the top 5 for 38 of 40 questions with Gemma, 31 with MiniLM.
- **Choice:** EmbeddingGemma. The gain from Laya in step 1 was not confirmed and that part was withdrawn.
- **Source:** [02](02-embedding-models/report.md)

## 3. Same topic or a new one
- **Data:** unrelated TopiOCQA conversations joined together, so each change of topic is certain.
- **Result:** Gemma with a limit of 0.14 kept 95% of same-topic messages together and spotted 82% of new topics. Gradual changes stay unsolved.
- **Choice:** limit 0.14, no Laya.
- **Source:** [03](03-new-or-same-topic/report.md). Steps 1 to 3 together: [why-gemma-search.md](why-gemma-search.md)

## 4. First comparison with a normal model
- **Data:** 4 development chats of BEAM 100K, 72 questions asked at the end. The normal model drops its oldest messages.
- **Result:** complete questions at 32k: normal model 3 of 72, PRISM 29. At 8k: PRISM 17, **plain search 26**.
- **What it showed:** PRISM beat the normal model but not plain search. It used only about 22,000 of 32,000 tokens.
- **Choice:** find the cause before any long run.
- **Weakness:** provisional, because the cards were random (step 7). BEAM is mostly one subject, so topics can hardly help.
- **Source:** `tests/Evaluation/01_context_clipping/data/quick_random_cards`

## 5. Choosing the main dataset
- **Need:** chats longer than the window, marked answer messages, one user and one assistant, and a user who leaves topics and comes back.
- **Choice:** RealMem: 10 chats of 260k to 404k tokens with 5 or 6 projects each. BEAM is the second test. LoCoMo is too short, EverMemBench is group chat, and our own planted facts would be weak evidence.
- **Rule:** PRISM is improved only on two chats, `Kenta_Tanaka` and `Lin_Wanyu`. **The other eight are kept unused for the final result.**
- **Source:** [tests/Evaluation/README.md](../tests/Evaluation/README.md)

## 6. Change 1: fill the space
- **Cause found:** old pages could use only 35% of L1, so matching pages stayed out while space was free.
- **Change:** old pages may fill L1 to 85%, and the last 4 messages always stay.
- **Data:** both full development chats, 279 questions.

| Complete of 279 | 32k | 64k | 128k |
|---|---|---|---|
| Normal model | 147 | 195 | 253 |
| PRISM before | 149 | 200 | 241 |
| PRISM after change 1 | 157 | 208 | 249 |
| Plain search | 218 | 251 | 277 |

- **What it showed:** a small gain, still far behind plain search, so space was not the main cause. Topics mixed projects: only 57% (Kenta) and 46% (Lin) of a topic came from one project.
- **Weakness:** provisional, for both reasons in step 7. Plain search had 100% of the window, PRISM 85%.
- **Source:** `analyse_realmem.py realmem_dev_random_cards` in `tests/Evaluation/01_context_clipping`

## 7. Problems found in our own test
| Problem | Effect | Fix |
|---|---|---|
| The offline card writer chose its keywords at random | PRISM's topics and scores changed from run to run | Same card on every run; the evaluation uses an LLM (Gemini Flash-Lite) and saves every card |
| Plain search used 100% of the window, PRISM 85% | Unfair to PRISM | Both are limited to 85% |
| Many RealMem marks name the first message of a session, not the one with the fact | A lost answer could count as kept, and the other way round | Corrected by word overlap; both versions are reported |
| We first checked only that each mark leads to a message, not that the message holds the fact | The problem was noticed late | Read samples by hand before trusting a dataset |
| The card writer had no time limit | One lost reply stopped a test for minutes, and would freeze a chat | Limit of 120 seconds |

With LLM cards the old picker still mixed projects (62% and 50% of a topic from one project), so the cards were not the main cause either.

## 8. Gemini Decision picks the topics
- **Why:** Laya reads 512 tokens, so it judges one topic at a time. Gemini Decision 2 reads 262,144, so it can compare all topics in one request.
- **Data:** the first 250 messages of both development chats, 37 questions.
- **Result:** 92% and 96% of a topic now comes from one project. Complete questions at 8k rose from 22 to 32 of 37 with the loading order unchanged.
- **Also tried:** plain search sorted by Gemini Decision, without topics: 34 of 37, and 29 of 29 with corrected marks. Not developed further, because topics are the point of PRISM, but **it is the strongest rival and belongs in the final comparison.**
- **Source:** [04](04-topic-loading/report.md)

## 9. Load whole topics, best first
- **Idea:** ask which topic can *answer* the message, load all pages of the best topic, then the next. The lowest topic leaves first.
- **The catch:** loading only while L1 is above 85% loses answers, because after the first overflow L1 has room again but older pages are gone. So topics are scored whenever any page is in L2.
- **Check test:** 700 other messages of the same chats, 44 questions. The [pass rule](04-topic-loading/rule.md) was written before any result.

| Complete of 100 (corrected marks, 8k + 16k + 32k) | |
|---|---|
| PRISM before | 51 |
| Normal model | 59 |
| Plain search | 82 |
| **Whole topics, best first** | **83** |
| Gemini Decision with the old loading order | 86 |

- **What it showed:** the rule was met. The gain comes from the picker, not from loading whole topics. PRISM before was worse than a normal model. Against plain search it is a tie.
- **Source:** [04](04-topic-loading/report.md)

## 10. Search hits first, then topics
- **Cause found:** 17 of the 19 missed messages were outside the best-scoring topic, 15 of the 19 in a topic scored below 0.10. Projects were split over several topics (53% and 54% of a project in its largest topic).
- **Change:** the 3 best search hits from any topic go in first, then whole topics.
- **Result:** 87 of 100, 4 questions better and none worse than step 9. Against plain search 7 better and 2 worse.
- **Weakness:** the same questions suggested the change, so this is **not proof**.
- **Examples for the paper:** [two wins and a loss against plain search](04-topic-loading/examples.md), with the reasons.
- **Source:** [04](04-topic-loading/report.md)

## 11. Clearer rules for same, old and new topic
- **Idea:** tell Gemini that a topic is one project or goal, and that a new step or detail does not start a new one.
- **Data:** the first 250 messages of both chats, old rules against new ones. Pass rule written first: [rule.md](04-topic-loading/rule.md).
- **Result:** two of three conditions failed. Splitting did not change (Lin 67% to 66%, Kenta 74% to 76%) and complete questions fell from 84 to 81 of 88 (corrected: 67 to 65 of 70).
- **Likely cause, from reading a few splits:** a card is rewritten to the latest state each time a topic closes, so it can lose the subject. The card of the wine studies ended up describing a blockchain startup.
- **Choice:** first wording kept. The card writer is the next thing to fix.
- **Source:** [04](04-topic-loading/report.md)

## 12. Fuller topic cards
- **Idea:** a card keeps the title of the whole project and every subject covered, so an old topic stays recognisable.
- **Data:** the same messages as step 11, but Lin's chat only to message 238 of 250, because the free limit ran out. Pass rule written first: [rule.md](04-topic-loading/rule.md).
- **Result:** much less splitting (Lin 66% to 74%, Kenta 75% to 89%), but the rule failed: 89.5% clean topics in Kenta instead of 90%, and one complete question fewer (80 of 85 against 81; corrected 66 of 70 against 67).
- **Weakness:** the old cards already complete 95% here, so this test can hardly show a gain in answers.
- **Choice:** kept for now, not proven. Next: old against new cards on messages 250 to 500.
- **Source:** [04](04-topic-loading/report.md)

## What the paper can and cannot say so far
**Supported on development chats:** a full window loses needed information; the quality of the topics matters more than the loading order; one request over all topics separates projects much better than similarity of embeddings.

**Not shown yet:**
- that topics beat plain search
- that the results hold on chats not used for development
- that answers get better, since no chat model was used
- how PRISM compares with summarisation and compaction

**Next:** the long test, including plain search sorted by Gemini Decision, then cleaner examples for the paper from it, then the eight unused chats, then answers from a real model.
