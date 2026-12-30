# Evaluation of PRISM

**Question:** when a chat no longer fits in the context, is the information the user needs still there?

| Test | What it checks | Status |
|---|---|---|
| [01 Context clipping](01_context_clipping/report.md) | Whether the messages holding the answer are in the context. No chat model is used | Small runs done on development chats. Final runs not started |
| 02 Answers | Whether a small model answers correctly from that context | Planned, for another computer |
| 03 Summaries | PRISM against summarisation and compaction | Planned, for another computer |

What the normal model does when it's full: the model itself removes nothing. The APIs return an error, or drop the oldest messages if asked to, and most apps drop the oldest or summarise. Test 01 compares with dropping the oldest.

## Which datasets, and why

### What a dataset needs
1. **Chats longer than the context**, or nothing is ever dropped.
2. **Marked evidence:** which message holds the answer. This allows checking without a chat model.
3. **Several topics that the user leaves and returns to**, because managing topics is what PRISM adds.
4. **One user talking to one assistant**, which is what PRISM is built for.
5. **Made by others and published**, so the test isn't built around PRISM.

### Comparison

| Dataset | Length per chat | Evidence marked | Changes of topic | Used for |
|---|---|---|---|---|
| **RealMem** | 260k to 404k tokens | Message | **5 or 6 projects, 35 to 97 switches** | **Main test** |
| **BEAM 500K** | 322k to 856k | Message | Mostly one subject | Second test: one very long subject |
| **LongMemEval-S** | 114k to 128k | Message | About 48 mostly unrelated sessions | Optional third test |
| SCALE-QA | One mixed thread, about 393k in total | Message | Yes | Not used yet; a good second topic test |
| EverMemBench | About 1M | Message | Yes | Not used: group chat |
| LoCoMo | 11k to 22k | Message | Some | Not used: too short, non-commercial licence |
| LongMemEval-M, BEAM 1M | 1M and more | Message | As their smaller versions | Not used: much slower, same question |
| Our own planted facts | Any | Exact | Any | Not used: we would be writing our own test |

RealMem, BEAM and LongMemEval-S were measured from their files. The rows for SCALE-QA and EverMemBench come from their papers and pages.

### RealMem: the main test
- **It tests what makes PRISM different.** One user works on several projects with an assistant and keeps switching between them, so a memory system has to find the way back to a project.
- **It names the project of every session.** That lets us check whether PRISM's topics match real ones, not only whether the answer was found.
- **Questions come up during the chat,** as in real use, not all at the end.
- **1,415 questions**, each linked to remembered facts, and each fact to the message it came from. All of these links could be followed, but many lead to the wrong message: see below.
- **Nine of its ten chats also contain unrelated conversations**, so there is something to filter out.

**Many marks are wrong.** They often name the first message of a session instead of the one with the fact. `realmem_facts` in `common/data.py` corrects them by word overlap. Numbers from before 2026-12-30 use the uncorrected marks. Details: `research/04-topic-loading/report.md`.

Weaknesses: it is AI-generated with human checks. Many questions are about something recent: at 128k only 6 to 36 questions per chat need something that has already been dropped, against 35 to 102 at 32k. Some links are loose, for example a question tied to 20 facts. GitHub lists the licence as Apache 2.0, but the README shows an MIT badge.

### BEAM: the second test
- One subject for about 540k tokens, with 20 questions at the end. It shows what happens when topics **can't** help.
- Its evidence sits mostly early in the chat, which is hard for "drop the oldest". So it must not be the only result.
- Of 30 questions read by hand, nearly all marked messages held the answer. One gold answer did not match its instruction. Summary questions mark up to 30 messages.

### Development and final chats
PRISM may be improved only on development chats: BEAM's 100K set, RealMem's two shortest chats (`Kenta_Tanaka`, `Lin_Wanyu`), and LongMemEval questions outside the 60 chosen for the test. No title appears in both BEAM sets. **The other chats are kept for the final result.**

## Running it
```
python -B tests/Evaluation/check.py                                        is the test itself right?
python -B tests/Evaluation/01_context_clipping/run.py realmem_dev          small RealMem test
python -B tests/Evaluation/01_context_clipping/analyse_realmem.py          its results
python -B tests/Evaluation/01_context_clipping/run.py quick                small BEAM test
python -B tests/Evaluation/01_context_clipping/analyse.py                  its results
```
**Topic cards are written by an LLM** (`GeminiCardWriter`, needs `GEMINI_API_KEY` with credit). Each card is saved, so a repeat gives the same result and costs nothing. `check.py` uses keyword cards, because it only checks the test itself.

`data/quick_random_cards` and `data/realmem_dev_random_cards` are **provisional**: the offline card writer of that time picked its keywords at random, so PRISM's topics changed from run to run. The normal model and plain search are not affected. To see them, pass the folder name to the analysis script.

Datasets go in `.prism/datasets/` and embeddings in `.prism/eval_cache/`. Git ignores both. `data/` holds only message numbers, no dataset text.

## Sources
- RealMem: https://arxiv.org/abs/2601.06966, https://github.com/AvatarMemory/RealMemBench (commit `67afd089`)
- BEAM: https://arxiv.org/abs/2510.27246, https://huggingface.co/datasets/Mohammadta/BEAM (CC BY-SA 4.0)
- LongMemEval: https://arxiv.org/abs/2410.10813, https://github.com/xiaowu0162/LongMemEval (MIT)
- SCALE-QA: https://arxiv.org/abs/2608.25655, https://github.com/LordTARN1SHED/SCALE-QA (CC BY 4.0)
- EverMemBench: https://arxiv.org/abs/2602.01313
- LoCoMo: https://github.com/snap-research/locomo (CC BY-NC 4.0)
