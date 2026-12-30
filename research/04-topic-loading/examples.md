# Examples: PRISM against plain search

From the check test's stretches of RealMem's development chats, with the 3 best search hits first and then whole topics, and the topic rules of the check test. Numbers: `data/examples.json`, made by `scripts/examples.py`. Quotes are shortened. Both methods may use 85% of the window.

**How they were chosen:** all questions where one method had every needed message and the other did not were read: 7 times PRISM, on 6 different questions, and 2 times plain search. The two clearest wins and one loss are shown. They explain *how* the methods differ and are **not evidence of how often** PRISM wins. No chat model was run: the reply column is the dataset's own.

## Win 1: the message never names what it needs
`Lin_Wanyu`, message 1162, window 16k (the same at 32k)

> "I'm still not feeling great today, so detailed logistics are definitely out. Can we just do something super simple, anything at all, to keep the G318 plan moving?"

The easy task still open was the **packing list** for the cycling trip, begun about 100 messages earlier. The dataset's reply builds on it: it says that safety gear and clothing are covered and asks for one more item.

| Needed message | Rank in plain search, of 156 exchanges | Plain search | PRISM |
|---|---|---|---|
| 1053: the packing list is started | 74 | missing | present |
| 1058: first-aid kit, reflective vest | 33 | missing | present |
| 1061: padded shorts, jerseys, layers | 91 | missing | present |

**Why:** the question says nothing about packing, so its text is not similar to these messages. Gemini Decision gave the topic "Chengdu to Lhasa Cycling Packing List" the highest score (0.95) and the whole topic was loaded. None of the three came in as a search hit.

## Win 2: "what's in there?"
`Kenta_Tanaka`, message 1128, window 16k

> "I haven't had a chance to properly look at it, even on the train. [...] Could you just give me a quick summary of what's in there, or maybe show me the key details?"

"It" is the finished Kyoto itinerary from 55 messages earlier (1073): hotel, dates, and a rest period each day. The message names neither Kyoto nor a trip.

| Needed message | Rank in plain search, of 89 exchanges | Plain search | PRISM |
|---|---|---|---|
| 1073: the final itinerary | 38 | missing | present |

**Why:** the topic "Kyoto Trip Preparation Status" scored second (0.53) and was loaded. At 8k the itinerary did not fit and PRISM missed it too.

## Loss: a wrong topic score
`Kenta_Tanaka`, message 1142, window 16k

> "I have a high fever and a bad cough. I won't be able to speak for interview practice this week. Can we suspend all verbal sessions until I recover?"

| Needed message | Rank in plain search, of 96 exchanges | Plain search | PRISM |
|---|---|---|---|
| 1021: how to structure "Tell me about yourself" | 16 | present | **missing** |
| 1030, 1031: work on the elevator pitch | 35 | present | present |

**Why:** message 1021 was filed under "LumenPay Product Roadmap and Success Metrics", which scored 0.015 and ranked 22nd. The job search was split over several topics, and the search had this message only in 16th place, outside the 3 hits PRISM loads first.

In the other loss (`Lin_Wanyu`, message 1186) messages about the Lhasa trip had been filed under a New Zealand trip.

## What they show
- **Plain search needs the question to resemble the answer.** People often refer to earlier work without naming it ("keep the plan moving", "what's in there"). A topic brings that work back together.
- **PRISM depends on correct topics.** When a message is filed under the wrong one, only the search hits can save it.

## Before using them in the paper
- Repeat them with the final version, and look for examples in the eight unused chats.
- Show a loss next to the wins.
- With a chat model, compare the two real answers, not only what was in the context.
- RealMem is AI-generated and must be cited: https://github.com/AvatarMemory/RealMemBench
