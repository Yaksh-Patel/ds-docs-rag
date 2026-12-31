# Fine-tuning the search model

Written on 2026-12-31, before any training data was made and before any search on the 180 new questions. Follows [SEARCH_PLAN.md](SEARCH_PLAN.md).

- **Goal:** teach the search model (`qwen3-embedding:0.6b`, Apache 2.0) that questions about symptoms belong with passages that use feature names.
- **Starting point:** on the 134 practice questions, the current search finds 111 and names on passages finds 116.
- **Cost:** none. Everything runs on the laptop (M2 Pro, 16 GB).

## Which questions are which

Added on 2026-12-31, after the tests, to make the numbers easier to follow. The rules in this plan are unchanged. "Tuning set" below is the 362 tuning questions, and "agent questions" are the agent tasks.
**Counts of passages, not questions:** 3,404 (all), 2,021 (given to the 9B model, two questions each) and 1,902 (left after the 12-word rule).
In brackets: questions with an answer in the sources + questions without one. In plain words: [Fine-tuning the search model](../docs/fine-tuning.md).

| Group | How many | Used for |
|---|---|---|
| **New questions** | 180 (150 + 30) | the main result, once |
| Practice questions | 134, all from the next three rows: the ones with an answer (33 + 67 + 34) | deciding whether a search change reaches the 180 |
| The first test, docs only | 83 (67 + 16) | the earlier scores, kept apart |
| Setting-up questions for the first test | 41 (33 + 8) | choosing the settings |
| Questions about ML Atlas | 39 (34 + 5) | deciding whether to add ML Atlas |
| Agent tasks | 14 (14 + 0) | comparing the agent with one plain search |
| Planted texts, not questions | 48, and 30 for tuning, and 16 by a writer who had read the defence | testing the defences |
| Training questions | 3,347, and 362 for tuning | fine-tuning the search model |

**Who wrote them.** The local 9B model wrote the training questions. Claude wrote the other questions, and AI agents wrote the planted texts.

**Where the 134 practice questions come from:** 33 setting-up questions + 67 from the first test + 34 about ML Atlas = 134. They are the
ones in those three groups that have an answer. The other 29 have none, so there is no right section for a search to find.

**What overlaps and what doesn't.** The 134 are the one group made of other groups' questions. The planted texts also borrow questions: 82 of the 94
sit in passages that answer a setting-up or first-test question. The 180 new questions and the training questions are in no other group.

## 1. Training data

- **Passages:** 1,902 of the 3,404. A passage is left out if even one word of it comes from a section in the answer key of the new, practice or agent
  questions, or if it repeats 12 words in a row from one. By source: ML Atlas 572, scikit-learn 500, MLflow 484, pipeline posts 317, LightGBM 29.
- **Questions:** two a passage, one describing a symptom or goal without the feature's name, one more direct. About 3,800 before filtering.
- **Writer:** the local `qwen3.5:9b`, not Claude. Claude models wrote the test questions, so training on Claude's questions could teach the model their
  style and flatter the result.
- **Filtering, by script:** drop questions that refer to the text ("in this section"), near copies of each other, and any that share most of their
  words with any test question.
- **Quality check:** a Claude agent reads 100 at random. If more than 15 don't fit their passage, the writing prompt is fixed and all are rewritten.
- **Tuning set:** the questions from 10% of the pages are kept out of training. They choose the settings, so the practice questions are used only once.

## 2. Training

- **Method:** LoRA, which trains a small add-on instead of the whole model, with `sentence-transformers`. Its authors
  [report](https://www.sbert.net/examples/sentence_transformer/training/peft/README.html) only a small loss of quality against full training.
- **Loss:** each question should score its own passage above the others in the batch (`CachedMultipleNegativesRankingLoss`, which fits larger batches in
  memory by working more slowly). Qwen's [guide](https://github.com/QwenLM/Qwen3-Embedding/blob/main/docs/training/SWIFT.md) recommends the same kind of loss.
- **Format:** as in the live search: the same instruction before each question, and names on each passage.
- **Avoiding wrong lessons:** two passages from one page are never in the same batch, because both may be correct.
- **Four versions, no more:** learning rate 2e-5 or 1e-4, each with and without one hard negative (a passage from the same page that doesn't overlap the
  right one). Up to three passes; the best pass on the tuning set is kept. Qwen's example uses 6e-6, but for training the whole model.
- **Timing trial first:** a few minutes, to measure memory and speed. If one version would take over 3 hours, the batch or the data is cut before the real runs.
- **Sanity check:** the code must first be able to learn 32 pairs by heart. If it can't, something is broken.

## 3. Choice, on the practice questions

- The best version on the tuning set is scored once on the 134, with names on passages, in the same search as now (keywords and meaning combined).
- New sections it finds are read blind by Opus and Fable, and added only if both agree, as before.
- **It goes to the final test only if it finds at least 121 of 134,** 5 more than names alone. Otherwise the final test has two versions, not three.
- It is scored as it would be used: merged, compressed like the current model, and run in Ollama. If Ollama can't load it, it runs in `sentence-transformers`,
  and the plain model is run the same way as a check.

## 4. The one test, on the 180 new questions

This replaces "The one test" in SEARCH_PLAN.md. All versions run at the same time, on questions no search has seen.

| Version | What it is |
|---|---|
| A | The current search |
| B | Names on passages |
| C | Names on passages and the fine-tuned model |

1. Write the final choice of C here and commit it.
2. Search the 150 answerable questions with all versions. Complete the answer key blind, then score once.
3. Answer all 180 with the 9B model under each version. Mark blind, mixed together, reusing answers where the passages are the same.

**Stricter rule, because two versions are compared with A.** More comparisons mean more chances to win by luck. So B and C each qualify only if:

- the **97.5%** interval of the gain over A is above zero (95% if C has dropped out and only B is left);
- good answers over all 180 fall by no more than 3 points;
- it adds no more than one second to a question.

**If both qualify,** C is used only if it finds at least 5 more of the 150 than B, since it means an extra model to download. If neither does, A stays.
Every result is published.

**What this test can see:** by simulation, a true gain of 10 points would show clearly 73% of the time under the stricter rule (82% under the old one),
8 points 60%, and 4 points 27%.

## 5. After the test, in this order

These wait for the test. The list is also in STATUS.md.

1. **New headline numbers** on the 180 questions, over the docs and ML Atlas and by source, with the search that is kept. Includes the 4B model, the 9B model
   without documents, and the agent (about an hour of answers).
2. **Defaults:** the chat page, terminal and MCP server search both sources, with the chosen version.
3. **Refresh `corpus/atlas.jsonl`,** which still has the attention divisor sentence the owner has since fixed. The headline numbers come first, so they
   describe the text that was tested.
4. **README and site,** with the older docs-only results labelled as such.
5. **If C wins,** ask the owner where to publish the model: people who clone the repo need to download it.

## Limits

- LightGBM has only 29 clean passages, so it gains least from training.
- Test questions come from other sections, but often from the same pages. The result says how well this works on these documents, not on new ones.
- The training questions are written by a small model and only sampled for quality.

## Details added on 2026-12-31, before any training

- A separate Opus agent checked the passages with its own code: none holds a word from an answer section. It found 120 that repeat an answer section's
  text, because the docs say some things twice. That led to the 12-word rule above (2,021 passages before it). It also led to comparing
  training questions with every test question, with word endings removed (half of the meaningful words shared is too close).
- The question prompt asks for one of five styles, because the first trial wrote nearly every question in the same way.
- **Settings, the same for all four versions:** LoRA rank 16 on the attention layers, no dropout, batches of 32 with no page twice, at most 512 tokens, AdamW with a 10%
  warm-up and then a linear fall, temperature 0.05 (the library's default). Code: `docrag.finetune`.
- **Hard negative:** a random passage from the same page that doesn't overlap the right one. If the page has none, one from the same source. Passages that repeat
  12 words in a row from the right one are never used: 13 of the first 403 picks did, because the docs repeat themselves.
- **Tuning score:** average of 1 / rank for the right passage, counted to rank 10 (MRR@10), in meaning search alone. The questions search the tuning pages and 800 other passages.
- **Learning by heart:** the 32 pairs are deliberately mismatched, because the plain model could already match correct ones.
- **Quality check, passed:** 6 of 100 questions don't fit their passage, all borderline (limit 15). Two Claude agents read 50 each. The sample was drawn from the
  472 questions that were ready then; passages are written in random order. Verdicts: `train_question_check.json`.
- **How the chosen version is packaged** (`docrag.tuned`, written before the choice): a copy of the file Ollama uses for the current model, with only the 112 trained tables
  replaced, compressed in the same way (Q8_0). Swapping in the untrained tables must give the current file back byte for byte. It is then checked on the tuning
  questions, before the practice questions are searched.

## Result on the practice questions (2026-12-31): the fine-tuned model is out

- **Tuning scores (MRR@10), untrained 0.611:** 2e-5 plain 0.730, 2e-5 hard 0.747, 1e-4 plain 0.759, **1e-4 hard 0.782**. Chosen: 1e-4 hard. Packaged for Ollama it
  scores 0.786, and the untrained model 0.608.
- **Found in the top five, of 134:** current search 111, names on passages 116, names and the fine-tuned model **113. It needed 121, so it doesn't go to the final test.**
  Against names alone it gains 2 and loses 5 (interval of the difference -6.0 to +1.5 points).
- **Answer key:** it brought 107 unread sections. Opus and Fable each read all of them blind and accepted the same 3, now in `practice_key.json`.
- **Why, checked after the decision:** the training did work. By meaning alone it ranks the right section first for 85 questions against 69, and in the top five for 114
  against 111. But most of that gain is in order within the top five, which this score doesn't count, and mixing in the keyword results loses the rest.
- **The final test has two versions, A and B,** so B needs the 95% interval, as section 4 says.
- Results: `results/finetune_*.json`, `results/practice_tuned.json`, `results/practice_search.json`.

### How long everything took

On a MacBook Pro (M2 Pro, 16 GB), one job at a time, on 2026-12-31. Wall-clock times, with loading and scoring (`results/finetune_times.json`).

| Step | Time | Tuning score |
|---|---|---|
| Write the training questions: two for each of 2,021 passages, by the local 9B model | 1 h 35 min | |
| Filter them: 3,709 kept | 3 s | |
| Learning test: 32 pairs by heart | 6 min | |
| Speed test | 5 min | |
| Train 2e-5, plain | 1 h 35 min | 0.730 |
| Train 1e-4, plain | 1 h 35 min | 0.759 |
| Train 1e-4, hard | 2 h 48 min | **0.782** |
| Train 2e-5, hard | 2 h 49 min | 0.747 |
| **All four versions** | **8 h 47 min** | untrained: 0.611 |
| Package the best one for Ollama and check it | 4 min | 0.786 in Ollama |
| Index 3,404 passages and search the 134 practice questions | 5 min | |

So about 9 hours of training and 11 hours in all. "Hard" takes longer because each question comes with a third text, the deliberately wrong passage. The two Claude
agents' reading isn't included.

**To repeat it:** the training questions are in the repo (`data/train_questions_raw.jsonl`), so the first step can be skipped. Run `python -m docrag.train_data filter`, which rebuilds the
same 3,709, then `python -m docrag.finetune train 1e-4 hard`, and so on. Scores may differ slightly. The trained models are not published, because none of them is used.

## Final choice, written before any search on the 180 new questions (2026-12-31)

- **C has dropped out.** The test compares A, the current search, with B, names on passages. Nothing else is tried on these questions.
- **B replaces A only if all three hold:** the 95% interval of the gain in questions found (of 150, right section in the five passages) is above zero; good answers over
  all 180 fall by no more than 3 points; it adds no more than one second to a question.
- **Answer key:** where either version misses, unlisted sections in either one's five passages are read blind by one Opus and one Fable agent, and added only if both accept.
  The locked question file isn't changed: additions go in `new_key.json`. **Then it is scored once.**
- **Answers:** the 9B model, with the current prompt. Identical passages in the same order reuse the answer. **Marking:** Opus agents, blind, the rules in
  `marks/RULES.md`, with both answers to a question marked by the same agent.
- Code: `docrag.final`, tried out beforehand on the practice questions only (111 and 116, as before).

## Result of the one test (2026-12-31): the current search stays

| On the new questions | A: current search | B: names on passages | B minus A (95% interval) |
|---|---|---|---|
| Right section found, of the 150 with an answer | 129 (86%) | 131 (87%) | +1.3 points (-3.3 to +6.0) |
| Good answers, all 180 | 139 (77%) | 135 (75%) | -2.2 points (-7.2 to +2.8) |
| – of the 150 with an answer | 112 | 110 | |
| – of the 30 with no answer in the docs | 27 | 25 | |
| Time to search, a question | 26 ms | 26 ms | |

- **B doesn't qualify:** it doesn't find clearly more. The other two conditions hold.
- **B gained 7 questions in search and lost 5.** Within the first 1,000 words it found 128 against 119, but that was the side measure, so it decides nothing.
- **Search decides most answers:** with A, 111 of the 129 answers were good when the right section was found, and 1 of 21 when it wasn't.
- **Answer key:** 300 unlisted sections read; both readers accepted the same 2. **Marking:** 299 answers by five Opus agents, blind. No person has checked the
  questions or the marks.
- **The 180 questions are now used up for judging search.** Results: `results/final.json`, `final_found.json`, `answers_final_*.jsonl`, `marked_final_*.jsonl`; marks: `evalset/final_marks/`.

## The other headline numbers, set before they were run (2026-12-31)

- **Compared with the 9B model and the current search,** on the same 180 questions over the docs and ML Atlas: the 4B model on the same passages, the 9B model without documents,
  and the agent (9B, its own searches, four passages each). Prompts and settings as before, except that the agent's tool description now also names ML Atlas.
- **Marking:** Opus agents, blind, the same rules. The 9B answers are mixed in and marked a second time, because an earlier set scored 61 good and then 56 when
  marked twice. The differences use this second marking. **The headline score stays the first one, 139 of 180,** and both are published.
- Nothing is chosen from these numbers. Code: `docrag.headline`.

## Result of the three comparisons (2026-12-31)

Good answers on the 180 new questions, all marked in the same blind round. "Difference" is the 9B model minus that row, with its 95% interval.

| Version | Good, of 180 | Of the 150 with an answer | Of the 30 with no answer in the docs | Difference, in points | Typical time |
|---|---|---|---|---|---|
| **9B model with the search (the assistant)** | 136 (76%) | 110 | 26 | | 9.6 s |
| 4B model, same passages | 123 (68%) | 96 | 27 | +7.2 (+1.1 to +12.8) | 5.5 s |
| Agent: 9B, does its own searches | 116 (64%) | 103 | 13 | +11.1 (+3.3 to +18.3) | 10.2 s |
| 9B model without documents | 23 (13%) | 22 | 1 | +62.8 (+54.4 to +70.6) | 4.1 s |

- **The headline score stays 139 of 180 (77%),** from the first marking, as set beforehand. The second gave the same answers 136; three marks changed, all close calls.
- **The documents matter most.** Without them the model has no way to know what the docs leave out, so its 1 of 30 is expected. Compare it on the 150: 22 against 110.
- **The 4B model** loses on questions that have an answer, not on the other 30. It is about 4 seconds faster.
- **The agent** loses mainly on the 30 questions with no answer in the docs, where it invents one more often. It searched 1.02 times a question on average, so
  it hardly used its freedom to search again. It also gets four passages a search, not five, so this compares two set-ups, not searching alone.
- **Marking:** 664 answers by eight Opus agents, blind; the other 56 plainly refused and are scored by rule. No person has checked the questions or the marks.
- **Text used:** ML Atlas as it was before one sentence in its attention topic was corrected, later the same day. To repeat the scoring exactly, use `corpus/atlas.jsonl`
  from the commit that added these results.
- Results: `results/headline.json`, `answers_new_*.jsonl`, `marked_new_*.jsonl`, `marked_final_A_again.jsonl`; marks: `evalset/headline_marks/`.
