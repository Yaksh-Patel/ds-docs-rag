# New test questions, then better search

Written on 2026-12-30, before any new question was written or any of these fixes was tried.

- **Scope:** everything here uses the docs and ML Atlas together: 3,118 sections, 3,404 passages. This becomes the project's default. It is the
  owner's choice of scope, not a test result: [the earlier rule](ATLAS_PLAN.md) kept ML Atlas off, because good answers on the 83 docs questions fell by 3.6
  points against a limit of 3. The README will say so.
- **Problem:** with ML Atlas included, search found the right section for 49 of the 67 docs questions in the test set, and for 30 of the 34 written from
  ML Atlas. With the docs alone it was 51 of 67, and in 8 of the 16 misses it had the right page but the wrong part of it.
- **Why new questions:** the 83 test questions have been scored many times and their misses read closely, so they can't judge a new fix fairly.

## Which questions are which

Added on 2026-12-31, after the tests, to make the numbers easier to follow. The rules in this plan are unchanged. "The 83 test questions" are the first test, docs only. The "practice set", or "old answerable questions", is the 134 practice
questions: its "100 about the docs" are 33 setting-up questions and 67 from the first test. **Counts of text, not questions:** 3,118 sections and 3,404 passages.
In brackets: questions with an answer in the sources + questions without one. In plain words: [The whole project](../docs/project.md).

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

## Part 1: new test questions

- **How many:** 180, of which 150 can be answered and 30 can't. By simulation, if a fix finds 10 points more, 60 questions would show it
  clearly only 43% of the time, 120 would 73% and 150 would 81%. A gain of 5 points would still usually be missed (29%).
- **Mix:** ML Atlas 40, scikit-learn 40, MLflow 32, pipeline posts 20, LightGBM 18, plus the 30 that nothing in the five sources answers.
- **Writers:** Claude Sonnet 5.6 agents, following [BRIEF.md](BRIEF.md). They don't see this plan, any search result or the old misses. They get the old
  questions only to avoid repeating them, and each new question's main section must be one the old answer key doesn't use.
- **Checkers:** one Claude Fable 5.2 agent and one Claude Opus 5.6 agent. Each checks all 180 without seeing the other's verdict. They check that the question is clear, that
  its listed sections support the answer and the required facts, that no other section contradicts it, and that an "unanswerable" one has no answer in
  any source.
- **Decision:** a question is kept if both pass it. If either objects, a writer fixes or replaces it and both check it again. After two failed
  rounds it is dropped and a new one is written. How often the two agreed is published.
- **No person has reviewed these questions,** and the README will say so. The owner's review is in the backlog in STATUS.md.
- **Then they are locked:** saved as `evalset/questions_new.jsonl` and committed before any search is run on them.

## Part 2: search fixes

**Practice set:** the 134 old answerable questions: 100 about the docs and 34 from ML Atlas. Nothing here is chosen using the new ones.

**Baseline:** the current search over the docs and ML Atlas, which sends the model five 220-word passages. It is scored on all 134 first. Every fix sends five of
the same passages, so none wins by sending more text.

| Fix | What changes | Settings tried |
|---|---|---|
| Labels | The tool, page and section names are added to each passage for searching only | on |
| Named tool | Passages from a tool named in the question (scikit-learn, LightGBM or MLflow) score higher; other sources stay in | score x1.1, x1.2 |
| Page first | Pages are ranked by their best three passages, then the five passages come from the top pages | top 2, 3 or 5 pages |
| Reranker | A second model re-sorts the top 30 | MiniLM, BGE |

- **Details, set before anything was scored** (`docrag.fixes`): the steps run in the table's order. A question that names several tools favours
  them all. If the top pages hold fewer than five passages, the next best from other pages fill in. The reranker reads the 30 best passages left
  after the earlier steps, with their labels if labels are on. Additions to the practice answer key are kept apart, in
  `evalset/practice_key.json`, so the published scores don't change.
- **Order:** each fix alone, then the best setting of each fix that gained, in pairs and all together. No other settings are added after seeing results.
- **Not tried:** adding the passages on either side. In the docs-only results it would have fixed 1 of the 16 misses.
- **Main score:** the right section is in the five passages sent. Found within 1,000 words, the earlier main score, is reported beside it.
- **Fair answer key:** fixes may find correct sections the key doesn't list. For questions where a method misses, unlisted sections in any
  method's top five are read blind, and correct ones are added for every method. This matters more now: the key for the docs questions was made
  before ML Atlas was added.
- **Choice:** the most practice questions found. If others are within 2 questions of it, the simplest wins (fewest fixes, then fastest).
- **Stop early:** if the choice finds fewer than 5 more questions than the baseline, there is no comparison on the new questions. Only the
  current search is run on them, for the headline numbers. They can still test the fine-tuned model later, since nothing was chosen using them.

## The one test

**Changed on 2026-12-31, before any search on the new questions:** the test waits for the fine-tuned search model, so that one set of questions can judge
both. It now compares up to three versions under a stricter rule: see [FINETUNE_PLAN.md](FINETUNE_PLAN.md). The original version is kept below.
The headline numbers move with it.

1. Write the choice at the end of this file and commit it.
2. Run the baseline and the choice on the 150 new answerable questions. Complete the answer key blind, as above, then score once.
3. Answer all 180 with the 9B model under both searches. Mark blind, mixed together. If the passages are the same, reuse the answer.

**Rule for the default:** the choice replaces the current search only if all three hold:

- it finds clearly more (the 95% interval of the paired difference is above zero);
- the share of good answers, over all 180, falls by no more than 3 points;
- it adds no more than one second to a question.

Otherwise the search stays as it is. The result is published either way.

## New headline numbers

- **Main results:** the search and answer scores on the 180 new questions, over the docs and ML Atlas, replace the docs-only ones as the headline.
- **Comparisons run again on the 180,** with the search that is kept: the 4B model, the 9B model without documents, and the agent.
- **Shown by source too,** so a gain on ML Atlas can't hide a loss on the docs.
- **Older results** (docs-only scores, question rewriting, planted instructions) stay in the README as earlier experiments, labelled docs only. The
  new classifier test, later, will use both sources.
- **Then updated to match:** the default in the chat page, terminal and MCP server, the README, and the site.

## Limits

- The questions are written and checked by Claude models, which may share blind spots. They may be easier or harder than real ones, but both searches
  face the same ones.
- New scores can't be compared directly with the old ones: the questions and the sources both changed.
- The best practice score is partly luck, so expect a smaller gain on the new questions.
- Once scored, these questions are used up for judging search. Fine-tuning the search model comes next, with its own plan. Unless Part 2
  stopped early, it needs another new test set. Either way, the sections its test questions come from must stay out of its training data.

## Choice, made on the practice questions before any search on the new ones (2026-12-31)

- **Answer key:** 44 additions across 18 practice questions, each accepted by both Opus 5.6 and Fable 5.2 (`evalset/practice_key.json`). Opus read 1,221
  unlisted sections after the single fixes. Fable read what Opus accepted, mixed with rejected ones. Both read the 28 more that the combinations found, and accepted none.
- **Found in the top five, of 134:** current search 111, labels 116, named tool 112 (both strengths), top 5 pages 112, top 3 pages 107, top 2 pages 105, BGE 106,
  MiniLM 102. Together: labels + named tool 116, labels + top 5 pages 117, named tool + top 5 pages 113, all three 117.
- **Chosen: labels alone.** It is within 2 questions of the best and the simplest. It gains 8 and loses 3, a net 5, which only just meets
  the minimum. The 95% interval of the gain is -1 to +9 points.
- **Expect an unclear result.** If the true gain is the 3.7 points seen here, 150 questions would show it clearly only about a third of the time.
- Results: `results/practice_search.json`, `results/practice_found.json`.

**Then changed, by the owner's decision:** with a gain this small the test would probably be unclear and would use up the questions. It waits for the
fine-tuned model ([FINETUNE_PLAN.md](FINETUNE_PLAN.md)). No search had been run on the new questions.
