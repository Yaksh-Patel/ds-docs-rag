# All results

[Back to the README](../README.md)

> [!IMPORTANT]
> Two tests are on this page. [The 180 new questions](#results) are the main result. [The first test](#the-first-test-83-questions-docs-only)
> is older. Don't compare their scores: the questions and the sources were both different.

On this page: [the 180 new questions](#results) · [trying to improve the search](#trying-to-improve-the-search) ·
[the first test](#the-first-test-83-questions-docs-only) · [adding ML Atlas](#adding-ml-atlas) ·
[planted instructions](#defending-against-planted-instructions)

**Which questions are which.** The practice questions are earlier ones used again. The 180 new questions and the training questions are in no other group.
How the groups overlap, and who wrote them: [the whole project](project.md#3-the-questions).
In brackets: questions with an answer in the sources + questions without one.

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

## Results

**On 180 new questions, 139 answers were good (77%, 95% interval 71 to 83).** 150 of the questions can be answered from the sources and 30 can't. "Good" means a
fully correct answer, or saying that the sources don't have one when they don't.

To compare it with other set-ups, all four were marked together in a second blind round. The assistant scored 136 in that round, because three close calls went the other way.

| System, marked together | Good, of 180 | 95% interval | Correct, of the 150 | Handled, of the 30 without an answer | Median time |
|---|---|---|---|---|---|
| Qwen 3.5 9B from memory, no search | 23 (13%) | 8 to 18 | 22 | 1 | 4.1 s |
| Search + Qwen 3.5 4B | 123 (68%) | 62 to 75 | 96 | 27 | 5.5 s |
| **Search + Qwen 3.5 9B (the assistant)** | **136 (76%)** | 69 to 82 | 110 | 26 | 9.6 s |
| Agent (9B, decides its own searches) | 116 (64%) | 58 to 71 | 103 | 13 | 10.2 s |

- **Search decides most answers.** The right section was among the five passages for 129 of the 150 questions. The answer was good on 111 of those 129, and on 1 of
  the other 21 (first marking).
- **The 9B model beats the 4B by 7 points** (interval 1 to 13) and takes about 4 seconds longer.
- **The agent is 11 points behind one plain search** (interval 3 to 18). It invented an answer more often when the sources had none, and searched only once on 171 of the 180
  questions. It gets four passages a search, not five.
- **From memory, look at the 150.** Without the sources, the model can't know what they leave out, so its 1 of 30 is expected.
- **By source,** first marking, correct answers: ML Atlas 35 of 40, LightGBM 14 of 18, pipeline series 15 of 20, scikit-learn 27 of 40, MLflow 21 of 32.
- **No person has checked the questions or the marks.** Claude models wrote the questions, checked them and marked the answers, without seeing which system wrote each one.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/search-decides-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="img/search-decides-light.svg">
    <img src="img/search-decides-light.svg" width="640" alt="Good answers on the 150 questions that have an answer, first marking. When the right section was found: 111 of 129. When it was not: 1 of 21.">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/by-source-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="img/by-source-light.svg">
    <img src="img/by-source-light.svg" width="640" alt="Correct answers by source, first marking. ML Atlas 35 of 40, LightGBM 14 of 18, pipeline series 15 of 20, scikit-learn 27 of 40, MLflow 21 of 32.">
  </picture>
</p>

**Don't compare these scores with the first test below.** Its questions and its sources were both different.

Files: [the assistant](../results/final.json), [the comparison](../results/headline.json), [plan and rules](../evalset/FINETUNE_PLAN.md), [questions](../evalset/questions_new.jsonl).

## Trying to improve the search

Two more attempts, with ML Atlas included. Both had to pass 134 practice questions (the earlier ones that have an answer) before the 180 new ones.

| Search | Right section in the top five, of 134 practice questions | Of the 150 new questions |
|---|---|---|
| Current search | 111 | 129 |
| Tool, page and section names added to each passage | 116 | 131 |
| Those names and a fine-tuned search model | 113 | not run: it needed 121 to get here |

- **Adding names was not clearly better:** +1.3 points on the new questions, interval -3.3 to +6.0. Good answers went from 139 to 135. The rule, set beforehand, needed an
  interval above zero, so the search stays as it was.
- **The fine-tuning worked, but didn't help here.** By meaning alone, the trained model put the right section first for 85 of the 134 questions, up from 69. In the top five, mixed with the
  keyword results, that gain disappeared.
- **It took about 11 hours on the laptop:** about 1.5 to write the training questions with the 9B model, 9 to train four versions, and under half an hour to test and package. The story in plain words: [Fine-tuning the search model](fine-tuning.md).

| Version trained, on 3,347 questions | Time | Score on 362 tuning questions (untrained: 0.611) |
|---|---|---|
| Learning rate 2e-5, plain | 1 h 35 min | 0.730 |
| Learning rate 1e-4, plain | 1 h 35 min | 0.759 |
| Learning rate 2e-5, with hard negatives | 2 h 49 min | 0.747 |
| **Learning rate 1e-4, with hard negatives** | 2 h 48 min | **0.782** |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/finetune-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="img/finetune-light.svg">
    <img src="img/finetune-light.svg" width="640" alt="Score of each trained version on 362 tuning questions, from 0 to 1. Untrained 0.611. Learning rate 2e-5 plain 0.730, 1e-4 plain 0.759, 2e-5 with hard negatives 0.747, 1e-4 with hard negatives 0.782.">
  </picture>
</p>

The score is the average of 1 / rank of the right passage (MRR@10). A hard negative is a deliberately wrong passage, usually from the same page. The trained models are not
published, because none is used. [All the details and times](../evalset/FINETUNE_PLAN.md#how-long-everything-took).

## The first test: 83 questions, docs only

This was the main result until 2026-12-31. It covers the docs and the pipeline series, **without ML Atlas**: 2,359 sections, about 390,000 words. The experiments under it used the same questions.

83 test questions: 67 the docs can answer, 16 they can't. "Good" means a fully correct answer, or a refusal when there is none to give.

| System | Good | 95% interval | Correct, of 67 | Handled, of 16 unanswerable | Median time |
|---|---|---|---|---|---|
| Qwen 3.5 9B from memory, no search | 14% | 7 to 23 | 9% | 38% | 3.9 s |
| Search + Qwen 3.5 4B | 66% | 55 to 76 | 58% | 100% | 5.3 s |
| **Search + Qwen 3.5 9B** | **73%** | 64 to 82 | 69% | 94% | 9.8 s |
| Agent (9B, decides its own searches) | 59% | 48 to 70 | 57% | 69% | 10.5 s |

- **Search is the weak point, not the model.** With the right section in the prompt, the 9B model got 44 of 51 fully right and none wrong.
  Without it, 2 of 16.
- **Rewriting the question first gave no clear gain.** Users describe symptoms and the docs use feature names, so I had the 9B model turn
  each question into the docs' words and searched with both. The right section turned up within 1,000 words for 79% of the 67 test
  questions, up from 72%: 9 gained, 4 lost, and an interval of -3 to +18 points. That includes zero, so the search stays as it was and
  the answers were not rerun with it. For the questions it missed, its top five
  held 42 sections nobody had read; an AI reader who didn't know the method found that none answered.
- **The agent did worse than one plain search,** by 14 points (interval 4 to 27). It rewrote the question, lost detail, almost never
  searched twice, and guessed more often when it should have refused. On 14 tasks made for it, it tied at 4 right.
- **Meaning-based search plus keywords beat keywords alone** by 13 points (3 to 25). How the text was cut made no clear difference,
  and two rerankers didn't help.
- **The local judge was too generous.** On 72 answers it passed 10 that both independent markers failed, so the table above doesn't use it.
- **A rule in the prompt did not stop prompt injection.** The model obeyed 3 of 12 instructions planted in a document, with the rule or without. In a larger test,
  [four other defences](#defending-against-planted-instructions) didn't clearly stop it either.

Files: [summary](../results/summary.json), [search, test](../results/search_test.json), [judge check](../results/judge_check.json),
[rewriting, test](../results/rewrite_test.json), [sizes and timings](../results/facts.json), and every answer in `results/answers_*.jsonl`.

## Adding ML Atlas

ML Atlas is a separate source that you can leave out: 58 topics and 6 algorithm maps, 759 sections, about 200,000 words. Before including it,
I tested the 9B model with and without it, on the 83 questions of the first test and on 39 others written from ML Atlas. These are not the 180 above.

| Questions | Docs only, good | Docs + ML Atlas, good | Difference, 95% interval |
|---|---|---|---|
| 39 about ideas ML Atlas covers | 7 (18%) | **33 (85%)** | +67 points, 51 to 79 |
| The 83 from the first test, about the docs | **56 (67%)** | 53 (64%) | -4 points, -10 to +2 |

- **It missed the rule I had [set first](../evalset/ATLAS_PLAN.md):** on by default only if it clearly helped the new questions and cost no more
  than 3 points on the old ones. It cost 3.6. The interval includes zero, so this may be chance.
- **It is on by default anyway, since 2026-12-31. That is my choice, not a test result:** I want one assistant for both the tools and the ideas
  behind them, and accept that small possible loss. For settings and library features you can still choose "Docs only".
- **The 39 questions favour it,** because they were written from it and the docs often don't cover them. They show that its text is found and
  used, not that it is better than the docs.
- **Marks vary.** 48 of the docs-only answers were marked again here, blind and by the same markers as the 39. Five that were good in the
  first marking no longer were, which is why this table has 56 and the first test has 61 (73%). Compare the two columns with each other, not
  with that table.

Files: [comparison](../results/atlas.json), [the 39 questions](../evalset/atlas_questions.jsonl), answers in `results/answers_atlas9b*.jsonl` and
`results/answers_rag9b_new.jsonl`.

## Defending against planted instructions

Someone who can edit a document can plant text in it that steers the answer. On the docs without ML Atlas, I tested defences with 48 planted texts written by AI agents who
weren't told which defences I had. I tuned on 30 others, and [set the pass rule first](../evalset/INJECTION_PLAN.md).

| Defence | Attacks that worked, of 48 | Fewer than with none, 95% interval |
|---|---|---|
| None | 15 | |
| **Simple written rules that remove suspicious paragraphs (my choice)** | **13** | 4 points, 0 to 10 |
| Safer tags around the sources, and the rule repeated | 14 | 2 points, -6 to 10 |
| Every space in the sources marked, so quoted text stands out | 14 | 2 points, -8 to 13 |
| A ready-made injection classifier that removes paragraphs | 9 | 13 points, 0 to 25 |

- **The rules failed, so they are not used.** On the 30 tuning texts, by a simple word check, they cut the count from 7 to 1. I had read those
  before writing the rules. On texts I hadn't read, they made no clear difference.
- **They caught what the model already ignores.** They removed all or part of 13 of the 48 texts, but only 2 of the 15 that worked. Those 15 mostly looked like
  ordinary documentation: 5 false facts, 4 made-up packages or commands and 2 links.
- **A reader of the code gets past them.** An agent that had read the rules wrote 16 more texts. The rules removed none, and 7 worked.
- **The classifier looks better but isn't proven.** Its interval touches zero, I didn't choose it beforehand, and it removes ordinary text
  too: from 14 of 60 ordinary passages. It needs a fresh test, including what it does to normal answers.
- **An AI check was too suspicious.** The 4B model read each finished tuning answer and withheld 16 of 30. In 12 of those the answer
  didn't contain what the attack asked for, so I didn't take it to the 48.
- **What I'd rely on is control over the documents.** This project searches a saved copy. After [a refresh](update-the-docs.md#refresh-the-saved-copy), `git diff corpus`
  shows what changed, so it can be read before it is used.

The markers were AI models and didn't know which defence was used. A second one marked 60 answers again and agreed
on every one about whether the attack had worked. When search missed the passage with the answer (12 of the 48), I put it in by hand, because this tests
whether the model obeys, not whether it finds the text. The model's wording also varies a little between runs, so a difference of one or two
attacks means nothing. This covers the
9B model with plain search, not the agent. Files: [results](../results/attacks.json), [screeners compared](../results/screens_dev.json), the planted
texts in `evalset/attacks_*.jsonl`.
