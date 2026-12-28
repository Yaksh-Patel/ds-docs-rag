# ds-docs-rag

An assistant that answers data science questions from real documentation, cites its sources and says so when the docs don't have the
answer. It runs on a laptop with open models, at no cost. The point of the project is the measuring: 83 held-back test questions,
an answer key completed by pooling, and a check on the judge itself.

**Docs:** the scikit-learn 1.10, LightGBM 4.7 and MLflow 3.19 documentation, plus my
[13-part data science pipeline series](https://yaksh-patel.github.io/blog/pipeline-sheet/). 2,359 sections, about 390,000 words.

## Results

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
- **A rule in the prompt did not stop prompt injection.** The model obeyed 3 of 12 instructions planted in a document, with the rule or without.

Files: [summary](results/summary.json), [search, test](results/search_test.json), [judge check](results/judge_check.json),
[rewriting, test](results/rewrite_test.json), [sizes and timings](results/facts.json), and every answer in `results/answers_*.jsonl`.

## Run it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com), about 10 GB of disk and 16 GB of memory.

```sh
git clone https://github.com/Yaksh-Patel/ds-docs-rag && cd ds-docs-rag
uv sync
ollama serve &                       # skip this if the Ollama app is already running
ollama pull qwen3-embedding:0.6b && ollama pull qwen3.5:9b
uv run python -m docrag.answer "Why did my ROC AUC move after I calibrated the model?"
```

The first question builds the search index, which takes a few minutes. With less memory, pull `qwen3.5:4b` and set `ANSWER` to it in
`src/docrag/llm.py`.

## Rerun the tests

```sh
uv run pytest                                             # fast, needs no model
uv run python -m docrag.evaluate dev                      # search methods; then test
uv run python -m docrag.runs rag9b rag4b closed9b agent9b # answers, saved as they finish
uv run python -m docrag.injection
uv run python -m docrag.report
uv run python -m docrag.rewrite dev                       # rewriting the question: choose here, then test
uv run python -m docrag.facts
```

## How the test set was made

1. Questions were written from the docs in a user's words, with the sections that answer them ([rules](evalset/BRIEF.md)).
2. A third (41) were used for choosing settings. The other 83 were kept for the results above, apart from one early
   search scoring (see Limits).
3. The top results of seven search setups were pooled and read by reviewers who couldn't see which method found what. That added 18
   sections to the answer key and corrected 15 questions ([corrections](evalset/corrections.json)).
4. Answers were marked blind, without the system's name ([rules](evalset/marks/RULES.md)).

**Limits.** The question writers, reviewers and markers were larger AI models (Claude), and no person has checked their marks. Two of them, marking the same 72
answers separately, agreed on 94% of pass or fail decisions. 83 questions is a small test, so read the intervals. All search setups were
also scored on the test questions, after one round of scoring that led to the pooling step; the final choice used the tuning questions only.

## Licence

The code is under the [MIT licence](LICENSE). `corpus/` holds text from scikit-learn (BSD 3-Clause), LightGBM (MIT) and MLflow
(Apache 2.0), converted to plain text and split into sections; their licences are in [corpus/licences](corpus/licences).
