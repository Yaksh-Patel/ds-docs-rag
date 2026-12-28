# Status

Working notes for whoever picks this up next. Last updated 2026-12-29.

## What this is
A small RAG assistant over data science docs, built and measured on a laptop (M2 Pro, 16 GB), at no cost.
Then on yaksh-patel.github.io: four posts, a one-sheet flow chart, interview questions, a Work page, Resources section 03.

## Done
- Corpus: 2,359 sections, about 390,000 words (scikit-learn 1.10, LightGBM 4.7, MLflow 3.19 docs, 13 pipeline posts).
  `corpus/sections.jsonl`, built by `docrag.corpus`. Section ids are fixed: the test questions refer to them.
- 124 questions in `evalset/questions.jsonl` (41 dev, 83 test; 24 have no answer in the docs). Answer key completed by pooling
  every method's results (1,884 candidates read by reviewers who couldn't see the method; 18 added, 15 questions corrected).
  Plus 14 agent tasks and 12 injection tests.
- Search compared: `results/search_dev.json`, `results/search_test.json`. Chosen on dev: fixed 220-word chunks, hybrid, no reranker, k=5.

- Answers: `results/answers_*.jsonl`. Marks used for the scores: `results/marked_*.jsonl` (blind, larger models).
  The local judge's marks are `results/judged_*.jsonl`; it proved too generous (`results/judge_check.json`), so they are not used.
- Injection tests: 3 of 12 obeyed, with and without the prompt rule. Numbers are all in `results/summary.json` and the README.

- Search fix tested (2026-12-29): 18 ways of rewriting the question, chosen on dev, scored once on test. 72% to 79% found within 1,000
  words, interval -3 to +18 points: not clearly better by the rule set beforehand, so search is unchanged and no answers were rerun.
  `docrag.rewrite`, `results/rewrite_*.json`, `evalset/rewrite_check/`. Counts and timings for the posts: `docrag.facts`, `results/facts.json`.

## Next
1. Site work is under way (repo Yaksh-Patel.github.io; brief in `../.site-checks/LLM_BRIEF.md`): four posts, one-sheet, questions, Work page,
   Resources section 03, ML Atlas links.
2. The owner is happy to publish but has not checked `evalset/REVIEW.md`: never claim a human check.
3. If any question or answer changes: edit `evalset/questions.jsonl`, rerun `scripts/apply_marks.py` and `docrag.report`, update the README.
4. Ideas, none started: more test questions to settle the rewrite result, k=8, a better embedding model.

## Notes for the posts
- Five failures worth telling: mlf-07 (cited, faithful to its source, answers a different question), lgb-13 (wrong neighbour in a long
  parameter list, and misread), skl-05 (user never says the feature's name), lgb-02 (answer in the FAQ in other words), una-06 (invents a
  default the docs never state, with a citation). Full text in `results/answers_rag9b.jsonl`.
- Main thread: users describe symptoms, docs use feature names, so search fails first. Rewriting the
  question first is promising, not proven.
- Say plainly that larger AI models wrote the questions and marked the answers. Claim a human check only if the owner did one.
- Reranker wording: "didn't help", not "hurt": the intervals include zero.

## Decisions
- Local models only: qwen3.5:9b and :4b answer, gemma4:e4b was tried as judge, qwen3-embedding:0.6b embeds. Rerankers: MiniLM, BGE base.
- Settings are chosen on dev questions; test is reported once.
- No vector database: a few thousand vectors don't need one.
- No live chatbot on the site. Saved real answers instead.

## Restarting after a break
- Start the models: `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve`
- `uv sync`, then `ollama list` should show the four models above.
- `uv` is not installed system-wide on this Mac: `.venv/bin/python -m ...` works without it.
- Pushing needs SSH over port 443 when port 22 times out.
