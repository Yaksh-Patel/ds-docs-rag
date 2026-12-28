# Status

Working notes for whoever picks this up next. Last updated 2026-12-28.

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

## Running (each saves as it goes and skips what's done, so just start it again)
    python -m docrag.runs rag9b rag4b closed9b agent9b
    python -m docrag.runs --split tasks rag9b agent9b
    python -m docrag.injection ; python -m docrag.injection --bare

## Next
1. `python -m docrag.judge rag9b rag4b closed9b agent9b rag9b_tasks agent9b_tasks` (needs gemma4:e4b)
2. Check the judge: label about 60 answers independently, report agreement
3. Owner checks 30 questions: `evalset/REVIEW.md`
4. `docrag.report`: one summary with intervals and paired differences, in `results/summary.json`
5. README; push
6. Show the results to the owner BEFORE anything goes on the site  <- good place to start a fresh session
7. Site: four posts (search; grounded answers; evaluation; agent, safety, cost), one-sheet flow chart, interview questions,
   Work page, Resources section 03. Same style as the pipeline series.

## Decisions
- Local models only: qwen3.5:9b and :4b answer, gemma4:e4b judges, qwen3-embedding:0.6b embeds. Rerankers: MiniLM, BGE base.
- Settings are chosen on dev questions; test is reported once.
- No vector database: a few thousand vectors don't need one.
- No live chatbot on the site. Saved real answers instead.

## Restarting after a break
- Start the models: `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve`
- `uv sync`, then `ollama list` should show the four models above.
- `uv` is not installed system-wide on this Mac: `.venv/bin/python -m ...` works without it.
- Pushing needs SSH over port 443 when port 22 times out.
