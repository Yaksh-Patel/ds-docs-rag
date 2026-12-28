# Status

Working notes for whoever picks this up next. Last updated 2026-12-28.

## What this is
A small RAG assistant over data science docs, built and measured on a laptop (M2 Pro, 16 GB), at no cost.
Then on yaksh-patel.github.io: four posts, a one-sheet flow chart, interview questions, a Work page, Resources section 03.

## Done
- Corpus: 2,359 sections, about 390,000 words (scikit-learn 1.10, LightGBM 4.7, MLflow 3.19 docs, 13 pipeline posts).
  `corpus/sections.jsonl`, built by `docrag.corpus`. Section ids are fixed: the test questions refer to them.
- Code written: `corpus`, `chunks`, `search`, `llm`, `answer`, `evaluate` (search scores).

## In progress
- [ ] Test questions (3 writers, `evalset/part_*.jsonl`), then merge into `questions.jsonl` with a dev/test split
- [ ] Embeddings for three chunkings, in `index/` (not in Git)

## Next
1. `python -m docrag.evaluate`: pick the search method on dev only, put it in `settings.py`, report on test
2. Answer runs on test: 9B, 4B, no search (closed book), agent. Save every answer in `results/`
3. Judge with a different model family (gemma4:e4b), check the judge against hand labels
4. Owner checks about 30 questions and answers by hand
5. Agent with a search tool and a calculator; injection tests; cost, speed, logging
6. README, tests, CI; push
7. Show the results to the owner BEFORE anything goes on the site
8. Posts and pages on the site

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
