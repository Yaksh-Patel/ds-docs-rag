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

- Site (2026-12-29, repo Yaksh-Patel.github.io): four posts (series key `llm-app`), `/blog/llm-sheet/`, `/blog/llm-questions/` (32 questions),
  Work page `docs Q&A`, Resources section 03, and one link each from ML Atlas topics 42, 44, 45 and 64. A fresh reviewer checked every number
  against `results/`; another read it as a newcomer. Page checks clean on phone and desktop.
- Chat page for the browser (2026-12-29): `python -m docrag.web`, one local server file and `page.html`, no new packages. The README's
  install steps were followed on a fresh clone. Browser test: `../.site-checks/chk/ragweb.mjs`.
- ML Atlas as an optional source (2026-12-29): `corpus/atlas.jsonl` (reader `docrag.atlas`, from ml-guide commit 5a316c4), its own index, "Docs + ML
  Atlas" on the chat page, `--atlas` in the terminal, `settings.ATLAS = False`. Plan and rule: `evalset/ATLAS_PLAN.md`. Result: `results/atlas.json`.
  39 new questions 7 to 33 good; 83 old ones 56 to 53 (-3.6 points, limit was 3), so it is off by default. Don't turn it on without a new test.
  A second blind marking gave the published docs-only answers 56 good, not 61: `results/marked_rag9b_again.jsonl`. The published marks are unchanged;
  the Work page and Part 3 say this. Marking: `scripts/atlas_marks.py`. Browser test: `../.site-checks/chk/ragatlas.mjs`.

## Next
Nothing is pending. Start only what the owner asks for.
1. The owner agreed to publish but has not checked `evalset/REVIEW.md`: never claim a human check. If they do check it, update the README, Part 3 and
   the Work page, which all say that no person has.
2. If any question, answer or mark changes: edit `evalset/questions.jsonl`, rerun `scripts/apply_marks.py`, `docrag.report` and `docrag.facts`, then
   the README, posts, sketches (`tools/gen_sketch_llm*.py` on the site), questions and Work page.
3. Ideas, none started: search ML Atlas only for questions about ideas (route by question type), more test questions to settle the rewrite result, k=8, a better embedding model, an agent that must search with the
   user's own words first.

## Backlog
- **Open the chat page on a phone** (owner's idea, 2026-12-29; "not now", so build it only when asked). Today the server listens on 127.0.0.1 and
  `Handler._allowed` refuses any other Host. Plan: an opt-in `python -m docrag.web --phone` that listens on the Mac's Wi-Fi address, prints a link
  with a random key (`http://<mac-ip>:8017/?key=...`), requires the key on every request and accepts that address as Host. The default stays
  local only. Same Wi-Fi only, not encrypted, so home networks only; the Mac must be awake with Ollama running, and macOS may ask to allow
  incoming connections. Add tests for a missing or wrong key, a README section, and a try on a real phone. About 10 minutes.

## Next session prompt
> Read ds-docs-rag/STATUS.md and .site-checks/README.md. The LLM app series is live. Apply my notes on it: (paste notes). Every number must stay in
> step with ds-docs-rag/results. Check changed pages on phone and desktop, commit and push.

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
- No live chatbot on the site: GitHub Pages can't run a model. The chat page comes with the repo and runs locally.

## Restarting after a break
- Start the models: `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve`
- `uv sync`, then `ollama list` should show the four models above.
- `uv` is not installed on this Mac: `.venv/bin/python -m docrag.web` (or `docrag.answer`) works without it.
- Pushing needs SSH over port 443 when port 22 times out.
