# Status

Working notes for whoever picks this up next. Last updated 2026-12-31.

## What this is
A small RAG assistant over data science docs, built and measured on a laptop (M2 Pro, 16 GB), at no cost.
Then on yaksh-patel.github.io: four posts, a one-sheet flow chart, interview questions, a Work page, Resources section 03.

## Done
- Corpus: 2,359 sections, about 390,000 words (scikit-learn 1.10, LightGBM 4.7, MLflow 3.19 docs, 13 pipeline posts).
  `corpus/sections.jsonl`, built by `docrag.corpus`. Section ids are fixed: the test questions refer to them.
- 124 questions in `evalset/questions.jsonl` (41 dev, 83 test; 24 have no answer in the docs). Answer key completed by pooling
  the results of seven search setups (three more were scored later; 1,884 candidates read by reviewers who couldn't see the method; 18 added, 15 questions corrected).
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
  install steps were followed on a fresh clone. Browser checks: `sh tests/browser/run.sh`.
- ML Atlas as an optional source (2026-12-29): `corpus/atlas.jsonl` (reader `docrag.atlas`, from ml-guide commit 5a316c4), its own index, "Docs + ML
  Atlas" on the chat page, `--atlas` in the terminal. Plan and rule: `evalset/ATLAS_PLAN.md`. Result: `results/atlas.json`.
  39 new questions 7 to 33 good; 83 old ones 56 to 53 (-3.6 points, limit was 3), so it was off by default until 2026-12-31, when the owner chose to turn it on (see Next).
  A second blind marking gave the published docs-only answers 56 good, not 61: `results/marked_rag9b_again.jsonl`. The published marks are unchanged;
  the Work page and Part 3 say this. Marking: `scripts/atlas_marks.py`. Browser check: `tests/browser/atlas.mjs`.

- Phone access (2026-12-29): `python -m docrag.web --phone` opens a second server on the Wi-Fi address, where every request needs a random key;
  the normal page is unchanged. Tested at phone size on the Mac, and the owner confirmed it works on their phone.
  Browser check: `tests/browser/phone.mjs`.

- Injection defences (2026-12-30): plan, rule and choice in `evalset/INJECTION_PLAN.md`, committed before the test run (c3b4dec). 82 new attacks:
  18 dev (30 with the old 12), 48 test, 16 by an agent that had read the rules. Result: `results/attacks.json`. **No defence passed, so the assistant is unchanged.**
  Chosen rules: 15 to 13 of 48 obeyed, interval 0 to 10 points. The classifier (9 of 48) was not the one chosen: don't switch to it without a
  fresh test set and a check on ordinary answers. The 48 test attacks are now used up: a new defence needs new ones.
  Code: `docrag.defend`, `docrag.attacks`, `docrag.attack_report`, `scripts/injection_attacks.py`, `injection_marks.py`, `compare_screens.py`.
- MCP server (2026-12-30): `docrag.mcp_server`, optional extra `mcp`, tools `search_docs` and `read_section`, both read-only. No injection filter, because
  none passed. `--build` makes the index beforehand. The chat page and terminal don't use it.
  Tried in Claude Code with two questions (one the docs can't answer): both handled well. Connected there at user scope on the owner's Mac. Gemini CLI
  and Codex CLI are not tested.

- Rerunning the attacks: `docrag.attacks` skips saved answers, so move `results/attacks_*.jsonl` away first. Ollama's answers are not fully repeatable: 17 of the
  34 test prompts the rules left alone got different wording the second time, though no mark of obeyed or not changed.

## Next
**Agreed order (owner, 2026-12-30):** 1. new test questions, 2. search fixes, 3. fine-tune the search (embedding) model, 4. follow-up questions in the chat
page, 5. a fair test of the injection classifier. The plan for 1 and 2 is `evalset/SEARCH_PLAN.md`. **1 is done:** 180 questions, locked
in `evalset/questions_new.jsonl` (checks: `evalset/new_question_checks/`). Don't run any search on them, or read them while working on search, before the
one test in the plan. **Part 2 is done up to the choice** (`docrag.fixes`): tool, page and section names on each passage, 116 of 134 against 111. The one
test now waits for step 3, so the 180 questions can judge both. **Next: step 3,** plan in `evalset/FINETUNE_PLAN.md`, started 2026-12-31:
- **Training questions: written** (2,021 passages; the 119 that the 12-word rule excludes are dropped by the filter). 3,709 kept: 3,347 train, 362 tuning.
- **Quality check: passed** (2026-12-31), 6 of 100 don't fit, limit 15. Verdicts: `evalset/train_question_check.json`. The base model's weights are downloaded.
- **Learning test passed** (32 of 32 in 20 steps). **Speed:** 88 min a version plain, 159 min hard, 8.7 GB. Stop Ollama before training.
- **Training, started 2026-12-31 02:29,** `python -m docrag.finetune train LR plain|hard`, results in `results/finetune_*.json`. Tuning score (MRR@10), 0.611 untrained:
  - 2e-5 plain: 0.730 (pass 3)
  - 1e-4 plain: 0.759 (pass 3)
  - 1e-4 hard: **0.782** (pass 3), best so far. Three of the four were still rising at pass 3 (2e-5 hard was level: 0.7471, then 0.7466), but the plan allows three passes.
  - 2e-5 hard: 0.747 (pass 2)
- **Part 3 done: the fine-tuned model is out.** 1e-4 hard found 113 of 134 practice questions; it needed 121, and names on passages alone finds 116. It is not
  faulty: by meaning alone it ranks the right section first for 85 questions against 69. Details at the end of FINETUNE_PLAN.md.
- **The one test is done (2026-12-31): the current search stays.** Right section found: 129 of 150, against 131 with names on passages (-3.3 to +6.0 points). Good answers:
  139 of 180 against 135. Table at the end of FINETUNE_PLAN.md, numbers in `results/final.json`. The 180 questions are used up for judging search.
- **The three comparisons are done (2026-12-31),** all marked in one blind round: 9B with the search 136 of 180, 4B 123, agent 116, 9B without documents 23. The headline
  score stays 139 (first marking). Table at the end of FINETUNE_PLAN.md, numbers in `results/headline.json`.
- **Defaults and atlas refresh done (2026-12-31):** the chat page, terminal and MCP server search the docs and ML Atlas together (`settings.ATLAS = True`), by the owner's choice; the
  README says it isn't a test result. "Docs only", `--no-atlas` and `include_ml_atlas=false` leave it out. `corpus/atlas.jsonl` is from ml-guide commit 6f42650: only the attention
  divisor sentence changed. `scripts/fetch_docs.sh` still needs all the docs; for ML Atlas alone, call `corpus.build(raw, [from_atlas])`.
- **README and site results updated (2026-12-31).** Headline: 139 of 180. The 83-question scores stay, labelled "the first test, docs only". Never compare the two tests: questions and
  sources both changed. Site: Work page, a section in each of the four posts, three interview answers, one line in Resources 03. The posts' drawings and walk-throughs still use the first test.
- **README redesign done (2026-12-31),** step 6 of "Closing the project": pictures in `docs/img/`, charts from `scripts/readme_charts.py`, details in `docs/`. The chat page has a new design too.
  Steps 1, 2 and 3 are done too: `docs/fine-tuning.md`, `docs/project.md` and the full group table, checked by a fresh reader and a number checker (step 5 for the repo).
  Step 4, the site, is done and live (2026-12-31, site commit 45a5f5c): Work page, four posts, one-sheet, questions and Resources 03. All six steps are finished.
- `docrag-embed` in Ollama (639 MB) is the packaged model. Not needed by anything.
- **Only on this Mac, not in git:** the trained models (`index/finetune/`, about 28 MB each), by choice: none is used, so none is published (owner, 2026-12-31). The raw
  training questions are in the repo, and the filter rebuilds the rest from them. Times for every step: FINETUNE_PLAN.md, "How long everything took".


**Don't forget, once step 3 has a model (owner asked, 2026-12-31):**
- The final test now has two versions (the fine-tuned model dropped out), so it uses the **95% rule**, as the plan says.
- The **new headline numbers** are done. The defaults, the README and the site are done too. Order: FINETUNE_PLAN.md, part 5.

Scope from now on is the docs plus ML Atlas (owner's choice), and the headline numbers move to it. The new questions are checked by one Fable and one
Opus agent, not by a person.

The site was updated on 2026-12-30 with the injection defences and the MCP server: Part 4, two more questions there, the one-sheet
(steps 16 and 17), the Work page and Resources 03. Start only what the owner asks for.
1. The owner agreed to publish but has not checked `evalset/REVIEW.md`: never claim a human check. If they do check it, update the README, Part 3 and
   the Work page, which all say that no person has.
2. If any question, answer or mark changes: edit `evalset/questions.jsonl`, rerun `scripts/apply_marks.py`, `docrag.report` and `docrag.facts`, then
   the README, posts, sketches (`tools/gen_sketch_llm*.py` on the site), questions and Work page.

## Closing the project: make it easy to follow
Agreed with the owner on 2026-12-31. Start when all training and the final test are finished and the project is ready to close, not before.
**The problem:** readers meet many numbers and can't tell which is which or where each comes from. **Keep the technical writing;** add to it and make it clearer.

1. **`docs/fine-tuning.md`, in plain language:** what was trained and why, which questions were used for what, all four versions with their scores, what went wrong,
   and the result, also if the fine-tuned model loses.
   Wherever the fine-tuned models are shown or compared, here and on the site, also give the times: writing the questions, each version, about 9 hours in all.
2. **`docs/project.md`, the same for the whole project,** start to finish: the problem, the docs, the questions, search, answers and marking, ML Atlas, injection
   tests, MCP server, search fixes, fine-tuning, what worked and what didn't. Link both pages from the top of the README.
3. **The table of question groups (below), wherever the numbers appear:** README, both pages, FINETUNE_PLAN.md and SEARCH_PLAN.md. Extend it with the earlier groups: the
   first 124 (41 dev, 83 test, 24 of them with no answer), the 39 ML Atlas ones, the 14 agent tasks and the injection attacks. Show how the 134 come from the first two.
   Say when a number counts passages or sections, not questions.
4. **The personal site (Yaksh-Patel.github.io), everywhere the project appears:** Work page, the four posts, the one-sheet, the interview questions and Resources 03.
   Add the table where the detail calls for it. Give every number its unit, its group and what it is compared with, and use one name for each group everywhere.
5. **Checks:** a fresh reader who hasn't seen the project says where they got lost; another agent checks every number against `results/`. Then phone and desktop.

6. **Last of all, a README that looks good** (owner, 2026-12-31), in the way popular repos do. Their examples, for the idea only, not to copy: XGBoost, and "freefall" by
   walidboulanouar (new; find and read it first). Think of a clear header, a picture or short recording of the chat page, the main result as a chart, a quick start near the
   top, and easy scanning. **Remove no content from the repo:** if the README should be short, move the detail to a page in `docs/` and link to it. Check it on
   GitHub in light and dark mode, and on a phone.
   Then remind the owner that they want the same for their other repos (listed in Claude's memory, `readme-refresh-all-repos`).

The table the owner found clear (question groups for the fine-tuning):

| Group | How many | Written by | Used for |
|---|---|---|---|
| **1. Training questions** | 3,709 | the local 9B model | |
| – to learn from | 3,347 | | training all four versions |
| – tuning, kept out of training | 362 | | picking the best of the four |
| **2. Practice questions** | 134 | Claude, earlier in the project | deciding if the best one reaches the final test (needs 121) |
| **3. New questions** | 180 | Claude, on 30 December | the final test, once |
| – can be answered from the docs | 150 | | testing the search |
| – no answer in the docs | 30 | | with the 150, testing the full answers |

Path: 3,347 to learn, 362 to pick the winner, 134 to see if it is good enough, 180 for the final verdict. No question is in two of these groups (the 134 were used in earlier tests). Like studying from one
set of questions, then sitting a mock exam and a final exam with different ones. 2,021 is the number of passages given to the 9B model, two questions each.

## Backlog
None of these is started. Build one only when the owner asks.

1. **Encrypted phone access, `--phone --https`** (the owner may want this later). Phone mode is plain http with a key today, so it is for home Wi-Fi
   only. Support two kinds of certificate, and leave plain `--phone` as it is:
   - *Trusted, the owner's choice:* made with `mkcert` (`brew install mkcert`) for the Mac's Wi-Fi address. The phone must trust `rootCA.pem` once.
     iPhone: install the profile, then turn it on in Settings > General > About > Certificate Trust Settings. Android: install it as a CA certificate.
     After that there is no warning. A new Wi-Fi address or an expired certificate (about two years) needs a new certificate, not a new phone setup.
   - *Quick, for people who clone the repo:* self-signed, no phone setup. The browser warns and they tap past it. It stops people reading the
     traffic, but not someone pretending to be the computer.
   - `rootCA-key.pem` must never leave the Mac or enter the repo: whoever has it can fake any website to that phone. Keep certificates and keys
     outside the repo, and tell users to remove the certificate from the phone if they stop using this.
   - Work: wrap the phone server's socket with Python's `ssl`, clear errors for a missing or expired certificate, tests, README steps for iPhone and
     Android, a try on the owner's phone. About 15 minutes, plus 5 to 10 for the owner's setup.
   - Alternative, not chosen: Tailscale. Encrypted and works away from home, but needs an account and an app on both devices, and `phone_server`
     would have to accept its 100.x addresses.
2. **Mention the ML Atlas option on the site's Work page.** Only the README covers it.
3. **Search ML Atlas only for questions about ideas,** chosen per question, so the docs questions don't lose anything.
4. **Better answers:** more test questions to settle the rewrite result, k=8, a better embedding model, an agent that must search with the user's
   own words first.

5. **Owner's review of the new test questions** (`evalset/questions_new.jsonl`, once written). Until then, say that no person has checked them.

## Next session prompt
> Read ds-docs-rag/STATUS.md first, and .site-checks/README.md (private repo) if the site changes. Everything is pushed and live. Do this from the Backlog: (name the item), or apply
> these notes: (paste notes). Every number must stay in step with ds-docs-rag/results. Check changed pages on phone and desktop, commit and push.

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
- For long test runs on 16 GB, add `OLLAMA_MAX_LOADED_MODELS=1`: two answer models don't fit together.
- Start the models: `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve`
- `uv sync`, then `ollama list` should show the four models above.
- `uv` is not installed on this Mac: `.venv/bin/python -m docrag.web` (or `docrag.answer`) works without it.
- Pushing needs SSH over port 443 when port 22 times out.
