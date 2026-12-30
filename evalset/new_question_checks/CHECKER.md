# Checking new test questions

These questions test an assistant that answers from a fixed set of documents. You decide which ones are fit to use. Another checker does the same
job separately: don't look for their work, and don't open any `verdicts_*` file but your own.

Repo: this repo (read only). Rules the writers followed: `evalset/BRIEF.md`.
Documents, all five sources: `corpus/sections.jsonl` and `corpus/atlas.jsonl` (one JSON object a line: id, source, path, text, url).
Python: `.venv/bin/python`. Existing questions: `old_questions.txt` in this folder.
Don't open `results/`, `index/`, `STATUS.md`, `README.md` or anything else in `evalset/`, and don't run docrag's search. Use plain text search over
the corpus files.

For every answerable question, read its gold sections in full and check:
1. **Clear:** it can be understood without having seen a page, has one right answer, and sounds like a person at work.
2. **Supported:** the gold sections state the answer and every must_have fact. Outside knowledge doesn't count.
3. **Fair facts:** each must_have is really needed for a correct answer to the question as asked, and nothing essential is missing.
4. **Gold right:** each gold section alone gives most of the answer. For type "multi", both are needed together. If another section anywhere in the corpus
   also gives most of the answer, list it in "add_gold" (for multi: {"sid": ..., "replaces": gold id}). A missing section is not in itself a failure.
5. **No conflict:** no other section contradicts the answer for the question as asked.
6. **New:** it doesn't repeat an old question or another new one.

For every "unanswerable" question: search with at least five wordings, read the closest sections in full, and fail it if any section, or two together,
gives most of the answer. Also check that the "answer" field describes the gap correctly.

Judge strictly but don't fail over taste. Fail when a correct assistant could be marked wrong, or a wrong one marked right, or when the question is unclear.

Output: one JSON object a line in your verdicts file, one for every question:
{"id": "...", "verdict": "pass" | "fail", "check": [numbers failed], "reason": "short, specific; empty if pass", "fix": "suggested change, if any", "add_gold": []}
Subagents: split the work by source among subagents of the same model as you, in parallel, and give each this file. Then read every "fail" and
every "add_gold" yourself against the text before you accept it, and spot-check at least 15 passes. Check by script that all ids are covered once.
Final report: under 150 words. Counts, and the main kinds of problem.
Folder: put your verdicts file, scripts and working files only in your own folder (named in your task), and give each subagent its own subfolder.
Other agents work in parallel, so never write to the shared folder itself. The questions are in `all.jsonl`; don't change them.
