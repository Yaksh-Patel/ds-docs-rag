# Writing new test questions

You write questions that test an assistant which answers from a fixed set of documents.

Repo: this repo (read only for you; write only in this folder).
- Rules, follow them closely: `evalset/BRIEF.md` in the repo.
- Documents, all five sources: `corpus/sections.jsonl` (scikit-learn 1.10, LightGBM 4.7, MLflow 3.19, 13 pipeline posts) and `corpus/atlas.jsonl`
  (ML Atlas). One JSON object a line: id, source, path, text, url.
- Python with the project installed: `.venv/bin/python`.
- `old_questions.txt` in this folder: existing questions. Don't repeat or closely reword any of them.

**Do not open** `evalset/SEARCH_PLAN.md`, `STATUS.md`, `README.md`, `results/`, `index/`, or any other file in `evalset/`. Don't run docrag's search.
The questions must not be shaped by how the search performs. To look for other sections that answer a question, use plain text search
over the two corpus files with several different wordings, and read the candidates.

**Your pool file** lists the sections you may use as the main (first) gold section. Other gold sections can come from anywhere in the corpus.
Spread the questions: no two with the same main section, and at most 2 from one page unless your pool has too few pages.

Extra rules
- Answerable questions: aim for about 40% how, 20% why, 15% lookup, 10% compare, 15% multi. Don't force a type onto text that doesn't suit it.
- The question has to be worth asking: something a data scientist would really type. No trivia about wording or page layout.
- Each must_have fact must be stated in the gold sections and be needed for a correct answer. Don't use outside knowledge.
- If sections in different sources disagree, make the question specific enough to have one right answer, or choose another.
- Pipeline posts and ML Atlas: the question must make sense to someone who hasn't read them. Name the dataset or setting if the answer depends on it.
- Read each gold section in full before writing. After writing, reread your question, answer and must_have against that text, one by one.

Output: one JSON object a line in the file you are given, with exactly the fields in BRIEF.md (id, q, type, gold, answer, must_have, source).
Then check by script that every line parses, every gold id exists in the corpus, ids are unique, and main sections come from your pool.
Subagents: you may split the work among a few subagents if that is quicker (use model "sonnet"; give them this file). You remain responsible for
rereading every question yourself.
Final report: under 100 words. The count by type, and anything you are unsure about by question id.
