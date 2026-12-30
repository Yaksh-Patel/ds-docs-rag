# Fixing test questions that a checker failed

Read `WRITER.md` in this folder first: its rules, corpus locations and "do not open" list all apply to you.

Your subfolder has `todo.json`: each entry has the question, one or two checkers' objections, and extra gold sections they suggested.
For each one, read the gold sections in full and decide for yourself:
- **Small fault** (a must_have the question doesn't ask for, wrong gold, unclear wording, wrong type): fix it with the smallest change. Prefer dropping an
  unasked must_have to adding a clause, unless the clause makes a more natural question. Keep the answer in step with the must_have facts.
- **Repeat, "unanswerable" but answerable, or not worth saving:** write a new question with the same id, source and, if it suits the text, type. For an
  answerable one, the main section must come from the pool file for that source (`pool_*.txt`) and not be in `taken_main_sections.txt`. A new
  "unanswerable" one needs the five-wording search described for them in BRIEF.md and below: read the closest sections in full.
- **Objection is wrong:** keep the question as it is and say why.
Accept a suggested extra gold section only if you read it and it alone gives most of the answer (for multi, see below).
For "multi", a substitute for one gold section goes in an extra field: "alts": {"gold id": ["substitute id"]}.
Check that a new question doesn't repeat anything in `old_questions.txt` or `all.jsonl`.

Output in your own subfolder only:
- `fixed.jsonl`: every question from todo.json, in full, one JSON object a line, fields as in BRIEF.md (plus "alts" if needed).
- `changes.jsonl`: {"id", "action": "edited" | "replaced" | "kept", "why": "short"}.
Check by script that all ids are there, all gold ids exist and all lines parse. Final report under 100 words: counts by action, and doubts by id.
