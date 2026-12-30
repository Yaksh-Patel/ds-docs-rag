# How the 180 new questions were checked

Questions: [questions_new.jsonl](../questions_new.jsonl). Plan: [SEARCH_PLAN.md](../SEARCH_PLAN.md). Done on 2026-12-30, before any search was run on them.
**No person has reviewed them.**

- **Written** by Claude Sonnet 5.6 agents ([instructions](WRITER.md)). **Checked** by one Claude Fable 5.2 and one Claude Opus 5.6 agent, each with
  helpers of the same model and without seeing the other's verdicts ([instructions](CHECKER.md)). **Fixed** by Sonnet agents ([instructions](FIXER.md)).
- **First round:** the two agreed on 160 of 180 (89%; Cohen's kappa 0.63). Both passed 137, both failed 23, only Opus failed 17, only Fable failed 3. The most
  common fault was a required fact that the question never asks for.
- **Second look:** both reread 21 questions that they had passed but the writers doubted. That, and one more found on the way (na-36), gave 7 more failures.
- **After fixing:** every question ends with a pass from both. ns-19 and nl-03 failed twice and were replaced by new questions, as planned. Two small
  edits to required facts (na-40, nl-03) were made by the session running the work, and both checkers then passed them.
- **Answer key:** about 100 extra sections were added where both checkers agreed that they also answer the question.
- **Limits:** the second look failed 6 of the 21 doubted questions, so the ones nobody doubted may hide a few faults too. All the agents are Claude models.

Every verdict, with reasons for the failures: [verdicts.json](verdicts.json).
