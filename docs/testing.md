# How it was tested

[Back to the README](../README.md)

## How the test sets were made

**The first test, 124 questions:**

1. Questions were written from the docs in a user's words, with the sections that answer them ([rules](../evalset/BRIEF.md)).
2. A third (41) were used for choosing settings. The other 83 were kept for the first test, apart from one early
   search scoring (see Limits).
3. The top results of seven search setups were pooled and read by AI reviewers who couldn't see which method found what. That added 18
   sections to the answer key and corrected 15 questions ([corrections](../evalset/corrections.json)).
4. Answers were marked blind, without the system's name ([rules](../evalset/marks/RULES.md)).

**The new test, 180 questions:** written from all five sources in the same way, each about a section the earlier key didn't use. One Claude Fable and one Claude Opus agent
checked every question, and it stayed only if both passed it. The questions were locked before any search was run on them, and used once ([plan](../evalset/SEARCH_PLAN.md)). For the final
test, both models also read 300 unlisted sections that the searches had found, and agreed to add 2 to the key.

**Limits.** The question writers, reviewers and markers were larger AI models (Claude), and no person has checked their marks. Two of them, marking the same 72
answers separately, agreed on 94% of pass or fail decisions. Even 180 questions is a small test, so read the intervals. In the first test, all search setups were
also scored on the test questions, after one round of scoring that led to the pooling step; the final choice used the tuning questions only.

## Rerun the tests

```sh
# Fast, needs no model
uv run --extra mcp pytest

# The chat page in a real Chrome; needs Node and the models
sh tests/browser/run.sh

# Search methods; then test
uv run python -m docrag.evaluate dev

# Answers, saved as they finish
uv run python -m docrag.runs rag9b rag4b closed9b agent9b
uv run python -m docrag.injection

# Planted instructions; skips saved answers, so move results/attacks_test.jsonl first
uv run python -m docrag.attacks test none rules
uv run python -m docrag.attack_report
uv run python -m docrag.report

# Rewriting the question: choose here, then test
uv run python -m docrag.rewrite dev
uv run python -m docrag.facts

# ML Atlas: the new questions, then atlas9b alone for the old ones
uv run python -m docrag.runs rag9b atlas9b --split new
uv run python -m docrag.atlas_report

# The 180 new questions: scores from the saved answers and marks
uv run python -m docrag.final report

# The same for the comparison with the 4B model, the agent and no search
uv run python -m docrag.headline report
```
