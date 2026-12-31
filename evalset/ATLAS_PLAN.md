# Testing ML Atlas as an extra source

Written on 2026-12-29, before any question was asked with ML Atlas in the search.

- **Compared:** the same 9B model, search settings and prompt, with the docs only and with the docs plus ML Atlas. Nothing is tuned.
- **Old questions:** the 83 test questions. This shows whether the extra text gets in the way.
- **New questions:** about 42 written from ML Atlas under the same rules (BRIEF.md), by writers who don't see any search result or answer.
- **Unanswerable questions** that ML Atlas does answer are marked against its text when it is searched, and as unanswerable when it isn't.
- **Marking:** blind. Answers from both set-ups are mixed and carry no name. When both give the model the same passages, the prompt is
  identical, so the answer is reused and marked once.
- **Rule for the default:** ML Atlas is searched by default if it is clearly better on the new questions (the 95% interval of the paired
  difference is above zero) and, on the old ones, the share of good answers falls by no more than 3 points. Otherwise it stays optional and off.

Changes before the new questions were answered: atl-15, atl-22 and atl-27 were dropped because they
repeated atl-01, atl-08 and atl-13, which leaves 39 new questions. A reader checked
the 16 unanswerable test questions against ML Atlas and found that it answers none of them (atlas_recheck.json), so the old key is unchanged.

## Later change of the default (2026-12-31)

ML Atlas is now searched by default. **This is the owner's choice, not a result of the test above,** which it missed by 0.6 points (3.6 lost, limit 3). The project's scope is
now the docs and ML Atlas together, and the newer scores on 180 questions (FINETUNE_PLAN.md) were measured that way.
