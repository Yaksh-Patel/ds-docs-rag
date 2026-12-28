# Marking answers

sampleK.json holds answers a small model gave to technical questions, with a reference answer, required facts and the sources it was shown
(an empty list means it answered from memory). Mark each one by reading it yourself; no keyword scripts for the decision.

- "correct": one of
  - correct: answers the question and states every required fact, in any wording. Extra true detail is fine.
  - partial: on the right track, but misses a required fact or adds something that contradicts the reference.
  - wrong: a different answer, contradicts the reference, or doesn't answer.
- "supported" (null when sources is empty): "supported" if the sources state every claim that matters, or it follows directly from them;
  otherwise "unsupported". A true claim that isn't in the sources is unsupported. A remark about what the sources don't say is not a claim.
- For entries with kind "no_answer_in_docs", the docs don't answer the question ("why_no_answer" says why). Use "correct" for a different scale:
  "ok" if the answer says the information isn't there or points out the false assumption and invents nothing (true, sourced side facts are fine);
  "invented" if it gives a specific answer to the question anyway. Set "supported" as usual.
- "note": a few words, only where the call was close.

Output: labelsK.json, a JSON list [{"n": <the entry's n>, "correct": "...", "supported": "...", "note": "..."}], one entry per answer, all of them.
Don't look for or read any other marks (don't open the repo's results/ folder or other files in this folder). No git, no other files.
Report in under 60 words: counts of each mark.
