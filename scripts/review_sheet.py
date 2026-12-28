"""A sheet of 30 random questions for a person to check: evalset/REVIEW.md."""

import json
import random

from docrag.corpus import ROOT, load

url = {s["id"]: s["url"] for s in load()}
rows = [json.loads(x) for x in (ROOT / "evalset/questions.jsonl").read_text().splitlines()]
rng, picked = random.Random(3), []
for keep, n in ((lambda r: r["type"] != "unanswerable", 24), (lambda r: r["type"] == "unanswerable", 6)):
    picked += rng.sample([r for r in rows if keep(r)], n)
out = [
    "# 30 questions to check by hand", "",
    "For each: is the question fair, and is the reference answer right? Open the link if unsure.",
    "Note the number of any that is wrong or unclear, with a few words on why.", "",
]  # fmt: skip
for i, r in enumerate(picked, 1):
    links = (
        ", ".join(f"[{g.split('#')[-1][:50]}]({url[g]})" for g in r["gold"])
        or "none: the docs should not answer this"
    )
    out += [
        f"**{i}. {r['q']}** `{r['id']}`",
        "",
        f"- Reference answer: {r['answer']}",
        f"- Source: {links}",
        "",
    ]
(ROOT / "evalset/REVIEW.md").write_text("\n".join(out))
