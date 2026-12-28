"""Join the question files and mark each question dev or test, evenly within every source and type."""

import json
import random
from collections import Counter, defaultdict

from docrag.corpus import ROOT

DEV_SHARE = 1 / 3
rows = [
    json.loads(x)
    for f in sorted((ROOT / "evalset").glob("part_*.jsonl"))
    for x in f.read_text().splitlines()
    if x
]
groups = defaultdict(list)
for r in rows:
    kind = r["type"] if r["type"] in ("multi", "unanswerable") else "single"
    groups[kind if kind != "single" else r["source"]].append(r)
rng = random.Random(20261228)
for g in sorted(groups):
    rng.shuffle(groups[g])
    n = round(len(groups[g]) * DEV_SHARE)
    for i, r in enumerate(groups[g]):
        r["split"] = "dev" if i < n else "test"
rows.sort(key=lambda r: r["id"])
(ROOT / "evalset/questions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print(Counter(r["split"] for r in rows), Counter((r["split"], r["type"]) for r in rows))
