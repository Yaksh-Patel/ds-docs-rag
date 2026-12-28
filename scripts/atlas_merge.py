"""Join the ML Atlas question files into evalset/atlas_questions.jsonl and check the section ids."""

import json

from docrag import corpus

DIR = corpus.ROOT / "evalset"
ids = {s["id"] for p in (corpus.SECTIONS, corpus.ATLAS) for s in corpus.load(p)}
rows = [
    json.loads(x) for f in sorted(DIR.glob("atlas_part_*.jsonl")) for x in f.read_text().splitlines() if x
]
assert len({r["id"] for r in rows}) == len(rows)
for r in rows:
    assert set(r["gold"]) <= ids, (r["id"], set(r["gold"]) - ids)
    assert bool(r["gold"]) == (r["type"] != "unanswerable"), r["id"]
    r["split"] = "new"
(DIR / "atlas_questions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print(len(rows), "questions,", sum(r["type"] == "unanswerable" for r in rows), "unanswerable")
