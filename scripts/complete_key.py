"""Add the sections that reviewers accepted from the pooled search results.

The writers of a question can't know every section that answers it, so each search method's top results were pooled,
shuffled, and read by a reviewer who didn't know which method found what. Usage: complete_key.py result1.json ...
"""

import json
import sys
from pathlib import Path

from docrag.corpus import ROOT, load

PATH = ROOT / "evalset/questions.jsonl"
ids = {s["id"] for s in load()}
rows = {r["id"]: r for r in map(json.loads, PATH.read_text().splitlines())}
added = 0
for f in sys.argv[1:]:
    for e in json.loads(Path(f).read_text()):
        q = rows[e["id"]]
        for a in e["add"]:
            sid = a if isinstance(a, str) else a["sid"]
            assert sid in ids, sid
            if q["type"] == "multi":
                alts = q.setdefault("alts", {}).setdefault(a["replaces"], [])
                assert a["replaces"] in q["gold"]
                if sid not in alts:
                    alts.append(sid)
                    added += 1
            elif sid not in q["gold"]:
                q["gold"].append(sid)
                added += 1
        if e.get("problem"):
            print(e["id"], "-", e["problem"])
for qid, change in json.loads((ROOT / "evalset/corrections.json").read_text()).items():
    rows[qid].update(change)  # questions the reviewers found ambiguous or too narrow
PATH.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()))
print(added, "sections added")
