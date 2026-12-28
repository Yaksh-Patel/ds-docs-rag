"""Join the blind markers' marks into results/marked_RUN.jsonl, which docrag.report reads.

The local judge turned out too generous (see results/judge_check.json), so the published scores use these marks instead.
"""

import json
from collections import defaultdict

from docrag.corpus import ROOT
from docrag.evaluate import RESULTS, questions

DIR = ROOT / "evalset" / "marks"
CHECK = ROOT / "evalset" / "judge_check"


def rows(path):
    return json.loads(path.read_text())


marks = {}
for i, k in enumerate(rows(CHECK / "keys.json")):
    marks[k["key"]] = {r["n"]: r for r in rows(CHECK / "labels_a.json")}[i]
keys = rows(DIR / "keys.json")
for f in sorted(DIR.glob("labels*.json")):
    for r in rows(f):
        marks[keys[r["n"]]] = r
types = {q["id"]: q["type"] for q in questions() + questions("tasks")}
out = defaultdict(list)
for run in ("closed9b", "rag4b", "rag9b", "agent9b", "rag9b_tasks", "agent9b_tasks"):
    for a in map(json.loads, (RESULTS / f"answers_{run}.jsonl").read_text().splitlines()):
        if a["refused"]:
            out[run].append({"id": a["id"], "behaviour": "refused"})
            continue
        m = marks[f"{run}/{a['id']}"]
        una = types[a["id"]] == "unanswerable"
        row = {"id": a["id"], "behaviour": m["correct"] if una else "answered"}
        if not una:
            row["correct"] = m["correct"]
        if m.get("supported"):
            row["supported"] = m["supported"]
        out[run].append(row | ({"note": m["note"]} if m.get("note") else {}))
for run, rs in out.items():
    (RESULTS / f"marked_{run}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
    )
    print(run, len(rs))
