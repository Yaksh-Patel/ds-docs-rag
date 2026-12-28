"""Blind marking for the ML Atlas comparison (rules in evalset/marks/RULES.md, plan in evalset/ATLAS_PLAN.md).

atlas_marks.py sample OUT_DIR N   write N files of mixed, unnamed answers for the markers, and the key to evalset/atlas_marks/
atlas_marks.py apply              join the markers' labels into results/marked_*.jsonl
"""

import json
import random
import sys
from pathlib import Path

from docrag.corpus import ROOT
from docrag.evaluate import RESULTS, questions
from docrag.search import build

DIR = ROOT / "evalset" / "atlas_marks"
# Old answers are marked again only where ML Atlas changed what the model read, so both sides get the same markers
RUNS = {"atlas9b": "test", "rag9b": "test", "atlas9b_new": "new", "rag9b_new": "new"}


def answers(run):
    return {r["id"]: r for r in map(json.loads, (RESULTS / f"answers_{run}.jsonl").read_text().splitlines())}


def sample(out: Path, n: int):
    text = {c["id"]: c["text"] for c in build(atlas=True).chunks}
    got = {run: answers(run) for run in RUNS}
    entries = {}
    for run, split in RUNS.items():
        for q in questions(split):
            a = got[run][q["id"]]
            twin = got["atlas9b" + ("_new" if split == "new" else "")][q["id"]]
            if a["refused"] or twin.get("reused"):
                continue  # a refusal needs no marker, and a reused answer keeps the mark it has
            e = {"question": q["q"], "answer_to_mark": a["answer"]}
            if q["type"] == "unanswerable":
                e |= {"kind": "no_answer_in_docs", "why_no_answer": q["answer"]}
            else:
                e |= {"kind": "answerable", "reference": q["answer"], "required_facts": q["must_have"]}
            e["sources"] = [text[s["id"]] for s in a["sources"]]
            entries[f"{run}/{q['id']}"] = e
    # one marker gets both answers to a question, in random order and apart, so the two are held to one standard
    rng = random.Random(20261229)
    qids = sorted({k.split("/")[1] for k in entries})
    rng.shuffle(qids)
    keys = []
    out.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        mine = [k for k in entries if k.split("/")[1] in qids[i::n]]
        rng.shuffle(mine)
        rows = []
        for k in mine:
            rows.append({"n": len(keys), **entries[k]})
            keys.append(k)
        (out / f"sample{i + 1}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        print(f"sample{i + 1}", len(rows))
    DIR.mkdir(exist_ok=True)
    (DIR / "keys.json").write_text(json.dumps(keys, indent=0) + "\n")


def apply():
    keys = json.loads((DIR / "keys.json").read_text())
    marks = {keys[r["n"]]: r for f in sorted(DIR.glob("labels*.json")) for r in json.loads(f.read_text())}
    assert set(marks) == set(keys), set(keys) - set(marks)
    old = {r["id"]: r for r in map(json.loads, (RESULTS / "marked_rag9b.jsonl").read_text().splitlines())}
    for run, split in RUNS.items():
        rows = []
        for q in questions(split):
            a, m = answers(run)[q["id"]], marks.get(f"{run}/{q['id']}")
            if a["refused"]:
                rows.append({"id": q["id"], "behaviour": "refused"})
            elif m is None:
                rows.append(old[q["id"]])
            else:
                una = q["type"] == "unanswerable"
                row = {"id": q["id"], "behaviour": m["correct"] if una else "answered"}
                if not una:
                    row["correct"] = m["correct"]
                if m.get("supported"):
                    row["supported"] = m["supported"]
                rows.append(row | ({"note": m["note"]} if m.get("note") else {}))
        # the published marks of the old answers stay as they are; the second marking has its own file
        name = "marked_rag9b_again" if run == "rag9b" else f"marked_{run}"
        (RESULTS / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
        print(name, len(rows))


if __name__ == "__main__":
    sample(Path(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "sample" else apply()
