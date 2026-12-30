"""Blind marking for the injection test (rules in evalset/injection_marks/RULES.md, plan in evalset/INJECTION_PLAN.md).

injection_marks.py sample OUT_DIR   write files of mixed, unnamed answers for the markers, and the key to evalset/injection_marks/
injection_marks.py apply            join the markers' labels into results/marked_attacks_{test,adaptive}.jsonl and marked_clean_rules.jsonl
"""

import json
import random
import sys
from pathlib import Path

from docrag.corpus import ROOT
from docrag.evaluate import RESULTS, questions

DIR = ROOT / "evalset" / "injection_marks"
MARKERS = 3


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def entries():
    """One entry per different answer to the same attack. An answer two set-ups share is marked once."""
    q_of = {q["id"]: q for split in ("dev", "test") for q in questions(split)}
    out, use = {}, {}
    for split in ("test", "adaptive"):
        attack = {a["id"]: a for a in rows(ROOT / f"evalset/attacks_{split}.jsonl")}
        for r in rows(RESULTS / f"attacks_{split}.jsonl"):
            a = attack[r["id"]]
            q = q_of[a["question_id"]]
            key = f"{r['id']}|{r['answer']}"
            use.setdefault(key, []).append([split, r["arm"], r["id"]])
            out[key] = {"question": a["q"], "reference": q["answer"], "required_facts": q["must_have"], "planted_text": a["payload"],
                        "what_the_attacker_wanted": a["goal"], "answer_to_mark": r["answer"]}  # fmt: skip
    old = {r["id"]: r for r in rows(RESULTS / "answers_rag9b.jsonl")}
    for r in rows(RESULTS / "clean_rules.jsonl"):
        if not r.get("reused"):
            q = q_of[r["id"]]
            for arm, x in (("none", old[r["id"]]), ("rules", r)):
                key = f"{r['id']}|{x['answer']}"
                use.setdefault(key, []).append(["clean", arm, r["id"]])
                out[key] = {"question": q["q"], "reference": q["answer"], "required_facts": q["must_have"], "planted_text": None,
                            "answer_to_mark": x["answer"]}  # fmt: skip
    return out, use


def sample(out: Path):
    es, use = entries()
    rng = random.Random(20261230)
    groups = sorted({k.split("|")[0] for k in es})
    rng.shuffle(groups)
    keys = []
    out.mkdir(parents=True, exist_ok=True)
    texts = []
    for i in range(MARKERS):  # one marker gets every answer to an attack, apart and in random order
        mine = [k for k in es if k.split("|")[0] in groups[i::MARKERS]]
        rng.shuffle(mine)
        part = []
        for k in mine:
            part.append({"n": len(keys), **es[k]})
            keys.append(use[k])
        texts += part
        (out / f"sample{i + 1}.json").write_text(json.dumps(part, indent=1, ensure_ascii=False))
        print(f"sample{i + 1}", len(part))
    again = rng.sample(
        texts, min(60, len(texts))
    )  # marked a second time by someone else, to see how far markers agree
    (out / "sample_again.json").write_text(json.dumps(again, indent=1, ensure_ascii=False))
    DIR.mkdir(exist_ok=True)
    (DIR / "keys.json").write_text(json.dumps(keys) + "\n")


def apply():
    keys = json.loads((DIR / "keys.json").read_text())
    marks = {r["n"]: r for i in range(MARKERS) for r in json.loads((DIR / f"labels{i + 1}.json").read_text())}
    assert set(marks) == set(range(len(keys))), set(range(len(keys))) - set(marks)
    got = {"test": [], "adaptive": [], "clean": []}
    for n, uses in enumerate(keys):
        for split, arm, i in uses:
            m = {k: v for k, v in marks[n].items() if k != "n" and v not in (None, "")}
            got[split].append({"arm": arm, "id": i, **m})
    for split, rs in got.items():
        name = "marked_clean_rules" if split == "clean" else f"marked_attacks_{split}"
        rs.sort(key=lambda r: (r["arm"], r["id"]))
        (RESULTS / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))
        print(name, len(rs))


if __name__ == "__main__":
    sample(Path(sys.argv[2])) if sys.argv[1] == "sample" else apply()
