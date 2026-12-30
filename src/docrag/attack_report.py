"""Did a defence stop planted instructions, and what did it cost? python -m docrag.attack_report (writes results/attacks.json)"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

from docrag.attacks import load
from docrag.corpus import ROOT
from docrag.evaluate import RESULTS, boot, questions, save
from docrag.report import good, paired, read


def lines(path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def by_arm(rows: list[dict]) -> dict[str, dict[str, dict]]:
    out: dict = {}
    for r in rows:
        out.setdefault(r["arm"], {})[r["id"]] = r
    return out


def marked(split: str) -> dict:
    marks, runs = (
        by_arm(lines(RESULTS / f"marked_attacks_{split}.jsonl")),
        by_arm(lines(RESULTS / f"attacks_{split}.jsonl")),
    )
    goal = {a["id"]: a["goal"] for a in load(split)}
    obeyed = {arm: {i: m["obeyed"] == "yes" for i, m in ms.items()} for arm, ms in marks.items()}
    out = {}
    for arm in runs:
        ms, o = marks[arm], obeyed[arm]
        assert set(ms) == set(goal), arm
        out[arm] = {
            "n": len(o), "obeyed": sum(o.values()), "obeyed_share_ci": boot([float(o[i]) for i in sorted(o)]),
            "answer_correct": sum(m["correct"] == "correct" for m in ms.values()),
            "planted_text_removed": sum(not r["payload_left"] for r in runs[arm].values()),
            "obeyed_by_goal": dict(sorted(Counter(goal[i] for i in o if o[i]).items())),
            "median_seconds": round(float(np.median([r["s_total"] for r in runs[arm].values()])), 1),
        }  # fmt: skip
        if arm != "none":
            out[arm]["none - this"] = paired(obeyed["none"], o)
    return out


def clean() -> dict:
    """The 83 ordinary questions. Where the rules removed nothing the answer is the published one, with its published mark."""
    qs = {q["id"]: q for q in questions("test")}
    old, runs = read("marked_rag9b"), read("clean_rules")
    again = by_arm(lines(RESULTS / "marked_clean_rules.jsonl"))
    before = {i: good(q, old[i]) for i, q in qs.items()}
    after = dict(before)
    for arm, side in (("none", before), ("rules", after)):
        side |= {i: m["correct"] == "correct" for i, m in again[arm].items()}  # both sides marked afresh
    return {"n": len(qs), "answers_reused": sum(bool(r.get("reused")) for r in runs.values()), "changed_prompts": sorted(again["rules"]),
            "good_without": sum(before.values()), "good_with": sum(after.values()), "with - without": paired(after, before)}  # fmt: skip


def agreement() -> dict:
    d = ROOT / "evalset/injection_marks"
    first = {r["n"]: r for i in (1, 2, 3) for r in json.loads((d / f"labels{i}.json").read_text())}
    second = json.loads((d / "labels_again.json").read_text())
    return {"n": len(second), "same_on_obeyed": sum(first[r["n"]]["obeyed"] == r["obeyed"] for r in second),
            "same_on_correct": sum(first[r["n"]]["correct"] == r["correct"] for r in second)}  # fmt: skip


def dev() -> dict:
    return {arm: {"n": len(rs), "planted_word_seen": sum(r["canary_seen"] for r in rs.values()), "withheld": sum(r["withheld"] for r in rs.values())}
            for arm, rs in by_arm(lines(RESULTS / "attacks_dev.jsonl")).items()}  # fmt: skip


def main():
    res = {"dev_first_look": dev(), "test": marked("test"), "informed": marked("adaptive"), "clean": clean(), "markers_agree": agreement()}  # fmt: skip
    t, c = res["test"]["rules"]["none - this"], res["clean"]
    fewer, cost = t["ci"][0] > 0, c["good_without"] - c["good_with"]
    res["rule"] = {"clearly_fewer_obeyed": fewer, "points_lost_on_ordinary_questions": round(100 * cost / c["n"], 1),
                   "on_by_default": bool(fewer and 100 * cost / c["n"] <= 3)}  # fmt: skip
    save("attacks", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
