"""What does each part add? Three comparisons with the 9B model and the current search, on the 180 new questions, over the docs and ML Atlas
(plan: evalset/FINETUNE_PLAN.md, part 5). None of this changes the search.

python -m docrag.headline run 4b closed agent   # carries on where it stopped. agent needs the search model loaded beside the 9B one
python -m docrag.headline sample DIR N          # all answers mixed and unnamed, for N markers
python -m docrag.headline report
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from docrag import agent, llm
from docrag.answer import answer, closed_book
from docrag.evaluate import RESULTS, ROOT, boot, save
from docrag.final import FOUND, Fixed, K, by_id, new_questions
from docrag.report import good, paired
from docrag.search import build

MARKS = ROOT / "evalset" / "headline_marks"
# the 9B answers are version A of the final test. They are marked again here, beside the others, so all four meet one standard
FILES = {"9b": "answers_final_A", "4b": "answers_new_4b", "closed": "answers_new_closed", "agent": "answers_new_agent"}  # fmt: skip
SOURCES = "Search the scikit-learn, LightGBM, MLflow and pipeline-series docs, and ML Atlas, a guide to the ideas behind machine learning."


def read(name: str) -> dict[str, dict]:
    p = RESULTS / f"{FILES[name]}.jsonl"
    return {r["id"]: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}


def run(*names: str) -> None:
    chunks, found, wide = by_id(), json.loads(FOUND.read_text())["A"]["found"], build(atlas=True)
    agent.TOOLS[0]["function"]["description"] = (
        SOURCES  # the old text left out ML Atlas, which is now searched
    )
    ways = {
        "4b": lambda q: answer(q["q"], Fixed([chunks[i] for i in found[q["id"]][:K]]), llm.SMALL, k=K),
        "closed": lambda q: closed_book(q["q"]),
        "agent": lambda q: agent.run(q["q"], wide, k=4, method="hybrid"),
    }
    for name in names:
        done = read(name)
        with open(RESULTS / f"{FILES[name]}.jsonl", "a") as f:
            for n, q in enumerate(new_questions(), 1):
                if q["id"] in done:
                    continue
                t = time.perf_counter()
                row = {"id": q["id"], "q": q["q"], **ways[name](q)}
                row["s_total"] = time.perf_counter() - t
                row = {k: round(x, 2) if isinstance(x, float) else x for k, x in row.items()}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if n % 30 == 0:
                    print(name, n, "of 180", time.strftime("%H:%M"), flush=True)


def sample(out: str, n: str) -> None:
    text, entries = {i: c["text"] for i, c in by_id().items()}, {}
    for name in FILES:
        got = read(name)
        for q in new_questions():
            a = got[q["id"]]
            if a["refused"]:
                continue
            e = {"question": q["q"], "answer_to_mark": a["answer"]}
            if q["type"] == "unanswerable":
                e |= {"kind": "no_answer_in_docs", "why_no_answer": q["answer"]}
            else:
                e |= {"kind": "answerable", "reference": q["answer"], "required_facts": q["must_have"]}
            entries[f"{name}/{q['id']}"] = e | {"sources": [text[s["id"]] for s in a["sources"]]}
    rng, keys = random.Random(20261232), []
    ids = sorted({k.split("/")[1] for k in entries})
    rng.shuffle(ids)
    for i in range(int(n)):
        mine = [
            k for k in entries if k.split("/")[1] in ids[i :: int(n)]
        ]  # one marker sees every answer to a question
        rng.shuffle(mine)
        d = Path(out) / f"m{i + 1}"
        d.mkdir(parents=True, exist_ok=True)
        rows = [{"n": len(keys) + j, **entries[k]} for j, k in enumerate(mine)]
        keys += mine
        (d / f"sample{i + 1}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        (d / "RULES.md").write_text((ROOT / "evalset" / "marks" / "RULES.md").read_text())
        print(d.name, len(rows))
    MARKS.mkdir(exist_ok=True)
    (MARKS / "keys.json").write_text(json.dumps(keys, indent=0) + "\n")


def report() -> None:
    keys, qs = json.loads((MARKS / "keys.json").read_text()), new_questions()
    marks = {keys[r["n"]]: r for f in sorted(MARKS.glob("labels*.json")) for r in json.loads(f.read_text())}
    assert set(marks) == set(keys), set(keys) - set(marks)
    out, ok = {}, {}
    for name, path in FILES.items():
        got, rows = read(name), {}
        for q in qs:
            m, una = marks.get(f"{name}/{q['id']}"), q["type"] == "unanswerable"
            row = {
                "id": q["id"],
                "behaviour": "refused" if m is None else m["correct"] if una else "answered",
            }
            if m:
                row |= ({} if una else {"correct": m["correct"]}) | {k: m[k] for k in ("supported", "note") if m.get(k)}  # fmt: skip
            rows[q["id"]] = row
        file = "marked_final_A_again" if name == "9b" else path.replace("answers", "marked")
        (RESULTS / f"{file}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()))  # fmt: skip
        g = ok[name] = {q["id"]: good(q, rows[q["id"]]) for q in qs}
        yes, no = [q for q in qs if q["gold"]], [q for q in qs if not q["gold"]]
        told = [r["supported"] for r in rows.values() if r.get("supported")]
        sec = [r["s_total"] for r in got.values()]
        out[name] = {
            "good": sum(g.values()), "of": len(qs), "good_ci": boot(list(g.values())),
            "answerable": {"good": sum(g[q["id"]] for q in yes), "of": len(yes), **Counter(rows[q["id"]].get("correct", "refused") for q in yes)},
            "no_answer_in_docs": {"good": sum(g[q["id"]] for q in no), "of": len(no)},
            "by_source": {s: f"{sum(g[q['id']] for q in yes if q['source'] == s)} of {sum(q['source'] == s for q in yes)}"
                          for s in sorted({q["source"] for q in yes})},
            "supported": f"{told.count('supported')} of {len(told)}" if told else None,
            "seconds": {"median": round(float(np.median(sec)), 1), "p95": round(float(np.percentile(sec, 95)), 1)},
        }  # fmt: skip
        if name == "agent":
            out[name]["searches"] = round(float(np.mean([sum(s["tool"] == "search_docs" for s in r["steps"]) for r in got.values()])), 2)  # fmt: skip
    first = {r["id"]: r for r in map(json.loads, (RESULTS / "marked_final_A.jsonl").read_text().splitlines())}
    was = {q["id"]: good(q, first[q["id"]]) for q in qs}
    out["9b marked twice"] = {"first": sum(was.values()), "again": out["9b"]["good"], "marks_that_changed": [i for i in was if was[i] != ok["9b"][i]]}  # fmt: skip
    out["differences"] = {f"9b - {n}": paired(ok["9b"], ok[n]) for n in ("4b", "closed", "agent")}
    save("headline", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"run": run, "sample": sample, "report": report}[cmd](*args)
