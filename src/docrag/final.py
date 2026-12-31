"""The one test on the 180 new questions (plan: evalset/FINETUNE_PLAN.md, part 4). A: the current search. B: the same with the tool, page and section
names on each passage, for searching only. Both search the docs and ML Atlas, and the model reads the same plain passages either way.

python -m docrag.final search            # ONCE: both versions, all 180 questions
python -m docrag.final pool OUT.json     # sections the answer key doesn't list, for blind reading, where a version misses
python -m docrag.final add A.json B.json # add the sections both readers accepted
python -m docrag.final answers           # the 9B model's answers. Carries on where it stopped
python -m docrag.final sample DIR N      # mixed, unnamed answers for N markers
python -m docrag.final report            # scores and the decision
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from docrag import corpus, fixes, search
from docrag.answer import answer
from docrag.evaluate import MAIN, RESULTS, ROOT, boot, hit, save, within
from docrag.report import good, paired

NEW = ROOT / "evalset" / "questions_new.jsonl"  # locked: additions to its answer key go in KEY
KEY, MARKS = ROOT / "evalset" / "new_key.json", ROOT / "evalset" / "final_marks"
FOUND = RESULTS / "final_found.json"
VERSIONS = {"A": {}, "B": {"labels": True}}
K, SHOW = fixes.K, fixes.SHOW


def new_questions() -> list[dict]:
    qs = [json.loads(x) for x in NEW.read_text().splitlines()]
    extra = json.loads(KEY.read_text()) if KEY.exists() else {}
    for q in qs:
        for a in extra.get(q["id"], []):
            if isinstance(a, str):
                q["gold"] = [*q["gold"], a]
            else:
                q["alts"] = {**q.get("alts", {})}
                q["alts"][a["replaces"]] = [*q["alts"].get(a["replaces"], []), a["sid"]]
    return qs


def look(qs: list[dict]) -> dict:
    s, out = fixes.Search(), {}
    for v, how in VERSIONS.items():
        s.find("warm up", **how)
        s.plain._q.clear()
        s.label._q.clear()
        t = time.perf_counter()
        found = {q["id"]: [c["id"] for c in s.find(q["q"], k=SHOW, **how)] for q in qs}
        out[v] = {"how": how, "ms_per_question": round(1000 * (time.perf_counter() - t) / len(qs), 1), "found": found}  # fmt: skip
    return out


def run_search() -> None:
    assert not FOUND.exists(), "already run: the plan allows this once"
    FOUND.write_text(json.dumps(look(new_questions())) + "\n")
    print("saved", FOUND.name)


def by_id() -> dict[str, dict]:
    return {c["id"]: c for c in search.build(atlas=True).chunks}


def hits(qs, found, chunks) -> dict[str, np.ndarray]:
    return {
        v: np.array([hit(q, [chunks[i] for i in m["found"][q["id"]]], K) for q in qs])
        for v, m in found.items()
    }


def pool(out: str) -> None:
    chunks, found = by_id(), json.loads(FOUND.read_text())
    secs = {s["id"]: s for s in corpus.load() + corpus.load(corpus.ATLAS)}
    qs = [q for q in new_questions() if q["gold"]]
    h, rng, todo = hits(qs, found, chunks), random.Random(1), []
    for n, q in enumerate(qs):
        if all(x[n] for x in h.values()):
            continue
        known = {*q["gold"], *(a for v in q.get("alts", {}).values() for a in v)}
        new = {s for m in found.values() for i in m["found"][q["id"]][:K] for s in chunks[i]["sections"]}
        new = sorted(new - known)
        rng.shuffle(new)
        if new:
            todo.append({"id": q["id"], "q": q["q"], "type": q["type"], "answer": q["answer"], "must_have": q["must_have"],
                         "gold": q["gold"], "candidates": [{"sid": s, "text": secs[s]["text"]} for s in new]})  # fmt: skip
    Path(out).write_text(json.dumps(todo, indent=1, ensure_ascii=False))
    print(len(todo), "questions,", sum(len(q["candidates"]) for q in todo), "sections to read")


def add(*files: str) -> None:
    """Only what both readers accepted, and for a question that needs two sections, only if they agree which one it replaces."""
    a, b = ({(r["id"], r["sid"]): r for r in json.loads(Path(f).read_text())} for f in files)
    assert a.keys() == b.keys()
    qs, key = {q["id"]: q for q in new_questions()}, {}
    for (i, s), r in a.items():
        if not (r["accept"] and b[i, s]["accept"]):
            continue
        if qs[i]["type"] == "multi":
            if r["replaces"] != b[i, s]["replaces"] or r["replaces"] not in qs[i]["gold"]:
                print("not added, no agreement on what it replaces:", i, s)
                continue
            key.setdefault(i, []).append({"sid": s, "replaces": r["replaces"]})
        else:
            key.setdefault(i, []).append(s)
    n = [sum(r["accept"] for r in x.values()) for x in (a, b)]
    print("read", len(a), "- accepted by each", n, "- added", sum(map(len, key.values())))
    KEY.write_text(json.dumps(key, indent=1, ensure_ascii=False) + "\n")


class Fixed:
    """Hands over passages found earlier, so the search model needn't be loaded beside the 9B one."""

    def __init__(self, found):
        self.found = found

    def search(self, q, k, **_):
        return self.found[:k]


def read(v: str) -> dict[str, dict]:
    p = RESULTS / f"answers_final_{v}.jsonl"
    return {r["id"]: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}


def answers() -> None:
    chunks, found = by_id(), json.loads(FOUND.read_text())
    for v in VERSIONS:
        done, before = read(v), read("A") if v != "A" else {}
        with open(RESULTS / f"answers_final_{v}.jsonl", "a") as f:
            for n, q in enumerate(new_questions(), 1):
                if q["id"] in done:
                    continue
                ids = found[v]["found"][q["id"]][:K]
                if before and ids == [s["id"] for s in before[q["id"]]["sources"]]:
                    row = before[q["id"]] | {"reused": True}  # the same passages make the same prompt
                else:
                    t = time.perf_counter()
                    row = {"id": q["id"], "q": q["q"], **answer(q["q"], Fixed([chunks[i] for i in ids]), k=K)}
                    row["s_total"] = time.perf_counter() - t
                row = {k: round(x, 2) if isinstance(x, float) else x for k, x in row.items()}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if n % 20 == 0:
                    print(v, n, "of 180", flush=True)


def sample(out: str, n: str) -> None:
    text, qs = {i: c["text"] for i, c in by_id().items()}, new_questions()
    entries = {}
    for v in VERSIONS:
        for q in qs:
            a = read(v)[q["id"]]
            if a["refused"] or a.get("reused"):
                continue  # a refusal needs no marker; a reused answer gets version A's mark
            e = {"question": q["q"], "answer_to_mark": a["answer"]}
            if q["type"] == "unanswerable":
                e |= {"kind": "no_answer_in_docs", "why_no_answer": q["answer"]}
            else:
                e |= {"kind": "answerable", "reference": q["answer"], "required_facts": q["must_have"]}
            entries[f"{v}/{q['id']}"] = e | {"sources": [text[s["id"]] for s in a["sources"]]}
    # one marker gets both answers to a question, in random order, so the two are held to one standard
    rng, keys = random.Random(20261231), []
    ids = sorted({k.split("/")[1] for k in entries})
    rng.shuffle(ids)
    Path(out).mkdir(parents=True, exist_ok=True)
    for i in range(int(n)):
        mine = [k for k in entries if k.split("/")[1] in ids[i :: int(n)]]
        rng.shuffle(mine)
        rows = [{"n": len(keys) + j, **entries[k]} for j, k in enumerate(mine)]
        keys += mine
        (Path(out) / f"sample{i + 1}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        print(f"sample{i + 1}", len(rows))
    MARKS.mkdir(exist_ok=True)
    (MARKS / "keys.json").write_text(json.dumps(keys, indent=0) + "\n")


def marked() -> dict[str, dict[str, dict]]:
    keys = json.loads((MARKS / "keys.json").read_text())
    marks = {keys[r["n"]]: r for f in sorted(MARKS.glob("labels*.json")) for r in json.loads(f.read_text())}
    assert set(marks) == set(keys), set(keys) - set(marks)
    out = {}
    for v in VERSIONS:
        out[v] = {}
        for q in new_questions():
            a = read(v)[q["id"]]
            if a["refused"]:
                row = {"id": q["id"], "behaviour": "refused"}
            elif a.get("reused"):
                row = out["A"][q["id"]]
            else:
                m, una = marks[f"{v}/{q['id']}"], q["type"] == "unanswerable"
                row = {"id": q["id"], "behaviour": m["correct"] if una else "answered"}
                row |= ({} if una else {"correct": m["correct"]}) | {k: m[k] for k in ("supported", "note") if m.get(k)}  # fmt: skip
            out[v][q["id"]] = row
        (RESULTS / f"marked_final_{v}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out[v].values())
        )
    return out


def search_scores(qs, found, chunks) -> dict:
    h, docs = hits(qs, found, chunks), np.array([q["source"] for q in qs])
    out = {"of": len(qs)}
    for v, x in h.items():
        w = [hit(q, within([chunks[i] for i in found[v]["found"][q["id"]]], MAIN), SHOW) for q in qs]
        out[v] = {"found": int(x.sum()), "by_source": {s: f"{int(x[docs == s].sum())} of {int((docs == s).sum())}" for s in sorted(set(docs))},
                  "within_1000_words": int(sum(w)), "ms_per_question": found[v]["ms_per_question"]}  # fmt: skip
    d = h["B"].astype(float) - h["A"]
    out["B - A"] = {"diff": round(float(d.mean()), 3), "ci": boot(d), "gained": [q["id"] for q, x in zip(qs, d, strict=True) if x > 0],
                    "lost": [q["id"] for q, x in zip(qs, d, strict=True) if x < 0]}  # fmt: skip
    return out


def report() -> None:
    chunks, found, qs = by_id(), json.loads(FOUND.read_text()), new_questions()
    s, m = search_scores([q for q in qs if q["gold"]], found, chunks), marked()
    ok = {v: {q["id"]: good(q, m[v][q["id"]]) for q in qs} for v in VERSIONS}
    ans = {v: {"good": sum(ok[v].values()), "of": len(qs), "behaviour": Counter(r["behaviour"] for r in m[v].values()),
               "correct": Counter(r.get("correct") for r in m[v].values() if r.get("correct"))} for v in VERSIONS}  # fmt: skip
    yes, no = [q for q in qs if q["gold"]], [q for q in qs if not q["gold"]]
    for v, h in hits(yes, found, chunks).items():
        g = np.array([ok[v][q["id"]] for q in yes])
        src = np.array([q["source"] for q in yes])
        ans[v] |= {
            "good_ci": boot(list(ok[v].values())),
            "answerable": {"good": int(g.sum()), "of": len(yes), "refused": sum(m[v][q["id"]]["behaviour"] == "refused" for q in yes)},
            "no_answer_in_docs": {"good": sum(ok[v][q["id"]] for q in no), "of": len(no)},
            "by_source": {s: f"{int(g[src == s].sum())} of {int((src == s).sum())}" for s in sorted(set(src))},
            "good_when_section_found": f"{int(g[h].sum())} of {int(h.sum())}", "good_when_not": f"{int(g[~h].sum())} of {int((~h).sum())}",
        }  # fmt: skip
    ans["B - A"] = paired(ok["B"], ok["A"]) | {
        "gained": [i for i in ok["B"] if ok["B"][i] and not ok["A"][i]],
        "lost": [i for i in ok["B"] if ok["A"][i] and not ok["B"][i]],
        "answers_reused": sum(bool(r.get("reused")) for r in read("B").values()),
    }
    rule = {
        "finds_clearly_more": s["B - A"]["ci"][0] > 0,
        "good_answers_fall_by_at_most_3_points": (ans["B"]["good"] - ans["A"]["good"]) / len(qs) >= -0.03,
        "adds_at_most_one_second": found["B"]["ms_per_question"] - found["A"]["ms_per_question"] <= 1000,
    }
    res = {"search": s, "answers": ans, "rule": rule, "use_B": all(rule.values())}
    save("final", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"search": run_search, "pool": pool, "add": add, "answers": answers, "sample": sample, "report": report}[
        cmd
    ](*args)
