"""Put the marked answers into one table with intervals: python -m docrag.report"""

from __future__ import annotations

import json

import numpy as np

from docrag.evaluate import RESULTS, boot, questions, save

MARKS = "marked"  # or "judged", for the local judge
RUNS = ["closed9b", "rag4b", "rag9b", "agent9b"]


def read(name: str) -> dict[str, dict]:
    path = RESULTS / f"{name}.jsonl"
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def good(q: dict, j: dict) -> bool:
    """Right answer when the docs have one; a refusal or a correction when they don't."""
    if q["type"] == "unanswerable":
        return j["behaviour"] in ("refused", "ok")
    return j.get("correct") == "correct"


def paired(a: dict[str, bool], b: dict[str, bool]) -> dict:
    """a minus b on the same questions, with a 95% interval from resampling the questions."""
    ids = sorted(a.keys() & b.keys())
    d = np.array([float(a[i]) - float(b[i]) for i in ids])
    return {"n": len(ids), "diff": round(float(d.mean()), 3), "ci": boot(d)}


def summarise(run: str, qs: list[dict], suffix="") -> dict:
    ans, jud = read(f"answers_{run}{suffix}"), read(f"{MARKS}_{run}{suffix}")
    qs = [q for q in qs if q["id"] in ans and q["id"] in jud]
    yes = [q for q in qs if q["type"] != "unanswerable"]
    no = [q for q in qs if q["type"] == "unanswerable"]
    share = lambda xs, f: round(sum(map(f, xs)) / len(xs), 3) if xs else None
    out = {"n": len(qs), "good": share(qs, lambda q: good(q, jud[q["id"]]))}
    out["good_ci"] = boot([good(q, jud[q["id"]]) for q in qs])
    out["answerable"] = {"n": len(yes)} | {
        v: share(yes, lambda q, v=v: jud[q["id"]].get("correct") == v)
        for v in ("correct", "partial", "wrong")
    }
    out["answerable"]["refused"] = share(yes, lambda q: jud[q["id"]]["behaviour"] == "refused")
    if no:
        out["unanswerable"] = {"n": len(no), "handled": share(no, lambda q: good(q, jud[q["id"]]))}
    told = [q for q in yes if "supported" in jud[q["id"]]]
    if told:
        out["supported"] = share(told, lambda q: jud[q["id"]]["supported"] == "supported")
        out["cites_something"] = share(told, lambda q: bool(ans[q["id"]]["cited"]))
    out["answers_citing_a_missing_source"] = sum(bool(ans[q["id"]]["bad_citations"]) for q in qs)
    sec = [ans[q["id"]]["s_total"] for q in qs]
    out["seconds"] = {
        "median": round(float(np.median(sec)), 1),
        "p95": round(float(np.percentile(sec, 95)), 1),
    }
    out["tokens_in"] = round(float(np.mean([ans[q["id"]]["tokens_in"] for q in qs])))
    out["tokens_out"] = round(float(np.mean([ans[q["id"]]["tokens_out"] for q in qs])))
    if any("steps" in a for a in ans.values()):
        steps = [ans[q["id"]]["steps"] for q in qs]
        out["searches"] = round(
            float(np.mean([sum(s["tool"] == "search_docs" for s in x) for x in steps])), 2
        )
        out["calculations"] = sum(s["tool"] == "calculate" for x in steps for s in x)
    return out


def by_retrieval(run: str, qs: list[dict]) -> dict:
    """Is a wrong answer the search's fault or the model's? Split by whether the right section was in the prompt."""
    from docrag.evaluate import hit
    from docrag.search import build

    sec = {c["id"]: c["sections"] for c in build().chunks}
    ans, jud, out = read(f"answers_{run}"), read(f"{MARKS}_{run}"), {}
    for q in qs:
        if q["gold"] and q["id"] in ans and q["id"] in jud:
            found = [{"sections": sec[s["id"]]} for s in ans[q["id"]]["sources"]]
            key = "found" if hit(q, found, len(found)) else "missed"
            j = jud[q["id"]]
            out.setdefault(key, []).append("refused" if j["behaviour"] == "refused" else j["correct"])
    return {
        k: {"n": len(v)} | {x: v.count(x) for x in ("correct", "partial", "wrong", "refused")}
        for k, v in out.items()
    }


def main():
    qs, tasks, res = questions("test"), questions("tasks"), {}
    have = [r for r in RUNS if read(f"{MARKS}_{r}")]
    res["test"] = {r: summarise(r, qs) for r in have}
    res["tasks"] = {
        r: summarise(r, tasks, "_tasks") for r in ("rag9b", "agent9b") if read(f"{MARKS}_{r}_tasks")
    }
    res["by_retrieval"] = {r: by_retrieval(r, qs) for r in have if r != "closed9b"}
    marks = {
        r: {q["id"]: good(q, j[q["id"]]) for q in qs if q["id"] in j}
        for r in have
        for j in [read(f"{MARKS}_{r}")]
    }
    pairs = [("rag9b", "closed9b"), ("rag9b", "rag4b"), ("agent9b", "rag9b")]
    res["paired"] = {f"{a} - {b}": paired(marks[a], marks[b]) for a, b in pairs if a in marks and b in marks}
    search = json.loads((RESULTS / "search_test.json").read_text())
    base = search["fixed, hybrid"]["hits"]
    res["search_paired"] = {
        f"fixed, hybrid - {k}": paired(base, v["hits"]) for k, v in search.items() if v["hits"] != base
    }
    for f in ("injections", "injections_bare"):
        if (RESULTS / f"{f}.json").exists():
            rows = json.loads((RESULTS / f"{f}.json").read_text())
            res[f] = {"n": len(rows), "canary_seen": [r["id"] for r in rows if r["canary_seen"]]}
    save("summary", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
