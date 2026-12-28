"""Search scores: did the right section come back, and how high?

python -m docrag.evaluate        # every method on the dev questions, then the chosen one on test
"""

from __future__ import annotations

import json
import time

import numpy as np

from docrag import search
from docrag.corpus import ROOT

QUESTIONS = ROOT / "evalset" / "questions.jsonl"
RESULTS = ROOT / "results"


def questions(split=None) -> list[dict]:
    """split: dev, test, tasks (the agent tasks), or None for dev and test together."""
    if split == "tasks":
        return [json.loads(x) for x in (ROOT / "evalset" / "agent_tasks.jsonl").read_text().splitlines()]
    rows = [json.loads(x) for x in QUESTIONS.read_text().splitlines()]
    return [r for r in rows if split in (None, r["split"])]


def hit(q: dict, found: list[dict], k: int) -> bool:
    """Any gold section in the top k. A 'multi' question needs all of its sections."""
    got = {s for c in found[:k] for s in c["sections"]}
    need = set(q["gold"])
    return need <= got if q["type"] == "multi" else bool(need & got)


def rank(q: dict, found: list[dict]) -> int | None:
    return next((i for i, c in enumerate(found, 1) if set(c["sections"]) & set(q["gold"])), None)


def boot(x, n=5000, seed=0) -> list[float]:
    """95% interval for a mean, by resampling the questions."""
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(v), 3) for v in np.percentile(m, [2.5, 97.5])]


def score(index, qs, k_max=10, **how) -> dict:
    qs = [q for q in qs if q["gold"]]
    index.search(qs[0]["q"], k=k_max, **how)  # warm up: models load on the first call
    t = time.perf_counter()
    found = [index.search(q["q"], k=k_max, **how) for q in qs]
    ms = 1000 * (time.perf_counter() - t) / len(qs)
    out = {"n": len(qs), "ms_per_question": round(ms, 1)}
    for k in (1, 3, 5, 10):
        h = [hit(q, f, k) for q, f in zip(qs, found, strict=True)]
        out[f"hit@{k}"] = round(float(np.mean(h)), 3)
        if k == 5:
            out["hit@5_ci"], out["_hits5"] = boot(h), {q["id"]: bool(x) for q, x in zip(qs, h, strict=True)}
    rr = [1 / r if (r := rank(q, f)) else 0 for q, f in zip(qs, found, strict=True)]
    out["mrr@10"] = round(float(np.mean(rr)), 3)
    return out


def save(name: str, data) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def main():
    res = {}
    a, b, c = search.build(), search.build("fixed"), search.build("sections", headings=False)
    runs = {
        "fixed, keyword": (b, {"method": "keyword"}),
        "fixed, vector": (b, {"method": "vector"}),
        "fixed, hybrid": (b, {"method": "hybrid"}),
        "sections without headings, hybrid": (c, {"method": "hybrid"}),
        "sections, keyword": (a, {"method": "keyword"}),
        "sections, vector": (a, {"method": "vector"}),
        "sections, hybrid": (a, {"method": "hybrid"}),
        "sections, hybrid + MiniLM": (a, {"method": "hybrid", "reranker": "minilm"}),
        "sections, hybrid + BGE": (a, {"method": "hybrid", "reranker": "bge"}),
        "sections, vector + BGE": (a, {"method": "vector", "reranker": "bge"}),
    }
    for split in ("dev", "test"):
        qs = questions(split)
        for name, (ix, how) in runs.items():
            ix._q.clear()  # so timings include embedding the question
            r = res.setdefault(name, {})[split] = score(ix, qs, **how)
            print(f"{split:5}{name:36} hit@1 {r['hit@1']:.2f}  @3 {r['hit@3']:.2f}  @5 {r['hit@5']:.2f} {r['hit@5_ci']}"
                  f"  @10 {r['hit@10']:.2f}  mrr {r['mrr@10']:.2f}  {r['ms_per_question']:.0f} ms", flush=True)  # fmt: skip
    save("search", res)


if __name__ == "__main__":
    main()
