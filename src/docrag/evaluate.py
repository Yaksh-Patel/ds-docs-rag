"""Search scores: did the right section come back, and how high?

python -m docrag.evaluate dev     # choose here
python -m docrag.evaluate test    # then report here
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from docrag import search
from docrag.corpus import ROOT

QUESTIONS = ROOT / "evalset" / "questions.jsonl"
RESULTS = ROOT / "results"
BUDGETS = (500, 1000, 1500, 2000)
MAIN = 1000  # words of context, about four full chunks


def questions(split=None) -> list[dict]:
    """split: dev, test, tasks (the agent tasks), new (written from ML Atlas), or None for dev and test together."""
    if split == "new":
        return [json.loads(x) for x in (ROOT / "evalset" / "atlas_questions.jsonl").read_text().splitlines()]
    if split == "tasks":
        return [json.loads(x) for x in (ROOT / "evalset" / "agent_tasks.jsonl").read_text().splitlines()]
    rows = [json.loads(x) for x in QUESTIONS.read_text().splitlines()]
    return [r for r in rows if split in (None, r["split"])]


def hit(q: dict, found: list[dict], k: int) -> bool:
    """Any gold section in the top k. A 'multi' question needs all of its sections, or an accepted substitute for each."""
    got = {s for c in found[:k] for s in c["sections"]}
    if q["type"] in ("multi", "hop", "calc"):
        alts = q.get("alts", {})
        return all(got & {g, *alts.get(g, [])} for g in q["gold"])
    return bool(got & set(q["gold"]))


def rank(q: dict, found: list[dict]) -> int | None:
    return next((i for i, c in enumerate(found, 1) if set(c["sections"]) & set(q["gold"])), None)


def boot(x, n=5000, seed=0) -> list[float]:
    """95% interval for a mean, by resampling the questions."""
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(v), 3) for v in np.percentile(m, [2.5, 97.5])]


def within(found: list[dict], words: int) -> list[dict]:
    """The chunks that fit in a fixed number of words, in order. Bigger chunks shouldn't win by taking more room."""
    out, used = [], 0
    for c in found:
        used += len(c["text"].split())
        if used > words:
            break
        out.append(c)
    return out


def score(index, qs, depth=30, **how) -> dict:
    qs = [q for q in qs if q["gold"]]
    index.search(qs[0]["q"], k=depth, **how)  # warm up: models load on the first call
    index._q.clear()  # so the timing includes embedding each question
    t = time.perf_counter()
    found = [index.search(q["q"], k=depth, **how) for q in qs]
    ms = 1000 * (time.perf_counter() - t) / len(qs)
    out = {"n": len(qs), "ms_per_question": round(ms, 1)}
    for k in (1, 5):
        out[f"hit@{k}"] = round(float(np.mean([hit(q, f, k) for q, f in zip(qs, found, strict=True)])), 3)
    for budget in BUDGETS:
        h = [hit(q, within(f, budget), depth) for q, f in zip(qs, found, strict=True)]
        out[f"hit@{budget}w"] = round(float(np.mean(h)), 3)
        if budget == MAIN:
            out["ci"], out["hits"] = boot(h), {q["id"]: bool(x) for q, x in zip(qs, h, strict=True)}
    rr = [1 / r if (r := rank(q, f[:10])) else 0 for q, f in zip(qs, found, strict=True)]
    out["mrr@10"] = round(float(np.mean(rr)), 3)
    return out


def save(name: str, data) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def main(splits):
    fixed, plain, sect, pack = (
        search.build("fixed"), search.build("sections", headings=False), search.build("sections"), search.build("packed"),
    )  # fmt: skip
    runs = {
        "fixed, keyword": (fixed, {"method": "keyword"}),
        "fixed, vector": (fixed, {"method": "vector"}),
        "fixed, hybrid": (fixed, {"method": "hybrid"}),
        "sections without headings, hybrid": (plain, {"method": "hybrid"}),
        "sections, hybrid": (sect, {"method": "hybrid"}),
        "packed, keyword": (pack, {"method": "keyword"}),
        "packed, vector": (pack, {"method": "vector"}),
        "packed, hybrid": (pack, {"method": "hybrid"}),
        "packed, hybrid + MiniLM": (pack, {"method": "hybrid", "reranker": "minilm"}),
        "packed, hybrid + BGE": (pack, {"method": "hybrid", "reranker": "bge"}),
    }
    for split in splits:
        res, qs = {}, questions(split)
        for name, (ix, how) in runs.items():
            r = res[name] = score(ix, qs, **how)
            line = "  ".join(f"{b}w {r[f'hit@{b}w']:.2f}" for b in BUDGETS)
            print(f"{split:5}{name:35} @1 {r['hit@1']:.2f}  @5 {r['hit@5']:.2f}  {line}  {r['ci']}  mrr {r['mrr@10']:.2f}"
                  f"  {r['ms_per_question']:.0f} ms", flush=True)  # fmt: skip
        save(f"search_{split}", res)


if __name__ == "__main__":
    main(sys.argv[1:] or ["dev"])
