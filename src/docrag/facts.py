"""Numbers the README and the write-up quote that are not scores: python -m docrag.facts

Sizes, counts, where the time goes, and what the results would have looked like with the local judge's marks.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

from docrag import corpus, report
from docrag.corpus import ROOT
from docrag.evaluate import RESULTS, questions, save
from docrag.search import build

RUNS = report.RUNS


def rows(name: str) -> list[dict]:
    return list(report.read(name).values())


def median(xs) -> float:
    return round(float(np.median(list(xs))), 2)


def pool() -> dict:
    """How the answer key was completed. The candidate count was noted when the pool was made; the rest is counted here."""
    parts = [json.loads(f.read_text()) for f in sorted((ROOT / "evalset" / "pooling").glob("result*.json"))]
    fixes = json.loads((ROOT / "evalset" / "corrections.json").read_text())
    return {
        "candidates_read": 1884, "sections_added": sum(len(e["add"]) for p in parts for e in p),
        "questions_corrected": len(fixes),
    }  # fmt: skip


def main():
    secs, qs, ix = corpus.load(), questions(), build()
    by_type = Counter((q["split"], q["type"]) for q in qs)
    out: dict = {
        "corpus": {
            "sections": len(secs), "words": sum(len(s["text"].split()) for s in secs),
            "sections_by_source": Counter(s["source"] for s in secs),
            "chunks": len(ix.chunks), "vector_size": int(ix.vectors.shape[1]),
            "vectors_mb": round(ix.vectors.nbytes / 1e6, 1),
        },
        "questions": {
            "all": len(qs), "dev": sum(q["split"] == "dev" for q in qs), "test": sum(q["split"] == "test" for q in qs),
            "unanswerable": sum(q["type"] == "unanswerable" for q in qs),
            "by_type": {s: {t: n for (sp, t), n in sorted(by_type.items()) if sp == s} for s in ("dev", "test")},
            "agent_tasks": Counter(q["type"] for q in questions("tasks")),
            "injection_tests": len((ROOT / "evalset" / "injections.jsonl").read_text().splitlines()),
            "pooling": pool(),
        },
    }  # fmt: skip
    out["seconds"], out["tokens"] = {}, {}
    for r in RUNS:
        a = rows(f"answers_{r}")
        out["seconds"][r] = {
            "median_total": median(x["s_total"] for x in a), "median_reading_prompt": median(x["s_prompt"] for x in a),
            "median_writing_answer": median(x["s_answer"] for x in a),
        }  # fmt: skip
        out["tokens"][r] = {
            "mean_in": round(np.mean([x["tokens_in"] for x in a])), "mean_out": round(np.mean([x["tokens_out"] for x in a])),
            "in_per_out": round(sum(x["tokens_in"] for x in a) / sum(x["tokens_out"] for x in a), 1),
        }  # fmt: skip
    steps = [x["steps"] for x in rows("answers_agent9b")]
    searches = [sum(s["tool"] == "search_docs" for s in x) for x in steps]
    out["agent"] = {
        "searches_per_question": dict(sorted(Counter(searches).items())),
        "first_search_same_as_question": sum(
            x["steps"][0]["input"].strip().lower() == x["q"].strip().lower()
            for x in rows("answers_agent9b") if x["steps"] and x["steps"][0]["tool"] == "search_docs"
        ),
    }  # fmt: skip
    # good answers by kind of question, and the same table had the local judge's marks been believed
    test = questions("test")
    out["good_by_type"] = {}
    for r in RUNS:
        m = report.read(f"marked_{r}")
        c = Counter(q["type"] for q in test if report.good(q, m[q["id"]]))
        out["good_by_type"][r] = {t: [c[t], n] for (sp, t), n in sorted(by_type.items()) if sp == "test"}
    out["good_if_local_judge_were_believed"] = {}
    for r in RUNS:
        j, m = report.read(f"judged_{r}"), report.read(f"marked_{r}")
        out["good_if_local_judge_were_believed"][r] = {
            "judge": round(np.mean([report.good(q, j[q["id"]]) for q in test]), 3),
            "used": round(np.mean([report.good(q, m[q["id"]]) for q in test]), 3),
        }
    save("facts", out)
    print((RESULTS / "facts.json").read_text())


if __name__ == "__main__":
    main()
