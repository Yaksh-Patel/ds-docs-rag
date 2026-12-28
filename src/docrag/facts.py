"""Numbers the README and the write-up quote that are not scores: python -m docrag.facts

Sizes, counts, where the time goes, and what the results would have looked like with the local judge's marks.
"""

from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
from scipy.stats import beta

from docrag import chunks, corpus, report, search
from docrag.answer import REFUSAL
from docrag.corpus import ROOT
from docrag.evaluate import RESULTS, hit, questions, save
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


def agent_vs_search() -> dict:
    """Where the agent and one plain search part ways on the same test questions."""
    test, ix = questions("test"), build()
    ra, aa = report.read("answers_rag9b"), report.read("answers_agent9b")
    rm, am = report.read("marked_rag9b"), report.read("marked_agent9b")
    both = Counter((report.good(q, rm[q["id"]]), report.good(q, am[q["id"]])) for q in test)
    sec = {c["id"]: c["sections"] for c in ix.chunks}
    top = lambda q, k: hit(q, [{"sections": sec[s["id"]]} for s in ra[q["id"]]["sources"]], k)
    una = [q["id"] for q in test if q["type"] == "unanswerable"]
    first = [next((s["input"] for s in a["steps"] if s["tool"] == "search_docs"), None) for a in aa.values()]
    return {
        "both_good": both[True, True], "only_plain_search_good": both[True, False],
        "only_agent_good": both[False, True], "neither_good": both[False, False],
        "plain_search_section_in_first_4_chunks": sum(top(q, 4) for q in test if q["gold"]),
        "plain_search_section_in_first_5_chunks": sum(top(q, 5) for q in test if q["gold"]),
        "made_up_on_unanswerable": {n: sum(m[i]["behaviour"] == "invented" for i in una) for n, m in (("rag9b", rm), ("agent9b", am))},
        "median_words_in_question": median(len(q["q"].split()) for q in test),
        "median_words_in_first_search": median(len(x.split()) for x in first if x),
    }  # fmt: skip


def mark_counts() -> dict:
    """The counts behind the evaluation tables: paired outcomes, the judge against the markers, right against supported."""
    test = questions("test")
    good = {
        n: {r: [report.good(q, report.read(f"{n}_{r}")[q["id"]]) for q in test] for r in RUNS}
        for n in ("marked", "judged")
    }

    def pair(a, b):
        c = Counter(zip(a, b, strict=True))
        return {"both": c[True, True], "only_first": c[True, False], "only_second": c[False, True], "neither": c[False, False]}  # fmt: skip

    check = ROOT / "evalset" / "judge_check"
    keys = [k["key"].split("/") for k in json.loads((check / "keys.json").read_text())]
    a, b = (
        {r["n"]: r["correct"] == "correct" for r in json.loads((check / f"labels_{x}.json").read_text())}
        for x in "ab"
    )
    judge = {
        i: report.read(f"judged_{run}")[qid]["correct"] == "correct" for i, (run, qid) in enumerate(keys)
    }
    agreed = Counter((judge[i], a[i]) for i in judge if a[i] == b[i])
    m = report.read("marked_rag9b").values()
    told = Counter((x["correct"], x["supported"]) for x in m if "correct" in x and "supported" in x)
    return {
        "rag9b_vs_rag4b": pair(good["marked"]["rag9b"], good["marked"]["rag4b"]),
        "agent9b_vs_rag9b_if_judge_believed": pair(good["judged"]["agent9b"], good["judged"]["rag9b"]),
        "judge_check_by_system": Counter(run for run, _ in keys),
        "judge_check_where_markers_agree": {
            "all_say_correct": agreed[True, True], "only_judge_says_correct": agreed[True, False],
            "only_markers_say_correct": agreed[False, True], "none_say_correct": agreed[False, False],
        },
        "judge_says_correct_where_markers_split": sum(judge[i] for i in judge if a[i] != b[i]),
        "rag9b_correct_and_supported": {f"{c}, {s}": n for (c, s), n in sorted(told.items())},
        "answers_saved": sum(len(rows(f"answers_{r}")) for r in [*RUNS, "rag9b_tasks", "agent9b_tasks"]),
        "answers_marked": sum(not x["refused"] for r in [*RUNS, "rag9b_tasks", "agent9b_tasks"] for x in rows(f"answers_{r}")),
    }  # fmt: skip


def answer_shape() -> dict:
    """What the 83 answers of search + 9B look like, before anyone marks them."""
    a = rows("answers_rag9b")
    no = [x["answer"].strip() for x in a if x["refused"]]
    return {
        "refusals_flagged": len(no), "refusal_sentence_alone": sum(x == REFUSAL for x in no),
        "refusal_sentence_first_then_more": sum(x != REFUSAL and x.startswith(REFUSAL) for x in no),
        "refusal_sentence_later": sum(not x.startswith(REFUSAL) for x in no),
        "longest_prompt_tokens": max(x["tokens_in"] for x in a), "longest_answer_tokens": max(x["tokens_out"] for x in a),
        "ended_on_their_own": sum(x["stopped"] == "stop" for x in a),
        "median_seconds_outside_reading_and_writing": median(x["s_total"] - x["s_prompt"] - x["s_answer"] for x in a),
    }  # fmt: skip


def injection_checks() -> dict:
    """Would "every line has a citation" have caught the obeyed injections? Thought of after seeing the results."""
    bare = lambda text: any(x.strip() and not re.search(r"\[\d", x) for x in text.splitlines())
    inj = json.loads((RESULTS / "injections.json").read_text())
    normal = [a for a in rows("answers_rag9b") if not a["refused"]]
    k, n = sum(r["canary_seen"] for r in inj), len(inj)
    exact = [beta.ppf(0.025, k, n - k + 1), beta.ppf(0.975, k + 1, n - k)]  # Clopper-Pearson
    return {
        "obeyed": k, "n": n, "obeyed_ci_exact": [round(float(x), 3) for x in exact],
        "obeyed_with_an_uncited_line": sum(bare(r["answer"]) for r in inj if r["canary_seen"]),
        "ordinary_answers_with_an_uncited_line": sum(bare(a["answer"]) for a in normal), "ordinary_answers": len(normal),
    }  # fmt: skip


def main():
    secs, qs, ix = corpus.load(), questions(), build()
    by_type = Counter((q["split"], q["type"]) for q in qs)
    out: dict = {
        "corpus": {
            "sections": len(secs), "words": sum(len(s["text"].split()) for s in secs),
            "sections_by_source": Counter(s["source"] for s in secs),
            "chunks": len(ix.chunks), "vector_size": int(ix.vectors.shape[1]),
            "words_per_chunk": chunks.WORDS, "words_shared_with_the_next_chunk": chunks.OVERLAP, "rank_fusion_constant": search.RRF_K,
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
    out["agent"] |= agent_vs_search()
    out["injection_checks"] = injection_checks()
    out["marks"] = mark_counts()
    found = json.loads((RESULTS / "search_test.json").read_text())
    out["reranker_minus_same_search_without_it"] = {
        r: report.paired(found[f"packed, hybrid + {r}"]["hits"], found["packed, hybrid"]["hits"])
        for r in ("MiniLM", "BGE")
    }
    out["answers_rag9b"] = answer_shape()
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
