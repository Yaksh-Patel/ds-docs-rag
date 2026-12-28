"""Did adding ML Atlas help? Compares the marked answers with and without it: python -m docrag.atlas_report"""

from __future__ import annotations

import json
from collections import Counter

from docrag.evaluate import hit, questions, save
from docrag.report import good, paired, read, summarise
from docrag.search import build


def compare(split: str, wide: str, narrow: str, wide_marks: str, narrow_marks: str) -> dict:
    qs = questions(split)
    a, b = read(wide_marks), read(narrow_marks)
    new = {q["id"]: good(q, a[q["id"]]) for q in qs}
    old = {q["id"]: good(q, b[q["id"]]) for q in qs}
    ans = read(wide)
    return {
        "with_atlas_good": sum(new.values()), "docs_only_good": sum(old.values()), "with_atlas - docs_only": paired(new, old),
        "gained": [i for i in new if new[i] and not old[i]], "lost": [i for i in new if old[i] and not new[i]],
        "answers_reused": sum(bool(ans[q["id"]].get("reused")) for q in qs),
        "questions_with_an_atlas_passage": sum(any(s["id"].startswith("ml-atlas/") for s in ans[q["id"]]["sources"]) for q in qs),
        "refused": {"with_atlas": sum(r["behaviour"] == "refused" for r in a.values()), "docs_only": sum(r["behaviour"] == "refused" for r in b.values())},
    }  # fmt: skip


def section_found(split: str, run: str) -> dict:
    sec = {c["id"]: c["sections"] for c in build(atlas=True).chunks}
    ans = read(run)
    qs = [q for q in questions(split) if q["gold"]]
    return {"n": len(qs), "found_in_top_5": sum(hit(q, [{"sections": sec[s["id"]]} for s in ans[q["id"]]["sources"]], 5) for q in qs)}  # fmt: skip


def main():
    old = compare("test", "answers_atlas9b", "answers_rag9b", "marked_atlas9b", "marked_rag9b_again")
    new = compare("new", "answers_atlas9b_new", "answers_rag9b_new", "marked_atlas9b_new", "marked_rag9b_new")
    first, again = read("marked_rag9b"), read("marked_rag9b_again")
    test = {q["id"]: q for q in questions("test")}
    old["docs_only_good_as_published"] = sum(good(q, first[i]) for i, q in test.items())
    old["docs_only_marks_that_changed"] = [
        i for i, q in test.items() if good(q, first[i]) != good(q, again[i])
    ]
    res = {
        "old_questions": old | {"with_atlas": summarise("atlas9b", list(test.values()))},
        "new_questions": new | {"types": Counter(q["type"] for q in questions("new")),
                                "with_atlas": summarise("atlas9b", questions("new"), "_new"),
                                "docs_only": summarise("rag9b", questions("new"), "_new")},
        "right_section_found": {f"{s}, {r}": section_found(s, f"answers_{r}") for s, r in (
            ("test", "rag9b"), ("test", "atlas9b"), ("new", "rag9b_new"), ("new", "atlas9b_new"))},
    }  # fmt: skip
    better = new["with_atlas - docs_only"]["ci"][0] > 0
    harmless = old["with_atlas - docs_only"]["diff"] >= -0.03
    res["default_on"] = {"clearly_better_on_new": better, "at_most_3_points_worse_on_old": harmless, "on": better and harmless}  # fmt: skip
    save("atlas", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
