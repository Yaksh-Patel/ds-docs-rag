"""Four fixes to the search over the docs and ML Atlas, alone and together (plan: evalset/SEARCH_PLAN.md).

python -m docrag.fixes run alone                  # search the 134 practice questions with each fix alone
python -m docrag.fixes pool alone OUT.json        # passages to read: sections the answer key doesn't list
python -m docrag.fixes score                      # scores for everything run so far
python -m docrag.fixes run together LABELS TOOL PAGES RERANKER    # the best setting of each that gained, 0 for none
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from itertools import combinations

import numpy as np

from docrag import corpus, search
from docrag.evaluate import MAIN, RESULTS, ROOT, boot, hit, questions, save, within

TOOLS = {
    "scikit-learn": r"scikit|sklearn",
    "lightgbm": r"lightgbm|lgbm|\blgb\b",
    "mlflow": r"mlflow",
}
NONE = {"labels": False, "tool": 1.0, "pages": 0, "reranker": None}
ALONE = [{"labels": True}, {"tool": 1.1}, {"tool": 1.2}, {"pages": 2}, {"pages": 3}, {"pages": 5},
         {"reranker": "minilm"}, {"reranker": "bge"}]  # fmt: skip
FOUND = RESULTS / "practice_found.json"
KEY = (
    ROOT / "evalset" / "practice_key.json"
)  # sections added to the answer key for the practice questions only
DEPTH, POOL, K, SHOW = 50, 30, 5, 30


def name(how: dict) -> str:
    h = {**NONE, **how}
    parts = [
        "labels" if h["labels"] else "",
        f"tool x{h['tool']}" if h["tool"] != 1 else "",
        f"top {h['pages']} pages" if h["pages"] else "",
        {"minilm": "MiniLM", "bge": "BGE"}.get(h["reranker"], ""),
    ]
    return " + ".join(p for p in parts if p) or "current search"


def labelled(chunks: list[dict], secs: dict[str, dict]) -> list[dict]:
    """The same passages with their tool, page and section names in front, for searching only."""
    out = []
    for c in chunks:
        s = [secs[i] for i in c["sections"]]
        names = dict.fromkeys(x["path"][-1] for x in s)
        out.append(
            {**c, "text": f"{s[0]['source']} > {s[0]['path'][0]} > {' / '.join(names)}\n\n{c['text']}"}
        )
    return out


class Search:
    def __init__(self):
        secs = {s["id"]: s for s in corpus.load() + corpus.load(corpus.ATLAS)}
        self.plain = search.build(atlas=True)
        self.label = search.Index(labelled(self.plain.chunks, secs), "docs+atlas-labelled")

    def find(self, q: str, k=K, labels=False, tool=1.0, pages=0, reranker=None) -> list[dict]:
        """Fuse, favour the named tool, keep the best pages, rerank: each step only if asked for."""
        ix, chunks = (self.label if labels else self.plain), self.plain.chunks
        score: dict[int, float] = {}
        for ranked in (ix.keyword(q, DEPTH), ix.vector(q, DEPTH)):
            for r, i in enumerate(ranked):
                score[i] = score.get(i, 0) + 1 / (search.RRF_K + r + 1)
        named = [t for t, pat in TOOLS.items() if re.search(pat, q, re.IGNORECASE)]
        if tool != 1 and named:
            score = {
                i: s * (tool if chunks[i]["head"].split("/")[0] in named else 1) for i, s in score.items()
            }
        ids = sorted(score, key=score.get, reverse=True)
        rest: list[int] = []
        if pages:
            by: dict[str, list[float]] = {}
            for i in ids:
                by.setdefault(chunks[i]["head"], []).append(score[i])
            top = set(sorted(by, key=lambda p: sum(by[p][:3]), reverse=True)[:pages])
            rest = [i for i in ids if chunks[i]["head"] not in top]
            ids = [i for i in ids if chunks[i]["head"] in top]
        if reranker:
            ids = ix.rerank(q, ids[:POOL], POOL, reranker) + ids[POOL:]
        return [chunks[i] for i in (ids + rest)[:k]]  # other pages only fill gaps


def practice() -> list[dict]:
    qs = [q for q in questions() + questions("new") if q["gold"]]
    extra = json.loads(KEY.read_text()) if KEY.exists() else {}
    for q in qs:
        for a in extra.get(q["id"], []):
            if isinstance(a, str):
                q["gold"] = [*q["gold"], a]
            else:
                q["alts"] = {**q.get("alts", {})}
                q["alts"][a["replaces"]] = [*q["alts"].get(a["replaces"], []), a["sid"]]
    return qs


def together(labels, tool, pages, reranker) -> list[dict]:
    best = {"labels": labels == "1", "tool": float(tool) or 1.0, "pages": int(pages),
            "reranker": None if reranker == "0" else reranker}  # fmt: skip
    on = [k for k in best if best[k] != NONE[k]]
    sets = [c for n in {2, len(on)} for c in combinations(on, n) if n <= len(on) and n > 1]
    return [{k: best[k] for k in c} for c in sets]


def run(hows: list[dict]) -> None:
    s, qs = Search(), practice()
    done = json.loads(FOUND.read_text()) if FOUND.exists() else {}
    for how in hows:
        s.find(qs[0]["q"], **how)  # warm up
        s.plain._q.clear()
        s.label._q.clear()
        t = time.perf_counter()
        found = {q["id"]: [c["id"] for c in s.find(q["q"], k=SHOW, **how)] for q in qs}
        ms = 1000 * (time.perf_counter() - t) / len(qs)
        done[name(how)] = {"how": how, "ms_per_question": round(ms, 1), "found": found}
        print(f"{name(how):50}{ms:6.0f} ms", flush=True)
    FOUND.write_text(json.dumps(done) + "\n")


def pool(out: str, only_new_of: str | None = None) -> None:
    """For questions some method misses: every unlisted section in any method's five passages, shuffled and unnamed."""
    chunks = {c["id"]: c for c in search.build(atlas=True).chunks}
    secs = {s["id"]: s for s in corpus.load() + corpus.load(corpus.ATLAS)}
    done = json.loads(FOUND.read_text())
    read = {tuple(x) for x in json.loads((ROOT / only_new_of).read_text())} if only_new_of else set()
    todo, seen, rng = [], [], random.Random(1)
    for q in practice():
        lists = [[chunks[i] for i in m["found"][q["id"]][:K]] for m in done.values()]
        if all(hit(q, f, K) for f in lists):
            continue
        known = {*q["gold"], *(a for v in q.get("alts", {}).values() for a in v)}
        new = sorted({s for f in lists for c in f for s in c["sections"]} - known)
        new = [s for s in new if (q["id"], s) not in read]
        rng.shuffle(new)
        seen += [[q["id"], s] for s in new]
        if new:
            todo.append({"id": q["id"], "q": q["q"], "type": q["type"], "answer": q["answer"], "must_have": q["must_have"],
                         "gold": q["gold"], "candidates": [{"sid": s, "text": secs[s]["text"]} for s in new]})  # fmt: skip
    with open(out, "w") as f:
        json.dump(todo, f, indent=1, ensure_ascii=False)
    with open(out.replace(".json", "_pairs.json"), "w") as f:
        json.dump(seen, f)
    print(len(todo), "questions,", len(seen), "sections to read")


def score() -> None:
    chunks = {c["id"]: c for c in search.build(atlas=True).chunks}
    qs, out = practice(), {}
    done = json.loads(FOUND.read_text())
    hits = {
        n: np.array([hit(q, [chunks[i] for i in m["found"][q["id"]]], K) for q in qs])
        for n, m in done.items()
    }
    base = hits["current search"]
    for n, m in done.items():
        h, atlas = hits[n], np.array([q["id"].startswith("atl") for q in qs])
        w = [hit(q, within([chunks[i] for i in m["found"][q["id"]]], MAIN), SHOW) for q in qs]
        out[n] = {"how": m["how"], "found": int(h.sum()), "of": len(qs), "docs": int(h[~atlas].sum()), "atlas": int(h[atlas].sum()),
                  "gained": [q["id"] for q, a, b in zip(qs, h, base, strict=True) if a and not b],
                  "lost": [q["id"] for q, a, b in zip(qs, h, base, strict=True) if b and not a],
                  "diff_ci": boot(h.astype(float) - base), "within_1000_words": int(sum(w)), "ms_per_question": m["ms_per_question"]}  # fmt: skip
        r = out[n]
        print(f"{n:50}{r['found']:4}/{r['of']}  docs {r['docs']:3} atlas {r['atlas']:3}  +{len(r['gained'])} -{len(r['lost'])}"
              f"  {r['diff_ci']}  1000w {r['within_1000_words']}  {r['ms_per_question']:.0f} ms")  # fmt: skip
    save("practice_search", out)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "run":
        run([{}, *ALONE] if args[0] == "alone" else together(*args[1:]))
    elif cmd == "pool":
        pool(*args[1:])
    else:
        score()
