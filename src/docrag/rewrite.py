"""Does it help to rewrite the user's question into the docs' words before searching?

python -m docrag.rewrite dev     # try every variant, choose one
python -m docrag.rewrite test    # score that one variant, once, against the current search

Rules, set before any score was seen:
- Choose on dev by hit@1000w, the measure the search was first chosen by. Ties go to hit@5, then MRR, then the smaller model.
- "Clearly better" means the paired 95% interval on test, new minus current, lies above zero. Otherwise the current search stays.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from docrag import llm
from docrag.evaluate import BUDGETS, MAIN, RESULTS, boot, hit, questions, rank, save, within
from docrag.search import Index, build

ABOUT = (
    "The documentation covers scikit-learn, LightGBM, MLflow and a tutorial series on data science pipelines."
)
PROMPTS = {
    "terms": f"""A user has asked a question in everyday words. {ABOUT}
List the names the documentation would use for this: the feature, class, function, parameter or technique, and its standard term.
Reply with 3 to 8 names or short phrases separated by commas, and nothing else. Do not answer the question.""",
    "heading": f"""A user has asked a question in everyday words. {ABOUT}
Rewrite it as one short search query in the documentation's own technical vocabulary, like a section title.
Keep the library's name if the user gave one. If the question has two parts, cover both. Reply with the query and nothing else.""",
    "passage": f"""A user has asked a question in everyday words. {ABOUT}
Write the two or three sentences of documentation that would answer it, in the documentation's style, naming the feature or
parameter involved. It is used only to search, so a good guess is fine. Reply with the sentences and nothing else.""",
}
# How the rewrite is used: which texts go to the keyword search and which to the search by meaning
MODES = {
    "alone": lambda q, r: ([r], [r]),
    "with the question": lambda q, r: ([q, r], [q, r]),
    "for keywords only": lambda q, r: ([r], [q]),
}
MODELS = {"4B": llm.SMALL, "9B": llm.ANSWER}


def rewrite(q: str, kind: str, model: str) -> dict:
    t = time.perf_counter()
    out = llm.chat(
        [{"role": "system", "content": PROMPTS[kind]}, {"role": "user", "content": q}],
        model=model, max_tokens=160,
    )  # fmt: skip
    return {"text": " ".join(out["text"].split()) or q, "seconds": round(time.perf_counter() - t, 2)}


def rewrites(split: str, kind: str, size: str, qs: list[dict]) -> dict[str, dict]:
    """Saved as they are made, so every rewrite can be read afterwards."""
    path = RESULTS / f"rewrites_{split}.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    have = {r["id"]: r for r in rows if (r["kind"], r["model"]) == (kind, size)}
    todo = [q for q in qs if q["id"] not in have]
    if todo:
        rewrite("warm up", kind, MODELS[size])  # so the times don't include loading the model
    with path.open("a") as f:
        for q in todo:
            r = {"id": q["id"], "kind": kind, "model": size, "q": q["q"]} | rewrite(
                q["q"], kind, MODELS[size]
            )
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            have[q["id"]] = r
    return have


def measure(qs: list[dict], found: list[list[dict]]) -> dict:
    pairs = list(zip(qs, found, strict=True))
    out: dict = {"n": len(qs)}
    for k in (1, 5):
        out[f"hits@{k}"] = {q["id"]: bool(hit(q, f, k)) for q, f in pairs}
        out[f"hit@{k}"] = round(float(np.mean(list(out[f"hits@{k}"].values()))), 3)
    for b in BUDGETS:
        h = {q["id"]: bool(hit(q, within(f, b), len(f))) for q, f in pairs}
        out[f"hit@{b}w"] = round(float(np.mean(list(h.values()))), 3)
        if b == MAIN:
            out["hits"], out["ci"] = h, boot(list(h.values()))
    out["mrr@10"] = round(float(np.mean([1 / r if (r := rank(q, f[:10])) else 0 for q, f in pairs])), 3)
    return out


def paired(new: dict[str, bool], old: dict[str, bool]) -> dict:
    d = [float(new[i]) - float(old[i]) for i in old]
    return {"n": len(d), "diff": round(float(np.mean(d)), 3), "ci": boot(d),
            "gained": [i for i in old if new[i] and not old[i]], "lost": [i for i in old if old[i] and not new[i]]}  # fmt: skip


def current(ix: Index, qs: list[dict]) -> dict:
    return measure(qs, [ix.search(q["q"], k=30) for q in qs])


def variant(ix: Index, split: str, qs: list[dict], kind: str, mode: str, size: str) -> dict:
    rw = rewrites(split, kind, size, qs)
    found = [[ix.chunks[i] for i in ix.fuse(*MODES[mode](q["q"], rw[q["id"]]["text"]), 30)] for q in qs]
    seconds = [rw[q["id"]]["seconds"] for q in qs]
    return measure(qs, found) | {"kind": kind, "mode": mode, "model": size,
                                 "median_rewrite_seconds": round(float(np.median(seconds)), 2)}  # fmt: skip


def show(name: str, r: dict) -> None:
    line = "  ".join(f"{b}w {r[f'hit@{b}w']:.2f}" for b in BUDGETS)
    print(f"{name:38} @1 {r['hit@1']:.2f}  @5 {r['hit@5']:.2f}  {line}  mrr {r['mrr@10']:.2f}", flush=True)


def main(split: str):
    ix, qs = build(), [q for q in questions(split) if q["gold"]]
    res: dict = {"current": current(ix, qs)}
    show("current", res["current"])
    if split == "dev":
        res["variants"] = {}
        for size in MODELS:  # smaller first, so it wins a full tie
            for kind in PROMPTS:
                for mode in MODES:
                    name = f"{kind}, {mode}, {size}"
                    r = res["variants"][name] = variant(ix, split, qs, kind, mode, size)
                    show(name, r)
        best = max(res["variants"], key=lambda n: tuple(res["variants"][n][m] for m in (f"hit@{MAIN}w", "hit@5", "mrr@10")))  # fmt: skip
        new = res["variants"][best]
        res["chosen"] = {"name": best} | {k: new[k] for k in ("kind", "mode", "model")}
    else:
        c = json.loads((RESULTS / "rewrite_dev.json").read_text())["chosen"]
        new = res["rewritten"] = variant(ix, split, qs, c["kind"], c["mode"], c["model"])
        res["chosen"] = c
        show(c["name"], new)
    old = res["current"]
    res["paired"] = {
        "hit@1000w": paired(new["hits"], old["hits"]),
        "hit@5": paired(new["hits@5"], old["hits@5"]),
        "hit@1": paired(new["hits@1"], old["hits@1"]),
    }
    res["clearly_better"] = res["paired"]["hit@1000w"]["ci"][0] > 0
    save(f"rewrite_{split}", res)
    print(res["chosen"], json.dumps(res["paired"], indent=1), "clearly better:", res["clearly_better"])


if __name__ == "__main__":
    main(sys.argv[1])
