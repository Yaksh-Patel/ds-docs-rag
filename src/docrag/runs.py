"""Answer every test question one way and save each answer as it finishes. Safe to stop and restart.

python -m docrag.runs rag9b|rag4b|closed9b|agent9b|atlas9b [--split dev|tasks|new]

atlas9b searches ML Atlas too. Where that gives the model the same passages as rag9b, the prompt is the same, so it reuses that answer.
"""

from __future__ import annotations

import json
import sys
import time

from docrag import agent, llm
from docrag.answer import answer, closed_book
from docrag.evaluate import RESULTS, questions
from docrag.search import build
from docrag.settings import FINAL

_index = build()
_wide = None


def wide(q: str, before: dict | None) -> dict:
    global _wide
    _wide = _wide or build(atlas=True)
    found = _wide.search(q, **FINAL)
    if before and [c["id"] for c in found] == [s["id"] for s in before["sources"]]:
        return before | {"reused": True}
    return answer(q, _wide, llm.ANSWER, **FINAL)


RAG = {
    "rag9b": lambda q: answer(q, _index, llm.ANSWER, **FINAL),
    "rag4b": lambda q: answer(q, _index, llm.SMALL, **FINAL),
    "closed9b": lambda q: closed_book(q, llm.ANSWER),
    "agent9b": lambda q: agent.run(q, _index, llm.ANSWER, **{**FINAL, "k": 4}),
}


def main(name: str, split: str):
    path = RESULTS / f"answers_{name}{'' if split == 'test' else '_' + split}.jsonl"
    RESULTS.mkdir(exist_ok=True)
    done = {json.loads(x)["id"] for x in path.read_text().splitlines()} if path.exists() else set()
    todo = [q for q in questions(split) if q["id"] not in done]
    base = RESULTS / path.name.replace("atlas9b", "rag9b")
    before = {r["id"]: r for r in map(json.loads, base.read_text().splitlines())} if name == "atlas9b" else {}
    with path.open("a") as f:
        for i, q in enumerate(todo, 1):
            t = time.perf_counter()
            row = {
                "id": q["id"],
                "q": q["q"],
                **(wide(q["q"], before.get(q["id"])) if name == "atlas9b" else RAG[name](q["q"])),
            }
            if not row.get("reused"):
                row["s_total"] = round(time.perf_counter() - t, 2)
            row = {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0:
                print(name, i, "of", len(todo), flush=True)
    print(name, "done", len(todo), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    split = args.pop(args.index("--split") + 1) if "--split" in args else "test"
    for run in [a for a in args if a != "--split"]:
        main(run, split)
