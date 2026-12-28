"""Answer every test question one way and save each answer as it finishes. Safe to stop and restart.

python -m docrag.runs rag9b|rag4b|closed9b|agent9b [--split dev|tasks]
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
    with path.open("a") as f:
        for i, q in enumerate(todo, 1):
            t = time.perf_counter()
            row = {"id": q["id"], "q": q["q"], **RAG[name](q["q"])}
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
