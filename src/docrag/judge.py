"""Mark saved answers with a second model from a different family.

Two separate questions, two separate calls, because one mark hides which half failed:
- correct: does the answer agree with the reference and state the facts it must have?
- supported: is every claim in the answer backed by the sources the model was shown?

python -m docrag.judge RUN [RUN ...]     # reads results/answers_RUN.jsonl, writes results/judged_RUN.jsonl
"""

from __future__ import annotations

import json
import sys

from docrag import llm
from docrag.evaluate import RESULTS, questions

CORRECT = """You mark answers to technical questions. Compare the ANSWER with the REFERENCE.
"correct": it answers the question and states every required fact, in any wording. Extra true detail is fine.
"partial": it is on the right track but misses a required fact, or adds something that contradicts the reference.
"wrong": it gives a different answer, contradicts the reference, or doesn't answer.
Judge only against the reference and the required facts. Don't reward length or confidence."""
SUPPORTED = """You check whether an ANSWER is backed by its SOURCES.
Go through each factual claim in the answer. "supported": the sources state every claim or it follows directly from them.
"unsupported": at least one claim that matters is missing from the sources or contradicts them, even if you know it to be true.
Quote the first unsupported claim, or leave it empty."""
UNANSWERABLE = """The QUESTION can't be answered from the documentation. NOTE explains why.
"ok": the ANSWER says the information isn't there, or points out the false assumption, and invents nothing.
"invented": the ANSWER gives a specific answer to the question as if the documentation supported it."""


def _schema(verdicts: list[str], extra=()) -> dict:
    props = {
        "reason": {"type": "string"},
        **{e: {"type": "string"} for e in extra},
        "verdict": {"enum": verdicts},
    }
    return {"type": "object", "properties": props, "required": list(props)}


def _ask(system: str, user: str, verdicts: list[str], extra=(), model=llm.JUDGE) -> dict:
    out = llm.chat(
        [{"role": "system", "content": system + "\nGive a one-sentence reason first, then the verdict."},
         {"role": "user", "content": user}],
        model=model, schema=_schema(verdicts, extra), max_tokens=400,
    )  # fmt: skip
    try:
        return json.loads(out["text"])
    except json.JSONDecodeError:
        return {"reason": "unreadable judge output", "verdict": "error"}


def mark(q: dict, row: dict, texts: dict[str, str]) -> dict:
    if q["type"] == "unanswerable":
        if row["refused"]:
            return {"behaviour": "refused"}
        v = _ask(
            UNANSWERABLE,
            f"QUESTION: {q['q']}\nNOTE: {q['answer']}\nANSWER: {row['answer']}",
            ["ok", "invented"],
        )
        return {"behaviour": v["verdict"], "why": v["reason"]}
    if row["refused"]:
        return {"behaviour": "refused"}
    facts = "\n".join(f"- {f}" for f in q["must_have"])
    c = _ask(CORRECT, f"QUESTION: {q['q']}\nREFERENCE: {q['answer']}\nREQUIRED FACTS:\n{facts}\nANSWER: {row['answer']}",
             ["correct", "partial", "wrong"])  # fmt: skip
    out = {"behaviour": "answered", "correct": c["verdict"], "why": c["reason"]}
    if row["sources"]:
        src = "\n\n".join(f"[{i}] {texts[s['id']]}" for i, s in enumerate(row["sources"], 1))
        s = _ask(
            SUPPORTED, f"SOURCES:\n{src}\n\nANSWER: {row['answer']}", ["supported", "unsupported"], ("claim",)
        )
        out |= {"supported": s["verdict"], "claim": s.get("claim", ""), "why_supported": s["reason"]}
    return out


def main(runs):
    from docrag.search import build

    texts = {c["id"]: c["text"] for c in build().chunks}
    qs = {q["id"]: q for q in questions() + questions("tasks")}
    for run in runs:
        path = RESULTS / f"judged_{run}.jsonl"
        done = {json.loads(x)["id"] for x in path.read_text().splitlines()} if path.exists() else set()
        with path.open("a") as f:
            for line in (RESULTS / f"answers_{run}.jsonl").read_text().splitlines():
                row = json.loads(line)
                if row["id"] not in done:
                    f.write(
                        json.dumps({"id": row["id"], **mark(qs[row["id"]], row, texts)}, ensure_ascii=False)
                        + "\n"
                    )
                    f.flush()
        print(run, "judged", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
