"""Training questions for the search model, written by the local 9B model (plan: evalset/FINETUNE_PLAN.md).

python -m docrag.train_data write [N]    # two questions a passage; carries on where it stopped. N: only the first N passages
python -m docrag.train_data filter       # drop bad ones, split off the tuning pages, save data/train_pairs.jsonl
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby

import Stemmer

from docrag import chunks as C
from docrag import corpus, llm
from docrag.evaluate import ROOT, questions
from docrag.fixes import Search, practice

RAW, PAIRS = ROOT / "data" / "train_questions_raw.jsonl", ROOT / "data" / "train_pairs.jsonl"
NEW = ROOT / "evalset" / "questions_new.jsonl"
SEED, WORKERS, TUNE = 20261231, 2, 0.10
STYLES = (
    "one short question of at most 15 words",
    "say what goes wrong, then ask why, without starting with I",
    "start with How do I or Can I",
    "two short sentences: the situation, then the question",
    "a quick, informal message to a colleague",
)
SCHEMA = {"type": "object", "properties": {"symptom": {"type": "string"}, "direct": {"type": "string"}},
          "required": ["symptom", "direct"]}  # fmt: skip
PROMPT = """You write search questions for a help tool that covers scikit-learn, LightGBM, MLflow and machine learning practice.
Below is one passage from the documentation, with the page it comes from. Write two questions that this passage answers.

1. "symptom": from a data scientist at work who has a problem or a goal and does NOT know what the feature is called. Describe what they see or want,
   in everyday words. Style: {style}. Don't use the name of the function, class, parameter or method that is the answer.
2. "direct": from someone who knows the topic and asks about one specific fact in the passage. Naming the feature is fine.

Rules for both:
- The passage itself must contain the answer. Ask about its main point, not a side remark.
- The question must make sense to someone who has never seen the passage. Never write "this section", "the example", "the text", "above" or "the guide".
- One or two short sentences, the way people type. Don't copy phrases from the passage.
- Make the two questions about different facts if the passage has more than one.

Page: {label}

Passage:
{text}"""


def answer_sections() -> set[str]:
    """Every section in the answer key of the new, practice or agent questions. None of their words may be trained on."""
    new = [json.loads(x) for x in NEW.read_text().splitlines()]
    return {
        s
        for q in new + practice() + questions("tasks")
        for s in [*q["gold"], *(a for v in q.get("alts", {}).values() for a in v)]
    }


def words_from() -> dict[str, set[str]]:
    """For each passage, every section that gives it even one word."""
    out = {}
    for secs in (corpus.load(), corpus.load(corpus.ATLAS)):
        for page, g in groupby(secs, key=lambda s: s["id"].split("#")[0]):
            ids = [s["id"] for s in g for _ in re.findall(r"\S+\s*", s["path"][-1] + "\n" + s["text"] + "\n")]
            for n, i in enumerate(range(0, max(1, len(ids) - C.OVERLAP), C.WORDS - C.OVERLAP)):
                out[f"{page}::f{n}"] = set(ids[i : i + C.WORDS])
    return out


def runs(text: str, n=12) -> set[tuple[str, ...]]:
    w = norm(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def passages() -> list[dict]:
    """The passages that may be trained on, with their labels, in a fixed random order. Also left out: those that repeat
    12 words in a row from an answer section, since the docs say some things twice."""
    held, src, s = answer_sections(), words_from(), Search()
    ok = [
        {"id": c["id"], "page": c["head"], "label": lab["text"].split("\n\n")[0], "text": c["text"]}
        for c, lab in zip(s.plain.chunks, s.label.chunks, strict=True)
        if not src[c["id"]] & held and len(c["text"].split()) >= 60
    ]
    random.Random(SEED).shuffle(ok)
    told = set().union(
        *(runs(s["text"]) for s in corpus.load() + corpus.load(corpus.ATLAS) if s["id"] in held)
    )
    return [p for p in ok if not runs(p["text"]) & told]


def ask(p: dict) -> dict:
    p = {**p, "style": STYLES[sum(p["id"].encode()) % len(STYLES)]}  # the same style each time for a passage
    r = llm.chat([{"role": "user", "content": PROMPT.format(**p)}], schema=SCHEMA, max_tokens=200, ctx=2048)
    try:
        d = json.loads(r["text"])
        return {"id": p["id"], "symptom": d["symptom"].strip(), "direct": d["direct"].strip()}
    except (ValueError, KeyError):
        return {"id": p["id"], "failed": r["text"][:200]}


def write(n: int | None = None) -> None:
    done = {json.loads(x)["id"] for x in RAW.read_text().splitlines()} if RAW.exists() else set()
    todo = [p for p in passages()[:n] if p["id"] not in done]
    t = time.time()
    with open(RAW, "a") as f, ThreadPoolExecutor(WORKERS) as ex:
        for i, r in enumerate(ex.map(ask, todo), 1):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if i % 100 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}  {(time.time() - t) / i:.2f} s a passage", flush=True)


def norm(q: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", q.lower())


STOP = frozenset(
    """a an the i my is are it to of in on for and or do does how what why when which can should with if me we our that this be
    from at as by not you your so but have has was""".split()  # noqa: SIM905
)
STEM = Stemmer.Stemmer("english")
BAD = re.compile(
    r"\b(this|the) (section|passage|text|example|guide|document(ation)?|page|article|snippet|table|post|tutorial)\b|\babove\b|\bdescribed here\b",
    re.IGNORECASE,
)


def content(q: str) -> set[str]:
    """Stemmed words that carry meaning."""
    return set(STEM.stemWords([w for w in norm(q) if w not in STOP]))


def near(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, min(len(a), len(b)))


def filter_() -> None:
    P = {p["id"]: p for p in passages()}
    new = [json.loads(x) for x in NEW.read_text().splitlines()]
    # every test question, also those with no answer in the docs, and the agent tasks
    tests = [content(q["q"]) for q in questions() + questions("new") + questions("tasks") + new]
    pages = sorted({p["page"] for p in P.values()})
    tune = set(random.Random(SEED).sample(pages, round(TUNE * len(pages))))
    out, why, seen = [], Counter(), {}
    for r in map(json.loads, RAW.read_text().splitlines()):
        if "failed" in r or r["id"] not in P:
            why["unreadable"] += 1
            continue
        for kind in ("symptom", "direct"):
            q, w = r[kind], content(r[kind])
            if len(w) < 4 or len(q.split()) > 60:
                why["too short or long"] += 1
            elif BAD.search(q):
                why["refers to the text"] += 1
            elif any(near(w, t) > 0.5 for t in tests):
                why["close to a test question"] += 1
            elif frozenset(w) in seen or any(
                near(w, o) > 0.85 for o in seen.values() if abs(len(o) - len(w)) < 4
            ):
                why["near copy"] += 1
            else:
                seen[frozenset(w)] = w
                p = P[r["id"]]
                out.append({"q": q, "kind": kind, "id": r["id"], "page": p["page"], "passage": f"{p['label']}\n\n{p['text']}",
                            "split": "tune" if p["page"] in tune else "train"})  # fmt: skip
    PAIRS.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
    print(dict(why), "kept", Counter((x["split"], x["kind"]) for x in out))


if __name__ == "__main__":
    if sys.argv[1] == "write":
        write(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        filter_()
