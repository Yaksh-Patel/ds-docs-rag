"""How far can the local judge be trusted? Compare it with two independent markers on the same answers.

evalset/judge_check/ holds the sampled answers' keys and each marker's marks. The markers are two larger models that
saw neither the judge's marks nor which system wrote an answer. They are a stronger second opinion, not human truth.

python -m docrag.judge_check
"""

from __future__ import annotations

import json

import numpy as np

from docrag.corpus import ROOT
from docrag.evaluate import save
from docrag.report import read

DIR = ROOT / "evalset" / "judge_check"


def kappa(a: list, b: list) -> float:
    """Agreement beyond what the two would reach by chance."""
    a, b = np.asarray(a), np.asarray(b)
    chance = sum((a == v).mean() * (b == v).mean() for v in set(a) | set(b))
    return 1.0 if chance == 1 else float(((a == b).mean() - chance) / (1 - chance))


def compare(x: dict, y: dict) -> dict:
    keys = [k for k in x if x[k] is not None and y.get(k) is not None]
    a, b = [x[k] for k in keys], [y[k] for k in keys]
    return {"n": len(keys), "agree": round(float(np.mean([p == q for p, q in zip(a, b, strict=True)])), 3),
            "kappa": round(kappa(a, b), 3)}  # fmt: skip


def main():
    keys = [k["key"] for k in json.loads((DIR / "keys.json").read_text())]
    judged = {run: read(f"judged_{run}") for run in {k.split("/")[0] for k in keys}}
    marks = {"judge": {k: judged[k.split("/")[0]][k.split("/")[1]] for k in keys}}
    for who in ("a", "b"):
        rows = {r["n"]: r for r in json.loads((DIR / f"labels_{who}.json").read_text())}
        marks[who] = {k: rows[i] for i, k in enumerate(keys)}
    out = {}
    for field, good in (("correct", "correct"), ("supported", "supported")):
        bi = {
            w: {k: None if m.get(field) is None else m[field] == good for k, m in ms.items()}
            for w, ms in marks.items()
        }
        sure = {k: v for k, v in bi["a"].items() if v is not None and v == bi["b"][k]}
        j = bi["judge"]
        out[field] = {
            "judge vs a": compare(j, bi["a"]), "judge vs b": compare(j, bi["b"]), "a vs b": compare(bi["a"], bi["b"]),
            "judge vs both (where they agree)": compare(j, sure),
            "judge says yes, both say no": sum(j[k] is True and not v for k, v in sure.items()),
            "judge says no, both say yes": sum(j[k] is False and v for k, v in sure.items()),
            "share marked yes": {w: round(float(np.mean([v for v in m.values() if v is not None])), 3) for w, m in bi.items()},
        }  # fmt: skip
    save("judge_check", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
