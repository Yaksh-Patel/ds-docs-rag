"""Fine-tune the search model on question and passage pairs (plan: evalset/FINETUNE_PLAN.md). Needs: uv sync --extra train

python -m docrag.finetune memorise           # can the code learn 32 deliberately wrong pairs? If not, it is broken
python -m docrag.finetune time               # a few steps: seconds and memory
python -m docrag.finetune train 1e-4 hard    # learning rate; hard or plain. Saves the best pass in index/finetune/
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from collections import defaultdict

# by default PyTorch's GPU memory may grow past what a 16 GB Mac has, and it swaps; read when torch is imported
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.9")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.6")

import numpy as np
import torch
from peft import LoraConfig, TaskType
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss

from docrag.evaluate import RESULTS, ROOT
from docrag.search import TASK
from docrag.train_data import PAIRS, SEED, passages, runs

BASE = "Qwen/Qwen3-Embedding-0.6B"
OUT = ROOT / "index" / "finetune"
BATCH, MINI, PASSES, MAX_TOKENS = 32, 2, 3, 512  # MINI changes memory and speed, not the result
RANK, OTHERS = 16, 800  # OTHERS: passages from training pages that the tuning questions must also beat


def pairs() -> tuple[list[dict], list[dict]]:
    rows = [json.loads(x) for x in PAIRS.read_text().splitlines()]
    return [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "tune"]


def batches(rows: list[dict], rng: random.Random, size=BATCH) -> list[list[dict]]:
    """Shuffled batches in which no page appears twice: two passages from one page may both be right."""
    by = defaultdict(list)
    for r in rows:
        by[r["page"]].append(r)
    for v in by.values():
        rng.shuffle(v)
    out = []
    while True:
        # the pages with most left go first, or they would be stranded at the end; ties are random
        pages = sorted((p for p in by if by[p]), key=lambda p: (-len(by[p]), rng.random()))[:size]
        if len(pages) < size:
            break  # the few left over wait for the next pass, which shuffles again
        out.append([by[p].pop() for p in pages])
    rng.shuffle(out)
    return out


def number(pid: str) -> int:
    return int(re.search(r"::f(\d+)$", pid)[1])


class Negatives:
    """A passage from the same page that doesn't overlap the right one or repeat 12 words in a row from it; from the
    same source if the page has none."""

    def __init__(self, allowed: list[dict]):
        self.page, self.source = defaultdict(list), defaultdict(list)
        for p in allowed:
            self.page[p["page"]].append(p)
            self.source[p["page"].split("/")[0]].append(p)
        self.runs = {p["id"]: runs(p["text"]) for p in allowed}

    def pick(self, r: dict, rng: random.Random) -> str:
        new = lambda p: not self.runs[p["id"]] & self.runs[r["id"]]
        far = [p for p in self.page[r["page"]] if abs(number(p["id"]) - number(r["id"])) > 1 and new(p)]
        far = far or [p for p in self.source[r["page"].split("/")[0]] if p["page"] != r["page"] and new(p)]
        p = rng.choice(far)
        return f"{p['label']}\n\n{p['text']}"


def load(rank=RANK) -> SentenceTransformer:
    torch.manual_seed(SEED)
    m = SentenceTransformer(BASE, device="mps", model_kwargs={"dtype": torch.float32})
    m.max_seq_length = MAX_TOKENS
    # no dropout: the cached loss runs each text twice and both runs must agree
    m.add_adapter(LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))  # fmt: skip
    return m


def features(m, texts: list[str]) -> dict:
    f = m.preprocess(texts) if hasattr(m, "preprocess") else m.tokenize(texts)
    return {k: v.to(m.device) if hasattr(v, "to") else v for k, v in f.items()}


def step(m, loss_fn, opt, sched, columns: list[list[str]]) -> float:
    loss = loss_fn([features(m, c) for c in columns], None)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
    opt.step()
    sched.step()
    opt.zero_grad()
    return float(loss.detach())


def setup(m, lr: float, steps: int):
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm)))
    )
    return CachedMultipleNegativesRankingLoss(m, mini_batch_size=MINI), opt, sched


def embed(m, texts: list[str]) -> np.ndarray:
    m.eval()
    with torch.no_grad():
        return m.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)


def tuning_score(m, tune: list[dict], allowed: list[dict]) -> dict:
    """Meaning search alone, over the tuning pages' passages and 800 others."""
    pages = {r["page"] for r in tune}
    mine = [p for p in allowed if p["page"] in pages]
    rest = random.Random(SEED).sample([p for p in allowed if p["page"] not in pages], OTHERS)
    cand = mine + rest
    s = embed(m, [TASK + r["q"] for r in tune]) @ embed(m, [f"{p['label']}\n\n{p['text']}" for p in cand]).T
    right = np.array([[p["id"] for p in cand].index(r["id"]) for r in tune])
    rank = (s > s[np.arange(len(tune)), right][:, None]).sum(1) + 1
    return {"n": len(tune), "hit@1": round(float((rank <= 1).mean()), 4), "hit@5": round(float((rank <= 5).mean()), 4),
            "mrr@10": round(float(np.where(rank <= 10, 1 / rank, 0).mean()), 4)}  # fmt: skip


def memorise() -> None:
    """32 questions, each tied to the wrong passage. The plain model must fail this; a working trainer must learn it."""
    b = batches(pairs()[0], random.Random(1))[0]
    q, d = [TASK + r["q"] for r in b], [r["passage"] for r in b]
    d = d[1:] + d[:1]
    m = load()
    loss_fn, opt, sched = setup(m, 1e-3, 60)
    top = lambda: float(((embed(m, q) @ embed(m, d).T).argmax(1) == np.arange(len(q))).mean())
    print("matched before", top())
    for i in range(60):
        m.train()
        v = step(m, loss_fn, opt, sched, [q, d])
        if i % 10 == 9:
            print(i + 1, "loss", round(v, 3), "matched", top(), flush=True)
            if top() == 1:
                break


def timing(steps=6) -> None:
    train, _ = pairs()
    neg, rng = Negatives(passages()), random.Random(1)
    m = load()
    loss_fn, opt, sched = setup(m, 1e-4, steps)
    bs = batches(train, rng)
    for hard in (False, True):
        for i, b in enumerate(bs[:steps]):
            if i == 1:
                t = time.time()  # the first step warms up
            cols = [[TASK + r["q"] for r in b], [r["passage"] for r in b]] + (
                [[neg.pick(r, rng) for r in b]] if hard else []
            )
            step(m, loss_fn, opt, sched, cols)
        s = (time.time() - t) / (steps - 1)
        print(f"{'hard' if hard else 'plain'}: {s:.1f} s a step, {len(bs)} steps a pass, {s * len(bs) * PASSES / 60:.0f} min for {PASSES} passes, "
              f"memory {torch.mps.driver_allocated_memory() / 1e9:.1f} GB", flush=True)  # fmt: skip


def train(lr: float, hard: bool) -> None:
    name = f"lr{lr:g}-{'hard' if hard else 'plain'}"
    rows, tune = pairs()
    allowed = passages()
    neg, rng = (
        Negatives([p for p in allowed if p["page"] not in {r["page"] for r in tune}]),
        random.Random(SEED),
    )
    plan = [batches(rows, rng) for _ in range(PASSES)]
    m = load()
    loss_fn, opt, sched = setup(m, lr, sum(map(len, plan)))
    log = {"lr": lr, "hard": hard, "passes": [{"pass": 0, **tuning_score(m, tune, allowed)}]}
    print(name, log["passes"][0], flush=True)
    best, t = -1.0, time.time()
    for n, bs in enumerate(plan, 1):
        losses = []
        for i, b in enumerate(bs, 1):
            m.train()
            cols = [[TASK + r["q"] for r in b], [r["passage"] for r in b]] + (
                [[neg.pick(r, rng) for r in b]] if hard else []
            )
            losses.append(step(m, loss_fn, opt, sched, cols))
            if i % 20 == 0:
                print(f"{name} pass {n} step {i}/{len(bs)} loss {np.mean(losses[-20:]):.3f} {(time.time() - t) / 60:.0f} min", flush=True)  # fmt: skip
        r = {"pass": n, "loss": round(float(np.mean(losses)), 4), **tuning_score(m, tune, allowed)}
        log["passes"].append(r)
        print(name, r, flush=True)
        if r["mrr@10"] > best:
            best = r["mrr@10"]
            m.save_pretrained(str(OUT / name))
    log["minutes"] = round((time.time() - t) / 60, 1)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"finetune_{name}.json").write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "train":
        train(float(args[0]), args[1] == "hard")
    else:
        {"memorise": memorise, "time": timing}[cmd]()
