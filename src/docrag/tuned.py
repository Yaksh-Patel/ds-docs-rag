"""Use a fine-tuned search model as it would really run: merged, compressed like the current one, in Ollama
(plan: evalset/FINETUNE_PLAN.md, part 3). Needs: uv sync --extra train

python -m docrag.tuned build       # the version with the best tuning score, as an Ollama model named docrag-embed
python -m docrag.tuned check       # does Ollama give the same vectors, and the same tuning score, as the trained model?
python -m docrag.tuned practice    # ONCE: search the 134 practice questions with it, names on passages
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from docrag import fixes, llm
from docrag.evaluate import RESULTS, ROOT

NAME = "docrag-embed"
OUT = ROOT / "index" / "finetune"
MODELS = Path.home() / ".ollama" / "models"
PARTS = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output"}


def best() -> tuple[str, float]:
    """The version whose best pass scores highest on the tuning questions."""
    logs = {p.stem.removeprefix("finetune_"): json.loads(p.read_text()) for p in RESULTS.glob("finetune_lr*.json")}  # fmt: skip
    top = {n: max(r["mrr@10"] for r in d["passes"][1:]) for n, d in logs.items()}
    assert len(top) == 4, f"the plan compares four versions, found {sorted(top)}"
    n = max(top, key=top.get)
    return n, top[n]


def current_file() -> Path:
    """The file Ollama uses for the current search model."""
    model, tag = llm.EMBED.split(":")
    m = json.loads((MODELS / "manifests/registry.ollama.ai/library" / model / tag).read_text())
    d = next(x["digest"] for x in m["layers"] if x["mediaType"].endswith("image.model"))
    return MODELS / "blobs" / d.replace(":", "-")


def weights(version: str | None):
    """Name in the Ollama file and full weights for each table that training changes. None: the untrained model's."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    from docrag.finetune import BASE

    base = safe_open(Path(snapshot_download(BASE, local_files_only=True)) / "model.safetensors", "pt")
    names = {k.removeprefix("model."): k for k in base.keys()}  # noqa: SIM118
    add, scale = {}, 0.0
    if version:
        a = safe_open(OUT / version / "adapter_model.safetensors", "pt")
        add = {k.split("layers.", 1)[1]: a.get_tensor(k).float() for k in a.keys()}  # noqa: SIM118
        c = json.loads((OUT / version / "adapter_config.json").read_text())
        scale = c["lora_alpha"] / c["r"]
        assert len(add) == 2 * len(PARTS) * c_layers(names), "the add-on has tables this code doesn't merge"
    for n in range(c_layers(names)):
        for hf, gg in PARTS.items():
            w = base.get_tensor(names[f"layers.{n}.self_attn.{hf}.weight"]).to(torch.float32)
            if version:
                k = f"{n}.self_attn.{hf}.lora_"
                w = w + scale * (add[f"{k}B.weight"] @ add[f"{k}A.weight"])
            yield f"blk.{n}.{gg}.weight", w.numpy()


def c_layers(names) -> int:
    return 1 + max(int(k.split(".")[1]) for k in names if k.startswith("layers."))


def swap(version: str | None, path: Path) -> int:
    """Copy the current file and replace only the trained tables. Returns how many bytes changed."""
    from gguf import GGUFReader, quants

    shutil.copy(current_file(), path)
    path.chmod(0o600)
    r = GGUFReader(path, "r+")
    at, changed = {t.name: t for t in r.tensors}, 0
    for name, w in weights(version):
        t = at[name]
        new = quants.quantize(w, t.tensor_type)
        assert new.shape == t.data.shape, (name, new.shape, t.data.shape)
        changed += int((new != t.data).sum())
        t.data[:] = new
    r.data.flush()
    return changed


def build() -> None:
    version, score = best()
    with tempfile.TemporaryDirectory(dir=OUT) as d:
        f = Path(d) / "model.gguf"
        same = swap(None, f)
        print("bytes that differ when the untrained tables are swapped in (should be 0):", same)
        assert same == 0
        print(version, "tuning score", score, "- bytes changed:", swap(version, f))
        (Path(d) / "Modelfile").write_text(f"FROM {f}\n")
        subprocess.run(["ollama", "create", NAME, "-f", str(Path(d) / "Modelfile")], check=True)


def check() -> None:
    """On the tuning questions, never the practice or new ones."""
    from docrag import finetune as F
    from docrag.train_data import passages

    _, score = best()
    _, tune = F.pairs()
    llm.EMBED = NAME
    # the scoring code calls F.embed(model, texts); here Ollama does the embedding
    F.embed = lambda _, texts: llm.embed(texts)
    print("trained model", score, " in Ollama", F.tuning_score(None, tune, passages()))
    llm.EMBED = "qwen3-embedding:0.6b"
    print("untrained model in Ollama", F.tuning_score(None, tune, passages()))


def practice() -> None:
    version, _ = best()
    done = json.loads(fixes.FOUND.read_text())
    label = "labels + fine-tuned"
    assert label not in done, "already scored: the plan allows this once"
    s, qs = fixes.Search(), fixes.practice()
    llm.EMBED = NAME  # the saved vectors are keyed by model, so the current ones aren't touched
    s.find(qs[0]["q"], labels=True)  # embeds the passages and warms up
    s.label._q.clear()
    t = time.perf_counter()
    found = {q["id"]: [c["id"] for c in s.find(q["q"], k=fixes.SHOW, labels=True)] for q in qs}
    ms = 1000 * (time.perf_counter() - t) / len(qs)
    done[label] = {"how": {"labels": True, "model": version}, "ms_per_question": round(ms, 1), "found": found}
    fixes.FOUND.write_text(json.dumps(done) + "\n")
    assert np.isfinite(s.label.vectors).all()
    print(f"{version}: saved, {ms:.0f} ms a question. Next: python -m docrag.fixes score")


if __name__ == "__main__":
    {"build": build, "check": check, "practice": practice}[sys.argv[1]]()
