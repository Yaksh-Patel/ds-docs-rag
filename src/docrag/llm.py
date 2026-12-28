"""A thin client for a local Ollama server: chat and embeddings. Nothing leaves the machine."""

from __future__ import annotations

import os

import httpx
import numpy as np

HOST = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
ANSWER, SMALL, JUDGE = "qwen3.5:9b", "qwen3.5:4b", "gemma4:e4b"
EMBED = "qwen3-embedding:0.6b"
_client = httpx.Client(base_url=HOST, timeout=600)


def chat(
    messages, model=ANSWER, schema=None, tools=None, max_tokens=500, ctx=8192, think=False, seed=7
) -> dict:
    """One call. Returns the message plus token counts and seconds, as Ollama measured them."""
    body = {
        "model": model, "messages": messages, "stream": False, "think": think, "keep_alive": "10m",
        "options": {"temperature": 0, "seed": seed, "num_ctx": ctx, "num_predict": max_tokens},
    }  # fmt: skip
    if schema:
        body["format"] = schema
    if tools:
        body["tools"] = tools
    r = _client.post("/api/chat", json=body)
    r.raise_for_status()
    d = r.json()
    return {
        "text": d["message"].get("content", "").strip(),
        "tool_calls": d["message"].get("tool_calls") or [],
        "message": d["message"],
        "stopped": d.get("done_reason"),
        "tokens_in": d.get("prompt_eval_count", 0),
        "tokens_out": d.get("eval_count", 0),
        "s_load": d.get("load_duration", 0) / 1e9,
        "s_prompt": d.get("prompt_eval_duration", 0) / 1e9,
        "s_answer": d.get("eval_duration", 0) / 1e9,
    }


def embed(texts: list[str], batch=32) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        r = _client.post(
            "/api/embed", json={"model": EMBED, "input": texts[i : i + batch], "keep_alive": "10m"}
        )
        r.raise_for_status()
        out += r.json()["embeddings"]
    v = np.asarray(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)
