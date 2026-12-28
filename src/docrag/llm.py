"""A thin client for a local Ollama server: chat and embeddings. Nothing leaves the machine."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator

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


def stream(messages, model=ANSWER, max_tokens=500, ctx=8192, seed=7) -> Iterator[str]:
    """The same call as chat, giving the words as they are written. Closing the generator stops the model."""
    body = {
        "model": model, "messages": messages, "stream": True, "think": False, "keep_alive": "10m",
        "options": {"temperature": 0, "seed": seed, "num_ctx": ctx, "num_predict": max_tokens},
    }  # fmt: skip
    with _client.stream("POST", "/api/chat", json=body) as r:
        if r.is_error:
            r.read()
        r.raise_for_status()
        for line in r.iter_lines():
            d = json.loads(line)
            if "error" in d:
                raise RuntimeError(d["error"])
            if text := d.get("message", {}).get("content"):
                yield text


def installed() -> list[str] | None:
    """The models Ollama has, or None if Ollama isn't running."""
    try:
        r = _client.get("/api/tags", timeout=3)
        r.raise_for_status()
        return [m["name"] for m in r.json()["models"]]
    except httpx.HTTPError:
        return None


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
