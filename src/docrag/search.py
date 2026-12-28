"""Search: keywords (BM25), meaning (embeddings), the two combined, and an optional reranker."""

from __future__ import annotations

import hashlib
import json
from functools import cached_property

import bm25s
import numpy as np
import Stemmer

from docrag import chunks as C
from docrag import corpus, llm
from docrag.settings import CHUNKS

INDEX = corpus.ROOT / "index"
# Qwen3-Embedding wants the query, not the documents, to carry an instruction
TASK = "Instruct: Given a question about data science tools, find the documentation that answers it\nQuery: "
RRF_K = 60
RERANKERS = {"minilm": "cross-encoder/ms-marco-MiniLM-L6-v2", "bge": "BAAI/bge-reranker-base"}


class Index:
    def __init__(self, chunks: list[dict], name: str, parts: list[Index] | None = None):
        self.chunks, self.name, self.parts = chunks, name, parts
        self._stem = Stemmer.Stemmer("english")
        self._q: dict[str, np.ndarray] = {}
        self._ce: dict[str, object] = {}

    def _tokens(self, texts):
        return bm25s.tokenize(texts, stopwords="en", stemmer=self._stem, show_progress=False)

    @cached_property
    def bm25(self):
        b = bm25s.BM25()
        b.index(self._tokens([c["text"] for c in self.chunks]), show_progress=False)
        return b

    @cached_property
    def vectors(self) -> np.ndarray:
        """Embeddings, cached on disk under a hash of the text and the model, so a change rebuilds them."""
        if self.parts:  # collections searched together share the vectors each already has
            return np.vstack([p.vectors for p in self.parts])
        key = hashlib.sha256(json.dumps([llm.EMBED, [c["text"] for c in self.chunks]]).encode()).hexdigest()[
            :12
        ]
        path = INDEX / f"{self.name}-{key}.npy"
        if path.exists():
            return np.load(path)
        v = llm.embed([c["text"] for c in self.chunks])
        INDEX.mkdir(exist_ok=True)
        np.save(path, v)
        return v

    def query_vector(self, q: str) -> np.ndarray:
        if q not in self._q:
            self._q[q] = llm.embed([TASK + q])[0]
        return self._q[q]

    def keyword(self, q: str, k: int) -> list[int]:
        toks = self._tokens([q])
        ids, scores = self.bm25.retrieve(toks, k=k, show_progress=False)
        return [int(i) for i, s in zip(ids[0], scores[0], strict=True) if s > 0]

    def vector(self, q: str, k: int) -> list[int]:
        # brute force: a few thousand vectors take well under a millisecond, so no vector database
        return [int(i) for i in np.argsort(-(self.vectors @ self.query_vector(q)))[:k]]

    def hybrid(self, q: str, k: int, depth=50) -> list[int]:
        return self.fuse([q], [q], k, depth)

    def fuse(self, keyword_qs: list[str], vector_qs: list[str], k: int, depth=50) -> list[int]:
        """Reciprocal rank fusion: add 1 / (60 + rank) from each list. Uses ranks, so the scales never clash."""
        score: dict[int, float] = {}
        lists = [self.keyword(q, depth) for q in keyword_qs] + [self.vector(q, depth) for q in vector_qs]
        for ranked in lists:
            for rank, i in enumerate(ranked):
                score[i] = score.get(i, 0) + 1 / (RRF_K + rank + 1)
        return sorted(score, key=score.get, reverse=True)[:k]

    def rerank(self, q: str, ids: list[int], k: int, model="minilm") -> list[int]:
        if model not in self._ce:
            from sentence_transformers import CrossEncoder

            self._ce[model] = CrossEncoder(RERANKERS[model], max_length=512)
        s = self._ce[model].predict([(q, self.chunks[i]["text"]) for i in ids], show_progress_bar=False)
        return [ids[i] for i in np.argsort(-np.asarray(s))][:k]

    def search(self, q: str, k=5, method="hybrid", reranker=None, pool=30) -> list[dict]:
        ids = getattr(self, method)(q, pool if reranker else k)
        if reranker:
            ids = self.rerank(q, ids, k, reranker)
        return [self.chunks[i] for i in ids]


def build(kind=CHUNKS, words=C.WORDS, headings=True, atlas=False) -> Index:
    """atlas: search ML Atlas as well as the docs."""
    if atlas:
        two = [build(kind, words, headings), _one(corpus.load(corpus.ATLAS), kind, words, headings, "atlas-")]
        return Index(two[0].chunks + two[1].chunks, "docs+atlas", two)
    return _one(corpus.load(), kind, words, headings)


def _one(secs: list[dict], kind: str, words: int, headings: bool, pre="") -> Index:
    if kind == "fixed":
        return Index(C.fixed(secs, words), f"{pre}fixed-{words}")
    if kind == "packed":
        return Index(C.packed(secs, words), f"{pre}packed-{words}")
    return Index(C.by_section(secs, words, headings), f"{pre}sections-{words}{'' if headings else '-nohead'}")
