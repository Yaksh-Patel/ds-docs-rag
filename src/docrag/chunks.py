"""Cut sections into chunks. Three ways, so the difference can be measured.

- "sections": stay inside one section, split long ones at paragraph breaks, and put the headings on top.
- "packed": the same, but neighbouring small sections of a page share a chunk until it is full.
- "fixed": run each page together and cut every N words, ignoring structure. The usual first attempt.
"""

from __future__ import annotations

import re
from itertools import groupby

WORDS = 220
OVERLAP = 40


def _blocks(text: str, limit: int) -> list[str]:
    """Paragraphs, with any single paragraph over the limit cut by lines, then by words."""
    out = []
    for para in re.split(r"\n\s*\n", text):
        if len(para.split()) <= limit:
            out.append(para)
            continue
        cur: list[str] = []
        for line in para.split("\n"):
            words = line.split()
            pieces = [line] if len(words) <= limit else [
                " ".join(words[i : i + limit]) for i in range(0, len(words), limit)
            ]  # fmt: skip
            for piece in pieces:
                if cur and len(" ".join(cur + [piece]).split()) > limit:
                    out.append("\n".join(cur))
                    cur = []
                cur.append(piece)
        out.append("\n".join(cur))
    return [b for b in out if b.strip()]


def by_section(sections: list[dict], words=WORDS, headings=True) -> list[dict]:
    chunks = []
    for s in sections:
        head = f"{s['source']} > " + " > ".join(s["path"])
        parts, cur = [], []
        for b in _blocks(s["text"], words):
            if cur and len(" ".join(cur + [b]).split()) > words:
                parts.append("\n\n".join(cur))
                cur = []
            cur.append(b)
        parts.append("\n\n".join(cur))
        for i, body in enumerate(parts):
            text = f"{head}\n\n{body}" if headings else body
            chunks.append(
                {"id": f"{s['id']}::{i}", "sections": [s["id"]], "url": s["url"], "head": head, "text": text}
            )
    return chunks


def fixed(sections: list[dict], words=WORDS, overlap=OVERLAP) -> list[dict]:
    chunks = []
    titles = {s["id"]: s["path"][-1] for s in sections}
    for page, group in groupby(sections, key=lambda s: s["id"].split("#")[0]):
        stream = [
            (w, s["id"], s["url"])
            for s in group
            for w in re.findall(r"\S+\s*", s["path"][-1] + "\n" + s["text"] + "\n")
        ]
        for n, i in enumerate(range(0, max(1, len(stream) - overlap), words - overlap)):
            part = stream[i : i + words]
            count: dict[str, int] = {}
            for _, sid, _ in part:
                count[sid] = count.get(sid, 0) + 1
            # a chunk counts for a section only if it holds a fair piece of it
            keep = [
                sid for sid, c in count.items() if c >= 30 or c >= 0.5 * sum(1 for x in stream if x[1] == sid)
            ]
            best = max(count, key=count.get)  # link to the section that fills most of the chunk
            chunks.append({"id": f"{page}::f{n}", "sections": keep or [part[0][1]], "url": next(u for _, sid, u in part if sid == best),
                           "head": page, "title": titles[best], "text": "".join(w for w, _, _ in part).strip()})  # fmt: skip
    return chunks


def packed(sections: list[dict], words=WORDS) -> list[dict]:
    """Section pieces in page order, packed until the next one would not fit. Each keeps its own heading line."""
    chunks = []
    for page, group in groupby(sections, key=lambda s: s["id"].split("#")[0]):
        cur: list[dict] = []
        size = n = 0

        def flush(page=page):
            nonlocal cur, size, n
            if cur:
                title = f"{cur[0]['source']} > {cur[0]['path'][0]}"
                body = "\n\n".join(" > ".join(p["path"][1:] or p["path"]) + "\n" + p["body"] for p in cur)
                chunks.append({
                    "id": f"{page}::p{n}", "sections": list(dict.fromkeys(p["id"] for p in cur)),
                    "url": cur[0]["url"], "head": f"{title} > {' / '.join(dict.fromkeys(p['path'][-1] for p in cur))}",
                    "text": f"{title}\n\n{body}",
                })  # fmt: skip
                n += 1
            cur, size = [], 0

        for s in group:
            for c in by_section([s], words, headings=False):
                w = len(c["text"].split())
                if cur and size + w > words:
                    flush()
                cur.append({**s, "body": c["text"]})
                size += w
        flush()
    return chunks
