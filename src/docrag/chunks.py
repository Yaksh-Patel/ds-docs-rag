"""Cut sections into chunks. Two ways, so the difference can be measured.

- "sections": stay inside one section, split long ones at paragraph breaks, and put the headings on top.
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
            chunks.append({"id": f"{page}::f{n}", "sections": keep or [part[0][1]], "url": part[0][2],
                           "head": page, "text": "".join(w for w, _, _ in part).strip()})  # fmt: skip
    return chunks
