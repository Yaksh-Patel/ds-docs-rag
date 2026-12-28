"""Read ML Atlas (topic pages written as HTML) into sections, one per card, like the other sources in corpus.py.

Kept: headings, text, tables, formulas (as LaTeX), code, questions and answers. Dropped: drawings, buttons, links to related topics.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

URL = "https://yaksh-patel.github.io/ml-guide/#"
VOID = {"br", "img", "input", "hr", "meta", "link", "source", "wbr", "col"}
DROP_TAGS = {"svg", "script", "style", "button", "canvas", "select"}
DROP_CLASSES = {"related", "code-output", "runner-btns", "code-runner-header", "fl-edges"}
BLOCKS = {
    "div",
    "p",
    "ul",
    "ol",
    "table",
    "details",
    "summary",
    "section",
    "h2",
    "h3",
    "h4",
    "figure",
    "figcaption",
}


class Node:
    def __init__(self, tag: str, attrs: dict):
        self.tag, self.attrs, self.kids = tag, attrs, []
        self.classes = set((attrs.get("class") or "").split())


class Tree(HTMLParser):
    def __init__(self, html: str):
        super().__init__()
        self.root = Node("root", {})
        self.open = [self.root]
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        n = Node(tag, dict(attrs))
        self.open[-1].kids.append(n)
        if tag not in VOID:
            self.open.append(n)

    def handle_startendtag(self, tag, attrs):
        self.open[-1].kids.append(Node(tag, dict(attrs)))

    def handle_endtag(self, tag):
        for i in range(len(self.open) - 1, 0, -1):
            if self.open[i].tag == tag:
                del self.open[i:]
                return

    def handle_data(self, data):
        self.open[-1].kids.append(data)


def dropped(n: Node) -> bool:
    return n.tag in DROP_TAGS or bool(n.classes & DROP_CLASSES) or n.attrs.get("aria-hidden") == "true"


def raw(n) -> str:
    return n if isinstance(n, str) else "".join(raw(k) for k in n.kids)


def text(n) -> str:
    if isinstance(n, str):
        return re.sub(r"\s+", " ", n)
    if dropped(n):
        return ""
    if n.tag in ("pre", "textarea"):
        return f"\n\n{raw(n).strip()}\n\n"
    if n.tag == "br":
        return "\n"
    if n.tag == "tr":
        cells = [" ".join(text(k).split()) for k in n.kids if isinstance(k, Node) and k.tag in ("td", "th")]
        return "\n" + " | ".join(cells) + "\n"
    inner = "".join(text(k) for k in n.kids)
    if n.tag == "li":
        return f"\n- {inner.strip()}"
    return f"\n\n{inner.strip()}\n\n" if n.tag in BLOCKS else inner


def clean(s: str) -> str:
    s = re.sub(r"[ \t]+\n", "\n", s.replace("\xa0", " "))
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def find(n: Node, cls: str) -> Node | None:
    for k in n.kids:
        if isinstance(k, Node):
            if cls in k.classes:
                return k
            if got := find(k, cls):
                return got
    return None


def split_topic(html: str) -> tuple[str, str, list[tuple[str, str]]]:
    """Topic id, title, and (heading, text) pairs: the intro first, then one per card or figure."""
    top = next(k for k in Tree(html).root.kids if isinstance(k, Node) and k.tag == "section")
    title = " ".join(text(find(top, "sec-title")).split())
    parts, loose = [], []
    part = title

    def flush():
        if body := clean("".join(loose)):
            parts.append((part, body))
        loose.clear()

    for k in top.kids:
        if isinstance(k, Node) and "sec-title" in k.classes:
            continue
        if isinstance(k, Node) and "card-title" in k.classes:  # a heading for the cards after it
            flush()
            part = " ".join(text(k).split())
        elif isinstance(k, Node) and "card" in k.classes:
            flush()
            head = next((x for x in k.kids if isinstance(x, Node) and "card-title" in x.classes), None)
            name = " ".join(text(head).split()) if head else part
            parts.append((name, clean("".join(text(x) for x in k.kids if x is not head))))
        else:
            loose.append(text(k))
    flush()
    return top.attrs["id"].removeprefix("sec-"), title, parts


def from_atlas(raw_dir: Path):
    from docrag.corpus import slug

    for f in sorted((raw_dir / "atlas" / "topics").glob("*.html")):
        if f.stem.endswith("-home"):  # tiles that link to the topics, nothing to answer from
            continue
        topic, title, parts = split_topic(f.read_text())
        for i, (name, body) in enumerate(parts):
            # the site has no link to a single card, so the link opens the topic and the id says which card
            path = [title] if name == title else [title, name]
            yield "ml-atlas", topic, path, URL + topic, body, slug(name) if i else "top"
