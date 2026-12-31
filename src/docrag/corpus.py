"""Turn four sets of docs into one file of sections, corpus/sections.jsonl, and ML Atlas into corpus/atlas.jsonl.

A section is the text under one heading, with a stable id and a link to the live page.
Sections are what questions are marked against, so they don't change when chunking does.

python -m docrag.corpus RAW_DIR     # RAW_DIR holds skl/, lgb/, mlf/, posts/ and atlas/ (see scripts/fetch_docs.sh)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SECTIONS = ROOT / "corpus" / "sections.jsonl"
ATLAS = ROOT / "corpus" / "atlas.jsonl"  # searched with the docs unless settings.ATLAS is off
SKL, LGB, MLF = "1.10.0", "4.7.0", "3.19.0"
MIN_WORDS = 12

RST_RULE = re.compile(r"^([=\-~^\"'`#*+.:_])\1{2,}\s*$")
DROP_DIRECTIVES = {
    "figure", "image", "currentmodule", "autosummary", "contents", "toctree", "role", "raw", "plot",
    "doxygenfile", "centered", "include", "sectionauthor", "module",
}  # fmt: skip


def slug(text: str) -> str:
    return re.sub(r"^[-0-9]+", "", re.sub(r"[^a-z0-9]+", "-", text.lower())).strip("-")


def github_slug(text: str) -> str:
    return re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")


def kramdown_id(text: str) -> str:
    return re.sub(r"[^a-z0-9 \-]", "", text.lower()).replace(" ", "-")


# ---------- reStructuredText (scikit-learn, LightGBM) ----------


def clean_rst(text: str) -> str:
    out, skip = [], None
    for line in text.split("\n"):
        indent = len(line) - len(line.lstrip())
        if skip is not None:
            if not line.strip() or indent > skip:
                continue
            skip = None
        m = re.match(r"^(\s*)\.\. (?:([\w-]+)::\s*(.*)|_.*:.*|\|.*|\[(\w+)\]\s*(.*))$", line)
        if m:
            name, rest = m[2], m[3]
            if name in DROP_DIRECTIVES:
                skip = len(m[1])
            elif name == "math":
                out.append(m[1] + rest)
            elif name:  # note, warning, dropdown, rubric, code-block: keep what's inside
                label = (
                    ""
                    if name in {"code-block", "code", "rubric", "dropdown", "topic"}
                    else name.title() + ": "
                )
                out.append(m[1] + label + ("" if name.startswith("code") else rest))
            elif m[5]:
                out.append(m[5])
            continue
        if re.match(r"^\s*\.\.( |$)", line):  # a comment
            skip = indent
            continue
        if re.match(r"^\s+:(\w|-)+:(\s.*)?$", line):  # a directive option
            continue
        out.append(line)
    text = "\n".join(out)
    text = re.sub(r":raw-html:`[^`]*`", "", text)
    text = re.sub(r":[\w:]+:`~?([^`<]+?)\s*<[^`>]*>`", r"\1", text)
    text = re.sub(r":(?:class|func|meth|mod|attr|obj):`~([^`]+)`", lambda m: m[1].split(".")[-1], text)
    text = re.sub(r":[\w:]+:`([^`]*)`", r"\1", text)
    text = re.sub(r"`([^`<]+?)\s*<[^`>]*>`__?", r"\1", text)
    text = re.sub(r"\[([\w.]+)\]_", "", text)
    text = text.replace("``", "`").replace("\\ ", "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_rst(raw: str):
    """Yield (heading path, body). Heading levels are the order in which rule characters first appear."""
    lines, styles, path, body = raw.split("\n"), [], [], []
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        over = RST_RULE.match(line) and i + 2 < len(lines) and RST_RULE.match(lines[i + 2]) and nxt.strip()
        under = (
            line.strip() and not line.startswith((" ", "..")) and not RST_RULE.match(line)
            and RST_RULE.match(nxt) and len(nxt.strip()) >= len(line.strip()) - 2
        )  # fmt: skip
        if over or under:
            yield list(path), "\n".join(body)
            style = ("o" if over else "u") + (line if over else nxt)[0]
            title = (nxt if over else line).strip()
            if style not in styles:
                styles.append(style)
            level = styles.index(style)
            path, body = path[:level] + [clean_rst(title)], []
            i += 3 if over else 2
            continue
        body.append(line)
        i += 1
    yield list(path), "\n".join(body)


def from_sklearn(raw: Path):
    base = raw / "skl/doc"
    pages = sorted((base / "modules").glob("*.rst")) + [
        base / f"{p}.rst"
        for p in ("common_pitfalls", "model_persistence", "faq", "metadata_routing", "callbacks")
    ]
    for f in pages:
        if not f.exists():
            continue
        page = str(f.relative_to(base).with_suffix(""))
        for path, body in split_rst(f.read_text()):
            if path:
                url = f"https://scikit-learn.org/1.10/{page}.html#{slug(path[-1])}"
                yield "scikit-learn", page, path, url, clean_rst(body)


def from_lightgbm(raw: Path):
    names = "Parameters Parameters-Tuning Features FAQ Advanced-Topics Quick-Start Python-Intro Parallel-Learning-Guide"
    for name in names.split():
        for path, body in split_rst((raw / f"lgb/docs/{name}.rst").read_text()):
            if not path:
                continue
            url = f"https://lightgbm.readthedocs.io/en/v{LGB}/{name}.html#"
            # the long parameter lists: one section per parameter, which is how the page links them
            parts = re.split(r"(?m)^(?=-  ``\w+`` :raw-html:)", body)
            if len(parts) > 1:
                for p in parts[1:]:
                    param = re.match(r"-  ``(\w+)``", p)[1]
                    yield "lightgbm", name, [*path, param], url + param, clean_rst(p)
                body = parts[0]
            yield "lightgbm", name, path, url + slug(path[-1]), clean_rst(body)


# ---------- Markdown and MDX (MLflow, my posts) ----------


def split_md(raw: str):
    path, body, fence = [], [], None
    for line in raw.split("\n"):
        f = re.match(r"^\s*(`{3,}|~{3,})", line)
        if f:
            fence = None if fence and line.strip().startswith(fence) else (fence or f[1])
        h = None if fence or f else re.match(r"^(#{1,5})\s+(.*?)\s*(?:\{#([\w-]+)\})?\s*#*$", line)
        if h:
            yield [t for _, t, _ in path], (path[-1][2] if path else None), "\n".join(body)
            level = len(h[1])
            path = [p for p in path if p[0] < level] + [
                (level, re.sub(r"[`*]", "", h[2]).rstrip("\\ "), h[3])
            ]
            body = []
        else:
            body.append(line)
    yield [t for _, t, _ in path], (path[-1][2] if path else None), "\n".join(body)


def clean_mdx(text: str) -> str:
    text = re.sub(r"(?m)^(import|export) .*$", "", text)
    text = re.sub(r"\{/\*.*?\*/\}|<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r'<APILink fn="([^"]+)"[^>]*/>', r"`\1`", text)
    text = re.sub(r'<APILink fn="[^"]+"[^>]*>(.*?)</APILink>', r"\1", text, flags=re.DOTALL)
    text = re.sub(r'<TabItem[^>]*label="([^"]+)"[^>]*>', r"\1:", text)
    code = re.split(r"(```.*?```)", text, flags=re.DOTALL)
    for i in range(0, len(code), 2):  # tags only outside code
        code[i] = re.sub(r"</?[A-Za-z][^>]*>", " ", code[i])
        code[i] = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", code[i])
        code[i] = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", code[i])
        code[i] = re.sub(r"(?m)^:::\s*(\w*)", r"\1", code[i])
        code[i] = re.sub(r"[ \t]+", " ", code[i])
    return re.sub(r"\n\s*\n(\s*\n)+", "\n\n", "".join(code)).strip()


def from_mlflow(raw: Path):
    base = raw / "mlf/docs/docs"
    for f in sorted([*(base / "classic-ml").rglob("*.mdx"), *(base / "self-hosting").rglob("*.mdx")]):
        text = f.read_text()
        front = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
        title = re.search(r"(?m)^title:\s*[\"']?(.*?)[\"']?\s*$", front[1]) if front else None
        page = str(f.relative_to(base).with_suffix("")).removesuffix("/index").replace("classic-ml", "ml", 1)
        url = f"https://mlflow.org/docs/{MLF}/{page}/"
        for path, anchor, body in split_md(text[front.end() :] if front else text):
            path = path or [title[1] if title else page.split("/")[-1]]
            heading = clean_mdx(path[-1]).rstrip("\\ ")
            path = [*path[:-1], heading]
            tail = (
                f"#{anchor or github_slug(heading)}" if len(path) > 1 else ""
            )  # the page title has no anchor
            yield "mlflow", page, path, url + tail, clean_mdx(body)


def from_posts(raw: Path):
    for f in sorted((raw / "posts").glob("*ds-pipeline-*.md")):
        _, front, text = f.read_text().split("---\n", 2)
        title = re.search(r'(?m)^title:\s*"?(.*?)"?\s*$', front)[1]
        y, m, d, name = re.match(r"(\d+)-(\d+)-(\d+)-(.*)", f.stem).groups()
        url = f"https://yaksh-patel.github.io/blog/{y}/{m}/{d}/{name}/"
        for path, anchor, body in split_md(text):
            body = re.sub(r"\{%.*?%\}|\{\{.*?\}\}|(?m:^\{:.*\}$)", "", body, flags=re.DOTALL)
            tail = f"#{anchor or kramdown_id(path[-1])}" if path else ""
            yield "pipeline-series", name, [title, *path], url + tail, clean_mdx(body)


def build(raw: Path, readers=(from_posts, from_sklearn, from_lightgbm, from_mlflow)) -> list[dict]:
    rows, seen = [], {}
    for make in readers:
        for source, page, path, url, text, *anchor in make(raw):
            if len(text.split()) < MIN_WORDS:
                continue
            base = f"{source}/{page}#{anchor[0] if anchor else url.partition('#')[2] or 'top'}"
            seen[base] = seen.get(base, 0) + 1
            sid = base if seen[base] == 1 else f"{base}~{seen[base]}"
            rows.append({"id": sid, "source": source, "path": path, "url": url, "text": text})
    return rows


def load(path: Path = SECTIONS) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def main(raw: Path):
    from docrag.atlas import from_atlas

    for path, rows in ((SECTIONS, build(raw)), (ATLAS, build(raw, [from_atlas]))):
        if not rows:
            print(f"nothing found in {raw} for {path.name}, so it stays as it is")
            continue
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        for s in dict.fromkeys(r["source"] for r in rows):
            mine = [r for r in rows if r["source"] == s]
            print(f"{s:16} {len(mine):5} sections {sum(len(r['text'].split()) for r in mine):8,} words")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
