"""Draw the README's charts and diagram into docs/img/, one light and one dark file each.

Every number comes from results/, corpus/ or src/, and the colours from the chat page. The text becomes outlines, because a
picture on GitHub can't load a font. Any font with a weight axis works; these were drawn with IBM Plex Sans (open licence, npm
package @fontsource-variable/ibm-plex-sans):

    uv run --with fonttools --with brotli python scripts/readme_charts.py ibm-plex-sans-latin-wght-normal.woff2
"""

import json
import re
import sys
from functools import cache
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

from docrag import chunks, corpus, llm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
WIDTH = 640
SMALL, MEDIUM, LARGE = 22, 26, 40  # 22 is still about 11 px on a phone


def result(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text())


def of(text: str) -> tuple[int, int]:
    """'111 of 129' as two numbers."""
    a, b = text.split(" of ")
    return int(a), int(b)


def themes() -> dict[str, dict[str, str]]:
    """The chat page's own colours, plus one grey for marks that are not the main one."""
    css = (ROOT / "src" / "docrag" / "page.html").read_text()
    light, dark = css.split("@media (prefers-color-scheme: dark)", 1)
    out = {}
    for name, part, grey in (("light", light, "#84918f"), ("dark", dark, "#738087")):
        get = {
            k: re.search(rf"--{k}: (#\w+);", part)[1]
            for k in ("text", "muted", "line", "accent", "on", "soft")
        }
        out[name] = get | {"grey": grey}
    return out


class Drawing:
    def __init__(self, font: str, colours: dict[str, str]):
        self.font, self.c, self.parts = font, colours, []

    @cache  # noqa: B019 - a handful of drawings, then the program ends
    def face(self, weight: int):
        f = instantiateVariableFont(TTFont(self.font), {"wght": weight})
        return f.getGlyphSet(), f.getBestCmap(), f["head"].unitsPerEm

    def width(self, s: str, size=SMALL, weight=400) -> float:
        glyphs, cmap, upm = self.face(weight)
        return sum(glyphs[cmap[ord(ch)]].width for ch in s) * size / upm

    def text(self, x, y, s, size=SMALL, weight=400, fill="text", anchor="start"):
        glyphs, cmap, upm = self.face(weight)
        w = self.width(s, size, weight)
        x -= {"start": 0, "middle": w / 2, "end": w}[anchor]
        if x < -0.5 or x + w > WIDTH + 0.5:
            raise ValueError(f"too wide: {s!r} from {x:.0f} to {x + w:.0f}")
        k, pen = size / upm, SVGPathPen(glyphs, ntos=lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
        for ch in s:
            g = glyphs[cmap[ord(ch)]]
            g.draw(TransformPen(pen, (k, 0, 0, -k, x, y)))
            x += g.width * k
        self.parts.append(f'<path fill="{self.c[fill]}" d="{pen.getCommands()}"/>')

    def rect(self, x, y, w, h, fill="none", stroke=None, r=4, sw=2):
        f = self.c.get(fill, fill)
        s = f' stroke="{self.c[stroke]}" stroke-width="{sw}"' if stroke else ""
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{f}"{s}/>'
        )

    def path(self, d, stroke="text", sw=2, fill="none"):
        self.parts.append(
            f'<path d="{d}" fill="{self.c.get(fill, fill)}" stroke="{self.c[stroke]}" stroke-width="{sw}" '
            'stroke-linecap="round" stroke-linejoin="round"/>'
        )

    def arrow(self, x1, y1, x2, y2):
        """Straight down, or down with a step across."""
        mid = (y1 + y2) / 2
        d = f"M{x1} {y1}V{y2}" if x1 == x2 else f"M{x1} {y1}V{mid}H{x2}V{y2}"
        self.path(f"{d}M{x2 - 6} {y2 - 7}L{x2} {y2}L{x2 + 6} {y2 - 7}", "muted")

    def svg(self, height) -> str:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}">'
            + "".join(self.parts)
            + "</svg>\n"
        )


def square(d: Drawing, x, y, s, kind):
    """Each kind has its own shape, so the picture still works without colour."""
    if kind == "good":
        d.rect(x, y, s, s, "accent")
    elif kind == "partial":
        d.rect(x + 1, y + 1, s - 2, s - 2, stroke="grey", r=3)
        d.parts.append(
            f'<path d="M{x + 2} {y + s - 2}V{y + 2}L{x + s - 2} {y + s - 2}Z" fill="{d.c["grey"]}"/>'
        )
    elif kind == "wrong":
        a, b = s * 0.2, s * 0.8
        d.path(f"M{x + a} {y + a}L{x + b} {y + b}M{x + b} {y + a}L{x + a} {y + b}", "text", 2.6)
    elif kind == "silent":
        d.rect(x + 1, y + 1, s - 2, s - 2, stroke="grey", r=3)


def result_180(d: Drawing) -> int:
    a = result("final.json")["answers"]["A"]
    yes, no = a["answerable"], a["no_answer_in_docs"]
    top = [
        ("good", a["correct"]["correct"], "fully correct"),
        ("partial", a["correct"]["partial"], "partly correct"),
        ("wrong", a["correct"]["wrong"], "wrong"),
        ("silent", yes["refused"], "said it had no answer"),
    ]
    bottom = [("good", no["good"], "said so"), ("wrong", a["behaviour"]["invented"], "invented an answer")]
    assert sum(n for _, n, _ in top) == yes["of"] and sum(n for _, n, _ in bottom) == no["of"]
    assert yes["of"] + no["of"] == a["of"] and top[0][1] + bottom[0][1] == a["good"]

    lo, hi = (round(100 * v) for v in a["good_ci"])
    head = f"{a['good']} of {a['of']} good"
    d.text(0, 36, head, LARGE, 650)
    d.text(
        WIDTH, 36, f"{a['good'] / a['of']:.0%} (95% interval {lo} to {hi})", SMALL, fill="muted", anchor="end"
    )
    y, across, step, s = 84, 25, WIDTH / 25, 21.6
    for title, items in (
        (f"{yes['of']} questions the sources can answer", top),
        (f"{no['of']} questions they can't", bottom),
    ):
        d.text(0, y, title, SMALL, 600)
        y += 14
        kinds = [k for k, n, _ in items for _ in range(n)]
        for i, k in enumerate(kinds):
            square(d, 2 + i % across * step, y + i // across * step, s, k)
        y += -(-len(kinds) // across) * step + 26
        for i, (k, n, label) in enumerate(items):
            x = (2, 290)[i % 2]
            square(d, x, y - 18, s, k)
            d.text(x + 32, y, str(n), SMALL, 650)
            d.text(x + 40 + d.width(str(n), SMALL, 650), y, label)
            if i % 2 or i == len(items) - 1:
                y += 32
        y += 22
    d.text(0, y - 6, "Marked by AI models. No person has checked.", SMALL, fill="muted")
    return y + 6


def bars(d: Drawing, title, rows, note=(), most=1.0, gap=66) -> int:
    """rows: label, value, text for the value, main one or not, interval or None. The track shows the full scale."""
    d.text(0, 24, title, SMALL, fill="muted")
    y, full = 64, WIDTH - 2
    for label, value, shown, main, ci in rows:
        d.text(0, y, label, SMALL, 650 if main else 400)
        d.text(WIDTH, y, shown, SMALL, 650, anchor="end")
        d.rect(0, y + 11, full, 18, "line")
        d.rect(0, y + 11, full * value / most, 18, "accent" if main else "grey")
        if ci:
            lo, hi, m = full * ci[0], full * ci[1], y + 20
            d.path(f"M{lo:.1f} {m}H{hi:.1f}M{lo:.1f} {m - 7}V{m + 7}M{hi:.1f} {m - 7}V{m + 7}", "text", 2.4)
        y += gap
    for line in note:
        d.text(0, y, line, SMALL, fill="muted")
        y += 30
    return y - (18 if note else 26)


def compare(d: Drawing) -> int:
    r = result("headline.json")
    twice = r["9b marked twice"]
    assert twice["again"] == r["9b"]["good"]
    names = [
        ("closed", "9B from memory, no search"),
        ("4b", "Search + 4B"),
        ("9b", "Search + 9B (the assistant)"),
        ("agent", "Agent: 9B, its own searches"),
    ]
    rows = [(n, r[k]["good"], str(r[k]["good"]), k == "9b", r[k]["good_ci"]) for k, n in names]
    title = f"Good answers, of {r['9b']['of']}. The thin line is the 95% interval."
    note = (
        "All four were marked together, in a second round.",
        f"In its own first marking the assistant scored {twice['first']}.",
    )
    return bars(d, title, rows, note, most=r["9b"]["of"])


def share(label, text, main=False):
    a, b = of(text)
    return label, a / b, text, main, None


def search_decides(d: Drawing) -> int:
    a = result("final.json")["answers"]["A"]
    rows = [
        share("Right section found", a["good_when_section_found"], True),
        share("Right section not found", a["good_when_not"]),
    ]
    return bars(d, "Good answers, when search had found the right section or not", rows)


def by_source(d: Drawing) -> int:
    s = result("final.json")["answers"]["A"]["by_source"]
    names = {
        "ml-atlas": "ML Atlas",
        "pipeline-series": "Pipeline series",
        "lightgbm": "LightGBM",
        "mlflow": "MLflow",
    }
    rows = sorted((share(names.get(k, k), v, True) for k, v in s.items()), key=lambda r: -r[1])
    return bars(d, "Correct answers, by source", rows)


def finetune(d: Drawing) -> int:
    runs = {}
    for rate in ("2e-05", "0.0001"):
        for kind in ("plain", "hard"):
            runs[rate, kind] = result(f"finetune_lr{rate}-{kind}.json")["passes"]
    first = runs["2e-05", "plain"][0]
    rows = [("Untrained", first["mrr@10"], f"{first['mrr@10']:.3f}", False, None)]
    # the tiny addition rounds an exact half (0.7815) up, as the tables do
    best = {k: max(p["mrr@10"] for p in v) for k, v in runs.items()}
    for (rate, kind), v in best.items():
        label = f"Rate {'2e-5' if rate == '2e-05' else '1e-4'}, {'plain' if kind == 'plain' else 'hard negatives'}"
        rows.append((label, v, f"{v + 1e-9:.3f}", v == max(best.values()), None))
    return bars(d, f"Score (MRR@10, 0 to 1) on {first['n']} tuning questions", rows)


def how_it_works(d: Drawing) -> int:
    passages = sum(len(chunks.fixed(corpus.load(f))) for f in (corpus.SECTIONS, corpus.ATLAS))
    left, mid, right = 162, WIDTH / 2, 478

    def step(y, n, name, when):
        d.rect(0, y, 38, 38, "accent", r=9)
        d.text(19, y + 27, str(n), SMALL, 650, "on", "middle")
        d.text(52, y + 28, name, MEDIUM, 650)
        d.text(WIDTH, y + 27, when, SMALL, fill="muted", anchor="end")

    def box(x, y, w, *lines, main=False, tall=0):
        h = 22 + 30 * max(len(lines), tall)
        first = y + 33 + 15 * max(tall - len(lines), 0)
        d.rect(x - w / 2, y, w, h, "soft" if main else "none", "accent" if main else "grey", r=10)
        for i, line in enumerate(lines):
            d.text(x, first + 30 * i, line, SMALL, 650 if main else 400, anchor="middle")
        return y + h

    step(2, 1, "Prepare the docs", "once")
    y = box(mid, 58, 420, "The docs, the series and ML Atlas")
    d.arrow(mid, y + 4, mid, y + 34)
    y = box(mid, y + 38, 420, f"{passages:,} short passages", main=True)
    d.arrow(mid, y + 4, mid, y + 34)
    y = box(mid, y + 38, 420, llm.EMBED, "turns each into numbers")

    step(y + 40, 2, "Search", "every question")
    y = box(mid, y + 96, 420, "Your question")
    for x in (left, right):
        d.arrow(mid, y + 4, x, y + 40)
    low = box(left, y + 44, 290, "Keyword search", tall=2)
    box(right, y + 44, 290, "Meaning search", llm.EMBED)
    for x in (left, right):
        d.arrow(x, low + 4, mid, low + 40)
    y = box(mid, low + 44, 420, "The best five passages", main=True)

    step(y + 40, 3, "Answer", "every question")
    y = box(mid, y + 96, 420, "Your question, the five passages", "and the rules: use only these")
    d.arrow(mid, y + 4, mid, y + 34)
    y = box(mid, y + 38, 420, "qwen3.5:9b writes the answer")
    d.arrow(mid, y + 4, mid, y + 34)
    top = y + 38
    y = box(mid, top, 420, "An answer with its sources", main=True)
    return y + 2


def main(font: str):
    OUT.mkdir(parents=True, exist_ok=True)
    pictures = {
        "result-180": result_180,
        "compare": compare,
        "how-it-works": how_it_works,
        "search-decides": search_decides,
        "by-source": by_source,
        "finetune": finetune,
    }
    for theme, colours in themes().items():
        for name, draw in pictures.items():
            d = Drawing(font, colours)
            height = round(draw(d))
            (OUT / f"{name}-{theme}.svg").write_text(d.svg(height))
            print(f"docs/img/{name}-{theme}.svg", height)


if __name__ == "__main__":
    main(sys.argv[1])
