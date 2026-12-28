"""Do the section links work? Fetch a sample of pages and look for each section's anchor."""

import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import httpx

from docrag.corpus import load

per_source = int(sys.argv[1]) if len(sys.argv) > 1 else 12
random.seed(0)
rows, pages = load(), {}
for r in rows:
    url, _, anchor = r["url"].partition("#")
    pages.setdefault((r["source"], url), []).append(anchor)
picked = []
for s in dict.fromkeys(k[0] for k in pages):
    mine = [k for k in pages if k[0] == s]
    picked += random.sample(mine, min(per_source, len(mine)))


def check(key):
    r = httpx.get(key[1], follow_redirects=True, timeout=30)
    ids = set(re.findall(r'\bid="?([^"\s>]+)', r.text))
    return key, r.status_code, [a for a in pages[key] if a and a not in ids], len(pages[key])


with ThreadPoolExecutor(8) as ex:
    out = list(ex.map(check, picked))
for (s, url), code, missing, n in out:
    if code != 200 or missing:
        print(code, s, url, f"{len(missing)}/{n} missing", missing[:4])
print(sum(o[3] for o in out), "anchors checked,", sum(len(o[2]) for o in out), "missing")
