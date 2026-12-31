# Update the docs or add a source

[Back to the README](../README.md)

All the text the assistant can search is in two files that come with the repo: [`corpus/sections.jsonl`](../corpus/sections.jsonl) for the docs and
[`corpus/atlas.jsonl`](../corpus/atlas.jsonl) for ML Atlas. They are saved copies, so changes on the original websites don't show up until you
rebuild them. Nothing is trained: rebuilding only reads the text again.

If you don't have uv but `.venv` exists, use `.venv/bin/python` in place of `uv run python`.

## Refresh the saved copy

```sh
rm -rf raw                          # clear any old download
sh scripts/fetch_docs.sh            # download the docs and ML Atlas into raw/
uv run python -m docrag.corpus raw  # rebuild both files in corpus/
git diff --stat corpus              # see whether anything changed, in either file
uv run python -m docrag.web         # restart the chat page
```

If the text changed, the next question rebuilds the search index, which takes a few minutes. The docs and ML Atlas are indexed separately, so
only the one that changed is rebuilt.

This downloads the same scikit-learn, LightGBM and MLflow versions each time, so only the pipeline series and ML Atlas can change. Those two
are read from their GitHub repos, not the live sites, so push any edits there first. For newer versions, first
edit the version numbers in `scripts/fetch_docs.sh`, `src/docrag/corpus.py` (they set the links) and `src/docrag/page.html` (the text at the top).
Newer versions are not tested, and a reorganised docs site may need a change to its reader.

## Add a source

Each source has a small reader in `src/docrag/corpus.py` that gives back one section at a time. For a folder of Markdown files:

1. Put the files in `raw/notes/`. If they come from a website or repo, add the download to `scripts/fetch_docs.sh`, because the refresh above
   clears `raw/`.
2. Add a reader above `build()`. Each section needs a source name, page name, list of headings, link and text:

   ```python
   def from_notes(raw: Path):
       for f in sorted((raw / "notes").glob("*.md")):
           for path, anchor, body in split_md(f.read_text()):
               url = f"https://example.com/notes/{f.stem}"  # the page a citation should open
               yield "notes", f.stem, [f.stem, *path], url, clean_mdx(body)
   ```

3. Add `from_notes` to the list of readers in `build()`.
4. Run the last three commands above, starting with `docrag.corpus`. The new source should appear in the printed list.
5. Ask something only the new source can answer, and check that it is cited.

HTML pages and other formats need their own reader. Sections under 12 words are skipped. Before you publish the rebuilt file, check that
the source's licence allows it.

## After a change

The main results describe all five sources as they were on 2026-12-31. One sentence in ML Atlas's attention topic was corrected later that day. After any real change, [rerun the tests](testing.md#rerun-the-tests), and add questions about
the new text. The questions refer to section ids, so check those too if a page was renamed or removed. To go back to the original text, run
`git checkout corpus`.
