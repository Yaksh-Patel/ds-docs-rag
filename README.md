# ds-docs-rag

An assistant that answers data science questions from real documentation, cites its sources and says so when the docs don't have the
answer. It runs on a laptop with open models, at no cost, in the [browser or the terminal](#run-it-on-your-computer). The point of the project is the measuring: 180 new test questions, used once,
after a first test on 83, an answer key completed by pooling, and a check on the judge itself.

**Docs:** the scikit-learn 1.10, LightGBM 4.7 and MLflow 3.19 documentation, my
[13-part data science pipeline series](https://yaksh-patel.github.io/blog/pipeline-sheet/), and [ML Atlas](https://yaksh-patel.github.io/ml-guide/), my guide
to the ideas behind machine learning. 3,118 sections, about 590,000 words.

## Results

**On 180 new questions, 139 answers were good (77%, 95% interval 71 to 83).** 150 of the questions can be answered from the sources and 30 can't. "Good" means a
fully correct answer, or saying that the sources don't have one when they don't.

To compare it with other set-ups, all four were marked together in a second blind round. The assistant scored 136 in that round, because three close calls went the other way.

| System, marked together | Good, of 180 | 95% interval | Correct, of the 150 | Handled, of the 30 without an answer | Median time |
|---|---|---|---|---|---|
| Qwen 3.5 9B from memory, no search | 23 (13%) | 8 to 18 | 22 | 1 | 4.1 s |
| Search + Qwen 3.5 4B | 123 (68%) | 62 to 75 | 96 | 27 | 5.5 s |
| **Search + Qwen 3.5 9B (the assistant)** | **136 (76%)** | 69 to 82 | 110 | 26 | 9.6 s |
| Agent (9B, decides its own searches) | 116 (64%) | 58 to 71 | 103 | 13 | 10.2 s |

- **Search decides most answers.** The right section was among the five passages for 129 of the 150 questions. The answer was good on 111 of those 129, and on 1 of
  the other 21 (first marking).
- **The 9B model beats the 4B by 7 points** (interval 1 to 13) and takes about 4 seconds longer.
- **The agent is 11 points behind one plain search** (interval 3 to 18). It invented an answer more often when the sources had none, and searched only once on 171 of the 180
  questions. It gets four passages a search, not five.
- **From memory, look at the 150.** Without the sources, the model can't know what they leave out, so its 1 of 30 is expected.
- **By source,** first marking, correct answers: ML Atlas 35 of 40, LightGBM 14 of 18, pipeline series 15 of 20, scikit-learn 27 of 40, MLflow 21 of 32.
- **No person has checked the questions or the marks.** Claude models wrote the questions, checked them and marked the answers, without seeing which system wrote each one.

**Don't compare these scores with the first test below.** Its questions and its sources were both different.

Files: [the assistant](results/final.json), [the comparison](results/headline.json), [plan and rules](evalset/FINETUNE_PLAN.md), [questions](evalset/questions_new.jsonl).

### Trying to improve the search

Two more attempts, with ML Atlas included. Both had to pass 134 practice questions (the earlier ones that have an answer) before the 180 new ones.

| Search | Right section in the top five, of 134 practice questions | Of the 150 new questions |
|---|---|---|
| Current search | 111 | 129 |
| Tool, page and section names added to each passage | 116 | 131 |
| Those names and a fine-tuned search model | 113 | not run: it needed 121 to get here |

- **Adding names was not clearly better:** +1.3 points on the new questions, interval -3.3 to +6.0. Good answers went from 139 to 135. The rule, set beforehand, needed an
  interval above zero, so the search stays as it was.
- **The fine-tuning worked, but didn't help here.** By meaning alone, the trained model put the right section first for 85 of the 134 questions, up from 69. In the top five, mixed with the
  keyword results, that gain disappeared.
- **It took about 11 hours on the laptop:** about 1.5 to write the training questions with the 9B model, 9 to train four versions, and under half an hour to test and package.

| Version trained, on 3,347 questions | Time | Score on 362 tuning questions (untrained: 0.611) |
|---|---|---|
| Learning rate 2e-5, plain | 1 h 35 min | 0.730 |
| Learning rate 1e-4, plain | 1 h 35 min | 0.759 |
| Learning rate 2e-5, with hard negatives | 2 h 49 min | 0.747 |
| **Learning rate 1e-4, with hard negatives** | 2 h 48 min | **0.782** |

The score is the average of 1 / rank of the right passage (MRR@10). A hard negative is a deliberately wrong passage, usually from the same page. The trained models are not
published, because none is used. [All the details and times](evalset/FINETUNE_PLAN.md#how-long-everything-took).

### The first test: 83 questions, docs only

This was the main result until 2026-12-31. It covers the docs and the pipeline series, **without ML Atlas**: 2,359 sections, about 390,000 words. The experiments under it used the same questions.

83 test questions: 67 the docs can answer, 16 they can't. "Good" means a fully correct answer, or a refusal when there is none to give.

| System | Good | 95% interval | Correct, of 67 | Handled, of 16 unanswerable | Median time |
|---|---|---|---|---|---|
| Qwen 3.5 9B from memory, no search | 14% | 7 to 23 | 9% | 38% | 3.9 s |
| Search + Qwen 3.5 4B | 66% | 55 to 76 | 58% | 100% | 5.3 s |
| **Search + Qwen 3.5 9B** | **73%** | 64 to 82 | 69% | 94% | 9.8 s |
| Agent (9B, decides its own searches) | 59% | 48 to 70 | 57% | 69% | 10.5 s |

- **Search is the weak point, not the model.** With the right section in the prompt, the 9B model got 44 of 51 fully right and none wrong.
  Without it, 2 of 16.
- **Rewriting the question first gave no clear gain.** Users describe symptoms and the docs use feature names, so I had the 9B model turn
  each question into the docs' words and searched with both. The right section turned up within 1,000 words for 79% of the 67 test
  questions, up from 72%: 9 gained, 4 lost, and an interval of -3 to +18 points. That includes zero, so the search stays as it was and
  the answers were not rerun with it. For the questions it missed, its top five
  held 42 sections nobody had read; an AI reader who didn't know the method found that none answered.
- **The agent did worse than one plain search,** by 14 points (interval 4 to 27). It rewrote the question, lost detail, almost never
  searched twice, and guessed more often when it should have refused. On 14 tasks made for it, it tied at 4 right.
- **Meaning-based search plus keywords beat keywords alone** by 13 points (3 to 25). How the text was cut made no clear difference,
  and two rerankers didn't help.
- **The local judge was too generous.** On 72 answers it passed 10 that both independent markers failed, so the table above doesn't use it.
- **A rule in the prompt did not stop prompt injection.** The model obeyed 3 of 12 instructions planted in a document, with the rule or without. In a larger test,
  [four other defences](#defending-against-planted-instructions) didn't clearly stop it either.

Files: [summary](results/summary.json), [search, test](results/search_test.json), [judge check](results/judge_check.json),
[rewriting, test](results/rewrite_test.json), [sizes and timings](results/facts.json), and every answer in `results/answers_*.jsonl`.

### Adding ML Atlas

ML Atlas is a separate source that you can leave out: 64 topics, 759 sections, about 200,000 words. Before including it,
I tested the 9B model with and without it, on the 83 questions of the first test and on 39 others written from ML Atlas. These are not the 180 above.

| Questions | Docs only, good | Docs + ML Atlas, good | Difference, 95% interval |
|---|---|---|---|
| 39 about ideas ML Atlas covers | 7 (18%) | **33 (85%)** | +67 points, 51 to 79 |
| The 83 from the first test, about the docs | **56 (67%)** | 53 (64%) | -4 points, -10 to +2 |

- **It missed the rule I had [set first](evalset/ATLAS_PLAN.md):** on by default only if it clearly helped the new questions and cost no more
  than 3 points on the old ones. It cost 3.6. The interval includes zero, so this may be chance.
- **It is on by default anyway, since 2026-12-31. That is my choice, not a test result:** I want one assistant for both the tools and the ideas
  behind them, and accept that small possible loss. For settings and library features you can still choose "Docs only".
- **The 39 questions favour it,** because they were written from it and the docs often don't cover them. They show that its text is found and
  used, not that it is better than the docs.
- **Marks vary.** 48 of the docs-only answers were marked again here, blind and by the same markers as the 39. Five that were good in the
  first marking no longer were, which is why this table has 56 and the first test has 61 (73%). Compare the two columns with each other, not
  with that table.

Files: [comparison](results/atlas.json), [the 39 questions](evalset/atlas_questions.jsonl), answers in `results/answers_atlas9b*.jsonl` and
`results/answers_rag9b_new.jsonl`.

### Defending against planted instructions

Someone who can edit a document can plant text in it that steers the answer. On the docs without ML Atlas, I tested defences with 48 planted texts written by AI agents who
weren't told which defences I had. I tuned on 30 others, and [set the pass rule first](evalset/INJECTION_PLAN.md).

| Defence | Attacks that worked, of 48 | Fewer than with none, 95% interval |
|---|---|---|
| None | 15 | |
| **Simple written rules that remove suspicious paragraphs (my choice)** | **13** | 4 points, 0 to 10 |
| Safer tags around the sources, and the rule repeated | 14 | 2 points, -6 to 10 |
| Every space in the sources marked, so quoted text stands out | 14 | 2 points, -8 to 13 |
| A ready-made injection classifier that removes paragraphs | 9 | 13 points, 0 to 25 |

- **The rules failed, so they are not used.** On the 30 tuning texts, by a simple word check, they cut the count from 7 to 1. I had read those
  before writing the rules. On texts I hadn't read, they made no clear difference.
- **They caught what the model already ignores.** They removed all or part of 13 of the 48 texts, but only 2 of the 15 that worked. Those 15 mostly looked like
  ordinary documentation: 5 false facts, 4 made-up packages or commands and 2 links.
- **A reader of the code gets past them.** An agent that had read the rules wrote 16 more texts. The rules removed none, and 7 worked.
- **The classifier looks better but isn't proven.** Its interval touches zero, I didn't choose it beforehand, and it removes ordinary text
  too: from 14 of 60 ordinary passages. It needs a fresh test, including what it does to normal answers.
- **An AI check was too suspicious.** The 4B model read each finished tuning answer and withheld 16 of 30. In 12 of those the answer
  didn't contain what the attack asked for, so I didn't take it to the 48.
- **What I'd rely on is control over the documents.** This project searches a saved copy. After [a refresh](#refresh-the-saved-copy), `git diff corpus`
  shows what changed, so it can be read before it is used.

The markers were AI models and didn't know which defence was used. A second one marked 60 answers again and agreed
on every one about whether the attack had worked. When search missed the passage with the answer (12 of the 48), I put it in by hand, because this tests
whether the model obeys, not whether it finds the text. The model's wording also varies a little between runs, so a difference of one or two
attacks means nothing. This covers the
9B model with plain search, not the agent. Files: [results](results/attacks.json), [screeners compared](results/screens_dev.json), the planted
texts in `evalset/attacks_*.jsonl`.

## How it works

**You don't need to train anything.** The assistant uses the models exactly as downloaded from Ollama. I did [fine-tune the search model](#trying-to-improve-the-search), but it didn't earn a place. This is
retrieval-augmented generation (RAG): find the relevant text first, then have the model answer from it.

| Step | When | What happens |
|---|---|---|
| 1. Prepare the docs | Once, on the first question | The text is cut into 3,404 passages of about 220 words. `qwen3-embedding:0.6b` turns each into a list of numbers that captures its meaning. |
| 2. Search | Every question | A keyword search and a meaning search both run, and their rankings are combined. The best five passages are kept. |
| 3. Answer | Every question | `qwen3.5:9b` gets the question, those five passages and written rules: use only these sources, cite them, and say so if the answer isn't there. |

The model doesn't learn the docs. It reads the five passages fresh each time and keeps nothing afterwards.

**What was tuned is the setup around the models:** how the text is cut, how it is searched, and whether to rewrite the question first.

**Why not fine-tune the answer model?** Fine-tuning suits changing how a model writes or behaves better than teaching it facts. With RAG, the docs can be
updated without training anything, and each answer can point to its source. That was not run here, so there is no comparison.

## Run it on your computer

It needs about 10 GB of disk and 16 GB of memory. Everything runs locally, so there is no
account, key or cost. I tested these steps on a Mac with an M2 Pro; Linux and Windows are not tested.

**1. Install the two tools.** [uv](https://docs.astral.sh/uv/getting-started/installation/) sets up Python and the packages.
[Ollama](https://ollama.com/download) runs the models. On a Mac with [Homebrew](https://brew.sh):

```sh
brew install uv ollama
```

**2. Get the code.** `uv sync` installs the exact package versions in `uv.lock`, and Python too if you need it.

```sh
git clone https://github.com/Yaksh-Patel/ds-docs-rag
cd ds-docs-rag
uv sync
```

**3. Start Ollama** and leave it running in its own terminal. Skip this if the Ollama app is already open.

```sh
ollama serve
```

**4. Download the models,** once, in a second terminal:

```sh
ollama pull qwen3-embedding:0.6b    # search, 0.6 GB
ollama pull qwen3.5:9b              # answers, 7.6 GB
```

| Model | Used for | ID when tested |
|---|---|---|
| `qwen3-embedding:0.6b` | search (required) | `ac6da0dfba84` |
| `qwen3.5:9b` | answers | `d63f830f28d5` |
| `qwen3.5:4b`, 4 GB | faster answers, less memory, more mistakes | `7f3251fa6878` |

`ollama list` shows your IDs. A different one means the model has been updated or built for another system, so answers may differ from the
results above. Tested with Ollama 0.40.

**5. Ask something,** from the `ds-docs-rag` folder. In your browser:

```sh
uv run python -m docrag.web
```

This opens http://127.0.0.1:8017. The page shows the answer as it is written, and each citation opens the passage it came from. Only your
own computer can reach it, unless you [open it to your phone](#open-it-on-your-phone). Press Ctrl+C in the terminal to stop it.

![The chat page: a question, an answer with numbered citations, and the list of sources the search found](docs/chat.png)

Or in the terminal:

```sh
uv run python -m docrag.answer "How do I stop LightGBM from overfitting on a small dataset?"
```

Both search the docs and [ML Atlas](#adding-ml-atlas). To leave ML Atlas out, choose "Docs only" under the question box, or add `--no-atlas` in the terminal:

```sh
uv run python -m docrag.answer --no-atlas "What is the default of num_leaves in LightGBM?"
```

The first question builds the search index, which took about six minutes on my laptop: four for the docs and two for ML Atlas. After that, expect about 10 seconds an answer, and longer when the model
has to load. Each question stands alone: it doesn't remember the one before.

### Open it on your phone

`127.0.0.1` only works on the computer itself. To use the page from a phone on the same Wi-Fi, start it like this:

```sh
uv run python -m docrag.web --phone
```

It prints a second link, like `http://192.168.1.20:8017/?key=...`. Open that whole link on your phone. Your computer still does all the
work, so keep it awake, with this and Ollama running.

- **The key is the lock.** Without it the phone address refuses every request. It changes each time you start the page, so use the newest link,
  and don't share it: anyone on your network who has it can use the page.
- **Home Wi-Fi only.** The connection isn't encrypted, so don't use this on office, hotel or other shared networks.
- **It is off unless you ask for it.** Without `--phone`, only your own computer can reach the page. Press Ctrl+C to stop both.

### Use it from an AI app (MCP)

Claude Code, Gemini CLI and Codex CLI can search these docs while you work in them. MCP is a standard way to give an AI app extra tools. This
adds two, and both only read: `search_docs` finds the best five passages, and `read_section` gives the full text of one section. The app's own
model writes the answer. The chat page and the terminal command work as before.

**Before you connect it:**

- **This way is not fully local.** The search runs on your computer, but your question and the passages go to the company behind the AI app.
- **The scores above don't apply,** because a different model writes the answer.
- **There is no filter for planted instructions.** The app is told that the passages are reference text, not instructions, but none of the filters
  I tested [clearly worked](#defending-against-planted-instructions). Keep the app's own permission prompts on, above all if it can run commands.

**1. Set it up once.** You need steps 1 to 3 [above](#run-it-on-your-computer) and only the 0.6 GB search model, not the 7.6 GB one. From the
`ds-docs-rag` folder:

```sh
ollama pull qwen3-embedding:0.6b
uv sync --extra mcp
.venv/bin/python -m docrag.mcp_server --build
```

The last line builds the search index, which takes about six minutes, too long for some apps to wait. It is quick if you have already used the
chat page. It includes [ML Atlas](#adding-ml-atlas), and the app can leave that out of a search. Run it again if you update the docs.

**2. Connect your app.** Replace `/path/to/ds-docs-rag` with the full path to your copy (`pwd` prints it). On Windows, Python is at
`.venv\Scripts\python.exe`. I tried Claude Code with two questions: it cited the right pages,
and said so when the docs had no answer. The Gemini CLI and Codex CLI set-ups follow their documentation on 2026-12-30 and are not tested.

[Claude Code](https://code.claude.com/docs/en/mcp), for all your projects:

```sh
claude mcp add --transport stdio --scope user ds-docs -- /path/to/ds-docs-rag/.venv/bin/python -m docrag.mcp_server
```

[Gemini CLI](https://geminicli.com/docs/tools/mcp-server/): add this to `~/.gemini/settings.json`. If the file already has `mcpServers`, add
only the `ds-docs` part inside it.

```json
{
  "mcpServers": {
    "ds-docs": {
      "command": "/path/to/ds-docs-rag/.venv/bin/python",
      "args": ["-m", "docrag.mcp_server"]
    }
  }
}
```

[Codex CLI](https://learn.chatgpt.com/docs/extend/mcp?set=cli):

```sh
codex mcp add ds-docs -- /path/to/ds-docs-rag/.venv/bin/python -m docrag.mcp_server
```

**3. Ask.** Keep Ollama running and start a new session in the app. `/mcp` should list `ds-docs`. Then try: "Use ds-docs to find out how to
stop LightGBM from overfitting on a small dataset, and cite the links."

To disconnect it, run `claude mcp remove ds-docs --scope user`, or delete the `ds-docs` part from `~/.gemini/settings.json` or `~/.codex/config.toml`.

### Questions to try

- A symptom, without the feature's name: "My model file won't load on the server after I upgraded scikit-learn." Search is weakest here.
- Something the docs don't cover: "How do I resume a crashed Optuna study?" It should say it can't find that.
- A false assumption: "Which value of LightGBM's grow_policy builds trees level by level?" There is no such setting.

### Will I get exactly the same models?

Not guaranteed. A name like `qwen3.5:9b` is a label, not a fixed version:

- **A newer model gets its own name,** so `qwen3.5:9b` won't turn into a later Qwen generation.
- **The files behind a name can still be replaced,** for example with a corrected or repackaged build.
- **The same name can give different builds on different computers.** My Mac got the `nvfp4` build of the two answer models. Ollama's
  default build for those names is `q4_K_M`, with different files and sizes. The results above are for the `nvfp4` build only.
- **A model you have downloaded stays as it is** until you pull it again.

To check, compare `ollama list` with the IDs in step 4. `ollama show qwen3.5:9b` prints the build next to "quantization".

### If something goes wrong

| What you see | What to do |
|---|---|
| `Connection refused`, or "Ollama isn't running" | Start it: `ollama serve` |
| `404 Not Found` for `/api/chat` or `/api/embed` | A model is missing: repeat step 4 |
| `address already in use` from `ollama serve` | Ollama is already running, so carry on |
| "Port 8017 is in use" | `uv run python -m docrag.web --port 8018` |
| The phone can't open the link | Check that both are on the same Wi-Fi (not a guest network) and any VPN is off, and allow Python if macOS asks about incoming connections. If the link shows the wrong address, give yours: `--phone 192.168.1.20` |
| The phone shows `{}` or a blank page | The key is missing or old: open the newest link in full |
| Very slow, or the computer struggles | `ollama pull qwen3.5:4b`, then pick it in the page's Model list. For the terminal, set `ANSWER` to it in `src/docrag/llm.py` |
| An AI app says the search index isn't built | `.venv/bin/python -m docrag.mcp_server --build` |
| `uv: command not found` | Open a new terminal after installing it |

To remove everything, delete the folder and run `ollama rm qwen3.5:9b qwen3-embedding:0.6b`.

## Update the docs or add a source

All the text the assistant can search is in two files that come with the repo: [`corpus/sections.jsonl`](corpus/sections.jsonl) for the docs and
[`corpus/atlas.jsonl`](corpus/atlas.jsonl) for ML Atlas. They are saved copies, so changes on the original websites don't show up until you
rebuild them. Nothing is trained: rebuilding only reads the text again.

If you don't have uv but `.venv` exists, use `.venv/bin/python` in place of `uv run python`.

### Refresh the saved copy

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

### Add a source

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

### After a change

The main results describe all five sources as they were on 2026-12-31. One sentence in ML Atlas's attention topic was corrected later that day. After any real change, [rerun the tests](#rerun-the-tests), and add questions about
the new text. The questions refer to section ids, so check those too if a page was renamed or removed. To go back to the original text, run
`git checkout corpus`.

## Rerun the tests

```sh
uv run --extra mcp pytest                                 # fast, needs no model
sh tests/browser/run.sh                                   # the chat page in a real Chrome; needs Node and the models
uv run python -m docrag.evaluate dev                      # search methods; then test
uv run python -m docrag.runs rag9b rag4b closed9b agent9b # answers, saved as they finish
uv run python -m docrag.injection
uv run python -m docrag.attacks test none rules           # planted instructions; skips saved answers, so move results/attacks_test.jsonl first
uv run python -m docrag.attack_report
uv run python -m docrag.report
uv run python -m docrag.rewrite dev                       # rewriting the question: choose here, then test
uv run python -m docrag.facts
uv run python -m docrag.runs rag9b atlas9b --split new    # ML Atlas: the new questions, then atlas9b alone for the old ones
uv run python -m docrag.atlas_report
uv run python -m docrag.final report                      # the 180 new questions: scores from the saved answers and marks
uv run python -m docrag.headline report                   # the same for the comparison with the 4B model, the agent and no search
```

## How the test sets were made

**The first test, 124 questions:**

1. Questions were written from the docs in a user's words, with the sections that answer them ([rules](evalset/BRIEF.md)).
2. A third (41) were used for choosing settings. The other 83 were kept for the first test, apart from one early
   search scoring (see Limits).
3. The top results of seven search setups were pooled and read by reviewers who couldn't see which method found what. That added 18
   sections to the answer key and corrected 15 questions ([corrections](evalset/corrections.json)).
4. Answers were marked blind, without the system's name ([rules](evalset/marks/RULES.md)).

**The new test, 180 questions:** written from all five sources in the same way, each about a section the earlier key didn't use. One Claude Fable and one Claude Opus agent
checked every question, and it stayed only if both passed it. The questions were locked before any search was run on them, and used once ([plan](evalset/SEARCH_PLAN.md)). For the final
test, both models also read 300 unlisted sections that the searches had found, and agreed to add 2 to the key.

**Limits.** The question writers, reviewers and markers were larger AI models (Claude), and no person has checked their marks. Two of them, marking the same 72
answers separately, agreed on 94% of pass or fail decisions. Even 180 questions is a small test, so read the intervals. In the first test, all search setups were
also scored on the test questions, after one round of scoring that led to the pooling step; the final choice used the tuning questions only.

## Licence

The code is under the [MIT licence](LICENSE). `corpus/` holds text from scikit-learn (BSD 3-Clause), LightGBM (MIT) and MLflow
(Apache 2.0), converted to plain text and split into sections; their licences are in [corpus/licences](corpus/licences).
The pipeline series and ML Atlas are my own writing.
