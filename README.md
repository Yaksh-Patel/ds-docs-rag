# ds-docs-rag

An assistant that answers data science questions from real documentation, cites its sources and says so when the docs don't have the
answer. It runs on a laptop with open models, at no cost, in the [browser or the terminal](#run-it-on-your-computer). The point of the project is the measuring: 83 held-back test questions,
an answer key completed by pooling, and a check on the judge itself.

**Docs:** the scikit-learn 1.10, LightGBM 4.7 and MLflow 3.19 documentation, plus my
[13-part data science pipeline series](https://yaksh-patel.github.io/blog/pipeline-sheet/). 2,359 sections, about 390,000 words.

## Results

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
- **A rule in the prompt did not stop prompt injection.** The model obeyed 3 of 12 instructions planted in a document, with the rule or without.

Files: [summary](results/summary.json), [search, test](results/search_test.json), [judge check](results/judge_check.json),
[rewriting, test](results/rewrite_test.json), [sizes and timings](results/facts.json), and every answer in `results/answers_*.jsonl`.

## How it works

**No model was trained or fine-tuned, and you don't need to train one.** The models are used exactly as downloaded from Ollama. This is
retrieval-augmented generation (RAG): find the relevant text first, then have the model answer from it.

| Step | When | What happens |
|---|---|---|
| 1. Prepare the docs | Once, on the first question | The docs are cut into 2,261 passages of about 220 words. `qwen3-embedding:0.6b` turns each into a list of numbers that captures its meaning. |
| 2. Search | Every question | A keyword search and a meaning search both run, and their rankings are combined. The best five passages are kept. |
| 3. Answer | Every question | `qwen3.5:9b` gets the question, those five passages and written rules: use only these sources, cite them, and say so if the answer isn't there. |

The model doesn't learn the docs. It reads the five passages fresh each time and keeps nothing afterwards.

**What was tuned is the setup around the models:** how the text is cut, how it is searched, and whether to rewrite the question first.

**Why not fine-tune?** Fine-tuning suits changing how a model writes or behaves better than teaching it facts. With RAG, the docs can be
updated without training anything, and each answer can point to its source. Fine-tuning was not run here, so there is no comparison.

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
own computer can reach it. Press Ctrl+C in the terminal to stop it.

![The chat page: a question, an answer with numbered citations, and the list of sources the search found](docs/chat.png)

Or in the terminal:

```sh
uv run python -m docrag.answer "How do I stop LightGBM from overfitting on a small dataset?"
```

The first question builds the search index, which took about four minutes on my laptop. After that, expect about 10 seconds an answer, and longer when the model
has to load. Each question stands alone: it doesn't remember the one before.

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
| Very slow, or the computer struggles | `ollama pull qwen3.5:4b`, then pick it in the page's Model list. For the terminal, set `ANSWER` to it in `src/docrag/llm.py` |
| `uv: command not found` | Open a new terminal after installing it |

To remove everything, delete the folder and run `ollama rm qwen3.5:9b qwen3-embedding:0.6b`.

## Rerun the tests

```sh
uv run pytest                                             # fast, needs no model
uv run python -m docrag.evaluate dev                      # search methods; then test
uv run python -m docrag.runs rag9b rag4b closed9b agent9b # answers, saved as they finish
uv run python -m docrag.injection
uv run python -m docrag.report
uv run python -m docrag.rewrite dev                       # rewriting the question: choose here, then test
uv run python -m docrag.facts
```

## How the test set was made

1. Questions were written from the docs in a user's words, with the sections that answer them ([rules](evalset/BRIEF.md)).
2. A third (41) were used for choosing settings. The other 83 were kept for the results above, apart from one early
   search scoring (see Limits).
3. The top results of seven search setups were pooled and read by reviewers who couldn't see which method found what. That added 18
   sections to the answer key and corrected 15 questions ([corrections](evalset/corrections.json)).
4. Answers were marked blind, without the system's name ([rules](evalset/marks/RULES.md)).

**Limits.** The question writers, reviewers and markers were larger AI models (Claude), and no person has checked their marks. Two of them, marking the same 72
answers separately, agreed on 94% of pass or fail decisions. 83 questions is a small test, so read the intervals. All search setups were
also scored on the test questions, after one round of scoring that led to the pooling step; the final choice used the tuning questions only.

## Licence

The code is under the [MIT licence](LICENSE). `corpus/` holds text from scikit-learn (BSD 3-Clause), LightGBM (MIT) and MLflow
(Apache 2.0), converted to plain text and split into sections; their licences are in [corpus/licences](corpus/licences).
