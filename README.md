<h1 align="center">ds-docs-rag</h1>

<p align="center">
  Ask a data science question. Get an answer from the real documentation, with its sources.<br>
  It runs on a laptop with open models, with no account, key or cost.
</p>

<p align="center">
  <a href="#run-it-on-your-computer"><b>Run it</b></a> ·
  <a href="docs/results.md">All results</a> ·
  <a href="docs/testing.md">How it was tested</a> ·
  <a href="docs/project.md">The whole project</a> ·
  <a href="docs/fine-tuning.md">Fine-tuning</a> ·
  <a href="https://yaksh-patel.github.io/projects/ds-docs-rag/">Write-up</a>
</p>

<p align="center">
  <a href="https://github.com/Yaksh-Patel/ds-docs-rag/actions/workflows/ci.yml"><img src="https://github.com/Yaksh-Patel/ds-docs-rag/actions/workflows/ci.yml/badge.svg" alt="Tests on the main branch"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-informational" alt="Licence: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-informational" alt="Python 3.11 or newer">
</p>

<p align="center">
  <picture>
    <source media="(min-width: 601px) and (prefers-color-scheme: dark)" srcset="docs/img/chat-dark.png">
    <source media="(min-width: 601px) and (prefers-color-scheme: light)" srcset="docs/img/chat-light.png">
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/chat-phone-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/img/chat-phone-light.png">
    <img src="docs/img/chat-light.png" width="720" alt="The chat page. A question about LightGBM overfitting on a small dataset, an answer as a list of settings with a numbered citation after each, and under it the start of the list of five passages the search found.">
  </picture>
</p>

The assistant searches a saved copy of the docs, gives the best five passages to a local model, and has it answer
from those passages only. It cites them, and is told to say so when the docs don't have the answer.

**The point of the project is the measuring:** 180 new test questions, used once after a first test on 83, an answer key
completed by pooling (reading what every search method found), and a check on the judge itself.

**New to this?** [The whole project](docs/project.md) tells it from start to finish in plain words.
[Fine-tuning the search model](docs/fine-tuning.md) does the same for the training.

**What it searches:** the scikit-learn 1.10, LightGBM 4.7 and MLflow 3.19 documentation, my
[13-part data science pipeline series](https://yaksh-patel.github.io/blog/pipeline-sheet/), and
[ML Atlas](https://yaksh-patel.github.io/ml-guide/), my guide to the ideas behind machine learning. 3,118 sections,
about 590,000 words.

## The result

**On 180 new questions, 139 answers were good (77%, 95% interval 71 to 83).**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/result-180-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/img/result-180-light.svg">
    <img src="docs/img/result-180-light.svg" width="640" alt="180 squares, one for each new question. 139 are good (77%, 95% interval 71 to 83). Of the 150 questions the sources can answer: 112 fully correct, 26 partly correct, 6 wrong and 6 where the assistant said it had no answer. Of the 30 questions the sources can't answer: 27 where it said so and 3 where it invented an answer. Marked by AI models. No person has checked.">
  </picture>
</p>

- 150 of the questions can be answered from the sources. 30 can't.
- "Good" means a fully correct answer, or saying that the sources don't have one when they don't.
- **No person has checked the questions or the marks.** Claude models wrote the questions, checked them and marked the
  answers, without seeing which system wrote each one.

### Compared with other set-ups

All four were marked together in a second blind round. The assistant scored 136 in that round, not 139, because three
close calls went the other way.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/compare-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/img/compare-light.svg">
    <img src="docs/img/compare-light.svg" width="640" alt="Good answers out of 180, with 95% intervals. The 9B model from memory with no search: 23. Search with the 4B model: 123. Search with the 9B model, which is the assistant: 136. The agent, a 9B model that decides its own searches: 116.">
  </picture>
</p>

| System, marked together | Good, of 180 | 95% interval |
|---|---|---|
| Qwen 3.5 9B from memory, no search | 23 (13%) | 8 to 18 |
| Search + Qwen 3.5 4B | 123 (68%) | 62 to 75 |
| **Search + Qwen 3.5 9B (the assistant)** | **136 (76%)** | 69 to 82 |
| Agent (9B, decides its own searches) | 116 (64%) | 58 to 71 |

The full table, with the 150 and the 30 apart and the time per answer, is in [All results](docs/results.md#results).

### What the tests showed

- **Search decides most answers.** The right section was among the five passages for 129 of the 150 questions. The
  answer was good on 111 of those 129, and on 1 of the other 21 (first marking).
- **The 9B model beats the 4B by 7 points** (interval 1 to 13) and takes about 4 seconds longer.
- **The agent is 11 points behind one plain search** (interval 3 to 18). It invented an answer more often when the
  sources had none.
- **Two attempts to improve the search did not earn a place.** One added names to each passage. The other fine-tuned
  the search model, which took about 11 hours on the laptop, about 9 of them training, and
  was stopped by the practice questions, so it never ran on these 180. [Trying to improve the search](docs/results.md#trying-to-improve-the-search).
- **None of four defences clearly stopped planted instructions.** These are orders that someone hides in a document to steer the answer.
  [Defending against planted instructions](docs/results.md#defending-against-planted-instructions).

> [!IMPORTANT]
> An earlier test is also in [All results](docs/results.md#the-first-test-83-questions-docs-only): **the first test,
> docs only**, on 83 questions. Don't compare its scores with the ones above. Its questions and its sources were both
> different.

Files: [the assistant](results/final.json), [the comparison](results/headline.json),
[plan and rules](evalset/FINETUNE_PLAN.md), [questions](evalset/questions_new.jsonl).

## Run it on your computer

It needs about 10 GB of disk and 16 GB of memory. Everything runs locally. I tested these steps on a Mac with an
M2 Pro. Linux and Windows are not tested.

```sh
# 1. The two tools (Mac, Homebrew)
brew install uv ollama

# 2. The code and its packages
git clone https://github.com/Yaksh-Patel/ds-docs-rag
cd ds-docs-rag
uv sync

# 3. The models' server: keep it open
ollama serve
```

In a second terminal, from the `ds-docs-rag` folder:

```sh
# 4. The models: 0.6 and 7.6 GB
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:9b

# 5. Opens http://127.0.0.1:8017
uv run python -m docrag.web
```

<p align="center">
  <img src="docs/img/chat.gif" width="480" alt="A recording of the chat page: the question about LightGBM overfitting is typed, the steps Search, Read and Write move on, the answer appears as it is written, and a click on citation 1 opens the passage it came from."><br>
  <sub>Sped up. This answer took 19 seconds, because the model had to load first. After that, expect about 10.</sub>
</p>

Or ask in the terminal:

```sh
uv run python -m docrag.answer "How do I stop LightGBM from overfitting on a small dataset?"
```

The first question builds the search index, which took about six minutes on my laptop. After that, expect about
10 seconds an answer, and longer when the model has to load. Each question stands alone: it doesn't remember the one before.

[The full guide](docs/install.md) has each step explained, the smaller 4B model, how to open the page on your phone,
how to leave ML Atlas out, questions to try, whether you get exactly the same models, and what to do if something
goes wrong.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/how-it-works-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/img/how-it-works-light.svg">
    <img src="docs/img/how-it-works-light.svg" width="640" alt="Three steps. One, done once: the docs, the series and ML Atlas are cut into 3,404 short passages, and qwen3-embedding:0.6b turns each into numbers. Two, for every question: a keyword search and a meaning search, which uses qwen3-embedding:0.6b again, both run, and the best five passages are kept. Three, for every question: qwen3.5:9b gets the question, the five passages and the rules, and writes an answer with its sources.">
  </picture>
</p>

**You don't need to train anything.** The assistant uses the models exactly as downloaded from Ollama. This is
retrieval-augmented generation (RAG): find the relevant text first, then have the model answer from it.

1. **Prepare the docs,** once, on the first question. The text is cut into 3,404 passages of about 220 words.
   `qwen3-embedding:0.6b` turns each into a list of numbers that captures its meaning.
2. **Search,** every question. A keyword search and a meaning search both run, and their rankings are combined. The
   best five passages are kept.
3. **Answer,** every question. `qwen3.5:9b` gets the question, those five passages and written rules: use only these
   sources, cite them, and say so if the answer isn't there.

The model doesn't learn the docs. It reads the five passages fresh each time and keeps nothing afterwards.

**What was tuned is the setup around the models:** how the text is cut, how it is searched, and whether to rewrite the
question first. I did [fine-tune the search model](docs/results.md#trying-to-improve-the-search), but it didn't earn a
place.

**Why not fine-tune the answer model?** Fine-tuning suits changing how a model writes or behaves better than teaching
it facts. With RAG, the docs can be updated without training anything, and each answer can point to its source. That
was not run here, so there is no comparison.

## Use it from an AI app (MCP)

Claude Code, Gemini CLI and Codex CLI can search these docs while you work in them. MCP is a standard way to give an AI
app extra tools. This adds two, and both only read: `search_docs` finds the best five passages, and `read_section`
gives the full text of one section. The app's own model writes the answer. Steps 1 to 3 above come first, then:

```sh
ollama pull qwen3-embedding:0.6b
uv sync --extra mcp
.venv/bin/python -m docrag.mcp_server --build
claude mcp add --transport stdio --scope user ds-docs -- \
  /path/to/ds-docs-rag/.venv/bin/python -m docrag.mcp_server
```

The last command connects Claude Code. Replace `/path/to/ds-docs-rag` with the full path to your copy.

> [!WARNING]
> This way is not fully local: your question and the passages go to the company behind the AI app. The scores above
> don't apply, because a different model writes the answer. There is no filter for planted instructions.

[The MCP guide](docs/mcp.md) has all three warnings in full, the set-up for Gemini CLI and Codex CLI, what was and
wasn't tested, and how to disconnect it.

## Which questions are which

Several groups of questions appear in this repo. The practice questions are earlier ones used again. The 180 new
questions and the training questions are in no other group.
In brackets: questions with an answer in the sources + questions without one.

| Group | How many | Used for |
|---|---|---|
| **New questions** | 180 (150 + 30) | the result above, once |
| Practice questions | 134, all from the next three rows: the ones with an answer (33 + 67 + 34) | deciding whether a search change reaches the 180 |
| The first test, docs only | 83 (67 + 16) | the earlier scores, kept apart |
| Setting-up questions for the first test | 41 (33 + 8) | choosing the settings |
| Questions about ML Atlas | 39 (34 + 5) | deciding whether to add ML Atlas |
| Agent tasks | 14 (14 + 0) | comparing the agent with one plain search |
| Planted texts, not questions | 48, and 30 for tuning, and 16 by a writer who had read the defence | testing the defences |
| Training questions | 3,347, and 362 for tuning | fine-tuning the search model |

How the groups overlap, and who wrote them: [The whole project](docs/project.md#3-the-questions).
How each group was written and checked: [How it was tested](docs/testing.md#how-the-test-sets-were-made).

## Read more

| Page | What is in it |
|---|---|
| [The whole project](docs/project.md) | Start here: the problem, the questions, every test and what came of it, in plain words |
| [Fine-tuning the search model](docs/fine-tuning.md) | What was trained and why, the four versions, why the result isn't used, and how long it took |
| [All results](docs/results.md) | Every table: the 180 new questions, the search attempts and fine-tuning, the first test, adding ML Atlas, planted instructions |
| [Run it: the full guide](docs/install.md) | Each step, the phone, questions to try, model versions, problems and fixes |
| [Use it from an AI app](docs/mcp.md) | Claude Code, Gemini CLI, Codex CLI |
| [Update the docs or add a source](docs/update-the-docs.md) | Refresh the saved copy, add your own notes, what to rerun after |
| [How it was tested](docs/testing.md) | How the test sets were made, the limits, and the commands that rerun every test |

## Limits

- The question writers, reviewers and markers were larger AI models (Claude), and **no person has checked their
  marks.** Two of them, marking the same 72 answers separately, agreed on 94% of pass or fail decisions.
- Even 180 questions is a small test, so read the intervals.
- The results are for one laptop and one build of each model. [Will I get exactly the same models?](docs/install.md#will-i-get-exactly-the-same-models)

The rest is in [How it was tested](docs/testing.md#how-the-test-sets-were-made).

## Licence

The code is under the [MIT licence](LICENSE). `corpus/` holds text from scikit-learn (BSD 3-Clause), LightGBM (MIT) and
MLflow (Apache 2.0), converted to plain text and split into sections; their licences are in
[corpus/licences](corpus/licences). The pipeline series and ML Atlas are my own writing.

<p align="center">
  <sub>Also by me: <a href="https://yaksh-patel.github.io/ml-guide/">ML Atlas</a> ·
  <a href="https://yaksh-patel.github.io/sql-atlas/">SQL Atlas</a> ·
  <a href="https://yaksh-patel.github.io/case-atlas/">Case Atlas</a> ·
  <a href="https://yaksh-patel.github.io">yaksh-patel.github.io</a></sub>
</p>
