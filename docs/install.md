# Run it on your computer

[Back to the README](../README.md)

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
[results](results.md#results). Tested with Ollama 0.40.

**5. Ask something,** from the `ds-docs-rag` folder. In your browser:

```sh
uv run python -m docrag.web
```

This opens http://127.0.0.1:8017. The page shows the answer as it is written, and each citation opens the passage it came from. Only your
own computer can reach it, unless you [open it to your phone](#open-it-on-your-phone). Press Ctrl+C in the terminal to stop it.

<p align="center">
  <picture>
    <source media="(min-width: 601px) and (prefers-color-scheme: dark)" srcset="img/chat-dark.png">
    <source media="(min-width: 601px) and (prefers-color-scheme: light)" srcset="img/chat-light.png">
    <source media="(prefers-color-scheme: dark)" srcset="img/chat-phone-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="img/chat-phone-light.png">
    <img src="img/chat-light.png" width="720" alt="The chat page: a question, an answer with numbered citations, and the list of sources the search found">
  </picture>
</p>

Or in the terminal:

```sh
uv run python -m docrag.answer "How do I stop LightGBM from overfitting on a small dataset?"
```

Both search the docs and [ML Atlas](results.md#adding-ml-atlas). To leave ML Atlas out, choose "Docs only" under the question box, or add `--no-atlas` in the terminal:

```sh
uv run python -m docrag.answer --no-atlas "What is the default of num_leaves in LightGBM?"
```

The first question builds the search index, which took about six minutes on my laptop: four for the docs and two for ML Atlas. After that, expect about 10 seconds an answer, and longer when the model
has to load. Each question stands alone: it doesn't remember the one before.

## Open it on your phone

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

## Questions to try

- A symptom, without the feature's name: "My model file won't load on the server after I upgraded scikit-learn." Search is weakest here.
- Something the docs don't cover: "How do I resume a crashed Optuna study?" It should say it can't find that.
- A false assumption: "Which value of LightGBM's grow_policy builds trees level by level?" There is no such setting.

## Will I get exactly the same models?

Not guaranteed. A name like `qwen3.5:9b` is a label, not a fixed version:

- **A newer model gets its own name,** so `qwen3.5:9b` won't turn into a later Qwen generation.
- **The files behind a name can still be replaced,** for example with a corrected or repackaged build.
- **The same name can give different builds on different computers.** My Mac got the `nvfp4` build of the two answer models. Ollama's
  default build for those names is `q4_K_M`, with different files and sizes. The [results](results.md#results) are for the `nvfp4` build only.
- **A model you have downloaded stays as it is** until you pull it again.

To check, compare `ollama list` with the IDs in step 4. `ollama show qwen3.5:9b` prints the build next to "quantization".

## If something goes wrong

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
