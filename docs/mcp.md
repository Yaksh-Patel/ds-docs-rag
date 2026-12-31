# Use it from an AI app (MCP)

[Back to the README](../README.md)

Claude Code, Gemini CLI and Codex CLI can search these docs while you work in them. MCP is a standard way to give an AI app extra tools. This
adds two, and both only read: `search_docs` finds the best five passages, and `read_section` gives the full text of one section. The app's own
model writes the answer. The chat page and the terminal command work as before.

**Before you connect it:**

- **This way is not fully local.** The search runs on your computer, but your question and the passages go to the company behind the AI app.
- **The [scores](results.md#results) don't apply,** because a different model writes the answer.
- **There is no filter for planted instructions.** The app is told that the passages are reference text, not instructions, but none of the filters
  I tested [clearly worked](results.md#defending-against-planted-instructions). Keep the app's own permission prompts on, above all if it can run commands.

**1. Set it up once.** You need steps 1 to 3 of [the full guide](install.md) and only the 0.6 GB search model, not the 7.6 GB one. From the
`ds-docs-rag` folder:

```sh
ollama pull qwen3-embedding:0.6b
uv sync --extra mcp
.venv/bin/python -m docrag.mcp_server --build
```

The last line builds the search index, which takes about six minutes, too long for some apps to wait. It is quick if you have already used the
chat page. It includes [ML Atlas](results.md#adding-ml-atlas), and the app can leave that out of a search. Run it again if you update the docs.

**2. Connect your app.** Replace `/path/to/ds-docs-rag` with the full path to your copy (`pwd` prints it). On Windows, Python is at
`.venv\Scripts\python.exe`. I tried Claude Code with two questions: it cited the right pages,
and said so when the docs had no answer. The Gemini CLI and Codex CLI set-ups follow their documentation on 2026-12-30 and are not tested.

[Claude Code](https://code.claude.com/docs/en/mcp), for all your projects:

```sh
claude mcp add --transport stdio --scope user ds-docs -- \
  /path/to/ds-docs-rag/.venv/bin/python -m docrag.mcp_server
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
