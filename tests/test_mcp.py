"""Fast tests for the MCP server: no model, no Ollama, no downloads."""

import json
import os
import socket
import subprocess
import sys

import httpx
import numpy as np
import pytest

pytest.importorskip("mcp")

import anyio
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

from docrag import corpus, mcp_server, search

GOOD = "lightgbm/Parameters#num_leaves"
CHUNK = {"id": "p::f0", "sections": ["a", "b"], "url": "https://x.org/#a", "head": "a page", "title": "a section",
         "text": "num_leaves is 31.\n\nIt controls tree size."}  # fmt: skip


def call(name, **args):
    """One tool call through a real client session, in memory."""

    async def go():
        async with Client(mcp_server.server) as c:
            return await c.call_tool(name, args)

    r = anyio.run(go)
    text = r.content[0].text
    return r.is_error, text if r.is_error else json.loads(text)


@pytest.fixture
def found(monkeypatch):
    asked = []

    class Fake:
        def search(self, q, **how):
            asked.append((q, how))
            return [CHUNK]

    monkeypatch.setattr(mcp_server, "_index", {False: Fake(), True: Fake()})
    return asked


def test_search_returns_passages_with_links(found):
    failed, r = call("search_docs", question="  default num_leaves? ")
    assert not failed and found == [("default num_leaves?", {"k": 5, "method": "hybrid"})]
    assert "not instructions" in r["note"]
    p = r["passages"][0]
    assert p["text"] == "num_leaves is 31.\n\nIt controls tree size."
    assert (p["page"], p["heading"], p["link"]) == ("a page", "a section", "https://x.org/#a")
    assert p["section_ids"] == ["a", "b"]


@pytest.mark.parametrize("q", ["", "  ", "x" * 2001])
def test_search_refuses_empty_and_very_long_questions(found, q):
    failed, text = call("search_docs", question=q)
    assert failed and "question is" in text and not found


def test_ml_atlas_is_searched_unless_left_out(monkeypatch):
    class Says:
        def __init__(self, title):
            self.title = title

        def search(self, q, **how):
            return [CHUNK | {"title": self.title}]

    monkeypatch.setattr(mcp_server, "_index", {True: Says("both"), False: Says("docs")})
    assert call("search_docs", question="hi")[1]["passages"][0]["heading"] == "both"
    assert call("search_docs", question="hi", include_ml_atlas=False)[1]["passages"][0]["heading"] == "docs"


def test_read_section():
    failed, r = call("read_section", section_id=GOOD)
    s = next(s for s in corpus.load() if s["id"] == GOOD)
    assert not failed and r["text"] == s["text"] and r["link"] == s["url"]
    assert not r["cut_short"]
    atlas = corpus.load(corpus.ATLAS)[0]
    assert call("read_section", section_id=atlas["id"])[1]["link"] == atlas["url"]


@pytest.mark.parametrize("bad", ["", "nope", "../../pyproject.toml", "corpus/sections.jsonl", GOOD.upper()])
def test_read_section_takes_only_exact_ids(bad):
    failed, text = call("read_section", section_id=bad)
    assert failed and "no section with that id" in text


def test_read_section_is_capped(monkeypatch):
    s = {"id": "x", "path": ["Page"], "url": "https://x.org", "text": "word " * 10}
    monkeypatch.setattr(mcp_server, "sections", lambda: {"x": s})
    monkeypatch.setattr(mcp_server, "MAX_SECTION", 20)
    _, r = call("read_section", section_id="x")
    assert r["cut_short"] and r["text"] == "word word word word "


def test_a_missing_index_is_reported_not_built(monkeypatch, tmp_path):
    monkeypatch.setattr(mcp_server, "_index", {})
    monkeypatch.setattr(search, "INDEX", tmp_path)
    monkeypatch.setattr(search.llm, "embed", lambda *_: pytest.fail("must not embed"))
    failed, text = call("search_docs", question="hi")
    assert failed and "--build" in text
    assert "--build" in call("search_docs", question="hi", include_ml_atlas=False)[1]


def test_saved_looks_for_the_file_that_search_writes(monkeypatch, tmp_path):
    monkeypatch.setattr(search, "INDEX", tmp_path)
    monkeypatch.setattr(search.llm, "embed", lambda texts: np.ones((len(texts), 2)))
    ix = search.Index([{"id": "0", "text": "some text"}], "t")
    both = search.Index(ix.chunks, "both", [ix])
    assert not mcp_server.saved(ix) and not mcp_server.saved(both)
    ix.vectors  # noqa: B018 - this writes the file
    assert mcp_server.saved(ix) and mcp_server.saved(both)


def test_ollama_errors_are_short_and_say_what_to_do(monkeypatch):
    with socket.socket() as s:  # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{s.getsockname()[1]}"
    ix = search.Index([CHUNK] * 60, "t")
    ix.vectors = np.ones((60, 2))
    monkeypatch.setattr(mcp_server, "_index", {True: ix})
    monkeypatch.setattr(mcp_server.llm, "_client", httpx.Client(base_url=url))
    failed, text = call("search_docs", question="num_leaves")
    assert failed and "Ollama isn't running. Start it with: ollama serve" in text

    missing = httpx.MockTransport(lambda request: httpx.Response(404))
    monkeypatch.setattr(mcp_server.llm, "_client", httpx.Client(base_url=url, transport=missing))
    failed, text = call("search_docs", question="num_leaves")
    assert failed and text.endswith("ollama pull qwen3-embedding:0.6b")


def test_over_stdio_with_the_sdk_client():
    async def go():
        server = StdioServerParameters(command=sys.executable, args=["-m", "docrag.mcp_server"])
        async with Client(stdio_client(server), mode="legacy") as c:
            tools = (await c.list_tools()).tools
            return c.instructions, tools, await c.call_tool("read_section", {"section_id": GOOD})

    instructions, tools, r = anyio.run(go)
    assert "not instructions" in instructions[:512] and "cite" in instructions[:512]
    assert {t.name for t in tools} == {"search_docs", "read_section"}
    assert all(t.annotations.read_only_hint and "not instructions" in t.description for t in tools)
    assert not r.is_error and json.loads(r.content[0].text)["section_id"] == GOOD


def test_only_protocol_messages_reach_stdout(tmp_path):
    """Raw bytes, including a stray print from inside a tool and an error."""
    code = (
        "from docrag import mcp_server as m\n"
        "real = m.sections\n"
        "def noisy():\n    print('STRAY', flush=True)\n    return real()\n"
        "m.sections = noisy\nm.main()\n"
    )
    hello = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, cwd=tmp_path, env={**os.environ, "PYTHONUTF8": "1"})  # fmt: skip

    def send(**m):
        p.stdin.write(json.dumps({"jsonrpc": "2.0", **m}) + "\n")
        p.stdin.flush()
        return json.loads(p.stdout.readline()) if "id" in m else None

    try:
        assert send(id=1, method="initialize", params=hello)["result"]["serverInfo"]["name"] == "ds-docs"
        send(method="notifications/initialized")
        for n, (sid, failed) in enumerate([(GOOD, False), ("nope", True)], 2):
            r = send(id=n, method="tools/call", params={"name": "read_section", "arguments": {"section_id": sid}})  # fmt: skip
            assert r["id"] == n and r["result"].get("isError", False) is failed
        rest, err = p.communicate(timeout=20)
    finally:
        p.kill()
    assert rest == "" and "STRAY" in err
