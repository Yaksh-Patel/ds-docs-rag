"""Fast tests: no model, no server, no downloads."""

import json

import pytest

from docrag import chunks, corpus
from docrag.agent import calculate
from docrag.answer import REFUSAL, cited, refused
from docrag.evaluate import QUESTIONS, hit, questions
from docrag.search import Index


@pytest.fixture(scope="module")
def sections():
    return corpus.load()


def test_section_ids_are_unique_and_linked(sections):
    assert len({s["id"] for s in sections}) == len(sections) > 2000
    assert all(s["url"].startswith("https://") for s in sections)


def test_no_leftover_markup(sections):
    text = " ".join(s["text"] for s in sections)
    for junk in (":class:`", ":raw-html:", "<APILink", "{% include"):
        assert junk not in text


def test_rst_headings_nest():
    raw = "Top\n===\nintro words\n\nSub\n---\nbody\n\nTop two\n=======\nend"
    got = [(p, b.strip()) for p, b in corpus.split_rst(raw) if p]
    assert got == [(["Top"], "intro words"), (["Top", "Sub"], "body"), (["Top two"], "end")]


def test_a_hash_inside_code_is_not_a_heading():
    got = [p for p, _, _ in corpus.split_md("# A\n```python\n# comment\n```\n## B\ntext")]
    assert got[-1] == ["A", "B"] and ["comment"] not in got


def test_chunks_keep_every_word_and_respect_the_limit(sections):
    some = sections[::40]
    made = chunks.by_section(some, headings=False)
    for s in some:
        joined = " ".join(c["text"] for c in made if c["sections"] == [s["id"]])
        assert joined.split() == s["text"].split()
    assert max(len(c["text"].split()) for c in made) <= chunks.WORDS


def test_fixed_chunks_cover_every_section(sections):
    some = sections[:200]
    covered = {s for c in chunks.fixed(some) for s in c["sections"]}
    assert len(covered) > 0.95 * len(some)


def test_keyword_search_finds_an_exact_name():
    docs = [
        "num_leaves controls tree size",
        "calibration of probabilities",
        "the model registry stores versions",
    ]
    ix = Index([{"id": str(i), "text": t} for i, t in enumerate(docs)], "t")
    assert ix.keyword("what does num_leaves do", 2)[0] == 0
    assert ix.keyword("zebra", 2) == []


def test_multi_questions_need_every_section():
    found = [{"sections": ["a"]}, {"sections": ["b"]}]
    assert hit({"type": "multi", "gold": ["a", "b"]}, found, 2)
    assert not hit({"type": "multi", "gold": ["a", "b"]}, found, 1)
    assert hit({"type": "how", "gold": ["a", "z"]}, found, 1)


def test_citations_and_refusals():
    assert cited("One [2]. Two [1, 3]. x[0:5]") == [1, 2, 3]
    assert (
        refused(REFUSAL) and refused("I can’t find that in these docs.") and not refused("You can find that")
    )


@pytest.mark.parametrize(
    "expr,want", [("2 ** 7", "128"), ("(1 + 2) * 3", "9"), ("2^3", "8"), ("round(7/3, 2)", "2.33")]
)
def test_calculator(expr, want):
    assert calculate(expr) == want


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "9**9**9", "open('x')", "a+1", "'a'*9"])
def test_calculator_refuses_anything_else(expr):
    assert calculate(expr).startswith("error")


@pytest.mark.skipif(not QUESTIONS.exists(), reason="no questions yet")
def test_questions_point_at_real_sections(sections):
    ids = {s["id"] for s in sections}
    qs = questions()
    assert len({q["id"] for q in qs}) == len(qs)
    for q in qs:
        assert set(q["gold"]) <= ids and q["split"] in ("dev", "test"), q["id"]
        assert bool(q["gold"]) != (q["type"] == "unanswerable"), q["id"]
        assert json.dumps(q)


@pytest.fixture
def server():
    import threading
    from http.server import ThreadingHTTPServer

    from docrag import web

    s = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()
    s.server_close()


def test_web_page_answers_with_sources(server, monkeypatch):
    import httpx

    from docrag import web

    chunk = {
        "id": "0",
        "sections": ["a"],
        "url": "https://x.org",
        "head": "a page",
        "text": "num_leaves is 31",
    }
    monkeypatch.setattr(web, "_index", type("Fake", (), {"search": lambda self, q, **how: [chunk]})())
    monkeypatch.setattr(web.llm, "stream", lambda msgs, model: iter(["It is 31 ", "[1] and [4]."]))
    assert "Ask the docs" in httpx.get(server).text
    events = [json.loads(x) for x in httpx.post(server + "/ask", json={"q": "default?"}).text.splitlines()]
    assert "".join(e.get("text", "") for e in events) == "It is 31 [1] and [4]."
    assert events[-1]["cited"] == [1] and events[-1]["bad_citations"] == [4]


def test_web_page_turns_away_other_sites(server):
    import httpx

    assert httpx.get(server + "/status", headers={"Host": "evil.example"}).status_code == 403
    assert (
        httpx.post(server + "/ask", content='{"q": "x"}', headers={"Content-Type": "text/plain"}).status_code
        == 403
    )
    assert httpx.post(server + "/ask", json={"q": "x", "model": "other"}).status_code == 400
    assert httpx.post(server + "/ask", json={"q": " "}).status_code == 400
