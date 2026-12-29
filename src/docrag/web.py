"""Ask questions in the browser: python -m docrag.web, then open http://127.0.0.1:8017

A small local server from the standard library. It listens on this machine only and sends nothing anywhere else.
With --phone it also listens on the Wi-Fi address, where every request needs the random key in the printed link.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import secrets
import socket
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx

from docrag import llm
from docrag.answer import cited, prompt, refused
from docrag.settings import ATLAS, FINAL

PAGE = Path(__file__).with_name("page.html")
MODELS = [llm.ANSWER, llm.SMALL]
MAX_QUESTION = 2000
_busy = threading.Lock()  # one question at a time: a laptop has room for one model
_index = {}  # with ML Atlas (True) and without (False)


def get_index(atlas: bool):
    if atlas not in _index:
        from docrag.search import build

        ix = build(atlas=atlas)
        ix.vectors, ix.bm25  # noqa: B018 - load both now; the first time ever this embeds every chunk
        _index[atlas] = ix
    return _index[atlas]


def status() -> dict:
    have = llm.installed()
    return {"running": have is not None, "models": [m for m in MODELS if m in (have or [])],
            "search_model": llm.EMBED in (have or []), "atlas": ATLAS, "need": {"answer": MODELS, "search": llm.EMBED}}  # fmt: skip


def ask(q: str, model: str, atlas: bool = ATLAS):
    """Yield events: stage, sources, text (many), done."""
    t = time.perf_counter()
    if atlas not in _index:
        yield {"stage": "Loading the search index. The very first time this takes a few minutes."}
    index = get_index(atlas)
    yield {"stage": "Searching the docs"}
    found = index.search(q, **FINAL)
    yield {
        "sources": [
            {"head": c["head"], "title": c["title"], "url": c["url"], "text": c["text"]} for c in found
        ]
    }
    yield {"stage": "Reading the sources"}
    text = ""
    for piece in llm.stream(prompt(q, found), model=model):
        text += piece
        yield {"text": piece}
    marks = cited(text)
    yield {"done": True, "cited": [m for m in marks if 1 <= m <= len(found)], "refused": refused(text),
           "bad_citations": [m for m in marks if not 1 <= m <= len(found)],
           "seconds": round(time.perf_counter() - t, 1), "model": model}  # fmt: skip


def explain(e: Exception) -> str:
    if isinstance(e, httpx.ConnectError):
        return "Ollama isn't running. Start it with: ollama serve"
    if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 404:
        return f"A model is missing. Run: ollama pull {llm.EMBED} && ollama pull {llm.ANSWER}"
    return f"Something went wrong: {e}"


class Handler(BaseHTTPRequestHandler):
    def _allowed(self) -> bool:
        """Only this page may talk to the server, not some other website open in the same browser."""
        host, port = self.server.server_address[:2]
        names = {f"{host}:{port}"} | ({f"localhost:{port}"} if host == "127.0.0.1" else set())
        if self.headers.get("Host") not in names:
            return False
        key = getattr(self.server, "key", None)
        if key is None:
            return True
        # the page itself is opened by link; after that the page sends the key in a header
        given = self.headers.get("X-Key") or parse_qs(urlsplit(self.path).query).get("key", [""])[0]
        return secrets.compare_digest(given.encode(), key.encode())

    def _send(self, code: int, body: bytes, kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._allowed():
            self._send(403, b"{}")
        elif urlsplit(self.path).path == "/":
            self._send(200, PAGE.read_bytes(), "text/html")
        elif self.path == "/status":
            self._send(200, json.dumps(status()).encode())
        else:
            self._send(404, b"{}")

    def do_POST(self):
        # Other sites can't send JSON here without the browser asking first, and this server never says yes
        if (
            not self._allowed()
            or self.headers.get("Content-Type") != "application/json"
            or self.path != "/ask"
        ):
            return self._send(403, b"{}")
        try:
            size = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(size)) if 0 < size < 20_000 else {}
            q, model = str(body.get("q", "")).strip(), body.get("model", llm.ANSWER)
            atlas = body.get("atlas", ATLAS)
        except (ValueError, AttributeError):
            return self._send(400, b"{}")
        if not q or len(q) > MAX_QUESTION or model not in MODELS or not isinstance(atlas, bool):
            return self._send(400, b"{}")
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            if not _busy.acquire(blocking=False):
                self._event({"stage": "Waiting for the question before this one"})
                _busy.acquire()
            try:
                events = ask(q, model, atlas)
                try:
                    for e in events:
                        self._event(e)
                finally:
                    events.close()  # the reader pressed Stop or left: stop the model too
            finally:
                _busy.release()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001 - the page shows the message
            self._event({"error": explain(e)})

    def _event(self, e: dict):
        self.wfile.write(json.dumps(e, ensure_ascii=False).encode() + b"\n")
        self.wfile.flush()

    def log_message(self, *_):
        pass


def wifi_address() -> str | None:
    """This machine's address on its network. Connecting a UDP socket only picks the route: nothing is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return None


def phone_server(address: str, port: int) -> ThreadingHTTPServer:
    """A second server on the Wi-Fi address, with a new key each time it starts."""
    ip = ipaddress.ip_address(address)
    if ip.is_loopback or ip.is_unspecified or not ip.is_private:
        raise ValueError(f"{address} is not a home network address")
    server = ThreadingHTTPServer((address, port), Handler)
    server.daemon_threads = True
    server.key = secrets.token_urlsafe(12)
    return server


def main():
    a = argparse.ArgumentParser(description="Ask the docs in your browser.")
    a.add_argument("--port", type=int, default=8017)
    a.add_argument("--no-open", action="store_true", help="don't open the browser")
    a.add_argument("--phone", nargs="?", const="auto", metavar="ADDRESS",
                   help="also allow a phone on the same Wi-Fi, through a link with a key")  # fmt: skip
    a = a.parse_args()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    except OSError:
        raise SystemExit(f"Port {a.port} is in use. Try: python -m docrag.web --port {a.port + 1}") from None
    server.daemon_threads = True
    url = f"http://127.0.0.1:{a.port}"
    print(f"Ask the docs at {url}  (Ctrl+C to stop)", flush=True)
    if a.phone:
        address = wifi_address() if a.phone == "auto" else a.phone
        try:
            phone = phone_server(address or "", a.port)
        except (OSError, ValueError) as e:
            raise SystemExit(f"Can't open the page to your phone: {e}. Is this computer on Wi-Fi?") from None
        threading.Thread(target=phone.serve_forever, daemon=True).start()
        print(f"On your phone, on the same Wi-Fi: http://{address}:{a.port}/?key={phone.key}", flush=True)
        print("Anyone with that link on your network can use the page until you stop it.", flush=True)
    s = status()
    if not s["running"]:
        print("Ollama isn't running yet. In another terminal: ollama serve", flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped")


if __name__ == "__main__":
    main()
