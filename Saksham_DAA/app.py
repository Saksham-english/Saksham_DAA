"""
app.py
======
Tiny localhost chat UI for the CLRS knowledge base + Ollama.

  python app.py            # then open http://localhost:8000
  python app.py --port 9000

Endpoints:
  GET  /            static/index.html (and the rest of static/)
  GET  /api/meta    models, default model, chapters, content types
  POST /api/ask     {question, model, top_k, chapter, content_type}
                    -> NDJSON stream: sources, token..., done | error
"""

import argparse
import json
import urllib.error
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ask_ollama import DEFAULT_MODEL, OLLAMA_HOST, build_prompt, list_models, stream_chat
from query_knowledge_base import KnowledgeBase

BASE = Path(__file__).parent
STATIC = BASE / "static"

kb = KnowledgeBase(str(BASE / "data" / "knowledge_base.json"))


class Handler(SimpleHTTPRequestHandler):

    def log_message(self, fmt, *args):
        if self.path.startswith("/api/"):
            super().log_message(fmt, *args)

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/meta":
            try:
                models = list_models()
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                models = []
            return self._json({
                "models": models,
                "default_model": DEFAULT_MODEL,
                "ollama_host": OLLAMA_HOST,
                "chapters": kb.list_chapters(),
                "content_types": sorted(kb._type_index),
            })
        super().do_GET()

    def do_POST(self):
        if self.path != "/api/ask":
            return self._json({"error": "not found"}, 404)

        try:
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length) or b"{}")
            question = req["question"].strip()
            assert question
        except (ValueError, KeyError, AssertionError, AttributeError):
            return self._json({"error": "question is required"}, 400)

        chapter = req.get("chapter")
        messages, results = build_prompt(
            kb, question,
            top_k=int(req.get("top_k") or 5),
            chapter=int(chapter) if chapter not in (None, "") else None,
            content_type=req.get("content_type") or None,
        )

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def emit(obj):
            self.wfile.write((json.dumps(obj) + "\n").encode("utf-8"))
            self.wfile.flush()

        try:
            emit({"type": "sources", "sources": [{
                "chapter_number": r["chapter_number"], "chapter": r["chapter"],
                "section_number": r["section_number"], "section": r["section"],
                "page_start": r["page_start"], "page_end": r["page_end"],
                "content_type": r["content_type"], "score": r["relevance_score"],
            } for r in results]})

            if not results:
                emit({"type": "error",
                      "message": "No relevant chunks found in the knowledge base. Try rephrasing."})
                return

            for token in stream_chat(req.get("model") or DEFAULT_MODEL, messages):
                emit({"type": "token", "text": token})
            emit({"type": "done"})
        except (BrokenPipeError, ConnectionResetError):
            pass  # browser closed the request (Stop button)
        except (urllib.error.URLError, RuntimeError) as e:
            try:
                emit({"type": "error", "message": f"Ollama error: {e}"})
            except (BrokenPipeError, ConnectionResetError):
                pass


def main():
    parser = argparse.ArgumentParser(description="CLRS chat UI")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 partial(Handler, directory=str(STATIC)))
    print(f"CLRS chat running at http://localhost:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
