"""
ask_ollama.py
=============
Answer questions about CLRS using a local Ollama model, grounded in the
labeled knowledge base (retrieval-augmented generation).

Flow:  question -> KnowledgeBase.search() -> top chunks -> Ollama /api/chat

Prerequisites:
  1. Install Ollama          https://ollama.com/download
  2. Pull a model            ollama pull qwen2.5:3b
  3. (Ollama runs a server on http://localhost:11434 automatically)

Usage:
  python ask_ollama.py                                  # interactive chat
  python ask_ollama.py "explain quicksort partition"    # single question
  python ask_ollama.py --model qwen2.5:7b --top-k 6 "what is a red-black tree"
  python ask_ollama.py --chapter 15 --type algorithm "greedy activity selection"

Environment overrides:
  OLLAMA_HOST   (default http://localhost:11434)
  OLLAMA_MODEL  (default qwen2.5:3b)
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from query_knowledge_base import KnowledgeBase

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA_HOST.startswith("http"):
    OLLAMA_HOST = "http://" + OLLAMA_HOST
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")

SYSTEM_PROMPT = """You are a teaching assistant for the textbook \
"Introduction to Algorithms" (CLRS).
Answer the user's question using ONLY the provided context chunks from the book.
- Cite the chapter/section you used, e.g. (Sec 14.3).
- Use pseudocode or step-by-step explanations where helpful.
- If the context does not contain the answer, say so plainly instead of guessing."""


# ── Ollama HTTP helpers ─────────────────────────────────────────

def _request(path: str, payload: dict | None = None, timeout: float = 600):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        OLLAMA_HOST + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET",
    )
    return urllib.request.urlopen(req, timeout=timeout)


def check_ollama(model: str) -> None:
    """Exit with a helpful message if Ollama isn't running or the model is missing."""
    try:
        with _request("/api/tags", timeout=5) as resp:
            tags = json.load(resp)
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        print(f"ERROR: Cannot reach Ollama at {OLLAMA_HOST}.\n"
              "  Install it from https://ollama.com/download and make sure it is running\n"
              "  (open the Ollama app, or run `ollama serve`).")
        sys.exit(1)

    names = {m["name"] for m in tags.get("models", [])}
    if model not in names and f"{model}:latest" not in names:
        available = ", ".join(sorted(names)) or "none"
        print(f"ERROR: Model '{model}' is not pulled. Available: {available}\n"
              f"  Run: ollama pull {model}")
        sys.exit(1)


def list_models() -> list[str]:
    """Names of models pulled into Ollama."""
    with _request("/api/tags", timeout=5) as resp:
        return sorted(m["name"] for m in json.load(resp).get("models", []))


def stream_chat(model: str, messages: list[dict], temperature: float = 0.2):
    """Yield answer tokens from Ollama as they arrive."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {"temperature": temperature, "num_ctx": 8192},
    }
    with _request("/api/chat", payload) as resp:
        for line in resp:
            if not line.strip():
                continue
            part = json.loads(line)
            if "error" in part:
                raise RuntimeError(part["error"])
            yield part.get("message", {}).get("content", "")
            if part.get("done"):
                break


def chat(model: str, messages: list[dict], temperature: float = 0.2) -> str:
    """Stream a chat completion from Ollama, printing tokens as they arrive."""
    answer = []
    for token in stream_chat(model, messages, temperature):
        print(token, end="", flush=True)
        answer.append(token)
    print()
    return "".join(answer)


# ── RAG ─────────────────────────────────────────────────────────

def build_prompt(kb: KnowledgeBase, question: str, top_k: int = 5,
                 chapter: int | None = None, content_type: str | None = None,
                 use_embeddings: bool = False,
                 max_words: int = 3000) -> tuple[list[dict], list[dict]]:
    """Retrieve chunks for the question; return (chat messages, retrieved chunks)."""
    results = kb.search(question, top_k=top_k, chapter=chapter,
                        content_type=content_type, use_embeddings=use_embeddings)
    if not results:
        return [], []

    context = kb.format_context(results, max_words=max_words)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context from the book:\n\n{context}\n\n"
                                    f"Question: {question}"},
    ]
    return messages, results


def ask(kb: KnowledgeBase, question: str, model: str, **search_opts) -> str:
    messages, results = build_prompt(kb, question, **search_opts)
    if not results:
        print("No relevant chunks found in the knowledge base. Try rephrasing.")
        return ""

    print(f"\n🤖 {model}:\n")
    answer = chat(model, messages)

    sources = sorted({f"Ch{r['chapter_number']} §{r['section_number']} "
                      f"(pp. {r['page_start']}-{r['page_end']})" for r in results})
    print("\n📚 Sources: " + "; ".join(sources))
    return answer


def main():
    parser = argparse.ArgumentParser(description="Ask CLRS questions via Ollama + knowledge base")
    parser.add_argument("question", nargs="*", help="Question (omit for interactive mode)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (default {DEFAULT_MODEL})")
    parser.add_argument("--top-k", type=int, default=5, help="Chunks to retrieve (default 5)")
    parser.add_argument("--chapter", type=int, help="Restrict retrieval to a chapter number")
    parser.add_argument("--type", dest="content_type",
                        help="Restrict to content type: algorithm, theorem, proof, example, exercise, narrative, problem")
    parser.add_argument("--embed", action="store_true",
                        help="Use semantic embeddings for retrieval (needs sentence-transformers)")
    args = parser.parse_args()

    check_ollama(args.model)

    json_path = Path(__file__).parent / "data" / "knowledge_base.json"
    if not json_path.exists():
        print("ERROR: knowledge_base.json not found. Run build_knowledge_base.py first.")
        sys.exit(1)
    kb = KnowledgeBase(str(json_path))

    opts = dict(model=args.model, top_k=args.top_k, chapter=args.chapter,
                content_type=args.content_type, use_embeddings=args.embed)

    if args.question:
        ask(kb, " ".join(args.question), **opts)
        return

    print(f"\nCLRS Q&A with {args.model}  (type 'quit' to exit)")
    while True:
        try:
            q = input("\n❓ Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quit", "exit", "!quit"):
            break
        if q:
            try:
                ask(kb, q, **opts)
            except (urllib.error.URLError, RuntimeError) as e:
                print(f"\nOllama error: {e}")


if __name__ == "__main__":
    main()
