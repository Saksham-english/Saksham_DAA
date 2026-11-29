"""
query_knowledge_base.py
========================
Label-based retrieval system for the CLRS knowledge base.
Your local LLM calls this to find relevant chunks for any query.

Features:
  1. Keyword/topic matching  – finds chunks by topic labels
  2. Chapter/section filter  – narrows to specific chapters
  3. Content type filter     – e.g., only algorithms, theorems, proofs
  4. Hybrid search           – combines label matching + text similarity
  5. Embedding search        – semantic similarity (optional, uses sentence-transformers)

Usage:
  python query_knowledge_base.py                   # interactive mode
  python query_knowledge_base.py "what is quicksort"  # single query

As a module:
  from query_knowledge_base import KnowledgeBase
  kb = KnowledgeBase("data/knowledge_base.json")
  results = kb.search("explain dynamic programming", top_k=5)
"""

import json
import re
import sys
from pathlib import Path
from typing import Optional


class KnowledgeBase:
    """Label-aware retrieval over the structured CLRS knowledge base."""

    def __init__(self, json_path: str):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.metadata = data["metadata"]
        self.chunks = data["chunks"]
        self._embeddings = None
        self._embed_model = None

        # Build topic index for fast lookup
        self._topic_index: dict[str, list[int]] = {}
        for i, chunk in enumerate(self.chunks):
            for topic in chunk["topics"]:
                self._topic_index.setdefault(topic.lower(), []).append(i)

        # Build chapter index
        self._chapter_index: dict[int, list[int]] = {}
        for i, chunk in enumerate(self.chunks):
            ch = chunk["chapter_number"]
            self._chapter_index.setdefault(ch, []).append(i)

        # Build content type index
        self._type_index: dict[str, list[int]] = {}
        for i, chunk in enumerate(self.chunks):
            ct = chunk["content_type"]
            self._type_index.setdefault(ct, []).append(i)

        print(f"Loaded {len(self.chunks)} chunks, "
              f"{len(self._topic_index)} unique topics, "
              f"{len(self._chapter_index)} chapters")

    # ── Label-based search ─────────────────────────────────────

    def search_by_labels(self,
                         query: str,
                         chapter: Optional[int] = None,
                         section: Optional[str] = None,
                         content_type: Optional[str] = None,
                         top_k: int = 5) -> list[dict]:
        """
        Find chunks matching the query using label matching + keyword scoring.

        Args:
            query: Natural language question
            chapter: Filter to specific chapter number
            section: Filter to specific section (e.g., "14.1")
            content_type: Filter by type (algorithm, theorem, proof, etc.)
            top_k: Number of results to return
        """
        query_lower = query.lower()
        query_words = set(re.findall(r'\w+', query_lower))

        # Determine candidate chunks
        candidates = set(range(len(self.chunks)))

        # Filter by chapter if specified
        if chapter is not None:
            candidates &= set(self._chapter_index.get(chapter, []))

        # Filter by section if specified
        if section is not None:
            candidates = {i for i in candidates
                          if self.chunks[i]["section_number"] == section}

        # Filter by content type if specified
        if content_type is not None:
            candidates &= set(self._type_index.get(content_type, []))

        # Score remaining candidates
        scored = []
        for idx in candidates:
            chunk = self.chunks[idx]
            score = 0.0

            # Topic match score (highest weight)
            chunk_topics = [t.lower() for t in chunk["topics"]]
            for topic in chunk_topics:
                topic_words = set(topic.split())
                overlap = len(query_words & topic_words)
                if overlap > 0:
                    score += 3.0 * overlap
                # Substring match
                if topic in query_lower:
                    score += 5.0
                if query_lower in topic:
                    score += 5.0

            # Text keyword match score
            chunk_lower = chunk["text"].lower()
            for word in query_words:
                if len(word) > 2:  # skip tiny words
                    count = chunk_lower.count(word)
                    score += min(count * 0.5, 3.0)  # cap per-word score

            # Chapter/section title match bonus
            if any(w in chunk["chapter"].lower() for w in query_words if len(w) > 3):
                score += 2.0
            if any(w in chunk["section"].lower() for w in query_words if len(w) > 3):
                score += 2.0

            if score > 0:
                scored.append((idx, score))

        # Sort by score
        scored.sort(key=lambda x: -x[1])

        results = []
        for idx, score in scored[:top_k]:
            chunk = self.chunks[idx].copy()
            chunk["relevance_score"] = round(score, 2)
            results.append(chunk)

        return results

    # ── Embedding-based search (optional) ──────────────────────

    def _load_embeddings(self):
        """Lazy-load sentence-transformers for semantic search."""
        if self._embed_model is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np

            print("Loading embedding model (all-MiniLM-L6-v2)...")
            self._embed_model = SentenceTransformer("all-MiniLM-L6-v2")

            # Create embeddings for all chunks (or load cached)
            cache_path = Path(self.metadata.get("_cache_path", "data/kb_embeddings.npy"))
            if cache_path.exists():
                self._embeddings = np.load(str(cache_path))
                print(f"Loaded cached embeddings: {self._embeddings.shape}")
            else:
                print(f"Creating embeddings for {len(self.chunks)} chunks...")
                texts = [c["text"] for c in self.chunks]
                self._embeddings = self._embed_model.encode(
                    texts, show_progress_bar=True, batch_size=64
                )
                np.save(str(cache_path), self._embeddings)
                print(f"Saved embeddings: {cache_path}")

        except ImportError:
            print("WARNING: sentence-transformers not installed. "
                  "Semantic search unavailable. Using label search only.")
            self._embed_model = False

    def search_semantic(self, query: str, top_k: int = 5,
                        chapter: Optional[int] = None,
                        content_type: Optional[str] = None) -> list[dict]:
        """Semantic search using sentence embeddings."""
        import numpy as np

        self._load_embeddings()
        if self._embed_model is False or self._embeddings is None:
            return self.search_by_labels(query, chapter=chapter,
                                         content_type=content_type, top_k=top_k)

        # Encode query
        query_vec = self._embed_model.encode(query)

        # Cosine similarity
        sims = np.dot(self._embeddings, query_vec) / (
            np.linalg.norm(self._embeddings, axis=1) * np.linalg.norm(query_vec)
        )

        # Apply filters
        if chapter is not None:
            ch_set = set(self._chapter_index.get(chapter, []))
            for i in range(len(sims)):
                if i not in ch_set:
                    sims[i] = -1
        if content_type is not None:
            ct_set = set(self._type_index.get(content_type, []))
            for i in range(len(sims)):
                if i not in ct_set:
                    sims[i] = -1

        best = np.argsort(sims)[::-1][:top_k]

        results = []
        for idx in best:
            chunk = self.chunks[idx].copy()
            chunk["relevance_score"] = round(float(sims[idx]), 4)
            results.append(chunk)
        return results

    # ── Hybrid search (recommended) ───────────────────────────

    def search(self, query: str, top_k: int = 5,
               chapter: Optional[int] = None,
               section: Optional[str] = None,
               content_type: Optional[str] = None,
               use_embeddings: bool = False) -> list[dict]:
        """
        Main search method. Combines label matching with optional embeddings.

        This is what your local LLM should call.

        Args:
            query: Natural language question
            top_k: How many chunks to retrieve
            chapter: Optional chapter filter (int)
            section: Optional section filter (e.g., "14.1")
            content_type: Optional filter ("algorithm", "theorem", "proof", etc.)
            use_embeddings: Whether to use semantic embeddings (slower but better)
        """
        if use_embeddings:
            return self.search_semantic(query, top_k=top_k,
                                        chapter=chapter, content_type=content_type)
        else:
            return self.search_by_labels(query, top_k=top_k,
                                         chapter=chapter, section=section,
                                         content_type=content_type)

    # ── Utility methods ───────────────────────────────────────

    def get_chapter_chunks(self, chapter_number: int) -> list[dict]:
        """Get all chunks from a specific chapter."""
        indices = self._chapter_index.get(chapter_number, [])
        return [self.chunks[i] for i in indices]

    def get_section_chunks(self, section_number: str) -> list[dict]:
        """Get all chunks from a specific section (e.g., '14.1')."""
        return [c for c in self.chunks if c["section_number"] == section_number]

    def list_chapters(self) -> list[dict]:
        """List all chapters with chunk counts."""
        chapters = {}
        for c in self.chunks:
            ch = c["chapter_number"]
            if ch > 0:
                chapters[ch] = {
                    "number": ch,
                    "title": c["chapter"],
                    "part": c["part"],
                    "chunks": chapters.get(ch, {}).get("chunks", 0) + 1
                }
        return sorted(chapters.values(), key=lambda x: x["number"])

    def list_topics(self) -> dict[str, int]:
        """List all topics and their frequencies."""
        counts = {}
        for topic, indices in self._topic_index.items():
            counts[topic] = len(indices)
        return dict(sorted(counts.items(), key=lambda x: -x[1]))

    def format_context(self, results: list[dict], max_words: int = 3000) -> str:
        """
        Format search results into a context string for your LLM prompt.
        
        Usage:
            results = kb.search("what is quicksort?", top_k=5)
            context = kb.format_context(results)
            prompt = f"Based on this context:\\n{context}\\n\\nAnswer: {question}"
        """
        parts = []
        total_words = 0

        for i, r in enumerate(results):
            header = (f"[Source: Ch{r['chapter_number']} {r['chapter']} | "
                      f"Sec {r['section_number']} {r['section']} | "
                      f"Type: {r['content_type']} | "
                      f"Topics: {', '.join(r['topics'][:5])}]")
            chunk_words = r["word_count"]

            if total_words + chunk_words > max_words:
                break

            parts.append(f"--- Chunk {i+1} (score: {r.get('relevance_score', 'N/A')}) ---")
            parts.append(header)
            parts.append(r["text"])
            parts.append("")
            total_words += chunk_words

        return "\n".join(parts)


# ═══════════════════════════════════════════════════════════════
# INTERACTIVE MODE
# ═══════════════════════════════════════════════════════════════

def interactive_mode(kb: KnowledgeBase):
    """Run interactive query loop."""
    print("\n" + "=" * 60)
    print("CLRS Knowledge Base - Interactive Query")
    print("=" * 60)
    print("Commands:")
    print("  Type a question to search")
    print("  !chapters        - list all chapters")
    print("  !topics          - list top topics")
    print("  !ch <num>        - search within chapter")
    print("  !type <type>     - filter by content type")
    print("  !sec <X.Y>       - get section content")
    print("  !embed           - toggle embedding search")
    print("  !quit            - exit")
    print()

    use_embed = False
    chapter_filter = None
    type_filter = None

    while True:
        try:
            query = input("\n🔍 Query: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not query:
            continue

        if query == "!quit":
            break
        elif query == "!chapters":
            for ch in kb.list_chapters():
                print(f"  Ch {ch['number']:2d}: {ch['title']:50s} ({ch['chunks']} chunks)")
            continue
        elif query == "!topics":
            topics = kb.list_topics()
            for topic, count in list(topics.items())[:25]:
                print(f"  {topic:40s} : {count:4d} chunks")
            continue
        elif query == "!embed":
            use_embed = not use_embed
            print(f"  Embedding search: {'ON' if use_embed else 'OFF'}")
            continue
        elif query.startswith("!ch "):
            try:
                chapter_filter = int(query.split()[1])
                print(f"  Filter: Chapter {chapter_filter}")
            except (ValueError, IndexError):
                chapter_filter = None
                print("  Filter: Chapter removed")
            continue
        elif query.startswith("!type "):
            type_filter = query.split(maxsplit=1)[1].strip()
            if type_filter in ("none", "all", "clear"):
                type_filter = None
                print("  Filter: Content type removed")
            else:
                print(f"  Filter: Content type = {type_filter}")
            continue
        elif query.startswith("!sec "):
            sec = query.split(maxsplit=1)[1].strip()
            sec_chunks = kb.get_section_chunks(sec)
            if sec_chunks:
                for c in sec_chunks:
                    print(f"\n  [{c['content_type']}] {c['text'][:200]}...")
            else:
                print(f"  No chunks found for section {sec}")
            continue

        # Search
        results = kb.search(
            query,
            top_k=5,
            chapter=chapter_filter,
            content_type=type_filter,
            use_embeddings=use_embed
        )

        if not results:
            print("  No results found. Try different keywords.")
            continue

        for i, r in enumerate(results):
            print(f"\n{'=' * 60}")
            print(f"  RESULT {i+1}  |  Score: {r.get('relevance_score', 'N/A')}")
            print(f"  Chapter: {r['chapter_number']} - {r['chapter']}")
            print(f"  Section: {r['section_number']} {r['section']}")
            print(f"  Type:    {r['content_type']}")
            print(f"  Topics:  {', '.join(r['topics'][:8])}")
            print(f"  Pages:   {r['page_start']}-{r['page_end']}")
            print(f"{'=' * 60}")
            # Show first 300 chars
            preview = r["text"][:400].replace("\n", " ")
            print(f"  {preview}...")


def main():
    base = Path(__file__).parent
    json_path = base / "data" / "knowledge_base.json"

    if not json_path.exists():
        print("ERROR: knowledge_base.json not found. Run build_knowledge_base.py first.")
        sys.exit(1)

    kb = KnowledgeBase(str(json_path))

    # Single query from command line
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        results = kb.search(query, top_k=5)
        context = kb.format_context(results)
        print(context)
    else:
        interactive_mode(kb)


if __name__ == "__main__":
    main()

