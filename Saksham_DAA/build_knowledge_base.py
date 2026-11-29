"""
build_knowledge_base.py
========================
Converts the already-extracted book.txt (CLRS 4th Ed) into a structured,
labeled knowledge base optimized for local LLM retrieval.

Uses book.txt (already extracted from PDF) to avoid slow PDF re-parsing.

Output:
  data/knowledge_base.json   – structured JSON with labeled chunks
  data/knowledge_base.xml    – XML version for alternative parsers
  data/kb_summary.txt        – human-readable summary of the KB

Each chunk carries rich metadata:
  - chunk_id, part, part_number, chapter, chapter_number
  - section, section_number, page_start, page_end
  - content_type, topics, text, word_count
"""

import re
import json
import sys
from pathlib import Path


# ═══════════════════════════════════════════════════════════════
# 1.  BOOK STRUCTURE MAP (CLRS 4th Edition)
# ═══════════════════════════════════════════════════════════════

BOOK_STRUCTURE = {
    "I": {
        "name": "Foundations",
        "chapters": {
            1: "The Role of Algorithms in Computing",
            2: "Getting Started",
            3: "Characterizing Running Times",
            4: "Divide-and-Conquer",
            5: "Probabilistic Analysis and Randomized Algorithms",
        }
    },
    "II": {
        "name": "Sorting and Order Statistics",
        "chapters": {
            6: "Heapsort",
            7: "Quicksort",
            8: "Sorting in Linear Time",
            9: "Medians and Order Statistics",
        }
    },
    "III": {
        "name": "Data Structures",
        "chapters": {
            10: "Elementary Data Structures",
            11: "Hash Tables",
            12: "Binary Search Trees",
            13: "Red-Black Trees",
        }
    },
    "IV": {
        "name": "Advanced Design and Analysis Techniques",
        "chapters": {
            14: "Dynamic Programming",
            15: "Greedy Algorithms",
            16: "Amortized Analysis",
        }
    },
    "V": {
        "name": "Advanced Data Structures",
        "chapters": {
            17: "Augmenting Data Structures",
            18: "B-Trees",
            19: "Data Structures for Disjoint Sets",
        }
    },
    "VI": {
        "name": "Graph Algorithms",
        "chapters": {
            20: "Elementary Graph Algorithms",
            21: "Minimum Spanning Trees",
            22: "Single-Source Shortest Paths",
            23: "All-Pairs Shortest Paths",
            24: "Maximum Flow",
            25: "Matchings in Bipartite Graphs",
        }
    },
    "VII": {
        "name": "Selected Topics",
        "chapters": {
            26: "Parallel Algorithms",
            27: "Online Algorithms",
            28: "Matrix Operations",
            29: "Linear Programming",
            30: "Polynomials and the FFT",
            31: "Number-Theoretic Algorithms",
            32: "String Matching",
            33: "Machine-Learning Algorithms",
            34: "NP-Completeness",
            35: "Approximation Algorithms",
        }
    },
}

# Build reverse lookup: chapter_num -> (part_roman, part_name, chapter_title)
CHAPTER_TO_PART = {}
for part_roman, part_info in BOOK_STRUCTURE.items():
    for ch_num, ch_title in part_info["chapters"].items():
        CHAPTER_TO_PART[ch_num] = (part_roman, part_info["name"], ch_title)


# ═══════════════════════════════════════════════════════════════
# 2.  CONTENT TYPE DETECTION
# ═══════════════════════════════════════════════════════════════

CONTENT_PATTERNS = {
    "theorem": re.compile(r'\b(Theorem|Lemma|Corollary)\s+\d+', re.IGNORECASE),
    "definition": re.compile(r'\b(Definition|Define|is defined as)\b', re.IGNORECASE),
    "algorithm": re.compile(r'\b(Algorithm|PROCEDURE|pseudocode)\b', re.IGNORECASE),
    "proof": re.compile(r'\b(Proof[\.\s:]|We prove|QED)\b', re.IGNORECASE),
    "example": re.compile(r'\b(Example\s+\d|For example|Consider the following)\b', re.IGNORECASE),
    "exercise": re.compile(r'\b(Exercise[s]?\s+\d|Exercises\s*$)', re.IGNORECASE | re.MULTILINE),
    "problem": re.compile(r'\b(Problem[s]?\s+\d)', re.IGNORECASE),
}

def detect_content_type(text: str) -> str:
    scores = {}
    for ctype, pattern in CONTENT_PATTERNS.items():
        matches = pattern.findall(text)
        scores[ctype] = len(matches)
    if not any(scores.values()):
        return "narrative"
    return max(scores, key=scores.get)


# ═══════════════════════════════════════════════════════════════
# 3.  TOPIC KEYWORD EXTRACTION
# ═══════════════════════════════════════════════════════════════

TOPIC_KEYWORDS = [
    "sorting", "insertion sort", "merge sort", "quicksort", "heapsort",
    "counting sort", "radix sort", "bucket sort",
    "binary search", "divide and conquer", "divide-and-conquer",
    "dynamic programming", "memoization", "tabulation", "optimal substructure",
    "overlapping subproblems", "greedy", "greedy algorithm", "greedy choice",
    "graph", "BFS", "DFS", "breadth-first", "depth-first",
    "shortest path", "dijkstra", "bellman-ford", "floyd-warshall",
    "minimum spanning tree", "MST", "kruskal", "prim",
    "hash table", "hashing", "hash function", "collision",
    "binary search tree", "BST", "red-black tree", "B-tree", "AVL",
    "linked list", "stack", "queue", "array", "matrix",
    "recurrence", "master theorem", "recursion tree", "substitution method",
    "asymptotic notation", "big-O", "O-notation", "omega", "theta",
    "amortized analysis", "aggregate", "accounting method", "potential method",
    "NP-complete", "NP-hard", "polynomial time", "reduction",
    "approximation algorithm", "vertex cover", "traveling salesperson", "set cover",
    "maximum flow", "ford-fulkerson", "max-flow min-cut", "flow network",
    "bipartite matching", "stable marriage", "assignment problem",
    "FFT", "fast Fourier transform", "polynomial multiplication",
    "RSA", "cryptography", "primality testing", "GCD", "modular arithmetic",
    "string matching", "Rabin-Karp", "KMP", "Knuth-Morris-Pratt", "suffix array",
    "machine learning", "clustering", "gradient descent",
    "parallel algorithm", "fork-join", "online algorithm",
    "linear programming", "duality",
    "disjoint set", "union-find", "path compression",
    "order statistics", "interval tree",
    "probability", "randomized algorithm", "expected time",
    "rod cutting", "matrix chain", "LCS", "longest common subsequence",
    "optimal binary search tree", "activity selection", "Huffman",
    "topological sort", "strongly connected component",
    "priority queue", "heap", "max-heap", "min-heap",
    "time complexity", "space complexity", "running time",
    "loop invariant", "correctness",
]

def extract_topics(text: str) -> list[str]:
    text_lower = text.lower()
    found = set()
    for kw in TOPIC_KEYWORDS:
        if kw.lower() in text_lower:
            found.add(kw)
    return sorted(found)[:15]


# ═══════════════════════════════════════════════════════════════
# 4.  LINE-BASED STRUCTURAL PARSING
# ═══════════════════════════════════════════════════════════════

def parse_structure_from_lines(lines: list[str]) -> list[dict]:
    """
    Walk through lines, detect chapter/section headers, and create segments.
    Returns list of segment dicts with text and structural labels.
    """

    # Patterns for detecting structural elements in the text
    # Chapter heading: line that starts with a number followed by chapter title
    # e.g., "1 The Role of Algorithms in Computing"
    chapter_re = re.compile(r'^(\d{1,2})\s+(The Role|Getting Started|Characterizing|Divide-and|Probabilistic|Heapsort|Quicksort|Sorting in|Medians|Elementary Data|Hash Tables|Binary Search Trees|Red-Black|Dynamic Programming|Greedy Algorithms|Amortized|Augmenting|B-Trees|Data Structures for Disjoint|Elementary Graph|Minimum Spanning|Single-Source|All-Pairs|Maximum Flow|Matchings in|Parallel|Online Algorithms|Matrix Operations|Linear Programming|Polynomials|Number-Theoretic|String Matching|Machine-Learning|NP-Completeness|Approximation)')

    # Section heading: "X.Y Title" at start of line
    section_re = re.compile(r'^[?\s]*(\d{1,2}\.\d{1,2})\s+(.+?)(?:\s+\d+)?\s*$')

    # Part heading patterns
    part_re = re.compile(r'^(I{1,3}V?|IV|V|VI{0,3}|VII|VIII)\s+(Foundations|Sorting and Order Statistics|Data Structures|Advanced Design and Analysis|Advanced Data Structures|Graph Algorithms|Selected Topics)')

    segments = []
    current_lines = []
    current_part = "Preface"
    current_part_num = ""
    current_chapter = "Preface"
    current_chapter_num = 0
    current_section = ""
    current_section_num = ""
    current_line_start = 0

    def flush_segment():
        nonlocal current_lines, current_line_start
        if current_lines:
            text = "\n".join(current_lines).strip()
            if text and len(text) > 30:
                segments.append({
                    "text": text,
                    "line_start": current_line_start,
                    "line_end": current_line_start + len(current_lines),
                    "part": current_part,
                    "part_number": current_part_num,
                    "chapter": current_chapter,
                    "chapter_number": current_chapter_num,
                    "section": current_section,
                    "section_number": current_section_num,
                })
            current_lines = []

    for i, line in enumerate(lines):
        stripped = line.strip()

        # Skip empty/header/footer lines
        if not stripped:
            if current_lines:
                current_lines.append("")
            continue

        # Skip table of contents page markers like "vi Contents", "Contents vii"
        if re.match(r'^(Contents|Preface)\s+[xivlc]+\s*$', stripped, re.IGNORECASE):
            continue
        if re.match(r'^[xivlc]+\s+(Contents|Preface)\s*$', stripped, re.IGNORECASE):
            continue

        # Check for Part heading
        pm = part_re.match(stripped)
        if pm:
            flush_segment()
            current_part_num = pm.group(1)
            current_part = f"{pm.group(1)} {pm.group(2)}"
            current_line_start = i
            continue

        # Check for Chapter heading
        cm = chapter_re.match(stripped)
        if cm:
            ch_num = int(cm.group(1))
            if ch_num in CHAPTER_TO_PART:
                flush_segment()
                part_roman, part_name, ch_title = CHAPTER_TO_PART[ch_num]
                current_part = f"{part_roman} {part_name}"
                current_part_num = part_roman
                current_chapter = ch_title
                current_chapter_num = ch_num
                current_section = ""
                current_section_num = ""
                current_line_start = i
                current_lines = [stripped]
                continue

        # Check for Section heading
        sm = section_re.match(stripped)
        if sm:
            sec_num = sm.group(1)
            sec_title = sm.group(2).strip()
            # Validate: chapter part of section must match current chapter
            ch_part = sec_num.split(".")[0]
            try:
                ch_int = int(ch_part)
                if ch_int == current_chapter_num or ch_int in CHAPTER_TO_PART:
                    flush_segment()
                    if ch_int != current_chapter_num and ch_int in CHAPTER_TO_PART:
                        part_roman, part_name, ch_title = CHAPTER_TO_PART[ch_int]
                        current_part = f"{part_roman} {part_name}"
                        current_part_num = part_roman
                        current_chapter = ch_title
                        current_chapter_num = ch_int
                    current_section_num = sec_num
                    current_section = sec_title
                    current_line_start = i
                    current_lines = [stripped]
                    continue
            except ValueError:
                pass

        # Regular content line
        if not current_lines:
            current_line_start = i
        current_lines.append(stripped)

    flush_segment()
    return segments


# ═══════════════════════════════════════════════════════════════
# 5.  CHUNKING WITH SIZE LIMITS
# ═══════════════════════════════════════════════════════════════

def chunk_segments(segments: list[dict],
                   target_words: int = 500,
                   max_words: int = 800,
                   overlap_words: int = 50) -> list[dict]:
    """Split large segments into chunks while preserving labels."""
    chunks = []
    chunk_id = 0

    total_pages = 1300  # approximate total pages in CLRS 4th ed

    for seg in segments:
        words = seg["text"].split()

        # Approximate page from line position (rough: ~44 lines per page)
        approx_page_start = max(1, seg["line_start"] // 44)
        approx_page_end = max(1, seg["line_end"] // 44)

        if len(words) <= max_words:
            chunks.append({
                "chunk_id": chunk_id,
                "text": seg["text"],
                "word_count": len(words),
                "part": seg["part"],
                "part_number": seg["part_number"],
                "chapter": seg["chapter"],
                "chapter_number": seg["chapter_number"],
                "section": seg["section"],
                "section_number": seg["section_number"],
                "page_start": approx_page_start,
                "page_end": approx_page_end,
                "content_type": detect_content_type(seg["text"]),
                "topics": extract_topics(seg["text"]),
            })
            chunk_id += 1
        else:
            # Split into sub-chunks
            start_w = 0
            while start_w < len(words):
                end_w = min(start_w + target_words, len(words))
                chunk_text = " ".join(words[start_w:end_w])

                frac_start = start_w / max(len(words), 1)
                frac_end = end_w / max(len(words), 1)
                pg_start = int(approx_page_start + frac_start * (approx_page_end - approx_page_start))
                pg_end = int(approx_page_start + frac_end * (approx_page_end - approx_page_start))

                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "word_count": end_w - start_w,
                    "part": seg["part"],
                    "part_number": seg["part_number"],
                    "chapter": seg["chapter"],
                    "chapter_number": seg["chapter_number"],
                    "section": seg["section"],
                    "section_number": seg["section_number"],
                    "page_start": max(1, pg_start),
                    "page_end": max(1, pg_end),
                    "content_type": detect_content_type(chunk_text),
                    "topics": extract_topics(chunk_text),
                })
                chunk_id += 1

                if end_w >= len(words):
                    break
                start_w = end_w - overlap_words

    return chunks


# ═══════════════════════════════════════════════════════════════
# 6.  OUTPUT GENERATORS
# ═══════════════════════════════════════════════════════════════

def save_json(chunks: list[dict], output_path: str):
    kb = {
        "metadata": {
            "source": "Introduction to Algorithms, 4th Edition (CLRS)",
            "total_chunks": len(chunks),
            "total_words": sum(c["word_count"] for c in chunks),
            "chunk_strategy": "section-aware semantic chunking with 50-word overlap",
            "target_chunk_size": "500 words (max 800)",
            "labels": [
                "chunk_id", "part", "part_number", "chapter", "chapter_number",
                "section", "section_number", "page_start", "page_end",
                "content_type", "topics", "word_count"
            ],
            "content_types": ["definition", "theorem", "algorithm", "proof",
                              "example", "exercise", "narrative", "problem"],
            "usage_guide": {
                "query_by_topic": "Filter chunks where query keywords match 'topics' array",
                "query_by_chapter": "Filter by 'chapter' or 'chapter_number' for chapter-specific questions",
                "query_by_section": "Filter by 'section_number' for precise section lookup",
                "query_by_type": "Filter by 'content_type' (e.g., 'algorithm' for code, 'theorem' for proofs)",
                "combine_filters": "Combine topic + content_type for precise retrieval",
                "context_window": "Each chunk ~500 words, feed top-k chunks as context to your LLM",
            }
        },
        "chunks": chunks
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(kb, f, indent=2, ensure_ascii=False)

    size_mb = Path(output_path).stat().st_size / 1024 / 1024
    print(f"  Saved JSON: {output_path} ({size_mb:.1f} MB)")


def escape_xml(text: str) -> str:
    return (text
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;"))


def save_xml(chunks: list[dict], output_path: str):
    lines = ['<?xml version="1.0" encoding="UTF-8"?>']
    lines.append('<knowledge_base source="CLRS_4th_Edition">')
    lines.append(f'  <metadata>')
    lines.append(f'    <total_chunks>{len(chunks)}</total_chunks>')
    lines.append(f'    <total_words>{sum(c["word_count"] for c in chunks)}</total_words>')
    lines.append(f'    <chunk_strategy>section-aware semantic chunking</chunk_strategy>')
    lines.append(f'  </metadata>')

    for c in chunks:
        lines.append(f'  <chunk id="{c["chunk_id"]}">')
        lines.append(f'    <part number="{escape_xml(str(c["part_number"]))}">{escape_xml(c["part"])}</part>')
        lines.append(f'    <chapter number="{c["chapter_number"]}">{escape_xml(c["chapter"])}</chapter>')
        lines.append(f'    <section number="{escape_xml(c["section_number"])}">{escape_xml(c["section"])}</section>')
        lines.append(f'    <pages start="{c["page_start"]}" end="{c["page_end"]}"/>')
        lines.append(f'    <content_type>{c["content_type"]}</content_type>')
        lines.append(f'    <topics>{", ".join(c["topics"])}</topics>')
        lines.append(f'    <word_count>{c["word_count"]}</word_count>')
        lines.append(f'    <text><![CDATA[{c["text"]}]]></text>')
        lines.append(f'  </chunk>')

    lines.append('</knowledge_base>')

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    size_mb = Path(output_path).stat().st_size / 1024 / 1024
    print(f"  Saved XML: {output_path} ({size_mb:.1f} MB)")


def save_summary(chunks: list[dict], output_path: str):
    lines = ["=" * 70]
    lines.append("KNOWLEDGE BASE SUMMARY")
    lines.append("=" * 70)
    lines.append(f"Total chunks: {len(chunks)}")
    lines.append(f"Total words:  {sum(c['word_count'] for c in chunks):,}")
    lines.append(f"Avg chunk:    {sum(c['word_count'] for c in chunks) // max(len(chunks), 1)} words")
    lines.append("")

    # By content type
    lines.append("─── By Content Type ───")
    type_counts = {}
    for c in chunks:
        ct = c["content_type"]
        type_counts[ct] = type_counts.get(ct, 0) + 1
    for ct, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        lines.append(f"  {ct:15s} : {count:4d} chunks")

    # By part
    lines.append("")
    lines.append("─── By Part ───")
    part_counts = {}
    for c in chunks:
        part_counts[c["part"]] = part_counts.get(c["part"], 0) + 1
    for part, count in sorted(part_counts.items()):
        lines.append(f"  {part:50s} : {count:4d} chunks")

    # By chapter
    lines.append("")
    lines.append("─── By Chapter ───")
    ch_counts = {}
    for c in chunks:
        if c["chapter_number"] > 0:
            key = f"Ch {c['chapter_number']:2d}: {c['chapter']}"
        else:
            key = f"     {c['chapter']}"
        ch_counts[key] = ch_counts.get(key, 0) + 1
    for ch, count in sorted(ch_counts.items()):
        lines.append(f"  {ch:55s} : {count:4d} chunks")

    # Top topics
    lines.append("")
    lines.append("─── Top 30 Topics (by chunk frequency) ───")
    topic_counts = {}
    for c in chunks:
        for t in c["topics"]:
            topic_counts[t] = topic_counts.get(t, 0) + 1
    for topic, count in sorted(topic_counts.items(), key=lambda x: -x[1])[:30]:
        lines.append(f"  {topic:40s} : {count:4d} chunks")

    summary = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"  Saved summary: {output_path}")
    try:
        print()
        print(summary)
    except UnicodeEncodeError:
        print(summary.encode("ascii", errors="replace").decode("ascii"))


# ═══════════════════════════════════════════════════════════════
# 7.  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    base = Path(__file__).parent
    txt_path = base / "data" / "book.txt"
    json_path = base / "data" / "knowledge_base.json"
    xml_path = base / "data" / "knowledge_base.xml"
    summary_path = base / "data" / "kb_summary.txt"

    print("=" * 70)
    print("BUILDING LABELED KNOWLEDGE BASE FROM book.txt")
    print("=" * 70)

    # Step 1: Read text
    print("\n[1/5] Reading book.txt...")
    with open(txt_path, "r", encoding="utf-8") as f:
        raw_text = f.read()
    lines = raw_text.split("\n")
    print(f"  Total lines: {len(lines)}")
    print(f"  Total chars: {len(raw_text):,}")

    # Step 2: Parse structure
    print("\n[2/5] Parsing structural elements (parts, chapters, sections)...")
    segments = parse_structure_from_lines(lines)
    print(f"  Found {len(segments)} structural segments")

    # Step 3: Chunk
    print("\n[3/5] Creating labeled chunks (target=500w, max=800w, overlap=50w)...")
    chunks = chunk_segments(segments, target_words=500, max_words=800, overlap_words=50)
    print(f"  Created {len(chunks)} raw chunks")

    # Filter out tiny chunks (TOC lines, page headers, etc.)
    min_words = 30
    chunks = [c for c in chunks if c["word_count"] >= min_words]
    # Re-assign chunk IDs
    for i, c in enumerate(chunks):
        c["chunk_id"] = i
    print(f"  After filtering (<{min_words} words): {len(chunks)} chunks")

    # Step 4: Save JSON
    print("\n[4/5] Saving knowledge base...")
    save_json(chunks, str(json_path))
    save_xml(chunks, str(xml_path))

    # Step 5: Summary
    print("\n[5/5] Generating summary...")
    save_summary(chunks, str(summary_path))

    print("\n" + "=" * 70)
    print("DONE! Knowledge base is ready for your local LLM.")
    print("=" * 70)
    print(f"\nFiles created:")
    print(f"  JSON    : {json_path}")
    print(f"  XML     : {xml_path}")
    print(f"  Summary : {summary_path}")


if __name__ == "__main__":
    main()
