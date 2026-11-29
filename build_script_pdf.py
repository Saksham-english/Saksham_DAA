"""
build_script_pdf.py
===================
Generates a professional, multi-page PDF document for the
5-Minute Saksham_DAA Video Presentation Script.
Uses pure Python with standard PDF 1.4 specification and WinAnsiEncoding.
"""

import sys
from pathlib import Path


class PDFBuilder:
    def __init__(self, filename="Saksham_DAA_Presentation_Script.pdf"):
        self.filename = filename
        self.width = 595.28  # A4 width
        self.height = 841.89  # A4 height
        self.margin_left = 45.0
        self.margin_right = 45.0
        self.margin_top = 45.0
        self.margin_bottom = 45.0
        self.usable_width = self.width - self.margin_left - self.margin_right

        self.pages = []  # list of byte streams
        self.current_ops = []
        self.y = self.height - self.margin_top

    def new_page(self):
        if self.current_ops:
            self.pages.append("".join(self.current_ops))
            self.current_ops = []
        self.y = self.height - self.margin_top

    def finish(self):
        if self.current_ops:
            self.pages.append("".join(self.current_ops))
            self.current_ops = []

    def check_space(self, required_height):
        """If required height doesn't fit on current page, start a new page."""
        if self.y - required_height < self.margin_bottom:
            self.new_page()

    # --- Low level PDF graphics operators ---

    def set_color_rgb(self, r, g, b, stroke=False):
        op = "G" if stroke else "g"
        self.current_ops.append(f"{r:.3f} {g:.3f} {b:.3f} {'RG' if stroke else 'rg'}\n")

    def draw_rect(self, x, y, w, h, fill_rgb=None, stroke_rgb=None, line_width=1):
        if fill_rgb:
            self.set_color_rgb(*fill_rgb, stroke=False)
        if stroke_rgb:
            self.set_color_rgb(*stroke_rgb, stroke=True)
            self.current_ops.append(f"{line_width} w\n")

        self.current_ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re\n")
        if fill_rgb and stroke_rgb:
            self.current_ops.append("B\n")
        elif fill_rgb:
            self.current_ops.append("f\n")
        elif stroke_rgb:
            self.current_ops.append("S\n")

    def draw_line(self, x1, y1, x2, y2, stroke_rgb=(0.8, 0.8, 0.8), line_width=1):
        self.set_color_rgb(*stroke_rgb, stroke=True)
        self.current_ops.append(f"{line_width} w {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S\n")

    def sanitize_text(self, text):
        replacements = {
            "—": " -- ",
            "–": "-",
            "“": '"',
            "”": '"',
            "‘": "'",
            "’": "'",
            "•": "*",
            "∑": "[E]",
            "…": "...",
            "\u2211": "Sigma",
            "≥": ">=",
            "≤": "<=",
            "≠": "!=",
            "→": "->",
        }
        for k, v in replacements.items():
            text = text.replace(k, v)
        # Escape PDF string chars
        text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        return text

    def draw_text(self, text, x, y, font="F1", size=10, rgb=(0, 0, 0)):
        safe = self.sanitize_text(text)
        self.set_color_rgb(*rgb, stroke=False)
        self.current_ops.append(
            f"BT /{font} {size} Tf {x:.2f} {y:.2f} Td ({safe}) Tj ET\n"
        )

    def wrap_text(self, text, max_chars):
        words = text.split(" ")
        lines = []
        cur_line = []
        cur_len = 0
        for w in words:
            if "\n" in w:
                parts = w.split("\n")
                for idx, part in enumerate(parts):
                    if idx > 0:
                        lines.append(" ".join(cur_line))
                        cur_line = []
                        cur_len = 0
                    if cur_len + len(part) + 1 <= max_chars:
                        cur_line.append(part)
                        cur_len += len(part) + 1
                    else:
                        lines.append(" ".join(cur_line))
                        cur_line = [part]
                        cur_len = len(part)
            else:
                if cur_len + len(w) + 1 <= max_chars:
                    cur_line.append(w)
                    cur_len += len(w) + 1
                else:
                    lines.append(" ".join(cur_line))
                    cur_line = [w]
                    cur_len = len(w)
        if cur_line:
            lines.append(" ".join(cur_line))
        return lines

    # --- High level layout components ---

    def add_header_banner(self):
        banner_height = 80
        x = self.margin_left
        y = self.y - banner_height

        # Gradient-like background
        self.draw_rect(x, y, self.usable_width, banner_height, fill_rgb=(0.08, 0.15, 0.28))
        self.draw_rect(x, y, 6, banner_height, fill_rgb=(0.20, 0.50, 0.95))

        # Title text
        self.draw_text("PROJECT DEMONSTRATION SCRIPT", x + 16, y + 54, font="F2", size=9, rgb=(0.60, 0.78, 1.0))
        self.draw_text("Saksham_DAA: 5-Minute Video Script", x + 16, y + 32, font="F2", size=17, rgb=(1.0, 1.0, 1.0))
        self.draw_text("PyTorch Transformer from Scratch + CLRS Knowledge Base RAG with Ollama", x + 16, y + 14, font="F3", size=9.5, rgb=(0.85, 0.90, 0.98))

        self.y = y - 18

    def add_meta_cards(self):
        card_h = 36
        w = (self.usable_width - 20) / 3
        y = self.y - card_h

        cards = [
            ("TOTAL DURATION", "5:00 Minutes (300 sec)", (0.1, 0.5, 0.3)),
            ("TARGET AUDIENCE", "Faculty & Evaluators", (0.2, 0.4, 0.8)),
            ("DELIVERY STYLE", "Technical & Hands-On", (0.5, 0.2, 0.6)),
        ]

        for i, (label, val, accent) in enumerate(cards):
            cx = self.margin_left + i * (w + 10)
            self.draw_rect(cx, y, w, card_h, fill_rgb=(0.96, 0.97, 0.99), stroke_rgb=(0.85, 0.88, 0.92), line_width=1)
            self.draw_rect(cx, y, 4, card_h, fill_rgb=accent)
            self.draw_text(label, cx + 10, y + 22, font="F2", size=7.5, rgb=(0.4, 0.45, 0.55))
            self.draw_text(val, cx + 10, y + 9, font="F2", size=9.5, rgb=(0.1, 0.15, 0.25))

        self.y = y - 16

    def add_timing_table(self):
        self.check_space(110)
        table_y = self.y
        headers = [("ACT / TOPIC", 210), ("TIMESTAMP", 85), ("DURATION", 65), ("CORE GOAL", 145)]
        
        # Header row
        cur_x = self.margin_left
        row_h = 18
        self.draw_rect(cur_x, table_y - row_h, self.usable_width, row_h, fill_rgb=(0.15, 0.22, 0.35))
        for name, width in headers:
            self.draw_text(name, cur_x + 6, table_y - row_h + 5, font="F2", size=7.5, rgb=(1, 1, 1))
            cur_x += width
        
        rows = [
            ("Act 1: Hook & High-Level Overview", "0:00 - 0:45", "45 sec", "Motivation & dual-track architecture"),
            ("Act 2: Custom PyTorch Transformer", "0:45 - 2:00", "75 sec", "Tokenization, attention & causal mask"),
            ("Act 3: Knowledge Base & Ollama RAG", "2:00 - 3:15", "75 sec", "BM25 retrieval & hallucination removal"),
            ("Act 4: Live Interactive Web Demo", "3:15 - 4:30", "75 sec", "Real-time query, citations & UI features"),
            ("Act 5: Conclusion & Future Scope", "4:30 - 5:00", "30 sec", "Key milestones & fine-tuning roadmap"),
        ]

        y_ptr = table_y - row_h
        for idx, (act, time_str, dur, goal) in enumerate(rows):
            row_y = y_ptr - row_h
            bg = (0.98, 0.99, 1.0) if idx % 2 == 0 else (0.93, 0.95, 0.98)
            self.draw_rect(self.margin_left, row_y, self.usable_width, row_h, fill_rgb=bg, stroke_rgb=(0.85, 0.88, 0.92), line_width=0.5)
            
            cur_x = self.margin_left
            self.draw_text(act, cur_x + 6, row_y + 5, font="F2", size=8, rgb=(0.12, 0.18, 0.28))
            cur_x += headers[0][1]
            self.draw_text(time_str, cur_x + 6, row_y + 5, font="F2", size=8, rgb=(0.15, 0.40, 0.85))
            cur_x += headers[1][1]
            self.draw_text(dur, cur_x + 6, row_y + 5, font="F1", size=8, rgb=(0.25, 0.30, 0.40))
            cur_x += headers[2][1]
            self.draw_text(goal, cur_x + 6, row_y + 5, font="F1", size=8, rgb=(0.20, 0.25, 0.35))
            y_ptr = row_y

        self.y = y_ptr - 18

    def add_section_header(self, act_num, title, timestamp, duration):
        h = 24
        self.check_space(h + 60)
        y = self.y - h

        # Bar background
        self.draw_rect(self.margin_left, y, self.usable_width, h, fill_rgb=(0.91, 0.94, 0.99), stroke_rgb=(0.75, 0.82, 0.92), line_width=1)
        self.draw_rect(self.margin_left, y, 4, h, fill_rgb=(0.15, 0.40, 0.90))

        # Act & Title
        title_str = f"ACT {act_num}: {title.upper()}"
        self.draw_text(title_str, self.margin_left + 12, y + 7, font="F2", size=9.5, rgb=(0.10, 0.18, 0.35))

        # Timestamp badge on right
        badge = f"{timestamp} ({duration})"
        self.draw_text(badge, self.margin_left + self.usable_width - 120, y + 7, font="F2", size=8.5, rgb=(0.15, 0.45, 0.85))

        self.y = y - 10

    def add_screen_action_box(self, actions):
        """Draws the 'WHAT TO SHOW ON SCREEN' box."""
        line_h = 13
        box_h = len(actions) * line_h + 20
        self.check_space(box_h)
        y = self.y - box_h

        # Light cyan/blue background
        self.draw_rect(self.margin_left, y, self.usable_width, box_h, fill_rgb=(0.95, 0.98, 1.0), stroke_rgb=(0.70, 0.85, 0.95), line_width=1)
        self.draw_text("[SCREEN CUE] WHAT TO SHOW ON SCREEN:", self.margin_left + 10, y + box_h - 13, font="F2", size=8, rgb=(0.02, 0.45, 0.70))

        for idx, act in enumerate(actions):
            line_y = y + box_h - 26 - idx * line_h
            self.draw_text(f"* {act}", self.margin_left + 14, line_y, font="F3", size=8.5, rgb=(0.15, 0.25, 0.38))

        self.y = y - 10

    def add_speech_box(self, paragraphs):
        """Draws the 'WHAT TO SAY' block with verbatim script."""
        # Calculate height required
        wrapped_paras = []
        total_lines = 0
        max_chars = 92

        for p in paragraphs:
            lines = self.wrap_text(p, max_chars)
            wrapped_paras.append(lines)
            total_lines += len(lines)

        line_h = 13
        box_h = total_lines * line_h + len(paragraphs) * 6 + 22
        
        # If it doesn't fit on this page, break paragraphs across pages
        self.check_space(min(box_h, 150))
        
        # Header
        self.draw_text("[SPOKEN SCRIPT] WHAT TO SAY (VERBATIM):", self.margin_left, self.y - 10, font="F2", size=8, rgb=(0.20, 0.35, 0.20))
        self.y -= 16

        for lines in wrapped_paras:
            p_height = len(lines) * line_h + 8
            self.check_space(p_height)
            
            # Draw left vertical quote bar
            q_y = self.y - p_height
            self.draw_rect(self.margin_left, q_y + 2, 3, p_height - 4, fill_rgb=(0.25, 0.65, 0.35))
            
            for l_idx, line in enumerate(lines):
                text_y = self.y - 10 - l_idx * line_h
                self.draw_text(line, self.margin_left + 12, text_y, font="F1", size=8.8, rgb=(0.10, 0.12, 0.16))

            self.y -= p_height

        self.y -= 8

    def add_checklist_box(self, items):
        self.check_space(95)
        h = len(items) * 14 + 20
        y = self.y - h
        self.draw_rect(self.margin_left, y, self.usable_width, h, fill_rgb=(0.98, 0.97, 0.94), stroke_rgb=(0.90, 0.85, 0.70), line_width=1)
        self.draw_text("[PRE-FLIGHT CHECKLIST] BEFORE HITTING RECORD:", self.margin_left + 10, y + h - 13, font="F2", size=8, rgb=(0.60, 0.40, 0.05))

        for idx, item in enumerate(items):
            line_y = y + h - 25 - idx * 14
            self.draw_text(f"[ ]  {item}", self.margin_left + 14, line_y, font="F1", size=8.5, rgb=(0.25, 0.20, 0.10))

        self.y = y - 14

    def add_page_decorations(self):
        """Adds footers and running headers across all pages."""
        total = len(self.pages)
        for i in range(total):
            page_ops = [self.pages[i]]
            # Footer rule
            y_foot = self.margin_bottom - 12
            page_ops.append(
                f"0.82 0.85 0.90 RG 0.75 w {self.margin_left:.2f} {y_foot + 10:.2f} m {self.margin_left + self.usable_width:.2f} {y_foot + 10:.2f} l S\n"
            )
            # Left footer
            page_ops.append(
                f"BT /F1 7.5 Tf 0.4 0.45 0.55 rg {self.margin_left:.2f} {y_foot:.2f} Td (Saksham_DAA  --  5-Minute Presentation Video Script) Tj ET\n"
            )
            # Right footer
            p_text = f"Page {i + 1} of {total}"
            p_x = self.margin_left + self.usable_width - 50
            page_ops.append(
                f"BT /F2 7.5 Tf 0.2 0.4 0.8 rg {p_x:.2f} {y_foot:.2f} Td ({p_text}) Tj ET\n"
            )
            self.pages[i] = "".join(page_ops)

    def write_pdf(self):
        self.finish()
        self.add_page_decorations()

        # Build standard PDF structures
        # Objects:
        # 1: Catalog
        # 2: Pages
        # 3..3+N-1: Page objects
        # Font objects: F1 (Helvetica), F2 (Helvetica-Bold), F3 (Helvetica-Oblique)
        # Content stream objects
        num_pages = len(self.pages)
        catalog_id = 1
        pages_id = 2
        
        f1_id = 3
        f2_id = 4
        f3_id = 5

        first_page_obj_id = 6
        first_stream_obj_id = first_page_obj_id + num_pages

        objects = {}

        # Fonts
        objects[f1_id] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
        objects[f2_id] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
        objects[f3_id] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>"

        # Catalog
        objects[catalog_id] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("latin1")

        # Pages collection
        kids = " ".join([f"{first_page_obj_id + i} 0 R" for i in range(num_pages)])
        objects[pages_id] = f"<< /Type /Pages /Kids [{kids}] /Count {num_pages} >>".encode("latin1")

        # Page and Stream objects
        for i in range(num_pages):
            p_id = first_page_obj_id + i
            s_id = first_stream_obj_id + i
            content_bytes = self.pages[i].encode("latin1", errors="replace")

            objects[p_id] = (
                f"<< /Type /Page /Parent {pages_id} 0 R "
                f"/MediaBox [0 0 {self.width:.2f} {self.height:.2f}] "
                f"/Resources << /Font << /F1 {f1_id} 0 R /F2 {f2_id} 0 R /F3 {f3_id} 0 R >> >> "
                f"/Contents {s_id} 0 R >>"
            ).encode("latin1")

            stream_header = f"<< /Length {len(content_bytes)} >>\nstream\n".encode("latin1")
            stream_footer = b"\nendstream"
            objects[s_id] = stream_header + content_bytes + stream_footer

        # Assemble file & calculate xref table
        total_objs = len(objects) + 1  # 0 is null object
        offsets = {}
        
        pdf_data = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")

        for oid in range(1, total_objs):
            offsets[oid] = len(pdf_data)
            pdf_data.extend(f"{oid} 0 obj\n".encode("latin1"))
            pdf_data.extend(objects[oid])
            pdf_data.extend(b"\nendobj\n")

        xref_pos = len(pdf_data)
        pdf_data.extend(f"xref\n0 {total_objs}\n".encode("latin1"))
        pdf_data.extend(b"0000000000 65535 f \n")
        for oid in range(1, total_objs):
            pdf_data.extend(f"{offsets[oid]:010d} 00000 n \n".encode("latin1"))

        pdf_data.extend(
            f"trailer\n<< /Size {total_objs} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n".encode("latin1")
        )

        with open(self.filename, "wb") as f:
            f.write(pdf_data)

        print(f"Generated PDF: {self.filename} ({len(pdf_data):,} bytes, {num_pages} pages)")


def build():
    pdf = PDFBuilder("Saksham_DAA_Presentation_Script.pdf")

    # --- PAGE 1 ---
    pdf.add_header_banner()
    pdf.add_meta_cards()

    pdf.add_checklist_box([
        "Terminal 1: Start Ollama service (ollama list, verify qwen2.5:3b or llama3 is available).",
        "Terminal 2: Launch the web app (cd Saksham_DAA; python app.py -> runs on http://localhost:8000).",
        "Browser: Open http://localhost:8000 in Chrome/Edge; ensure top bar reads 'connected'.",
        "VS Code: Pin tabs for tokenizer.py, create_dataset.py, model.py, and ask_ollama.py.",
    ])

    pdf.add_timing_table()

    # --- ACT 1 ---
    pdf.add_section_header(1, "Hook & Project Overview", "0:00 - 0:45", "45s")
    pdf.add_screen_action_box([
        "Show the web browser with http://localhost:8000 open (Saksham_DAA header visible).",
        "Keep the mouse steady, show the clean UI and textbook subtitle."
    ])
    pdf.add_speech_box([
        'Hello everyone. Welcome to the demonstration of Saksham_DAA, an AI teaching assistant built specifically for the Design and Analysis of Algorithms (DAA), grounded directly in the definitive textbook: Introduction to Algorithms (CLRS).',
        'Standard large language models often struggle with rigorous algorithmic queries -- they hallucinate loop invariants, confuse asymptotic bounds, or output broken pseudocode. In this project, I addressed this problem through two complementary tracks:',
        'First: Engineering a custom Transformer language model from scratch in PyTorch to understand textbook tokenization, causal self-attention, and auto-regressive training.',
        'Second: Designing a high-precision Retrieval-Augmented Generation (RAG) system using local LLMs through Ollama, ensuring every response is strictly factual, verified, and backed by textbook citations.'
    ])

    # --- ACT 2 ---
    pdf.add_section_header(2, "Custom Transformer from Scratch", "0:45 - 2:00", "75s")
    pdf.add_screen_action_box([
        "Switch to VS Code. Show tokenizer.py, highlighting the 16,932 vocabulary creation.",
        "Switch tab to create_dataset.py, showing block_size = 128 and tensor construction.",
        "Switch to model.py, slowly scrolling past SelfAttention with the causal mask and SakshamDAA class."
    ])
    pdf.add_speech_box([
        'We begin with the foundational engineering. In extract_text.py, we extracted the clean text from the CLRS PDF.',
        'In tokenizer.py, instead of using a pre-packaged library, I built a custom word and punctuation tokenizer tailored to algorithmic terminology and mathematical operators. This built a vocabulary of over 16,900 tokens, including special tokens like PAD, UNK, BOS, and EOS.',
        'In create_dataset.py, we formatted the tokenized textbook into paired input and target sequences using a 128-token sliding context window for next-token prediction, saving the training tensors.',
        'Here in model.py is our neural network architecture: SakshamDAA. It is a custom decoder-only Transformer built in PyTorch.',
        'Notice our self-attention module: it applies a causal upper-triangular mask to guarantee the auto-regressive property -- tokens can only attend to previous positions, never future ones. Combined with learned positional embeddings, feedforward blocks, and layer normalization, this forms our complete generative model, trained using AdamW and cross-entropy loss in train.py.'
    ])

    # --- ACT 3 ---
    pdf.add_section_header(3, "Knowledge Base & Ollama RAG", "2:00 - 3:15", "75s")
    pdf.add_screen_action_box([
        "In VS Code, briefly open build_knowledge_base.py and show knowledge_base.json.",
        "Switch to ask_ollama.py, pointing out the SYSTEM_PROMPT and _request() Ollama API call."
    ])
    pdf.add_speech_box([
        'While building a Transformer from scratch gives complete architectural transparency, mastering complex proofs and multi-step algorithm design requires billions of parameters.',
        'To achieve production-grade academic accuracy, we built Phase 2: Retrieval-Augmented Generation.',
        'In build_knowledge_base.py, we indexed the textbook into semantically structured chunks tagged with Chapter numbers, Section names, and Content Types such as algorithm, proof, or definition.',
        'In ask_ollama.py, when a user asks a question, our query engine uses BM25 relevance ranking to find the top matching textbook excerpts and injects them into an instruction-tuned system prompt.',
        'We then connect to Ollama running locally -- executing models like Qwen 2.5 or Llama 3 entirely offline. This eliminates API latency, safeguards privacy, and strictly bounds model generation to the textbook content.'
    ])

    # --- ACT 4 ---
    pdf.add_section_header(4, "Live Web Demonstration", "3:15 - 4:30", "75s")
    pdf.add_screen_action_box([
        "Switch to browser (http://localhost:8000). Click 'Settings' to show model and chapter dropdowns.",
        "Click the suggestion button: 'Explain the partition step of quicksort'.",
        "Watch the real-time stream; point the cursor at the Section 7.1 citation.",
        "Type a second question: 'How does Dijkstra algorithm work and when does it fail?' and hit Send."
    ])
    pdf.add_speech_box([
        'Now let us see the full system in action through our custom web interface.',
        'Under the Settings drawer, we can switch between local Ollama models, adjust the number of context chunks retrieved, or isolate queries to specific chapters.',
        'Let us ask a core algorithm question: Explain the partition step of quicksort.',
        'Notice how the response streams instantly in real-time. Instead of generic pseudocode, it specifically presents the Lomuto partition algorithm from CLRS, explains the loop invariants, and explicitly cites Chapter 7, Section 7.1.',
        'Now let us test an edge case: How does Dijkstra algorithm work and when does it fail? The assistant immediately explains the greedy choice property, references min-priority queues, and correctly highlights why negative edge weights break the relaxation property, again citing Section 24.3.'
    ])

    # --- ACT 5 ---
    pdf.add_section_header(5, "Conclusion & Future Scope", "4:30 - 5:00", "30s")
    pdf.add_screen_action_box([
        "Return to the main overview, showing the full system stack (codebase + browser)."
    ])
    pdf.add_speech_box([
        'To wrap up, Saksham_DAA demonstrates two vital sides of AI development:',
        'First, deep foundational mastery by implementing a PyTorch Transformer architecture, custom tokenization, and causal attention from scratch.',
        'Second, practical engineering by building a structured knowledge base and local RAG pipeline with Ollama to eradicate hallucinations and deliver verified academic assistance.',
        'Future work includes fine-tuning lightweight quantized models directly on our algorithm QA pairs and integrating LaTeX mathematical rendering. Thank you!'
    ])

    pdf.write_pdf()


if __name__ == "__main__":
    build()
