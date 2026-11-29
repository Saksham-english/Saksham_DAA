# Saksham_DAA: Algorithms Teaching Assistant & Custom LLM

A comprehensive AI-driven assistant for **Design and Analysis of Algorithms (DAA)**, grounded directly in the textbook ***Introduction to Algorithms* (CLRS)**. 

This project tackles AI hallucination in algorithmic proofs and asymptotic analysis through a **dual-track architecture**:
1. **Custom Transformer from Scratch:** A PyTorch decoder-only causal language model (`SakshamDAA`) built from first principles (custom tokenizer, causal self-attention, learned embeddings, and auto-regressive training).
2. **Textbook Knowledge Base & RAG Pipeline:** A production-grade Retrieval-Augmented Generation (RAG) system running local open-weight LLMs via **Ollama**, retrieving indexed chapter excerpts with exact section citations.

---

## 📌 Architecture Overview

```
                      ┌────────────────────────────────────────┐
                      │    CLRS: Introduction to Algorithms    │
                      │               (book.pdf)               │
                      └──────────────────┬─────────────────────┘
                                         │
                 ┌───────────────────────┴────────────────────────┐
                 ▼                                                ▼
     [Track 1: Custom LLM]                            [Track 2: RAG Pipeline]
  ┌─────────────────────────────┐                  ┌─────────────────────────────┐
  │ extract_text.py & tokenizer │                  │   build_knowledge_base.py   │
  │  - Custom tokenization      │                  │  - Semantic chunking        │
  │  - 16,932 vocabulary tokens │                  │  - Labeled by Ch & Sec      │
  └──────────────┬──────────────┘                  └──────────────┬──────────────┘
                 ▼                                                ▼
  ┌─────────────────────────────┐                  ┌─────────────────────────────┐
  │      create_dataset.py      │                  │  data/knowledge_base.json   │
  │  - Context window: 128      │                  │  - Algorithm, Proof, Def    │
  │  - Next-token prediction    │                  └──────────────┬──────────────┘
  └──────────────┬──────────────┘                                 │
                 ▼                                                ▼
  ┌─────────────────────────────┐                  ┌─────────────────────────────┐
  │    model.py & train.py      │                  │   query_knowledge_base.py   │
  │  - SakshamDAA Transformer   │                  │  - BM25 / Keyword Retrieval │
  │  - Causal masking & AdamW   │                  └──────────────┬──────────────┘
  └─────────────────────────────┘                                 │
                                                                  ▼
                                                   ┌─────────────────────────────┐
                                                   │    ask_ollama.py / app.py   │
                                                   │  - Local LLM (qwen2.5 /     │
                                                   │    llama3 via Ollama)       │
                                                   │  - Grounded prompt context  │
                                                   │  - Real-time stream UI      │
                                                   └─────────────────────────────┘
```

---

## 📂 Project Structure

```
Saksham_DAA/
├── Saksham_DAA/
│   ├── app.py                      # Lightweight HTTP server & API for Web UI
│   ├── ask_ollama.py               # RAG query pipeline connected to Ollama API
│   ├── build_knowledge_base.py     # Parses textbook into structured JSON/XML chunks
│   ├── query_knowledge_base.py     # Fast BM25/keyword retrieval engine
│   ├── extract_text.py             # Extracts text from book.pdf using pypdf
│   ├── tokenizer.py                # Custom word & symbol tokenizer + vocabulary
│   ├── create_dataset.py           # Generates block-size-128 token sequence tensors
│   ├── model.py                    # PyTorch SakshamDAA causal Transformer architecture
│   ├── train.py                    # Model training loop (AdamW + CrossEntropyLoss)
│   ├── test_model.py               # Evaluates auto-regressive text generation
│   ├── data/
│   │   ├── book.pdf                # Reference textbook (CLRS)
│   │   ├── knowledge_base.json     # Indexed textbook chunks with metadata
│   │   ├── tokenizer.json          # Vocabulary mapping (16,932 tokens)
│   │   └── training_data.pt        # Serialized PyTorch training tensors
│   └── static/
│       ├── index.html              # Modern, responsive chat interface
│       ├── app.js                  # Frontend client logic & streaming handler
│       └── style.css               # Clean typography and UI styling
├── build_script_pdf.py             # Generates the 5-minute video presentation PDF
├── Saksham_DAA_Presentation_Script.pdf # Ready-to-print 5-minute video script
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore patterns
└── README.md                       # Project documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites
- **Python 3.10+**
- **Ollama**: Download and install from [ollama.com](https://ollama.com/download)

### 2. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/Saksham-english/Saksham_DAA.git
cd Saksham_DAA
pip install -r requirements.txt
```

### 3. Setup Ollama
Pull your preferred local model (e.g., `qwen2.5:3b` or `llama3`):
```bash
ollama pull qwen2.5:3b
```
Ensure Ollama is running in the background (default port `11434`).

### 4. Run the Web Application
```bash
cd Saksham_DAA
python app.py
```
Open your browser and navigate to:
```
http://localhost:8000
```

---

## 🔬 Key Components

### Track 1: Custom PyTorch Transformer (`model.py`)
- **Architecture:** Decoder-only Transformer (`SakshamDAA`)
- **Context Length:** 128 tokens
- **Attention:** Multi-head self-attention with causal upper-triangular masking to enforce auto-regressive generation
- **Embeddings:** Learned token embeddings + learned positional embeddings
- **Regularization:** Layer Normalization & Dropout

### Track 2: RAG Pipeline with Ollama (`ask_ollama.py`)
- **Knowledge Base:** Over 3.5 MB of indexed textbook content structured by Chapter, Section, and Type (`algorithm`, `proof`, `definition`, `exercise`).
- **Retrieval Engine:** Custom BM25 search with optional chapter-filtering and content-type constraints.
- **Local Generation:** Streams grounded answers directly from local Ollama instances with section citations (e.g., `Sec 7.1`, `Sec 24.3`).

---

## 🎬 5-Minute Video Presentation

A comprehensive presentation guide and timed script are included:
- **PDF Document:** [`Saksham_DAA_Presentation_Script.pdf`](Saksham_DAA_Presentation_Script.pdf)
- **Breakdown:**
  - `0:00 - 0:45`: Hook & Project Goals
  - `0:45 - 2:00`: Custom Transformer Architecture from Scratch
  - `2:00 - 3:15`: Knowledge Base & RAG Pipeline with Ollama
  - `3:15 - 4:30`: Live Interactive Web Demonstration
  - `4:30 - 5:00`: Key Takeaways & Future Scope

---

## 👨‍💻 Author
- **Saksham** ([@Saksham-english](https://github.com/Saksham-english))
- Email: rahulkaushil01@gmail.com
