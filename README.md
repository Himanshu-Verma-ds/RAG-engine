# RAG Engine

A modular **Retrieval-Augmented Generation** backend with a built-in web UI.

Drop documents (PDF / DOCX / TXT / Markdown) into a folder, and the engine
chunks them, embeds them with **Google Gemini**, and stores the vectors in a
free local **Chroma** database. Questions are answered by combining
**hybrid retrieval** (BM25 lexical + dense semantic search), a
**cross-encoder reranker** (FlashRank), and Gemini — with **inline citations**
back to the source document and page/section. The model is also free to draw on
its **own general knowledge**, and is prompted to flag clearly when it does so.

Documents are **chunked once and persisted**: on restart, unchanged files are
skipped, changed files are re-embedded, and deleted files are pruned — so you
never pay to re-embed the same content twice.

---

## Table of contents

1. [Features](#features)
2. [How it works](#how-it-works)
   - [Ingestion flow](#1-ingestion-flow-chunk--embed--persist)
   - [Retrieval flow](#2-retrieval-flow-hybrid--rerank)
   - [Answer flow](#3-answer-flow-rag)
3. [Project structure](#project-structure)
4. [Setup](#setup)
5. [Running it](#running-it)
6. [Using the web UI](#using-the-web-ui)
7. [API reference](#api-reference)
8. [How prechunking & persistence work](#how-prechunking--persistence-work)
9. [Configuration reference](#configuration-reference)
10. [Troubleshooting](#troubleshooting)

---

## Features

- **Multi-format ingestion** — PDF (page-aware), DOCX/DOC, TXT, Markdown.
- **Hybrid search** — BM25 lexical retriever fused with Chroma dense-vector
  search via an `EnsembleRetriever` (Reciprocal Rank Fusion). Lexical search
  nails exact terms, codes, and names; semantic search handles paraphrase and
  meaning.
- **Reranking** — a FlashRank cross-encoder re-scores the fused candidate pool
  and keeps only the most relevant passages. Fully optional and degrades
  gracefully if FlashRank isn't installed.
- **Grounded answers with citations** — every answer carries `[n]` markers that
  map to a source list with **document name + page/section + snippet**.
- **Document + internal knowledge** — the LLM grounds on retrieved passages and
  may add its own general knowledge, but is instructed to flag that and to never
  fabricate citations.
- **Free, local, persistent vector store** — Chroma on disk. Chunk once, reuse
  forever; smart re-sync on changes.
- **Gemini via LangChain** — `langchain-google-genai` for both chat and
  embeddings.
- **Config via `.env`** — every knob (models, chunk sizes, fusion weights,
  rerank depth, server) is environment-driven with `python-dotenv`.
- **Modular code** — clean separation of ingestion / retrieval / RAG / API.
- **Built-in frontend** — a no-build-step HTML/CSS/JS UI for uploading,
  browsing the corpus, and asking questions with clickable citations.

---

## How it works

Three pipelines, each isolated in its own package.

### 1. Ingestion flow (chunk → embed → persist)

```
  data/documents/*.pdf,.docx,.txt,.md
              │
              ▼
     ┌─────────────────┐     loaders.py
     │  load_document  │     PyPDFLoader / Docx2txtLoader / TextLoader
     └─────────────────┘     → normalises metadata (source=file name,
              │                 page = 1-indexed)
              ▼
     ┌─────────────────┐     chunking.py
     │ chunk_documents │     RecursiveCharacterTextSplitter
     └─────────────────┘     (size=1000, overlap=150, add_start_index)
              │
              ▼
     ┌─────────────────┐     ingest.py
     │  sha256 + diff  │     hash each file, compare against manifest.json
     │  vs. manifest   │     • unchanged → skip
     └─────────────────┘     • changed   → delete old chunk ids, re-embed
              │              • deleted   → prune chunk ids from store
              ▼
     ┌─────────────────┐     vectorstore.py  (Gemini embeddings)
     │  Chroma.add     │     deterministic ids: "{file}::chunk{i}"
     │  (persisted)    │     → data/vectorstore/  (on disk)
     └─────────────────┘
```

Ingestion is triggered on startup (`AUTO_INGEST_ON_STARTUP=true`), whenever a
file is uploaded through the UI/API, or on demand via `POST /api/ingest`.

### 2. Retrieval flow (hybrid → rerank)

```
                         user question
                              │
              ┌───────────────┴───────────────┐
              ▼                                ▼
     ┌─────────────────┐              ┌─────────────────┐
     │  BM25Retriever  │              │  Chroma vectors │
     │  (lexical, k)   │              │  (semantic, k)  │
     └─────────────────┘              └─────────────────┘
              │                                │
              └───────────────┬────────────────┘
                              ▼
                  ┌───────────────────────┐    hybrid.py
                  │   EnsembleRetriever    │    RRF fusion
                  │  (bm25=0.4, sem=0.6)   │
                  └───────────────────────┘
                              │  candidate pool
                              ▼
                  ┌───────────────────────┐    rerank.py
                  │ FlashRank cross-encoder│    ContextualCompressionRetriever
                  │   keep top RERANK_TOP_N│    (optional, graceful fallback)
                  └───────────────────────┘
                              │  final passages
                              ▼
                        RAG engine
```

### 3. Answer flow (RAG)

```
   final passages ── format with [1],[2],… markers ──┐
                                                      ▼
                          ┌──────────────────────────────────┐   engine.py
   question ───────────▶ │   prompt (system + human)          │   prompts.py
                          │   "ground in passages, cite [n],   │
                          │    you MAY use general knowledge    │
                          │    but flag it, never fabricate"    │
                          └──────────────────────────────────┘
                                          │
                                          ▼
                              ChatGoogleGenerativeAI (Gemini)
                                          │
                                          ▼
                  ┌──────────────────────────────────────────┐
                  │ answer: str                                │
                  │ sources: [{index, document, location,      │
                  │            snippet, score}]                 │
                  │ used_documents: bool                        │
                  └──────────────────────────────────────────┘
```

If the corpus is empty, the engine answers transparently from Gemini's general
knowledge alone and sets `used_documents=false`.

---

## Project structure

```
rag_engine/
├── run.py                     # Launcher: `python run.py` → uvicorn
├── requirements.txt           # Python dependencies
├── pyproject.toml             # Packaging (installs a `rag-engine` command)
├── .env.example               # Copy to .env and fill in
├── .gitignore
├── README.md
│
├── app/
│   ├── __init__.py
│   ├── config.py              # dotenv → frozen Settings (the ONLY env reader)
│   ├── logging_config.py      # Console logging setup
│   ├── models.py              # Pydantic request/response schemas
│   ├── main.py                # FastAPI app, routes, static-frontend mount
│   │
│   ├── ingestion/
│   │   ├── loaders.py         # PDF/DOCX/TXT/MD → Documents (+ metadata)
│   │   ├── chunking.py        # RecursiveCharacterTextSplitter
│   │   └── ingest.py          # manifest, hashing, sync, prune, CLI
│   │
│   ├── retrieval/
│   │   ├── vectorstore.py     # Gemini embeddings + Chroma singletons
│   │   ├── hybrid.py          # BM25 + semantic → EnsembleRetriever
│   │   └── rerank.py          # FlashRank reranker (optional)
│   │
│   └── rag/
│       ├── prompts.py         # System + human prompt templates
│       └── engine.py          # retrieve → rerank → ground → Gemini
│
├── frontend/
│   ├── index.html             # UI markup
│   ├── style.css              # "research-desk" editorial-technical theme
│   └── app.js                 # Upload, list, query, citation chips
│
└── data/
    ├── documents/             # ← put / upload your source files here
    └── vectorstore/           # ← Chroma persists embeddings + manifest here
```

**Design note:** `config.py` is the single source of truth for settings — it's
the only module that reads `os.environ`. Everything else calls
`get_settings()`, so configuration stays consistent and testable.

---

## Setup

**Prerequisites:** Python 3.10+ and a Google Gemini API key
(free tier at <https://aistudio.google.com/app/apikey>).

```bash
# 1. From the project root, create your environment file
cp .env.example .env

# 2. Open .env and paste your key
#    GOOGLE_API_KEY=AIza...

# 3. Install dependencies (a virtualenv is recommended)
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

That's it. Everything else in `.env` has sensible defaults.

> **Reranking is optional.** `flashrank` is in `requirements.txt`, but if it (or
> its ONNX runtime) fails to install on your platform, the engine logs a warning
> and runs without reranking — hybrid search still works. To disable it
> explicitly, set `RERANKER_ENABLED=false`.

---

## Running it

```bash
python run.py
```

Then open:

- **Web UI** → <http://localhost:8000>
- **Swagger / OpenAPI docs** → <http://localhost:8000/docs>

On startup the engine ingests anything already sitting in `data/documents/`
(unless you set `AUTO_INGEST_ON_STARTUP=false`).

You can also ingest from the command line without starting the server:

```bash
python -m app.ingestion.ingest
```

---

## Using the web UI

1. **Add documents** — drag-and-drop (or click) into the upload panel. Files are
   saved to `data/documents/`, chunked, embedded, and indexed immediately.
2. **Review the corpus** — the sidebar lists indexed documents and live stats
   (document count, chunk count). Remove any document with one click.
3. **Ask** — type a question and submit. The answer renders with inline `[n]`
   citation chips; click a chip to jump to the matching source card showing the
   document name, page/section, and the exact passage used.

---

## API reference

All endpoints are under `/api`. Interactive docs at `/docs`.

### `GET /api/health`
Liveness + readiness. Reports whether a Gemini key is configured and how many
chunks are indexed.
```json
{ "status": "ok", "api_key_configured": true, "indexed_chunks": 128 }
```

### `POST /api/upload`  *(multipart/form-data)*
Upload one document. It's saved to `DOCUMENTS_DIR`, then chunked + embedded.
```bash
curl -F "file=@handbook.pdf" http://localhost:8000/api/upload
```
```json
{ "file": "handbook.pdf", "status": "added", "chunks": 42 }
```

### `POST /api/ingest`
Re-sync the whole documents folder (add new, re-embed changed, prune deleted).
```json
{ "results": [ { "file": "handbook.pdf", "status": "added", "chunks": 42 } ],
  "total_documents": 1, "total_chunks": 42 }
```

### `GET /api/documents`
List indexed documents with chunk counts and ingest timestamps.

### `DELETE /api/documents/{file_name}`
Remove a document's file and its chunks from the store.
```json
{ "file": "handbook.pdf", "removed": true }
```

### `POST /api/query`
Ask a question.

Request:
```json
{ "question": "What is the capital reserve requirement?", "top_k": 4 }
```
`top_k` is optional and capped at `RERANK_TOP_N`.

Response:
```json
{
  "answer": "The capital reserve ratio must stay above 8% [1]. More broadly, such floors exist to absorb unexpected losses (general knowledge).",
  "sources": [
    { "index": 1, "document": "handbook.pdf", "location": "page 3",
      "snippet": "The capital reserve ratio must remain above 8 percent…",
      "score": 0.97 }
  ],
  "used_documents": true
}
```

---

## How prechunking & persistence work

The engine keeps a **`manifest.json`** inside `VECTORSTORE_DIR` that records, for
every ingested file:

- a **SHA-256 hash** of the file's bytes,
- the **deterministic chunk ids** it produced (`"{file_name}::chunk{i}"`),
- the **chunk count** and an **ingest timestamp**.

On every ingest/sync pass:

| File state on disk         | Action                                                 |
|----------------------------|--------------------------------------------------------|
| New (not in manifest)      | Chunk → embed → add to Chroma → record in manifest     |
| Unchanged (hash matches)   | **Skipped** — no re-embedding, no API cost             |
| Changed (hash differs)     | Delete old chunk ids → re-chunk → re-embed → update    |
| Deleted from folder        | Prune its chunk ids from Chroma and the manifest       |

Because embeddings live in Chroma's on-disk store and ids are deterministic,
restarts are cheap and idempotent. The **BM25 lexical index** is rebuilt
in-memory from the persisted Chroma chunks on each refresh, so it always mirrors
the current corpus without any extra storage.

---

## Configuration reference

Everything below is read from `.env` (see `.env.example`).

| Variable | Default | What it does |
|---|---|---|
| `GOOGLE_API_KEY` | *(required)* | Gemini API key. |
| `GEMINI_CHAT_MODEL` | `gemini-2.0-flash` | Chat model for answers. |
| `GEMINI_EMBEDDING_MODEL` | `models/text-embedding-004` | Embedding model. |
| `LLM_TEMPERATURE` | `0.2` | Generation temperature. |
| `LLM_MAX_OUTPUT_TOKENS` | `1024` | Max answer length. |
| `DOCUMENTS_DIR` | `data/documents` | Where source files are read from. |
| `VECTORSTORE_DIR` | `data/vectorstore` | Where Chroma + manifest persist. |
| `COLLECTION_NAME` | `rag_documents` | Chroma collection name. |
| `CHUNK_SIZE` | `1000` | Characters per chunk. |
| `CHUNK_OVERLAP` | `150` | Overlap between adjacent chunks. |
| `RETRIEVAL_K` | `10` | Candidates pulled from **each** retriever. |
| `BM25_WEIGHT` | `0.4` | Lexical weight in fusion. |
| `SEMANTIC_WEIGHT` | `0.6` | Dense weight in fusion. |
| `RERANKER_ENABLED` | `true` | Toggle FlashRank reranking. |
| `RERANKER_MODEL` | *(blank)* | FlashRank model; blank = its default. |
| `RERANK_TOP_N` | `4` | Passages kept after reranking. |
| `HOST` | `0.0.0.0` | Bind host. |
| `PORT` | `8000` | Bind port. |
| `CORS_ALLOW_ORIGINS` | `*` | Comma-separated CORS origins. |
| `AUTO_INGEST_ON_STARTUP` | `true` | Ingest the folder on boot. |

**Tuning tips**

- More exact-term/code/name matching → raise `BM25_WEIGHT`.
- More paraphrase/meaning matching → raise `SEMANTIC_WEIGHT`.
- Cleaner, tighter answers → lower `RERANK_TOP_N` (e.g. 3).
- Long, dense PDFs → consider a larger `CHUNK_SIZE` with proportional overlap.

---

## Troubleshooting

**`GOOGLE_API_KEY not configured` (HTTP 503 on `/api/query`)**
Your `.env` has no key. Add `GOOGLE_API_KEY=...` and restart.

**Reranker disabled warning in logs**
FlashRank/ONNX isn't installed for your platform. Hybrid search still works.
Install with `pip install flashrank`, or set `RERANKER_ENABLED=false` to silence
it.

**Answers ignore a document I just added**
Confirm it landed in `DOCUMENTS_DIR` and is a supported type
(`.pdf .docx .doc .txt .md .markdown`), then re-run ingest (`POST /api/ingest`
or restart). Scanned/image-only PDFs have no extractable text and will report
"no extractable text".

**Changed a file but the old content still answers**
Re-sync so the new hash is detected (the old chunks are deleted and the file is
re-embedded). A restart with `AUTO_INGEST_ON_STARTUP=true` does this too.

**Reset the index completely**
Stop the server and delete the contents of `VECTORSTORE_DIR` (keep the folder).
The next ingest rebuilds everything from `DOCUMENTS_DIR`.

**Port already in use**
Change `PORT` in `.env`.
