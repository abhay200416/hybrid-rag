# Hybrid RAG

A document question-answering system that combines **dense vector search (FAISS)** and **sparse keyword search (BM25)**, reranks candidates with a **cross-encoder**, and generates grounded answers through a guarded **LangChain agent** (Gemini with Groq fallback, PII redaction, and optional Langfuse tracing).

Includes a **FastAPI** backend with 48-hour Redis caching and rate limiting, a **Streamlit** chat UI, and a **Ragas** evaluation pipeline.

---

## How It Works

```mermaid
flowchart LR
    A["PDF / TXT (path, upload, or PDF URL)"] --> B["Chunking (RecursiveCharacterTextSplitter)"]
    B --> C["Embeddings + FAISS (NVIDIA, Gemini, or MiniLM)"]
    B --> D["BM25 Index (Keyword Match)"]
    Q["User Query"] --> E["Cache Check (Redis, 48h TTL)"]
    E -- "Miss" --> F["EnsembleRetriever (BM25 0.5 + FAISS 0.5)"]
    C --> F
    D --> F
    F --> G["Cross-Encoder Reranker (top_n chunks)"]
    G --> H["Guarded Agent (PII filter + Gemini/Groq)"]
    H --> I["Answer + Sources"]
    I --> E
```

1. **Ingestion (`src/ingestion/smart_processor.py`)**  
   Loads `.pdf` files (`PyPDFLoader`, local path or HTTP/HTTPS URL) and `.txt` files (`TextLoader`, local path with UTF-8 / auto-detected encoding). Splits text with `RecursiveCharacterTextSplitter` using `chunking_size` and `chunking_overlap`, dropping empty chunks.

2. **Embeddings & Indexing (`src/ingestion/embedding.py`)**  
   Embeds chunks in batches of `100` and stores them in an in-memory `FAISS` index. On `429` rate limits it retries up to 2 times using the provider's retry delay. If the primary NVIDIA endpoint fails with an upstream/degraded error or timeout, it sets a **300-second process cooldown** and falls back automatically in order:
   1. `NVIDIAEmbeddings` (`nvidia_embedding_model`)
   2. `GoogleGenerativeAIEmbeddings` (`models/gemini-embedding-001`, if `google_api_key` is set)
   3. `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`, local CPU fallback)

3. **Hybrid Retrieval & Reranking (`src/ingestion/retrieve.py`)**  
   Combines keyword matching (`BM25Retriever`, `k=keyword_matching_k`) and semantic search (`FAISS`, `k=sementic_search_k`) via `EnsembleRetriever` with equal `0.5 / 0.5` weights. A process-cached `HuggingFaceCrossEncoder` (`reranker_model`) scores the merged candidates and keeps the top `reranker_top_n` chunks.

4. **Grounded Generation (`src/generation.py`)**  
   Sends the reranked chunks and question to a LangChain agent instructed to answer strictly from the provided documents (or say there is not enough information). The agent attaches:
   - `PIIMiddleware` to redact emails and mask credit card numbers on input
   - `ModelFallbackMiddleware` to fall back from Google Gemini to Groq if the primary model fails
   - Fail-open Langfuse `CallbackHandler` tracing (if Langfuse keys are configured)

5. **Caching & API (`src/ceching.py`, `src/main.py`)**  
   Answers and sources are cached in Redis for **48 hours** (`172,800s`), keyed by `{name}:rag:{sha256(corpus_fingerprint + normalized_query)}`. If Redis is unavailable or `redis_url` is blank, caching fails open and queries still run normally. All endpoints share a sliding-window rate limit of **30 requests/minute per client IP**.

---

## Project Structure

```text
hybrid-rag/
├── src/
│   ├── config.py                  # Pydantic settings loaded from .env
│   ├── logging.py                 # JSON logs (production) or plain logs
│   ├── main.py                    # FastAPI app, rate limit, error mapping, endpoints
│   ├── ceching.py                 # Redis 48h fail-open cache & corpus fingerprint
│   ├── generation.py              # Guarded LangChain agent (Gemini + Groq fallback)
│   ├── streamlit.py               # Streamlit chat & upload UI
│   ├── eval.py                    # Ragas evaluation CLI & 12-question dataset
│   └── ingestion/
│       ├── load_pdf.py            # PyPDFLoader wrapper (local path or URL)
│       ├── load_text.py           # TextLoader wrapper (local file path)
│       ├── smart_processor.py     # File-type routing & text chunking
│       ├── embedding.py           # Batched FAISS indexing + provider fallbacks
│       └── retrieve.py            # BM25 + FAISS ensemble & cross-encoder reranker
├── tests/                         # 84 mocked unit tests mirroring src/
├── eval_report.json               # Latest saved Ragas evaluation output
├── pyproject.toml                 # Project metadata & dependencies (Python >= 3.12)
└── requirements.txt               # Pip requirements
```

---

## Prerequisites

- **Python 3.12+**
- **API keys**: Google Gemini (`google_api_key`) and Groq (`groq_api_key`) required; NVIDIA (`nvidia_api_key`) optional when using fallback embeddings; Langfuse keys are required fields in `config.py` (tracing itself fails open if initialization fails).
- **Redis** *(optional at runtime)*: used for 48-hour response caching when reachable at `redis_url`.

---

## Setup & Configuration

Install dependencies into a virtual environment (using `uv` or `pip`):

```powershell
# Option A: uv (uses pyproject.toml / uv.lock)
uv sync

# Option B: pip
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

Create a `.env` file in the repository root matching [`src/config.py`](src/config.py):

| Variable | Required | Default | Description |
| --- | :---: | --- | --- |
| `name` | No | `hybrid_rag` | FastAPI app title and Redis key prefix |
| `version` | No | `0.01` | FastAPI app version |
| `type` | No | `production` | `"production"` enables JSON logs; any other value uses plain text logs |
| `google_api_key` | Yes | — | Google Gemini API key (also accepts legacy typo `Googel_api_key`) |
| `google_model` | Yes | — | Gemini model ID, e.g. `gemini-2.5-flash` (also accepts `googel_model`) |
| `groq_api_key` | Yes | — | Groq API key for fallback LLM |
| `groq_model` | Yes | — | Groq model ID, e.g. `openai/gpt-oss-120b` |
| `nvidia_api_key` | No | `""` | NVIDIA API key (required only if `nvidia_embedding_model` is set) |
| `nvidia_embedding_model` | No | `""` | Primary embedding model ID, e.g. `nvidia/nemotron-3.5-embed-8b` |
| `reranker_model` | Yes | — | Cross-encoder model, e.g. `BAAI/bge-reranker-v2-m3` |
| `chunking_size` | Yes | — | Max characters per chunk (e.g. `600`) |
| `chunking_overlap` | Yes | — | Overlapping characters between adjacent chunks (e.g. `200`) |
| `sementic_search_k` | Yes | — | Number of FAISS semantic candidates (note exact spelling) |
| `keyword_matching_k` | Yes | — | Number of BM25 keyword candidates |
| `reranker_top_n` | Yes | — | Number of reranked chunks sent to the LLM (e.g. `8`) |
| `redis_url` | Yes | — | Redis connection URL (e.g. `redis://localhost:6379`; leave blank to disable) |
| `langfuse_secret_key` | Yes | — | Langfuse secret key |
| `langfuse_public_key` | Yes | — | Langfuse public key |
| `langfuse_base_url` | Yes | — | Langfuse host URL |

> [!TIP]
> Ensure `google_model` contains **no spaces** (use `gemini-2.5-flash`, not `"Gemini 3.8 Flash"`). The Streamlit frontend also reads the optional `HYBRID_RAG_API_URL` environment variable (defaults to `http://127.0.0.1:8000`).

---

## Running Locally

### 1. Start the FastAPI backend

```powershell
.venv\Scripts\python.exe -m uvicorn src.main:app --reload
```

Interactive API docs are available at `http://127.0.0.1:8000/docs`.

### 2. Start the Streamlit UI (separate terminal)

```powershell
.venv\Scripts\python.exe -m streamlit run src\streamlit.py
```

In the sidebar, confirm the API status shows **Connected**, then upload a `.pdf`/`.txt` file or ingest a local path / PDF URL before asking questions.

### 3. Run the Ragas evaluation pipeline

```powershell
# Default: evaluates all 12 questions in CONSTITUTION_EVAL_DATASET
$env:google_model = "gemini-2.5-flash"
.venv\Scripts\python.exe -m src.eval --output eval_report.json

# Custom document or quick smoke check
.venv\Scripts\python.exe -m src.eval --source path\to\doc.pdf --max-samples 3 --output smoke_eval.json
```

CLI flags:
- `--source`: Path or URL to a `.pdf`/`.txt` file (defaults to `~/Downloads/c9fe9c9b6840524844316f74bb1c556c.pdf`).
- `--max-samples`: Evaluate only the first `N` items (`N >= 1`).
- `--output`: Optional JSON file path to save aggregate scores and all per-sample rows.

### 4. Run the unit tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```

---

## API Reference

All endpoints enforce a sliding-window limit of **30 requests/minute per client IP**.

| Method & Path | Request Body / Form | Response | Description |
| --- | --- | --- | --- |
| `GET /` | — | `{"message": "..."}` | Welcome endpoint |
| `GET /health` | — | `{"status": "ok", "name": "...", "version": "..."}` | Service health check |
| `POST /ingest` | `{"source": "<path or PDF URL>"}` | `{"source": "...", "chunks_count": int}` | Load, chunk, and index a local file or PDF URL |
| `POST /upload` | Multipart `file` (`.pdf` or `.txt`) | `{"source": "<filename>", "chunks_count": int}` | Upload, chunk, and index a file (temp file is cleaned up) |
| `POST /query` | `{"query": "<question>"}` | `{"query": "...", "answer": "...", "sources": [...]}` | Retrieve, rerank, and answer using the active index |

**Example workflow:**

```bash
# Ingest a local file
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"source": "docs/notes.txt"}'

# Or upload a PDF
curl -X POST http://127.0.0.1:8000/upload \
  -F "file=@document.pdf"

# Ask a question
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the cut-off date under Article 6?"}'
```

**Error status codes:**
- `400`: Invalid input, unsupported file type, empty file, unreadable PDF, or `/query` called before ingesting a document
- `404`: Local source file not found
- `429`: Per-IP rate limit exceeded or upstream AI rate limit hit (includes `Retry-After` header when available)
- `502`: Upstream AI provider failure, degraded endpoint, or network timeout
- `500`: Unexpected internal error

---

## Ragas Evaluation Report

### Run Configuration
- **Source Document**: *The Constitution of India [As on 1st May, 2026]* (`c9fe9c9b6840524844316f74bb1c556c.pdf`, **402 pages**, **2,078 chunks**)
- **Dataset**: 12 Q&A pairs randomly sampled (`random.Random(20261220)`) across body pages 33–402 (`CONSTITUTION_EVAL_DATASET` in [`src/eval.py`](src/eval.py)), covering Articles 6, 82, 108, 113(1), 161, 191, 207(1), 229(3), 239AA(4), 243P(c)/243Q(1), 338(2)–(3), and Fifth Schedule Paragraph 6
- **Embeddings**: Local `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`) after primary `nvidia/nemotron-3.5-embed-8b` returned `[400] Bad Request: DEGRADED function cannot be invoked` and fallback `models/gemini-embedding-001` hit `429 Too Many Requests` (`21` batches indexed in `~2m 05s`)
- **Retriever**: Hybrid BM25 (`k=10`) + FAISS (`k=15`) → `BAAI/bge-reranker-v2-m3` on CPU (`top_n=8` contexts per query)
- **Generator / Judge Model**: `gemini-2.5-flash` (via `google_model=gemini-2.5-flash` env override)
- **Ragas Settings**: `RunConfig(max_workers=2, timeout=300)`, `ResponseRelevancy(strictness=1)`, reusing `faiss_store.embeddings` (`all-MiniLM-L6-v2`)
- **Runtime**: Ingestion + fallback + indexing + 12 retrieval/generation queries took `~11m 41s` (`~20–31s` CPU reranking + `~2s` Gemini generation per query); Ragas scoring (`48` jobs) took `9m 23s` (`562.8s`)

> [!NOTE]
> The initial combined run hit `NameError: name 'uuid' is not defined` inside Ragas because `_get_judge_llm()` wrapped `ChatGoogleGenerativeAI` with `.with_fallbacks(...)`, and `RunnableWithFallbacks.__getattr__` calls `typing.get_type_hints()` on `generate()`. Removing that wrapper in [`src/eval.py`](src/eval.py) fixed scoring; the saved 12 samples in [`eval_report.json`](eval_report.json) were then scored directly with `gemini-2.5-flash` and local `all-MiniLM-L6-v2` embeddings with zero failed jobs.

### Aggregate Scores

| Metric | Mean Score | Min – Max | Completed | What It Measures |
| --- | ---: | :---: | :---: | --- |
| `faithfulness` | **0.9583** | 0.5000 – 1.0000 | 12 / 12 | Whether claims in the answer are supported by retrieved chunks |
| `answer_relevancy` | **0.8030** | 0.6202 – 0.9040 | 12 / 12 | How directly the answer addresses the question |
| `llm_context_precision_with_reference` | **0.7542** | 0.0000 – 1.0000 | 12 / 12 | Whether relevant chunks are ranked above irrelevant ones |
| `context_recall` | **1.0000** | 1.0000 – 1.0000 | 12 / 12 | Whether retrieved chunks contain all facts in the reference answer |

### Per-Sample Results (12 Randomly Sampled Questions)

| # | Article / Provision | Chunks | `faithfulness` | `answer_relevancy` | `context_precision` | `context_recall` | Answer Quality Observation |
| ---: | --- | :---: | ---: | ---: | ---: | ---: | --- |
| 1 | Art. 6 (Pakistan migration cut-off & residence) | 8 | 1.0000 | 0.8376 | 0.6984 | 1.0000 | Exact `19 July 1948` cut-off and `at least six months` residence |
| 2 | Art. 82 (Census readjustment deferral) | 8 | 1.0000 | 0.8115 | 0.3595 | 1.0000 | Correctly stated deferral until first census after `2026` |
| 3 | Art. 108 (Joint sitting & Money Bills) | 8 | 1.0000 | 0.9009 | 0.2000 | 1.0000 | Correctly excluded Money Bills and gave present-and-voting majority |
| 4 | Art. 113(1) (Consolidated Fund estimates) | 8 | 1.0000 | 0.9040 | 1.0000 | 1.0000 | Correctly distinguished non-votable vs. discussable estimates |
| 5 | Art. 161 (Governor's pardoning power) | 8 | 1.0000 | 0.8220 | 1.0000 | 1.0000 | Listed pardon, reprieve, respite, remission, suspend, remit, commute |
| 6 | Art. 191 (Minister & office of profit) | 8 | 1.0000 | 0.6202 | 0.7929 | 1.0000 | Accurately quoted Explanation exception; concise phrasing lowered relevancy slightly |
| 7 | Art. 207(1) (State Financial Bills) | 8 | 1.0000 | 0.8015 | 1.0000 | 1.0000 | Correctly barred Council introduction and noted tax reduction/abolition exception |
| 8 | Art. 229(3) (High Court expenses & fees) | 8 | 0.5000 | 0.7703 | 1.0000 | 1.0000 | Answer is accurate; retrieved chunks included near-identical Supreme Court Art. 146(3) text alongside Art. 229(3), confusing the faithfulness judge |
| 9 | Art. 239AA(4) (NCT Delhi Council of Ministers) | 8 | 1.0000 | 0.7112 | 1.0000 | 1.0000 | Gave `10%` cap, President referral, and urgent LG action proviso |
| 10 | Arts. 243P(c) & 243Q(1) (Municipalities) | 8 | 1.0000 | 0.7688 | 0.0000 | 1.0000 | Accurate answer (`10 lakhs`, 3 types); chunks split across `600`-char windows plus TOC snippets caused judge to score precision `0.0000` |
| 11 | Art. 338(2)–(3) (NCSC composition & appt.) | 8 | 1.0000 | 0.8803 | 1.0000 | 1.0000 | Exact Chairperson, Vice-Chairperson, 3 Members, appointed by President |
| 12 | 5th Sch. Para 6 (Scheduled Areas) | 8 | 1.0000 | 0.8074 | 1.0000 | 1.0000 | Correctly named President declaration and Governor consultation |

### Key Takeaways
- **Strong retrieval & groundedness**: Even on local `all-MiniLM-L6-v2` fallback embeddings, hybrid BM25 + FAISS + `bge-reranker-v2-m3` achieved **1.0000 context recall** and **0.9583 faithfulness**.
- **Chunking & TOC noise (Samples 2, 3, 10)**: Table-of-contents lines and `600`-character splits lowered `llm_context_precision_with_reference` on multi-clause provisions (e.g. Arts. 243P/243Q). Filtering TOC pages or using slightly larger chunks would improve ranking precision.
- **Verification**: `.venv\Scripts\python.exe -m pytest -v` → **84 passed, 1 warning in 16.45s** (external LLM/embedding/HTTP calls mocked).

---

## Known Limitations

- **Single in-memory index**: `app.state.rag_index` holds one active document per FastAPI worker; ingesting a new source replaces the previous index and does not persist across restarts.
- **In-memory rate limiting**: The 30 req/min sliding window is tracked per process (move to Redis counters for multi-worker deployments).
- **Remote `.txt` URLs**: `/ingest` supports HTTP/HTTPS URLs for `.pdf` files only; `.txt` files must be local paths or uploaded via `/upload`.
- **CPU reranking latency**: `BAAI/bge-reranker-v2-m3` runs on CPU (`~20–31s` per query on the 402-page Constitution PDF). Reducing `sementic_search_k` / `keyword_matching_k` or using a GPU speeds up queries.
- **Judge fallback**: `_get_judge_llm()` in `src/eval.py` returns Gemini directly without `.with_fallbacks()` to stay compatible with Ragas.
- **`.env` model ID**: If your local `.env` has `googel_model = "Gemini 3.8 Flash"`, change it to a valid model ID (e.g. `gemini-2.5-flash`) or override `google_model` in your shell before running.
