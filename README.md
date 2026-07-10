# Vietnamese Legal Agentic RAG

An Agentic RAG system for answering questions about Vietnamese legal documents, built with Deep Agents and LangGraph.

```
User question
     │
     ▼
┌────────────────────────────────────────────┐
│             Orchestrator Agent             │
│          (Deep Agents + LangGraph)         │
└──────────┬──────────────────┬──────────────┘
           │                  │
           ▼                  ▼
  ┌─────────────────┐  ┌───────────────────────────────┐
  │ Ingestion Agent │  │       Legal-RAG Agent         │
  │                 │  │                               │
  │  HF download    │  │  1. Classify query intent     │
  │  HTML clean     │  │  2. Route to best retrieval   │
  │  Chunk text     │  │  3. Grade → retry if poor     │
  │  Qdrant index   │  │  4. Generate cited answer     │
  │  BM25 index     │  │                               │
  │  Neo4j index    │  │  dense · bm25 · hybrid        │
  └─────────────────┘  │  reranker · graph             │
                       └───────────────────────────────┘
```

Instead of always using the same retrieval pipeline, the agent classifies each query and picks the right strategy:

| Query type | Signal keywords | Retrieval |
|------------|----------------|-----------|
| `multi_hop` | "sửa đổi", "thay thế", "tham chiếu", "bổ sung", "bãi bỏ", "hướng dẫn" | Graph traversal (Neo4j relationships) |
| `temporal` | "còn hiệu lực", "hết hiệu lực", "sau năm", "trước năm", "từ ngày", "hiệu lực" | Hybrid Search (Dense + BM25) |
| `factual` / `reasoning` | everything else | Hybrid → Cross-Encoder rerank |

If fewer than 2 relevant documents are found, the agent rewrites the query and retries with dense search.

## Stack

| Component | Technology | Description |
|-----------|-----------|-------------|
| Orchestration | [Deep Agents](https://github.com/langchain-ai/deepagents) | Intent classification and routing |
| LLM | Google Gemini · OpenAI · OpenRouter · vLLM | Gemini 2.5 Flash recommended |
| Embeddings | HuggingFace (Local CPU) · Gemini · OpenAI · vLLM | `keepitreal/vietnamese-sbert` (local CPU) or `gemini-embedding-2` |
| Vector store | Qdrant | Vector database for dense semantic retrieval |
| Sparse retrieval | `rank-bm25` (BM25Okapi) | Keyword search index |
| Graph Database | Neo4j | Multi-hop relationships (amended_by · references · replaces) |
| API | FastAPI | Back-end API services |
| Web UI | HTML5 / JavaScript (React SPA) | Built-in chat interface served directly by FastAPI |

---

## Prerequisites

- **Python ≥ 3.11**
- **Docker + Docker Compose** (for running Qdrant and Neo4j)
- **HuggingFace Token** (`HF_TOKEN`) — the dataset is gated
- **Gemini API Key** (or OpenAI/OpenRouter API key)

---

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/ThuanNaN/aio-agentic-rag.git
cd aio-agentic-rag
```

### 2. Set up virtual environment & install dependencies

Using Miniconda/Anaconda or venv:

```bash
# Create and activate environment
conda create -n agentic-rag python=3.11 -y
conda activate agentic-rag

# Install package and dependencies
pip install -e .
```

### 3. Configure environment variables

Copy the example environment file and fill in your keys:

```bash
cp .env.example .env
```

Ensure the following variables are set in `.env`:
- `GOOGLE_API_KEY` (if using Gemini)
- `HF_TOKEN` (required to download the gated dataset)
- Configure `EMBEDDING_PROVIDER` and `EMBEDDING_MODEL` (default is `huggingface` with `keepitreal/vietnamese-sbert` for local CPU execution).

---

## Running the Project

### 1. Start Database Services (Qdrant & Neo4j)

Run the databases in the background using Docker Compose:

```bash
docker compose up -d
```

Verify that the services are up:
*   **Qdrant Web UI**: `http://localhost:6333/dashboard`
*   **Neo4j Browser**: `http://localhost:7474` (Credentials: `neo4j` / `password123`)

### 2. Ingest Document Data *(Run once)*

To download the Vietnamese legal documents dataset, clean it, split it into chunks, and index it into Qdrant, BM25, and Neo4j, run:

```bash
# Ingest a small sample of 100 documents (Recommended for quick testing)
python run_ingest.py --sample 100

# Ingest a larger sample of 1000 documents
python run_ingest.py --sample 1000

# Ingest the full dataset (~153k documents - takes significant time/resource)
python run_ingest.py
```

### 3. Start the API Server & Web UI

Launch the FastAPI application:

```bash
python -m uvicorn src.api.app:app --reload
```

*   **Interactive API docs (Swagger)**: `http://localhost:8000/docs`
*   **Built-in Web Chat UI**: Access `http://localhost:8000` directly in your browser.

---

## API Usage Example

You can query the RAG system directly via HTTP POST requests:

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Mức xử phạt đối với người điều khiển xe máy vượt đèn đỏ là bao nhiêu?",
    "strategy": "agentic",
    "k": 5
  }' | python -m json.tool
```

---

## Dataset

This project utilizes the [`th1nhng0/vietnamese-legal-documents`](https://huggingface.co/datasets/th1nhng0/vietnamese-legal-documents) dataset:

- **`metadata`**: ~153k items containing document title, type, issuing authority, effective date, and status.
- **`content`**: ~153k items containing the full HTML body.
- **`relationships`**: ~897k cross-document relationships (e.g. `amended_by`, `references`, `replaces`).
