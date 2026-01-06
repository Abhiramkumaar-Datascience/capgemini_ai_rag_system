# Agentic RAG (Open Source) — OpenWebUI + FastAPI + LlamaIndex + PGVector + CrewAI + Phoenix + RAGAs

This repository implements an **agentic RAG** system with:
- **Docling** for document processing
- **LlamaIndex** + **PostgreSQL/PGVector** for indexing and retrieval
- **Ollama** for open-source **LLM** + **embeddings**
- **CrewAI** for agentic orchestration (Anthropic-style contextual agent pattern)
- **Conversation memory** persisted in Postgres
- **Citations** via node metadata (file/page/chunk)
- **Arize Phoenix** for prompt management + tracing/observability
- **RAGAs** for evaluation
- **OpenWebUI** connected to a backend that exposes an **OpenAI-compatible** API

> NOTE: This is a production-ready **skeleton** with working wiring and best-practice structure.
> You can run everything locally via Docker Compose and then add documents + tune prompts/models.

---

## Architecture (high level)

- `apps/indexer/` : CLI app to ingest documents → docling parse → chunk → embed → store in PGVector
- `apps/api/` : FastAPI backend exposing:
  - `GET /health`
  - `POST /v1/chat/completions` (OpenAI-compatible, used by OpenWebUI)
- `apps/evaluator/` : CLI app to evaluate the current RAG using **RAGAs**
- `libs/core/` : shared code (settings, logging, db, phoenix prompts, RAG pipeline, agent crew)
- `docker/` : Docker and compose setup for Postgres(+pgvector), Phoenix, Ollama, OpenWebUI, Backend

---

## Prerequisites

- Docker + Docker Compose
- (Optional) Python 3.11+ for running CLIs outside Docker

---

## Quickstart (Docker Compose)

1) Copy env
```bash
cp .env.example .env
```

2) Start the stack
```bash
docker compose up -d --build
```

3) Pull models into Ollama (inside the ollama container)
```bash
docker exec -it ollama ollama pull llama3.1
docker exec -it ollama ollama pull nomic-embed-text
```

4) Open Phoenix
- Phoenix UI: http://localhost:6006  (default)

5) Open OpenWebUI
- OpenWebUI UI: http://localhost:3000

6) Configure OpenWebUI to use this backend (OpenAI API compatible)
- Base URL: `http://backend:8000/v1` (inside compose)
- Or from your host: `http://localhost:8000/v1`
- API key: any string (backend ignores by default in local mode)

---

## Index documents

Place documents in:
```
data/raw/
```

Run the indexer (inside backend container or locally):
```bash
docker exec -it backend python -m apps.indexer.cli ingest --input-dir /app/data/raw
```

It will:
- parse documents with Docling
- chunk text (configurable)
- embed with Ollama embeddings
- write vectors to Postgres/PGVector via LlamaIndex

---

## Chat

Once indexed, OpenWebUI calls:
- `POST /v1/chat/completions`

The backend:
- loads the latest **prompt template** from Phoenix prompt hub (or uses fallback)
- runs **CrewAI** agents:
  - Retrieval agent: fetches top-k nodes
  - Answer agent: produces final answer with citations
- stores conversation memory in Postgres
- returns OpenAI-compatible JSON

---

## Evaluate with RAGAs

Create an evaluation set file:
```
data/eval/evalset.jsonl
```

Each line example:
```json
{"question":"What is ...?","ground_truth":"...","contexts":[]}
```

Run:
```bash
docker exec -it backend python -m apps.evaluator.cli run --evalset /app/data/eval/evalset.jsonl
```

Outputs:
- metrics JSON to `outputs/eval/`
- optional Phoenix dataset upload (if enabled)

---

## Configuration

All configuration is via `.env` (see `.env.example`).

Key choices:
- Embeddings: `nomic-embed-text` (Ollama)
- LLM: `llama3.1` (Ollama)
- Chunking: token-ish splitter with overlap (LlamaIndex `SentenceSplitter`)
- Retrieval: vector retrieval from PGVector
- Re-ranking: optional SentenceTransformer re-ranker (open source)
- Prompt templates: stored + versioned in Phoenix Prompt Hub

---

## Development (local python)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m apps.api.main
```

---

## Repo layout

```
apps/
  api/          # FastAPI backend (OpenAI-compatible endpoints)
  indexer/      # CLI indexer
  evaluator/    # CLI evaluator
libs/
  core/         # shared settings, db, rag, agents, phoenix integration
docker/
  compose.yaml
  backend.Dockerfile
data/
  raw/
  eval/
outputs/
```

---

## Notes on Phoenix prompt management

This repo uses the **Phoenix client** to:
- create prompts (if missing) on startup
- retrieve the latest prompt version by identifier at runtime

Docs:
- Prompt management overview (Phoenix) and API reference.

---

## License
MIT
