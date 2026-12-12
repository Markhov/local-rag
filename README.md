# Local RAG (PostgreSQL + pgvector + Ollama)

A fully local Retrieval-Augmented Generation (RAG) system powered by:

- **PostgreSQL + `pgvector` + `tsvector`** — stores documents, chunks, HNSW vector indexes, and GIN full-text indexes in one local Postgres database
- **Hybrid Search (Reciprocal Rank Fusion)** — combines semantic cosine similarity (`pgvector`) with keyword ranking (`ts_rank_cd`) in a single SQL query (with switches for Vector-only and Keyword-only modes)
- **Ollama** — 100% local embeddings (`nomic-embed-text`) and chat generation (`llama3.2`, `qwen2.5`, etc.)
- **FastAPI + Web UI + CLI** — upload/ingest `.pdf`, `.md`, and `.txt` files and chat with live token streaming and inline `[1]` source citations

---

## 1. Prerequisites

### A. PostgreSQL + `pgvector`

1. Create a database for RAG (e.g., `rag_db`):
   ```powershell
   psql -U postgres -c "CREATE DATABASE rag_db;"
   ```
2. Ensure the `pgvector` extension is installed in your PostgreSQL installation:
   ```powershell
   psql -U postgres -d rag_db -c "SELECT * FROM pg_available_extensions WHERE name = 'vector';"
   ```
   - If a row is returned, you're ready!
   - If **no row** is returned on Windows PostgreSQL 18:
     - Install `pgvector` for your PostgreSQL major version (via EDB StackBuilder / prebuilt `pgvector` Windows binaries copied to `C:\Program Files\PostgreSQL\18\lib\` and `share\extension\`, or compile with MSVC `nmake /F Makefile.win`), **or**
     - Run a local Postgres container with `pgvector` pre-installed:
       ```powershell
       docker run -d --name pgvector-rag -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=rag_db -p 5433:5432 pgvector/pgvector:pg17
       ```
       (and set `DATABASE_URL=postgresql://postgres:postgres@localhost:5433/rag_db` in `.env`).

### B. Ollama Models

Make sure Ollama is running locally and pull an embedding model + a chat model:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
```

*(If you use a different embedding model with a different vector dimension — e.g. `mxbai-embed-large` which is 1024-dim — update `EMBED_MODEL` and `EMBED_DIM` in `.env` before running `init`.)*

---

## 2. Setup

```powershell
# 1. Copy environment template and update DATABASE_URL / models if needed
Copy-Item .env.example .env

# 2. Install dependencies into the local .venv with uv
uv sync

# 3. Check PostgreSQL, pgvector, and Ollama connectivity
uv run python cli.py status

# 4. Initialize pgvector extension, tables, and HNSW + GIN indexes
uv run python cli.py init
```

---

## 3. Usage

### Web UI (FastAPI)

```powershell
uv run python cli.py serve
```

Open **http://127.0.0.1:8000** in your browser to:
- Check live Postgres (`pgvector`) and Ollama health
- Drag-and-drop `.pdf`, `.md`, or `.txt` files to ingest
- Switch between **Hybrid**, **Vector**, and **Keyword** retrieval
- Chat with streamed answers and inspect exact citation chunks and scores

### CLI

```powershell
# Ingest the included sample document (or any file / folder recursively)
uv run python cli.py ingest sample_docs

# List indexed documents
uv run python cli.py list

# Inspect retrieval scores directly
uv run python cli.py search "How does Reciprocal Rank Fusion work?" --mode hybrid

# Ask a question (streamed answer + numbered citations)
uv run python cli.py ask "Why combine pgvector with tsvector?" --mode hybrid

# Delete a document by ID
uv run python cli.py delete 1
```

---

## 4. Running Tests

```powershell
uv run pytest
```
