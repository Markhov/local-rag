"""FastAPI backend and web UI server for Local RAG."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterator

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import get_settings
from app.db import check_db_health, close_pool, init_db
from app.ingest import (
    SUPPORTED_EXTENSIONS,
    delete_document,
    ingest_bytes,
    list_documents,
)
from app.ollama_client import OllamaClient, OllamaError
from app.rag import ask, ask_stream
from app.retrieval import SearchMode, search_chunks

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    close_pool()


app = FastAPI(
    title="Local RAG (PostgreSQL + pgvector + Ollama)",
    version="0.1.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    mode: SearchMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=50)
    document_id: int | None = None


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    mode: SearchMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    document_id: int | None = None
    model: str | None = None
    history: list[ChatMessage] = Field(default_factory=list)


@app.get("/")
def serve_ui() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
def health() -> dict[str, Any]:
    cfg = get_settings()
    db_status = check_db_health(cfg)
    ollama_status = OllamaClient(cfg).check_health()
    return {
        "ok": bool(db_status.get("ok") and ollama_status.get("ok")),
        "database": db_status,
        "ollama": ollama_status,
        "config": {
            "embed_model": cfg.embed_model,
            "embed_dim": cfg.embed_dim,
            "chat_model": cfg.chat_model,
            "chunk_size": cfg.chunk_size,
            "chunk_overlap": cfg.chunk_overlap,
            "top_k": cfg.top_k,
        },
    }


@app.post("/api/init")
def initialize_database() -> dict[str, Any]:
    try:
        info = init_db()
        return {"ok": True, **info}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/documents")
def get_documents() -> dict[str, Any]:
    try:
        return {"documents": list_documents()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    force: bool = Form(False),
) -> dict[str, Any]:
    filename = file.filename or "untitled.txt"
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{ext}'. "
                f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            ),
        )

    data = await file.read()
    try:
        result = ingest_bytes(filename=filename, data=data, source=f"upload://{filename}", force=force)
        return result.to_dict()
    except (ValueError, OllamaError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/api/documents/{document_id}")
def remove_document(document_id: int) -> dict[str, Any]:
    try:
        deleted = delete_document(document_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found.")
    return {"deleted": True, "document_id": document_id}


@app.post("/api/search")
def search(req: SearchRequest) -> dict[str, Any]:
    try:
        chunks = search_chunks(
            req.query,
            mode=req.mode,
            top_k=req.top_k,
            document_id=req.document_id,
        )
        return {
            "query": req.query,
            "mode": req.mode,
            "results": [c.to_dict() for c in chunks],
        }
    except (ValueError, OllamaError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    try:
        resp = ask(
            req.question,
            mode=req.mode,
            top_k=req.top_k,
            document_id=req.document_id,
            model=req.model,
            history=[m.model_dump() for m in req.history],
        )
        return {
            "answer": resp.answer,
            "model": resp.model,
            "mode": resp.mode,
            "sources": [s.to_dict() for s in resp.sources],
        }
    except (ValueError, OllamaError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def stream_chat_events(req: ChatRequest) -> Iterator[str]:
    """Yield Server-Sent Events (SSE) lines for a streaming RAG response."""
    try:
        chunks, token_iter, chosen_model = ask_stream(
            req.question,
            mode=req.mode,
            top_k=req.top_k,
            document_id=req.document_id,
            model=req.model,
            history=[m.model_dump() for m in req.history],
        )
        sources_payload = {
            "type": "sources",
            "model": chosen_model,
            "mode": req.mode,
            "sources": [c.to_dict() for c in chunks],
        }
        yield f"data: {json.dumps(sources_payload)}\n\n"

        for token in token_iter:
            yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"
    except Exception as exc:
        yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    return StreamingResponse(
        stream_chat_events(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
