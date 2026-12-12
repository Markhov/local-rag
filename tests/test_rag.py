"""Unit tests for chunking, document parsing, RRF scoring, RAG prompt building, and API routes."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from app.api import ChatRequest, health, stream_chat_events
from app.ingest import build_chunks, extract_segments, split_text
from app.rag import build_messages, format_context
from app.retrieval import RetrievedChunk, compute_rrf_score


def test_split_text_respects_size_and_overlap():
    text = "\n\n".join(f"Paragraph {i}. " + ("word " * 30) for i in range(6))
    chunks = split_text(text, chunk_size=300, chunk_overlap=60)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk) <= 300
        assert chunk.strip() != ""


def test_split_text_invalid_params():
    with pytest.raises(ValueError):
        split_text("hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        split_text("hello", chunk_size=100, chunk_overlap=100)


def test_extract_markdown_preserves_heading_breadcrumbs():
    md = (
        "# Architecture\n"
        "Intro text.\n\n"
        "## Retrieval\n"
        "Uses pgvector and tsvector.\n\n"
        "### RRF\n"
        "Reciprocal Rank Fusion details.\n\n"
        "## Storage\n"
        "PostgreSQL tables.\n"
    ).encode("utf-8")
    file_type, segments = extract_segments("notes.md", md)
    assert file_type == "markdown"
    sections = [s.metadata.get("section") for s in segments]
    assert sections == [
        "Architecture",
        "Architecture > Retrieval",
        "Architecture > Retrieval > RRF",
        "Architecture > Storage",
    ]
    drafts = build_chunks(segments, chunk_size=500, chunk_overlap=50)
    assert len(drafts) == 4
    assert drafts[2].metadata["section"] == "Architecture > Retrieval > RRF"


def test_extract_plain_text_and_unsupported_ext():
    file_type, segments = extract_segments("readme.txt", b"Hello world\r\n\r\nSecond paragraph.")
    assert file_type == "text"
    assert len(segments) == 1
    assert "Second paragraph." in segments[0].text

    with pytest.raises(ValueError):
        extract_segments("image.png", b"\x89PNG")


def test_compute_rrf_score_prioritizes_dual_matches():
    both_top = compute_rrf_score(1, 1, rrf_k=60, vector_weight=0.6, keyword_weight=0.4)
    vec_only = compute_rrf_score(1, None, rrf_k=60, vector_weight=0.6, keyword_weight=0.4)
    kw_only = compute_rrf_score(None, 1, rrf_k=60, vector_weight=0.6, keyword_weight=0.4)
    assert both_top > vec_only > kw_only > 0


def test_format_context_and_messages():
    chunk = RetrievedChunk(
        chunk_id=1,
        document_id=10,
        filename="guide.pdf",
        source="/docs/guide.pdf",
        chunk_index=0,
        content="pgvector adds HNSW indexes to PostgreSQL.",
        metadata={"page": 3},
        score=0.016,
        vector_score=0.91,
        keyword_score=0.42,
    )
    ctx = format_context([chunk])
    assert "[1] (guide.pdf | p. 3)" in ctx
    assert "HNSW indexes" in ctx

    msgs = build_messages(
        "What index does pgvector add?",
        [chunk],
        history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
    )
    assert msgs[0]["role"] == "system"
    assert msgs[1]["content"] == "Hi"
    assert msgs[-1]["role"] == "user"
    assert "Question: What index does pgvector add?" in msgs[-1]["content"]


def test_api_health_and_chat_stream_mocked():
    with (
        patch("app.api.check_db_health", return_value={"ok": True, "pgvector_installed": True, "schema_initialized": True, "document_count": 1, "chunk_count": 3}),
        patch("app.api.OllamaClient.check_health", return_value={"ok": True, "models": ["nomic-embed-text:latest", "llama3.2:latest"], "embed_model_available": True, "chat_model_available": True}),
    ):
        body = health()
        assert body["ok"] is True
        assert body["database"]["chunk_count"] == 3

    fake_chunk = RetrievedChunk(
        chunk_id=1,
        document_id=1,
        filename="postgres_rag_notes.md",
        source="sample_docs/postgres_rag_notes.md",
        chunk_index=0,
        content="Hybrid search combines pgvector and tsvector via RRF.",
        metadata={"section": "Hybrid Search"},
        score=0.0163,
        vector_score=0.89,
        keyword_score=0.51,
    )
    req = ChatRequest(question="How does hybrid search work?", mode="hybrid")
    with patch("app.api.ask_stream", return_value=([fake_chunk], iter(["Hybrid ", "search [1]."]), "llama3.1:latest")):
        raw_stream = "".join(stream_chat_events(req))
        events = [
            json.loads(line[6:])
            for line in raw_stream.splitlines()
            if line.startswith("data: ")
        ]
        assert events[0]["type"] == "sources"
        assert events[0]["sources"][0]["filename"] == "postgres_rag_notes.md"
        tokens = "".join(e["token"] for e in events if e["type"] == "token")
        assert tokens == "Hybrid search [1]."
        assert events[-1]["type"] == "done"
