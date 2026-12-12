"""Hybrid (pgvector + tsvector RRF), Vector-only, and Keyword-only retrieval."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from pgvector import Vector

from app.config import Settings, get_settings
from app.db import get_conn
from app.ollama_client import OllamaClient

SearchMode = Literal["hybrid", "vector", "keyword"]


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    filename: str
    source: str
    chunk_index: int
    content: str
    metadata: dict[str, Any]
    score: float
    vector_score: float | None = None
    keyword_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_rrf_score(
    vector_rank: int | None,
    keyword_rank: int | None,
    *,
    rrf_k: int = 60,
    vector_weight: float = 0.6,
    keyword_weight: float = 0.4,
) -> float:
    """Pure-Python Reciprocal Rank Fusion helper (mirrors the SQL CTE logic)."""
    score = 0.0
    if vector_rank is not None:
        score += vector_weight / (rrf_k + vector_rank)
    if keyword_rank is not None:
        score += keyword_weight / (rrf_k + keyword_rank)
    return score


def search_chunks(
    query: str,
    *,
    mode: SearchMode = "hybrid",
    top_k: int | None = None,
    document_id: int | None = None,
    settings: Settings | None = None,
    ollama: OllamaClient | None = None,
) -> list[RetrievedChunk]:
    """Retrieve the most relevant chunks from PostgreSQL."""
    cfg = settings or get_settings()
    k = top_k or cfg.top_k
    candidate_k = max(k * 4, 20)

    query_clean = query.strip()
    if not query_clean:
        return []

    query_vec: Vector | None = None
    if mode in ("hybrid", "vector"):
        client = ollama or OllamaClient(cfg)
        query_vec = Vector(client.embed_query(query_clean))

    with get_conn(cfg) as conn:
        if mode == "vector":
            rows = _search_vector(conn, query_vec, k, document_id)
        elif mode == "keyword":
            rows = _search_keyword(conn, query_clean, k, document_id)
        elif mode == "hybrid":
            rows = _search_hybrid(
                conn,
                query_clean,
                query_vec,
                top_k=k,
                candidate_k=candidate_k,
                rrf_k=cfg.rrf_k,
                vector_weight=cfg.vector_weight,
                keyword_weight=cfg.keyword_weight,
                document_id=document_id,
            )
        else:
            raise ValueError(f"Unsupported search mode: {mode}")

    return [
        RetrievedChunk(
            chunk_id=r["chunk_id"],
            document_id=r["document_id"],
            filename=r["filename"],
            source=r["source"],
            chunk_index=r["chunk_index"],
            content=r["content"],
            metadata=r["metadata"] or {},
            score=float(r["score"]),
            vector_score=float(r["vector_score"]) if r["vector_score"] is not None else None,
            keyword_score=float(r["keyword_score"]) if r["keyword_score"] is not None else None,
        )
        for r in rows
    ]


def _search_vector(
    conn: Any,
    query_vec: Vector | None,
    top_k: int,
    document_id: int | None,
) -> list[dict[str, Any]]:
    sql = """
        SELECT
            c.id AS chunk_id,
            c.document_id,
            d.filename,
            d.source,
            c.chunk_index,
            c.content,
            c.metadata,
            1.0 - (c.embedding <=> %(qvec)s) AS score,
            1.0 - (c.embedding <=> %(qvec)s) AS vector_score,
            NULL::double precision AS keyword_score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE (%(doc_id)s::int IS NULL OR c.document_id = %(doc_id)s)
        ORDER BY c.embedding <=> %(qvec)s
        LIMIT %(top_k)s;
    """
    return conn.execute(
        sql,
        {"qvec": query_vec, "doc_id": document_id, "top_k": top_k},
    ).fetchall()


def _search_keyword(
    conn: Any,
    query: str,
    top_k: int,
    document_id: int | None,
) -> list[dict[str, Any]]:
    sql = """
        WITH q AS (
            SELECT websearch_to_tsquery('english', %(query)s) AS tsq
        )
        SELECT
            c.id AS chunk_id,
            c.document_id,
            d.filename,
            d.source,
            c.chunk_index,
            c.content,
            c.metadata,
            ts_rank_cd(c.tsv, q.tsq) AS score,
            NULL::double precision AS vector_score,
            ts_rank_cd(c.tsv, q.tsq) AS keyword_score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        CROSS JOIN q
        WHERE c.tsv @@ q.tsq
          AND (%(doc_id)s::int IS NULL OR c.document_id = %(doc_id)s)
        ORDER BY score DESC
        LIMIT %(top_k)s;
    """
    return conn.execute(
        sql,
        {"query": query, "doc_id": document_id, "top_k": top_k},
    ).fetchall()


def _search_hybrid(
    conn: Any,
    query: str,
    query_vec: Vector | None,
    *,
    top_k: int,
    candidate_k: int,
    rrf_k: int,
    vector_weight: float,
    keyword_weight: float,
    document_id: int | None,
) -> list[dict[str, Any]]:
    sql = """
        WITH q AS (
            SELECT websearch_to_tsquery('english', %(query)s) AS tsq
        ),
        vector_candidates AS (
            SELECT
                c.id AS chunk_id,
                1.0 - (c.embedding <=> %(qvec)s) AS vector_score,
                ROW_NUMBER() OVER (ORDER BY c.embedding <=> %(qvec)s) AS vector_rank
            FROM chunks c
            WHERE (%(doc_id)s::int IS NULL OR c.document_id = %(doc_id)s)
            ORDER BY c.embedding <=> %(qvec)s
            LIMIT %(candidate_k)s
        ),
        keyword_candidates AS (
            SELECT
                c.id AS chunk_id,
                ts_rank_cd(c.tsv, q.tsq) AS keyword_score,
                ROW_NUMBER() OVER (ORDER BY ts_rank_cd(c.tsv, q.tsq) DESC) AS keyword_rank
            FROM chunks c
            CROSS JOIN q
            WHERE c.tsv @@ q.tsq
              AND (%(doc_id)s::int IS NULL OR c.document_id = %(doc_id)s)
            ORDER BY keyword_score DESC
            LIMIT %(candidate_k)s
        ),
        fused AS (
            SELECT
                COALESCE(v.chunk_id, k.chunk_id) AS chunk_id,
                v.vector_score,
                k.keyword_score,
                COALESCE(%(v_weight)s::double precision / (%(rrf_k)s + v.vector_rank), 0.0)
                + COALESCE(%(k_weight)s::double precision / (%(rrf_k)s + k.keyword_rank), 0.0)
                    AS score
            FROM vector_candidates v
            FULL OUTER JOIN keyword_candidates k ON v.chunk_id = k.chunk_id
        )
        SELECT
            c.id AS chunk_id,
            c.document_id,
            d.filename,
            d.source,
            c.chunk_index,
            c.content,
            c.metadata,
            f.score,
            f.vector_score,
            f.keyword_score
        FROM fused f
        JOIN chunks c ON c.id = f.chunk_id
        JOIN documents d ON d.id = c.document_id
        ORDER BY f.score DESC
        LIMIT %(top_k)s;
    """
    return conn.execute(
        sql,
        {
            "query": query,
            "qvec": query_vec,
            "doc_id": document_id,
            "candidate_k": candidate_k,
            "rrf_k": rrf_k,
            "v_weight": vector_weight,
            "k_weight": keyword_weight,
            "top_k": top_k,
        },
    ).fetchall()
