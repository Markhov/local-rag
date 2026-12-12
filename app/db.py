"""PostgreSQL + pgvector connection pool and schema management."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import Settings, get_settings

_pool: ConnectionPool | None = None


def _configure_connection(conn: psycopg.Connection[Any]) -> None:
    """Register pgvector type adapter on every connection if the extension exists."""
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        # Extension not created yet (e.g. before init_db runs).
        pass


def get_pool(settings: Settings | None = None) -> ConnectionPool:
    """Return (or lazily initialize) the global PostgreSQL connection pool."""
    global _pool
    if _pool is None:
        cfg = settings or get_settings()
        _pool = ConnectionPool(
            conninfo=cfg.database_url,
            min_size=1,
            max_size=10,
            configure=_configure_connection,
            kwargs={"row_factory": dict_row},
            open=True,
        )
    return _pool


def close_pool() -> None:
    """Close the global connection pool cleanly."""
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def get_conn(settings: Settings | None = None) -> Iterator[psycopg.Connection[Any]]:
    """Yield a pooled PostgreSQL connection."""
    pool = get_pool(settings)
    with pool.connection() as conn:
        yield conn


def init_db(settings: Settings | None = None) -> dict[str, Any]:
    """Initialize pgvector extension, tables, and hybrid-search indexes.

    Raises RuntimeError with actionable instructions if pgvector is not available.
    """
    cfg = settings or get_settings()
    if cfg.embed_dim <= 0:
        raise ValueError(f"embed_dim must be positive, got {cfg.embed_dim}")

    with psycopg.connect(cfg.database_url, row_factory=dict_row) as conn:
        ext_avail = conn.execute(
            "SELECT default_version, installed_version "
            "FROM pg_available_extensions WHERE name = 'vector'"
        ).fetchone()

        if ext_avail is None:
            pg_ver = conn.execute("SHOW server_version").fetchone()
            ver_str = pg_ver["server_version"] if pg_ver else "unknown"
            raise RuntimeError(
                f"The 'vector' (pgvector) extension is not installed on your PostgreSQL "
                f"server (version {ver_str}).\n"
                "Install pgvector for your PostgreSQL version (e.g. build/copy pgvector "
                "DLL + extension files into PostgreSQL's lib/ and share/extension/ folders, "
                "or run the pgvector/pgvector Docker image) and re-run `init`."
            )

        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()
        register_vector(conn)

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id SERIAL PRIMARY KEY,
                source TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                content_hash TEXT UNIQUE NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                chunk_count INT NOT NULL DEFAULT 0,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """
        )

        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id SERIAL PRIMARY KEY,
                document_id INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INT NOT NULL,
                content TEXT NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                embedding vector({cfg.embed_dim}) NOT NULL,
                tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
            );
            """
        )

        # Verify existing vector column dimension matches configuration
        dim_row = conn.execute(
            """
            SELECT format_type(a.atttypid, a.atttypmod) AS col_type
            FROM pg_attribute a
            JOIN pg_class c ON a.attrelid = c.oid
            WHERE c.relname = 'chunks' AND a.attname = 'embedding' AND NOT a.attisdropped
            """
        ).fetchone()
        expected_type = f"vector({cfg.embed_dim})"
        if dim_row and dim_row["col_type"] != expected_type:
            raise RuntimeError(
                f"Existing chunks.embedding column has type {dim_row['col_type']}, "
                f"but EMBED_DIM is configured as {cfg.embed_dim} ({expected_type}). "
                "Update EMBED_DIM in .env or recreate the chunks table."
            )

        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
            ON chunks USING hnsw (embedding vector_cosine_ops);
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
            ON chunks USING gin (tsv);
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_chunks_document_id
            ON chunks (document_id);
            """
        )
        conn.commit()

        ext_info = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
        pg_info = conn.execute("SHOW server_version").fetchone()

    # Reset pool so subsequent connections register the newly created vector type
    close_pool()

    return {
        "postgres_version": pg_info["server_version"] if pg_info else "unknown",
        "pgvector_version": ext_info["extversion"] if ext_info else "unknown",
        "embed_dim": cfg.embed_dim,
    }


def check_db_health(settings: Settings | None = None) -> dict[str, Any]:
    """Check Postgres connectivity, pgvector extension status, and table counts."""
    cfg = settings or get_settings()
    try:
        with psycopg.connect(cfg.database_url, row_factory=dict_row, connect_timeout=5) as conn:
            pg_ver = conn.execute("SHOW server_version").fetchone()
            ext = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
            tables = conn.execute(
                """
                SELECT table_name FROM information_schema.tables
                WHERE table_schema = 'public' AND table_name IN ('documents', 'chunks')
                """
            ).fetchall()
            table_names = {row["table_name"] for row in tables}
            initialized = {"documents", "chunks"}.issubset(table_names)

            doc_count = 0
            chunk_count = 0
            if initialized:
                doc_count = conn.execute("SELECT COUNT(*) AS c FROM documents").fetchone()["c"]
                chunk_count = conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()["c"]

            return {
                "ok": True,
                "postgres_version": pg_ver["server_version"] if pg_ver else "unknown",
                "pgvector_installed": ext is not None,
                "pgvector_version": ext["extversion"] if ext else None,
                "schema_initialized": initialized,
                "document_count": doc_count,
                "chunk_count": chunk_count,
            }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
        }
