"""Document parsing (PDF, Markdown, TXT), chunking, embedding, and PostgreSQL ingestion."""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pgvector import Vector
from pypdf import PdfReader

from app.config import Settings, get_settings
from app.db import get_conn
from app.ollama_client import OllamaClient

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}


@dataclass
class TextSegment:
    """A logical piece of extracted text (e.g. a PDF page or Markdown section)."""

    text: str
    metadata: dict[str, Any]


@dataclass
class ChunkDraft:
    chunk_index: int
    content: str
    metadata: dict[str, Any]


@dataclass
class IngestResult:
    status: str  # "indexed", "skipped", "empty"
    filename: str
    source: str
    document_id: int | None
    chunk_count: int
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_segments(filename: str, data: bytes) -> tuple[str, list[TextSegment]]:
    """Extract structured text segments from PDF, Markdown, or plain text bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        return "pdf", _extract_pdf(data)

    text = _decode_text(data)
    if ext in (".md", ".markdown"):
        return "markdown", _extract_markdown(text)
    return "text", _extract_plain_text(text)


def _decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="replace")


def _extract_pdf(data: bytes) -> list[TextSegment]:
    reader = PdfReader(io.BytesIO(data))
    segments: list[TextSegment] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = _normalize_whitespace(raw)
        if cleaned:
            segments.append(TextSegment(text=cleaned, metadata={"page": page_num}))
    return segments


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _extract_markdown(text: str) -> list[TextSegment]:
    """Split Markdown by heading hierarchy while tracking section breadcrumbs."""
    lines = text.splitlines()
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    segments: list[TextSegment] = []
    in_code_block = False

    def flush() -> None:
        content = _normalize_whitespace("\n".join(buffer))
        if content:
            meta: dict[str, Any] = {}
            if heading_stack:
                meta["section"] = " > ".join(title for _, title in heading_stack)
            segments.append(TextSegment(text=content, metadata=meta))
        buffer.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            buffer.append(line)
            continue

        if not in_code_block:
            match = _HEADING_RE.match(stripped)
            if match:
                flush()
                level = len(match.group(1))
                title = match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                buffer.append(line)
                continue

        buffer.append(line)

    flush()
    return segments


def _extract_plain_text(text: str) -> list[TextSegment]:
    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return []
    return [TextSegment(text=cleaned, metadata={})]


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Recursively split text along paragraph, line, sentence, and word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    separators = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]
    return _recursive_split(cleaned, separators, chunk_size, chunk_overlap)


def _recursive_split(
    text: str,
    separators: list[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "":
        # Hard character window fallback
        step = max(1, chunk_size - chunk_overlap)
        return [
            text[i : i + chunk_size].strip()
            for i in range(0, len(text), step)
            if text[i : i + chunk_size].strip()
        ]

    parts = text.split(sep)
    if len(parts) == 1:
        return _recursive_split(text, remaining_seps, chunk_size, chunk_overlap)

    # Re-attach sentence-ending punctuation when splitting on ". ", "? ", "! "
    keep_punct = sep.endswith(" ") and len(sep) == 2
    pieces: list[str] = []
    for idx, part in enumerate(parts):
        if not part:
            continue
        if keep_punct and idx < len(parts) - 1:
            pieces.append(part + sep[0])
        else:
            pieces.append(part)

    joiner = " " if keep_punct else sep

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for piece in pieces:
        piece_len = len(piece)
        if piece_len > chunk_size:
            if current:
                chunks.append(joiner.join(current).strip())
                current = []
                current_len = 0
            chunks.extend(_recursive_split(piece, remaining_seps, chunk_size, chunk_overlap))
            continue

        added_len = piece_len if not current else len(joiner) + piece_len
        if current and current_len + added_len > chunk_size:
            chunk_str = joiner.join(current).strip()
            if chunk_str:
                chunks.append(chunk_str)

            # Build overlap tail from existing pieces
            overlap_pieces: list[str] = []
            overlap_len = 0
            for prev in reversed(current):
                extra = len(prev) if not overlap_pieces else len(joiner) + len(prev)
                if overlap_len + extra > chunk_overlap:
                    break
                overlap_pieces.insert(0, prev)
                overlap_len += extra

            current = overlap_pieces + [piece]
            current_len = sum(len(p) for p in current) + len(joiner) * max(0, len(current) - 1)
        else:
            current.append(piece)
            current_len += added_len

    if current:
        chunk_str = joiner.join(current).strip()
        if chunk_str:
            chunks.append(chunk_str)

    return chunks


def build_chunks(
    segments: list[TextSegment],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[ChunkDraft]:
    """Turn extracted document segments into indexed chunks with preserved metadata."""
    drafts: list[ChunkDraft] = []
    chunk_index = 0
    for seg in segments:
        for piece in split_text(seg.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            drafts.append(
                ChunkDraft(
                    chunk_index=chunk_index,
                    content=piece,
                    metadata=dict(seg.metadata),
                )
            )
            chunk_index += 1
    return drafts


def ingest_bytes(
    filename: str,
    data: bytes,
    *,
    source: str | None = None,
    force: bool = False,
    batch_size: int = 32,
    settings: Settings | None = None,
    ollama: OllamaClient | None = None,
) -> IngestResult:
    """Parse, chunk, embed, and store a document's bytes in PostgreSQL."""
    cfg = settings or get_settings()
    src = source or filename
    content_hash = hashlib.sha256(data).hexdigest()

    file_type, segments = extract_segments(filename, data)
    drafts = build_chunks(
        segments,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    if not drafts:
        return IngestResult(
            status="empty",
            filename=filename,
            source=src,
            document_id=None,
            chunk_count=0,
            message="No extractable text found in document.",
        )

    # Check deduplication before paying embedding cost
    with get_conn(cfg) as conn:
        existing = conn.execute(
            "SELECT id, chunk_count FROM documents WHERE content_hash = %s",
            (content_hash,),
        ).fetchone()
        if existing and not force:
            return IngestResult(
                status="skipped",
                filename=filename,
                source=src,
                document_id=existing["id"],
                chunk_count=existing["chunk_count"],
                message="Identical content already indexed (use force=True to re-index).",
            )

    # Generate embeddings in batches via Ollama
    client = ollama or OllamaClient(cfg)
    embeddings: list[list[float]] = []
    texts = [d.content for d in drafts]
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        embeddings.extend(client.embed_texts(batch))

    if embeddings and len(embeddings[0]) != cfg.embed_dim:
        raise ValueError(
            f"Embedding model '{cfg.embed_model}' returned {len(embeddings[0])} dimensions, "
            f"but EMBED_DIM is configured as {cfg.embed_dim}. Update EMBED_DIM in .env and re-init."
        )

    # Insert document + chunks atomically
    with get_conn(cfg) as conn:
        if force:
            conn.execute("DELETE FROM documents WHERE content_hash = %s", (content_hash,))

        doc_row = conn.execute(
            """
            INSERT INTO documents (source, filename, file_type, content_hash, metadata, chunk_count)
            VALUES (%s, %s, %s, %s, %s::jsonb, %s)
            RETURNING id
            """,
            (
                src,
                filename,
                file_type,
                content_hash,
                json.dumps({"size_bytes": len(data)}),
                len(drafts),
            ),
        ).fetchone()
        doc_id = doc_row["id"]

        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks (document_id, chunk_index, content, metadata, embedding)
                VALUES (%s, %s, %s, %s::jsonb, %s)
                """,
                [
                    (
                        doc_id,
                        draft.chunk_index,
                        draft.content,
                        json.dumps(draft.metadata),
                        Vector(vec),
                    )
                    for draft, vec in zip(drafts, embeddings)
                ],
            )
        conn.commit()

    return IngestResult(
        status="indexed",
        filename=filename,
        source=src,
        document_id=doc_id,
        chunk_count=len(drafts),
        message=f"Indexed {len(drafts)} chunks.",
    )


def ingest_file(
    path: str | Path,
    *,
    force: bool = False,
    settings: Settings | None = None,
    ollama: OllamaClient | None = None,
) -> IngestResult:
    """Ingest a single file from disk."""
    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")
    return ingest_bytes(
        filename=file_path.name,
        data=file_path.read_bytes(),
        source=str(file_path),
        force=force,
        settings=settings,
        ollama=ollama,
    )


def ingest_path(
    path: str | Path,
    *,
    force: bool = False,
    settings: Settings | None = None,
    ollama: OllamaClient | None = None,
) -> list[IngestResult]:
    """Ingest a single file or recursively ingest all supported files in a directory."""
    target = Path(path).resolve()
    if target.is_file():
        return [ingest_file(target, force=force, settings=settings, ollama=ollama)]
    if not target.is_dir():
        raise FileNotFoundError(f"Path not found: {target}")

    files = sorted(
        p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return [
        ingest_file(f, force=force, settings=settings, ollama=ollama)
        for f in files
    ]


def list_documents(settings: Settings | None = None) -> list[dict[str, Any]]:
    """List all indexed documents ordered by most recent first."""
    cfg = settings or get_settings()
    with get_conn(cfg) as conn:
        rows = conn.execute(
            """
            SELECT id, source, filename, file_type, chunk_count, metadata, created_at
            FROM documents
            ORDER BY created_at DESC, id DESC
            """
        ).fetchall()
    return [
        {
            **r,
            "created_at": r["created_at"].isoformat() if r.get("created_at") else None,
        }
        for r in rows
    ]


def delete_document(document_id: int, settings: Settings | None = None) -> bool:
    """Delete a document and cascade-delete all its chunks."""
    cfg = settings or get_settings()
    with get_conn(cfg) as conn:
        cur = conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
        conn.commit()
        return cur.rowcount > 0
