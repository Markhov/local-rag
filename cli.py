"""Command-line interface for Local RAG (PostgreSQL + pgvector + Ollama)."""

from __future__ import annotations

import argparse
import sys

import uvicorn

from app.config import get_settings
from app.db import check_db_health, close_pool, init_db
from app.ingest import delete_document, ingest_path, list_documents
from app.ollama_client import OllamaClient
from app.rag import ask_stream
from app.retrieval import search_chunks


def cmd_init(_: argparse.Namespace) -> int:
    info = init_db()
    print(
        f"Database initialized successfully.\n"
        f"  PostgreSQL : {info['postgres_version']}\n"
        f"  pgvector   : {info['pgvector_version']}\n"
        f"  embed_dim  : {info['embed_dim']}"
    )
    return 0


def cmd_status(_: argparse.Namespace) -> int:
    cfg = get_settings()
    db = check_db_health(cfg)
    ol = OllamaClient(cfg).check_health()

    print("=== PostgreSQL ===")
    if db.get("ok"):
        print(f"  Connected         : yes (PostgreSQL {db['postgres_version']})")
        print(f"  pgvector          : {'yes (' + str(db['pgvector_version']) + ')' if db['pgvector_installed'] else 'NO'}")
        print(f"  Schema ready      : {'yes' if db['schema_initialized'] else 'no (run: python cli.py init)'}")
        print(f"  Indexed data      : {db['document_count']} documents, {db['chunk_count']} chunks")
    else:
        print(f"  Connected         : NO ({db.get('error')})")

    print("\n=== Ollama ===")
    if ol.get("ok"):
        print(f"  Connected         : yes ({ol['base_url']})")
        print(f"  Embed model       : {cfg.embed_model} ({'available' if ol['embed_model_available'] else 'MISSING - run: ollama pull ' + cfg.embed_model})")
        print(f"  Chat model        : {cfg.chat_model} ({'available' if ol['chat_model_available'] else 'MISSING - run: ollama pull ' + cfg.chat_model})")
        print(f"  Installed models  : {', '.join(ol['models']) or '(none)'}")
    else:
        print(f"  Connected         : NO ({ol.get('error')})")

    return 0 if (db.get("ok") and ol.get("ok")) else 1


def cmd_ingest(args: argparse.Namespace) -> int:
    results = ingest_path(args.path, force=args.force)
    if not results:
        print(f"No supported files (.pdf, .md, .markdown, .txt) found in: {args.path}")
        return 0
    for r in results:
        print(f"[{r.status.upper():7}] {r.filename} -> {r.chunk_count} chunks ({r.message})")
    return 0


def cmd_list(_: argparse.Namespace) -> int:
    docs = list_documents()
    if not docs:
        print("No documents indexed.")
        return 0
    print(f"{'ID':>4}  {'TYPE':<8}  {'CHUNKS':>6}  {'FILENAME':<32}  SOURCE")
    print("-" * 80)
    for d in docs:
        print(
            f"{d['id']:>4}  {d['file_type']:<8}  {d['chunk_count']:>6}  "
            f"{d['filename'][:32]:<32}  {d['source']}"
        )
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    ok = delete_document(args.document_id)
    if ok:
        print(f"Deleted document {args.document_id} and its chunks.")
        return 0
    print(f"Document {args.document_id} not found.", file=sys.stderr)
    return 1


def cmd_search(args: argparse.Namespace) -> int:
    results = search_chunks(
        args.query,
        mode=args.mode,
        top_k=args.top_k,
        document_id=args.doc_id,
    )
    if not results:
        print("No matching chunks found.")
        return 0
    for idx, ch in enumerate(results, start=1):
        meta = []
        if "page" in ch.metadata:
            meta.append(f"p. {ch.metadata['page']}")
        if "section" in ch.metadata:
            meta.append(str(ch.metadata["section"]))
        loc = f" ({' | '.join(meta)})" if meta else ""
        scores = [f"score={ch.score:.4f}"]
        if ch.vector_score is not None:
            scores.append(f"vec={ch.vector_score:.3f}")
        if ch.keyword_score is not None:
            scores.append(f"kw={ch.keyword_score:.3f}")
        print(f"\n[{idx}] {ch.filename}{loc}  [{', '.join(scores)}]")
        snippet = ch.content.replace("\n", " ")
        print(f"    {snippet[:260]}{'...' if len(snippet) > 260 else ''}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    chunks, token_iter, chosen_model = ask_stream(
        args.question,
        mode=args.mode,
        top_k=args.top_k,
        document_id=args.doc_id,
        model=args.model,
    )
    print(f"(mode={args.mode}, model={chosen_model}, sources={len(chunks)})\n")
    for token in token_iter:
        print(token, end="", flush=True)
    print("\n")
    if chunks:
        print("Sources:")
        for idx, ch in enumerate(chunks, start=1):
            meta = []
            if "page" in ch.metadata:
                meta.append(f"p. {ch.metadata['page']}")
            if "section" in ch.metadata:
                meta.append(str(ch.metadata["section"]))
            suffix = f" ({' | '.join(meta)})" if meta else ""
            print(f"  [{idx}] {ch.filename}{suffix} [score={ch.score:.4f}]")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    cfg = get_settings()
    uvicorn.run(
        "app.api:app",
        host=args.host or cfg.host,
        port=args.port or cfg.port,
        reload=args.reload,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-rag",
        description="Local RAG CLI powered by PostgreSQL (pgvector + tsvector) and Ollama",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize pgvector extension, tables, and indexes")
    p_init.set_defaults(func=cmd_init)

    p_status = sub.add_parser("status", help="Check PostgreSQL, pgvector, and Ollama health")
    p_status.set_defaults(func=cmd_status)

    p_ingest = sub.add_parser("ingest", help="Ingest a file or folder (.pdf, .md, .txt)")
    p_ingest.add_argument("path", help="File or directory path to ingest")
    p_ingest.add_argument("--force", action="store_true", help="Re-index even if unchanged")
    p_ingest.set_defaults(func=cmd_ingest)

    p_list = sub.add_parser("list", help="List indexed documents")
    p_list.set_defaults(func=cmd_list)

    p_del = sub.add_parser("delete", help="Delete an indexed document by ID")
    p_del.add_argument("document_id", type=int, help="Document ID to delete")
    p_del.set_defaults(func=cmd_delete)

    p_search = sub.add_parser("search", help="Inspect hybrid, vector, or keyword retrieval results")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--doc-id", type=int, default=None, help="Filter to a single document ID")
    p_search.set_defaults(func=cmd_search)

    p_ask = sub.add_parser("ask", help="Ask a question with streamed RAG answer and citations")
    p_ask.add_argument("question", help="Question to answer")
    p_ask.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--doc-id", type=int, default=None, help="Filter to a single document ID")
    p_ask.add_argument("--model", default=None, help="Override Ollama chat model")
    p_ask.set_defaults(func=cmd_ask)

    p_serve = sub.add_parser("serve", help="Run the FastAPI server and Web UI")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        close_pool()


if __name__ == "__main__":
    raise SystemExit(main())
