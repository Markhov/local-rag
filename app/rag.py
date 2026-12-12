"""RAG prompt construction and answer generation with inline source citations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

from app.config import Settings, get_settings
from app.ollama_client import OllamaClient
from app.retrieval import RetrievedChunk, SearchMode, search_chunks

SYSTEM_PROMPT = """You are a helpful, accurate local RAG assistant.
Answer the user's question using ONLY the provided context snippets below.
- Cite sources inline using bracketed numbers like [1], [2] that correspond to the context snippets.
- If the context does not contain enough information to answer the question, clearly say so instead of guessing.
- Keep answers concise, well-structured, and faithful to the source text."""


@dataclass
class RAGResponse:
    answer: str
    sources: list[RetrievedChunk]
    model: str
    mode: SearchMode


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with numbered citation headers for the LLM."""
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        meta_parts = [ch.filename]
        if "page" in ch.metadata:
            meta_parts.append(f"p. {ch.metadata['page']}")
        if "section" in ch.metadata:
            meta_parts.append(str(ch.metadata["section"]))
        header = f"[{idx}] ({' | '.join(meta_parts)})"
        blocks.append(f"{header}\n{ch.content}")
    return "\n\n---\n\n".join(blocks)


def build_messages(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Construct chat messages combining system instructions, optional history, and context."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    if history:
        # Include recent conversation turns (trimmed to avoid blowing context window)
        for msg in history[-6:]:
            role = msg.get("role")
            content = msg.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

    context = format_context(chunks)
    user_prompt = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using the context above and cite sources like [1]:"
    )
    messages.append({"role": "user", "content": user_prompt})
    return messages


def ask(
    question: str,
    *,
    mode: SearchMode = "hybrid",
    top_k: int | None = None,
    document_id: int | None = None,
    model: str | None = None,
    history: list[dict[str, str]] | None = None,
    settings: Settings | None = None,
    ollama: OllamaClient | None = None,
) -> RAGResponse:
    """Run retrieval + non-streaming generation."""
    cfg = settings or get_settings()
    client = ollama or OllamaClient(cfg)
    chosen_model = model or cfg.chat_model

    chunks = search_chunks(
        question,
        mode=mode,
        top_k=top_k,
        document_id=document_id,
        settings=cfg,
        ollama=client,
    )
    if not chunks:
        return RAGResponse(
            answer="I couldn't find any relevant chunks in your indexed documents for that query.",
            sources=[],
            model=chosen_model,
            mode=mode,
        )

    messages = build_messages(question, chunks, history=history)
    answer = client.chat(messages, model=chosen_model)
    return RAGResponse(
        answer=answer,
        sources=chunks,
        model=chosen_model,
        mode=mode,
    )


def ask_stream(
    question: str,
    *,
    mode: SearchMode = "hybrid",
    top_k: int | None = None,
    document_id: int | None = None,
    model: str | None = None,
    history: list[dict[str, str]] | None = None,
    settings: Settings | None = None,
    ollama: OllamaClient | None = None,
) -> tuple[list[RetrievedChunk], Iterator[str], str]:
    """Run retrieval first, then return (chunks, token_iterator, model_name)."""
    cfg = settings or get_settings()
    client = ollama or OllamaClient(cfg)
    chosen_model = model or cfg.chat_model

    chunks = search_chunks(
        question,
        mode=mode,
        top_k=top_k,
        document_id=document_id,
        settings=cfg,
        ollama=client,
    )

    if not chunks:
        def _empty() -> Iterator[str]:
            yield "I couldn't find any relevant chunks in your indexed documents for that query."

        return [], _empty(), chosen_model

    messages = build_messages(question, chunks, history=history)
    stream = client.chat_stream(messages, model=chosen_model)
    return chunks, stream, chosen_model
