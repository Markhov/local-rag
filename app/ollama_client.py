"""HTTP client for local Ollama embeddings and chat generation."""

from __future__ import annotations

import json
from typing import Any, Iterator

import httpx

from app.config import Settings, get_settings


class OllamaError(RuntimeError):
    """Raised when Ollama is unreachable or returns an error."""


class OllamaClient:
    """Thin client wrapping Ollama's local REST API."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.base_url = self.settings.ollama_base_url.rstrip("/")
        self.timeout = self.settings.ollama_timeout

    def check_health(self) -> dict[str, Any]:
        """Check Ollama connectivity and list locally available models."""
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
            models = [m.get("name", "") for m in data.get("models", [])]
            return {
                "ok": True,
                "base_url": self.base_url,
                "models": models,
                "embed_model": self.settings.embed_model,
                "chat_model": self.settings.chat_model,
                "embed_model_available": self._model_present(self.settings.embed_model, models),
                "chat_model_available": self._model_present(self.settings.chat_model, models),
            }
        except Exception as exc:
            return {
                "ok": False,
                "base_url": self.base_url,
                "error": str(exc),
                "models": [],
            }

    @staticmethod
    def _model_present(target: str, available: list[str]) -> bool:
        target_norm = target.strip().lower()
        for name in available:
            n = name.strip().lower()
            if n == target_norm or n.split(":")[0] == target_norm:
                return True
        return False

    def embed_texts(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        """Generate vector embeddings for one or more texts via Ollama."""
        if not texts:
            return []
        embed_model = model or self.settings.embed_model

        with httpx.Client(timeout=self.timeout) as client:
            # Prefer modern batch endpoint /api/embed (Ollama >= 0.2)
            resp = client.post(
                f"{self.base_url}/api/embed",
                json={"model": embed_model, "input": texts},
            )
            if resp.status_code == 404:
                # Fallback to legacy single-prompt endpoint /api/embeddings
                vectors: list[list[float]] = []
                for text in texts:
                    r = client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": embed_model, "prompt": text},
                    )
                    self._raise_for_ollama(r, embed_model)
                    vectors.append(r.json()["embedding"])
                return vectors

            self._raise_for_ollama(resp, embed_model)
            payload = resp.json()
            embeddings = payload.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(texts):
                raise OllamaError(
                    f"Unexpected embeddings response from Ollama for model '{embed_model}'."
                )
            return embeddings

    def embed_query(self, text: str, model: str | None = None) -> list[float]:
        """Generate a single embedding vector for a query string."""
        return self.embed_texts([text], model=model)[0]

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Generate a complete chat response from Ollama."""
        chat_model = model or self.settings.chat_model
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": chat_model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": temperature},
                },
            )
            self._raise_for_ollama(resp, chat_model)
            return resp.json().get("message", {}).get("content", "")

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        """Stream chat response tokens from Ollama as they arrive."""
        chat_model = model or self.settings.chat_model
        with httpx.Client(timeout=self.timeout) as client:
            with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json={
                    "model": chat_model,
                    "messages": messages,
                    "stream": True,
                    "options": {"temperature": temperature},
                },
            ) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    self._raise_for_ollama(resp, chat_model)
                for line in resp.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise OllamaError(str(data["error"]))
                    token = data.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if data.get("done"):
                        break

    @staticmethod
    def _raise_for_ollama(resp: httpx.Response, model: str) -> None:
        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("error", detail)
            except Exception:
                pass
            raise OllamaError(
                f"Ollama request failed ({resp.status_code}) for model '{model}': {detail}"
            )
