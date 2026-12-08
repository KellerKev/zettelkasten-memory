"""Rerankers: a second, slower and more precise look at the top candidates.

First-stage search (TF-IDF, embeddings or both) compares a query and a memory
as two separate vectors. A reranker reads them together, the question next to
each candidate, and scores how well the candidate answers it. That is too
slow for a whole store but cheap for the top few dozen, which is how
``ZettelMemory(reranker=..., rerank_depth=30)`` uses it.

A reranker is anything with ``rerank(query, texts) -> list[float]``, scores in
0..1, higher is better. Built in:

- ``CrossEncoderReranker``: a local cross-encoder through sentence-transformers
  (``pip install sentence-transformers``); default
  ``cross-encoder/ms-marco-MiniLM-L-6-v2`` (22M parameters, runs on a CPU).
- ``HTTPReranker``: the rerank API shape Cohere, Jina, Voyage and llama.cpp's
  ``llama-server --reranking`` share: POST ``{model, query, documents}``,
  answer ``results`` (or ``data``) of ``{index, relevance_score}``.

``get_reranker(name, **kwargs)`` builds one by name: ``cross-encoder``,
``cohere``, ``jina``, ``voyage``, ``llamacpp`` or ``http``. API keys come from
environment variables only (``COHERE_API_KEY``, ``JINA_API_KEY``,
``VOYAGE_API_KEY``, or the one named by ``api_key_env``).

Measured on LoCoMo, see the guide's "How search ranks".
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, texts: list[str]) -> list[float]:
        """Relevance of each text to *query*, 0..1, in input order."""
        ...


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


class CrossEncoderReranker:
    """A local cross-encoder (sentence-transformers). Raw logits are mapped to
    0..1 with a sigmoid, so scores stay comparable across queries."""

    def __init__(
        self,
        model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        batch_size: int = 32,
        max_length: int = 512,
        device: str | None = None,
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "CrossEncoderReranker needs sentence-transformers: "
                "pip install 'zettelkasten-memory[rerank-local]'"
            ) from exc
        self.model_name = model
        self.batch_size = batch_size
        self._model = CrossEncoder(model, max_length=max_length, device=device)

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        logits = self._model.predict(
            [(query, t) for t in texts], batch_size=self.batch_size, show_progress_bar=False
        )
        return [_sigmoid(float(x)) for x in logits]


class HTTPReranker:
    """A rerank API (Cohere / Jina / Voyage / llama.cpp shape). Uses urllib;
    no extra packages."""

    def __init__(
        self,
        base_url: str,
        model: str | None = None,
        *,
        path: str = "/rerank",
        api_key_env: str | None = None,
        timeout: float = 30.0,
        documents_field: str = "documents",
    ) -> None:
        self.url = base_url.rstrip("/") + path
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.documents_field = documents_field

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        import urllib.request

        body: dict[str, Any] = {"query": query, self.documents_field: list(texts)}
        if self.model:
            body["model"] = self.model
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise RuntimeError(f"{self.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            self.url, data=json.dumps(body).encode(), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode())
        items = data.get("results") or data.get("data") or []
        scores = [0.0] * len(texts)
        for item in items:
            i = int(item["index"])
            if 0 <= i < len(texts):
                s = float(item.get("relevance_score", item.get("score", 0.0)))
                # llama.cpp returns raw logits; the hosted APIs return 0..1
                scores[i] = s if 0.0 <= s <= 1.0 else _sigmoid(s)
        return scores


_PRESETS: dict[str, dict[str, Any]] = {
    "cohere": {
        "base_url": "https://api.cohere.com/v2",
        "model": "rerank-v3.5",
        "api_key_env": "COHERE_API_KEY",
    },
    "jina": {
        "base_url": "https://api.jina.ai/v1",
        "model": "jina-reranker-v2-base-multilingual",
        "api_key_env": "JINA_API_KEY",
    },
    "voyage": {
        "base_url": "https://api.voyageai.com/v1",
        "model": "rerank-2",
        "api_key_env": "VOYAGE_API_KEY",
    },
    "llamacpp": {"base_url": "http://localhost:8080/v1", "model": None, "api_key_env": None},
}


def get_reranker(name: str, **kwargs: Any) -> Reranker:
    """Build a reranker by name; *kwargs* override the preset (``model``,
    ``base_url``, ...)."""
    name = name.lower()
    if name in ("cross-encoder", "crossencoder", "local"):
        return CrossEncoderReranker(**kwargs)
    if name == "http":
        return HTTPReranker(**kwargs)
    if name in _PRESETS:
        cfg = {**_PRESETS[name], **{k: v for k, v in kwargs.items() if v is not None}}
        return HTTPReranker(**cfg)
    raise ValueError(
        f"unknown reranker {name!r}: cross-encoder, cohere, jina, voyage, llamacpp or http"
    )
