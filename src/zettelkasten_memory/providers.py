"""
Pre-built embedding providers for EmbeddingBackend.

Each provider implements ``__call__(texts: list[str]) -> np.ndarray`` so it
can be passed directly as ``embed_fn``::

    from zettelkasten_memory import EmbeddingBackend
    from zettelkasten_memory.providers import OpenAIEmbeddings

    backend = EmbeddingBackend(embed_fn=OpenAIEmbeddings())
    # or via convenience constructor:
    backend = EmbeddingBackend.from_provider("openai")

All providers read API keys from environment variables by default, but also
accept them as constructor parameters.  External dependencies are imported
lazily — a missing package gives a clear error message.
"""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np

# ------------------------------------------------------------------
# Base
# ------------------------------------------------------------------


class EmbeddingRefused(RuntimeError):
    """The embedding service declined these texts, as opposed to failing: a
    gateway policy that keeps some content from a remote model, say. Asking
    again gives the same answer, so it is not retried, and the backends keep
    such a memory in the keyword index only instead of failing the store.

    Raise it from your own ``embed_fn`` for the same treatment."""


class _BaseProvider:
    """Shared retry / batching logic."""

    def __init__(self, *, batch_size: int = 64, max_retries: int = 3) -> None:
        self.batch_size = batch_size
        self.max_retries = max_retries

    @property
    def embedder_id(self) -> str:
        """Which model this provider embeds with (``Class:model``). Stored with
        a store's vectors, so loading it with another model re-embeds instead
        of comparing vectors of two models."""
        model = getattr(self, "model", None) or getattr(self, "model_name", None) or ""
        return f"{type(self).__name__}:{model}"

    def __call__(self, texts: list[str]) -> np.ndarray:
        all_embeddings: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            emb = self._embed_with_retry(batch)
            all_embeddings.append(np.asarray(emb, dtype=np.float32))
        return np.vstack(all_embeddings)

    def _embed_with_retry(self, texts: list[str]) -> np.ndarray:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self._embed_batch(texts)
            except EmbeddingRefused:
                raise
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries - 1:
                    time.sleep(2**attempt * 0.5)
        raise RuntimeError(
            f"{self.__class__.__name__}: all {self.max_retries} retries failed"
        ) from last_err

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


# ------------------------------------------------------------------
# OpenAI
# ------------------------------------------------------------------


class OpenAIEmbeddings(_BaseProvider):
    """OpenAI embeddings provider.

    Requires ``openai`` package and ``OPENAI_API_KEY`` env var (or pass *api_key*).

    Usage::

        embed_fn = OpenAIEmbeddings()                          # defaults
        embed_fn = OpenAIEmbeddings(model="text-embedding-3-large")
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int = 64,
        max_retries: int = 3,
    ) -> None:
        super().__init__(batch_size=batch_size, max_retries=max_retries)
        self.model = model
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base_url = base_url
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError:
                raise ImportError(
                    "OpenAIEmbeddings requires the 'openai' package. "
                    "Install it with: pip install openai"
                )
            self._client = OpenAI(api_key=self._api_key, base_url=self._base_url)
        return self._client

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        client = self._get_client()
        resp = client.embeddings.create(input=texts, model=self.model)
        return np.array([e.embedding for e in resp.data], dtype=np.float32)


# ------------------------------------------------------------------
# Cohere
# ------------------------------------------------------------------


class CohereEmbeddings(_BaseProvider):
    """Cohere embeddings provider.

    Requires ``cohere`` package and ``COHERE_API_KEY`` env var (or pass *api_key*).

    Usage::

        embed_fn = CohereEmbeddings()
        embed_fn = CohereEmbeddings(model="embed-multilingual-v3.0")
    """

    def __init__(
        self,
        model: str = "embed-english-v3.0",
        *,
        input_type: str = "search_document",
        api_key: str | None = None,
        batch_size: int = 64,
        max_retries: int = 3,
    ) -> None:
        super().__init__(batch_size=batch_size, max_retries=max_retries)
        self.model = model
        self.input_type = input_type
        self._api_key = api_key or os.environ.get("COHERE_API_KEY")
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                import cohere
            except ImportError:
                raise ImportError(
                    "CohereEmbeddings requires the 'cohere' package. "
                    "Install it with: pip install cohere"
                )
            self._client = cohere.Client(api_key=self._api_key)
        return self._client

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        client = self._get_client()
        resp = client.embed(
            texts=texts,
            model=self.model,
            input_type=self.input_type,
        )
        return np.array(resp.embeddings, dtype=np.float32)


# ------------------------------------------------------------------
# Voyage
# ------------------------------------------------------------------


class VoyageEmbeddings(_BaseProvider):
    """Voyage AI embeddings provider.

    Requires ``voyageai`` package and ``VOYAGE_API_KEY`` env var (or pass *api_key*).

    Usage::

        embed_fn = VoyageEmbeddings()
        embed_fn = VoyageEmbeddings(model="voyage-3-lite")
    """

    def __init__(
        self,
        model: str = "voyage-3",
        *,
        api_key: str | None = None,
        batch_size: int = 64,
        max_retries: int = 3,
    ) -> None:
        super().__init__(batch_size=batch_size, max_retries=max_retries)
        self.model = model
        self._api_key = api_key or os.environ.get("VOYAGE_API_KEY")
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                import voyageai
            except ImportError:
                raise ImportError(
                    "VoyageEmbeddings requires the 'voyageai' package. "
                    "Install it with: pip install voyageai"
                )
            self._client = voyageai.Client(api_key=self._api_key)
        return self._client

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        client = self._get_client()
        resp = client.embed(texts, model=self.model)
        return np.array(resp.embeddings, dtype=np.float32)


# ------------------------------------------------------------------
# Sentence Transformers (local)
# ------------------------------------------------------------------


class SentenceTransformerEmbeddings(_BaseProvider):
    """Local sentence-transformers provider.

    Requires ``sentence-transformers`` package.  No API key needed.

    Usage::

        embed_fn = SentenceTransformerEmbeddings()
        embed_fn = SentenceTransformerEmbeddings(model="all-mpnet-base-v2")
    """

    def __init__(
        self,
        model: str = "all-MiniLM-L6-v2",
        *,
        batch_size: int = 64,
        max_retries: int = 3,
    ) -> None:
        super().__init__(batch_size=batch_size, max_retries=max_retries)
        self.model_name = model
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "SentenceTransformerEmbeddings requires the 'sentence-transformers' "
                    "package. Install it with: pip install sentence-transformers"
                )
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        model = self._get_model()
        return np.asarray(model.encode(texts), dtype=np.float32)


# ------------------------------------------------------------------
# Ollama (local)
# ------------------------------------------------------------------


class OllamaEmbeddings(_BaseProvider):
    """Ollama local embeddings provider.

    Calls the Ollama REST API at ``base_url`` (default ``http://localhost:11434``).
    No API key needed — just a running Ollama instance with an embedding model.

    Usage::

        embed_fn = OllamaEmbeddings()                            # defaults to nomic-embed-text
        embed_fn = OllamaEmbeddings(model="mxbai-embed-large")
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        *,
        base_url: str = "http://localhost:11434",
        batch_size: int = 64,
        max_retries: int = 3,
        timeout: float = 30.0,
    ) -> None:
        super().__init__(batch_size=batch_size, max_retries=max_retries)
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        import urllib.error
        import urllib.request
        import json as _json

        payload = _json.dumps({"model": self.model, "input": texts}).encode()
        req = urllib.request.Request(
            f"{self.base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = _json.loads(resp.read())
        return np.array(data["embeddings"], dtype=np.float32)


# ------------------------------------------------------------------
# Snowflake Cortex
# ------------------------------------------------------------------


class SnowflakeCortexEmbeddings(_BaseProvider):
    """Snowflake Cortex embedding provider.

    Calls the Cortex REST API using a PAT (Programmatic Access Token).
    No extra packages needed — uses ``urllib`` directly.

    Usage::

        embed_fn = SnowflakeCortexEmbeddings(
            account="myorg-myaccount",   # or set SNOWFLAKE_ACCOUNT
            token="pat-secret-here",     # or set SNOWFLAKE_PAT_TOKEN
        )
        embed_fn = SnowflakeCortexEmbeddings(model="snowflake-arctic-embed-l-v2.0")

    Available models:
        - ``snowflake-arctic-embed-m-v1.5`` (768 dims, default)
        - ``snowflake-arctic-embed-m`` (768 dims)
        - ``snowflake-arctic-embed-l-v2.0`` (1024 dims, multilingual)
        - ``e5-base-v2`` (768 dims)
        - ``voyage-multilingual-2`` (1024 dims, 32k context)
        - ``nv-embed-qa-4`` (1024 dims)
    """

    def __init__(
        self,
        model: str = "snowflake-arctic-embed-m-v1.5",
        *,
        account: str | None = None,
        token: str | None = None,
        batch_size: int = 512,
        max_retries: int = 3,
        timeout: float = 30.0,
    ) -> None:
        super().__init__(batch_size=batch_size, max_retries=max_retries)
        self.model = model
        self._account = account or os.environ.get("SNOWFLAKE_ACCOUNT")
        self._token = token or os.environ.get("SNOWFLAKE_PAT_TOKEN")
        self.timeout = timeout

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        import urllib.request
        import json as _json

        if not self._account:
            raise ValueError(
                "SnowflakeCortexEmbeddings requires 'account' parameter or "
                "SNOWFLAKE_ACCOUNT env var (format: orgname-accountname)"
            )
        if not self._token:
            raise ValueError(
                "SnowflakeCortexEmbeddings requires 'token' parameter or "
                "SNOWFLAKE_PAT_TOKEN env var"
            )

        url = f"https://{self._account}.snowflakecomputing.com" f"/api/v2/cortex/inference:embed"
        payload = _json.dumps({"text": texts, "model": self.model}).encode()
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {self._token}",
                "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = _json.loads(resp.read())

        # Response: {"data": [{"embedding": [[...]], "index": 0}, ...]}
        # Sort by index to maintain input order, flatten nested embedding array
        items = sorted(data["data"], key=lambda x: x["index"])
        embeddings = [item["embedding"][0] for item in items]
        return np.array(embeddings, dtype=np.float32)


# ------------------------------------------------------------------
# Malgra / OpenAI-compatible gateway
# ------------------------------------------------------------------


class MalgraEmbeddings(_BaseProvider):
    """OpenAI-compatible embeddings via an LLM gateway (malgra) or any
    server speaking the ``/v1/embeddings`` API (llama.cpp, LiteLLM, vLLM...).

    Designed for zero-secret clients: the gateway holds the real provider
    credentials, the client sends a dummy key (or a gateway-issued agent JWT).
    No extra packages needed — uses ``urllib`` directly.

    Usage::

        embed_fn = MalgraEmbeddings()                      # gateway on 127.0.0.1:8766
        embed_fn = MalgraEmbeddings(
            model="text-embedding-3-small",
            base_url="http://127.0.0.1:8092",              # e.g. local llama.cpp
        )

    Env vars: ``MALGRA_URL``, ``MALGRA_API_KEY``, ``MALGRA_AGENT_JWT``.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        agent_jwt: str | None = None,
        batch_size: int = 64,
        max_retries: int = 3,
        timeout: float = 30.0,
    ) -> None:
        super().__init__(batch_size=batch_size, max_retries=max_retries)
        self.model = model
        self.base_url = (
            base_url or os.environ.get("MALGRA_URL") or "http://127.0.0.1:8766"
        ).rstrip("/")
        self._agent_jwt = agent_jwt or os.environ.get("MALGRA_AGENT_JWT")
        self._api_key = api_key or os.environ.get("MALGRA_API_KEY") or "dummy"
        self.timeout = timeout

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        import urllib.request
        import json as _json

        payload = _json.dumps({"model": self.model, "input": texts}).encode()
        bearer = self._agent_jwt or self._api_key
        req = urllib.request.Request(
            f"{self.base_url}/v1/embeddings",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {bearer}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = _json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code in self.REFUSAL_STATUS:
                raise EmbeddingRefused(
                    f"embedding refused (HTTP {exc.code}): {_reason(exc)}"
                ) from exc
            raise

        # A gateway that blocks a request by policy may answer 200 with a
        # message instead of vectors: that is a refusal, not a broken reply.
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list) or len(items) != len(texts):
            raise EmbeddingRefused(f"embedding refused: {_reason(data)}")
        items = sorted(items, key=lambda x: x.get("index", 0))
        return np.array([item["embedding"] for item in items], dtype=np.float32)

    # client errors that are an answer about the content, not a fault
    REFUSAL_STATUS = (400, 403, 422, 451)


def _reason(body: Any) -> str:
    """A short, printable reason from an error reply or a refusal body."""
    import json as _json

    if hasattr(body, "read"):
        try:
            body = _json.loads(body.read() or b"{}")
        except Exception:  # noqa: BLE001
            return "no reason given"
    text = ""
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            text = str(err.get("message") or "")
        elif isinstance(err, str):
            text = err
        choices = body.get("choices")
        if not text and isinstance(choices, list) and choices:
            msg = (choices[0] or {}).get("message") or {}
            text = str(msg.get("content") or "")
    return " ".join(text.split())[:200] or "no vectors in the reply"


# ------------------------------------------------------------------
# Registry for from_provider()
# ------------------------------------------------------------------

PROVIDER_REGISTRY: dict[str, type[_BaseProvider]] = {
    "openai": OpenAIEmbeddings,
    "cohere": CohereEmbeddings,
    "voyage": VoyageEmbeddings,
    "sentence-transformers": SentenceTransformerEmbeddings,
    "local": SentenceTransformerEmbeddings,
    "ollama": OllamaEmbeddings,
    "snowflake": SnowflakeCortexEmbeddings,
    "cortex": SnowflakeCortexEmbeddings,
    "malgra": MalgraEmbeddings,
    "openai-compat": MalgraEmbeddings,
}


def get_provider(name: str, **kwargs: Any) -> _BaseProvider:
    """Look up a provider by name and instantiate it with *kwargs*."""
    cls = PROVIDER_REGISTRY.get(name.lower())
    if cls is None:
        available = ", ".join(sorted(PROVIDER_REGISTRY.keys()))
        raise ValueError(f"Unknown provider {name!r}. Available: {available}")
    return cls(**kwargs)
