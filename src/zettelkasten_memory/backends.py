"""
Pluggable search backends for ZettelMemory.

Each backend handles vectorization, similarity search, auto-linking, and tag
extraction.  The core engine delegates these operations through the
``SearchBackend`` protocol so callers can swap TF-IDF for embeddings (or any
future approach) without touching the rest of the system.

Built-in backends:
    - ``TfidfBackend``      – scikit-learn TF-IDF (default, zero-config)
    - ``EmbeddingBackend``   – bring-your-own embedding function
    - ``HybridBackend``      – TF-IDF + embeddings fused by reciprocal rank
    - ``FaissBackend``       – embeddings in a FAISS flat or HNSW index

Incremental maintenance (optional part of the protocol): a backend that has
``add(ids, texts)``, ``remove(ids)`` and ``indexed_ids()`` is kept up to date
row by row, so storing one memory embeds one text instead of the whole store,
and deleting one drops its vector at once (it is not left in the index, nor
written to disk by the next save). ``remove`` always drops rows, even while
the index is marked stale; ``add`` does nothing while it is stale, because
the pending rebuild will index everything anyway. All built-in backends
implement it; a backend without it is rebuilt after every change, as before.

Memories the embedding service declines (``EmbeddingRefused``: a gateway that
keeps notes about people from a remote model, say) are kept out of the vectors
and found by keywords only; they are not sent again until their text, the
embedding model or a ``reindex`` changes. An embedding service that is down
does not fail a store or a search either: the vectors catch up once it is back.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import math
import time
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from .compression import CompressedVectors, TurboQuantCompressor
from .providers import EmbeddingRefused

logger = logging.getLogger(__name__)


def _fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]


class EmbeddingUnavailable(RuntimeError):
    """The embedding service failed a moment ago; it is not asked again until
    the backend's cool-down has passed (searches use the keyword index)."""

# ------------------------------------------------------------------
# Protocol
# ------------------------------------------------------------------


@runtime_checkable
class SearchBackend(Protocol):
    """Interface that every search backend must satisfy."""

    def build_index(self, ids: list[str], texts: list[str]) -> None:
        """(Re)build the internal index from all current texts."""
        ...

    def query(self, text: str) -> list[tuple[str, float]]:
        """Return ``(zettel_id, similarity)`` pairs for *text*, best first.

        May return an empty list when the index is empty or the query
        produces no signal.
        """
        ...

    def find_similar(self, text: str, threshold: float) -> list[tuple[str, float]]:
        """Return ``(zettel_id, similarity)`` pairs whose similarity >= *threshold*."""
        ...

    def extract_tags(self, text: str) -> set[str]:
        """Derive keyword tags from *text*."""
        ...

    @property
    def needs_rebuild(self) -> bool:
        """True when the index is stale and ``build_index`` should be called."""
        ...

    @needs_rebuild.setter
    def needs_rebuild(self, value: bool) -> None: ...

    def to_dict(self) -> dict[str, Any]:
        """Serialise backend configuration (not the index) for persistence."""
        ...

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SearchBackend":
        """Restore a backend from its serialised config."""
        ...


# ------------------------------------------------------------------
# TF-IDF backend
# ------------------------------------------------------------------

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfBackend:
    """Search backend powered by scikit-learn TF-IDF vectors."""

    # fixed auto-link cut for namespaces too small for the adaptive one
    link_threshold = 0.25

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: tuple[int, int] = (1, 2),
    ) -> None:
        self.max_features = max_features
        self.ngram_range = ngram_range

        self._vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            ngram_range=ngram_range,
        )
        self._vectors = None
        self._id_order: list[str] = []
        self._dirty = True
        self._fitted_n = 0  # documents in the last fit
        self._added_since_fit = 0

    # A refit (vocabulary and document frequencies) costs O(store size), so
    # refitting on every add made filling a store quadratic. New documents
    # are instead projected onto the fitted vocabulary, and the index is
    # refitted once the store has grown by REFIT_GROWTH since the last fit.
    # Until then, words that first appeared in those newest documents carry
    # no TF-IDF weight (a query made only of such words falls back to the
    # keyword search, which does see them).
    REFIT_GROWTH = 0.1

    # -- protocol -------------------------------------------------

    @property
    def needs_rebuild(self) -> bool:
        return self._dirty

    @needs_rebuild.setter
    def needs_rebuild(self, value: bool) -> None:
        self._dirty = value

    def build_index(self, ids: list[str], texts: list[str]) -> None:
        if not ids:
            self._vectors = None
            self._id_order = []
            self._dirty = False
            return
        self._id_order = list(ids)
        try:
            self._vectors = self._vectorizer.fit_transform(texts)
            self._dirty = False
            self._fitted_n = len(ids)
            self._added_since_fit = 0
        except ValueError:
            self._vectors = None

    def add(self, ids: list[str], texts: list[str]) -> None:
        if not ids:
            return
        if self._dirty or self._vectors is None:
            self._dirty = True
            return
        present = set(ids) & set(self._id_order)
        if present:
            self.remove(list(present))
            if self._dirty:
                return
        from scipy.sparse import vstack

        self._vectors = vstack([self._vectors, self._vectorizer.transform(texts)]).tocsr()
        self._id_order.extend(ids)
        self._added_since_fit += len(ids)
        if self._added_since_fit >= max(1, math.ceil(self.REFIT_GROWTH * self._fitted_n)):
            self._dirty = True

    def remove(self, ids: list[str]) -> None:
        drop = set(ids)
        if not drop or not (drop & set(self._id_order)):
            return
        keep = [i for i, zid in enumerate(self._id_order) if zid not in drop]
        if self._vectors is not None and self._vectors.shape[0] == len(self._id_order):
            self._vectors = self._vectors[keep]  # gone at once; the refit follows
        else:
            self._vectors = None
        self._id_order = [self._id_order[i] for i in keep]
        self._dirty = True

    def indexed_ids(self) -> list[str]:
        return list(self._id_order)

    def query(self, text: str) -> list[tuple[str, float]]:
        if self._vectors is None or len(self._id_order) == 0:
            return []
        try:
            q_vec = self._vectorizer.transform([text])
            sims = cosine_similarity(q_vec, self._vectors)[0]
        except Exception:
            return []
        pairs = [
            (self._id_order[i], float(sims[i])) for i in range(len(self._id_order)) if sims[i] > 0.0
        ]
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs

    def similarity_vector(self, text: str) -> tuple[list[str], np.ndarray] | None:
        """(ids, cosine similarities) for every indexed row, vectorised."""
        if self._vectors is None or len(self._id_order) == 0:
            return None
        try:
            return (
                self._id_order,
                cosine_similarity(self._vectorizer.transform([text]), self._vectors)[0],
            )
        except Exception:
            return None

    def find_similar(self, text: str, threshold: float) -> list[tuple[str, float]]:
        if self._vectors is None or len(self._id_order) == 0:
            return []
        try:
            vec = self._vectorizer.transform([text])
            sims = cosine_similarity(vec, self._vectors)[0]
        except Exception:
            return []
        return [
            (self._id_order[i], float(sims[i]))
            for i in range(len(self._id_order))
            if float(sims[i]) >= threshold
        ]

    def extract_tags(self, text: str) -> set[str]:
        try:
            vec = TfidfVectorizer(max_features=200, stop_words="english")
            tfidf = vec.fit_transform([text])
            names = vec.get_feature_names_out()
            scores = tfidf.toarray()[0]
            top = scores.argsort()[-5:][::-1]
            return {names[i] for i in top if scores[i] > 0}
        except Exception:
            return set()

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "tfidf",
            "max_features": self.max_features,
            "ngram_range": list(self.ngram_range),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TfidfBackend":
        return cls(
            max_features=data.get("max_features", 5000),
            ngram_range=tuple(data.get("ngram_range", [1, 2])),
        )


# ------------------------------------------------------------------
# Embedding backend
# ------------------------------------------------------------------

# Type alias for the embed function users must supply.
# It receives a list of strings and returns an array-like of shape (n, dim).
EmbedFn = Callable[[list[str]], np.ndarray]


class EmbeddingBackend:
    """Search backend powered by a user-supplied embedding function.

    Usage::

        import openai

        client = openai.OpenAI()

        def embed(texts: list[str]) -> np.ndarray:
            resp = client.embeddings.create(input=texts, model="text-embedding-3-small")
            return np.array([e.embedding for e in resp.data])

        mem = ZettelMemory(backend=EmbeddingBackend(embed_fn=embed))

    Any function with signature ``(list[str]) -> np.ndarray`` works — use
    sentence-transformers, Cohere, Voyage, a local ONNX model, etc.

    Optional compression::

        from zettelkasten_memory.compression import TurboQuantCompressor
        backend = EmbeddingBackend(embed_fn=embed, compressor=TurboQuantCompressor())

    Convenience constructor from named provider::

        backend = EmbeddingBackend.from_provider("openai", model="text-embedding-3-small")
    """

    # fixed auto-link cut for namespaces too small for the adaptive one;
    # calibrated on nomic-embed-text (related facts 0.51-0.57, unrelated 0.41)
    link_threshold = 0.6
    # seconds the embedding service is left alone after it failed
    cooldown = 60.0

    def __init__(
        self,
        embed_fn: EmbedFn | None = None,
        batch_size: int = 64,
        compressor: TurboQuantCompressor | None = None,
    ) -> None:
        self._embed_fn = embed_fn
        self.batch_size = batch_size
        self._compressor = compressor

        self._vectors: np.ndarray | None = None
        self._compressed: CompressedVectors | None = None
        self._id_order: list[str] = []
        self._dirty = True
        self._buf: np.ndarray | None = None  # growth buffer behind _vectors
        # the model the vectors came from (see embedder_id); kept through a
        # load without embed_fn, replaced by the next full build
        self._embedder: str | None = embedder_id(embed_fn)
        # the last text embedded as a query: storing a memory first probes for
        # links with its text, then appends that same vector instead of
        # embedding the text a second time
        self._last_query: tuple[str, np.ndarray] | None = None
        # memories the service refused to embed: id -> fingerprint of the
        # text refused, so the same text is not sent again (keyword-only)
        self._keyword_only: dict[str, str] = {}
        self._refused_query: str | None = None
        self._down_until = 0.0

    # -- convenience constructor ------------------------------------

    @classmethod
    def from_provider(
        cls,
        provider: str,
        *,
        compressor: TurboQuantCompressor | None = None,
        batch_size: int = 64,
        **provider_kwargs: Any,
    ) -> "EmbeddingBackend":
        """Create an EmbeddingBackend from a named provider.

        Example::

            backend = EmbeddingBackend.from_provider("openai", model="text-embedding-3-small")
            backend = EmbeddingBackend.from_provider("sentence-transformers")
        """
        from .providers import get_provider

        embed_fn = get_provider(provider, **provider_kwargs)
        return cls(embed_fn=embed_fn, batch_size=batch_size, compressor=compressor)

    # -- protocol -------------------------------------------------

    @property
    def needs_rebuild(self) -> bool:
        return self._dirty

    @needs_rebuild.setter
    def needs_rebuild(self, value: bool) -> None:
        self._dirty = value

    def build_index(self, ids: list[str], texts: list[str]) -> None:
        if not ids:
            self._vectors = None
            self._compressed = None
            self._id_order = []
            self._keyword_only = {}
            self._dirty = False
            return

        if self._embed_fn is None:
            raise RuntimeError(
                "EmbeddingBackend.build_index requires embed_fn, but none was "
                "provided. Pass embed_fn when constructing or loading."
            )

        live = set(ids)
        self._keyword_only = {k: v for k, v in self._keyword_only.items() if k in live}
        # embedded first, swapped in after: a failure leaves the old index
        kept, vectors = self._embed_rows(list(ids), list(texts))
        self._id_order = kept
        self._vectors = vectors
        self._buf = None
        self._compressed = (
            self._compressor.compress(vectors)
            if self._compressor is not None and vectors is not None
            else None
        )
        self._embedder = embedder_id(self._embed_fn)
        self._dirty = False

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Embed *texts* in batches, L2-normalised (dot product == cosine)."""
        embeddings: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            arr = np.asarray(self._embed_fn(batch), dtype=np.float32)  # type: ignore[misc]
            embeddings.append(arr.reshape(len(batch), -1))
        vectors = np.vstack(embeddings)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return vectors / norms

    def _guarded_embed(self, texts: list[str]) -> np.ndarray:
        """_embed, but a service that just failed is left alone for
        ``cooldown`` seconds instead of being asked (and waited on) again."""
        if time.monotonic() < self._down_until:
            raise EmbeddingUnavailable("embedding service failed recently; retrying later")
        try:
            return self._embed(texts)
        except EmbeddingRefused:
            raise
        except Exception:
            self._down_until = time.monotonic() + self.cooldown
            raise

    def _embed_rows(
        self, ids: list[str], texts: list[str]
    ) -> tuple[list[str], np.ndarray | None]:
        """Embed what the service accepts: (ids embedded, their vectors).
        Texts it refuses are kept keyword-only and not sent again unchanged;
        a batch with a refusal is retried text by text, so one note doesn't
        keep the others out. Any other failure is raised."""
        todo = [
            (zid, t) for zid, t in zip(ids, texts)
            if self._keyword_only.get(zid) != _fingerprint(t)
        ]
        kept: list[str] = []
        rows: list[np.ndarray] = []
        for start in range(0, len(todo), self.batch_size):
            chunk = todo[start : start + self.batch_size]
            try:
                rows.append(self._guarded_embed([t for _, t in chunk]))
                kept.extend(zid for zid, _ in chunk)
                continue
            except EmbeddingRefused as exc:
                if len(chunk) == 1:
                    self._refuse(chunk[0][0], chunk[0][1], exc)
                    continue
            for zid, t in chunk:
                try:
                    rows.append(self._guarded_embed([t]))
                    kept.append(zid)
                except EmbeddingRefused as one:
                    self._refuse(zid, t, one)
        for zid in kept:
            self._keyword_only.pop(zid, None)
        return kept, (np.vstack(rows) if rows else None)

    def _refuse(self, zid: str, text: str, exc: Exception) -> None:
        self._keyword_only[zid] = _fingerprint(text)
        logger.info("memory %s kept keyword-only: %s", zid, exc)

    def keyword_only_ids(self) -> list[str]:
        """Memories the embedding service refused: found by keywords only."""
        return list(self._keyword_only)

    def retry_refused(self) -> None:
        """Send refused memories again at the next build (``reindex``): after
        a policy change, say."""
        self._keyword_only = {}
        self._refused_query = None
        self._down_until = 0.0

    def _active_compressor(self) -> TurboQuantCompressor:
        if self._compressor is not None:
            return self._compressor
        c = self._compressed
        return TurboQuantCompressor(
            n_bits=c.n_bits if c is not None else 4,
            seed=c.rotation_seed if c is not None else 42,
        )

    # -- incremental maintenance -------------------------------------

    def add(self, ids: list[str], texts: list[str]) -> None:
        """Embed and append *ids* (replacing any already indexed). Does
        nothing while the index is stale: the pending rebuild covers them."""
        if not ids or self._dirty:
            return
        if self._embed_fn is None:
            raise RuntimeError("EmbeddingBackend.add requires embed_fn")
        present = set(ids) & set(self._id_order)
        if present:
            self.remove(list(present))
        last = self._last_query
        if len(texts) == 1 and last is not None and last[0] == texts[0]:
            vecs = last[1]
            self._keyword_only.pop(ids[0], None)
        else:
            ids, vecs = self._embed_rows(list(ids), list(texts))
            if vecs is None:
                return
        empty = not self._id_order
        if self._vectors is not None or empty:
            self._vectors = vecs if empty or self._vectors is None else self._append_rows(vecs)
        if self._compressed is not None or (empty and self._compressor is not None):
            new = self._active_compressor().compress(vecs)
            self._compressed = (
                new if empty or self._compressed is None else self._compressed.concat(new)
            )
        self._id_order.extend(ids)

    def _append_rows(self, vecs: np.ndarray) -> np.ndarray:
        """Append rows with amortised growth: the backing buffer doubles when
        full, so storing n memories copies O(n) rows in total instead of the
        whole matrix on every add. Returns a view of the live rows."""
        n, k = self._vectors.shape[0], vecs.shape[0]
        buf = self._buf
        if (
            buf is None
            or self._vectors.base is not buf
            or buf.shape[1] != vecs.shape[1]
            or n + k > buf.shape[0]
        ):
            new = np.empty((max(2 * (n + k), 64), vecs.shape[1]), dtype=np.float32)
            new[:n] = self._vectors
            buf = new
        buf[n : n + k] = vecs
        self._buf = buf
        return buf[: n + k]

    def similarity_vector(self, text: str) -> tuple[list[str], np.ndarray] | None:
        """(ids, similarities) for every indexed row, vectorised."""
        sims = self._similarities(text)
        return None if sims is None else (self._id_order, sims)

    def remove(self, ids: list[str]) -> None:
        """Drop the rows of *ids* — always, even while the index is stale, so
        a deleted memory's vector neither answers queries nor reaches disk."""
        drop = set(ids)
        for zid in drop:
            self._keyword_only.pop(zid, None)
        if not drop or not (drop & set(self._id_order)):
            return
        keep = [i for i, zid in enumerate(self._id_order) if zid not in drop]
        rows = np.asarray(keep, dtype=np.int64)
        n = len(self._id_order)
        if self._vectors is not None:
            if self._vectors.shape[0] == n:
                self._vectors = self._vectors[rows]
            else:  # out of step with the ids: drop it rather than keep stale rows
                self._vectors, self._dirty = None, True
        if self._compressed is not None:
            if self._compressed.n_vectors == n:
                self._compressed = self._compressed.take(rows)
            else:
                self._compressed, self._dirty = None, True
        self._id_order = [self._id_order[i] for i in keep]

    def indexed_ids(self) -> list[str]:
        return list(self._id_order)

    # -- scoring ------------------------------------------------------

    def _similarities(self, text: str) -> np.ndarray | None:
        """Cosine similarity of *text* to every indexed row: exact while the
        full vectors are in memory, from the compressed codes when only those
        exist (after loading a compressed store). None when nothing can be
        scored (empty index or no embed_fn)."""
        if not self._id_order or self._embed_fn is None:
            return None
        if self._vectors is None and self._compressed is None:
            return None
        if self._last_query is not None and self._last_query[0] == text:
            q_vec = self._last_query[1]
        elif self._refused_query == text:
            raise EmbeddingRefused("embedding refused for this text")
        else:
            try:
                q_vec = self._guarded_embed([text])
            except EmbeddingRefused:
                self._refused_query = text
                raise
            self._last_query = (text, q_vec)
        if self._vectors is not None:
            return (self._vectors @ q_vec[0]).astype(np.float32)
        return self._active_compressor().asymmetric_search(q_vec, self._compressed)

    def query(self, text: str) -> list[tuple[str, float]]:
        sims = self._similarities(text)
        if sims is None:
            return []
        idx = np.nonzero(sims > 0.0)[0]
        idx = idx[np.argsort(-sims[idx], kind="stable")]
        return [(self._id_order[i], float(sims[i])) for i in idx]

    def find_similar(self, text: str, threshold: float) -> list[tuple[str, float]]:
        sims = self._similarities(text)
        if sims is None:
            return []
        return [(self._id_order[i], float(sims[i])) for i in np.nonzero(sims >= threshold)[0]]

    def extract_tags(self, text: str) -> set[str]:
        # Embeddings don't produce term-level importance, so fall back to
        # simple frequency-based extraction (no sklearn needed at runtime).
        try:
            vec = TfidfVectorizer(max_features=200, stop_words="english")
            tfidf = vec.fit_transform([text])
            names = vec.get_feature_names_out()
            scores = tfidf.toarray()[0]
            top = scores.argsort()[-5:][::-1]
            return {names[i] for i in top if scores[i] > 0}
        except Exception:
            return set()

    # -- persistence ------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "type": "embedding",
            "batch_size": self.batch_size,
        }

        # Persist compressor config
        if self._compressor is not None:
            result["compressor"] = self._compressor.to_dict()

        # Persist vectors (compressed or raw float16)
        if self._compressed is not None:
            result["compressed_vectors"] = self._compressed.to_dict()
            result["id_order"] = self._id_order
        elif self._vectors is not None:
            # Store as float16 to save space (2x smaller than float32)
            result["vectors"] = base64.b64encode(
                self._vectors.astype(np.float16).tobytes()
            ).decode()
            result["vectors_shape"] = list(self._vectors.shape)
            result["id_order"] = self._id_order
        if self._keyword_only:
            result["keyword_only"] = dict(self._keyword_only)
        if self._embedder and (
            "vectors" in result or "compressed_vectors" in result or self._keyword_only
        ):
            result["embedder"] = self._embedder

        return result

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        embed_fn: EmbedFn | None = None,
    ) -> "EmbeddingBackend":
        # Restore compressor if present
        compressor = None
        if "compressor" in data:
            compressor = TurboQuantCompressor.from_dict(data["compressor"])

        instance = cls(
            embed_fn=embed_fn,
            batch_size=data.get("batch_size", 64),
            compressor=compressor,
        )

        # Restore persisted vectors, unless another model made them
        id_order = data.get("id_order", [])
        same = _same_embedder(data.get("embedder"), embed_fn)
        if same and isinstance(data.get("keyword_only"), dict):
            # another model may well accept them: only kept for the same one
            instance._keyword_only = {
                str(k): str(v) for k, v in data["keyword_only"].items()
            }
        if not same:
            instance._dirty = True   # embedded again with this model on first use
        elif "compressed_vectors" in data:
            instance._compressed = CompressedVectors.from_dict(data["compressed_vectors"])
            instance._id_order = id_order
            instance._dirty = False
            instance._embedder = data.get("embedder") or instance._embedder
        elif "vectors" in data:
            shape = tuple(data["vectors_shape"])
            raw = np.frombuffer(base64.b64decode(data["vectors"]), dtype=np.float16).reshape(shape)
            instance._vectors = raw.astype(np.float32)
            instance._id_order = id_order
            instance._dirty = False
            instance._embedder = data.get("embedder") or instance._embedder
            # Compress on load if compressor is now provided
            if compressor is not None:
                instance._compressed = compressor.compress(instance._vectors)
        elif id_order:
            # Old format: had ids but no vectors — need rebuild
            instance._id_order = id_order
            instance._dirty = True
        else:
            # No vectors at all — mark dirty so build_index runs on first search
            instance._dirty = True

        return instance


# ------------------------------------------------------------------
# Hybrid backend
# ------------------------------------------------------------------


class HybridBackend:
    """Combine TF-IDF keyword search with embedding semantic search.

    Each query runs through both sub-backends and their result lists are merged
    with **reciprocal rank fusion** (RRF): an id's fused score is
    ``sum_b weight_b / (rrf_k + rank_b)`` over the backends that ranked it. RRF
    is scale-free, so it sidesteps the fact that TF-IDF cosine and embedding
    dot products live on different scales — no per-backend normalisation, and a
    document that ranks well in *either* modality surfaces. This also removes
    the old all-or-nothing keyword fallback: exact-term hits (TF-IDF) and
    paraphrase hits (embeddings) contribute to one ranking.

    Auto-linking (``find_similar``) instead delegates to the semantic backend,
    because ``connection_threshold`` is calibrated against cosine similarity
    (0..1), not fused RRF scores.

    Usage::

        backend = HybridBackend(embed_fn=my_embed_fn)
        backend = HybridBackend(embedding=EmbeddingBackend.from_provider("ollama"))
        mem = ZettelMemory(backend=backend)

    Defaults (``tfidf_weight=0.5``, ``rrf_k=10``) were tuned on half of LoCoMo
    and checked on the other half; see the guide's "How search ranks".
    """

    link_threshold = 0.6  # linking uses the embeddings (see find_similar)

    def __init__(
        self,
        embed_fn: EmbedFn | None = None,
        *,
        tfidf: "TfidfBackend | None" = None,
        embedding: "EmbeddingBackend | None" = None,
        tfidf_weight: float = 0.5,
        embedding_weight: float = 1.0,
        rrf_k: int = 10,
    ) -> None:
        if embedding is None and embed_fn is None:
            raise ValueError(
                "HybridBackend needs an embedding source: pass embed_fn= or embedding="
            )
        self._tfidf = tfidf or TfidfBackend()
        self._embedding = embedding or EmbeddingBackend(embed_fn=embed_fn)
        self.tfidf_weight = float(tfidf_weight)
        self.embedding_weight = float(embedding_weight)
        self.rrf_k = int(rrf_k)

    # -- protocol -------------------------------------------------

    @property
    def needs_rebuild(self) -> bool:
        return self._tfidf.needs_rebuild or self._embedding.needs_rebuild

    @needs_rebuild.setter
    def needs_rebuild(self, value: bool) -> None:
        self._tfidf.needs_rebuild = value
        self._embedding.needs_rebuild = value

    def build_index(self, ids: list[str], texts: list[str]) -> None:
        # Each half is rebuilt only if it needs it. After a load the keyword
        # index always does (it is not saved), while restored vectors do not:
        # rebuilding them would embed the whole store again on every restart.
        # A change to the memory marks both (the setter above), so both follow.
        if self._tfidf.needs_rebuild:
            self._tfidf.build_index(ids, texts)
        if self._embedding.needs_rebuild:
            self._embedding.build_index(ids, texts)

    def add(self, ids: list[str], texts: list[str]) -> None:
        self._tfidf.add(ids, texts)   # keyword half first: it never fails
        self._embedding.add(ids, texts)

    def remove(self, ids: list[str]) -> None:
        self._tfidf.remove(ids)
        self._embedding.remove(ids)

    def indexed_ids(self) -> list[str]:
        # the vectors are what is persisted and costly to rebuild
        return self._embedding.indexed_ids()

    def keyword_only_ids(self) -> list[str]:
        return self._embedding.keyword_only_ids()

    def retry_refused(self) -> None:
        self._embedding.retry_refused()

    def _semantic(self, call, *args):
        """An embedding-side call; None when the service refused the text or
        is down (the keyword half answers alone)."""
        try:
            return call(*args)
        except EmbeddingRefused:
            return None
        except Exception as exc:  # noqa: BLE001 - keyword search still works
            logger.warning("embedding search unavailable (%s); keyword results only", exc)
            return None

    def _rrf(self, pairs: list[tuple[str, float]], weight: float) -> dict[str, float]:
        """Reciprocal-rank contribution of one backend's ranked results."""
        out: dict[str, float] = {}
        for rank, (zid, _score) in enumerate(pairs):
            out[zid] = weight / (self.rrf_k + rank)
        return out

    def query(self, text: str) -> list[tuple[str, float]]:
        t = self._rrf(self._tfidf.query(text), self.tfidf_weight)
        e = self._rrf(self._semantic(self._embedding.query, text) or [], self.embedding_weight)
        fused: dict[str, float] = dict(t)
        for zid, contrib in e.items():
            fused[zid] = fused.get(zid, 0.0) + contrib
        pairs = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        return pairs

    def similarity_vector(self, text: str) -> tuple[list[str], np.ndarray] | None:
        return (
            self._semantic(self._embedding.similarity_vector, text)
            or self._tfidf.similarity_vector(text)
        )

    def find_similar(self, text: str, threshold: float) -> list[tuple[str, float]]:
        # Linking thresholds are calibrated on cosine similarity; use the
        # semantic backend, falling back to TF-IDF only if it has no vectors.
        similar = self._semantic(self._embedding.find_similar, text, threshold)
        if similar:
            return similar
        return self._tfidf.find_similar(text, threshold)

    def extract_tags(self, text: str) -> set[str]:
        return self._tfidf.extract_tags(text)

    # -- persistence ------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "hybrid",
            "tfidf": self._tfidf.to_dict(),
            "embedding": self._embedding.to_dict(),
            "tfidf_weight": self.tfidf_weight,
            "embedding_weight": self.embedding_weight,
            "rrf_k": self.rrf_k,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], embed_fn: EmbedFn | None = None) -> "HybridBackend":
        tfidf = TfidfBackend.from_dict(data.get("tfidf", {"type": "tfidf"}))
        embedding = EmbeddingBackend.from_dict(
            data.get("embedding", {"type": "embedding"}), embed_fn=embed_fn
        )
        return cls(
            tfidf=tfidf,
            embedding=embedding,
            tfidf_weight=data.get("tfidf_weight", 0.5),
            embedding_weight=data.get("embedding_weight", 1.0),
            rrf_k=data.get("rrf_k", 10),
        )


# ------------------------------------------------------------------
# FAISS backend
# ------------------------------------------------------------------


def _require_faiss():
    try:
        import faiss

        return faiss
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "the 'faiss-cpu' package is required for FaissBackend. "
            "Install with: pip install 'zettelkasten-memory[faiss]'"
        ) from exc


class FaissBackend:
    """Semantic search backed by a FAISS index — scales past the brute-force
    in-memory backend.

    Cosine similarity via inner product on L2-normalised embeddings. Two index
    types:

    - ``"flat"`` (default): exact inner-product search — same results as
      ``EmbeddingBackend`` but through FAISS's optimised, compact index.
    - ``"hnsw"``: approximate nearest-neighbour graph that scales to very large
      stores; each query returns the top ``search_k`` candidates (the composite
      score then reranks those).

    The built index serialises with the store, so a reload restores it without
    re-embedding (``embed_fn`` is only needed to add/search new text).

    Requires ``faiss-cpu`` (extra: ``zettelkasten-memory[faiss]``).
    """

    link_threshold = 0.6  # as EmbeddingBackend

    def __init__(
        self,
        embed_fn: EmbedFn | None = None,
        *,
        batch_size: int = 64,
        index: str = "flat",
        hnsw_m: int = 32,
        search_k: int = 64,
    ) -> None:
        _require_faiss()
        if index not in ("flat", "hnsw"):
            raise ValueError("index must be 'flat' or 'hnsw'")
        self._embed_fn = embed_fn
        self.batch_size = batch_size
        self.index_type = index
        self.hnsw_m = int(hnsw_m)
        self.search_k = int(search_k)
        self._index = None
        self._id_order: list[str] = []
        self._dim: int | None = None
        self._dirty = True
        self._embedder: str | None = embedder_id(embed_fn)  # see EmbeddingBackend
        self._last_query: tuple[str, np.ndarray] | None = None  # see EmbeddingBackend

    @classmethod
    def from_provider(cls, provider: str, **kwargs: Any) -> "FaissBackend":
        from .providers import get_provider

        index = kwargs.pop("index", "flat")
        return cls(embed_fn=get_provider(provider, **kwargs), index=index)

    # -- protocol -------------------------------------------------

    @property
    def needs_rebuild(self) -> bool:
        return self._dirty

    @needs_rebuild.setter
    def needs_rebuild(self, value: bool) -> None:
        self._dirty = value

    def _new_index(self, dim: int):
        faiss = _require_faiss()
        if self.index_type == "hnsw":
            return faiss.IndexHNSWFlat(dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
        return faiss.IndexFlatIP(dim)

    def _embed_norm(self, texts: list[str]) -> np.ndarray:
        vecs = np.asarray(self._embed_fn(texts), dtype=np.float32)  # type: ignore[misc]
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vecs / norms).astype(np.float32)

    def build_index(self, ids: list[str], texts: list[str]) -> None:
        if not ids:
            self._index = None
            self._id_order = []
            self._dirty = False
            return
        if self._embed_fn is None:
            # can't (re)embed without a function; keep any loaded index as-is
            self._dirty = False
            return
        vecs = np.vstack(
            [
                self._embed_norm(texts[s : s + self.batch_size])
                for s in range(0, len(texts), self.batch_size)
            ]
        )
        self._dim = int(vecs.shape[1])
        index = self._new_index(self._dim)
        index.add(vecs)
        self._index = index
        self._id_order = list(ids)
        self._embedder = embedder_id(self._embed_fn)
        self._dirty = False

    # -- incremental maintenance -------------------------------------

    def add(self, ids: list[str], texts: list[str]) -> None:
        """Embed and add *ids* (replacing any already indexed); nothing while stale."""
        if not ids or self._dirty:
            return
        if self._embed_fn is None:
            raise RuntimeError("FaissBackend.add requires embed_fn")
        present = set(ids) & set(self._id_order)
        if present:
            self.remove(list(present))
        last = self._last_query
        if len(texts) == 1 and last is not None and last[0] == texts[0]:
            vecs = last[1]
        else:
            vecs = self._embed_norm(list(texts))
        if self._index is None:
            self._dim = int(vecs.shape[1])
            self._index = self._new_index(self._dim)
        self._index.add(vecs)
        self._id_order.extend(ids)

    def remove(self, ids: list[str]) -> None:
        """Drop *ids* from the index, always. HNSW graphs cannot delete, so the
        stored vectors are read back and the index rebuilt without them — no
        embedding calls, and a deleted memory's vector never reaches disk."""
        drop = set(ids)
        if not drop or not (drop & set(self._id_order)):
            return
        keep = [i for i, zid in enumerate(self._id_order) if zid not in drop]
        if self._index is not None and self._index.ntotal == len(self._id_order):
            vecs = self._index.reconstruct_n(0, self._index.ntotal)
            index = self._new_index(int(vecs.shape[1]))
            if keep:
                index.add(np.ascontiguousarray(vecs[keep]))
            self._index = index
        elif self._index is not None:  # out of step with the ids
            self._index, self._dirty = None, True
        self._id_order = [self._id_order[i] for i in keep]

    def indexed_ids(self) -> list[str]:
        return list(self._id_order)

    def _search(self, text: str, k: int) -> list[tuple[str, float]]:
        if self._index is None or not self._id_order or self._embed_fn is None:
            return []
        if self._last_query is not None and self._last_query[0] == text:
            q = self._last_query[1]
        else:
            q = self._embed_norm([text])
            self._last_query = (text, q)
        k = max(1, min(k, len(self._id_order)))
        scores, idxs = self._index.search(q, k)
        out: list[tuple[str, float]] = []
        for score, i in zip(scores[0], idxs[0]):
            if i == -1:
                continue
            out.append((self._id_order[int(i)], float(score)))
        return out

    def query(self, text: str) -> list[tuple[str, float]]:
        # flat is exact, so return every positive match; hnsw returns top-k
        k = len(self._id_order) if self.index_type == "flat" else self.search_k
        return [(zid, s) for zid, s in self._search(text, k) if s > 0.0]

    def find_similar(self, text: str, threshold: float) -> list[tuple[str, float]]:
        k = len(self._id_order) if self.index_type == "flat" else self.search_k
        return [(zid, s) for zid, s in self._search(text, k) if s >= threshold]

    def extract_tags(self, text: str) -> set[str]:
        try:
            vec = TfidfVectorizer(max_features=200, stop_words="english")
            tfidf = vec.fit_transform([text])
            names = vec.get_feature_names_out()
            scores = tfidf.toarray()[0]
            top = scores.argsort()[-5:][::-1]
            return {names[i] for i in top if scores[i] > 0}
        except Exception:
            return set()

    # -- persistence ------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "type": "faiss",
            "batch_size": self.batch_size,
            "index_type": self.index_type,
            "hnsw_m": self.hnsw_m,
            "search_k": self.search_k,
        }
        if self._index is not None and self._id_order:
            faiss = _require_faiss()
            blob = faiss.serialize_index(self._index)
            result["index"] = base64.b64encode(bytes(blob)).decode()
            result["id_order"] = self._id_order
            result["dim"] = self._dim
            if self._embedder:
                result["embedder"] = self._embedder
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any], embed_fn: EmbedFn | None = None) -> "FaissBackend":
        instance = cls(
            embed_fn=embed_fn,
            batch_size=data.get("batch_size", 64),
            index=data.get("index_type", "flat"),
            hnsw_m=data.get("hnsw_m", 32),
            search_k=data.get("search_k", 64),
        )
        if "index" in data and data.get("id_order") and _same_embedder(data.get("embedder"), embed_fn):
            faiss = _require_faiss()
            raw = np.frombuffer(base64.b64decode(data["index"]), dtype=np.uint8)
            instance._index = faiss.deserialize_index(raw)
            instance._id_order = data["id_order"]
            instance._dim = data.get("dim")
            instance._dirty = False
            instance._embedder = data.get("embedder") or instance._embedder
        return instance


# ------------------------------------------------------------------
# Registry — resolve backend type string to class
# ------------------------------------------------------------------


def embedder_id(embed_fn: Any) -> str | None:
    """Which model *embed_fn* embeds with, or None when it can't tell: the
    ``embedder_id`` attribute of a function (the providers have one), else
    ``Class:model`` of an object with a ``model`` attribute.

    Backends store it with their vectors; a store loaded with a function of
    another id throws its vectors away and embeds everything again, because
    vectors of two models can't be compared (and may differ in size). Give a
    plain function an ``embedder_id`` attribute to get the same protection."""
    if embed_fn is None:
        return None
    ident = getattr(embed_fn, "embedder_id", None)
    if isinstance(ident, str) and ident:
        return ident
    model = getattr(embed_fn, "model", None) or getattr(embed_fn, "model_name", None)
    if isinstance(model, str) and model:
        return f"{type(embed_fn).__name__}:{model}"
    return None


def _same_embedder(stored: Any, embed_fn: Any) -> bool:
    """False only when both sides are known and differ."""
    current = embedder_id(embed_fn)
    return not (stored and current and stored != current)


def embed_fn_of(backend: Any) -> EmbedFn | None:
    """The embedding function a backend was built with (looking inside a
    HybridBackend), or None. Needed to reload a store with the same function,
    since a function cannot be saved with it."""
    for obj in (backend, getattr(backend, "_embedding", None)):
        fn = getattr(obj, "_embed_fn", None)
        if fn is not None:
            return fn
    return None


BACKEND_REGISTRY: dict[str, type] = {
    "tfidf": TfidfBackend,
    "embedding": EmbeddingBackend,
    "hybrid": HybridBackend,
    "faiss": FaissBackend,
}


def backend_from_dict(data: dict[str, Any], **kwargs: Any) -> SearchBackend:
    """Reconstruct a backend from its serialised config dict."""
    btype = data.get("type", "tfidf")
    cls = BACKEND_REGISTRY.get(btype)
    if cls is None:
        raise ValueError(f"Unknown backend type: {btype!r}")
    if btype in ("embedding", "hybrid", "faiss"):
        return cls.from_dict(data, embed_fn=kwargs.get("embed_fn"))  # type: ignore[arg-type]
    return cls.from_dict(data)
