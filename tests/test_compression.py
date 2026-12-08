"""Tests for the TurboQuant compression layer.

Uses real Ollama embeddings for integration tests.
"""

import numpy as np
import pytest

from zettelkasten_memory.compression import CompressedVectors, TurboQuantCompressor
from zettelkasten_memory.backends import EmbeddingBackend
from zettelkasten_memory import ZettelMemory

# ------------------------------------------------------------------
# Compress / decompress roundtrip
# ------------------------------------------------------------------


def test_compress_returns_compressed_vectors(ollama_embed_fn, ollama_dim):
    """Compress real embeddings and verify metadata."""
    vecs = ollama_embed_fn(["hello world", "machine learning", "database schema"])
    compressor = TurboQuantCompressor(seed=123)
    compressed = compressor.compress(vecs)

    assert isinstance(compressed, CompressedVectors)
    assert compressed.n_vectors == 3
    assert compressed.orig_dim == ollama_dim


def test_compress_decompress_serialization_roundtrip(ollama_embed_fn):
    """CompressedVectors survive to_dict / from_dict with real embeddings."""
    vecs = ollama_embed_fn(["alpha beta gamma", "delta epsilon zeta"])
    compressor = TurboQuantCompressor()
    compressed = compressor.compress(vecs)

    data = compressed.to_dict()
    restored = CompressedVectors.from_dict(data)

    assert restored.n_vectors == compressed.n_vectors
    assert restored.orig_dim == compressed.orig_dim
    np.testing.assert_array_equal(restored.codes, compressed.codes)
    np.testing.assert_array_equal(restored.mins, compressed.mins)
    np.testing.assert_array_equal(restored.scales, compressed.scales)
    np.testing.assert_array_equal(restored.unpacked_codes(), compressed.unpacked_codes())


# ------------------------------------------------------------------
# Asymmetric search accuracy with real embeddings
# ------------------------------------------------------------------


def test_asymmetric_search_accuracy(ollama_embed_fn):
    """Compressed search preserves ranking of real embeddings."""
    texts = [
        "machine learning algorithms",
        "PostgreSQL database administration",
        "neural network architectures",
        "REST API design patterns",
        "natural language processing",
        "Docker container orchestration",
        "deep learning frameworks",
        "cloud infrastructure management",
        "computer vision models",
        "microservices communication",
        "gradient descent optimization",
        "SQL query performance tuning",
        "transformer attention mechanisms",
        "Kubernetes deployment strategies",
        "recurrent neural networks",
        "load balancing techniques",
        "convolutional neural networks",
        "message queue systems",
        "reinforcement learning agents",
        "CI/CD pipeline automation",
    ]
    vecs = ollama_embed_fn(texts)

    # L2-normalize (same as EmbeddingBackend does)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    vecs = vecs / norms

    compressor = TurboQuantCompressor(proj_dim=128, seed=99)
    compressed = compressor.compress(vecs)

    # Query: "deep learning" — should rank ML-related texts highest
    query_vec = ollama_embed_fn(["deep learning"])
    query_vec = query_vec / np.linalg.norm(query_vec)
    query = query_vec.flatten()

    # Brute-force exact
    exact_scores = vecs @ query
    exact_top5 = set(np.argsort(exact_scores)[-5:])

    # Compressed approximate
    approx_scores = compressor.asymmetric_search(query, compressed)
    approx_top5 = set(np.argsort(approx_scores)[-5:])

    # At least 3 of top-5 should overlap
    overlap = len(exact_top5 & approx_top5)
    assert overlap >= 3, f"Only {overlap}/5 overlap between exact and compressed top-5"


# ------------------------------------------------------------------
# Compression ratio with real embeddings
# ------------------------------------------------------------------


def test_compression_ratio(ollama_embed_fn, ollama_dim):
    """Compressed representation should be significantly smaller than float32."""
    # Embed enough texts to measure ratio
    texts = [f"sample text number {i} about topic {i}" for i in range(50)]
    vecs = ollama_embed_fn(texts)

    compressor = TurboQuantCompressor()
    compressed = compressor.compress(vecs)

    original_bytes = vecs.shape[0] * vecs.shape[1] * 4  # float32
    compressed_bytes = compressed.codes.nbytes + compressed.mins.nbytes + compressed.scales.nbytes
    assert compressed_bytes == compressed.nbytes()

    # 4-bit codes packed two per byte + 8 bytes (min, scale) per vector: the
    # module docstring's "6-8x" holds from 128 dimensions up
    ratio = original_bytes / compressed_bytes
    expected = (4 * ollama_dim) / ((ollama_dim + 1) // 2 + 8)
    assert ratio == pytest.approx(expected)
    if ollama_dim >= 128:
        assert ratio >= 6.0, f"Compression ratio {ratio:.1f}x, expected >= 6x"


# ------------------------------------------------------------------
# Integration: EmbeddingBackend + TurboQuantCompressor
# ------------------------------------------------------------------


def test_embedding_backend_with_compressor(ollama_embed_fn):
    """End-to-end: add/search with compression enabled using real embeddings."""
    compressor = TurboQuantCompressor(proj_dim=64, seed=7)
    backend = EmbeddingBackend(embed_fn=ollama_embed_fn, compressor=compressor)

    ids = ["a", "b", "c", "d"]
    texts = [
        "machine learning models and algorithms",
        "relational database schema design",
        "neural network training procedures",
        "REST API endpoint design",
    ]
    backend.build_index(ids, texts)

    results = backend.query("deep learning architectures")
    assert len(results) > 0
    result_ids = {r[0] for r in results}
    assert result_ids.issubset(set(ids))


def test_zettel_memory_with_compressor_semantic(ollama_embed_fn):
    """Full ZettelMemory with compression still returns semantically correct results."""
    compressor = TurboQuantCompressor(proj_dim=64, seed=42)
    backend = EmbeddingBackend(embed_fn=ollama_embed_fn, compressor=compressor)
    mem = ZettelMemory(backend=backend)

    mem.add("The application uses PostgreSQL as its primary relational database")
    mem.add("Authentication is handled via JWT tokens in HTTP headers")
    mem.add("The frontend is a React single-page application")

    results = mem.search("what database does the project use?")
    assert len(results) > 0
    assert "PostgreSQL" in results[0].zettel.content


def test_embedding_backend_compressed_persistence(tmp_path, ollama_embed_fn):
    """Compressed vectors survive save/load via to_dict/from_dict."""
    compressor = TurboQuantCompressor(proj_dim=32, seed=5)
    backend = EmbeddingBackend(embed_fn=ollama_embed_fn, compressor=compressor)

    ids = ["x", "y", "z"]
    texts = ["cats and dogs", "fish and birds", "trees and flowers"]
    backend.build_index(ids, texts)

    data = backend.to_dict()
    assert "compressed_vectors" in data
    assert "compressor" in data

    restored = EmbeddingBackend.from_dict(data, embed_fn=ollama_embed_fn)
    assert not restored.needs_rebuild
    assert len(restored._id_order) == 3

    results = restored.query("animals")
    assert isinstance(results, list)
    assert len(results) > 0


def test_embedding_backend_compressed_readonly_load(ollama_embed_fn):
    """Compressed backend can be loaded without embed_fn for structure access."""
    compressor = TurboQuantCompressor(proj_dim=32, seed=5)
    backend = EmbeddingBackend(embed_fn=ollama_embed_fn, compressor=compressor)

    ids = ["a", "b"]
    texts = ["hello world", "foo bar"]
    backend.build_index(ids, texts)

    data = backend.to_dict()

    restored = EmbeddingBackend.from_dict(data, embed_fn=None)
    assert not restored.needs_rebuild
    assert len(restored._id_order) == 2


def test_compressor_config_roundtrip():
    """TurboQuantCompressor config serialises cleanly."""
    compressor = TurboQuantCompressor(n_bits=3, proj_dim=128, seed=77)
    data = compressor.to_dict()
    restored = TurboQuantCompressor.from_dict(data)
    assert restored.n_bits == 3
    assert restored.proj_dim == 128
    assert restored.seed == 77


# ------------------------------------------------------------------
# Measured properties (no embedding server needed)
# ------------------------------------------------------------------


def _clustered(n, dim, seed=0, clusters=60, noise=0.6):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((clusters, dim))
    x = centers[rng.integers(0, clusters, n)] + noise * rng.standard_normal((n, dim))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32), centers, rng


@pytest.mark.parametrize("dim", [7, 128, 384])
def test_packing_roundtrip_any_dim(dim):
    rng = np.random.default_rng(dim)
    vecs = rng.standard_normal((5, dim)).astype(np.float32)
    c = TurboQuantCompressor()
    cv = c.compress(vecs)
    assert cv.packed and cv.codes.shape == (5, (dim + 1) // 2)
    codes = cv.unpacked_codes()
    assert codes.shape == (5, dim) and codes.max() <= 15
    restored = CompressedVectors.from_dict(cv.to_dict())
    np.testing.assert_array_equal(restored.unpacked_codes(), codes)
    q = rng.standard_normal(dim).astype(np.float32)
    np.testing.assert_allclose(c.asymmetric_search(q, restored), c.asymmetric_search(q, cv))


def test_sizes_match_documented_ratios():
    """The ratios quoted in the compression module docstring."""
    for dim, documented in [(128, 7.1), (384, 7.7), (768, 7.8), (1536, 7.9)]:
        vecs = np.random.default_rng(0).standard_normal((10, dim)).astype(np.float32)
        ratio = TurboQuantCompressor().compress(vecs).ratio_vs_float32()
        assert ratio == pytest.approx(documented, abs=0.05), (dim, ratio)


def test_eight_bit_codes_are_not_packed():
    vecs = np.random.default_rng(1).standard_normal((4, 32)).astype(np.float32)
    cv = TurboQuantCompressor(n_bits=8).compress(vecs)
    assert not cv.packed and cv.codes.shape == (4, 32)
    restored = CompressedVectors.from_dict(cv.to_dict())
    np.testing.assert_array_equal(restored.codes, cv.codes)


def test_legacy_unpacked_store_still_loads():
    """A store written before packing (one code per byte, plus QJL residual
    fields) loads, packs itself and scores the same."""
    import base64

    vecs, _, rng = _clustered(20, 64)
    c = TurboQuantCompressor()
    cv = c.compress(vecs)
    legacy = cv.to_dict()
    codes = cv.unpacked_codes()
    legacy.update(
        codes=base64.b64encode(codes.tobytes()).decode(),
        codes_shape=list(codes.shape),
        residual_seed=43,
        residual_bits=base64.b64encode(np.zeros((20, 8), np.uint8).tobytes()).decode(),
        residual_bits_shape=[20, 8],
        proj_dim=64,
    )
    del legacy["packed"], legacy["n_bits"]
    restored = CompressedVectors.from_dict(legacy)
    assert restored.packed
    q = rng.standard_normal(64).astype(np.float32)
    np.testing.assert_allclose(c.asymmetric_search(q, restored), c.asymmetric_search(q, cv))


def test_recall_on_clustered_vectors_is_what_the_docs_say():
    """Re-measures the docstring's ranking claim: about 80% of the exact top 10
    is in the compressed top 10 on dense clustered data, and the exact top 10
    is inside the compressed top 50."""
    dim, k = 384, 10
    x, centers, rng = _clustered(3000, dim)
    q = centers[rng.integers(0, len(centers), 100)] + 0.6 * rng.standard_normal((100, dim))
    q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
    c = TurboQuantCompressor()
    cv = c.compress(x)
    at10, in50 = [], []
    for qv in q:
        exact = set(np.argsort(-(x @ qv))[:k])
        order = np.argsort(-c.asymmetric_search(qv, cv))
        at10.append(len(exact & set(order[:k])) / k)
        in50.append(len(exact & set(order[:50])) / k)
    assert 0.72 <= np.mean(at10) <= 0.9, np.mean(at10)
    assert np.mean(in50) >= 0.99


def test_take_and_concat_rows():
    vecs, _, rng = _clustered(10, 48)
    c = TurboQuantCompressor()
    whole = c.compress(vecs)
    joined = c.compress(vecs[:6]).concat(c.compress(vecs[6:]))
    np.testing.assert_array_equal(joined.codes, whole.codes)
    kept = whole.take(np.array([0, 2, 9]))
    assert kept.n_vectors == 3
    np.testing.assert_array_equal(kept.unpacked_codes(), whole.unpacked_codes()[[0, 2, 9]])
    with pytest.raises(ValueError):
        whole.concat(TurboQuantCompressor(seed=1).compress(vecs[:2]))
