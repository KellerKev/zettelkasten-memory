"""
TurboQuant-style vector compression for EmbeddingBackend.

Each vector is rotated by a fixed random orthogonal matrix (data-oblivious,
seeded) and then scalar-quantized per vector to ``n_bits`` levels between its
own minimum and maximum. With the default 4 bits two codes share a byte, so a
vector costs ``ceil(dim / 2)`` bytes plus 8 bytes for its minimum and scale.
The query stays at full precision and is scored against the dequantized codes
(asymmetric dot product).

Measured, not promised (``tests/test_compression.py`` re-measures both):

- **Size**: 7.7x smaller than float32 at 384 dimensions, 7.8x at 768, 7.9x at
  1536 (7.1x at 128). Compared with the float16 vectors a store persists when
  compression is off, that is about 3.8x.
- **Ranking**: on 3,000 clustered synthetic unit vectors (384/768/1536
  dimensions) the compressed top 10 shares about 80% of its members with the
  exact top 10, and the exact top 10 was always inside the compressed top 50.
  Dense clusters are a hard case; real embeddings with more spread do better,
  but treat compressed scores as approximate. ``EmbeddingBackend`` scores with
  the full vectors whenever it still holds them, so compression only changes
  ranking after a reload, when only the compressed copy exists.

Earlier versions also stored a 1-bit QJL residual (64 sign bits per vector)
and added a correction term at query time. Measured, that correction lowered
recall slightly (0.794 against 0.807 on the data above), so it is no longer
stored or applied; residual bits in old stores are ignored.

Pure NumPy — no GPU, no training, no codebook fitting.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

import numpy as np

# ------------------------------------------------------------------
# Compressed representation
# ------------------------------------------------------------------


@dataclass
class CompressedVectors:
    """Opaque container for a set of compressed embedding vectors.

    Fields are internal — use ``TurboQuantCompressor`` to create and query.
    """

    rotation_seed: int
    # (n, ceil(dim/2)) uint8 when ``packed`` (two 4-bit codes per byte, high
    # nibble first), else (n, dim) uint8 with one code per byte
    codes: np.ndarray
    mins: np.ndarray  # (n,) float32 — per-vector minimum before quantization
    scales: np.ndarray  # (n,) float32 — per-vector scale

    # Metadata
    n_vectors: int
    orig_dim: int
    n_bits: int = 4
    packed: bool = False

    # ---- codes --------------------------------------------------------

    def unpacked_codes(self) -> np.ndarray:
        """The quantization codes as an ``(n, dim)`` uint8 array."""
        if not self.packed:
            return self.codes
        return _unpack_nibbles(self.codes, self.orig_dim)

    def nbytes(self) -> int:
        """Bytes held by the compressed representation (codes, mins, scales)."""
        return int(self.codes.nbytes + self.mins.nbytes + self.scales.nbytes)

    def ratio_vs_float32(self) -> float:
        """How many times smaller than the same vectors as float32."""
        if self.n_vectors == 0:
            return 0.0
        return (self.n_vectors * self.orig_dim * 4) / self.nbytes()

    # ---- rows (incremental index maintenance) -------------------------

    def take(self, rows: np.ndarray) -> "CompressedVectors":
        """A copy keeping only *rows* (indices or a boolean mask)."""
        codes = self.codes[rows]
        return CompressedVectors(
            rotation_seed=self.rotation_seed,
            codes=np.ascontiguousarray(codes),
            mins=np.ascontiguousarray(self.mins[rows]),
            scales=np.ascontiguousarray(self.scales[rows]),
            n_vectors=int(codes.shape[0]),
            orig_dim=self.orig_dim,
            n_bits=self.n_bits,
            packed=self.packed,
        )

    def concat(self, other: "CompressedVectors") -> "CompressedVectors":
        """These rows followed by *other*'s (same rotation, dimension and layout)."""
        if (
            other.rotation_seed != self.rotation_seed
            or other.orig_dim != self.orig_dim
            or other.packed != self.packed
        ):
            raise ValueError("cannot concatenate vectors compressed differently")
        return CompressedVectors(
            rotation_seed=self.rotation_seed,
            codes=np.vstack([self.codes, other.codes]),
            mins=np.concatenate([self.mins, other.mins]),
            scales=np.concatenate([self.scales, other.scales]),
            n_vectors=self.n_vectors + other.n_vectors,
            orig_dim=self.orig_dim,
            n_bits=self.n_bits,
            packed=self.packed,
        )

    # ---- serialisation ------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "rotation_seed": self.rotation_seed,
            "codes": base64.b64encode(self.codes.tobytes()).decode(),
            "codes_shape": list(self.codes.shape),
            "packed": self.packed,
            "n_bits": self.n_bits,
            "mins": base64.b64encode(self.mins.astype(np.float32).tobytes()).decode(),
            "scales": base64.b64encode(self.scales.astype(np.float32).tobytes()).decode(),
            "n_vectors": self.n_vectors,
            "orig_dim": self.orig_dim,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CompressedVectors":
        codes = np.frombuffer(base64.b64decode(data["codes"]), dtype=np.uint8).reshape(
            tuple(data["codes_shape"])
        )
        packed = bool(data.get("packed", False))
        n_bits = int(data.get("n_bits", 4))
        orig_dim = int(data["orig_dim"])
        if not packed and n_bits <= 4:
            # a store written before packing: pack now, so the next save is smaller
            codes = _pack_nibbles(codes)
            packed = True
        # residual_bits / residual_seed / proj_dim of older stores are ignored
        return cls(
            rotation_seed=data["rotation_seed"],
            codes=codes,
            mins=np.frombuffer(base64.b64decode(data["mins"]), dtype=np.float32),
            scales=np.frombuffer(base64.b64decode(data["scales"]), dtype=np.float32),
            n_vectors=int(data["n_vectors"]),
            orig_dim=orig_dim,
            n_bits=n_bits,
            packed=packed,
        )


# ------------------------------------------------------------------
# Compressor
# ------------------------------------------------------------------


class TurboQuantCompressor:
    """Data-oblivious vector compressor: random rotation + per-vector scalar
    quantization.

    Usage::

        compressor = TurboQuantCompressor()
        compressed = compressor.compress(vectors)        # vectors: (n, dim) float32
        scores = compressor.asymmetric_search(query, compressed)  # query: (1, dim) float32

    Parameters
    ----------
    n_bits : int
        Quantization bit-width (default 4 → 16 levels, packed two per byte;
        5 to 8 bits use one byte per code).
    proj_dim : int
        Kept so configurations saved by earlier versions still load; the QJL
        residual it sized is no longer computed (see the module docstring).
    seed : int
        Seed for the reproducible random rotation.
    """

    def __init__(
        self,
        n_bits: int = 4,
        proj_dim: int = 64,
        seed: int = 42,
    ) -> None:
        if not 1 <= int(n_bits) <= 8:
            raise ValueError("n_bits must be between 1 and 8")
        self.n_bits = int(n_bits)
        self.proj_dim = proj_dim
        self.seed = seed
        self._n_levels = (1 << self.n_bits) - 1  # 15 for 4-bit

    # ---- compress ---------------------------------------------------

    def compress(self, vectors: np.ndarray) -> CompressedVectors:
        """Compress *vectors* (n, dim) float32 → CompressedVectors."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        n, dim = vectors.shape

        # random rotation (data-oblivious) spreads each vector's energy evenly
        # over the coordinates, so one scale per vector quantizes them all well
        rotation_seed = self.seed
        rotated = vectors @ _rotation(rotation_seed, dim)  # (n, dim)

        # Scalar quantization per vector
        mins = rotated.min(axis=1)  # (n,)
        maxs = rotated.max(axis=1)  # (n,)
        scales = (maxs - mins) / self._n_levels
        scales = np.where(scales == 0, 1.0, scales)

        # Quantize to [0, n_levels] uint8
        codes = np.clip(
            np.round((rotated - mins[:, None]) / scales[:, None]),
            0,
            self._n_levels,
        ).astype(
            np.uint8
        )  # (n, dim)

        packed = self.n_bits <= 4
        return CompressedVectors(
            rotation_seed=rotation_seed,
            codes=_pack_nibbles(codes) if packed else codes,
            mins=mins.astype(np.float32),
            scales=scales.astype(np.float32),
            n_vectors=n,
            orig_dim=dim,
            n_bits=self.n_bits,
            packed=packed,
        )

    # ---- asymmetric search ------------------------------------------

    def asymmetric_search(
        self,
        query: np.ndarray,
        compressed: CompressedVectors,
    ) -> np.ndarray:
        """Compute approximate dot products between *query* (full precision)
        and *compressed* vectors.

        Parameters
        ----------
        query : np.ndarray
            Shape ``(1, dim)`` or ``(dim,)`` — the full-precision query vector.
        compressed : CompressedVectors
            The compressed database vectors.

        Returns
        -------
        np.ndarray
            Shape ``(n,)`` — approximate dot product scores.
        """
        query = np.asarray(query, dtype=np.float32).reshape(1, -1)
        if compressed.n_vectors == 0:
            return np.zeros(0, dtype=np.float32)

        # Rotate the query with the same orthogonal matrix
        q_rot = (query @ _rotation(compressed.rotation_seed, compressed.orig_dim)).flatten()

        # <code * scale + min, q> = scale * <code, q> + min * sum(q): no need to
        # materialise the dequantized (n, dim) float matrix
        codes = compressed.unpacked_codes()
        return compressed.scales * (codes @ q_rot) + compressed.mins * float(q_rot.sum())

    # ---- config (for embedding in backend to_dict) ------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_bits": self.n_bits,
            "proj_dim": self.proj_dim,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TurboQuantCompressor":
        return cls(
            n_bits=data.get("n_bits", 4),
            proj_dim=data.get("proj_dim", 64),
            seed=data.get("seed", 42),
        )


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _pack_nibbles(codes: np.ndarray) -> np.ndarray:
    """(n, dim) codes < 16 → (n, ceil(dim/2)) bytes, high nibble first."""
    codes = np.asarray(codes, dtype=np.uint8)
    if codes.shape[1] % 2:
        codes = np.hstack([codes, np.zeros((codes.shape[0], 1), dtype=np.uint8)])
    return np.ascontiguousarray((codes[:, 0::2] << 4) | (codes[:, 1::2] & 0x0F))


def _unpack_nibbles(packed: np.ndarray, dim: int) -> np.ndarray:
    out = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.uint8)
    out[:, 0::2] = packed >> 4
    out[:, 1::2] = packed & 0x0F
    return out[:, :dim]


_ROTATIONS: dict[tuple[int, int], np.ndarray] = {}


def _rotation(seed: int, dim: int) -> np.ndarray:
    """The seeded random rotation, built once per (seed, dim) and reused: a
    QR decomposition of a dim x dim matrix per query was most of the cost of
    a compressed search."""
    key = (int(seed), int(dim))
    R = _ROTATIONS.get(key)
    if R is None:
        R = _random_orthogonal(np.random.RandomState(seed), dim)
        if len(_ROTATIONS) > 8:
            _ROTATIONS.clear()
        _ROTATIONS[key] = R
    return R


def _random_orthogonal(rng: np.random.RandomState, dim: int) -> np.ndarray:
    """Generate a random orthogonal matrix via QR decomposition.

    For small dims this is fast; for large dims (>1024) we use a
    structured random rotation (Hadamard-diagonal) for O(d log d).
    """
    if dim <= 1024:
        H = rng.randn(dim, dim).astype(np.float32)
        Q, _ = np.linalg.qr(H)
        return Q
    else:
        # Structured rotation: D @ H_block (faster for high-dim)
        # Use block-diagonal random orthogonal for tractability
        block = 512
        blocks = []
        for i in range(0, dim, block):
            bsize = min(block, dim - i)
            H = rng.randn(bsize, bsize).astype(np.float32)
            Q, _ = np.linalg.qr(H)
            blocks.append(Q)
        R = np.zeros((dim, dim), dtype=np.float32)
        offset = 0
        for Q in blocks:
            s = Q.shape[0]
            R[offset : offset + s, offset : offset + s] = Q
            offset += s
        # Random sign flip for extra mixing
        signs = rng.choice([-1.0, 1.0], size=dim).astype(np.float32)
        R = R * signs[None, :]
        return R
