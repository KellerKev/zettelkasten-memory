"""How add and search cost grow with store size — the basis for the default
``max_zettels`` and for knowing when to switch backends.

Uses a deterministic hashing embedder (no model calls), so the numbers are
zettel's own cost: indexing, auto-linking, scoring. Real embedding calls add
their latency per stored memory (one call) and per search (one call).

    pixi run -e dev python benchmarks/scaling.py --sizes 1000 5000 20000
    pixi run -e dev python benchmarks/scaling.py --persistence
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zettelkasten_memory import ZettelMemory  # noqa: E402
from zettelkasten_memory.backends import EmbeddingBackend, TfidfBackend  # noqa: E402

WORDS = [f"w{i}" for i in range(3000)]


def hashing_embed(texts: list[str], dim: int = 384) -> np.ndarray:
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.split():
            h = int(hashlib.blake2b(w.encode(), digest_size=8).hexdigest(), 16)
            out[i, h % dim] += 1.0 if (h >> 20) & 1 else -1.0
    return out


def corpus(n: int, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    # Zipf-ish word use, 12-30 words per memory: roughly chat-message sized
    p = 1.0 / np.arange(1, len(WORDS) + 1)
    p /= p.sum()
    return [" ".join(rng.choice(WORDS, size=int(rng.integers(12, 31)), p=p)) for _ in range(n)]


def measure(backend_name: str, n: int) -> dict:
    backend = (
        TfidfBackend() if backend_name == "tfidf" else EmbeddingBackend(embed_fn=hashing_embed)
    )
    mem = ZettelMemory(max_zettels=n + 1, backend=backend)
    texts = corpus(n)
    t0 = time.perf_counter()
    last = []
    for i, t in enumerate(texts):
        s = time.perf_counter()
        mem.add(t)
        if i >= n - 100:
            last.append(time.perf_counter() - s)
    fill = time.perf_counter() - t0
    queries = corpus(50, seed=1)
    mem.search(queries[0], record_access=False)  # warm (a pending refit happens here)
    s = time.perf_counter()
    for q in queries:
        mem.search(q, limit=10, record_access=False)
    search_ms = 1000 * (time.perf_counter() - s) / len(queries)
    return {
        "backend": backend_name,
        "n": n,
        "fill_s": round(fill, 2),
        "add_ms_at_n": round(1000 * float(np.mean(last)), 2),
        "search_ms": round(search_ms, 2),
    }


def measure_persistence(n: int, tmpdir: str, encrypt: bool) -> dict:
    """Save/load time and file size for an embedding store of n memories (the
    servers save after every change, so save time bounds a store's size)."""
    import os as _os

    mem = ZettelMemory(max_zettels=n + 1, backend=EmbeddingBackend(embed_fn=hashing_embed))
    for t in corpus(n):
        mem.add(t)
    path = Path(tmpdir) / f"store-{n}-{int(encrypt)}.json"
    key = _os.urandom(32) if encrypt else None
    t0 = time.perf_counter()
    mem.save(path, encrypt=encrypt, key=key)
    save_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    ZettelMemory.load(path, embed_fn=hashing_embed, key=key)
    load_s = time.perf_counter() - t0
    return {
        "n": n,
        "encrypt": encrypt,
        "save_ms": round(save_s * 1000, 1),
        "load_ms": round(load_s * 1000, 1),
        "mb": round(path.stat().st_size / 1e6, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 5000, 20000])
    ap.add_argument("--backends", nargs="+", default=["tfidf", "embedding"])
    ap.add_argument("--persistence", action="store_true", help="measure save/load instead")
    args = ap.parse_args()
    if args.persistence:
        import tempfile

        d = tempfile.mkdtemp()
        print(f"{'n':>6s} {'enc':>5s} {'save ms':>8s} {'load ms':>8s} {'MB':>6s}")
        for n in args.sizes:
            for enc in (False, True):
                r = measure_persistence(n, d, enc)
                print(
                    f"{n:6d} {str(enc):>5s} {r['save_ms']:8.1f} {r['load_ms']:8.1f} {r['mb']:6.2f}"
                )
        return
    print(f"{'backend':10s} {'n':>7s} {'fill s':>8s} {'add ms@n':>9s} {'search ms':>10s}")
    for b in args.backends:
        for n in args.sizes:
            r = measure(b, n)
            print(
                f"{b:10s} {n:7d} {r['fill_s']:8.2f} {r['add_ms_at_n']:9.2f} {r['search_ms']:10.2f}"
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
