"""
Zettelkasten-inspired semantic memory for AI agents.

Works standalone or as a plugin for CrewAI, LangGraph, and Claude Code (MCP).
"""

from .backends import (
    EmbeddingBackend,
    FaissBackend,
    HybridBackend,
    SearchBackend,
    TfidfBackend,
    embedder_id,
)
from .camouflage import CamouflageCodec, CamouflageError
from .compression import CompressedVectors, TurboQuantCompressor
from .core import SearchResult, Zettel, ZettelMemory
from .crypto import EncryptionError, KeyNotFoundError
from .providers import (
    CohereEmbeddings,
    EmbeddingRefused,
    MalgraEmbeddings,
    OllamaEmbeddings,
    OpenAIEmbeddings,
    SentenceTransformerEmbeddings,
    SnowflakeCortexEmbeddings,
    VoyageEmbeddings,
)
from .storelock import StoreConflictError, StoreLockedError

__version__ = "0.23.0"
__all__ = [
    "CamouflageCodec",
    "CamouflageError",
    "CohereEmbeddings",
    "CompressedVectors",
    "EmbeddingBackend",
    "EmbeddingRefused",
    "EncryptionError",
    "FaissBackend",
    "HybridBackend",
    "KeyNotFoundError",
    "MalgraEmbeddings",
    "OllamaEmbeddings",
    "OpenAIEmbeddings",
    "SearchBackend",
    "SearchResult",
    "SentenceTransformerEmbeddings",
    "SnowflakeCortexEmbeddings",
    "StoreConflictError",
    "StoreLockedError",
    "TfidfBackend",
    "TurboQuantCompressor",
    "VoyageEmbeddings",
    "embedder_id",
    "Zettel",
    "ZettelMemory",
]
