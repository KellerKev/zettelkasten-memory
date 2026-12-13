"""
CrewAI adapter — plug ZettelMemory into CrewAI's memory system.

CrewAI memory works through Storage backends. This module provides
ZettelStorage which implements CrewAI's RAGStorage interface so you
can use Zettelkasten memory as the backing store for any CrewAI
memory type (short-term, long-term, entity).

Usage:
    from crewai import Crew, Agent, Task
    from crewai.memory import ShortTermMemory
    from zettelkasten_memory.adapters.crewai import ZettelStorage

    storage = ZettelStorage(persist_path="crew_memory.json")

    crew = Crew(
        agents=[...],
        tasks=[...],
        memory=True,
        short_term_memory=ShortTermMemory(storage=storage),
    )
"""

from __future__ import annotations

import json
import logging
from typing import Any

from zettelkasten_memory.core import ZettelMemory

logger = logging.getLogger(__name__)


class ZettelStorage:
    """
    CrewAI-compatible storage backend backed by ZettelMemory.

    Implements the interface that CrewAI's memory classes expect from a
    storage object: save(), search(), and reset().
    """

    def __init__(
        self,
        persist_path: str | None = None,
        max_zettels: int = 5000,
        **kwargs: Any,
    ):
        self._persist_path = persist_path
        self._mem = ZettelMemory(max_zettels=max_zettels)

        if persist_path:
            try:
                self._mem = ZettelMemory.load(persist_path)
            except FileNotFoundError:
                logger.info("no store at %s, starting fresh", persist_path)
            except (json.JSONDecodeError, KeyError, ValueError, OSError) as exc:
                # Never silently replace a corrupt store: the next save()
                # would overwrite it and destroy the data.
                raise RuntimeError(f"corrupt or unreadable memory store at {persist_path}") from exc

    def save(self, value: Any, metadata: dict[str, Any] | None = None, agent: str = "") -> None:
        """Store a memory entry. Called by CrewAI after task execution."""
        if isinstance(value, dict):
            content = value.get("content", value.get("text", str(value)))
        else:
            content = str(value)

        tags: set[str] = set()
        if agent:
            tags.add(f"agent:{agent}")

        with self._session():
            self._mem.add(content, metadata=metadata or {}, tags=tags)

    def search(self, query: str, limit: int = 3, score_threshold: float = 0.0) -> list[dict]:
        """Search memory. Called by CrewAI before task execution for context."""
        with self._session():
            results = self._mem.search(query, limit=limit, min_score=score_threshold)
        return [
            {
                "context": r.zettel.content,
                "metadata": r.zettel.metadata,
                "score": r.score,
            }
            for r in results
        ]

    def reset(self) -> None:
        """Clear all memory."""
        with self._session():
            self._mem.delete_where(namespace=None, where=lambda z: True, dry_run=False)
            if self._persist_path:
                self._mem.save(self._persist_path)

    def _session(self):
        """With a store file: hold its lock, re-read it if another process
        (another crew) wrote it, save at the end if anything changed."""
        if self._persist_path:
            return self._mem.transaction(self._persist_path)
        return self._mem._lock
