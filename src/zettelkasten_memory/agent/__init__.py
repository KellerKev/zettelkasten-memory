"""zettel for coding agents (Claude Code, Mistral Vibe): repository-scoped
memory with code anchors, a code index, session briefings and checkpoints.
See docs/agents.md."""

from .workspace import GLOBAL, KINDS, Workspace

__all__ = ["GLOBAL", "KINDS", "Workspace"]
