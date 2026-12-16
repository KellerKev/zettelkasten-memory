"""Code awareness: a tree-sitter index of git repositories (symbols,
references, a repository map) and anchors that let a memory about code tell
whether that code has changed since. Needs the ``code`` extra (tree-sitter
and its grammars); without it files are still listed, just not parsed."""

from .git import repo_identity, repo_root
from .index import CodeIndex, default_db_path

__all__ = ["CodeIndex", "default_db_path", "repo_identity", "repo_root"]
