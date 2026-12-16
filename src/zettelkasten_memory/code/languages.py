"""Which tree-sitter grammar reads which file, and the queries that find
definitions, references and imports in it.

The queries use the tags convention every grammar shares (``@name`` inside a
``@definition.<kind>`` or ``@reference.<kind>`` capture). Grammars that ship
a tags query (``TAGS_QUERY``) use it; TypeScript, TSX and Bash, which do not,
use the ones here. ``EXTRA`` adds what the shipped queries leave out: imports
everywhere, and calls in C and C++.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Any

# extension -> language
EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
}
# read as text, outlined by headings, not parsed by a grammar
MARKDOWN = {".md", ".markdown", ".mdx", ".rst"}

# (module, attribute that returns the language pointer)
_GRAMMARS: dict[str, tuple[str, str]] = {
    "python": ("tree_sitter_python", "language"),
    "javascript": ("tree_sitter_javascript", "language"),
    "typescript": ("tree_sitter_typescript", "language_typescript"),
    "tsx": ("tree_sitter_typescript", "language_tsx"),
    "rust": ("tree_sitter_rust", "language"),
    "go": ("tree_sitter_go", "language"),
    "java": ("tree_sitter_java", "language"),
    "c": ("tree_sitter_c", "language"),
    "cpp": ("tree_sitter_cpp", "language"),
    "bash": ("tree_sitter_bash", "language"),
}

_TS_TAGS = """
(function_declaration name: (identifier) @name) @definition.function
(generator_function_declaration name: (identifier) @name) @definition.function
(class_declaration name: (type_identifier) @name) @definition.class
(abstract_class_declaration name: (type_identifier) @name) @definition.class
(interface_declaration name: (type_identifier) @name) @definition.interface
(type_alias_declaration name: (type_identifier) @name) @definition.type
(enum_declaration name: (identifier) @name) @definition.type
(module name: (identifier) @name) @definition.module
(internal_module name: (identifier) @name) @definition.module
(method_definition name: (property_identifier) @name) @definition.method
(abstract_method_signature name: (property_identifier) @name) @definition.method
(lexical_declaration
  (variable_declarator
    name: (identifier) @name
    value: [(arrow_function) (function_expression)]) @definition.function)
(call_expression function: (identifier) @name) @reference.call
(call_expression
  function: (member_expression property: (property_identifier) @name)) @reference.call
(new_expression constructor: (identifier) @name) @reference.class
(type_annotation (type_identifier) @name) @reference.type
"""

_BASH_TAGS = """
(function_definition name: (word) @name) @definition.function
(command name: (command_name (word) @name)) @reference.call
"""

_C_CALLS = """
(call_expression function: (identifier) @name) @reference.call
(call_expression function: (field_expression field: (field_identifier) @name)) @reference.call
"""

# imports: @name is the module / path imported
EXTRA: dict[str, str] = {
    "python": """
(import_statement name: (dotted_name) @name) @reference.import
(import_statement name: (aliased_import name: (dotted_name) @name)) @reference.import
(import_from_statement module_name: (dotted_name) @name) @reference.import
(import_from_statement module_name: (relative_import) @name) @reference.import
""",
    "javascript": """
(import_statement source: (string (string_fragment) @name)) @reference.import
""",
    "typescript": """
(import_statement source: (string (string_fragment) @name)) @reference.import
""",
    "tsx": """
(import_statement source: (string (string_fragment) @name)) @reference.import
""",
    "rust": """
(use_declaration argument: (_) @name) @reference.import
""",
    "go": """
(import_spec path: (interpreted_string_literal) @name) @reference.import
""",
    "java": """
(import_declaration (scoped_identifier) @name) @reference.import
""",
    "c": _C_CALLS + """
(preproc_include path: (_) @name) @reference.import
""",
    "cpp": _C_CALLS + """
(preproc_include path: (_) @name) @reference.import
""",
}


@dataclass
class Grammar:
    name: str
    language: Any  # tree_sitter.Language
    queries: list[Any]  # tree_sitter.Query


def language_of(path: str) -> str | None:
    suffix = PurePosixPath(path).suffix.lower()
    if suffix in MARKDOWN:
        return "markdown"
    return EXTENSIONS.get(suffix)


def available() -> bool:
    try:
        import tree_sitter  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=None)
def grammar(name: str) -> Grammar | None:
    """The parser setup for language *name*, or None when tree-sitter or its
    grammar package is not installed (the file is then indexed without
    symbols)."""
    spec = _GRAMMARS.get(name)
    if spec is None:
        return None
    try:
        from tree_sitter import Language, Query

        mod = importlib.import_module(spec[0])
    except ImportError:
        return None
    lang = Language(getattr(mod, spec[1])())
    tags = {"typescript": _TS_TAGS, "tsx": _TS_TAGS, "bash": _BASH_TAGS}.get(name)
    if tags is None:
        tags = getattr(mod, "TAGS_QUERY", "")
    queries = []
    for source in (tags, EXTRA.get(name, "")):
        if source.strip():
            queries.append(Query(lang, source))
    return Grammar(name, lang, queries)
