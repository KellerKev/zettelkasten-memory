"""One file in, its symbols and references out.

A symbol is a definition (function, method, class, interface, type, module,
macro, constant, or a markdown section) with its qualified name, line span,
signature, doc text and a hash of its body, so a memory anchored to it can
tell later whether it changed. A reference is a name used in the file (a
call, a type, an import) with its line; matching references to definitions
is by name only, as there is no type resolution here.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from .languages import grammar

MAX_SIGNATURE = 240
MAX_DOC = 400

# definition kinds whose children are members (their functions are methods)
_CONTAINERS = {"class", "interface", "module", "impl"}
# node types that wrap a definition and carry its comments / decorators
_WRAPPERS = {"decorated_definition", "export_statement", "template_declaration"}


@dataclass
class Symbol:
    name: str
    qualified: str
    kind: str
    start: int  # 1-based, inclusive
    end: int
    signature: str
    doc: str
    body_hash: str
    top_level: bool


@dataclass
class Ref:
    name: str
    line: int
    kind: str  # call, class, type, implementation, import


@dataclass
class Parsed:
    lang: str
    lines: int
    doc: str = ""
    symbols: list[Symbol] = field(default_factory=list)
    refs: list[Ref] = field(default_factory=list)
    error: str = ""


def body_hash(text: bytes) -> str:
    """A hash of a definition's text that ignores trailing whitespace."""
    norm = b"\n".join(line.rstrip() for line in text.strip().splitlines())
    return hashlib.sha256(norm).hexdigest()[:16]


def _text(node, src: bytes) -> str:
    return src[node.start_byte : node.end_byte].decode("utf-8", "replace")


def _squash(s: str, limit: int) -> str:
    s = " ".join(s.split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


_COMMENT_MARKS = re.compile(r"^\s*(?://[/!]|/\*[*!]?|\*/|\*|//|#+!?|--)\s?")


def _clean_comment(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = _COMMENT_MARKS.sub("", line).rstrip()
        line = re.sub(r"\s*\*/\s*$", "", line)
        lines.append(line)
    return "\n".join(lines).strip()


def _first_paragraph(text: str) -> str:
    para = text.strip().split("\n\n", 1)[0]
    return _squash(para, MAX_DOC)


def _python_docstring(body, src: bytes) -> str:
    if body is None:
        return ""
    for child in body.named_children:
        if child.type == "comment":
            continue
        if child.type == "expression_statement" and child.named_children:
            s = child.named_children[0]
            if s.type == "string":
                raw = _text(s, src)
                raw = re.sub(r'^[rbuRBU]*("""|\'\'\'|"|\')', "", raw)
                raw = re.sub(r'("""|\'\'\'|"|\')$', "", raw)
                return _first_paragraph(raw)
        return ""
    return ""


def _leading_comment(node, src: bytes) -> str:
    """The comment block right above *node* (or above its wrapper)."""
    while node.parent is not None and node.parent.type in _WRAPPERS:
        node = node.parent
    parts = []
    prev = node.prev_named_sibling
    expect = node.start_point[0]
    while prev is not None and "comment" in prev.type and prev.end_point[0] >= expect - 1:
        parts.append(_text(prev, src))
        expect = prev.start_point[0]
        prev = prev.prev_named_sibling
    return _first_paragraph(_clean_comment("\n".join(reversed(parts)))) if parts else ""


def _signature(node, src: bytes) -> str:
    body = node.child_by_field_name("body")
    if body is not None and body.start_byte > node.start_byte:
        head = src[node.start_byte : body.start_byte].decode("utf-8", "replace")
    else:
        head = _text(node, src).split("\n", 1)[0]
    return _squash(head.rstrip("{: \n\t"), MAX_SIGNATURE)


def _definition_node(node, kind: str):
    """C/C++ tags capture the declarator; the definition is the enclosing
    function (or, for a prototype, the declaration)."""
    if node.type == "function_declarator":
        cur = node.parent
        while cur is not None and cur.type not in ("function_definition", "declaration",
                                                    "field_declaration"):
            cur = cur.parent
        if cur is not None:
            return cur, ("declaration" if cur.type != "function_definition" else kind)
    return node, kind


def parse(lang: str, src: bytes) -> Parsed:
    """Symbols and references of one file in language *lang*."""
    lines = src.count(b"\n") + (1 if src and not src.endswith(b"\n") else 0)
    if lang == "markdown":
        return _parse_markdown(src, lines)
    g = grammar(lang)
    out = Parsed(lang=lang, lines=lines)
    if g is None:
        return out
    from tree_sitter import Parser, QueryCursor

    try:
        tree = Parser(g.language).parse(src)
    except Exception as exc:  # noqa: BLE001 - a file the grammar chokes on is skipped
        out.error = str(exc)
        return out
    root = tree.root_node

    defs: dict[tuple[int, int], tuple[object, str, str]] = {}  # span -> (node, name, kind)
    refs: set[tuple[str, int, str]] = set()
    for query in g.queries:
        for _idx, caps in QueryCursor(query).matches(root):
            names = caps.get("name") or []
            if not names:
                continue
            name = _text(names[0], src).strip()
            for key, nodes in caps.items():
                if key.startswith("definition."):
                    kind = key.split(".", 1)[1]
                    node, kind = _definition_node(nodes[0], kind)
                    span = (node.start_byte, node.end_byte)
                    if span not in defs or defs[span][2] == "function":
                        defs[span] = (node, name, kind)
                elif key.startswith("reference."):
                    kind = key.split(".", 1)[1]
                    if kind == "import":
                        name = name.strip("\"'<>")
                    if name:
                        refs.add((name, names[0].start_point[0] + 1, kind))

    # qualified names: the definitions (and Rust impl blocks) a definition sits in
    by_node = {span: (name, kind) for span, (_n, name, kind) in defs.items()}
    for (node, name, kind) in defs.values():
        quals: list[str] = []
        in_container = False
        own = (node.start_byte, node.end_byte)
        cur = node.parent
        while cur is not None:
            span = (cur.start_byte, cur.end_byte)
            if span == own:  # a wrapper with the same extent, not a container
                pass
            elif span in by_node:
                quals.append(by_node[span][0])
                in_container = in_container or by_node[span][1] in _CONTAINERS
            elif cur.type == "impl_item":
                t = cur.child_by_field_name("type")
                if t is not None:
                    quals.append(_text(t, src))
                    in_container = True
            cur = cur.parent
        if node.type == "method_declaration" and lang == "go":
            recv = node.child_by_field_name("receiver")
            if recv is not None:
                rtype = re.findall(r"[A-Za-z_]\w*", _text(recv, src))
                if rtype:
                    quals.append(rtype[-1])
                    in_container = True
        if kind == "function" and in_container:
            kind = "method"
        if kind == "constant" and not (name.isupper() or name == "__all__"):
            continue
        if lang == "python":
            doc = _python_docstring(node.child_by_field_name("body"), src)
        else:
            doc = ""
        doc = doc or _leading_comment(node, src)
        text = src[node.start_byte : node.end_byte]
        out.symbols.append(
            Symbol(
                name=name,
                qualified=".".join([*reversed(quals), name]),
                kind=kind,
                start=node.start_point[0] + 1,
                end=node.end_point[0] + 1,
                signature=_signature(node, src),
                doc=doc,
                body_hash=body_hash(text),
                top_level=not quals,
            )
        )
    out.symbols.sort(key=lambda s: (s.start, s.qualified))
    out.refs = [Ref(n, line, k) for n, line, k in sorted(refs, key=lambda r: (r[1], r[0]))]

    # what the file says about itself
    if lang == "python":
        out.doc = _python_docstring(root, src)
    else:
        first = root.named_children[0] if root.named_children else None
        if first is not None and "comment" in first.type:
            out.doc = _leading_comment_block(root, src)
    return out


def _leading_comment_block(root, src: bytes) -> str:
    parts = []
    for child in root.named_children:
        if "comment" not in child.type:
            break
        parts.append(_text(child, src))
    text = _clean_comment("\n".join(parts))
    if text.startswith("!"):  # a shebang
        text = text.split("\n", 1)[1] if "\n" in text else ""
    return _first_paragraph(text)


_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _parse_markdown(src: bytes, lines: int) -> Parsed:
    out = Parsed(lang="markdown", lines=lines)
    text = src.decode("utf-8", "replace").splitlines()
    heads: list[tuple[int, int, str]] = []  # (line index, level, title)
    fence = False
    for i, line in enumerate(text):
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
            continue
        m = None if fence else _HEADING.match(line)
        if m:
            heads.append((i, len(m.group(1)), m.group(2)))
    stack: list[tuple[int, str]] = []
    for n, (i, level, title) in enumerate(heads):
        end = len(text)
        for j, lvl, _t in heads[n + 1 :]:
            if lvl <= level:
                end = j
                break
        while stack and stack[-1][0] >= level:
            stack.pop()
        qual = " / ".join([t for _l, t in stack] + [title])
        para = _prose("\n".join(text[i + 1 : end]))
        out.symbols.append(
            Symbol(
                name=title,
                qualified=qual,
                kind="section",
                start=i + 1,
                end=end,
                signature="#" * level + " " + title,
                doc=_first_paragraph(para),
                body_hash=body_hash("\n".join(text[i:end]).encode()),
                top_level=level <= 2,
            )
        )
        stack.append((level, title))
    out.doc = _first_paragraph(_prose("\n".join(text)))
    return out


def _prose(body: str) -> str:
    """The first paragraph of prose in markdown: not a heading, code block,
    table, image, html or a link-only line."""
    for p in re.split(r"\n\s*\n", body):
        s = p.strip()
        if s and not s.startswith(("#", "```", "~~~", "|", "<", "!", "[!", "---", "===")):
            return s
    return ""
