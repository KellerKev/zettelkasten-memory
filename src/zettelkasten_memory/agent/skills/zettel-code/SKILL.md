---
name: zettel-code
description: Find your way around a codebase with the zettel code index (repo_map, code_search, code_symbol, code_refs, code_outline) instead of reading whole files or grepping blindly. Use when you start on an unfamiliar repository, look for where something is defined or used, or need a file's structure before editing it.
license: MIT
---

# zettel code index

zettel parses every git repository it is used in with tree-sitter. It covers Python,
JavaScript, TypeScript and TSX, Rust, Go, Java, C, C++, Bash, and Markdown headings. It stores
each repository's definitions and references in a local index, and before every query it brings
the index up to date with the files on disk, uncommitted edits included.

| Need | Tool |
|---|---|
| An overview: which files matter, and what they define | `repo_map` (most-used code first) |
| Where something is defined, by name | `code_symbol("Class.method")` (or a plain name) |
| Definitions about a topic | `code_search("token refresh")` (name, signature, doc and path words) |
| Who calls or imports something | `code_refs("name")` |
| A file's structure before you read or edit it | `code_outline("src/x.py")`, then read only the lines you need |

Limits to keep in mind:

- References are matched by name, not by type. `code_refs("save")` lists every `save` call,
  whichever class it belongs to. Check the hits that matter.
- Only the languages above have definitions. Other files are listed but not parsed.
- `code_search` matches words. If `code_index(summaries=true)` has been run for this
  repository, it also returns the files whose summaries are closest in meaning.
- Use `all_repos=true` (on `code_search` and `code_symbol`) to search every repository
  indexed on this machine.

When you learn something about the code that the code doesn't say, such as why it is the way
it is, a constraint, or a trap, `remember` it with `code=["path:Symbol"]`.
