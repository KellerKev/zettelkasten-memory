# zettel for coding agents (Claude Code, Mistral Vibe)

zettel gives a coding agent two things it doesn't have by itself. The first is a memory that
lasts across sessions and knows which repository, and which code, each memory is about. The
second is an index of the code that the agent can ask instead of reading whole files. Both run
locally: nothing leaves the machine unless you configure an embedding service that does.

## Set up

```bash
pixi install -e agent                       # tree-sitter, MCP, encryption
.pixi/envs/agent/bin/zettel install --dry-run
.pixi/envs/agent/bin/zettel install         # or: install claude | install vibe
```

`zettel install` does the following:

- Creates `~/.zettel/`, readable only by you. It holds:
  - the store's encryption key `key`, mode 0600;
  - `config.toml`, which turns on Ollama's `nomic-embed-text` if Ollama is running, and
    otherwise uses keyword search.
- In **Claude Code**:
  - registers the MCP server `zettel` for all projects (`claude mcp add --scope user`);
  - adds hooks to `~/.claude/settings.json`;
  - installs the two skills in `~/.claude/skills`.
- In **Vibe**:
  - adds an `[[mcp_servers]]` stdio entry to `~/.vibe/config.toml`;
  - adds hooks to `~/.vibe/hooks.toml`;
  - installs the skills in `~/.vibe/skills`.

Install backs up every file before changing it (`<file>.bak.zettel-<time>`) and marks what it
adds. Running it again replaces its own entries. `zettel uninstall` removes exactly what it
added.

The commands point at `.pixi/envs/agent/bin/zettel` by absolute path, so a hook doesn't pay
pixi's start-up time. If you move the checkout, run `zettel install` again.

## Day to day

Work as usual: the briefing, recall, checkpoints and the code index are used by the agent
through its skills. To steer it, say what you want in plain words: "remember that…",
"remember globally that…", "remember for project x…", "what do we have on project x?",
"what did we decide about…", "add a todo…", "checkpoint where we are". From the shell, `zettel brief`, `zettel recall`, `zettel remember`, `zettel stale` and
`zettel status` show and change the same store.

Outside code it works the same way: start the agent in any folder (research, writing,
finances) and that folder is a project with its own memories, todos and checkpoints.

## Where memories go

There is one store, `~/.zettel/memory.json`, encrypted with AES-256-GCM. It holds a namespace
per repository plus `global`:

- **Repository namespace:** `repo:<owner>/<name>`, taken from the `origin` remote (else the
  first remote, else `local/<directory>`). An SSH clone, an HTTPS clone and a Forgejo mirror
  of the same project therefore share their memories.
- **`global`:** what holds everywhere, such as the user's preferences and facts about the
  machine or the infrastructure.
- **Directories that aren't git repositories** are projects too, named `local/<directory>`.
  Their memories are kept apart in the same way, but the code tools need git.

Recall searches the current repository and `global` by default, or `repo`, `global` or `all`.

## Naming memories (tags)

Give memories a name, and any agent in any folder can find them by it later:

- "Remember for project x: the venue holds 200 people", or "tag that as project x". The agent
  stores it with `tags=["project x"]`, or names an existing memory with the `tag` tool.
- In Vibe, a week later, somewhere else: "what do we have on project x?". The agent calls
  `recall(tag="project x")` and gets every current memory with that name, from every project,
  newest first. Add a query to search within the name (`recall("budget", tag="project x")`).
  A plain `recall("project x")` also puts that name's memories first.
- `tags` lists the names in use, with how many memories carry each and where.

Names ignore case, spaces and underscores: "Project X", "project_x" and "#project-x" are the
same tag, `project-x`. A memory keeps its names when it is updated with `replaces=`, and they
show in its header (`#project-x`). The store's own keywords are kept apart from your names.
Several sessions in Claude Code and Vibe can use the store at once: each change holds the
store's lock and re-reads what other processes wrote, so nothing is lost.

## Memories that know their code

A memory can name the code it is about: `remember(..., code=["src/auth.py:refresh_token"])`.
A reference can be a path, `path:Symbol`, or just a symbol name, which is looked up in the
index. zettel stores an **anchor** for each reference: repository, path, symbol, the commit
checked out, the file's git blob, and a hash of the symbol's body.

When the memory is recalled, each anchor is checked against the code as it is now:

| status | means |
|---|---|
| current | that code is unchanged, even if the rest of the file changed |
| changed | the symbol (or, without one, the file) was edited since the memory was written |
| moved | the symbol is now in another file |
| gone | the file or symbol no longer exists |
| unknown | that repository is not indexed on this machine |

The briefing flags decisions whose code changed. `zettel stale` lists every such memory.
Nothing is deleted automatically: the agent, or you, decides whether to update the memory
(`replaces=`) or `forget` it.

## The code index

`~/.zettel/code.db` (SQLite) indexes every repository zettel is used in:

- the files git knows, plus new files not yet added (not ignored ones);
- for Python, JavaScript, TypeScript and TSX, Rust, Go, Java, C, C++ and Bash: the definitions
  (with qualified names, signatures, doc comments and line spans) and the references (calls,
  constructions, types, imports), parsed with tree-sitter;
- Markdown: headings as sections.

**Staying current:** indexing is incremental by git blob. Every code query first brings the
repository up to date with the working tree, uncommitted edits included, which costs one
`git ls-files` when nothing changed.

**Skipped:** vendored and build directories (`node_modules`, `target`, `.venv`, …), minified
and generated files, and files over 1 MB.

**References are matched by name, not by type:** `code_refs("save")` lists every call of
anything called `save`. Good enough to find candidates fast; check the ones that matter.

To index many repositories at once, for example every Forgejo clone under
`~/forgejo/<owner>/<repo>`:

```bash
zettel index --tree ~/forgejo
```

Then `code_search` and `code_symbol` with `all_repos=true` search all of them.

`zettel index --summaries` (or the `code_index(summaries=true)` tool) also stores one memory per
source file: its doc line and what it defines, anchored to the file. Then `code_search` also
finds files by meaning. Summaries are replaced when their file changes and removed when it is
deleted, and plain `recall` leaves them out.

## Tools (MCP server `zettel`)

| tool | does |
|---|---|
| `recall(query, scope, kind, limit, include_history)` | search memories; each comes in a marked block with its code status |
| `recall(tag=...)` | memories with that name, from every project unless `scope` is given |
| `remember(content, kind, scope, code, replaces, related, tags)` | store a note, decision, fact, preference or todo; returns similar memories it may duplicate |
| `tag(id, add, remove)`, `tags(scope)` | name an existing memory (or remove a name); the names in use |
| `forget(id)`, `done(id)`, `history(id)`, `todos()` | delete; close a todo (kept as history); versions; open todos |
| `checkpoint(summary, next_steps, files)` | where the work stands; replaces the repository's previous checkpoint |
| `briefing()` | what a session starts with |
| `repo_map(budget_tokens)` | files ranked by how much the rest of the code uses them, with their top-level definitions |
| `code_search(query)`, `code_symbol(name)`, `code_refs(name)`, `code_outline(path)`, `code_index()` | the code index |

Every tool takes `repo=` (a path) for a repository other than the one the agent was started
in.

## Hooks

| agent | event | what zettel does |
|---|---|---|
| Claude Code | SessionStart (startup, resume, clear, compact) | adds the briefing to the context: last checkpoint, open todos, recent decisions (flagged when their code changed), preferences, a code map |
| Claude Code | PreCompact | saves a checkpoint from facts: files edited (from the transcript), commits since the session started, uncommitted changes, the last requests; asks the compaction summary to keep memory ids |
| Claude Code | PostCompact | the compaction summary, plus those facts, becomes the checkpoint |
| Claude Code | SessionEnd | the factual checkpoint, in a background process |
| Vibe | session_start | the briefing |
| Vibe | session_end | a checkpoint from git (commits and changes since the start), in the background: Vibe waits at most 2 s for end hooks |

Notes on the hooks:

- **Sessions where nothing happened:** no checkpoint is stored.
- **Vibe and compaction:** Vibe has no compaction hook, so its `zettel-memory` skill asks the
  agent to call `checkpoint` itself when the context grows long.
- **Failures:** a hook never fails a session. Errors go to `~/.zettel/hooks.log`.
- **Large repositories:** the first time one is opened, it is indexed in the background and the
  briefing leaves out the code map that once.

## Command line

```text
zettel install|uninstall [claude|vibe|all] [--dry-run]
zettel mcp                                      the MCP server (stdio)
zettel index [PATH] [--tree DIR] [--summaries]
zettel brief [PATH]
zettel recall [QUERY] [--tag NAME] [--scope both|repo|global|all] [--kind KIND]
zettel remember TEXT [--kind KIND] [--scope repo|global] [--code REF ...] [--replaces ID] [--tag NAME ...]
zettel tag ID [--add NAME ...] [--remove NAME ...]
zettel tags
zettel forget ID
zettel stale [PATH]
zettel status
zettel import-stash [--dry-run] [--map SLUG=PATH ...]
zettel import-claude-memory [PATH] [--dry-run]  fold in Claude Code's own memory files
zettel hook claude|vibe EVENT                   (run by the agents)
```

## Moving from stash

`zettel import-stash` imports a [stash](https://github.com/alash3al/stash) server's memories.
It reads Postgres through `psql` in a read-only transaction and maps each stash table to a kind
of memory:

| stash | zettel |
|---|---|
| episodes | notes |
| current facts | facts |
| relationships | facts in the form "A —relation→ B" |
| patterns | notes |
| active goals | todos |
| failures | notes, with their lesson |

- **Namespaces:** stash's `/` goes to `global`. `--map /projects/x=~/path/to/repo` sends a stash
  namespace to that repository.
- **Provenance:** each imported memory records its stash row in `source`, so running the import
  again imports only what is new.
- **Afterwards:** remove stash from Claude Code with `claude mcp remove stash -s user`.

## Claude Code's own memory

Claude Code also keeps per-project memory files in `~/.claude/projects/<project>/memory/`.
`zettel import-claude-memory` folds them into zettel, mapping each file's `type` like this:

| type | becomes |
|---|---|
| `user` | a global fact |
| `feedback` | a global preference |
| `project` | a fact in that project's namespace |
| `reference` | a note in that project's namespace |

- **Projects that no longer exist:** their memories keep a `local/<name>` namespace.
- **Lost index lines:** a line in `MEMORY.md` whose file is gone is imported as a note.
- **Links:** `[[name]]` links between memories become zettel links.

The Claude Code SessionStart hook runs the import for the project the session starts in, so
what Claude remembers keeps flowing into zettel:

- a file that changed replaces its memory, and the old version stays as history;
- a file Claude deleted is deleted, every version of it;
- a memory you merged into another one (`done`) or moved to another project
  (`Workspace.move`) stays that way until its file changes.

