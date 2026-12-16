"""The ``zettel`` command: memory and a code index for coding agents.

    zettel install [claude|vibe|all] [--dry-run]   register with Claude Code / Vibe
    zettel uninstall [claude|vibe|all] [--dry-run]
    zettel mcp                                      the MCP server (stdio)
    zettel index [PATH] [--tree DIR] [--summaries]  index a repository, or every one under DIR
    zettel brief [PATH]                             the session briefing
    zettel recall [QUERY] [--tag NAME] [--scope both|repo|global|all] [--kind KIND]
    zettel remember TEXT [--kind KIND] [--scope repo|global] [--code REF ...] [--tag NAME ...]
    zettel tag ID [--add NAME ...] [--remove NAME ...]   name a memory
    zettel tags                                     the names in use
    zettel forget ID                                delete a memory
    zettel stale [PATH]                             memories whose code changed
    zettel status                                   what is stored and indexed
    zettel import-stash [--dry-run] [--map SLUG=PATH ...]
    zettel import-claude-memory [PATH] [--dry-run]   fold in Claude Code's memory files
    zettel hook <claude|vibe> <event>               (run by the agents)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _ws(args, agent: str | None = None):
    from .workspace import Workspace

    return Workspace(agent=agent or "cli", cwd=getattr(args, "path", None) or None)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="zettel", description="Memory and a code index for coding agents.")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("install", "uninstall"):
        s = sub.add_parser(name, help=f"{name} the MCP server, hooks and skills")
        s.add_argument("target", nargs="?", default="all", choices=("claude", "vibe", "all"))
        s.add_argument("--dry-run", action="store_true", help="only print what would change")
        if name == "install":
            s.add_argument("--embeddings", default="auto", choices=("auto", "ollama", "tfidf"),
                           help="auto: ollama's nomic-embed-text if it is running, else keywords")

    sub.add_parser("mcp", help="run the MCP server on stdio")

    s = sub.add_parser("index", help="index a repository (default: the current one)")
    s.add_argument("path", nargs="?")
    s.add_argument("--tree", metavar="DIR", help="index every git repository under DIR")
    s.add_argument("--summaries", action="store_true", help="also store one memory per source file")

    s = sub.add_parser("brief", help="print the session briefing")
    s.add_argument("path", nargs="?")

    s = sub.add_parser("recall", help="search memories")
    s.add_argument("query", nargs="?", default="")
    s.add_argument("--tag", help="only memories with this name (from every project)")
    s.add_argument("--scope", choices=("both", "repo", "global", "all"))
    s.add_argument("--kind")
    s.add_argument("--limit", type=int, default=8)
    s.add_argument("--path")

    s = sub.add_parser("remember", help="store a memory")
    s.add_argument("content")
    s.add_argument("--kind", default="note")
    s.add_argument("--scope", default="repo", choices=("repo", "global"))
    s.add_argument("--code", nargs="*", default=[])
    s.add_argument("--replaces")
    s.add_argument("--tag", nargs="*", dest="tags", help="names to find it by later")
    s.add_argument("--path")

    s = sub.add_parser("tag", help="add or remove a memory's names")
    s.add_argument("id")
    s.add_argument("--add", nargs="*", default=[])
    s.add_argument("--remove", nargs="*", default=[])

    s = sub.add_parser("tags", help="the names memories carry")

    s = sub.add_parser("forget", help="delete a memory")
    s.add_argument("id")

    s = sub.add_parser("stale", help="memories about code that has changed since")
    s.add_argument("path", nargs="?")

    sub.add_parser("status", help="what is stored and indexed")

    s = sub.add_parser("import-stash", help="import a stash server's memories (read-only on stash)")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--psql")
    s.add_argument("--map", nargs="*", default=[], metavar="SLUG=PATH")

    s = sub.add_parser("import-claude-memory", help="fold Claude Code's memory files into zettel")
    s.add_argument("path", nargs="?", help="only the project at PATH (default: every project)")
    s.add_argument("--dry-run", action="store_true")

    s = sub.add_parser("hook", help="run an agent hook (reads its JSON on stdin)")
    s.add_argument("agent", choices=("claude", "vibe"))
    s.add_argument("event")
    s.add_argument("--payload-file", help=argparse.SUPPRESS)

    args = p.parse_args(argv)

    if args.cmd == "hook":
        from .hooks import run

        return run(args.agent, args.event, payload_file=args.payload_file)

    if args.cmd == "mcp":
        from .server import create_server
        from .workspace import Workspace

        create_server(Workspace()).run()
        return 0

    if args.cmd in ("install", "uninstall"):
        from .install import run

        log = run(args.target, uninstall=args.cmd == "uninstall", dry_run=args.dry_run,
                  embeddings=getattr(args, "embeddings", "auto"))
        print("\n".join(log) if log else "nothing to do")
        return 0

    try:
        return _local(args)
    except (ValueError, RuntimeError) as exc:
        print(f"zettel: {exc}", file=sys.stderr)
        return 1


def _local(args) -> int:
    from .workspace import dumps, format_rows

    if args.cmd == "index":
        ws = _ws(args)
        if args.tree:
            for r in ws.code.index_tree(Path(args.tree).expanduser()):
                print(dumps(r))
            return 0
        repo = ws.repo(args.path)
        if repo is None:
            raise ValueError(f"{args.path or 'here'} is not inside a git repository")
        print(dumps(ws.code.refresh(repo.root, force=True)))
        if args.summaries:
            print(dumps({"summaries": ws.summarize_repo(str(repo.root))}))
        return 0
    if args.cmd == "brief":
        print(_ws(args).briefing(repo_path=args.path))
        return 0
    if args.cmd == "recall":
        rows = _ws(args).recall(args.query, scope=args.scope, kind=args.kind, limit=args.limit,
                                repo_path=args.path, tag=args.tag)
        print(format_rows(rows))
        return 0
    if args.cmd == "remember":
        print(dumps(_ws(args, agent="user").remember(
            args.content, kind=args.kind, scope=args.scope, code=args.code,
            replaces=args.replaces, tags=args.tags, trust="user", repo_path=args.path)))
        return 0
    if args.cmd == "tag":
        from .workspace import check_id

        print(dumps({"id": args.id, "tags": _ws(args).tag(check_id(args.id), args.add, args.remove)}))
        return 0
    if args.cmd == "tags":
        rows = _ws(args).tags()
        print("\n".join(f"#{r['tag']}  {r['memories']} in {', '.join(r['scopes'])}  (last {r['last']})"
                        for r in rows) or "No tags yet.")
        return 0
    if args.cmd == "forget":
        from .workspace import check_id

        print(dumps({"deleted": _ws(args).forget(check_id(args.id))}))
        return 0
    if args.cmd == "stale":
        ws = _ws(args)
        repo = ws.project(args.path)
        nss = ws.namespaces("both", repo)
        with ws.session() as mem:
            zs = [z for z in mem._zettels.values()
                  if z.anchors and z.namespace in nss and z.status() == "current"
                  and (z.metadata or {}).get("kind") != "summary"]
        rows = []
        for z in zs:
            row = ws._row(z, repo)
            if any(c["status"] not in ("current", "unknown") for c in row.get("code", [])):
                rows.append(row)
        print(format_rows(rows) if rows else "Nothing stale.")
        return 0
    if args.cmd == "status":
        ws = _ws(args)
        with ws.session() as mem:
            stats = mem.stats
        print(json.dumps({
            "home": str(ws.home),
            "encrypted": (ws.home / "key").exists(),
            "embeddings": ws.config.provider,
            "memories": stats,
            "indexed_repos": [{"repo": r["name"], "root": r["root"], "head": r["head"][:10]}
                              for r in ws.code.repos()],
        }, indent=2, default=str))
        return 0
    if args.cmd == "import-stash":
        from .stash import import_stash

        mapping = dict(m.split("=", 1) for m in args.map)
        report = import_stash(_ws(args, agent="stash-import"), psql=args.psql, mapping=mapping,
                              dry_run=args.dry_run)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "import-claude-memory":
        from .claude_memory import import_claude_memory

        only = Path(args.path).expanduser() if args.path else None
        report = import_claude_memory(_ws(args, agent="claude-code"), only=only, dry_run=args.dry_run)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    raise ValueError(f"unknown command {args.cmd}")


if __name__ == "__main__":
    sys.exit(main())
