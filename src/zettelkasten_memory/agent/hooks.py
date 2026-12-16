"""Hooks for Claude Code and Mistral Vibe: a briefing when a session starts,
and a checkpoint before Claude Code compacts its context and when a session
ends, so the next session starts where this one stopped.

``zettel hook <claude|vibe> <event>`` reads the hook's JSON on stdin and
prints what that agent expects. Nothing here may break a session: every
failure is logged to ``~/.zettel/hooks.log`` and the hook exits 0.

Claude Code: SessionStart (briefing), PreCompact (a checkpoint from the
transcript and git), PostCompact (the compaction summary becomes the
checkpoint), SessionEnd (a checkpoint, in the background).
Vibe: session_start (briefing), session_end (a checkpoint from git, in the
background: Vibe waits at most 2 s for its end hooks). Vibe has no compaction
hook, so its skill asks the agent to call ``checkpoint`` itself.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .workspace import Workspace, _git, zettel_home

logger = logging.getLogger(__name__)

AGENT_NAMES = {"claude": "claude-code", "vibe": "mistral-vibe"}
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
COMPACT_NOTE = (
    "When summarizing, keep the ids of zettel memories (16 hex characters) and of open "
    "todos that this conversation used or created, and the decisions made, so they can be "
    "recalled after compaction."
)


def _sessions_dir(home: Path) -> Path:
    d = home / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe_id(sid: str) -> str:
    return "".join(c for c in str(sid) if c.isalnum() or c in "-_")[:80] or "unknown"


def record_start(home: Path, payload: dict[str, Any], root: Path | None) -> None:
    """What the repository looked like when the session started, so its end
    can tell what the session did."""
    state = {"started": time.time(), "cwd": payload.get("cwd", "")}
    if root is not None:
        state.update(root=str(root), head=_git(root, "rev-parse", "HEAD"),
                     status=_git(root, "status", "--porcelain"))
    path = _sessions_dir(home) / f"{_safe_id(payload.get('session_id', ''))}.json"
    path.write_text(json.dumps(state))
    # forget sessions older than two weeks
    cutoff = time.time() - 14 * 86400
    for old in _sessions_dir(home).glob("*.json"):
        try:
            if old.stat().st_mtime < cutoff:
                old.unlink()
        except OSError:
            pass


def read_start(home: Path, sid: str) -> dict[str, Any]:
    try:
        return json.loads((_sessions_dir(home) / f"{_safe_id(sid)}.json").read_text())
    except (OSError, ValueError):
        return {}


def claude_transcript(path: str | None, max_prompts: int = 3) -> dict[str, Any]:
    """Files edited and the last user requests, from a Claude Code transcript
    (JSONL: one entry per message; tool calls are ``tool_use`` blocks)."""
    edited: list[str] = []
    prompts: list[str] = []
    if not path:
        return {"edited": edited, "prompts": prompts}
    try:
        fh = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return {"edited": edited, "prompts": prompts}
    with fh:
        for line in fh:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            msg = entry.get("message") or {}
            content = msg.get("content")
            if entry.get("type") == "user" and not entry.get("isMeta"):
                text = content if isinstance(content, str) else " ".join(
                    b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text"
                )
                text = " ".join(text.split())
                if text and not text.startswith(("<", "[Request interrupted", "Caveat:")):
                    prompts.append(text[:300])
            elif entry.get("type") == "assistant" and isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") in EDIT_TOOLS:
                        fp = (b.get("input") or {}).get("file_path") or (b.get("input") or {}).get("notebook_path")
                        if fp and fp not in edited:
                            edited.append(fp)
    return {"edited": edited, "prompts": prompts[-max_prompts:]}


def git_activity(root: Path, start: dict[str, Any]) -> dict[str, Any]:
    """Commits made since the session started and the working tree now."""
    out: dict[str, Any] = {"branch": _git(root, "branch", "--show-current")}
    head0 = start.get("head", "")
    if head0:
        log = _git(root, "log", "--oneline", "--no-decorate", "-n", "20", f"{head0}..HEAD")
        out["commits"] = [ln for ln in log.splitlines() if ln]
    status = _git(root, "status", "--porcelain")
    out["status"] = [ln for ln in status.splitlines() if ln][:30]
    # unknown without a record of the start (a session begun before zettel was installed)
    out["changed_since_start"] = "status" in start and status != start["status"]
    return out


def _relative(paths: list[str], root: Path | None) -> list[str]:
    out = []
    for p in paths:
        try:
            out.append(Path(p).resolve().relative_to(root).as_posix() if root else p)
        except ValueError:
            out.append(p)
    return out


def session_summary(agent: str, event: str, payload: dict[str, Any], root: Path | None,
                    start: dict[str, Any], transcript: dict[str, Any] | None) -> str | None:
    """A checkpoint text from what is known for sure (git, and the transcript
    when there is one); None when the session did nothing worth recording."""
    lines = []
    act = git_activity(root, start) if root is not None else {}
    edited = _relative((transcript or {}).get("edited", []), root)
    prompts = (transcript or {}).get("prompts", [])
    if not (act.get("commits") or edited or act.get("changed_since_start")):
        return None
    sid = str(payload.get("session_id", ""))[:8]
    what = {"PreCompact": "was compacted", "SessionEnd": "ended", "session_end": "ended"}.get(event, event)
    reason = payload.get("reason") or payload.get("trigger") or ""
    lines.append(f"{AGENT_NAMES.get(agent, agent)} session {sid} {what}"
                 + (f" ({reason})" if reason else "")
                 + (f" on branch {act['branch']}" if act.get("branch") else "") + ".")
    if prompts:
        lines.append("Last requests: " + " | ".join(f'"{p}"' for p in prompts))
    if act.get("commits"):
        lines.append("Commits: " + "; ".join(act["commits"][:10]))
    if edited:
        lines.append("Files edited: " + ", ".join(edited[:30]))
    if act.get("status"):
        lines.append("Uncommitted: " + ", ".join(s.strip() for s in act["status"]))
    return "\n".join(lines) if len(lines) > 1 else None


# ---------------------------------------------------------------------- handlers
def _workspace(agent: str, payload: dict[str, Any], home: Path | None) -> Workspace:
    return Workspace(home, agent=AGENT_NAMES.get(agent, agent), cwd=payload.get("cwd") or os.getcwd())


def handle(agent: str, event: str, payload: dict[str, Any], *, home: Path | None = None,
           detach: bool = True) -> str:
    """Run one hook; returns what to print on stdout."""
    home = Path(home) if home else zettel_home()
    if agent == "claude":
        if event == "SessionStart":
            text = _start(agent, payload, home)
            return json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart",
                                                      "additionalContext": text}})
        if event == "PreCompact":
            _checkpoint_from_session(agent, event, payload, home)
            return COMPACT_NOTE
        if event == "PostCompact":
            summary = (payload.get("compact_summary") or "").strip()
            if summary:
                # the model's own summary, plus what git and the transcript say for sure
                ws = _workspace(agent, payload, home)
                repo = ws.repo()
                start = read_start(home, payload.get("session_id", ""))
                transcript = claude_transcript(payload.get("transcript_path"))
                facts = session_summary(agent, "PreCompact", payload,
                                        repo.root if repo else None, start, transcript)
                ws.checkpoint(summary + (f"\n\n---\n{facts}" if facts else ""),
                              files=_relative(transcript["edited"], repo.root if repo else None),
                              source="hook:PostCompact", trust="agent",
                              session_id=str(payload.get("session_id", "")))
            return ""
        if event == "SessionEnd":
            _end(agent, event, payload, home, detach)
            return ""
    elif agent == "vibe":
        if event == "session_start":
            text = _start(agent, payload, home)
            return json.dumps({"hook_specific_output": {"additional_context": text}})
        if event == "session_end":
            _end(agent, event, payload, home, detach)
            return ""
    raise ValueError(f"unknown hook {agent} {event}")


def _start(agent: str, payload: dict[str, Any], home: Path) -> str:
    ws = _workspace(agent, payload, home)
    repo = ws.repo()
    record_start(home, payload, repo.root if repo else None)
    first_time = False
    if repo is not None:
        with ws.code._lock:
            first_time = ws.code._db.execute(
                "SELECT 1 FROM repos WHERE root=?", (str(repo.root),)).fetchone() is None
        if first_time:
            # a large repository's first index can take a while: do it in the
            # background and brief without the map this once
            _spawn(["index", str(repo.root)], home)
    if agent == "claude":
        _sync_claude_memory(ws, payload)
    return ws.briefing(repo_map=not first_time)


def _sync_claude_memory(ws: Workspace, payload: dict[str, Any]) -> None:
    """Bring in what Claude Code's own memory holds for this project, so it
    and zettel do not drift apart."""
    from .claude_memory import import_claude_memory

    try:
        import_claude_memory(ws, only=Path(payload.get("cwd") or os.getcwd()))
    except Exception:  # noqa: BLE001 - the briefing matters more
        logger.exception("syncing Claude Code's memory failed")


def _checkpoint_from_session(agent: str, event: str, payload: dict[str, Any], home: Path) -> None:
    ws = _workspace(agent, payload, home)
    repo = ws.repo()
    start = read_start(home, payload.get("session_id", ""))
    transcript = claude_transcript(payload.get("transcript_path")) if agent == "claude" else None
    text = session_summary(agent, event, payload, repo.root if repo else None, start, transcript)
    if text:
        files = _relative((transcript or {}).get("edited", []), repo.root if repo else None)
        ws.checkpoint(text, files=files, source=f"hook:{event}", trust="tool",
                      session_id=str(payload.get("session_id", "")))


def _end(agent: str, event: str, payload: dict[str, Any], home: Path, detach: bool) -> None:
    if not detach:
        _checkpoint_from_session(agent, event, payload, home)
        return
    pending = _sessions_dir(home) / f"end-{_safe_id(payload.get('session_id', ''))}-{os.getpid()}.json"
    pending.write_text(json.dumps(payload))
    _spawn(["hook", agent, event, "--payload-file", str(pending)], home)


def _spawn(args: list[str], home: Path) -> None:
    """Run ``zettel <args>`` detached, so the agent never waits for it."""
    log = open(home / "hooks.log", "ab")
    subprocess.Popen(
        [sys.executable, "-m", "zettelkasten_memory.agent.cli", *args],
        stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
        env={**os.environ, "ZETTEL_HOME": str(home)}, close_fds=True,
    )
    log.close()


def run(agent: str, event: str, *, payload_file: str | None = None) -> int:
    """The ``zettel hook`` command: never fails the agent's session."""
    home = zettel_home()
    home.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("zettelkasten_memory")
    if not any(getattr(h, "_zettel_hooks", False) for h in log.handlers):
        handler = logging.FileHandler(home / "hooks.log")
        handler.setFormatter(logging.Formatter("%(asctime)s %(process)d %(levelname)s %(message)s"))
        handler._zettel_hooks = True  # type: ignore[attr-defined]
        log.addHandler(handler)
        log.setLevel(logging.INFO)
    try:
        if payload_file:
            raw = Path(payload_file).read_text()
            Path(payload_file).unlink(missing_ok=True)
            payload = json.loads(raw or "{}")
            # the background half of an end hook: do the work here
            _checkpoint_from_session(agent, event, payload, home)
            return 0
        payload = json.loads(sys.stdin.read() or "{}")
        out = handle(agent, event, payload, home=home)
        if out:
            sys.stdout.write(out)
    except Exception:  # noqa: BLE001 - a hook must never break the session
        logger.exception("hook %s %s failed", agent, event)
    return 0
