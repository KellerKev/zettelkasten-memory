"""``zettel install`` / ``zettel uninstall``: register the zettel MCP server,
hooks and skills with Claude Code and Mistral Vibe.

Every file it changes is backed up first (``<file>.bak.zettel-<time>``), what
it adds is marked so ``uninstall`` removes exactly that, and ``--dry-run``
only prints what would change.

- Claude Code: ``claude mcp add --scope user zettel``; hooks in
  ``~/.claude/settings.json``; skills in ``~/.claude/skills``.
- Vibe: an ``[[mcp_servers]]`` entry in ``~/.vibe/config.toml``; hooks in
  ``~/.vibe/hooks.toml``; skills in ``~/.vibe/skills``.
"""

from __future__ import annotations

import json
import secrets
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
import urllib.request
from pathlib import Path
from typing import Callable

from .workspace import zettel_home

SKILLS = Path(__file__).parent / "skills"
BEGIN = "# >>> zettel (managed by `zettel install`; `zettel uninstall` removes it) >>>"
END = "# <<< zettel <<<"
CLAUDE_HOOKS = (  # event, matcher, timeout (s)
    ("SessionStart", "startup|resume|clear|compact", 30),
    ("PreCompact", "manual|auto", 30),
    ("PostCompact", None, 30),
    ("SessionEnd", None, 10),
)
VIBE_HOOKS = (("zettel-briefing", "session_start", 30), ("zettel-checkpoint", "session_end", 5))


def command() -> list[str]:
    """How to run zettel from this environment, by absolute path (no pixi
    start-up in hooks)."""
    exe = Path(sys.executable).parent / "zettel"
    if exe.exists():
        return [str(exe)]
    return [sys.executable, "-m", "zettelkasten_memory.agent.cli"]


class Changes:
    def __init__(self, dry_run: bool):
        self.dry_run = dry_run
        self.log: list[str] = []

    def do(self, what: str, fn: Callable[[], object]) -> None:
        self.log.append(("would " if self.dry_run else "") + what)
        if not self.dry_run:
            fn()

    def write(self, path: Path, text: str, what: str) -> None:
        def _w():
            if path.exists():
                shutil.copy2(path, path.with_name(f"{path.name}.bak.zettel-{time.strftime('%Y%m%d%H%M%S')}"))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

        self.do(what + (f" (backup of {path.name} first)" if path.exists() else ""), _w)


def _strip_block(text: str) -> str:
    out, skipping = [], False
    for line in text.splitlines(keepends=True):
        if line.strip() == BEGIN:
            skipping = True
            continue
        if skipping and line.strip() == END:
            skipping = False
            continue
        if not skipping:
            out.append(line)
    return "".join(out).rstrip("\n") + ("\n" if out else "")


def _toml_str(s: str) -> str:
    return json.dumps(s)  # a TOML basic string uses the same escapes


def ollama_has(model: str = "nomic-embed-text", url: str = "http://127.0.0.1:11434") -> bool:
    try:
        with urllib.request.urlopen(url + "/api/tags", timeout=2) as resp:
            names = [m.get("name", "") for m in json.load(resp).get("models", [])]
    except (OSError, ValueError):
        return False
    return any(n == model or n.startswith(model + ":") for n in names)


# ---------------------------------------------------------------------- home
def setup_home(ch: Changes, home: Path | None = None, *, embeddings: str = "auto") -> Path:
    home = home or zettel_home()
    if not home.exists():
        ch.do(f"create {home} (mode 0700)", lambda: home.mkdir(mode=0o700, parents=True))
    key = home / "key"
    if not key.exists():
        def _key():
            home.mkdir(mode=0o700, parents=True, exist_ok=True)
            key.write_text(secrets.token_bytes(32).hex() + "\n")
            key.chmod(0o600)
        ch.do(f"create the store's encryption key {key} (mode 0600)", _key)
    cfg = home / "config.toml"
    if not cfg.exists():
        use_ollama = embeddings == "ollama" or (embeddings == "auto" and ollama_has())
        text = "# zettel agent memory settings\n[embeddings]\n"
        if use_ollama:
            text += ('provider = "ollama"  # local, falls back to keywords when ollama is down\n'
                     'model = "nomic-embed-text"\n')
        else:
            text += 'provider = "tfidf"  # keywords only; "ollama" for local embeddings\n'
        ch.write(cfg, text, f"write {cfg} (embeddings: {'ollama' if use_ollama else 'tfidf'})")
    return home


def copy_skills(ch: Changes, dest: Path) -> None:
    for skill in sorted(p for p in SKILLS.iterdir() if (p / "SKILL.md").exists()):
        target = dest / skill.name
        ch.do(f"install skill {target}",
              lambda s=skill, t=target: (shutil.rmtree(t, ignore_errors=True), shutil.copytree(s, t)))


def remove_skills(ch: Changes, dest: Path) -> None:
    for skill in sorted(p for p in SKILLS.iterdir() if (p / "SKILL.md").exists()):
        target = dest / skill.name
        if target.exists():
            ch.do(f"remove skill {target}", lambda t=target: shutil.rmtree(t))


# ---------------------------------------------------------------------- Claude Code
def _is_ours(group: dict) -> bool:
    return any("hook claude" in str(h.get("command", "")) and "zettel" in str(h.get("command", ""))
               for h in group.get("hooks", []))


def _claude(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["claude", *args], capture_output=True, text=True, timeout=60)


def install_claude(ch: Changes, home: Path, settings: Path | None = None,
                   skills: Path | None = None) -> None:
    cmd = command()
    claude_dir = Path.home() / ".claude"
    settings = settings or claude_dir / "settings.json"
    skills = skills or claude_dir / "skills"
    if shutil.which("claude"):
        if _claude("mcp", "get", "zettel").returncode == 0:
            ch.do("replace the existing user-scope MCP server 'zettel'",
                  lambda: _claude("mcp", "remove", "--scope", "user", "zettel"))
        add = ["mcp", "add", "--env", "ZETTEL_AGENT=claude-code", "--env", f"ZETTEL_HOME={home}",
               "--transport", "stdio", "--scope", "user", "zettel", "--", *cmd, "mcp"]

        def _add():
            r = _claude(*add)
            if r.returncode != 0:
                raise RuntimeError(f"claude mcp add failed: {r.stderr.strip() or r.stdout.strip()}")
        ch.do("claude " + shlex.join(add), _add)
    else:
        ch.log.append("claude is not on PATH: MCP server not registered (hooks and skills still are)")

    data = json.loads(settings.read_text()) if settings.exists() else {}
    hooks = data.setdefault("hooks", {})
    for event, matcher, timeout in CLAUDE_HOOKS:
        groups = [g for g in hooks.get(event, []) if not _is_ours(g)]
        entry: dict = {"hooks": [{
            "type": "command",
            "command": shlex.join([*cmd, "hook", "claude", event]),
            "timeout": timeout,
        }]}
        if matcher:
            entry = {"matcher": matcher, **entry}
        hooks[event] = groups + [entry]
    ch.write(settings, json.dumps(data, indent=2) + "\n",
             f"add zettel hooks ({', '.join(e for e, _m, _t in CLAUDE_HOOKS)}) to {settings}")
    copy_skills(ch, skills)


def uninstall_claude(ch: Changes, settings: Path | None = None, skills: Path | None = None) -> None:
    claude_dir = Path.home() / ".claude"
    settings = settings or claude_dir / "settings.json"
    if shutil.which("claude") and _claude("mcp", "get", "zettel").returncode == 0:
        ch.do("claude mcp remove --scope user zettel",
              lambda: _claude("mcp", "remove", "--scope", "user", "zettel"))
    if settings.exists():
        data = json.loads(settings.read_text())
        hooks = data.get("hooks", {})
        changed = False
        for event in list(hooks):
            kept = [g for g in hooks[event] if not _is_ours(g)]
            if len(kept) != len(hooks[event]):
                changed = True
                if kept:
                    hooks[event] = kept
                else:
                    del hooks[event]
        if not hooks and "hooks" in data:
            del data["hooks"]
        if changed:
            ch.write(settings, json.dumps(data, indent=2) + "\n", f"remove zettel hooks from {settings}")
    remove_skills(ch, skills or claude_dir / "skills")


# ---------------------------------------------------------------------- Vibe
def install_vibe(ch: Changes, home: Path, vibe_home: Path | None = None) -> None:
    cmd = command()
    vh = vibe_home or Path.home() / ".vibe"
    config = vh / "config.toml"
    text = _strip_block(config.read_text()) if config.exists() else ""
    if any(s.get("name") == "zettel" for s in tomllib.loads(text).get("mcp_servers", [])):
        raise RuntimeError(f"{config} already has an mcp server named 'zettel' not added by zettel install")
    block = "\n".join([
        BEGIN,
        "[[mcp_servers]]",
        'name = "zettel"',
        'transport = "stdio"',
        f"command = {_toml_str(cmd[0])}",
        "args = [" + ", ".join(_toml_str(a) for a in [*cmd[1:], "mcp"]) + "]",
        "startup_timeout_sec = 60",
        "tool_timeout_sec = 120",
        "[mcp_servers.env]",
        'ZETTEL_AGENT = "mistral-vibe"',
        f"ZETTEL_HOME = {_toml_str(str(home))}",
        END,
    ]) + "\n"
    new = (text.rstrip("\n") + "\n\n" if text.strip() else "") + block
    tomllib.loads(new)  # never write a config Vibe cannot read
    ch.write(config, new, f"add the zettel MCP server to {config}")

    hooks_file = vh / "hooks.toml"
    htext = _strip_block(hooks_file.read_text()) if hooks_file.exists() else ""
    lines = [BEGIN]
    for name, event, timeout in VIBE_HOOKS:
        lines += [
            "[[hooks]]",
            f"name = {_toml_str(name)}",
            f"type = {_toml_str(event)}",
            f"command = {_toml_str(shlex.join([*cmd, 'hook', 'vibe', event]))}",
            f"timeout = {timeout}",
            "",
        ]
    lines[-1] = END
    hnew = (htext.rstrip("\n") + "\n\n" if htext.strip() else "") + "\n".join(lines) + "\n"
    tomllib.loads(hnew)
    ch.write(hooks_file, hnew, f"add zettel hooks (session_start, session_end) to {hooks_file}")
    copy_skills(ch, vh / "skills")


def uninstall_vibe(ch: Changes, vibe_home: Path | None = None) -> None:
    vh = vibe_home or Path.home() / ".vibe"
    for f in (vh / "config.toml", vh / "hooks.toml"):
        if f.exists() and BEGIN in f.read_text():
            ch.write(f, _strip_block(f.read_text()), f"remove the zettel entries from {f}")
    remove_skills(ch, vh / "skills")


def run(target: str, *, uninstall: bool = False, dry_run: bool = False,
        embeddings: str = "auto") -> list[str]:
    ch = Changes(dry_run)
    agents = ("claude", "vibe") if target == "all" else (target,)
    if uninstall:
        if "claude" in agents:
            uninstall_claude(ch)
        if "vibe" in agents:
            uninstall_vibe(ch)
        return ch.log
    home = setup_home(ch, embeddings=embeddings)
    if "claude" in agents:
        install_claude(ch, home)
    if "vibe" in agents:
        install_vibe(ch, home)
    return ch.log
