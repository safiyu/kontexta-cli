"""Slash command registry and modular domain command loaders."""

from __future__ import annotations

COMMANDS: dict = {}
COMMAND_META: list = []
SLASH_COMMANDS: list = []

GROUP_ORDER = ("Session", "Models", "Agents", "Git", "Debug", "Settings")
_COMPLETION_ONLY = ["/paste"]
_EXTRA_HELP = [(("/paste",), "Session", "Paste a multi-line block (end with EOF, . or END)")]
_EXIT = "exit"
_NO_SAVE = "no_save"

COMMAND_USAGES = {
    "/auto": "/auto",
    "/9000": "/9000",
    "/rocm": "/rocm",
    "/amd": "/amd",
    "/9001": "/9001",
    "/9002": "/9002",
    "/cuda": "/cuda",
    "/nvidia": "/nvidia",
    "/cloud": "/cloud [<model-id>]",
    "/gemini": "/gemini [<model-id>]",
    "/oauth": "/oauth [<model-id>]",
    "/thinking": "/thinking [low|medium|high|xhigh|off]",
    "/think": "/think [low|medium|high|xhigh|off]",
    "/model": "/model [<id|port>]",
    "/switch": "/switch [<id|port>]",
    "/shift": "/shift [<id|port>]",
    "/use": "/use [<id|port>]",
    "/models": "/models",
    "/mode": "/mode <num|id>",
    "/laya": "/laya",
    "/autoshift": "/autoshift [on|off]",
    "/auto-shift": "/auto-shift [on|off]",
    "/model-shift": "/model-shift [on|off]",
    "/git-shift": "/git-shift [on|off]",
    "/gitshift": "/gitshift [on|off]",
    "/skip-permissions": "/skip-permissions [on|off]",
    "/dangerously-skip-permissions": "/dangerously-skip-permissions [on|off]",
    "/permissions": "/permissions [auto|skip|safe]",
    "/sudo": "/sudo [<cmd>|clear|status]",
    "/theme": "/theme [dark|light|mono]",
    "/mcp": "/mcp [status|on|off|reload]",
    "/kontexta": "/kontexta [status|on|off|reload|register]",
    "/kxta": "/kxta [status|on|off|reload|register]",
    "/memory": "/memory [on|off]",
    "/journal": "/journal [on|off]",
    "/autocompact": "/autocompact [on|off|<turns>]",
    "/auto-compact": "/auto-compact [on|off|<turns>]",
    "/curation": "/curation [on|off]",
    "/continuous": "/continuous [on|off]",
    "/repomap": "/repomap [view|on|off|refresh|stats]",
    "/ast": "/ast [view|on|off|refresh|stats]",
    "/instructions": "/instructions [view|on|off|refresh]",
    "/rules": "/rules [view|on|off|refresh]",
    "/guidelines": "/guidelines [view|on|off|refresh]",
    "/hooks": "/hooks [view|on|off|refresh]",
    "/hook": "/hook [view|on|off|refresh]",
    "/skills": "/skills [list|on|off|refresh]",
    "/skill": "/skill [list|on|off|refresh]",
    "/attach": "/attach <path>|list|clear",
    "/attachment": "/attachment <path>|list|clear",
    "/markdown": "/markdown [on|off]",
    "/md": "/md [on|off]",
    "/multiline": "/multiline",
    "/multi": "/multi",
    "/singleline": "/singleline",
    "/single": "/single",
    "/format": "/format [text|json]",
    "/prefs": "/prefs [reset]",
    "/preferences": "/preferences [reset]",
    "/metrics": "/metrics [on|off]",
    "/steps": "/steps [<n>|off]",
    "/maxsteps": "/maxsteps [<n>|off]",
    "/max-steps": "/max-steps [<n>|off]",
    "/verbose": "/verbose [on|off]",
    "/v": "/v [on|off]",
    "/json": "/json [on|off]",
    "/stats": "/stats [reset]",
    "/coordinator": "/coordinator",
    "/status": "/status",
    "/history": "/history",
    "/clear": "/clear",
    "/save": "/save [<name>]",
    "/fork": "/fork [<name>]",
    "/load": "/load <name|file>",
    "/resume": "/resume [<name|id>]",
    "/sessions": "/sessions",
    "/export": "/export [<file>]",
    "/summarize": "/summarize",
    "/context": "/context",
    "/ctx": "/ctx",
    "/compact": "/compact [<turns>]",
    "/last": "/last",
    "/copy": "/copy",
    "/yank": "/yank",
    "/clipboard": "/clipboard",
    "/reload": "/reload",
    "/restart": "/restart",
    "/help": "/help [<group>]",
    "/exit": "/exit",
    "/quit": "/quit",
    "/compactor": "/compactor [status|start]",
    "/curator": "/curator [status|start]",
    "/spawn": "/spawn <prompt>",
    "/subagent": "/subagent <prompt>",
    "/task": "/task <prompt>",
    "/build": "/build [<cmd>]",
    "/test": "/test [<cmd>]",
    "/tasks": "/tasks",
    "/subagents": "/subagents",
    "/brainstorm": "/brainstorm <goal>",
    "/spec": "/spec <goal>",
    "/plan": "/plan <goal>",
    "/search": "/search <query>",
    "/web": "/web <query>",
    "/google": "/google <query>",
    "/ddg": "/ddg <query>",
    "/fetch": "/fetch <url>",
    "/browse": "/browse <url>",
    "/readurl": "/readurl <url>",
    "/hermes": "/hermes [<prompt>|tui|status]",
    "/diff": "/diff [<n>]",
    "/undo": "/undo",
    "/paste": "/paste",
}

AT_TARGET_DOCS = {
    "@rocm": "@rocm — AMD ROCm model on port 9000",
    "@9000": "@9000 — AMD ROCm model on port 9000",
    "@amd": "@amd — AMD ROCm model on port 9000",
    "@cuda": "@cuda — NVIDIA CUDA model on port 9001/9002",
    "@9001": "@9001 — NVIDIA CUDA model on port 9001",
    "@9002": "@9002 — NVIDIA CUDA model on port 9002",
    "@nvidia": "@nvidia — NVIDIA CUDA model on port 9001/9002",
    "@cloud": "@cloud — Google Cloud model via OAuth",
    "@gemini": "@gemini — Google Cloud Gemini via OAuth",
    "@oauth": "@oauth — Google Cloud OAuth target",
    "@auto": "@auto — Automatic routing with Laya",
    "@laya": "@laya — Automatic routing with Laya",
    "@local": "@local — Active local model",
}


def command(*names, group=None, help=None):
    """Registers an async slash-command handler under each name (first registration wins)."""
    def deco(fn):
        COMMAND_META.append({"names": names, "group": group or "Other", "help": help or "", "fn": fn})
        for n in names:
            COMMANDS.setdefault(n, fn)
        return fn
    return deco


def help_groups() -> dict:
    """Maps group name to (aliases, description) rows, built from the command registry."""
    groups = {g: [] for g in GROUP_ORDER}
    entries = [(m["names"], m["group"], m["help"]) for m in COMMAND_META] + _EXTRA_HELP
    for names, group, text in entries:
        groups.setdefault(group, []).append((", ".join(names), text))
    return {g: sorted(rows) for g, rows in groups.items() if rows}


def command_doc(name: str) -> str:
    """Returns formatted 'usage — description' meta for slash command completion."""
    desc = ""
    for m in COMMAND_META:
        if name in m.get("names", ()):
            desc = m.get("help", "")
            break
    if not desc:
        for names, _, text in _EXTRA_HELP:
            if name in names:
                desc = text
                break
    usage = COMMAND_USAGES.get(name, name)
    if usage and desc:
        return f"{usage} — {desc}"
    return desc or usage


def register_all() -> None:
    """Imports all command modules once so every @command handler is registered."""
    from . import routing, system, context, session, workflows  # noqa: F401
    SLASH_COMMANDS[:] = list(COMMANDS) + [c for c in _COMPLETION_ONLY if c not in COMMANDS]
