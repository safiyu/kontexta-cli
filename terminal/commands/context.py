"""Context, MCP, RepoMap, instructions, hooks, skills, and attachment slash commands."""

from __future__ import annotations

import os

from google.antigravity.types import McpStdioServer

from ...config import MCP_CONFIG_PATH
from ...context.mcp_loader import load_mcp_servers
from ...core.attachments import resolve_media_path
from .. import say
from ..ui import UI
from . import command


def _cli():
    from .. import cli
    return cli


@command("/mcp", group="Settings", help="MCP servers: status, on, off, reload")
async def _cmd_mcp(session, arg, ctx):
    arg_low = arg.lower()
    if arg_low in ("off", "disable"):
        session._mcp_servers = []
        session.enable_mcp = False
        await session.reset_local_agent()
        say.ok("MCP disabled.")
    elif arg_low in ("on", "enable", "reload"):
        session._mcp_servers = load_mcp_servers()
        session.enable_mcp = True
        await session.reset_local_agent()
        names = ", ".join(s.name for s in session._mcp_servers) or "none"
        say.ok(f"MCP reloaded: {len(session._mcp_servers)} server(s): {names}")
    else:
        rows = [("Enabled", f"{UI.GREEN_BOLD}YES{UI.RST}" if session.enable_mcp else f"{UI.RED_BOLD}NO{UI.RST}"), ("Config", MCP_CONFIG_PATH)]
        for s in session._mcp_servers:
            kind = "stdio" if isinstance(s, McpStdioServer) else "http"
            target = s.command if isinstance(s, McpStdioServer) else s.url
            rows.append((f"[{kind}] {s.name}", target))
        if not session._mcp_servers:
            rows.append(("Servers", "(none loaded)"))
        say.card("MCP server status", rows)
        say.dim("Commands: /mcp on | /mcp off | /mcp reload")


@command("/kontexta", "/kxta", group="Settings", help="Kontexta integration: status, on, off, reload, register")
async def _cmd_kontexta(session, arg, ctx):
    from ...context.kontexta import KontextaManager
    arg_low = (arg or "").strip().lower()
    if arg_low in ("off", "disable"):
        session.enable_kontexta = False
        session._mcp_servers = [s for s in session._mcp_servers if s.name not in ("kontexta", "kxta")]
        await session.reset_local_agent()
        session.save_preferences()
        say.ok("Inbuilt Kontexta MCP server DISABLED.")
    elif arg_low in ("on", "enable"):
        session.enable_kontexta = True
        session._mcp_servers = load_mcp_servers(enable_kontexta=True)
        await session.reset_local_agent()
        session.save_preferences()
        say.ok("Inbuilt Kontexta MCP server ENABLED.")
    elif arg_low in ("sync", "reload", "refresh"):
        session._mcp_servers = load_mcp_servers(enable_kontexta=session.enable_kontexta)
        await session.reset_local_agent()
        say.ok("Kontexta MCP integration reloaded.")
    elif arg_low.startswith("register") or arg_low.startswith("add"):
        parts = arg.split(maxsplit=1)
        p_name = parts[1].strip() if len(parts) > 1 else None
        if KontextaManager.register_project(".", name=p_name):
            say.ok(f"Project '{os.path.basename(os.path.abspath('.'))}' registered in Kontexta database!")
        else:
            say.err("Failed to register project in Kontexta (database locked or unreadable).")
    else:
        stat = KontextaManager.get_status(".")
        st_col = UI.GREEN_BOLD if stat["available"] else UI.RED_BOLD
        st_text = "READY / ACTIVE" if stat["available"] else "NOT FOUND / OFFLINE"
        active_proj = stat.get("active_project")
        proj_str = f"{active_proj['name']} [{active_proj['slug']}]" if active_proj else f"{UI.GRAY}(unmapped; type /kontexta register){UI.RST}"
        say.card("Kontexta MCP integration", [
            ("Status", f"{st_col}{st_text}{UI.RST} (enabled: {'YES' if session.enable_kontexta else 'NO'})"),
            ("Entrypoint", str(stat['mcp_entrypoint'])),
            ("Data dir", str(stat['data_dir'])),
            ("Database", f"{stat['db_path']} ({stat['db_size_kb']} KB)"),
            ("Knowledge", f"{stat['files_count']} indexed file(s), {stat['tags_count']} tag(s)"),
            ("Active repo", proj_str),
            ("Projects", f"{stat['projects_count']} registered"),
        ])
        say.dim("Commands: /kontexta on | off | reload | register [name]")


@command("/memory", "/journal", group="Settings", help="Journal brainstorm results and commits to Kontexta (on|off)")
async def _cmd_memory(session, arg, ctx):
    c = _cli()
    parts = arg.split()
    if len(parts) > 0 and parts[0].lower() in ("on", "off"):
        session.memory_sync_enabled = (parts[0].lower() == "on")
        session.kontexta_sync = session.memory_sync_enabled
    state = "enabled" if getattr(session, "memory_sync_enabled", getattr(session, "kontexta_sync", True)) else "disabled"
    if c.console and c.RICH_AVAILABLE:
        c.console.print(f"[cyan]📓 Kontexta brainstorm/commit journal sync: {state}[/cyan]")
    else:
        say.plain(f"Kontexta brainstorm/commit journal sync: {state}")
    return True


@command("/autocompact", "/auto-compact", group="Settings", help="Auto-compact threshold in turns (on, off, <turns>)")
async def _cmd_autocompact(session, arg, ctx):
    arg_low = arg.lower()
    if arg_low in ("off", "disable", "false", "0"):
        session.autocompact_threshold = 0
        say.ok("Auto-compact DISABLED.")
    elif arg_low in ("on", "enable", "true"):
        session.autocompact_threshold = 20
        say.ok("Auto-compact ENABLED (threshold: 20 turns).")
    elif arg.isdigit():
        session.autocompact_threshold = int(arg)
        say.ok(f"Auto-compact threshold set to {session.autocompact_threshold} turns.")
    else:
        st = f"ENABLED ({session.autocompact_threshold} turns)" if session.autocompact_threshold > 0 else "DISABLED"
        say.card("Auto-compact configuration", [
            ("Status", st),
            ("History", f"{len(session.history)} entries recorded"),
            ("Preserved", f"Keeps {session.max_recent_turns} recent turns verbatim"),
        ])
        say.dim("Commands: /autocompact on | off | <turns>")


@command("/curation", "/continuous", group="Settings", help="Background context curation on the CUDA model (on|off)")
async def _cmd_curation(session, arg, ctx):
    arg_low = arg.lower()
    if arg_low in ("off", "disable", "false", "0"):
        session.continuous_curation = False
        say.ok("Continuous background context curation DISABLED.")
    elif arg_low in ("on", "enable", "true", "1"):
        session.continuous_curation = True
        say.ok("Continuous background context curation ENABLED (auto-distills older turns on RTX 4060).")
    else:
        st = f"{UI.GREEN}ENABLED{UI.RST}" if session.continuous_curation else f"{UI.GRAY}DISABLED{UI.RST}"
        say.card("Continuous curation", [
            ("Status", st),
            ("Engine", "CUDA:9002 (NVIDIA RTX 4060, Granite 8B)"),
            ("Window", f"Preserves last {session.max_recent_turns} turns verbatim"),
            ("Trigger", "Runs in the background after every turn"),
        ])
        say.dim("Commands: /curation on | off")


@command("/repomap", "/ast", group="Settings", help="Repo symbol map: view, on, off, refresh, stats")
async def _cmd_repomap(session, arg, ctx):
    c = _cli()
    parts = arg.split(maxsplit=1)
    sub = parts[0].lower().strip() if parts else ""

    if sub in ("on", "enable", "true"):
        if hasattr(session, "repomap"):
            session.repomap.enabled = True
        session.auto_repomap = True
        await session.reset_local_agent()
        say.ok("✓ Automatic RepoMap injection enabled.")
    elif sub in ("off", "disable", "false"):
        if hasattr(session, "repomap"):
            session.repomap.enabled = False
        session.auto_repomap = False
        await session.reset_local_agent()
        say.warn("○ Automatic RepoMap injection disabled.")
    elif sub in ("refresh", "reload", "sync"):
        if hasattr(session, "repomap"):
            session.repomap.invalidate_and_refresh()
            scan_ms = session.repomap._last_scan_ms
        else:
            session.refresh_repomap(".")
            scan_ms = 0.0
        await session.reset_local_agent()
        say.ok(f"✓ RepoMap cache rebuilt in {scan_ms:.2f}ms.")
    elif sub == "stats":
        from ...context.repomap import RepoMap
        st = session.repomap.cache_stats() if hasattr(session, "repomap") and hasattr(session.repomap, "cache_stats") else RepoMap.cache_stats()
        repomap_enabled = getattr(session.repomap, "enabled", True) if hasattr(session, "repomap") else session.auto_repomap
        say.card("RepoMap Cache (<1.5ms Two-Tier)", [
            ("Status", f"{UI.GREEN}ENABLED{UI.RST}" if repomap_enabled else f"{UI.GRAY}DISABLED{UI.RST}"),
            ("Root", str(st.get("root", session._repo_root or os.getcwd()))),
            ("Cached Files", f"{st.get('file_count', 0)} files ({st.get('char_count', 0)} chars)"),
            ("Scan Time", f"{st.get('last_scan_ms', 0.0):.2f}ms"),
            ("Engine", "Tree-Sitter + SQLite WAL + RAM"),
        ])
    else:
        subpath = arg.strip() if arg.strip() else None
        if hasattr(session, "repomap") and hasattr(session.repomap, "build_rich_tree"):
            tree = session.repomap.build_rich_tree(subpath=subpath)
            if c.RICH_AVAILABLE and c.console and tree:
                c.console.print(tree)
            else:
                say.dim(session.repomap.get_cached_outline(subpath=subpath))
        else:
            session.print_repomap(arg or ".")
        repomap_enabled = getattr(session.repomap, "enabled", True) if hasattr(session, "repomap") else session.auto_repomap
        st_tag = "Active (auto-injected)" if repomap_enabled else "Disabled"
        say.dim(f"Auto-injection: {st_tag} | Commands: /repomap [path|on|off|refresh|stats]")


@command("/instructions", "/rules", "/guidelines", group="Settings", help="Project rule files: view, on, off, refresh")
async def _cmd_instructions(session, arg, ctx):
    from ...context.instructions import ProjectInstructions
    arg_low = arg.lower().strip()
    if arg_low in ("on", "enable", "true"):
        session.auto_instructions = True
        await session.reset_local_agent()
        say.ok("Automatic project instructions injection (GEMINI.md / antigravity.md) ENABLED.")
    elif arg_low in ("off", "disable", "false"):
        session.auto_instructions = False
        await session.reset_local_agent()
        say.ok("Automatic project instructions injection DISABLED.")
    elif arg_low in ("refresh", "reload"):
        content, loaded = ProjectInstructions.load_instructions(".", force_refresh=True)
        await session.reset_local_agent()
        say.ok(f"Project instructions refreshed. Loaded: {', '.join(loaded) if loaded else 'None'}")
    elif arg_low in ("view", "show", "cat") or not arg:
        content, loaded = ProjectInstructions.load_instructions(".", force_refresh=False)
        if loaded:
            say.group(f"Project instructions ({', '.join(loaded)})")
            say.plain(content)
        else:
            say.warn("No instruction files found (looking for GEMINI.md, antigravity.md, AGENTS.md, etc.)")
    else:
        say.dim("Usage: /instructions [on|off|refresh|view]")


@command("/hooks", "/hook", group="Settings", help="Lifecycle hooks: view, on, off, refresh")
async def _cmd_hooks(session, arg, ctx):
    from ...context.hooks_loader import ExternalHooksManager
    arg_low = arg.lower().strip()
    if arg_low in ("on", "enable", "true"):
        session.enable_hooks = True
        await session.reset_local_agent()
        say.ok("External lifecycle hooks (hooks.json) ENABLED.")
    elif arg_low in ("off", "disable", "false"):
        session.enable_hooks = False
        await session.reset_local_agent()
        say.ok("External lifecycle hooks (hooks.json) DISABLED.")
    elif arg_low in ("refresh", "reload"):
        entries, sources = ExternalHooksManager.load_hook_configs(".", force_refresh=True)
        await session.reset_local_agent()
        say.ok(f"Lifecycle hooks reloaded. Found {len(entries)} active hook(s) from {len(sources)} file(s).")
    elif arg_low in ("view", "list", "status") or not arg:
        entries, sources = ExternalHooksManager.load_hook_configs(".", force_refresh=False)
        state = "ENABLED" if session.enable_hooks else "DISABLED"
        if sources:
            rows = [("Source", sf) for sf in sources]
            for entry in entries:
                events = [ev for ev in ["PreToolUse", "PostToolUse", "PreTurn", "PostTurn", "PreInvocation", "PostInvocation", "Stop"] if entry["spec"].get(ev)]
                rows.append((entry["name"], ", ".join(events)))
        else:
            rows = [("Hooks", "No hooks.json found in .agents/hooks.json or ~/.gemini/config/hooks.json")]
        say.card(f"Lifecycle hooks ({state})", rows)
        say.dim("Commands: /hooks on | off | refresh | view")
    else:
        say.dim("Usage: /hooks [on|off|refresh|view]")


@command("/skills", "/skill", group="Settings", help="SKILL.md playbooks: list, on, off, refresh")
async def _cmd_skills(session, arg, ctx):
    from ...context.skills import SkillsManager
    arg_low = (arg or "").strip().lower()
    if arg_low in ("on", "enable", "true"):
        session.enable_skills = True
        session.save_preferences()
        await session.reset_local_agent()
        say.ok("SKILL.md skills injection ENABLED.")
    elif arg_low in ("off", "disable", "false"):
        session.enable_skills = False
        session.save_preferences()
        await session.reset_local_agent()
        say.ok("SKILL.md skills injection DISABLED.")
    elif arg_low in ("refresh", "reload"):
        SkillsManager.invalidate_cache()
        found = SkillsManager.discover(".", force=True)
        await session.reset_local_agent()
        say.ok(f"Skills refreshed: {len(found)} skill(s) discovered.")
    elif arg_low in ("list", "view", "status") or not arg_low:
        found = SkillsManager.discover(".")
        state = "ENABLED" if getattr(session, "enable_skills", True) else "DISABLED"
        if not found:
            say.dim("No SKILL.md skills found in .agents/skills/, .gemini/skills/, or ~/.gemini/skills/.")
            return
        rows = [[s.name, s.source, s.description[:60] or "-", s.skill_dir] for s in found]
        say.table(f"Skills ({state}, {len(found)})", ["Name", "Scope", "Description", "Path"], rows)
        say.dim("Commands: /skills list | on | off | refresh")
    else:
        say.dim("Usage: /skills [list|on|off|refresh]")


@command("/attach", "/attachment", group="Session", help="Queue media file(s) for the next turn (path, list, clear)")
async def _cmd_attach(session, arg, ctx):
    raw = (arg or "").strip()
    if not hasattr(session, "pending_attachments"):
        session.pending_attachments = []
    low = raw.lower()
    if low in ("list", "ls"):
        if not session.pending_attachments:
            say.dim("(no pending attachments)")
        else:
            for i, p in enumerate(session.pending_attachments, 1):
                say.plain(f"  {i}. {p}")
        return
    if not raw:
        if not session.pending_attachments:
            say.dim("Usage: /attach <path> | list | clear  (or inline @image.png in your prompt)")
        else:
            say.group(f"Pending attachments ({len(session.pending_attachments)})")
            for i, p in enumerate(session.pending_attachments, 1):
                say.plain(f"  {i}. {p}")
        return
    if low in ("clear", "reset", "none"):
        session.pending_attachments.clear()
        say.ok("Pending attachments cleared.")
        return
    resolved = resolve_media_path(raw.strip().strip('"').strip("'"), cwd=os.getcwd())
    if not resolved:
        say.warn(f"Unsupported or missing media file: {raw}")
        return
    if resolved not in session.pending_attachments:
        session.pending_attachments.append(resolved)
    say.ok(f"Attached for next turn: {resolved}")


@command("/summarize", group="Session", help="Summarize the conversation so far")
async def _cmd_summarize(session, arg, ctx):
    if not session.history:
        say.warn("No conversation history to summarize.")
    else:
        say.group("Conversation context summary")
        say.plain(session.summarize_history_sync(session.history).strip())


@command("/context", "/ctx", group="Session", help="Show context window usage per target")
async def _cmd_context(session, arg, ctx):
    if hasattr(session, "get_context_telemetry"):
        from ..ui import render_context_telemetry
        telemetry = await session.get_context_telemetry()
        render_context_telemetry(telemetry)
        return True
    session.print_context_summary()
    return True


@command("/compact", group="Session", help="Compact older history now (/compact <turns> keeps that many)")
async def _cmd_compact(session, arg, ctx):
    keep = int(arg) if arg.isdigit() else None
    removed = session.compact_history(keep_recent=keep)
    if removed > 0:
        await session.reset_local_agent()
