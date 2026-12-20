"""System, settings, permissions, display, reload, help, and exit slash commands."""

from __future__ import annotations

import asyncio
import os
import subprocess

from ...core.prefs import PREF_DEFAULTS, reset_prefs
from ...core.reloader import ReloadRequested, write_reload_snapshot
from ...core.sudo_manager import SudoManager
from .. import say
from ..ui import UI
from . import _EXIT, _NO_SAVE, command, help_groups


def _cli():
    from .. import cli
    return cli


@command("/skip-permissions", "/dangerously-skip-permissions", group="Settings", help="Toggle auto-approving every tool call")
async def _cmd_skip_permissions(session, arg, ctx):
    new_val = not session.dangerously_skip_permissions
    session.use_laya_adaptive_permissions = False
    session.set_dangerously_skip_permissions(new_val)
    say.ok(f"Dangerously skip permissions: {'ENABLED' if new_val else 'DISABLED'}")


@command("/permissions", group="Settings", help="Permission mode: auto (Laya), strict, or yolo")
async def _cmd_permissions(session, arg, ctx):
    c = _cli()
    parts = arg.split() if arg else []
    mode = parts[0].lower() if parts else "auto"
    if mode in ("auto", "laya", "dynamic", "smart"):
        session.permission_mode = "auto"
        session.set_dangerously_skip_permissions(False)
        session.use_laya_adaptive_permissions = True
        session.save_preferences()
        await session.reset_local_agent()
        thresh = getattr(session.laya, "safety_threshold", 0.90) if hasattr(session, "laya") else 0.90
        if c.RICH_AVAILABLE and c.console:
            c.console.print(
                f"[green]🛡️ Permission mode set to 'auto' "
                f"(Laya /noul threshold: P(Safe) >= {thresh:.2f})[/green]"
            )
        else:
            say.ok(f"🛡️ Permission mode set to 'auto' (Laya /noul threshold: P(Safe) >= {thresh:.2f})")
    elif mode in ("on", "skip", "true", "1", "yolo"):
        session.permission_mode = "yolo"
        session.use_laya_adaptive_permissions = False
        session.set_dangerously_skip_permissions(True)
        session.save_preferences()
        thresh = getattr(session.laya, "safety_threshold", 0.90) if hasattr(session, "laya") else 0.90
        if c.RICH_AVAILABLE and c.console:
            c.console.print(
                f"[yellow]🛡️ Permission mode set to 'yolo' "
                f"(Laya /noul threshold: P(Safe) >= {thresh:.2f})[/yellow]"
            )
        else:
            say.ok("Dangerously skip permissions: ENABLED")
    elif mode in ("off", "safe", "prompt", "false", "0", "strict"):
        session.permission_mode = "strict"
        session.use_laya_adaptive_permissions = False
        session.set_dangerously_skip_permissions(False)
        session.save_preferences()
        thresh = getattr(session.laya, "safety_threshold", 0.90) if hasattr(session, "laya") else 0.90
        if c.RICH_AVAILABLE and c.console:
            c.console.print(
                f"[green]🛡️ Permission mode set to 'strict' "
                f"(Laya /noul threshold: P(Safe) >= {thresh:.2f})[/green]"
            )
        else:
            say.ok("Permissions: SAFE MODE")
    else:
        say.warn("Usage: /permissions auto | strict | yolo")


@command("/sudo", group="Settings", help="Authenticate for root, check status, clear, or run a sudo command")
async def _cmd_sudo(session, arg, ctx):
    arg_strip = arg.strip()
    if not arg_strip:
        if SudoManager.is_authenticated():
            rem = int(SudoManager.time_remaining() // 60)
            say.ok(f"Sudo access is ACTIVE (~{rem}m remaining in session cache).")
            say.dim("Tip: '/sudo clear' revokes it, '/sudo <command>' runs a command with root privileges.")
        else:
            SudoManager.prompt_password_entry()
    elif arg_strip in ("status", "check"):
        if SudoManager.is_authenticated():
            rem = int(SudoManager.time_remaining() // 60)
            say.card("Sudo status", [
                ("State", f"{UI.GREEN_BOLD}ACTIVE{UI.RST} (~{rem} minutes remaining)"),
                ("User", os.environ.get("USER", "root")),
                ("Timeout", "15 min"),
                ("Askpass", "Active"),
            ])
        else:
            say.warn("Sudo status: INACTIVE (no cached credentials). Type '/sudo' to authenticate.")
    elif arg_strip in ("clear", "lock", "reset", "revoke"):
        SudoManager.clear_credentials()
        say.ok("Sudo credentials cleared. Root access revoked.")
    else:
        subcmd = arg_strip
        if not subcmd.startswith("sudo "):
            subcmd = f"sudo {subcmd}"
        say.dim(f"⚡ Executing: {subcmd}")
        if not SudoManager.is_authenticated():
            if not SudoManager.prompt_password_entry(reason=subcmd):
                say.warn("Execution aborted: sudo authentication required.")
                return _NO_SAVE
        try:
            proc = await asyncio.to_thread(subprocess.run, subcmd, shell=True, env=os.environ)
            if proc.returncode == 0:
                say.ok("Command completed cleanly (exit code 0).")
            else:
                say.err(f"Command exited with code {proc.returncode}.")
        except Exception as ex:
            say.err(f"Execution failed: {ex}")


@command("/theme", group="Settings", help="Show or switch the color theme (dark, light, mono)")
async def _cmd_theme(session, arg, ctx):
    name = arg.strip().lower()
    if not name:
        say.table("Themes", ["Theme", "Active"], [[t, "yes" if t == UI.theme_name else ""] for t in UI.THEMES])
        say.dim("Use /theme <name> to switch.")
    elif session.set_theme(name):
        say.ok(f"Theme set to {name}.")
    else:
        say.warn(f"Unknown theme '{name}'. Choose: {', '.join(UI.THEMES)}.")


@command("/markdown", "/md", group="Settings", help="Toggle Markdown rendering of answers")
async def _cmd_markdown(session, arg, ctx):
    arg_low = arg.lower()
    if arg_low in ("on", "enable", "true", "1"):
        session.render_markdown = True
    elif arg_low in ("off", "disable", "false", "0"):
        session.render_markdown = False
    else:
        session.render_markdown = not session.render_markdown
    say.ok(f"Markdown rendering of responses: {'ENABLED' if session.render_markdown else 'DISABLED (raw streaming)'}")


@command("/multiline", "/multi", group="Settings", help="Toggle multi-line input (Enter on an empty line submits)")
async def _cmd_multiline(session, arg, ctx):
    arg_low = arg.lower()
    if arg_low in ("off", "disable", "false", "0", "single"):
        session.multiline_input = False
        say.ok("Multi-line input DISABLED (single Enter submits).")
    elif arg_low in ("on", "enable", "true", "1"):
        session.multiline_input = True
        say.ok("Multi-line input ENABLED (Enter on empty line to submit).")
    else:
        session.multiline_input = not session.multiline_input
        st = "ENABLED (Enter on empty line to submit)" if session.multiline_input else "DISABLED (single Enter submits)"
        say.ok(f"Multi-line input mode: {st}")


@command("/singleline", "/single", group="Settings", help="Single Enter submits")
async def _cmd_singleline(session, arg, ctx):
    session.multiline_input = False
    say.ok("Single-line input mode ENABLED (single Enter submits).")


@command("/format", group="Settings", help="Output format: json or text")
async def _cmd_format(session, arg, ctx):
    c = _cli()
    arg_low = arg.lower()
    if arg_low in ("json", "js"):
        session.json_output = True
        c._sync_say(session)
        say.ok("Structured JSON output mode: ENABLED")
    elif arg_low in ("text", "stream", "plain"):
        session.json_output = False
        c._sync_say(session)
        say.ok("Standard text stream output mode: ENABLED")
    else:
        say.warn("Usage: /format json | text")


@command("/prefs", "/preferences", group="Settings", help="Show saved preferences, or '/prefs reset'")
async def _cmd_prefs(session, arg, ctx):
    c = _cli()
    words = arg.lower().split()
    if words and words[0] == "reset":
        if not await c._confirm("Reset preferences", [("Resets", "all saved preferences to defaults")],
                                prompt="Reset to defaults?", assume_yes=("-y" in words or "yes" in words)):
            say.warn("Reset cancelled.")
            return
        c.reset_prefs()
        session.apply_preferences(PREF_DEFAULTS)
        await session.reset_local_agent()
        say.ok("Preferences reset to defaults.")
    else:
        say.card("Saved preferences (~/.kontexta-cli/config.json)", [(k, f"{UI.CYAN}{v}{UI.RST}") for k, v in session.preferences().items()])
        say.dim("Settings save automatically after each command. /prefs reset restores defaults.")


@command("/metrics", group="Debug", help="Toggle the per-turn generation metrics line")
async def _cmd_metrics(session, arg, ctx):
    arg_low = arg.lower()
    if arg_low in ("off", "disable", "false", "0"):
        session.show_metrics = False
        say.ok("Generation metrics display DISABLED.")
    elif arg_low in ("on", "enable", "true", "1"):
        session.show_metrics = True
        say.ok("Generation metrics display ENABLED.")
    else:
        session.show_metrics = not session.show_metrics
        say.ok(f"Generation metrics: {'ENABLED' if session.show_metrics else 'DISABLED'}")


@command("/steps", "/maxsteps", "/max-steps", group="Debug", help="Cap tool steps per turn (<n>, or off)")
async def _cmd_steps(session, arg, ctx):
    arg_low = arg.lower()
    if arg_low in ("off", "disable", "unlimited", "none", "0"):
        session.max_tool_steps_per_turn = 0
        say.ok("Tool step limit DISABLED (unlimited steps per turn; consecutive loop guard remains active).")
    elif arg.isdigit() and int(arg) > 0:
        session.max_tool_steps_per_turn = int(arg)
        say.ok(f"Tool execution step limit set to {session.max_tool_steps_per_turn} steps per turn.")
    else:
        limit_str = f"{session.max_tool_steps_per_turn} steps" if session.max_tool_steps_per_turn > 0 else "UNLIMITED (disabled)"
        say.card("Tool step limit and anti-loop guard", [
            ("Max steps / turn", limit_str),
            ("Loop detection", f"{UI.GREEN_BOLD}ACTIVE{UI.RST} (blocks identical consecutive tool calls)"),
        ])
        say.dim("Commands: /steps off (unlimited) | /steps <number>")


@command("/verbose", "/v", group="Debug", help="Toggle full tool arguments and outputs")
async def _cmd_verbose(session, arg, ctx):
    c = _cli()
    arg_low = arg.lower()
    if arg_low in ("off", "disable", "false", "0"):
        session.verbose = False
    elif arg_low in ("on", "enable", "true", "1"):
        session.verbose = True
    else:
        session.verbose = not session.verbose
    c._sync_say(session)
    say.ok("Verbose mode ENABLED (full tool inputs, outputs and step traces)." if session.verbose else "Verbose mode DISABLED (concise tool status).")


@command("/json", group="Debug", help="Toggle structured JSON output")
async def _cmd_json(session, arg, ctx):
    session.json_output = not session.json_output
    _cli()._sync_say(session)
    say.ok(f"Structured JSON output mode: {'ENABLED' if session.json_output else 'DISABLED'}")


@command("/status", group="Session", help="Full status: endpoints, permissions, context, integrations")
async def _cmd_status(session, arg, ctx):
    session.print_status()


@command("/reload", "/restart", group="Session", help="Restart the agent in place, keeping this session")
async def _cmd_reload(session, arg, ctx):
    say.dim("↻ Snapshotting session to /dev/shm and hot-reloading...")
    session.save_preferences()
    snap = session.export_reload_snapshot()
    shm_path = write_reload_snapshot(snap)
    await session.graceful_shutdown_for_reload()
    raise ReloadRequested(shm_path)


@command("/help", group="Session", help="Show this list, or '/help <group>' for one group")
async def _cmd_help(session, arg, ctx):
    wanted = arg.strip().lower()
    groups = help_groups()
    shown = {g: rows for g, rows in groups.items() if not wanted or g.lower() == wanted}
    if not shown:
        say.warn(f"Unknown group '{arg}'. Groups: {', '.join(groups)}.")
        return
    for group_name, rows in shown.items():
        say.group(group_name)
        say.table("", ["Command", "What it does"], [[name, text] for name, text in rows])
    say.dim("!<cmd> runs a shell command | @model <prompt> targets one turn | Esc stops generation | Ctrl+C twice exits")


@command("/exit", "/quit", group="Session", help="Leave the session")
async def _cmd_exit(session, arg, ctx):
    say.dim("Exiting session.")
    return _EXIT
