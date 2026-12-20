"""Session history, persistence, forking, export, clipboard, diff, undo, and stats commands."""

from __future__ import annotations

import asyncio
import base64
import shutil
import subprocess
import sys

from .. import say
from ..esc_listener import EscListener
from ..ui import UI, StreamRenderer
from . import command


def _cli():
    from .. import cli
    return cli


@command("/history", group="Session", help="Show the conversation history")
async def _cmd_history(session, arg, ctx):
    if not session.history:
        say.dim("(no conversation history)")
        return
    rows = []
    for idx, t in enumerate(session.history, 1):
        target = t.get("target", "").lower()
        label = {"rocm": "ROCm:9000", "9000": "ROCm:9000", "cuda": "CUDA:9002", "9002": "CUDA:9002", "cloud": "Cloud"}.get(target, target.upper())
        role = f"{UI.WHITE}USER{UI.RST}" if t["role"] == "user" else f"{UI.GREEN}ASSISTANT{UI.RST}"
        preview = t["content"].replace("\n", " ").strip()
        if len(preview) > 120:
            preview = preview[:120] + "..."
        rows.append([str(idx), f"{UI.target_color(target)}{label}{UI.RST}", role, preview])
    say.table(f"Conversation history ({len(session.history)} entries)", ["#", "Target", "Role", "Preview"], rows)


@command("/clear", group="Session", help="Clear the conversation history (asks first)")
async def _cmd_clear(session, arg, ctx):
    c = _cli()
    if session.history:
        rows = [("Removes", f"{len(session.history)} history entries from this session")]
        if not await c._confirm("Clear conversation", rows, prompt="Clear history?", assume_yes=arg.strip().lower() in ("-y", "--yes", "yes")):
            say.warn("Clear cancelled.")
            return
    session.history.clear()
    session._cached_curated_memory = None
    await session.reset_local_agent()
    say.ok("Conversation history cleared.")


@command("/save", group="Session", help="Save the session to a file")
async def _cmd_save(session, arg, ctx):
    say.ok(f"Session saved to {session.save_session(arg or None)}")


@command("/fork", group="Session", help="Fork current history, memory, and checkpoint into a new branch")
async def _cmd_fork(session, arg, ctx):
    path = session.fork_session(arg.strip() or None)
    say.ok(f"Session forked to {path} (active branch: {getattr(session, 'active_session_name', '')})")


@command("/load", "/resume", group="Session", help="Resume an interrupted turn/brainstorm, or load a saved session")
async def _cmd_load(session, arg, ctx):
    c = _cli()
    target = arg.strip()
    if not target:
        interrupted_bs = getattr(session, "last_interrupted_brainstorm_id", None)
        interrupted_prompt = getattr(session, "last_interrupted_prompt", None)
        if isinstance(interrupted_bs, str) and interrupted_bs:
            target = interrupted_bs
            session.last_interrupted_brainstorm_id = None
        elif isinstance(interrupted_prompt, str) and interrupted_prompt:
            say.step("Resuming previous interrupted turn...")
            ctx.interrupted = False
            ctx.task = asyncio.create_task(session.resume_interrupted_turn())
            esc_listener = EscListener(
                on_escape=lambda: ctx.loop.call_soon_threadsafe(
                    lambda: ctx.task.cancel() if ctx.task and not ctx.task.done() else None
                ),
                session=session,
            )
            try:
                with esc_listener:
                    await ctx.task
            except asyncio.CancelledError:
                say.warn("[^C] Turn interrupted. Waiting for new command (or type '/resume' to continue).")
                await session.reset_local_agent()
            except Exception as e:
                if ctx.interrupted or esc_listener.interrupted or session._is_cancelled_error(e):
                    say.warn("[^C] Turn interrupted. Waiting for new command (or type '/resume' to continue).")
                else:
                    say.err(f"Error during resumed turn: {e}")
                await session.reset_local_agent()
            finally:
                ctx.task = None
                ctx.interrupted = False
            return
        else:
            sessions = session.list_sessions()
            if sessions:
                target = sessions[0]["file"]
            else:
                say.warn("Usage: /load <session_name_or_file> (no interrupted turn or saved sessions found to resume).")
                return

    if target:
        from ...agents.brainstorm import AutonomousBrainstormWorkflow
        workflow = AutonomousBrainstormWorkflow(session)
        bs_path = AutonomousBrainstormWorkflow.find_brainstorm(target, repo_dir=workflow._repo_dir())
        if bs_path:
            ctx.interrupted = False
            ctx.task = asyncio.create_task(
                workflow.resume_from_file(
                    bs_path,
                    memory_sync_enabled=getattr(session, "memory_sync_enabled", getattr(session, "kontexta_sync", True)),
                )
            )
            try:
                await ctx.task
            except asyncio.CancelledError:
                session.last_interrupted_brainstorm_id = workflow.brainstorm_id or target
                await session.reset_local_agent()
                if c.console and c.RICH_AVAILABLE:
                    c.console.print(
                        f"[yellow][^C] Brainstorm interrupted. Waiting for new command "
                        f"(or type '/resume {session.last_interrupted_brainstorm_id}' to continue).[/yellow]"
                    )
                else:
                    say.warn(
                        f"[^C] Brainstorm interrupted. Waiting for new command "
                        f"(or type '/resume {session.last_interrupted_brainstorm_id}' to continue)."
                    )
            finally:
                ctx.task = None
                ctx.interrupted = False
            return

    if session.load_session(target):
        say.ok(f"Session '{target}' loaded! Restored {len(session.history)//2} turns.")
    else:
        say.err(f"Could not find session or brainstorm '{target}'. Type /sessions to view available sessions.")


@command("/sessions", group="Session", help="List saved sessions")
async def _cmd_sessions(session, arg, ctx):
    sess_list = session.list_sessions()
    if not sess_list:
        say.dim("(No saved sessions found in ~/.gemini/antigravity-cli/sessions/)")
        return
    rows = [[s['file'], f"{s['turns']}", s['saved_at'][:19].replace('T', ' '), f"{s['size_kb']} KB"] for s in sess_list]
    say.table(f"Saved sessions ({len(sess_list)})", ["File", "Turns", "Saved", "Size"], rows)
    say.dim("Use '/load <filename>' to resume a session.")


@command("/export", group="Session", help="Export the transcript as Markdown")
async def _cmd_export(session, arg, ctx):
    say.ok(f"Session transcript exported to {session.export_markdown(arg or None)}")


@command("/last", group="Session", help="Re-show the previous answer in full")
async def _cmd_last(session, arg, ctx):
    text = session.last_answer
    if not text:
        say.warn("No previous answer yet.")
        return
    renderer = StreamRenderer(markdown=session.render_markdown)
    renderer.feed(text)
    renderer.stop()


@command("/copy", "/yank", "/clipboard", group="Session", help="Copy the previous answer to clipboard")
async def _cmd_copy(session, arg, ctx):
    text = session.last_answer
    if not text:
        say.warn("No previous answer to copy.")
        return
    copied = False
    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"], ["pbcopy"]):
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, input=text.encode("utf-8"), check=True, timeout=2)
                copied = True
                break
            except Exception:
                continue
    if not copied and sys.stdout.isatty():
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        sys.stdout.write(f"\033]52;c;{b64}\007")
        sys.stdout.flush()
        copied = True
    if copied:
        say.ok(f"Copied previous answer ({len(text)} chars) to clipboard.")
    else:
        say.warn("Could not copy to clipboard (no wl-copy/xclip/pbcopy).")


@command("/stats", group="Debug", help="Usage ledger per target (/stats reset clears it)")
async def _cmd_stats(session, arg, ctx):
    if arg.lower() == "reset":
        session.stats.clear()
        say.ok("Usage ledger reset.")
    else:
        session.print_stats()


@command("/diff", group="Git", help="Show the file changes from a recent turn (/diff <n>)")
async def _cmd_diff(session, arg, ctx):
    c = _cli()
    parts = arg.split()
    n = int(parts[0]) if parts and parts[0].isdigit() else 1
    if hasattr(session, "checkpointer") and session.checkpointer.checkpoints:
        diff_output = session.checkpointer.get_diff(nth_latest=n)
        if c.RICH_AVAILABLE and c.console:
            from rich.text import Text
            c.console.print(Text.from_ansi(diff_output))
        else:
            print(diff_output)
        return

    text = await asyncio.to_thread(session.turn_diff, n)
    if not text:
        say.warn("No recorded file changes for that turn (needs a git repo and a turn that edited files).")
        return
    stat = await asyncio.to_thread(session.turn_diff, n, True)
    say.dim(stat)
    for line in text.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            say.plain(f"{UI.GREEN}{line}{UI.RST}")
        elif line.startswith("-") and not line.startswith("---"):
            say.plain(f"{UI.RED}{line}{UI.RST}")
        elif line.startswith("@@") or line.startswith("diff "):
            say.plain(f"{UI.CYAN}{line}{UI.RST}")
        else:
            say.plain(line)


@command("/undo", group="Git", help="Revert the files changed by the last turn (asks first)")
async def _cmd_undo(session, arg, ctx):
    c = _cli()
    if hasattr(session, "checkpointer") and session.checkpointer.checkpoints:
        chk = session.checkpointer.latest_checkpoint()
        rows = [("M", f"{f}  ->  restore to pre-turn state") for f in chk.files_changed]
        if not await c._confirm(f"Revert turn {chk.turn_id}", rows, prompt="Revert these files?"):
            say.warn("Undo cancelled.")
            return
        success, message, files = await asyncio.to_thread(session.checkpointer.undo_latest)
        if success:
            if c.RICH_AVAILABLE and c.console:
                c.console.print(f"[green]✓ {message}[/green]")
                for f in files:
                    c.console.print(f"  [dim]• Restored: {f}[/dim]")
            else:
                say.ok(message)
                for f in files:
                    say.dim(f"  • Restored: {f}")
        else:
            if c.RICH_AVAILABLE and c.console:
                c.console.print(f"[yellow]○ {message}[/yellow]")
            else:
                say.warn(message)
        return

    plan = await asyncio.to_thread(session.undo_plan)
    if not plan or not plan["files"]:
        say.warn("Nothing to undo: no recorded turn with file changes.")
        return
    cp = plan["checkpoint"]
    verbs = {"A": "delete (created by turn)", "M": "restore", "D": "restore (deleted by turn)"}
    rows = [(st, f"{path}  ->  {verbs.get(st, 'restore')}") for path, st in sorted(plan["files"].items())]
    if await c._confirm(f"Revert turn: {cp['prompt']}", rows, prompt="Revert these files?"):
        touched = await asyncio.to_thread(session.apply_undo, plan)
        say.ok(f"Reverted {len(touched)} file(s). The model has been told.")
    else:
        say.warn("Undo cancelled.")
