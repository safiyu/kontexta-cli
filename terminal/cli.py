"""Interactive command-line interface, multi-line prompt reader, and main runner."""

import os
import sys
import json
import signal
import select
import asyncio
import logging
import threading
import argparse
import subprocess
import shutil
import time
import traceback
from typing import Any, Optional, Dict, List

# Suppress raw WARNING:root: noise from the google.antigravity library (e.g. "System step error");
# kontexta-cli surfaces those errors via its own say.warn() / say.err() paths.
logging.getLogger().setLevel(logging.ERROR)

from ..config import (
    MCP_CONFIG_PATH,
    DEFAULT_CLOUD_MODEL,
    HISTORY_PATH,
    PORT_ROCM,
    COMPACTOR_MODEL_FILE,
    service_url,
    setup_antigravity_sdk,
)
from . import say
from .ui import UI, StreamRenderer, RICH_AVAILABLE, console
from ..core.prefs import PREF_DEFAULTS, load_prefs, reset_prefs
from ..core.llamashift import wake_compactor
from ..context.mcp_loader import load_mcp_servers, McpStdioServer
from ..core.session import MultiGpuHybridSession
from ..core.sudo_manager import SudoManager
from ..core.reloader import (
    ReloadRequested,
    perform_execv_reload,
    write_reload_snapshot,
    consume_reload_snapshot,
)
from .esc_listener import EscListener, prompt_input
from .commands import (
    COMMANDS,
    COMMAND_META,
    SLASH_COMMANDS,
    GROUP_ORDER,
    COMMAND_USAGES,
    AT_TARGET_DOCS,
    _COMPLETION_ONLY,
    _EXTRA_HELP,
    _EXIT,
    _NO_SAVE,
    command,
    help_groups,
    command_doc,
    register_all as _register_all_commands,
)

_TARGET_LABELS = {"auto": "AUTO:Laya", "9000": "ROCm:9000", "9002": "CUDA:9002", "cloud": "CLOUD:OAuth"}


class PromptInterrupted(Exception):
    """Ctrl+C pressed at the first prompt line."""


class _ExitSession(Exception):
    """Raised into a pending prompt read to leave the session."""


def _sync_say(session) -> None:
    say.configure(json_output=session.json_output, verbose=session.verbose)


AT_TARGETS = ["@rocm", "@cuda", "@cloud", "@auto", "@local", "@9000", "@9001", "@9002"]
_dynamic_targets: list = []
_pt_session = None
_toolbar_provider = None


def set_completion_targets(ids) -> None:
    """Registers model ids for @<id> completion."""
    global _dynamic_targets
    _dynamic_targets = [f"@{i}" for i in ids if i]


def set_toolbar(provider) -> None:
    """Registers a callable returning prompt_toolkit (style, text) fragments for the bottom toolbar."""
    global _toolbar_provider
    _toolbar_provider = provider


def _toolbar_fragments():
    # A broken toolbar must never take the prompt down with it
    try:
        return _toolbar_provider() if _toolbar_provider else []
    except Exception:
        return []


def _get_pt_session():
    """Lazily builds a prompt_toolkit session (history + completion); None if unavailable."""
    global _pt_session
    if _pt_session is not None:
        return _pt_session or None
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.styles import Style

        from prompt_toolkit.shortcuts import CompleteStyle

        class _InputCompleter(Completer):
            def get_completions(self, document, complete_event):
                text = document.text_before_cursor
                if " " in text or "\n" in text:
                    return
                if text.startswith("/"):
                    for cand in SLASH_COMMANDS:
                        if cand.lower().startswith(text.lower()):
                            meta = command_doc(cand)
                            yield Completion(cand, start_position=-len(text), display_meta=meta)
                elif text.startswith("@"):
                    for cand in AT_TARGETS + _dynamic_targets:
                        if cand.lower().startswith(text.lower()):
                            meta = AT_TARGET_DOCS.get(cand, f"{cand} — Local model")
                            yield Completion(cand, start_position=-len(text), display_meta=meta)

        os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
        style = Style.from_dict({
            "bottom-toolbar": "noreverse",
            "bottom-toolbar.text": "noreverse",
            "bottom-toolbar.rule": "#444444",
            "completion-menu.completion": "bg:#2b2b2b #ffffff",
            "completion-menu.completion.current": "bg:#005f87 #ffffff bold",
            "completion-menu.meta": "bg:#222222 #9e9e9e",
            "completion-menu.meta.current": "bg:#005f87 #e0e0e0",
        })
        from prompt_toolkit.key_binding import KeyBindings
        kb = KeyBindings()

        @kb.add("escape")
        def _handle_escape(event):
            buf = event.current_buffer
            if buf.text:
                buf.text = ""
                buf.cursor_position = 0
            else:
                event.app.exit(result="")

        _pt_session = PromptSession(
            history=FileHistory(HISTORY_PATH),
            completer=_InputCompleter(),
            key_bindings=kb,
            style=style,
            complete_while_typing=True,
            complete_style=CompleteStyle.COLUMN,
            reserve_space_for_menu=0,
        )
    except Exception:
        _pt_session = False
    return _pt_session or None


def _toolbar_active() -> bool:
    """True when the live bottom toolbar will be drawn (a real TTY with prompt_toolkit)."""
    return bool(_toolbar_provider and sys.stdin.isatty() and sys.stdout.isatty() and _get_pt_session() is not None)


def _read_line(prompt: str, default: str = "") -> str:
    """One line of input with history/completion on a TTY, plain input() otherwise.

    `default` prefills the editable line (prompt_toolkit only); plain input() ignores it.
    """
    if sys.stdin.isatty() and sys.stdout.isatty():
        pt = _get_pt_session()
        if pt is not None:
            from prompt_toolkit.formatted_text import ANSI, FormattedText
            kw = {"default": default} if default else {}
            if _toolbar_provider:
                # Do not pass a periodic refresh_interval by default:
                # periodic ANSI redraws trigger terminal auto-scroll on output and destroy
                # active mouse selections when users scroll up to select multi-page text.
                refresh_val = None
                env_refresh = os.environ.get("KXTC_TOOLBAR_REFRESH", "").strip()
                if env_refresh:
                    try:
                        refresh_val = float(env_refresh)
                    except ValueError:
                        refresh_val = None
                pt.refresh_interval = refresh_val
                kw_tb = {"bottom_toolbar": lambda: FormattedText(_toolbar_fragments())}
                if refresh_val is not None:
                    kw_tb["refresh_interval"] = refresh_val
                return pt.prompt(ANSI(prompt), **kw_tb, **kw)
            return pt.prompt(ANSI(prompt), **kw)
    return input(prompt)


def read_input_prompt(first_prompt: str, multiline: bool = True, prefill: str = "") -> str:
    """
    Reads user input with multi-line support enabled by default.
    - Ctrl+C on the first line raises PromptInterrupted; Ctrl+D returns "".
    - Slash commands (/help, /status, etc.) and exit words submit immediately on first line.
    - Multi-line mode: subsequent lines are prompted with '... '.
    - Pressing Enter on an empty line or pressing Ctrl+D submits the multi-line input.
    - Pasted text with internal blank lines is preserved without prematurely submitting.
    """
    if sys.stdout.isatty() and not say.is_json():
        print(say.rule_line("", UI.DARK_GRAY), flush=True)

    try:
        first_line = _read_line(first_prompt, default=prefill) if prefill else _read_line(first_prompt)
    except EOFError:
        return ""
    except KeyboardInterrupt:
        raise PromptInterrupted()

    stripped = first_line.strip()
    if not multiline:
        if sys.stdout.isatty() and not say.is_json() and stripped:
            print(say.rule_line("", UI.DARK_GRAY), flush=True)
        return stripped

    # A multi-line paste arrives as one buffer when prompt_toolkit is active
    if "\n" in first_line:
        if sys.stdout.isatty() and not say.is_json() and stripped:
            print(say.rule_line("", UI.DARK_GRAY), flush=True)
        return stripped

    # Slash commands and session exit keywords submit immediately on first Enter
    if stripped.startswith("/") or stripped.lower() in ("exit", "quit", "q", "/exit", "/quit"):
        if sys.stdout.isatty() and not say.is_json() and stripped:
            print(say.rule_line("", UI.DARK_GRAY), flush=True)
        return stripped

    # Empty first line returns immediately
    if not stripped:
        return ""

    lines = [first_line]
    continuation_prompt = f"{UI.DARK_GRAY}  │{UI.RST} " if UI._use_color else "... "
    while True:
        try:
            line = input(continuation_prompt)
            if line == "":
                # Check if data is actively buffered in stdin (e.g. rapid terminal paste burst)
                try:
                    r, _, _ = select.select([sys.stdin], [], [], 0.02)
                    if r:
                        # Internal empty line within pasted text -> keep it
                        lines.append("")
                        continue
                except Exception:
                    pass
                # Human pressed Enter on an empty line -> submit
                break
            lines.append(line)
        except EOFError:
            # Ctrl+D submits what has been entered so far
            break
        except KeyboardInterrupt:
            # Ctrl+C cancels the current multi-line entry and returns to main prompt
            say.dim("[^C] Input cancelled.")
            return ""

    result = "\n".join(lines).strip()
    if sys.stdout.isatty() and not say.is_json() and result:
        print(say.rule_line("", UI.DARK_GRAY), flush=True)
    return result


def _settle(fut, result, exc):
    if not fut.done():
        if exc is not None:
            fut.set_exception(exc)
        else:
            fut.set_result(result)


def _spawn_reader(loop, fn, *args):
    """Runs a blocking prompt read on a daemon thread so exiting never waits on stdin."""
    fut = loop.create_future()

    def work():
        try:
            res, exc = fn(*args), None
        except BaseException as e:
            res, exc = None, e
        try:
            loop.call_soon_threadsafe(_settle, fut, res, exc)
        except RuntimeError:
            pass

    threading.Thread(target=work, daemon=True, name="PromptReader").start()
    return fut


class _LoopCtx:
    def __init__(self, loop):
        self.loop = loop
        self.task = None
        self.read_fut = None
        self.sigint = 0
        self.interrupted: bool = False
        # Queue-ahead typing: text captured during a turn, awaiting next iteration
        self.queued_input: str = ""
        self.queued_submit: bool = False


def _prompt_string(session) -> str:
    """The input prompt itself; status lives in the bottom toolbar."""
    if UI._use_color:
        return f"{UI.target_color(session.active_target)}❯{UI.RST} "
    return "> "


def _plain_pill(session) -> str:
    """One-line status for terminals without the live toolbar."""
    label = _TARGET_LABELS.get(str(session.active_target), str(session.active_target))
    model = ""
    try:
        _, model = session._target_label_and_model(session.active_target)
    except AttributeError:
        pass
    tokens = session.get_context_metrics(session.active_target)["tokens"]
    shown = f"{tokens / 1000:.1f}k" if tokens >= 1000 else str(tokens)
    if model:
        return f"[{label} | {model} | {shown} ctx]"
    return f"[{label} | {shown} ctx]"


async def _confirm(title, rows, prompt="Proceed?", style="warn", assume_yes=False) -> bool:
    """Shows a confirmation card, then reads y/N unless the caller already said yes."""
    say.card(title, rows, actions="[y]es / [n]o", style=style)
    if assume_yes:
        return True
    answer = await asyncio.to_thread(prompt_input, f"{UI.AMBER_BOLD}{prompt} [y/N]: {UI.RST}")
    return answer.strip().lower() in ("y", "yes")


def _reload_flags(prefs: dict, json_output: bool = False) -> list:
    """CLI flags that reproduce the saved preferences in the restarted process."""
    flags = []
    if prefs.get("cloud_model"):
        flags += ["--cloud-model", prefs["cloud_model"]]
    if prefs.get("active_target") in ("auto", "9000", "9002", "cloud"):
        flags += ["--target", prefs["active_target"]]
    if "dangerously_skip_permissions" in prefs:
        flags.append("-y" if prefs["dangerously_skip_permissions"] else "--safe")
    if prefs.get("verbose"):
        flags.append("--verbose")
    if json_output:
        flags.append("--json")
    if prefs.get("enable_mcp") is False:
        flags.append("--no-mcp")
    if prefs.get("enable_kontexta") is False:
        flags.append("--no-kontexta")
    if prefs.get("multiline_input") is False:
        flags.append("--single-line")
    return flags



def handle_slash_command(cmd: str, session: Any) -> bool:
    """Dispatches background subagent and build tasks on CUDA:9002."""
    mgr = getattr(session, "subagent_mgr", None) or SubagentManager.get_instance()
    if cmd.startswith("/spawn"):
        task_prompt = cmd.removeprefix("/spawn").strip()
        if not task_prompt:
            console.print("[yellow]Usage: /spawn <background task description>[/yellow]")
            return True
        if hasattr(session, "spawn_subagent") and not hasattr(session, "subagent_mgr"):
            session.spawn_subagent(task_prompt)
            return True
        task = mgr.spawn(task_prompt, kind="spawn")
        console.print(
            f"[bold cyan]🛰️ Enqueued Subagent #{task.task_id} on CUDA:9002[/bold cyan] "
            f"[dim](use `/tasks` or `/subagent view {task.task_id}` to inspect)[/dim]"
        )
        return True

    if cmd.startswith("/build"):
        from ..agents.brainstorm import BrainstormWorkflow
        custom_cmd = (
            cmd.removeprefix("/build").strip()
            or BrainstormWorkflow._detect_test_command(".")
            or "python3 -m pytest -q"
        )
        task = mgr.spawn_build(custom_cmd)
        console.print(
            f"[bold green]🔨 Enqueued Build & Test Subagent #{task.task_id} on CUDA:9002[/bold green] "
            f"[dim](`{custom_cmd}`)[/dim]"
        )
        return True

    if cmd.strip() == "/tasks":
        mgr.render_tasks_table()
        return True

    if cmd.startswith("/subagent"):
        parts = cmd.split(maxsplit=2)
        if len(parts) < 3:
            console.print("[yellow]Usage: /subagent <view|inject|cancel> <#|all>[/yellow]")
            return True

        action, target_arg = parts[1].lower(), parts[2].strip()
        if action == "view" and target_arg.isdigit():
            mgr.render_task_detail(int(target_arg))
        elif action == "cancel" and target_arg.isdigit():
            ok, msg = mgr.cancel_task(int(target_arg))
            style = "green" if ok else "yellow"
            console.print(f"[{style}]{msg}[/{style}]")
        elif action == "inject":
            count, ids = mgr.inject_into_session(session, target_arg)
            if count:
                console.print(
                    f"[bold magenta]✓ Injected findings from Subagent(s) {ids} into active context.[/bold magenta]"
                )
            else:
                console.print("[yellow]○ No completed un-injected subagent findings matched.[/yellow]")
        return True
    return False



_register_all_commands()
for _meta in COMMAND_META:
    _fn = _meta.get("fn")
    if _fn is not None and getattr(_fn, "__name__", "").startswith("_cmd_"):
        globals().setdefault(_fn.__name__, _fn)
from .commands.routing import _cmd_git_shift  # noqa: E402,F401


async def interactive_loop(session: MultiGpuHybridSession):
    _sync_say(session)
    set_toolbar(lambda: session.toolbar_fragments())
    if not session.json_output:
        session.print_header()

    set_completion_targets([m['id'] for m in session.get_catalog() if m.get('type') == 'local'])
    loop = asyncio.get_running_loop()
    ctx = _LoopCtx(loop)

    def _sigint_handler():
        if ctx.task and not ctx.task.done():
            ctx.interrupted = True
            EscListener.clear_box()
            say.warn("[^C] Interrupting turn...")
            ctx.task.cancel()
            ctx.sigint = 0
            return

        ctx.sigint += 1
        if ctx.read_fut and not ctx.read_fut.done():
            if ctx.sigint >= 2:
                say.dim("Exiting session.")
                ctx.read_fut.set_exception(_ExitSession())
            else:
                say.dim("[^C] Press Ctrl+C again to exit.")

    loop.add_signal_handler(signal.SIGINT, _sigint_handler)

    try:
        while True:
            # Queue-ahead typing: if the user hit Enter during the previous turn, auto-send it
            if ctx.queued_submit and ctx.queued_input:
                user_input = ctx.queued_input
                ctx.queued_input = ""
                ctx.queued_submit = False
                if not session.json_output:
                    say.dim(f"» (sending queued input: {user_input!r})")
            else:
                try:
                    if not session.json_output:
                        say.dim(_plain_pill(session))
                    prefill = ctx.queued_input
                    ctx.queued_input = ""
                    ctx.queued_submit = False
                    if prefill:
                        ctx.read_fut = _spawn_reader(loop, read_input_prompt, _prompt_string(session), session.multiline_input, prefill)
                    else:
                        ctx.read_fut = _spawn_reader(loop, read_input_prompt, _prompt_string(session), session.multiline_input)
                    user_input = await ctx.read_fut
                except PromptInterrupted:
                    ctx.sigint += 1
                    if ctx.sigint >= 2:
                        say.dim("Exiting session.")
                        break
                    say.dim("[^C] Press Ctrl+C again to exit.")
                    continue
                except (EOFError, SystemExit, _ExitSession):
                    break
                finally:
                    ctx.read_fut = None
            ctx.sigint = 0
            user_input = user_input.strip()
            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "q", "/exit", "/quit"):
                say.dim("Exiting session.")
                break

            # Multi-line block detection (inline triple-quotes)
            if user_input.startswith(('"""', "'''")):
                quote_type = user_input[:3]
                remainder = user_input[3:]
                if quote_type in remainder:
                    user_input = remainder.split(quote_type, 1)[0].strip()
                else:
                    collected = [remainder]
                    say.dim(f"[Multi-line block mode: enter text, type {quote_type} on an empty line to finish]")
                    q_prompt = f"{UI.DARK_GRAY}  │{UI.RST} " if UI._use_color else "... "
                    while True:
                        try:
                            line = await asyncio.to_thread(input, q_prompt)
                            if quote_type in line:
                                collected.append(line.split(quote_type, 1)[0])
                                break
                            collected.append(line)
                        except (EOFError, KeyboardInterrupt):
                            break
                    user_input = "\n".join(collected).strip()
                    if not user_input:
                        continue

            # Multi-line paste mode
            if user_input.lower().startswith("/paste"):
                say.card("Paste mode", [
                    ("Paste", "Paste code or text below."),
                    ("Submit", "Type EOF, . or END on an empty line (or Ctrl+D)."),
                ])
                paste_lines = []
                while True:
                    try:
                        line = await asyncio.to_thread(input)
                        if line.strip() in ("EOF", ".", "END", "```"):
                            break
                        paste_lines.append(line)
                    except (EOFError, KeyboardInterrupt):
                        break
                pasted_text = "\n".join(paste_lines).strip()
                if not pasted_text:
                    say.warn("No input provided in paste mode.")
                    continue
                user_input = pasted_text

            # Direct shell command execution with '!' prefix
            if user_input.startswith("!"):
                raw_cmd = user_input[1:].strip()
                if not raw_cmd:
                    say.warn("Usage: !<shell command>")
                    continue

                is_sudo = SudoManager.is_sudo_command(raw_cmd)
                if is_sudo and not SudoManager.is_authenticated():
                    if not SudoManager.prompt_password_entry(reason=raw_cmd):
                        say.warn("Execution aborted: sudo authentication required.")
                        continue

                try:
                    say.dim(f"$ {raw_cmd}")
                    proc = await asyncio.to_thread(subprocess.run, raw_cmd, shell=True, env=os.environ)
                    if proc.returncode != 0:
                        say.err(f"Exit {proc.returncode}")
                except Exception as ex:
                    say.err(f"Shell execution failed: {ex}")
                continue

            # Handle slash commands
            if user_input.startswith("/"):
                parts = user_input.split(maxsplit=1)
                cmd = parts[0].lower()
                arg = parts[1].strip() if len(parts) > 1 else ""
                handler = COMMANDS.get(cmd)
                if handler is None:
                    say.warn(f"Unknown command '{cmd}'. Type /help for available commands.")
                else:
                    try:
                        result = await handler(session, arg, ctx)
                    except ReloadRequested:
                        raise
                    except Exception as exc:
                        say.err(f"{cmd} failed: {type(exc).__name__}: {exc}")
                        say.dim(traceback.format_exc())
                        continue
                    if result is _EXIT:
                        break
                    if result is _NO_SAVE:
                        continue
                session.save_preferences()
                continue

            # Natural resume shortcut if the previous turn or brainstorm was interrupted
            if user_input.lower() in ("resume", "continue") and (
                getattr(session, "last_interrupted_prompt", None)
                or getattr(session, "last_interrupted_brainstorm_id", None)
            ):
                await _cmd_load(session, "", ctx)
                continue

            # Handle one-shot @ prefixes
            force_target = None
            prompt = user_input
            lower_input = user_input.lower()
            if lower_input.startswith(("@9000 ", "@rocm ", "@amd ")):
                force_target, prompt = "9000", user_input.split(maxsplit=1)[1].strip()
            elif lower_input.startswith(("@9001 ", "@9002 ", "@cuda ", "@nvidia ")):
                t_key = "9001" if lower_input.startswith("@9001 ") else "9002"
                force_target, prompt = session.resolve_target_alias(t_key), user_input.split(maxsplit=1)[1].strip()
            elif lower_input.startswith(("@cloud ", "@gemini ", "@oauth ")):
                force_target, prompt = "cloud", user_input.split(maxsplit=1)[1].strip()
            elif lower_input.startswith(("@auto ", "@laya ")):
                force_target, prompt = "auto", user_input.split(maxsplit=1)[1].strip()
            elif lower_input.startswith("@local "):
                force_target = session.resolve_target_alias("local")
                prompt = user_input.split(maxsplit=1)[1].strip()
            elif lower_input.startswith("@") and " " in user_input:
                first_tok, rest_prompt = user_input.split(maxsplit=1)
                prefix_query = first_tok[1:].strip()
                cat = session.get_catalog()
                matched = None
                if prefix_query.isdigit():
                    pidx = int(prefix_query)
                    if 1 <= pidx <= len(cat):
                        matched = cat[pidx - 1]
                if not matched:
                    for m in cat:
                        if m["id"].lower() == prefix_query.lower():
                            matched = m
                            break
                if not matched:
                    partials = [m for m in cat if prefix_query.lower() in m["id"].lower()]
                    if len(partials) == 1:
                        matched = partials[0]

                if matched:
                    if matched["type"] == "local" and matched["status"] != "running":
                        ok = await session.switch_model(matched["id"])
                        if not ok:
                            continue
                        force_target = str(matched.get("port", "9000"))
                    elif matched["type"] == "local":
                        force_target = str(matched.get("port", "9000"))
                    else:
                        force_target = matched["id"]
                    prompt = rest_prompt.strip()
                else:
                    say.warn(f"Unknown model target '@{prefix_query}'. Type /models to list targets; nothing was sent.")
                    continue

            # Run chat as a cancellable task with ESC-key and Ctrl+C interrupt support
            ctx.interrupted = False
            ctx.task = asyncio.create_task(session.chat(prompt, force_target=force_target))
            esc_listener = EscListener(
                on_escape=lambda: loop.call_soon_threadsafe(
                    lambda: ctx.task.cancel() if ctx.task and not ctx.task.done() else None
                ),
                session=session,
            )
            turn_ok = False
            try:
                with esc_listener:
                    await ctx.task
                turn_ok = True
            except asyncio.CancelledError:
                if session.json_output:
                    print(json.dumps({"status": "cancelled", "interrupted_by": "esc" if esc_listener.interrupted else "sigint", "prompt": prompt}, indent=2))
                elif esc_listener.interrupted:
                    say.warn("[Esc] Interrupted by user. Waiting for new command (or type '/resume' to continue).")
                else:
                    say.warn("[^C] Turn interrupted. Waiting for new command (or type '/resume' to continue).")
                await session.reset_local_agent()
            except Exception as e:
                err = str(e)
                is_cancelled = (
                    ctx.interrupted
                    or esc_listener.interrupted
                    or session._is_cancelled_error(e)
                    or "CancelledError" in err
                    or "cancelled" in err.lower()
                )
                if is_cancelled:
                    session._record_interrupted_turn(prompt, force_target or session.active_target)
                    if session.json_output:
                        print(json.dumps({"status": "cancelled", "interrupted_by": "esc" if esc_listener.interrupted else "sigint", "prompt": prompt}, indent=2))
                    elif esc_listener.interrupted:
                        say.warn("[Esc] Interrupted by user. Waiting for new command (or type '/resume' to continue).")
                    else:
                        say.warn("[^C] Turn interrupted. Waiting for new command (or type '/resume' to continue).")
                    await session.reset_local_agent()
                elif session.json_output:
                    print(json.dumps({"status": "error", "error": err, "prompt": prompt}, indent=2))
                    await session.reset_local_agent()
                else:
                    say.err(f"Error during turn: {e}")
                    await session.reset_local_agent()
            finally:
                ctx.task = None
                ctx.interrupted = False
                # Pick up anything typed during the turn; discard on abort/error
                queued_text, queued_submit = esc_listener.drain()
                if turn_ok and queued_text:
                    ctx.queued_input = queued_text
                    ctx.queued_submit = queued_submit

    finally:
        try:
            loop.remove_signal_handler(signal.SIGINT)
        except Exception:
            pass


async def main():
    parser = argparse.ArgumentParser(description="Antigravity Multi-GPU Hybrid Runner with Laya Decision Engine")
    parser.add_argument(
        "--target",
        "--mode",
        choices=["auto", "9000", "9002", "rocm", "cuda", "cloud"],
        default=None,
        help="Initial active model target (default: saved preference, else 'rocm'/port 9000)",
    )
    parser.add_argument(
        "--auto",
        action="store_const",
        dest="target",
        const="auto",
        help="Enable Laya System 1 auto-routing (default)",
    )
    parser.add_argument(
        "--rocm",
        action="store_const",
        dest="target",
        const="9000",
        help="Alias to start with AMD ROCm GPU (port 9000)",
    )
    parser.add_argument(
        "--cuda",
        action="store_const",
        dest="target",
        const="9002",
        help="Alias to start with NVIDIA CUDA GPU (port 9002)",
    )
    parser.add_argument(
        "--dangerously-skip-permissions",
        "--skip-permissions",
        "-y",
        "--yes",
        dest="dangerously_skip_permissions",
        action="store_true",
        default=None,
        help="Auto-approve all tool permission requests without prompting",
    )
    parser.add_argument(
        "--safe",
        dest="dangerously_skip_permissions",
        action="store_false",
        default=None,
        help="Start in safe permission mode (prompts for bash commands)",
    )
    parser.add_argument(
        "--cloud-model",
        type=str,
        default=DEFAULT_CLOUD_MODEL,
        help="Cloud Gemini model identifier",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single prompt to execute directly",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Force interactive mode",
    )
    parser.add_argument(
        "--no-mcp",
        dest="enable_mcp",
        action="store_false",
        default=True,
        help="Disable MCP server integration at startup (re-enable with /mcp on)",
    )
    parser.add_argument(
        "--no-kontexta",
        dest="enable_kontexta",
        action="store_false",
        default=None,
        help="Disable Inbuilt Kontexta MCP server integration at startup",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        default=False,
        help="Output response in structured JSON format (ideal for scripts and pipelines)",
    )
    parser.add_argument(
        "--single-line",
        "--singleline",
        dest="multiline_input",
        action="store_false",
        default=None,
        help="Disable multi-line input by default (require single Enter to submit)",
    )
    parser.add_argument(
        "--load",
        dest="load_session",
        type=str,
        default=None,
        help="Restore a saved session file by name or path upon startup",
    )
    parser.add_argument(
        "--resume",
        dest="resume_latest",
        action="store_true",
        default=False,
        help="Automatically resume the most recent saved session",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        dest="verbose",
        action="store_true",
        default=False,
        help="Enable verbose mode (detailed tool inputs, output previews, step numbers)",
    )
    parser.add_argument(
        "--restore-shm",
        type=str,
        default=None,
        help=argparse.SUPPRESS,  # Internal flag used by /reload os.execv handoff
    )
    parser.add_argument(
        "--sdk-path",
        type=str,
        default=None,
        help="Explicit directory path to google-antigravity Python SDK",
    )

    args = parser.parse_args()

    if getattr(args, "sdk_path", None):
        setup_antigravity_sdk(args.sdk_path)

    # Precedence: explicit CLI flag > saved preference > built-in default
    prefs = load_prefs()
    session = MultiGpuHybridSession(
        initial_target=args.target or prefs.get("active_target", "rocm"),
        cloud_model=args.cloud_model if args.cloud_model != DEFAULT_CLOUD_MODEL else prefs.get("cloud_model", DEFAULT_CLOUD_MODEL),
        dangerously_skip_permissions=args.dangerously_skip_permissions if args.dangerously_skip_permissions is not None else prefs.get("dangerously_skip_permissions", True),
        use_laya_adaptive_permissions=prefs.get("use_laya_adaptive_permissions", True),
        enable_mcp=args.enable_mcp,
        enable_kontexta=args.enable_kontexta if args.enable_kontexta is not None else prefs.get("enable_kontexta", True),
        json_output=args.json_output,
        multiline_input=args.multiline_input if args.multiline_input is not None else prefs.get("multiline_input", True),
        verbose=args.verbose or prefs.get("verbose", False),
    )
    handled = {"active_target", "cloud_model", "dangerously_skip_permissions", "use_laya_adaptive_permissions", "enable_kontexta", "multiline_input", "verbose"}
    session.apply_preferences({k: v for k, v in prefs.items() if k not in handled})
    _sync_say(session)

    if getattr(args, "restore_shm", None):
        snap = consume_reload_snapshot(args.restore_shm)
        if snap is not None:
            session.restore_from_snapshot(snap)
            elapsed_ms = (time.time() - snap.timestamp) * 1000.0
            turns_cnt = len(snap.chat_history) // 2
            say.card("Hot reload", [
                ("Status", f"Restored in {elapsed_ms:.0f}ms"),
                ("Target", session.active_target.upper()),
                ("History", f"{turns_cnt} turn(s)"),
                ("Checkpoints", f"{len(snap.checkpoint_trees)}"),
            ])
    elif args.load_session:
        session.load_session(args.load_session)
    elif args.resume_latest:
        sessions = session.list_sessions()
        if sessions:
            session.load_session(sessions[0]["file"])

    try:
        if args.prompt:
            await session.chat(args.prompt)
        elif not sys.stdin.isatty() and not args.interactive:
            prompt = sys.stdin.read().strip()
            if prompt:
                await session.chat(prompt)
            else:
                await interactive_loop(session)
        else:
            await interactive_loop(session)
    except ReloadRequested as req:
        return req.shm_path
    finally:
        await session.close()
        try:
            curr = asyncio.current_task()
            tasks = [t for t in asyncio.all_tasks() if t is not curr]
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            _loop = asyncio.get_running_loop()
            await _loop.shutdown_asyncgens()
        except Exception:
            pass
    return None


if __name__ == "__main__":
    _shm = asyncio.run(main())
    if _shm is not None:
        perform_execv_reload(_shm)
