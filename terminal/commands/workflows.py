"""Agent workflow slash commands: subagents, brainstorm, web search, hermes, compactor, coordinator."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import time

from ...config import COMPACTOR_MODEL_FILE, PORT_ROCM, service_url
from ...core.llamashift import wake_compactor
from .. import say
from ..ui import UI
from . import command


def _cli():
    from .. import cli
    return cli


@command("/coordinator", group="Debug", help="CUDA slot arbitration between compactor and subagents")
async def _cmd_coordinator(session, arg, ctx):
    from ...core.coordinator import CudaCoordinator
    c_status = CudaCoordinator.status_summary()
    st_col = UI.GREEN if c_status['state'] == 'idle' else (UI.CUDA_BOLD if c_status['state'] == 'subagent' else UI.AMBER)
    permit = f"{UI.GREEN}ALLOWED (idle){UI.RST}" if c_status['can_compact'] else f"{UI.AMBER}PAUSED (subagent has priority){UI.RST}"
    say.card("NVIDIA CUDA:9002 resource coordinator", [
        ("State", f"{st_col}{c_status['state'].upper()}{UI.RST}"),
        ("Subagents", f"{c_status['active_subagents']} running"),
        ("Compacting", "YES" if c_status['compactor_running'] else "NO"),
        ("Idle permit", permit),
    ])


@command("/compactor", "/curator", group="Agents", help="CUDA compactor: status or start")
async def _cmd_compactor(session, arg, ctx):
    arg_low = arg.lower()
    if arg_low in ("start", "on", "launch", "wake"):
        say.step("starting the compactor model on port 9002 via LlamaShift")
        res = await asyncio.to_thread(_cli().wake_compactor, 9002)
        for warning in res["warnings"]:
            say.warn(warning)
        if res["ok"]:
            say.ok(f"NVIDIA Compactor ready in {res['elapsed']:.1f}s.")
            await asyncio.to_thread(session.refresh_endpoints)
        else:
            say.err(f"Compactor not started: {res['reason']}")
            if res["log_tail"]:
                say.detail(res["log_tail"])
    elif arg_low in ("status", ""):
        await asyncio.to_thread(session.refresh_endpoints)
        ep = session.endpoints.get("9002", {})
        st = f"{UI.GREEN}ONLINE{UI.RST}" if ep.get("status") == "online" else f"{UI.RED}OFFLINE{UI.RST}"
        fn = ep.get("filename") or COMPACTOR_MODEL_FILE
        say.plain(f"{UI.WHITE}NVIDIA Compactor (RTX 4060 :9002){UI.RST}: {st} ({fn})")
        say.dim("Controls: /compactor start | /compactor status")


@command("/spawn", "/subagent", "/task", group="Agents", help="Run a background subagent (view, inject, cancel, list)")
async def _cmd_spawn(session, arg, ctx):
    c = _cli()
    sub_parts = arg.split(maxsplit=1)
    sub_cmd = sub_parts[0].lower() if sub_parts else ""
    sub_arg = sub_parts[1].strip() if len(sub_parts) > 1 else ""

    if sub_cmd == "view":
        if sub_arg.isdigit():
            if hasattr(session, "subagent_mgr"):
                session.subagent_mgr.render_task_detail(int(sub_arg))
            else:
                session.print_subagent_detail(int(sub_arg))
        else:
            say.dim("Usage: /subagent view <#>")
    elif sub_cmd == "inject":
        if sub_arg.lower() in ("all", "*"):
            count = session.inject_all_subagents() if hasattr(session, "inject_all_subagents") else (session.subagent_mgr.inject_into_session(session, "all")[0] if hasattr(session, "subagent_mgr") else 0)
            if count > 0:
                say.ok(f"Successfully injected findings from {count} completed subagent(s) into conversation context.")
            else:
                say.warn("No uninjected completed subagents found to inject.")
        elif sub_arg.isdigit():
            if hasattr(session, "inject_subagent"):
                if session.inject_subagent(int(sub_arg)):
                    say.ok(f"Subagent #{sub_arg} result successfully injected into conversation memory.")
                else:
                    say.warn(f"Could not inject Subagent #{sub_arg}. Ensure it has finished and produced output.")
            elif hasattr(session, "subagent_mgr"):
                cnt, _ = session.subagent_mgr.inject_into_session(session, sub_arg)
                if cnt:
                    say.ok(f"Subagent #{sub_arg} result successfully injected into conversation memory.")
                else:
                    say.warn(f"Could not inject Subagent #{sub_arg}. Ensure it has finished and produced output.")
        else:
            say.dim("Usage: /subagent inject <#|all>")
    elif sub_cmd in ("cancel", "kill", "stop"):
        if not sub_arg.isdigit():
            say.dim("Usage: /subagent cancel <#>")
        elif hasattr(session, "cancel_subagent") and session.cancel_subagent(int(sub_arg)):
            say.ok(f"Subagent #{sub_arg} cancelled.")
        elif hasattr(session, "subagent_mgr") and session.subagent_mgr.cancel_task(int(sub_arg))[0]:
            say.ok(f"Subagent #{sub_arg} cancelled.")
        else:
            say.warn(f"Subagent #{sub_arg} is not running or not found in queue.")
    elif sub_cmd == "list" or not arg:
        if hasattr(session, "subagent_mgr"):
            session.subagent_mgr.render_tasks_table()
        else:
            session.print_subagents()
    elif sub_cmd and sub_cmd.isdigit() and not sub_arg:
        if hasattr(session, "subagent_mgr"):
            session.subagent_mgr.render_task_detail(int(sub_cmd))
        else:
            session.print_subagent_detail(int(sub_cmd))
    else:
        if hasattr(session, "subagent_mgr"):
            c.handle_slash_command(f"/spawn {arg}".strip(), session)
        else:
            session.spawn_subagent(arg)


@command("/build", "/test", group="Agents", help="Run build and tests on the CUDA subagent")
async def _cmd_build(session, arg, ctx):
    _cli().handle_slash_command(f"/build {arg}".strip() if arg else "/build", session)


@command("/tasks", "/subagents", group="Agents", help="List subagent tasks")
async def _cmd_tasks(session, arg, ctx):
    _cli().handle_slash_command("/tasks", session)


@command("/brainstorm", "/spec", "/plan", group="Agents", help="Spec-driven plan, build, review and commit workflow")
async def _cmd_brainstorm(session, arg, ctx):
    c = _cli()
    idea = arg.strip()
    skip_spec = None
    tokens = idea.split()

    if tokens and tokens[0].lower() in ("--resume", "-r", "resume"):
        resume_target = " ".join(tokens[1:]).strip()
        if not resume_target:
            say.warn("Usage: /brainstorm --resume <brainstorm_id> (or /resume <brainstorm_id>)")
            return True
        from ...agents.brainstorm import AutonomousBrainstormWorkflow
        workflow = AutonomousBrainstormWorkflow(session)
        bs_path = AutonomousBrainstormWorkflow.find_brainstorm(resume_target, repo_dir=workflow._repo_dir())
        if not bs_path:
            say.err(f"Could not find brainstorm '{resume_target}'.")
            return True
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
            session.last_interrupted_brainstorm_id = workflow.brainstorm_id or resume_target
            await session.reset_local_agent()
            if c.console and c.RICH_AVAILABLE:
                c.console.print(
                    f"[yellow][^C] Resumed brainstorm interrupted. Waiting for new command "
                    f"(or type '/resume {session.last_interrupted_brainstorm_id}' to continue).[/yellow]"
                )
            else:
                say.warn(
                    f"[^C] Resumed brainstorm interrupted. Waiting for new command "
                    f"(or type '/resume {session.last_interrupted_brainstorm_id}' to continue)."
                )
        finally:
            ctx.task = None
            ctx.interrupted = False
        return True

    if tokens and tokens[0].lower() in ("--skip-spec", "--no-spec", "--direct", "-d", "--skip"):
        skip_spec = True
        idea = " ".join(tokens[1:]).strip()
    elif tokens and tokens[0].lower() in ("--spec", "--cloud"):
        skip_spec = False
        idea = " ".join(tokens[1:]).strip()

    if not idea:
        if c.console and c.RICH_AVAILABLE:
            c.console.print("[yellow]Usage: /brainstorm [--skip-spec|--direct|--resume] <idea_or_id>[/yellow]")
        else:
            say.warn("Usage: /brainstorm [--skip-spec|--direct|--resume] <idea_or_id>")
        return True
    from ...agents.brainstorm import AutonomousBrainstormWorkflow
    workflow = AutonomousBrainstormWorkflow(session)
    kwargs = {
        "idea": idea,
        "memory_sync_enabled": getattr(session, "memory_sync_enabled", getattr(session, "kontexta_sync", True)),
    }
    if skip_spec is not None:
        kwargs["skip_spec"] = skip_spec

    ctx.interrupted = False
    ctx.task = asyncio.create_task(workflow.run(**kwargs))
    try:
        await ctx.task
    except asyncio.CancelledError:
        session.last_interrupted_brainstorm_id = workflow.brainstorm_id
        await session.reset_local_agent()
        resume_hint = f"/resume {workflow.brainstorm_id}" if workflow.brainstorm_id else "/resume"
        if c.console and c.RICH_AVAILABLE:
            c.console.print(
                f"[yellow][^C] Brainstorm workflow interrupted. Waiting for new command "
                f"(or type '{resume_hint}' to continue).[/yellow]"
            )
        else:
            say.warn(
                f"[^C] Brainstorm workflow interrupted. Waiting for new command "
                f"(or type '{resume_hint}' to continue)."
            )
    finally:
        ctx.task = None
        ctx.interrupted = False
    return True


@command("/search", "/web", "/google", "/ddg", group="Agents", help="Search the web")
async def _cmd_search(session, arg, ctx):
    from ...tools.web_search import WebSearchEngine
    if not arg:
        say.dim("Usage: /search <query to search online>")
    else:
        say.step(f"Searching the web for '{arg}'...")
        results = await asyncio.to_thread(WebSearchEngine.search, arg, 5)
        WebSearchEngine.print_search_results(arg, results)


@command("/fetch", "/browse", "/readurl", group="Agents", help="Fetch a web page as clean Markdown")
async def _cmd_fetch(session, arg, ctx):
    from ...tools.web_search import WebSearchEngine
    if not arg:
        say.dim("Usage: /fetch <url to inspect>")
    else:
        say.step(f"Fetching and distilling {arg}...")
        content = await asyncio.to_thread(WebSearchEngine.fetch_url, arg, 4000)
        say.group(f"Webpage content ({arg})")
        say.plain(content)


class _ProcHandle:
    """Gives a subprocess the done()/cancel() surface the Ctrl-C handler expects of ctx.task."""

    def __init__(self, proc):
        self.proc = proc

    def done(self) -> bool:
        return self.proc.returncode is not None

    def cancel(self) -> None:
        try:
            self.proc.terminate()
        except Exception:
            pass


@command("/hermes", group="Agents", help="Run Hermes Agent strictly targeting AMD ROCm (:9000)")
async def _cmd_hermes(session, arg, ctx):
    hermes_bin = os.environ.get("HERMES_BIN") or shutil.which("hermes") or os.path.expanduser("~/.local/bin/hermes")
    if not hermes_bin or not os.path.exists(hermes_bin):
        say.err("Hermes CLI not found. Install or ensure ~/.local/bin/hermes exists.")
        return

    await asyncio.to_thread(session.refresh_endpoints)
    ep = session.endpoints.get("9000", {})
    port = ep.get("port", PORT_ROCM)
    rocm_url = service_url(port, "/v1")
    is_online = (ep.get("status") == "online")
    model_name = ep.get("name_friendly") or ep.get("filename") or "ROCm Model"

    if not is_online:
        say.warn(f"AMD ROCm (: {port}) is currently OFFLINE.")
        say.dim(f"Use '/switch <model_id>' or start your model server on port {port} before invoking Hermes.")
        return

    arg_clean = arg.strip()
    if not arg_clean or arg_clean in ("status", "info", "-h", "--help"):
        say.card(f"Hermes Agent · AMD ROCm ({port})", [
            ("Target Port", f":{port} (AMD ROCm GPU)"),
            ("Status", f"{UI.GREEN}ONLINE{UI.RST}"),
            ("Loaded Model", f"{UI.ROCM}{model_name}{UI.RST}"),
            ("Endpoint", rocm_url),
            ("Hermes Binary", hermes_bin),
            ("Usage", "/hermes <prompt>"),
            ("Launch TUI", "/hermes tui"),
        ])
        return

    env = os.environ.copy()
    env["OPENAI_BASE_URL"] = rocm_url
    env["OPENAI_API_KEY"] = "local"
    env["HERMES_INFERENCE_MODEL"] = "local"
    env["PYTHONUNBUFFERED"] = "1"

    if arg_clean in ("tui", "--tui", "repl", "interactive"):
        say.step(f"Launching Hermes TUI targeting AMD ROCm ({rocm_url})...")
        try:
            subprocess.run([hermes_bin, "--tui", "--provider", "custom", "-m", "local"], env=env)
        except Exception as e:
            say.err(f"Failed to launch Hermes TUI: {e}")
        return

    say.turn_header(f"Hermes Agent · AMD ROCm ({model_name})", "9000")
    say.step(f"Hermes active on AMD ROCm (: {port})...")

    t0 = time.perf_counter()
    stderr_task = None
    try:
        proc = await asyncio.create_subprocess_exec(
            hermes_bin,
            "chat",
            "--provider", "custom",
            "-m", "local",
            "--yolo",
            "--accept-hooks",
            "-q", arg_clean,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            start_new_session=(os.name == "posix"),
        )
        ctx.task = _ProcHandle(proc)
        stderr_task = asyncio.create_task(proc.stderr.read())

        response_lines = []
        accumulated_lines = []
        in_response_box = False

        while True:
            line_bytes = await proc.stdout.readline()
            if not line_bytes:
                break
            line = line_bytes.decode("utf-8", errors="replace").rstrip("\r\n")
            accumulated_lines.append(line)

            if "Warning: Unknown toolsets" in line:
                continue
            if line.startswith("Query: ") or line == "Initializing agent..." or line.startswith("────"):
                continue

            if "┊" in line or line.strip().startswith(("$", "💻", "📁", "🔍", "⚙", "preparing", "running")):
                clean_step = line.strip().lstrip("┊").strip()
                say.step(f"hermes: {clean_step}")
                continue

            if "╭─ ⚕ Hermes" in line:
                in_response_box = True
                say.group(f"Hermes ({model_name})")
                continue
            elif "╰─" in line and in_response_box:
                in_response_box = False
                continue

            if in_response_box:
                content = line[4:] if line.startswith("    ") else line
                response_lines.append(content)
                say.plain(content)
                continue

            if line.startswith(("Resume this session with:", "Session:", "Duration:", "Messages:", "hermes --resume")):
                say.dim(f"  {line.strip()}")
                continue

            if line.strip():
                say.detail(f"  {line.strip()}")

        stderr_bytes = await stderr_task
        err_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        await proc.wait()
        dur = time.perf_counter() - t0

        out_text = "\n".join(response_lines).strip() or "\n".join(accumulated_lines).strip()

        if proc.returncode != 0 and not out_text:
            say.err(f"Hermes failed (exit code {proc.returncode}): {err_text or 'unknown error'}")
            return

        if session.show_metrics and not session.json_output:
            words = len(out_text.split())
            ctx_badge = session.format_context_badge("9000", reset_col=UI.GRAY)
            say.dim(f"  hermes [ROCm:9000] · {dur:.2f}s · ~{words} words · {ctx_badge}")

        session.history.append({"role": "user", "target": "9000", "content": f"[Hermes Prompt]: {arg_clean}"})
        session.history.append({"role": "assistant", "target": "9000", "content": out_text})
        session.last_answer = out_text
        session._record_stats("9000", "9000", len(out_text.split()), None, None, dur)
    except asyncio.CancelledError:
        try:
            proc.terminate()
        except Exception:
            pass
        if stderr_task is not None:
            stderr_task.cancel()
        say.warn("[^C] Hermes execution cancelled.")
    except Exception as e:
        say.err(f"Hermes execution error: {e}")
    finally:
        ctx.task = None
