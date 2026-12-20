"""Google Cloud Gemini helpers, OAuth streaming agent, and ModelTarget builders."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from typing import Any, Callable, Optional

from ..config import DEFAULT_CLOUD_IDLE_TIMEOUT
from ..terminal import say
from ..terminal.ui import RICH_AVAILABLE, StreamRenderer
from ..terminal.ui import console as _ui_console

_THINKING_SUFFIX_RE = re.compile(r"-(low|medium|high|xhigh)$", re.IGNORECASE)
VALID_THINKING_LEVELS = ("low", "medium", "high", "xhigh")


def _get_console():
    """Respect monkeypatches applied to kontexta_cli.core.session.console in tests."""
    sess_mod = sys.modules.get("kontexta_cli.core.session")
    if sess_mod is not None and hasattr(sess_mod, "console"):
        return sess_mod.console
    return _ui_console


def resolve_cloud_model_for_cli(model_name: str, thinking_level: str = "") -> str:
    """Applies a thinking level suffix for the agy CLI (--model) when configured."""
    name = (model_name or "").strip()
    level = (thinking_level or "").strip().lower()
    if not name or level not in VALID_THINKING_LEVELS:
        return name
    lower = name.lower()
    if "orchestrator" in lower:
        return name
    if not (lower.startswith("gemini") or lower.startswith("claude")):
        return name
    if _THINKING_SUFFIX_RE.search(name):
        return _THINKING_SUFFIX_RE.sub(f"-{level}", name)
    return f"{name}-{level}"


def build_cloud_model_target(
    model_name: str,
    api_key: Optional[str],
    thinking_level: str = "",
    max_output_tokens: int = 0,
) -> Any:
    """Builds an SDK ModelTarget with ThinkingLevel / max_output_tokens when available."""
    raw_name = (model_name or "").strip()
    explicit_level = (thinking_level or "").strip().lower()
    inferred_level = ""
    m = _THINKING_SUFFIX_RE.search(raw_name)
    base_name = raw_name[:m.start()] if m else raw_name
    if m and not explicit_level:
        inferred_level = m.group(1).lower()

    effective_level = explicit_level if explicit_level in VALID_THINKING_LEVELS else inferred_level
    max_out = int(max_output_tokens or 0)

    if not effective_level and max_out <= 0:
        return base_name or raw_name

    try:
        from google.antigravity import models as ag_models
        model_target_cls = getattr(ag_models, "ModelTarget", None)
        endpoint_cls = getattr(ag_models, "GeminiAPIEndpoint", None)
        options_cls = getattr(ag_models, "GeminiModelOptions", None)
        thinking_enum = getattr(ag_models, "ThinkingLevel", None)
        if not (model_target_cls and endpoint_cls and options_cls):
            return base_name or raw_name

        opt_kwargs: dict[str, Any] = {}
        if effective_level and thinking_enum is not None:
            level_map = {
                "low": getattr(thinking_enum, "LOW", "low"),
                "medium": getattr(thinking_enum, "MEDIUM", "medium"),
                "high": getattr(thinking_enum, "HIGH", "high"),
                "xhigh": getattr(thinking_enum, "EXTRA_HIGH", "xhigh"),
            }
            opt_kwargs["thinking_level"] = level_map[effective_level]
        if max_out > 0:
            opt_kwargs["max_output_tokens"] = max_out

        return model_target_cls(
            name=base_name or raw_name,
            endpoint=endpoint_cls(
                api_key=api_key,
                options=options_cls(**opt_kwargs),
            ),
        )
    except Exception:
        return base_name or raw_name


class OAuthCloudResponse:
    """Async stream wrapper for Google OAuth Cloud responses."""

    def __init__(self, text: str = "", queue: Optional[asyncio.Queue] = None, task: Optional[asyncio.Task] = None):
        self._text = text
        self._queue = queue
        self._task = task

    async def _empty_stream(self):
        if False:
            yield ""

    @property
    def thoughts(self):
        return self._empty_stream()

    @property
    def tool_calls(self):
        return self._empty_stream()

    async def cancel(self):
        if self._task and not self._task.done():
            self._task.cancel()

    def __aiter__(self):
        async def _gen():
            if self._queue is not None:
                while True:
                    tok = await self._queue.get()
                    if tok is None:
                        if self._task and not self._task.cancelled() and self._task.exception() is not None:
                            raise self._task.exception()
                        break
                    yield tok
            else:
                words = self._text.split(" ")
                for i, w in enumerate(words):
                    chunk = w + (" " if i < len(words) - 1 else "")
                    yield chunk
                    await asyncio.sleep(0.002)
        return _gen()


class OAuthCloudAgent:
    """Agent implementation routing turns through the existing Google OAuth session via agy CLI."""

    def __init__(self, session):
        self.session = session
        self._conversation = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def chat(self, prompt: Any):
        queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        text_prompt = prompt if isinstance(prompt, str) else "\n".join(
            p if isinstance(p, str) else f"[Attached media: {getattr(p, 'path', p)}]"
            for p in prompt
        )

        async def _run():
            try:
                def _cb(tok: str):
                    queue.put_nowait(tok)
                await self.session.chat_cloud_oauth(text_prompt, with_project_context=False, on_token=_cb, quiet=False)
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(_run())
        return OAuthCloudResponse(queue=queue, task=task)

    async def send_message_stream(self, prompt: str):
        text = await self.session.chat_cloud_oauth(prompt, with_project_context=False, quiet=True)

        async def _stream():
            yield text
        return _stream()


async def chat_cloud_oauth_impl(
    session: Any,
    prompt: str,
    with_project_context: bool = True,
    on_token: Optional[Callable[[str], None]] = None,
    quiet: bool = False,
) -> str:
    """Executes a cloud turn using the existing Google OAuth session via agy CLI."""
    console = _get_console()
    context_prefix = ""
    if session.history:
        lines = []
        recent = session.history[-session._recent_entries:] if session._recent_entries else []
        # Keep the distilled working memory if it fell outside the recent window
        first = session.history[0]
        if first not in recent and "[SYSTEM: Context compacted" in first.get("content", ""):
            lines.append(f"[WORKING MEMORY]: {first['content'].strip()[:3000]}")
        for t in recent:
            role = t.get("role", "").upper()
            content = t.get("content", "").strip()
            lines.append(f"[{role}]: {content[:1500]}")
        context_prefix = "\n".join(lines) + "\n\n"

    project_ctx = session._cloud_project_context() if with_project_context else ""
    full_prompt = f"{project_ctx}{context_prefix}[USER]: {prompt}" if (context_prefix or project_ctx) else prompt

    idle_timeout_secs = getattr(session, "cloud_idle_timeout", DEFAULT_CLOUD_IDLE_TIMEOUT)
    try:
        env_val = os.environ.get("KXTC_CLOUD_IDLE_TIMEOUT")
        if env_val is not None:
            idle_timeout_secs = int(env_val)
    except (ValueError, TypeError):
        pass

    MAX_TOTAL_SECS = 7200
    cli_model = resolve_cloud_model_for_cli(
        session.cloud_model,
        getattr(session, "thinking_level", ""),
    )

    cmd = [
        "agy",
        "--model", cli_model,
        "--print-timeout", "0",
        "--output-format", "stream-json",
    ]
    if session._dangerously_skip_permissions:
        cmd.append("--dangerously-skip-permissions")
    cmd.extend(["--print", full_prompt])

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=(os.name == "posix"),
    )

    status = None
    if not quiet and (RICH_AVAILABLE and not session.json_output):
        status = console.status(f"[bold #60a5fa]Contacting Google Cloud ({cli_model})...[/bold #60a5fa]", spinner="dots")
        status.start()
    elif not quiet and not session.json_output:
        say.step(f"contacting Google Cloud ({cli_model})")

    stderr_lines: list[str] = []

    async def drain_stderr():
        while True:
            line = await proc.stderr.readline()
            if not line:
                break
            stderr_lines.append(line.decode("utf-8", errors="replace"))

    stderr_task = asyncio.create_task(drain_stderr())
    collected_text: list[str] = []
    cleared_spinner = False
    renderer = StreamRenderer(markdown=session.render_markdown, enabled=(not quiet and not session.json_output))
    t_turn_start = time.perf_counter()
    in_tool_execution = False

    async def read_stream():
        nonlocal cleared_spinner, status, in_tool_execution
        while True:
            elapsed = time.perf_counter() - t_turn_start
            if elapsed > MAX_TOTAL_SECS:
                raise asyncio.TimeoutError(f"Cloud turn exceeded maximum limit ({MAX_TOTAL_SECS}s)")

            # When a tool is actively running (e.g. running test suites, builds),
            # do not abort on idle timeout; only enforce idle timeout when waiting for model tokens.
            wait_timeout = None if in_tool_execution else (idle_timeout_secs if idle_timeout_secs > 0 else None)
            if wait_timeout is not None:
                wait_timeout = min(wait_timeout, max(1.0, MAX_TOTAL_SECS - elapsed))
                try:
                    line = await asyncio.wait_for(proc.stdout.readline(), timeout=wait_timeout)
                except asyncio.TimeoutError:
                    raise asyncio.TimeoutError(f"Cloud model stalled (no activity for {int(wait_timeout)}s)")
            else:
                line = await proc.stdout.readline()

            if not line:
                break
            line_str = line.decode("utf-8", errors="replace").strip()
            if not line_str:
                continue
            try:
                data = json.loads(line_str)
            except Exception:
                continue

            event = data.get("event")
            if event == "step_update":
                su = data.get("step_update", {})
                stype = su.get("step_type")
                state = su.get("state")

                if stype == "tool":
                    in_tool_execution = (state == "ACTIVE")
                    if state == "ACTIVE" and not quiet and not session.json_output:
                        renderer.stop()
                        tool_name = su.get("tool_name", "tool")
                        params = su.get("tool_info", {}).get("parameters", {})
                        summary = (
                            params.get("CommandLine")
                            or params.get("AbsolutePath")
                            or params.get("TargetFile")
                            or params.get("file_path")
                            or params.get("Query")
                            or params.get("prompt")
                            or params.get("Instruction")
                            or params.get("task")
                            or ""
                        )
                        summary_clean = " ".join(str(summary).split())
                        if status:
                            status.stop()
                            status = None
                        sys.stdout.write("\r\033[K")
                        sys.stdout.flush()
                        clip = summary_clean if len(summary_clean) <= 100 else summary_clean[:97] + "..."
                        if console:
                            console.print(f" [bold cyan]⚙ {tool_name}[/bold cyan] [dim]{clip}[/dim]")
                        else:
                            say.tool_row(f"cloud:{tool_name}", clip)

                elif stype == "agent_response":
                    in_tool_execution = False
                    delta = su.get("text_delta")
                    if delta:
                        if status:
                            status.stop()
                            status = None
                        if not quiet and not cleared_spinner and not session.json_output:
                            sys.stdout.write("\r\033[K")
                            sys.stdout.flush()
                            cleared_spinner = True
                        collected_text.append(delta)
                        if on_token:
                            on_token(delta)
                        if not quiet:
                            renderer.feed(delta)

            elif event == "result":
                in_tool_execution = False

    try:
        await read_stream()
        await stderr_task
        await proc.wait()
    except asyncio.CancelledError:
        # ESC/Ctrl+C: don't leave the agy subprocess running in the background
        if collected_text:
            session._partial_turn_response = "".join(collected_text).strip()
        stderr_task.cancel()
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=2)
        except BaseException:
            pass
        if status:
            status.stop()
        renderer.stop()
        raise
    except asyncio.TimeoutError as te:
        stderr_task.cancel()
        try:
            proc.kill()
            await proc.wait()
        except Exception:
            pass
        if status:
            status.stop()
        renderer.stop()
        if not cleared_spinner and not session.json_output:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
        raise RuntimeError(
            f"Cloud model timed out ({te}) — Laya will escalate to local GPU"
        )

    if status:
        status.stop()
    renderer.stop()
    if not cleared_spinner and not session.json_output:
        sys.stdout.write("\r\033[K")
        sys.stdout.flush()

    combined_out = "".join(collected_text).strip()
    err_decoded = "".join(stderr_lines).strip()

    if not combined_out:
        if err_decoded:
            raise RuntimeError(f"Cloud model unreachable: {err_decoded}")
        elif proc.returncode != 0:
            raise RuntimeError(f"Cloud provider returned error code {proc.returncode}")

    return combined_out
