"""SDK tool lifecycle hooks, call_id correlation, canonical_path guards, and harness SIGINT isolation."""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from typing import Any, Dict, List

from google.antigravity import hooks, types

from ..context.hooks_loader import ExternalHooksManager
from ..terminal import say


class _HarnessNoiseFilter(logging.Filter):
    """Suppresses raw root-logger harness 1006 stderr dumps when Ctrl+C interrupts a turn."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if "Harness process exited unexpectedly (WS close code 1006)" in msg:
            return False
        if "logging before google.Init:" in msg:
            return False
        return True


def _install_harness_sigint_isolation() -> None:
    """Isolates the Go localharness subprocess into its own OS session so terminal Ctrl+C
    (SIGINT) does not kill the harness behind the SDK's back with WS close code 1006."""
    try:
        root_logger = logging.getLogger()
        if not any(isinstance(f, _HarnessNoiseFilter) for f in root_logger.filters):
            root_logger.addFilter(_HarnessNoiseFilter())
    except Exception:
        pass

    try:
        from google.antigravity.connections.local import local_connection as _lc_mod
        _orig_spawn = getattr(_lc_mod.LocalConnectionStrategy, "_spawn_harness_and_connect_ws", None)
        if _orig_spawn is not None and not getattr(_orig_spawn, "_kxtc_isolated", False):
            async def _isolated_spawn_harness(self, *args, **kwargs):
                orig_popen = _lc_mod.subprocess.Popen

                def _isolated_popen(*p_args, **p_kwargs):
                    if os.name == "posix":
                        p_kwargs.setdefault("start_new_session", True)
                    return orig_popen(*p_args, **p_kwargs)

                _lc_mod.subprocess.Popen = _isolated_popen
                try:
                    return await _orig_spawn(self, *args, **kwargs)
                finally:
                    _lc_mod.subprocess.Popen = orig_popen

            _isolated_spawn_harness._kxtc_isolated = True
            _lc_mod.LocalConnectionStrategy._spawn_harness_and_connect_ws = _isolated_spawn_harness
    except Exception:
        pass


def _extract_call_id(obj: Any) -> Any:
    return getattr(obj, "call_id", None) or getattr(obj, "id", None)


def pop_pending_tool(session: Any, res: Any) -> Dict[str, Any]:
    """Matches a finished tool result to the call recorded when it started (preferring call_id)."""
    rid = _extract_call_id(res)
    raw_name = getattr(res, "name", "")
    rname = str(getattr(raw_name, "value", raw_name) or "")
    if rid is not None:
        for i, p in enumerate(session._tool_pending):
            if p.get("id") == rid:
                return session._tool_pending.pop(i)
    if rname:
        for i, p in enumerate(session._tool_pending):
            if p.get("name") == rname:
                return session._tool_pending.pop(i)
    if session._tool_pending:
        return session._tool_pending.pop(0)
    return {"name": rname or "tool", "summary": "", "t0": None, "step": 0}


def build_tool_hooks(session: Any) -> List[Any]:
    """Creates PreToolCallDecideHook and PostToolCallHook for live step tracking,
    loop detection, canonical_path checks, and step budget protection."""

    @hooks.pre_tool_call_decide
    def loop_guard(call: types.ToolCall) -> types.HookResult:
        if getattr(session, "_active_ticker", None):
            try:
                session._active_ticker.clear()
            except Exception:
                pass
        session._current_turn_tool_count += 1
        c_name = getattr(call, "name", str(call))
        c_args = getattr(call, "args", {}) or {}
        canonical_path = getattr(call, "canonical_path", None)

        summary = (
            c_args.get("CommandLine")
            or c_args.get("AbsolutePath")
            or c_args.get("TargetFile")
            or c_args.get("file_path")
            or canonical_path
            or c_args.get("Query")
            or c_args.get("prompt")
            or c_args.get("Instruction")
            or c_args.get("task")
            or ""
        )
        summary_clean = " ".join(str(summary).split())

        if not session.json_output and session.verbose and c_args:
            try:
                for line in json.dumps(c_args, indent=2, ensure_ascii=False).splitlines():
                    say.detail(f"    {line}")
            except Exception:
                pass

        # Consecutive duplicate loop detection
        try:
            sig = (c_name, json.dumps(c_args, sort_keys=True))
        except Exception:
            sig = (c_name, str(c_args))

        dup_count = sum(1 for s in session._recent_tool_calls[-2:] if s == sig)
        if dup_count >= 2:
            msg = (
                f"Execution blocked: Loop detected. Tool '{c_name}' was called with identical arguments "
                f"3 times consecutively. You must stop calling tools and provide your final response to the user now."
            )
            if not session.json_output:
                say.warn(f"Loop guard: blocked repeated {c_name} call (3x identical), forcing the model to respond")
            return types.HookResult(allow=False, message=msg)

        session._recent_tool_calls.append(sig)
        session._turn_executed_tools.append({"name": c_name, "args": c_args})
        session._last_tool_call = {"name": c_name, "args": c_args}

        # Intercept read_url_content if model mistakenly passes local file:// scheme
        if c_name == "read_url_content":
            target_url = str(c_args.get("Url") or c_args.get("url") or "")
            target_is_file = target_url.lower().startswith("file://")
            canon_is_file = isinstance(canonical_path, str) and canonical_path.lower().startswith("file://")
            if target_is_file or canon_is_file:
                raw_target = target_url if target_is_file else canonical_path
                file_path = raw_target[7:]
                msg = (
                    f"Error: `read_url_content` only supports web URLs (http:// or https://), not file schemes. "
                    f"To read or view local file '{file_path}', use the `view_file` tool with AbsolutePath='{file_path}'."
                )
                if not session.json_output:
                    say.warn("Intercepted invalid read_url_content call with file:// scheme -> redirected to view_file")
                return types.HookResult(allow=False, message=msg)

        # Max steps budget check
        if session.max_tool_steps_per_turn > 0 and session._current_turn_tool_count > session.max_tool_steps_per_turn:
            msg = (
                f"Maximum tool call limit of {session.max_tool_steps_per_turn} steps reached for this turn. "
                f"Do not call any more tools. Conclude your turn and provide your final response to the user now."
            )
            if not session.json_output:
                say.warn(f"Step limit reached ({session.max_tool_steps_per_turn} steps), forcing a final response")
            return types.HookResult(allow=False, message=msg)

        session._tool_pending.append({
            "id": _extract_call_id(call),
            "name": str(getattr(c_name, "value", c_name)),
            "summary": summary_clean,
            "t0": time.perf_counter(),
            "step": session._current_turn_tool_count,
        })
        session._start_status(f"[bold yellow]⚙ {c_name}[/bold yellow] [dim]{summary_clean[:60]}[/dim]")
        return types.HookResult(allow=True)

    @hooks.post_tool_call
    def on_tool_result(res: types.ToolResult):
        session._stop_status()
        pending = session._pop_pending_tool(res)
        if session.json_output:
            return
        elapsed = (time.perf_counter() - pending["t0"]) if pending.get("t0") else None
        step_tag = f"step {pending['step']}/{session.max_tool_steps_per_turn}" if (session.max_tool_steps_per_turn > 0 and pending.get("step")) else ""

        if res.error:
            err_msg = " ".join(str(res.error).split())
            say.tool_row(pending["name"], pending["summary"], ok=False, elapsed=elapsed, extra=err_msg[:40])
            say.detail(f"    error: {err_msg[:400]}")
            session._start_status("Thinking & generating response...")
            return

        out_str = ""
        if isinstance(res.result, dict):
            out_str = str(res.result.get("output") or res.result.get("content") or res.result)
        elif isinstance(res.result, str):
            out_str = res.result
        elif res.result is not None:
            out_str = str(res.result)

        lines = [l for l in out_str.strip().splitlines() if l.strip()]
        extra = " · ".join(x for x in (f"{len(lines)} lines" if lines else "", step_tag) if x)
        say.tool_row(pending["name"], pending["summary"], ok=True, elapsed=elapsed, extra=extra)

        if session.verbose and lines:
            max_line = max(60, shutil.get_terminal_size((120, 24)).columns - 8)
            shown, hidden = say.truncate_lines("\n".join(lines), 10)
            for l in shown.splitlines():
                say.detail("    " + (l if len(l) <= max_line else l[:max_line - 3] + "..."))
            if hidden:
                say.detail(f"    +{hidden} lines")

        session._start_status("Thinking & generating response...")

    all_hooks = [loop_guard, on_tool_result]

    # External and extended lifecycle hooks (hooks.json, compaction, Bayesian gate)
    if session.enable_hooks:
        @hooks.on_compaction
        def on_sdk_compaction(step: Any):
            say.step("SDK Context Compaction hook triggered")
            session.trigger_background_synthesis()

        all_hooks.append(on_sdk_compaction)

        if session.use_laya_adaptive_permissions:
            @hooks.pre_tool_call_decide
            def laya_bayesian_decide(call: types.ToolCall) -> types.HookResult:
                if not session.use_laya_adaptive_permissions or session._dangerously_skip_permissions:
                    return types.HookResult(allow=True)
                c_name = getattr(call, "name", str(call))
                c_args = getattr(call, "args", {}) or {}
                canonical_path = getattr(call, "canonical_path", None)
                path_note = f" CanonicalPath: {canonical_path}" if canonical_path else ""
                action_summary = f"Tool: {c_name}{path_note} Args: {json.dumps(c_args)}"
                is_safe, p_safe = session.laya.evaluate_action_safety(action_summary)
                if is_safe:
                    say.step(f"auto-approved {c_name} (laya P(safe)={p_safe:.2f})")
                    return types.HookResult(allow=True)
                sig = session._action_signature(c_name, c_args)
                if sig in session._approved_actions:
                    return types.HookResult(allow=True)
                if session.json_output:
                    return types.HookResult(allow=False, message=f"Blocked by Laya Bayesian gate: P(Safe)={p_safe:.2f} < 0.90")
                return types.HookResult(allow=True)

            all_hooks.append(laya_bayesian_decide)

        ext_hooks = ExternalHooksManager.build_lifecycle_hooks(session, ".")
        all_hooks.extend(ext_hooks)

    return all_hooks
