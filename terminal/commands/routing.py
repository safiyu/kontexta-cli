"""Routing and model selection slash commands."""

from __future__ import annotations

import asyncio

from ...config import DEFAULT_CLOUD_MODEL
from ...core.cloud import VALID_THINKING_LEVELS
from .. import say
from ..ui import UI
from . import command


def _cli():
    from .. import cli
    return cli


@command("/auto", group="Models", help="Route every prompt automatically with Laya")
async def _cmd_auto(session, arg, ctx):
    c = _cli()
    session.auto_route = not getattr(session, "auto_route", False)
    session.active_target = "auto" if session.auto_route else "rocm"
    state = "enabled" if session.auto_route else "disabled"
    avg_lat = getattr(session.laya.telemetry, "avg_latency_ms", 32.8) if hasattr(session, "laya") and hasattr(session.laya, "telemetry") else 32.8
    if c.RICH_AVAILABLE and c.console:
        c.console.print(
            f"[cyan]⚡ Laya System 1 auto-routing (:8003) {state} "
            f"(avg {avg_lat:.1f}ms)[/cyan]"
        )
    else:
        say.ok(f"Laya System 1 auto-routing (:8003) {state} (avg {avg_lat:.1f}ms)")


@command("/9000", "/rocm", "/amd", group="Models", help="Use the AMD ROCm model on port 9000")
async def _cmd_9000(session, arg, ctx):
    session.active_target = "9000"
    await asyncio.to_thread(session.refresh_endpoints)
    fn = session.endpoints['9000']['filename']
    say.ok(f"Default target set to AMD ROCm Port 9000 ({fn})")


@command("/9002", "/9001", "/cuda", "/nvidia", group="Models", help="Use the NVIDIA CUDA model on port 9001/9002")
async def _cmd_9002(session, arg, ctx):
    target = session.resolve_target_alias("9001" if (ctx and "/9001" in str(ctx)) else "9002")
    session.active_target = target
    await asyncio.to_thread(session.refresh_endpoints)
    ep = session.get_endpoint(target) if hasattr(session, "get_endpoint") else session.endpoints.get(target, {})
    fn = ep.get('filename') or session.endpoints.get('9002', {}).get('filename') or session.endpoints.get('9001', {}).get('filename') or "model"
    say.ok(f"Default target set to NVIDIA CUDA Port {ep.get('port', target)} ({fn})")


@command("/cloud", "/gemini", "/oauth", group="Models", help="Use Google cloud via OAuth, or /cloud <model-id>")
async def _cmd_cloud(session, arg, ctx):
    clean = arg.strip().strip("[]<>") if arg else ""
    if clean and clean.lower() not in ("id", "model", "model-id", "model_id"):
        session.cloud_model = clean
        if hasattr(session, "active_models") and isinstance(session.active_models, dict):
            session.active_models["cloud"] = clean
        session.active_target = "cloud"
        if hasattr(session, "_invalidate_local_agent"):
            session._invalidate_local_agent()
        session.save_preferences()
        say.ok(f"Cloud model set to {clean} and target switched to CLOUD (saved to prefs).")
    else:
        if arg and arg.strip():
            say.warn(f"Ignoring placeholder '{arg.strip()}'. Using cloud model '{session.cloud_model}'.")
        if not session.cloud_model or session.cloud_model.strip().strip("[]<>").lower() in ("", "id", "model", "model-id", "model_id"):
            session.cloud_model = DEFAULT_CLOUD_MODEL
            session.save_preferences()
        session.active_target = "cloud"
        say.ok(f"Default target set to CLOUD via OAuth ({session.cloud_model})")


@command("/thinking", "/think", group="Models", help="Cloud reasoning effort: low, medium, high, xhigh, or off")
async def _cmd_thinking(session, arg, ctx):
    val = (arg or "").strip().lower()
    if not val:
        cur = getattr(session, "thinking_level", "") or "model default"
        say.ok(f"Cloud thinking level: {cur}")
        say.dim("Usage: /thinking low | medium | high | xhigh | off")
        return
    if val in ("off", "default", "none", "reset"):
        session.thinking_level = ""
        session.save_preferences()
        await session.reset_local_agent()
        say.ok("Cloud thinking level reset to model default.")
        return
    if val not in VALID_THINKING_LEVELS:
        say.warn(f"Unknown thinking level '{val}'. Choose: {', '.join(VALID_THINKING_LEVELS)} | off")
        return
    session.thinking_level = val
    session.save_preferences()
    await session.reset_local_agent()
    say.ok(f"Cloud thinking level set to '{val}' (saved to prefs).")


@command("/model", "/switch", "/shift", "/use", group="Models", help="List local models or switch to one")
async def _cmd_model(session, arg, ctx):
    if not arg:
        session.print_models()
    else:
        await session.switch_model(arg)


@command("/models", group="Models", help="List available models and their status")
async def _cmd_models(session, arg, ctx):
    session.print_models()


@command("/mode", group="Models", help="Switch model by number or id")
async def _cmd_mode(session, arg, ctx):
    if arg:
        await session.switch_model(arg)
    else:
        say.warn("Usage: /mode <# or id>. Type /models to view list.")


@command("/laya", group="Models", help="Show the Laya routing engine details")
async def _cmd_laya(session, arg, ctx):
    perm_tag = f"{UI.GREEN_BOLD}ACTIVE{UI.RST}" if session.use_laya_adaptive_permissions else f"{UI.GRAY}INACTIVE{UI.RST}"
    say.card("Laya System 1 decision engine", [
        ("Backbone", "ModernBERT-large (~421M params, non-autoregressive)"),
        ("Latency", "~33ms"),
        ("Protocol", f"/v1/systemone ({session.laya.endpoint})"),
        ("Adaptive perm", perm_tag),
    ])


@command("/autoshift", "/auto-shift", "/model-shift", "/git-shift", "/gitshift", group="Models", help="Toggle auto-shifting models (fast for git/tools, dense for deep code)")
async def _cmd_autoshift(session, arg, ctx):
    arg_low = arg.lower().strip()
    if arg_low in ("on", "true", "1", "enable"):
        session.auto_shift = True
        session.save_preferences()
        say.ok(f"Auto-shift: ENABLED ({session.fast_git_model} for git/tools, {session.dense_code_model} for deep code)")
    elif arg_low in ("off", "false", "0", "disable"):
        session.auto_shift = False
        session.save_preferences()
        say.ok("Auto-shift: DISABLED (manual model control)")
    elif not arg_low:
        session.auto_shift = not session.auto_shift
        session.save_preferences()
        st = f"ENABLED ({session.fast_git_model} for git, {session.dense_code_model} for deep code)" if session.auto_shift else "DISABLED"
        say.ok(f"Auto-shift: {st}")
    else:
        say.warn("Usage: /autoshift [on|off]")


_cmd_git_shift = _cmd_autoshift
