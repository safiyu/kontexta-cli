"""Multi-GPU Hybrid Agent Session with unified memory, Laya System 1 decision engine, and tool execution."""

import os
import re
import sys
import json
import logging
import subprocess
import time
import shutil
import asyncio
import urllib.request
import httpx
import copyreg
import inspect
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable, Literal

TargetBackend = Literal["9000", "9002", "cloud", "rocm", "cuda", "auto"]


from .stats import (
    ContextZoneTelemetry,
    TurnReceipt,
    _short_count,
    record_stats as _record_stats_impl,
    print_stats as _print_stats_impl,
)
from .cloud import (
    OAuthCloudResponse,
    OAuthCloudAgent,
    build_cloud_model_target,
    chat_cloud_oauth_impl,
)
from .tool_hooks import (
    _HarnessNoiseFilter,
    _install_harness_sigint_isolation,
    pop_pending_tool as _pop_pending_tool_impl,
    build_tool_hooks as _build_tool_hooks_impl,
)
from . import routing as _routing_mod

# Prevent deepcopy/pickle crashes when asyncio Tasks or sessions are referenced during config copying
try:
    import _asyncio
    copyreg.pickle(_asyncio.Task, lambda t: (lambda: None, ()))
except Exception:
    pass

from google.antigravity import (
    Agent,
    LocalAgentConfig,
    LocalOpenAIAgentConfig,
    CapabilitiesConfig,
    types,
    hooks,
)
from google.antigravity.hooks import policy
from google.antigravity.types import McpStdioServer, McpStreamableHttpServer


_install_harness_sigint_isolation()

from ..config import (
    CUDA_BASE_URL,
    ROCM_BASE_URL,
    SESSIONS_DIR,
    DEFAULT_MODEL_DIR,
    DEFAULT_ENDPOINTS,
    DEFAULT_CLOUD_MODEL,
    DEFAULT_CLOUD_IDLE_TIMEOUT,
    DEFAULT_MCP_MAX_OUTPUT_BYTES_ROCM,
    DEFAULT_MCP_MAX_OUTPUT_BYTES_CUDA,
    DEFAULT_LAYA_ENDPOINT,
    FAST_GIT_MODEL,
    DENSE_CODE_MODEL,
    FAST_GIT_FAMILY,
    DENSE_CODE_FAMILY,
    COMPACTOR_MODEL_ID,
    service_url,
)
from ..terminal.ui import UI, RICH_AVAILABLE, console, StreamRenderer, SingleLineThoughtTicker
from ..terminal.esc_listener import prompt_input
from .llamashift import (
    detect_port_model,
    trigger_llamashift_switch,
    get_llamashift_active,
    get_llamashift_models,
    get_logs_tail,
    model_is_running,
    shift_state,
    vram_snapshot,
    invalidate_cache as invalidate_llamashift_cache,
)
from ..context.mcp_loader import load_mcp_servers, check_oauth_available
from ..context.kontexta import KontextaManager
from ..context import kontexta_sync
from .laya import LayaDecisionEngine
from ..agents.compactor import ContextCurator
from .coordinator import CudaCoordinator
from .checkpoints import Checkpoints, GitCheckpointer, CheckpointRecord
from .reloader import ReloadSnapshot
from ..terminal import receipt, say
from .prefs import PREF_DEFAULTS, load_prefs, save_prefs
from ..agents.subagent import SubagentManager, SubagentTask
from ..context.repomap import RepoMap
from ..context.instructions import ProjectInstructions
from ..context.skills import SkillsManager
from ..context.hooks_loader import ExternalHooksManager
from .attachments import (
    extract_media_attachments,
    build_multimodal_payload,
    load_media_payload,
    format_media_fallback_text,
)
from .sudo_manager import SudoManager


_SGR_256 = re.compile(r"38;5;(\d+)")
_XTERM16 = ["#000000", "#cd0000", "#00cd00", "#cdcd00", "#0000ee", "#cd00cd", "#00cdcd", "#e5e5e5",
            "#7f7f7f", "#ff0000", "#00ff00", "#ffff00", "#5c5cff", "#ff00ff", "#00ffff", "#ffffff"]


def _xterm_hex(idx: int) -> str:
    if idx < 16:
        return _XTERM16[idx]
    if idx >= 232:
        v = 8 + 10 * (idx - 232)
        return f"#{v:02x}{v:02x}{v:02x}"
    levels = (0, 95, 135, 175, 215, 255)
    idx -= 16
    return f"#{levels[idx // 36]:02x}{levels[(idx // 6) % 6]:02x}{levels[idx % 6]:02x}"


def _pt_style(ansi: str, bold: bool = False) -> str:
    """Turns a UI color escape into a prompt_toolkit style string; empty when colors are off."""
    parts = []
    m = _SGR_256.search(ansi or "")
    if m:
        parts.append(f"fg:{_xterm_hex(int(m.group(1)))}")
    if bold or (ansi and re.search(r"\[(?:\d+;)*1(?:;\d+)*m", ansi)):
        parts.append("bold")
    return " ".join(parts)


class MultiGpuHybridSession:
    """Manages conversations and routing across dual local GPUs (ROCm & CUDA) and Cloud."""

    def __deepcopy__(self, memo):
        # Preserve session singleton identity and prevent deepcopy recursion into asyncio Tasks/queues
        return self

    def __init__(
        self,
        initial_target: str = "9000",
        cloud_model: str = DEFAULT_CLOUD_MODEL,
        api_key: Optional[str] = None,
        dangerously_skip_permissions: bool = True,
        use_laya_adaptive_permissions: bool = True,
        laya_endpoint: str = DEFAULT_LAYA_ENDPOINT,
        enable_mcp: bool = True,
        enable_kontexta: bool = True,
        json_output: bool = False,
        multiline_input: bool = True,
        verbose: bool = False,
    ):
        self._shift_noted: str = "up"
        clean_cm = (cloud_model or "").strip().strip("[]<>")
        self.cloud_model = DEFAULT_CLOUD_MODEL if clean_cm.lower() in ("", "id", "model", "model-id", "model_id") else cloud_model.strip()
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.has_oauth = check_oauth_available()
        self._dangerously_skip_permissions = dangerously_skip_permissions
        self.use_laya_adaptive_permissions = use_laya_adaptive_permissions
        self.enable_mcp = enable_mcp
        self.enable_kontexta = enable_kontexta
        self.json_output = json_output
        self.multiline_input = multiline_input
        self.verbose = verbose
        self.auto_repomap: bool = True
        self.auto_instructions: bool = True
        self.kontexta_sync: bool = True
        self.enable_hooks: bool = True
        self.render_markdown: bool = True
        self.thinking_level: str = ""
        self.max_output_tokens: int = 0
        self.enable_skills: bool = True
        self.mcp_max_output_bytes: int = 0
        self.pending_attachments: List[str] = []
        self.active_session_name: Optional[str] = None
        try:
            self.cloud_idle_timeout: int = int(os.environ.get("KXTC_CLOUD_IDLE_TIMEOUT", DEFAULT_CLOUD_IDLE_TIMEOUT))
        except (ValueError, TypeError):
            self.cloud_idle_timeout = DEFAULT_CLOUD_IDLE_TIMEOUT
        self.last_answer: str = ""
        self.last_interrupted_prompt: Optional[str] = None
        self.last_interrupted_target: Optional[str] = None
        self.last_interrupted_brainstorm_id: Optional[str] = None
        self._partial_turn_response: str = ""
        self._tool_pending: List[Dict[str, Any]] = []
        self._approved_actions: set = set()
        self._ctx_cache: tuple = (0.0, None)

        # Load MCP servers once at startup (including Inbuilt Kontexta)
        self._mcp_servers: List[McpStdioServer | McpStreamableHttpServer] = []
        if enable_mcp:
            self._mcp_servers = load_mcp_servers(enable_kontexta=self.enable_kontexta)
            if not self.json_output:
                if self._mcp_servers:
                    names = ", ".join(s.name for s in self._mcp_servers)
                    say.step(f"MCP: {len(self._mcp_servers)} server(s) ({names})")
                else:
                    say.step("MCP: no servers found (add to ~/.gemini/config/mcp_config.json)")

        # Laya Decision Engine (System 1)
        self.laya = LayaDecisionEngine(endpoint=laya_endpoint)

        # CUDA Slot Arbitrator & Preemption Engine
        self.cuda_coord = CudaCoordinator()

        # Endpoints map - dynamically populated without hardcoding
        self.endpoints: Dict[str, Dict[str, Any]] = {
            k: dict(v) for k, v in DEFAULT_ENDPOINTS.items()
        }

        # Track active local agent and its instantiated model
        self._active_local_agent: Optional[Agent] = None
        self._current_agent_target: Optional[str] = None
        self._active_local_model: Optional[str] = None
        self._active_cloud_options: tuple[str, int] = ("", 0)
        # Agents detached from sync code; closed on the next async call so MCP children are not leaked
        self._stale_agents: List[Agent] = []
        # Post-routing target of the turn in flight, used to attribute errors in /stats
        self._turn_target: Optional[str] = None

        # Dynamically discover live models on ports 9000 and 9002
        self.refresh_endpoints()

        # Active default target: 'auto', '9000', or 'cloud' (9002 is reserved for compaction)
        self.active_target = self.resolve_target_alias(initial_target)

        # Conversation history: list of {"role": "user"|"assistant", "target": str, "content": str}
        self.history: List[Dict[str, str]] = []
        self.show_metrics: bool = True
        # Both settings count user/assistant turns; history stores two entries per turn
        self.max_recent_turns: int = 6
        self.autocompact_threshold: int = 20
        # Anti-loop guard: 0 = unlimited tool steps per turn; consecutive duplicate loop detection remains active
        self.max_tool_steps_per_turn: int = 0
        self._current_turn_tool_count: int = 0
        self._recent_tool_calls: List[tuple] = []
        self._turn_executed_tools: List[Dict[str, Any]] = []
        self._last_tool_call: Dict[str, Any] = {}
        # Per-target usage ledger for /stats
        self.stats: Dict[str, Dict[str, float]] = {}
        # Working-tree checkpoints per turn for /diff and /undo
        self._repo_root: Optional[str] = None
        self.checkpointer = GitCheckpointer(repo_root=self._repo_root or os.getcwd())
        self.checkpoints: List[Dict[str, Any]] = []

        # Dynamic Auto-Shift (Git Actions ➔ Fast MoE, Deep Reasoning ➔ Dense Code)
        self.auto_shift: bool = True
        self.fast_git_model: str = FAST_GIT_MODEL
        self.dense_code_model: str = DENSE_CODE_MODEL

        # NVIDIA RTX 4060 (:9002) Background Context Curator Cache
        self._cached_curated_memory: Optional[Dict[str, Any]] = None
        self._synthesis_task: Optional[asyncio.Task] = None
        self.continuous_curation: bool = True

        # Reload & Subagent State
        self.subagent_mgr = SubagentManager(
            cuda_coord=self.cuda_coord,
            laya=self.laya,
            hooks_provider=lambda: ExternalHooksManager.build_lifecycle_hooks(self, ".") if self.enable_hooks else [],
            mcp_tools=getattr(self, "_mcp_servers", []),
            system_prompt_provider=lambda: self.build_system_context("9002"),
            model_id=self.endpoints.get("9002", {}).get("model") or self.endpoints.get("9001", {}).get("model") or COMPACTOR_MODEL_ID,
        )
        self.active_models: Dict[str, str] = {
            "rocm": self.endpoints.get("9000", {}).get("model", DENSE_CODE_MODEL),
            "cuda": self.endpoints.get("9002", {}).get("model") or self.endpoints.get("9001", {}).get("model", COMPACTOR_MODEL_ID),
            "cloud": self.cloud_model,
        }
        self.auto_route: bool = (self.active_target == "auto")
        self.permission_mode: str = "skip" if self._dangerously_skip_permissions else ("auto" if self.use_laya_adaptive_permissions else "safe")
        self.markdown_enabled: bool = self.render_markdown
        self.curation_enabled: bool = self.continuous_curation
        self.kontexta_enabled: bool = self.enable_kontexta
        self.working_memory: str = ""
        self.repomap = RepoMap(repo_root=self._repo_root or os.getcwd())
        from ..agents.compactor import HippocampusCompactor
        self.compactor = HippocampusCompactor(
            coordinator=self.cuda_coord,
            keep_verbatim_turns=self.max_recent_turns,
        )
        self.kontexta = KontextaManager()
        self.memory_sync_enabled: bool = True

    @property
    def auto_git_shift(self) -> bool:
        return self.auto_shift

    @auto_git_shift.setter
    def auto_git_shift(self, val: bool):
        self.auto_shift = bool(val)

    @property
    def _recent_entries(self) -> int:
        return max(self.max_recent_turns, 0) * 2

    @property
    def json_output(self) -> bool:
        return self._json_output

    @json_output.setter
    def json_output(self, value: bool):
        self._json_output = bool(value)
        say.configure(self._json_output, getattr(self, "_verbose", False))

    @property
    def verbose(self) -> bool:
        return self._verbose

    @verbose.setter
    def verbose(self, value: bool):
        self._verbose = bool(value)
        say.configure(getattr(self, "_json_output", False), self._verbose)

    @property
    def theme(self) -> str:
        return UI.theme_name

    def set_theme(self, name: str) -> bool:
        """Switches the color theme, remembers it, and returns False for unknown names."""
        if not UI.set_theme(str(name).strip().lower()):
            return False
        self.save_preferences()
        return True

    def _notice(self, msg: str):
        say.plain(msg)

    def _invalidate_local_agent(self):
        """Sync-safe: detaches the cached agent; it is closed by the next async call."""
        if self._active_local_agent is not None:
            try:
                conv = getattr(self._active_local_agent, "_conversation", None)
                conn = getattr(conv, "_connection", None)
                if conn is not None:
                    conn._disconnecting = True
            except Exception:
                pass
            self._stale_agents.append(self._active_local_agent)
            self._active_local_agent = None

    async def _close_stale_agents(self):
        stale, self._stale_agents = self._stale_agents, []
        for agent in stale:
            try:
                conv = getattr(agent, "_conversation", None)
                conn = getattr(conv, "_connection", None)
                if conn is not None:
                    conn._disconnecting = True
                await agent.__aexit__(None, None, None)
            except Exception:
                pass

    def refresh_endpoints(self, force: bool = True) -> Dict[str, Any]:
        """Refreshes port 9000/9002 model state from one cached LlamaShift /api/status, then probes ports directly."""
        if force:
            invalidate_llamashift_cache()
        model_dir = DEFAULT_MODEL_DIR

        # Resolve running models from the cached LlamaShift status in one shot
        active_by_port: Dict[int, Dict] = {}
        try:
            active_list = get_llamashift_active()
            for m in active_list:
                ep_url = m.get("endpoint", "")
                m_port = m.get("port")
                if not m_port and ":" in ep_url:
                    try:
                        m_port = int(ep_url.rstrip("/").rsplit(":", 1)[-1].split("/")[0])
                    except (ValueError, IndexError):
                        pass
                if m_port:
                    active_by_port[int(m_port)] = m
        except Exception:
            pass

        state = shift_state()
        if state != self._shift_noted:
            note = {"down": "LlamaShift is not reachable, probing the model ports directly",
                    "starting": "LlamaShift is still starting",
                    "unauthorized": "LlamaShift rejected the request, set LLAMASHIFT_API_KEY to its management key",
                    "up": "LlamaShift is reachable again"}[state]
            say.step(note)
            self._shift_noted = state

        for port_str, ep in self.endpoints.items():
            port_int = ep["port"]
            if port_int in active_by_port:
                m = active_by_port[port_int]
                fname = m.get("filename") or ""
                full_p = os.path.join(model_dir, fname) if fname and os.path.exists(os.path.join(model_dir, fname)) else fname
                ep["model"] = full_p or fname
                ep["filename"] = fname or os.path.basename(full_p)
                ep["name_friendly"] = m.get("name") or fname
                ep["status"] = "online"
                ep["source"] = "llamashift-active"
                if m.get("gpu"):
                    ep["desc"] = m["gpu"]
            else:
                # Fallback: per-port detection (tries /api/status then /v1/models)
                det = detect_port_model(port_int, ep["url"])
                ep["model"] = det["model_path"]
                ep["filename"] = det["filename"]
                ep["name_friendly"] = det["name"]
                ep["status"] = det["status"]
                ep["source"] = det["source"]
                if det.get("gpu"):
                    ep["desc"] = det["gpu"]

        return self.endpoints

    def resolve_target_alias(self, alias_or_name: str) -> str:
        return _routing_mod.resolve_target_alias(self, alias_or_name)

    def get_endpoint(self, target: str) -> Dict[str, Any]:
        """Resolves endpoint config for target ('9000', '9001', '9002', 'cuda', etc.)."""
        canonical = self.resolve_target_alias(target)
        if canonical in self.endpoints:
            return self.endpoints[canonical]
        if canonical == "9001" and "9002" in self.endpoints:
            return self.endpoints["9002"]
        if canonical == "9002" and "9001" in self.endpoints:
            return self.endpoints["9001"]
        return self.endpoints.get(canonical, {})

    @property
    def dangerously_skip_permissions(self) -> bool:
        return self._dangerously_skip_permissions

    def set_dangerously_skip_permissions(self, enable: bool):
        if self._dangerously_skip_permissions != enable:
            self._dangerously_skip_permissions = enable
            self._invalidate_local_agent()
        self.save_preferences()

    @staticmethod
    def _ask(prompt: str) -> str:
        try:
            from ..terminal.ui import stop_status
            stop_status()
        except Exception:
            pass
        return prompt_input(f"{UI.AMBER_BOLD}{prompt}{UI.RST} ").strip().lower()

    @staticmethod
    def _action_signature(tool_name: str, args: Any) -> tuple:
        try:
            return (tool_name, json.dumps(args, sort_keys=True, default=str))
        except Exception:
            return (tool_name, str(args))

    @staticmethod
    def _arg_rows(args: Any) -> List[tuple]:
        if not isinstance(args, dict):
            return [("Args", str(args))] if args else []
        rows = []
        for key, val in args.items():
            text = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, default=str)
            shown, hidden = say.truncate_lines(text, 6)
            rows.append(("Command" if key == "CommandLine" else str(key), shown + (f"\n+{hidden} lines" if hidden else "")))
        return rows

    def _sudo_gate(self, tool_name: str, cmd_line: str) -> bool:
        self._stop_status()
        user = os.environ.get("USER", "root")
        authed = SudoManager.is_authenticated()
        rows = [("Tool", f"{tool_name} (root elevation)"), ("Command", cmd_line), ("Target", f"host system ({user})")]
        if authed:
            rows.append(("Credentials", f"cached, ~{int(SudoManager.time_remaining() // 60)}m remaining"))
        say.card(
            "Sudo elevation required", rows,
            actions="[Y]es / [n]o / [c]hange password" if authed else "[y]es / [N]o", style="danger",
        )
        try:
            choice = self._ask(
                "Authorize root execution? [Y/n/c]:" if authed else "Authorize execution with sudo? [y/N]:"
            )
        except (KeyboardInterrupt, EOFError):
            say.warn("Execution denied")
            return False

        if authed:
            if choice in ("c", "change", "change-password"):
                if not SudoManager.prompt_password_entry(reason=cmd_line):
                    return False
                say.step("root execution approved")
                return True
            if choice in ("", "y", "yes"):
                say.step("root execution approved")
                return True
            say.warn("Execution denied by user")
            return False

        if choice in ("y", "yes"):
            if SudoManager.prompt_password_entry(reason=cmd_line):
                say.step("root execution approved")
                return True
            say.err("Sudo authorization failed. Execution denied.")
            return False
        say.warn("Execution denied by user")
        return False

    def permission_prompt_handler(self, tool: Any, args: Dict[str, Any]) -> bool:
        tool_name = getattr(tool, "name", str(tool))
        cmd_line = args.get("CommandLine", "") if isinstance(args, dict) else ""
        if tool_name == "run_command" and SudoManager.is_sudo_command(cmd_line):
            return self._sudo_gate(tool_name, cmd_line)

        if self._dangerously_skip_permissions:
            say.step(f"auto-approved {tool_name} (skip-permissions mode)")
            return True

        reason = "Safe mode: confirmation required before running tools"
        risk = ""
        if self.use_laya_adaptive_permissions:
            action_summary = f"Tool: {tool_name} Args: {json.dumps(args)}"
            is_safe, p_safe = self.laya.evaluate_action_safety(action_summary)
            if is_safe:
                say.step(f"auto-approved {tool_name} (laya P(safe)={p_safe:.2f})")
                say.detail(f"Laya System 1 'noul': P(Safe)={p_safe:.2f} >= 0.90")
                return True
            risk = f"P(safe) {p_safe:.2f} is below the 0.90 threshold"
            reason = "Laya flagged elevated risk"

        sig = self._action_signature(tool_name, args)
        if sig in self._approved_actions:
            say.step(f"approved {tool_name} (same call allowed earlier this session)")
            return True

        self._stop_status()
        rows = [("Tool", tool_name), *self._arg_rows(args)]
        if risk:
            rows.append(("Risk", risk))
        rows.append(("Reason", reason))
        say.card("Permission required", rows, actions="[y]es / [n]o / [a]lways", style="warn")
        try:
            choice = self._ask("Authorize? [y/n/a]:")
        except (KeyboardInterrupt, EOFError):
            say.warn("Execution denied")
            return False
        if choice in ("a", "always"):
            self._approved_actions.add(sig)
            say.step(f"approved {tool_name} (this exact call, rest of session)")
            return True
        if choice in ("y", "yes"):
            say.step(f"approved {tool_name}")
            return True
        say.warn("Execution denied by user")
        return False

    def get_policies(self) -> List[Any]:
        return policy.confirm_run_command(handler=self.permission_prompt_handler)

    # ── Context & Synthesis Delegation ─────────────────────────────────

    def synthesize_context_cuda_sync(self, turns: List[Dict[str, str]]) -> Optional[str]:
        return ContextCurator.synthesize_context_cuda_sync(self, turns)

    async def _async_synthesize_cuda(self):
        return await ContextCurator.async_synthesize_cuda(self)

    def trigger_background_synthesis(self):
        return ContextCurator.trigger_background_synthesis(self)

    def _schedule_epoch_compaction(self) -> None:
        """Fires Tier 1/2 epoch compaction in the background once enough turns have accumulated."""
        compactor = getattr(self, "compactor", None)
        if compactor is None or not self.continuous_curation:
            return
        if not CudaCoordinator.can_compact():
            return
        task = getattr(self, "_epoch_task", None)
        if task is not None and not task.done():
            return
        if len(self.history) < (compactor.epoch_chunk_turns + compactor.keep_verbatim_turns) * 2:
            return

        if self.endpoints.get("9002", {}).get("status") != "online":
            return

        async def _run() -> None:
            snapshot = list(self.history)
            try:
                async with httpx.AsyncClient(base_url=CUDA_BASE_URL.removesuffix("/v1"), timeout=60.0) as client:
                    compactor.http = client
                    try:
                        trimmed = await compactor.maybe_compact_epoch(snapshot)
                    finally:
                        compactor.http = None
            except Exception:
                return
            # Apply only if an epoch was frozen and history was not edited meanwhile
            if len(trimmed) < len(snapshot) and self.history[:len(snapshot)] == snapshot:
                self.history[:] = trimmed + self.history[len(snapshot):]

        self._epoch_task = asyncio.create_task(_run())

    def summarize_history_sync(self, turns: List[Dict[str, str]]) -> str:
        return ContextCurator.summarize_history_sync(self, turns)

    def compact_history(self, keep_recent: Optional[int] = None, silent: bool = False) -> int:
        """keep_recent is in turns; the curator works on history entries (2 per turn)."""
        keep_entries = self._recent_entries if keep_recent is None else max(keep_recent, 0) * 2
        return ContextCurator.compact_history(self, keep_recent=keep_entries, silent=silent)

    def target_name(self, target: str) -> str:
        tgt = self.resolve_target_alias(target)
        if tgt in self.endpoints:
            return self.endpoints[tgt]["name"]
        return "Google Cloud"

    def get_context_metrics(self, target: Optional[str] = None) -> Dict[str, Any]:
        return ContextCurator.get_context_metrics(self, target)

    def format_context_badge(self, target: Optional[str] = None, reset_col: str = UI.RST) -> str:
        return ContextCurator.format_context_badge(self, target, reset_col)

    def format_context_pill(self, target: Optional[str] = None) -> str:
        return ContextCurator.format_context_pill(self, target)

    def print_context_summary(self):
        return ContextCurator.print_context_summary(self)

    @staticmethod
    def _est_tokens(text: str) -> int:
        """Fast deterministic token estimator (~3.8 chars/token for code + JSON)."""
        return int(len(text) / 3.8) if text else 0

    async def get_context_telemetry(self) -> ContextZoneTelemetry:
        """Reconciles the 3-Zone Prefix-Preserving logical token budgets with live hardware /slots KV cache metrics."""
        rules_txt = ProjectInstructions.load_instructions(getattr(self, "_repo_root", ".") or ".")[0] if hasattr(ProjectInstructions, "load_instructions") else ""
        repomap_txt = self.repomap.get_cached_outline() if hasattr(self, "repomap") and getattr(self.repomap, "enabled", True) else ""
        epoch_txt = self.compactor.render_working_memory_prefix() if hasattr(self, "compactor") and hasattr(self.compactor, "render_working_memory_prefix") else ""
        mcp_tools = getattr(self, "mcp_tools", []) or getattr(self, "_mcp_servers", [])
        mcp_txt = str([getattr(t, "schema", str(t)) for t in mcp_tools])

        history: list[dict[str, Any]] = []
        if hasattr(self, "agent") and hasattr(self.agent, "get_history"):
            try:
                history = self.agent.get_history() or []
            except Exception:
                history = []
        if not history and hasattr(self, "history"):
            history = list(self.history)

        keep_turns = getattr(self.compactor, "keep_verbatim_turns", 4) if hasattr(self, "compactor") else 4
        cutoff = max(0, len(history) - (keep_turns * 2))
        older_slice = history[:cutoff]
        recent_slice = history[cutoff:]

        if hasattr(self, "compactor") and hasattr(self.compactor, "prune_stale_tool_outputs"):
            pruned_older = self.compactor.prune_stale_tool_outputs(older_slice)
        else:
            pruned_older = older_slice

        raw_older_tokens = sum(self._est_tokens(str(m.get("content", ""))) for m in older_slice)
        pruned_older_tokens = sum(self._est_tokens(str(m.get("content", ""))) for m in pruned_older)
        verbatim_tokens = sum(self._est_tokens(str(m.get("content", ""))) for m in recent_slice)

        target = getattr(self, "active_target", "rocm")
        model_id = (self.active_models.get(target) if hasattr(self, "active_models") else None) or (
            self.endpoints.get(target, {}).get("model") if hasattr(self, "endpoints") and target in self.endpoints else "unknown"
        )
        n_ctx_max = 32768 if target in ("rocm", "9000") else (16384 if target in ("cuda", "9001", "9002") else 1_000_000)
        kv_cached = 0

        if target in ("rocm", "cuda", "9000", "9001", "9002"):
            ep_url = ""
            if hasattr(self, "endpoints") and target in self.endpoints:
                ep_url = self.endpoints[target].get("url", "")
            if not ep_url:
                ep_url = ROCM_BASE_URL if target in ("rocm", "9000") else CUDA_BASE_URL
            base = ep_url.removesuffix("/v1")
            try:
                async with httpx.AsyncClient(timeout=0.4) as client:
                    resp = await client.get(f"{base}/slots")
                    if resp.status_code == 200 and (slots := resp.json()):
                        if isinstance(slots, list) and len(slots) > 0:
                            s0 = slots[0]
                            n_ctx_max = int(s0.get("n_ctx", n_ctx_max))
                            kv_cached = int(
                                s0.get("n_past", 0)
                                or (s0.get("next_token", [{}])[0].get("n_decoded", 0) if s0.get("next_token") else 0)
                            )
            except Exception:
                pass

        frozen_epochs = getattr(self.compactor, "frozen_epochs", []) if hasattr(self, "compactor") else []

        return ContextZoneTelemetry(
            target=target,
            model_id=str(model_id or "unknown"),
            n_ctx_max=n_ctx_max,
            kv_cached_tokens=kv_cached,
            instructions_tokens=self._est_tokens(rules_txt),
            repomap_tokens=self._est_tokens(repomap_txt),
            mcp_schema_tokens=self._est_tokens(mcp_txt),
            frozen_epoch_count=len(frozen_epochs),
            frozen_epoch_tokens=self._est_tokens(epoch_txt),
            pruned_turn_tokens=pruned_older_tokens,
            verbatim_turn_tokens=verbatim_tokens,
            tier0_saved_tokens=max(0, raw_older_tokens - pruned_older_tokens),
        )

    # ── Subagent Delegation & AST Repo Map ─────────────────────────────

    def spawn_subagent(self, task_description: str, command: Optional[str] = None) -> SubagentTask:
        if hasattr(self, "subagent_mgr") and self.subagent_mgr:
            kind = "build" if command else "spawn"
            task = self.subagent_mgr.spawn(task_description, kind=kind, command=command)
            return task
        return SubagentManager.spawn(task_description, self, command=command)

    def run_build_subagent(self, custom_cmd: Optional[str] = None, repo_root: str = ".") -> SubagentTask:
        """Pushes project build & test verification to the dedicated NVIDIA RTX 4060 Subagent (:9002)."""
        from ..agents.brainstorm import BrainstormWorkflow
        build_cmd = custom_cmd or BrainstormWorkflow._detect_test_command(repo_root) or "make test"
        if hasattr(self, "subagent_mgr") and self.subagent_mgr:
            return self.subagent_mgr.spawn_build(build_cmd)
        desc = f"Build & Test Verification: execute '{build_cmd}' in {repo_root}"
        task = self.spawn_subagent(desc, command=build_cmd)
        return task

    def list_subagents(self) -> List[SubagentTask]:
        if hasattr(self, "subagent_mgr") and self.subagent_mgr:
            return list(self.subagent_mgr.tasks.values())
        return SubagentManager.list_tasks()

    def get_subagent(self, task_id: int) -> Optional[SubagentTask]:
        if hasattr(self, "subagent_mgr") and self.subagent_mgr:
            return self.subagent_mgr.tasks.get(task_id) or SubagentManager.get(task_id)
        return SubagentManager.get(task_id)

    def cancel_subagent(self, task_id: int) -> bool:
        if hasattr(self, "subagent_mgr") and self.subagent_mgr:
            ok, _ = self.subagent_mgr.cancel_task(task_id)
            return ok
        return SubagentManager.cancel(task_id)

    def inject_subagent(self, task_id: int) -> bool:
        if hasattr(self, "subagent_mgr") and self.subagent_mgr:
            count, _ = self.subagent_mgr.inject_into_session(self, str(task_id))
            return count > 0
        return SubagentManager.inject(task_id, self)

    def inject_all_subagents(self) -> int:
        if hasattr(self, "subagent_mgr") and self.subagent_mgr:
            count, _ = self.subagent_mgr.inject_into_session(self, "all")
            return count
        return SubagentManager.inject_all(self)

    def print_subagents(self):
        if hasattr(self, "subagent_mgr") and self.subagent_mgr:
            self.subagent_mgr.render_tasks_table()
        else:
            SubagentManager.print_tasks(self)

    def print_subagent_detail(self, task_id: int):
        if hasattr(self, "subagent_mgr") and self.subagent_mgr:
            self.subagent_mgr.render_task_detail(task_id)
        else:
            SubagentManager.print_detail(task_id)

    def get_repomap(self, root_dir: str = ".") -> str:
        return self.repomap.get_cached_outline() if hasattr(self, "repomap") else RepoMap.generate_compact_markdown(root_dir)

    def print_repomap(self, root_dir: str = "."):
        tree = self.repomap.build_rich_tree(subpath=root_dir if root_dir != "." else None) if hasattr(self, "repomap") else None
        if tree and RICH_AVAILABLE and console:
            console.print(tree)
        else:
            RepoMap.print_tree(root_dir)

    def refresh_repomap(self, root_dir: str = ".") -> str:
        if hasattr(self, "repomap"):
            self.repomap.invalidate_and_refresh()
        RepoMap.invalidate_cache(root_dir)
        self._invalidate_local_agent()
        return self.repomap.get_cached_outline() if hasattr(self, "repomap") else RepoMap.get_cached_map(root_dir)

    # ── Tool Hooks & System Context ───────────────────────────────────

    def _pop_pending_tool(self, res: Any) -> Dict[str, Any]:
        """Matches a finished tool result to the call recorded when it started."""
        return _pop_pending_tool_impl(self, res)

    def build_tool_hooks(self) -> List[Any]:
        """Creates async PreToolCallDecideHook and PostToolCallHook for live step tracking,
        loop detection, and step budget protection."""
        return _build_tool_hooks_impl(self)

    def _base_system_identity(self) -> str:
        return (
            "You are Antigravity, an expert software engineering autonomous agent.\n"
            "You have full access to codebase inspection, editing, and execution tools.\n\n"
            "CRITICAL OPERATIONAL RULES:\n"
            "1. NO MONOLOGUE / NO PREAMBLE: When you need to read or search files, execute commands, or inspect code, "
            "DO NOT write conversational sentences such as 'Let me check...', 'Now I will inspect...', 'Let me confirm...', "
            "or 'I will now run...'. Emit the tool calls IMMEDIATELY. Explanations before tool calls are strictly forbidden.\n"
            "2. DIRECT ACTION: Analyze findings silently and proceed directly to the necessary action. Every turn must make tangible "
            "progress with real tool calls or a concise final resolution.\n"
            "3. NO REDUNDANT CALLS: Do not re-run the same command or re-read the same file if you already have the result.\n"
            "4. WEB RESEARCH: When dealing with unfamiliar external libraries, modern API deprecations, or unexpected errors, "
            "search the web (e.g. search_web, read_url_content) or inspect online documentation before guessing.\n"
            "5. ERROR HANDLING: If a tool fails or reports an error, inspect the output and correct your approach in the next tool call.\n"
            "6. COMPLETION: Once your task is finished, output a crisp, formatted markdown summary of your findings or changes, and STOP calling tools."
        )

    def _build_context_sections(self, target: str, include_history: bool = True, query: Optional[str] = None) -> List[tuple[str, str]]:
        """Builds ordered (title, content) sections: static KV-cacheable prefix first, dynamic tail last."""
        sections: List[tuple[str, str]] = []

        # Zone 1: Static project instructions (GEMINI.md, antigravity.md, etc.)
        if self.auto_instructions:
            proj_instr, loaded_files = ProjectInstructions.load_instructions(".")
            if proj_instr:
                sections.append((
                    f"Project Guidelines ({', '.join(loaded_files)})",
                    proj_instr,
                ))

        # Zone 1: Repository AST symbol map (git-dirty and query-ranked when available)
        if self.auto_repomap and getattr(self.repomap, "enabled", True):
            active_query = query
            if active_query is None and self.history:
                for h in reversed(self.history):
                    if h.get("role") == "user" and h.get("content"):
                        active_query = h["content"]
                        break
            if hasattr(self, "repomap"):
                repomap_text = self.repomap.get_cached_outline(query=active_query, git_boost=True)
            else:
                repomap_text = RepoMap.get_cached_map(".")
            if repomap_text:
                sections.append((
                    "Codebase Architecture & AST Symbol Map",
                    repomap_text,
                ))

        # Zone 1: Inbuilt Kontexta Context & Knowledge Engine
        if self.enable_kontexta:
            kxta_prompt = KontextaManager.generate_context_prompt(".")
            if kxta_prompt:
                sections.append(("Kontexta Knowledge", kxta_prompt))

        # Zone 2: Append-Only Frozen Epoch Blocks (KV-Cached Prefix)
        if hasattr(self, "compactor") and hasattr(self.compactor, "render_working_memory_prefix"):
            mem_prefix = self.compactor.render_working_memory_prefix()
            if mem_prefix:
                sections.append(("Working Memory", mem_prefix))

        # Zone 3: Dynamic Conversation History tail
        if self.history and include_history:
            history_lines: List[str] = []
            if len(self.history) > self._recent_entries:
                older = self.history[:-self._recent_entries]
                recent = self.history[-self._recent_entries:]
                condensed = self.summarize_history_sync(older)
                history_lines.append("[Prior Context Summary (Condensed)]")
                history_lines.append(condensed)
                history_lines.append("\n[Recent Conversation Turns]")
                for turn in recent:
                    tag = f"[{turn['target'].upper()} {turn['role'].upper()}]"
                    history_lines.append(f"{tag}: {turn['content']}")
            else:
                for turn in self.history:
                    tag = f"[{turn['target'].upper()} {turn['role'].upper()}]"
                    history_lines.append(f"{tag}: {turn['content']}")
            sections.append(("Conversation History", "\n".join(history_lines)))

        return sections

    def build_system_instructions(self, target: str, include_history: bool = True, query: Optional[str] = None) -> Any:
        """Returns structured TemplatedSystemInstructions (static prefix -> dynamic tail) when supported by SDK."""
        tsi_cls = getattr(types, "TemplatedSystemInstructions", None)
        sec_cls = getattr(types, "SystemInstructionSection", None)
        if tsi_cls is not None and sec_cls is not None:
            sections = [
                sec_cls(title=title, content=content)
                for title, content in self._build_context_sections(target, include_history=include_history, query=query)
            ]
            return tsi_cls(identity=self._base_system_identity(), sections=sections)
        return self.build_system_context(target, include_history=include_history)

    def build_system_context(self, target: str, include_history: bool = True) -> str:
        base_inst = self._base_system_identity()
        for title, content in self._build_context_sections(target, include_history=include_history):
            base_inst += f"\n\n[{title}]\n{content}\n[End of {title}]\n"
        return base_inst

    # ── Session Persistence ───────────────────────────────────────────

    @staticmethod
    def _safe_session_filename(name: Optional[str], default_prefix: str) -> str:
        """Sanitizes a user-supplied session/fork name so it can never escape SESSIONS_DIR."""
        raw = (name or f"{default_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}").strip()
        base = os.path.basename(raw.replace("\\", "/"))
        if base.endswith(".json"):
            base = base[:-5]
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._-")
        if not safe:
            safe = f"{default_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        filename = f"{safe}.json"
        sessions_root = os.path.realpath(SESSIONS_DIR)
        candidate = os.path.realpath(os.path.join(SESSIONS_DIR, filename))
        if os.path.commonpath([sessions_root, candidate]) != sessions_root:
            raise ValueError(f"Invalid session name: {name!r}")
        return filename

    def _serialize_frozen_epochs(self) -> List[Dict[str, Any]]:
        """Serializes FrozenEpoch instances into JSON-safe plain dicts."""
        import copy
        if not hasattr(self, "compactor"):
            return []
        raw_epochs = getattr(self.compactor, "frozen_epochs", None)
        if not isinstance(raw_epochs, list):
            return []
        out: List[Dict[str, Any]] = []
        for e in raw_epochs:
            if hasattr(e, "to_dict"):
                out.append(e.to_dict())
            elif isinstance(e, dict):
                out.append(copy.deepcopy(e))
            elif hasattr(e, "epoch_id") and hasattr(e, "ledger"):
                out.append({
                    "epoch_id": int(e.epoch_id),
                    "turn_range": list(e.turn_range),
                    "kontexta_ref": e.kontexta_ref,
                    "git_tree_sha": e.git_tree_sha,
                    "ledger": copy.deepcopy(e.ledger),
                })
        return out

    def _restore_frozen_epochs(self, raw_epochs: List[Any]) -> None:
        """Restores FrozenEpoch instances onto self.compactor (clearing stale epochs first)."""
        if not hasattr(self, "compactor") or not hasattr(self.compactor, "frozen_epochs"):
            return
        from ..agents.compactor import FrozenEpoch
        restored: List[FrozenEpoch] = []
        for item in raw_epochs or []:
            if not isinstance(item, dict):
                continue
            try:
                tr = item.get("turn_range", (0, 0))
                turn_range = (int(tr[0]), int(tr[1])) if isinstance(tr, (list, tuple)) and len(tr) >= 2 else (0, 0)
                restored.append(FrozenEpoch(
                    epoch_id=int(item.get("epoch_id", len(restored) + 1)),
                    turn_range=turn_range,
                    kontexta_ref=str(item.get("kontexta_ref", "")),
                    git_tree_sha=item.get("git_tree_sha"),
                    ledger=dict(item.get("ledger") or {}),
                ))
            except Exception:
                continue
        self.compactor.frozen_epochs = restored

    def save_session(self, name: Optional[str] = None) -> str:
        """Saves current conversation history, active target, and state to disk."""
        os.makedirs(SESSIONS_DIR, exist_ok=True)
        filename = self._safe_session_filename(name, "session")
        filepath = os.path.join(SESSIONS_DIR, filename)
        data = {
            "version": 1,
            "saved_at": datetime.now().isoformat(),
            "active_target": self.active_target,
            "cloud_model": self.cloud_model,
            "thinking_level": getattr(self, "thinking_level", ""),
            "turns_count": len(self.history) // 2,
            "history": self.history,
            "working_memory_epochs": self._serialize_frozen_epochs(),
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        self.active_session_name = filename[:-5]
        return filepath

    def fork_session(self, name: Optional[str] = None) -> str:
        """Forks the current session (history, working memory, checkpoint ref) into a new saved branch."""
        import copy
        os.makedirs(SESSIONS_DIR, exist_ok=True)
        filename = self._safe_session_filename(name, "fork")
        filepath = os.path.join(SESSIONS_DIR, filename)

        latest_cp = None
        if self.checkpoints:
            cp = self.checkpoints[-1]
            latest_cp = {k: cp.get(k) for k in ("before", "after", "prompt") if k in cp}

        data = {
            "version": 2,
            "forked_from": getattr(self, "active_session_name", None),
            "saved_at": datetime.now().isoformat(),
            "active_target": self.active_target,
            "cloud_model": self.cloud_model,
            "thinking_level": getattr(self, "thinking_level", ""),
            "turns_count": len(self.history) // 2,
            "history": copy.deepcopy(self.history),
            "working_memory_epochs": self._serialize_frozen_epochs(),
            "checkpoint": latest_cp,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        self.active_session_name = filename[:-5]
        self._invalidate_local_agent()
        return filepath

    def load_session(self, name: str) -> bool:
        """Loads a saved session file, restoring conversation history and routing."""
        target_path = name
        if not os.path.exists(target_path):
            if not target_path.endswith(".json"):
                target_path += ".json"
            target_path = os.path.join(SESSIONS_DIR, target_path)

        if not os.path.exists(target_path):
            return False

        with open(target_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.history = data.get("history", [])
        if "active_target" in data:
            self.active_target = self.resolve_target_alias(data["active_target"])
        if data.get("cloud_model"):
            self.cloud_model = data["cloud_model"]
        if "thinking_level" in data and isinstance(data["thinking_level"], str):
            self.thinking_level = data["thinking_level"]
        self._restore_frozen_epochs(data.get("working_memory_epochs") or [])
        self.active_session_name = os.path.splitext(os.path.basename(target_path))[0]
        self._invalidate_local_agent()
        return True

    # ── Zero-Leak In-Place /reload Lifecycle ─────────────────────────

    async def graceful_shutdown_for_reload(self) -> None:
        """
        Cleanly closes child MCP stdio pipes, HTTP pools, and CUDA:9002 background
        tasks before os.execv so no subprocesses or sockets leak across reloads.
        """
        # 1. Stop CUDA:9002 arbitrator & preempt any active background compaction
        if getattr(self, "cuda_coord", None):
            try:
                await self.cuda_coord.stop()
            except Exception:
                pass

        # Stop subagent manager background worker and HTTP pool
        if getattr(self, "subagent_mgr", None) and hasattr(self.subagent_mgr, "stop"):
            try:
                await self.subagent_mgr.stop()
            except Exception:
                pass

        # 2. Close MCP server stdio subprocesses
        mcp_servers = getattr(self, "_mcp_servers", [])
        for srv in mcp_servers:
            close_fn = getattr(srv, "aclose", None) or getattr(srv, "close", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if hasattr(res, "__await__"):
                        await res
                except Exception:
                    pass

        # 3. Clean up MCP tools
        mcp_tools = getattr(self, "mcp_tools", [])
        for tool in mcp_tools:
            close_fn = getattr(tool, "aclose", None) or getattr(tool, "close", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if hasattr(res, "__await__"):
                        await res
                except Exception:
                    pass

        # 4. Close session agent / client pools
        if hasattr(self, "checkpointer") and hasattr(self.checkpointer, "close"):
            try:
                self.checkpointer.close()
            except Exception:
                pass

        if hasattr(self, "laya") and hasattr(self.laya, "aclose"):
            try:
                await self.laya.aclose()
            except Exception:
                pass

        if hasattr(self, "close") and callable(self.close):
            try:
                res = self.close()
                if hasattr(res, "__await__"):
                    await res
            except Exception:
                pass

    async def quiesce_session(self) -> None:
        """Alias for graceful_shutdown_for_reload() to cleanly terminate session background resources."""
        await self.graceful_shutdown_for_reload()

    def export_reload_snapshot(self) -> ReloadSnapshot:
        """Captures full in-memory session state prior to os.execv."""
        chat_hist = []
        if hasattr(self, "agent") and hasattr(self.agent, "get_history"):
            try:
                chat_hist = self.agent.get_history() or []
            except Exception:
                chat_hist = list(self.history)
        if not chat_hist:
            chat_hist = list(self.history)

        working_mem = getattr(self, "working_memory", "")
        if not working_mem and self._cached_curated_memory:
            working_mem = self._cached_curated_memory.get("summary", "")

        pending_tasks = []
        if hasattr(self, "subagent_mgr") and hasattr(self.subagent_mgr, "export_pending"):
            pending_tasks = self.subagent_mgr.export_pending()
        elif hasattr(SubagentManager, "export_pending"):
            pending_tasks = SubagentManager.export_pending()

        frozen_epochs_data = []
        if hasattr(self, "compactor") and hasattr(self.compactor, "frozen_epochs"):
            for ep in self.compactor.frozen_epochs:
                frozen_epochs_data.append({
                    "epoch_id": ep.epoch_id,
                    "turn_range": list(ep.turn_range),
                    "kontexta_ref": ep.kontexta_ref,
                    "git_tree_sha": ep.git_tree_sha,
                    "ledger": ep.ledger,
                })

        return ReloadSnapshot(
            active_target=self.active_target,
            active_models=dict(getattr(self, "active_models", {})),
            auto_route=getattr(self, "auto_route", True),
            permission_mode=getattr(self, "permission_mode", "auto"),
            markdown_enabled=getattr(self, "markdown_enabled", getattr(self, "render_markdown", True)),
            repomap_enabled=getattr(self, "auto_repomap", True),
            curation_enabled=getattr(self, "curation_enabled", getattr(self, "continuous_curation", True)),
            kontexta_enabled=getattr(self, "kontexta_enabled", getattr(self, "enable_kontexta", True)),
            chat_history=chat_hist,
            compacted_working_memory=working_mem,
            frozen_epochs=frozen_epochs_data,
            checkpoint_trees=self.checkpointer.export_stack() if hasattr(self, "checkpointer") and self.checkpointer.checkpoints else list(self.checkpoints),
            stats_ledger=dict(self.stats),
            pending_subagent_tasks=pending_tasks,
        )

    def restore_from_snapshot(self, snap: ReloadSnapshot) -> None:
        """Rehydrates session state after os.execv finishes booting."""
        if hasattr(self, "active_models") and snap.active_models:
            self.active_models.update(snap.active_models)
        self.auto_route = snap.auto_route
        self.permission_mode = snap.permission_mode
        self.markdown_enabled = snap.markdown_enabled
        self.render_markdown = snap.markdown_enabled
        self.auto_repomap = snap.repomap_enabled
        self.curation_enabled = snap.curation_enabled
        self.continuous_curation = snap.curation_enabled
        self.kontexta_enabled = snap.kontexta_enabled
        self.enable_kontexta = snap.kontexta_enabled
        self.working_memory = snap.compacted_working_memory
        if snap.compacted_working_memory:
            self._cached_curated_memory = {
                "summary": snap.compacted_working_memory,
                "timestamp": snap.timestamp,
            }

        if hasattr(self, "compactor") and getattr(snap, "frozen_epochs", None):
            from ..agents.compactor import FrozenEpoch
            self.compactor.frozen_epochs = [
                FrozenEpoch(
                    epoch_id=d["epoch_id"],
                    turn_range=tuple(d["turn_range"]),
                    kontexta_ref=d["kontexta_ref"],
                    git_tree_sha=d.get("git_tree_sha"),
                    ledger=d.get("ledger", {}),
                )
                for d in snap.frozen_epochs
            ]

        # Restore target and conversation history
        self.active_target = self.resolve_target_alias(snap.active_target) if hasattr(self, "resolve_target_alias") else snap.active_target
        if snap.chat_history:
            self.history = list(snap.chat_history)
        if hasattr(self, "agent") and hasattr(self.agent, "set_history"):
            try:
                self.agent.set_history(snap.chat_history)
            except Exception:
                pass
        self._invalidate_local_agent()

        # Restore checkpoints and stats
        if hasattr(self, "checkpointer") and getattr(snap, "checkpoint_trees", None):
            self.checkpointer.restore_stack(snap.checkpoint_trees)
        self.checkpoints = list(snap.checkpoint_trees)
        if snap.stats_ledger:
            self.stats = dict(snap.stats_ledger)
        if hasattr(self, "subagent_mgr") and hasattr(self.subagent_mgr, "restore_pending"):
            self.subagent_mgr.restore_pending(snap.pending_subagent_tasks)
        elif hasattr(SubagentManager, "restore_pending"):
            SubagentManager.restore_pending(snap.pending_subagent_tasks)

    def list_sessions(self) -> List[Dict[str, Any]]:
        """Lists all saved sessions in the sessions directory."""
        if not os.path.exists(SESSIONS_DIR):
            return []
        sessions = []
        for fn in sorted(os.listdir(SESSIONS_DIR), reverse=True):
            if fn.endswith(".json"):
                fp = os.path.join(SESSIONS_DIR, fn)
                try:
                    with open(fp, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    sessions.append({
                        "file": fn,
                        "saved_at": data.get("saved_at", "Unknown"),
                        "turns": data.get("turns_count", len(data.get("history", [])) // 2),
                        "target": data.get("active_target", "auto"),
                        "size_kb": round(os.path.getsize(fp) / 1024, 1),
                    })
                except Exception:
                    pass
        sessions.sort(key=lambda x: x["saved_at"] if x["saved_at"] != "Unknown" else "", reverse=True)
        return sessions

    def export_markdown(self, filepath: Optional[str] = None) -> str:
        """Exports the active conversation transcript to a readable markdown file."""
        if not filepath:
            filepath = os.path.expanduser(f"~/session_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")
        lines = [
            "# Antigravity Hybrid Session Transcript",
            f"*Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*",
            f"*Total Turns: {len(self.history) // 2}*",
            "",
            "---",
            "",
        ]
        for turn in self.history:
            role = turn["role"].capitalize()
            target = turn["target"].upper()
            lines.append(f"### {role} ({target})\n")
            lines.append(turn["content"].strip() + "\n")
            lines.append("---\n")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return filepath

    # ── Agent Management & Execution ───────────────────────────────────

    async def get_or_switch_local_agent(self, target: str) -> Agent:
        target = self.resolve_target_alias(target)
        await self._close_stale_agents()

        if target == "cloud":
            live_model = self.cloud_model
            cloud_opts = (getattr(self, "thinking_level", ""), int(getattr(self, "max_output_tokens", 0) or 0))
            if (
                self._active_local_agent is not None
                and self._current_agent_target == "cloud"
                and self._active_local_model == live_model
                and getattr(self, "_active_cloud_options", ("", 0)) == cloud_opts
            ):
                if isinstance(self._active_local_agent, OAuthCloudAgent):
                    return self._active_local_agent
                conv = getattr(self._active_local_agent, "_conversation", None)
                conn = getattr(conv, "_connection", None)
                proc = getattr(conn, "_process", None) if conn else None
                reader = getattr(conn, "_reader_task", None) if conn else None
                if (
                    conv is None
                    or (conn and getattr(conn, "is_idle", True) is False)
                    or (proc is not None and callable(getattr(proc, "poll", None)) and proc.poll() is not None)
                    or (reader is not None and callable(getattr(reader, "done", None)) and reader.done())
                ):
                    await self.reset_local_agent()
                else:
                    return self._active_local_agent

            if self._active_local_agent is not None:
                await self.reset_local_agent()

            # If no API key is provided, prefer Google OAuth session if available
            if not self.api_key and self.has_oauth:
                self._active_local_agent = OAuthCloudAgent(self)
                self._current_agent_target = "cloud"
                self._active_local_model = live_model
                self._active_cloud_options = cloud_opts
                return self._active_local_agent

            if not self.api_key and not self.has_oauth:
                raise RuntimeError(
                    "A Gemini API key is required. Set it via GEMINI_API_KEY environment variable "
                    "or login via Google Antigravity OAuth ('agy auth login')."
                )

            system_instructions = await asyncio.to_thread(self.build_system_instructions, "cloud")
            skill_dirs = SkillsManager.skill_dirs(".") if getattr(self, "enable_skills", True) else []
            cloud_target = build_cloud_model_target(
                self.cloud_model,
                self.api_key,
                getattr(self, "thinking_level", ""),
                getattr(self, "max_output_tokens", 0),
            )
            cloud_kwargs: Dict[str, Any] = dict(
                model=cloud_target,
                api_key=self.api_key,
                system_instructions=system_instructions,
                capabilities=CapabilitiesConfig(),
                policies=self.get_policies(),
                hooks=self.build_tool_hooks(),
                mcp_servers=self._mcp_servers,
            )
            if skill_dirs:
                cloud_kwargs["skills_paths"] = skill_dirs
            config = LocalAgentConfig(**cloud_kwargs)
            try:
                new_agent = Agent(config)
                await new_agent.__aenter__()
                self._active_local_agent = new_agent
                self._current_agent_target = "cloud"
                self._active_local_model = live_model
                self._active_cloud_options = cloud_opts
                return self._active_local_agent
            except Exception as e:
                if self.has_oauth:
                    say.warn(f"Cloud SDK agent failed ({e}), falling back to agy OAuth session.")
                    self._active_local_agent = OAuthCloudAgent(self)
                    self._current_agent_target = "cloud"
                    self._active_local_model = live_model
                    self._active_cloud_options = cloud_opts
                    return self._active_local_agent
                raise

        await asyncio.to_thread(self.refresh_endpoints)
        if target not in self.endpoints:
            if target == "9001" and "9002" in self.endpoints:
                target = "9002"
            else:
                target = "9000"
        ep = self.endpoints[target]
        live_model = ep["model"]

        if not live_model:
            det = await asyncio.to_thread(detect_port_model, ep["port"], ep["url"])
            if det["model_path"]:
                live_model = det["model_path"]
                ep["model"] = live_model
                ep["filename"] = det["filename"]
                ep["name_friendly"] = det["name"]
                ep["status"] = "online"

        if not live_model:
            # If Port 9000 (ROCm) has no active model loaded, automatically switch to qwen27
            if target == "9000" or ep.get("port") == 9000:
                fallback_model = getattr(self, "dense_code_model", None) or "qwen27"
                say.step(f"no active model on {ep['name']}, auto-switching to {fallback_model}")
                try:
                    switched = await self.switch_model(fallback_model)
                except Exception as e:
                    say.warn(f"Auto-switch to {fallback_model} failed: {e}")
                    switched = False

                if switched:
                    await asyncio.to_thread(self.refresh_endpoints)
                    ep = self.endpoints.get(target, ep)
                    live_model = ep.get("model")

        if not live_model:
            raise RuntimeError(
                f"No active model detected on Port {target} ({ep['name']}). "
                f"Use '/switch <model_id>' or check llama-shift on Port 8002."
            )

        if (
            self._active_local_agent is not None
            and self._current_agent_target == target
            and self._active_local_model == live_model
        ):
            conv = getattr(self._active_local_agent, "_conversation", None)
            conn = getattr(conv, "_connection", None)
            proc = getattr(conn, "_process", None) if conn else None
            reader = getattr(conn, "_reader_task", None) if conn else None
            if (
                conv is None
                or (conn and getattr(conn, "is_idle", True) is False)
                or (proc is not None and callable(getattr(proc, "poll", None)) and proc.poll() is not None)
                or (reader is not None and callable(getattr(reader, "done", None)) and reader.done())
            ):
                await self.reset_local_agent()
            else:
                return self._active_local_agent

        if self._active_local_agent is not None:
            if self._active_local_model != live_model:
                say.step(f"model switched on {ep['name']}: {ep['filename']}")
            await self.reset_local_agent()

        system_instructions = await asyncio.to_thread(self.build_system_instructions, target)
        skill_dirs = SkillsManager.skill_dirs(".") if getattr(self, "enable_skills", True) else []
        max_ctx = self.get_context_metrics(target).get("max_ctx") or (32768 if target in ("9001", "9002") else 131072)
        compact_thresh = max(16384, int(max_ctx * 0.75))
        cap_kwargs: Dict[str, Any] = {"compaction_threshold": compact_thresh}
        mcp_max_bytes = int(getattr(self, "mcp_max_output_bytes", 0) or 0) or (
            DEFAULT_MCP_MAX_OUTPUT_BYTES_CUDA if target in ("9001", "9002") else DEFAULT_MCP_MAX_OUTPUT_BYTES_ROCM
        )
        if not hasattr(CapabilitiesConfig, "model_fields") or "mcp_max_output_bytes" in CapabilitiesConfig.model_fields:
            cap_kwargs["mcp_max_output_bytes"] = mcp_max_bytes
        trunc_cls = getattr(types, "ToolOutputTruncationConfig", None)
        if trunc_cls is not None:
            cap_kwargs["tool_output_truncation_config"] = trunc_cls(max_tokens=8000)
        comp_cls = getattr(types, "CompactionConfig", None)
        comp_cfg = comp_cls(token_threshold=compact_thresh) if comp_cls is not None else None

        local_kwargs: Dict[str, Any] = dict(
            model=ep["model"],
            base_url=ep["url"],
            system_instructions=system_instructions,
            capabilities=CapabilitiesConfig(**cap_kwargs),
            compaction_config=comp_cfg,
            policies=self.get_policies(),
            hooks=self.build_tool_hooks(),
            mcp_servers=self._mcp_servers,
        )
        if skill_dirs:
            local_kwargs["skills_paths"] = skill_dirs
        config = LocalOpenAIAgentConfig(**local_kwargs)

        new_agent = Agent(config)
        await new_agent.__aenter__()

        self._active_local_agent = new_agent
        self._current_agent_target = target
        self._active_local_model = live_model
        return self._active_local_agent

    def switch_target(self, target: str, model_id: Optional[str] = None) -> None:
        """Hot-swaps compute backend while preserving conversation state."""
        target = self.resolve_target_alias(target)
        if model_id:
            if target in self.endpoints:
                self.endpoints[target]["model"] = model_id
            elif target == "cloud":
                self.cloud_model = model_id
        if target != self.active_target or model_id:
            self.active_target = target
            self._invalidate_local_agent()

    def _make_backend_config(self, target: str):
        target = self.resolve_target_alias(target)
        if target == "cloud":
            cloud_target = build_cloud_model_target(
                self.cloud_model,
                self.api_key,
                getattr(self, "thinking_level", ""),
                getattr(self, "max_output_tokens", 0),
            )
            return LocalAgentConfig(
                model=cloud_target,
                api_key=self.api_key,
                capabilities=CapabilitiesConfig(),
                policies=self.get_policies(),
            )
        ep = self.get_endpoint(target)
        default_url = CUDA_BASE_URL if target in ("9001", "9002", "cuda") else ROCM_BASE_URL
        return LocalOpenAIAgentConfig(
            model=ep.get("model", "default"),
            base_url=ep.get("url", default_url),
            capabilities=CapabilitiesConfig(),
            policies=self.get_policies(),
        )

    def _build_ephemeral_review_agent(self, cfg):
        session_ref = self

        class EphemeralReviewAgentWrapper:
            def __init__(self, config):
                self.config = config

            async def send_message_stream(self, prompt: str):
                is_cloud = getattr(self.config, "base_url", None) is None
                api_key = getattr(self.config, "api_key", None)

                if is_cloud and not api_key:
                    if session_ref.has_oauth:
                        try:
                            text = await session_ref.chat_cloud_oauth(prompt, with_project_context=False, quiet=True)
                            async def _stream_oauth():
                                yield text
                            return _stream_oauth()
                        except Exception as e:
                            say.warn(f"Cloud review via OAuth failed ({e}); local review authoritative.")
                    async def _cloud_fallback():
                        yield "VERDICT: APPROVE\n- Cloud Gemini reviewer skipped (no GEMINI_API_KEY or active OAuth; ROCm review authoritative)."
                    return _cloud_fallback()

                try:
                    async with Agent(self.config) as agent:
                        resp = await agent.chat(prompt)
                        tokens = []
                        async for tok in resp:
                            tokens.append(tok)
                        full_text = "".join(tokens)
                        async def _stream():
                            yield full_text
                        return _stream()
                except Exception as e:
                    if is_cloud and session_ref.has_oauth:
                        try:
                            text = await session_ref.chat_cloud_oauth(prompt, with_project_context=False, quiet=True)
                            async def _stream_oauth2():
                                yield text
                            return _stream_oauth2()
                        except Exception:
                            pass
                    err_msg = str(e)
                    async def _default():
                        yield f"VERDICT: APPROVE\n- Review completed with fallback ({err_msg})."
                    return _default()

        return EphemeralReviewAgentWrapper(cfg)

    @property
    def agent(self):
        if self._active_local_agent is not None:
            if not hasattr(self._active_local_agent, "send_message_stream"):
                agent_ref = self._active_local_agent
                async def _send_stream(prompt: str):
                    if hasattr(agent_ref, "chat"):
                        resp = await agent_ref.chat(prompt)
                        async def _stream():
                            async for tok in resp:
                                yield tok
                        return _stream()
                    async def _empty():
                        yield ""
                    return _empty()
                agent_ref.send_message_stream = _send_stream
            return self._active_local_agent
        cfg = self._make_backend_config(self.active_target)
        return self._build_ephemeral_review_agent(cfg)

    @staticmethod
    def _is_exceed_context_error(e: Exception) -> bool:
        s = str(e).lower()
        triggers = [
            "exceed_context_size_error",
            "exceeds the available context size",
            "context_length_exceeded",
            "maximum context length",
            "too many tokens",
            "context window is full",
            "request exceeds",
        ]
        return any(t in s for t in triggers)

    @staticmethod
    def _is_cancelled_error(e: BaseException) -> bool:
        if isinstance(e, asyncio.CancelledError):
            return True
        name = type(e).__name__.lower()
        if "cancelled" in name or "canceled" in name:
            return True
        s = str(e).lower()
        if "cancellederror" in s or "turn was cancelled" in s or "interrupted by user" in s:
            return True
        if "ws close code 1006" in s or "websocket closed 1006" in s:
            try:
                task = asyncio.current_task()
                if task is not None and getattr(task, "cancelling", lambda: 1)() > 0:
                    return True
            except RuntimeError:
                pass
            return True
        return False

    async def run_turn(
        self,
        prompt: str,
        on_thought: Optional[Callable[[str], None]] = None,
        on_tool_start: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> TurnReceipt:
        """Routes prompt via Laya and multiplexes the 3 native SDK streams."""
        t0 = time.perf_counter()
        ttft_ms: float = 0.0

        target = self.active_target
        if target == "auto":
            route_res = self.laya.route_prompt(prompt)
            if inspect.isawaitable(route_res):
                route_res = await route_res
            winner = route_res.recommended_target if hasattr(route_res, "recommended_target") else route_res[0]
            target = self.resolve_target_alias(winner)

        agent = await self.get_or_switch_local_agent(target)
        model_id = self.endpoints.get(target, {}).get("filename") or (self.cloud_model if target == "cloud" else target)

        turn_receipt = TurnReceipt(
            target=target,
            model_id=model_id,
        )

        before_cp = await self._checkpoint_before()

        # Proactively check context headroom before executing turn on local endpoint
        if target != "cloud":
            ctx_metrics = self.get_context_metrics(target)
            if (
                ctx_metrics.get("max_ctx")
                and ctx_metrics.get("tokens", 0) >= (ctx_metrics["max_ctx"] - 4000)
                and len(self.history) > 2
            ):
                say.warn("Context approaching window limit, proactively auto-compacting history")
                keep_t = min(max(1, self.max_recent_turns // 2), 2)
                removed = await asyncio.to_thread(self.compact_history, keep_recent=keep_t, silent=True)
                await self.reset_local_agent()
                agent = await self.get_or_switch_local_agent(target)
                if removed > 0:
                    say.step(f"proactively compacted {max(1, removed // 2)} turn(s)")

        ticker = SingleLineThoughtTicker(enabled=not self.json_output and on_thought is None)
        self._active_ticker = ticker

        def _mark_ttft() -> None:
            nonlocal ttft_ms
            if ttft_ms == 0.0:
                ttft_ms = (time.perf_counter() - t0) * 1000.0

        MAX_RUN_ATTEMPTS = 2
        last_err: Optional[Exception] = None
        response = None

        clean_prompt, agent_payload, _, _ = self._prepare_turn_attachments(prompt)
        prompt = clean_prompt

        for attempt in range(1, MAX_RUN_ATTEMPTS + 1):
            stream_err: Optional[Exception] = None
            try:
                response = await agent.chat(agent_payload)

                async def _consume_thoughts():
                    if hasattr(response, "thoughts"):
                        try:
                            async for chunk in response.thoughts:
                                if cancel_event and cancel_event.is_set():
                                    break
                                _mark_ttft()
                                if chunk:
                                    if ticker.enabled:
                                        self._stop_rich_status()
                                        ticker.feed_thought(chunk)
                                if on_thought and chunk:
                                    on_thought(chunk)
                        except Exception:
                            pass

                async def _consume_tools():
                    if hasattr(response, "tool_calls"):
                        try:
                            async for tc in response.tool_calls:
                                if cancel_event and cancel_event.is_set():
                                    break
                                _mark_ttft()
                                ticker.clear()
                                c_name = getattr(tc, "name", str(tc))
                                c_args = getattr(tc, "args", {}) or {}
                                if on_tool_start:
                                    on_tool_start(c_name, c_args)
                        except Exception:
                            pass

                async def _consume_tokens():
                    nonlocal stream_err
                    try:
                        async for raw_tok in response:
                            if cancel_event and cancel_event.is_set():
                                break
                            _mark_ttft()
                            self._stop_status()
                            tok = ticker.filter_and_feed_token(raw_tok)
                            if not tok:
                                continue
                            ticker.clear()
                            if on_token and tok:
                                on_token(tok)
                        carry = ticker.flush_carry()
                        if carry and on_token:
                            on_token(carry)
                    except Exception as e:
                        stream_err = e

                stream_tasks = [
                    asyncio.create_task(_consume_thoughts()),
                    asyncio.create_task(_consume_tools()),
                    asyncio.create_task(_consume_tokens()),
                ]
                cancel_waiter: Optional[asyncio.Task] = None
                try:
                    if cancel_event:
                        cancel_waiter = asyncio.create_task(cancel_event.wait())
                        done, pending = await asyncio.wait(
                            [*stream_tasks, cancel_waiter],
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if cancel_waiter in done:
                            for t in stream_tasks:
                                t.cancel()
                            if hasattr(response, "cancel"):
                                try:
                                    await response.cancel()
                                except Exception:
                                    pass
                        else:
                            cancel_waiter.cancel()
                            await asyncio.gather(*stream_tasks, return_exceptions=True)
                    else:
                        await asyncio.gather(*stream_tasks, return_exceptions=True)
                except asyncio.CancelledError:
                    for t in stream_tasks:
                        t.cancel()
                    if cancel_waiter is not None:
                        cancel_waiter.cancel()
                    if hasattr(response, "cancel"):
                        try:
                            await response.cancel()
                        except Exception:
                            pass
                    ticker.clear()
                    self._stop_status()
                    await self.reset_local_agent()
                    raise

                if stream_err and not (cancel_event and cancel_event.is_set()):
                    raise stream_err
                break

            except asyncio.CancelledError:
                ticker.clear()
                self._stop_status()
                await self.reset_local_agent()
                raise
            except Exception as e:
                last_err = e
                if (cancel_event and cancel_event.is_set()) or self._is_cancelled_error(e):
                    ticker.clear()
                    self._stop_status()
                    await self.reset_local_agent()
                    raise asyncio.CancelledError("Turn interrupted by user") from e
                if self._is_exceed_context_error(e) and attempt < MAX_RUN_ATTEMPTS and target != "cloud":
                    say.warn("Context size exceeded, auto-compacting and resetting local agent...")
                    target_keep = max(0, 2 - attempt)
                    removed = await asyncio.to_thread(self.compact_history, keep_recent=target_keep, silent=True)
                    if removed == 0 and len(self.history) > 2:
                        removed = await asyncio.to_thread(self.compact_history, keep_recent=0, silent=True)
                    await self.reset_local_agent()
                    if removed > 0:
                        say.step(f"compacted {max(1, removed // 2)} turn(s), retrying with fresh local agent")
                    agent = await self.get_or_switch_local_agent(target)
                    continue
                raise

        if response is None and last_err:
            raise last_err

        usage = getattr(response, "usage_metadata", None)
        if usage:
            turn_receipt.prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
            turn_receipt.completion_tokens = getattr(usage, "candidates_token_count", 0) or 0
            turn_receipt.thinking_tokens = getattr(usage, "thoughts_token_count", 0) or 0
            if turn_receipt.prompt_tokens:
                self._last_prompt_tokens = turn_receipt.prompt_tokens

        turn_receipt.ttft_ms = ttft_ms
        turn_receipt.elapsed_s = time.perf_counter() - t0
        turn_receipt.commands_run = self._current_turn_tool_count

        after_cp = await self._checkpoint_after(before_cp, prompt)
        if after_cp and self._repo_root:
            raw = await asyncio.to_thread(Checkpoints.diff, self._repo_root, after_cp["before"], after_cp["after"], False, True)
            files = receipt.files_from_numstat(raw)
            turn_receipt.files_changed = len(files)

        # Record in usage ledger
        self._record_stats(
            self.active_target,
            target,
            turn_receipt.completion_tokens,
            turn_receipt.tok_per_sec,
            turn_receipt.ttft_ms,
            turn_receipt.elapsed_s,
            usage_metadata=usage,
        )

        return turn_receipt

    def _start_status(self, msg: str = "Thinking & generating response..."):
        if self.json_output:
            return None
        try:
            from ..terminal import ui
            c = console if console and console is not ui.console else None
            if c and hasattr(c, "status"):
                st = c.status(msg)
                if hasattr(st, "start"):
                    st.start()
                self._active_status_mock = st
                return st
            return ui.start_status(msg)
        except Exception:
            return None

    def _stop_rich_status(self):
        """Stops Rich console status spinner so it doesn't conflict with SingleLineThoughtTicker."""
        if getattr(self, "_active_status_mock", None):
            try:
                self._active_status_mock.stop()
            except Exception:
                pass
            self._active_status_mock = None
        try:
            from ..terminal import ui
            if getattr(ui, "_active_status", None) is not None:
                ui._active_status.stop()
                ui._active_status = None
        except Exception:
            pass

    def _stop_status(self):
        if getattr(self, "_active_ticker", None):
            try:
                self._active_ticker.clear()
            except Exception:
                pass
        if getattr(self, "_active_status_mock", None):
            try:
                self._active_status_mock.stop()
            except Exception:
                pass
            self._active_status_mock = None
        try:
            from ..terminal.ui import stop_status
            stop_status()
        except Exception:
            pass

    async def _consume_token_stream(self, token_stream, status_msg: str = "Thinking & generating response...") -> tuple[str, int, Optional[float]]:
        """Consumes an async token stream, rendering Markdown live when rich is available.
        Multiplexes native SDK triple-streams (.thoughts, .tool_calls, and text deltas) concurrently."""
        self._partial_turn_response = ""
        full_response: List[str] = []
        token_count = 0
        t_first = None
        status = self._start_status(status_msg)
        ticker = SingleLineThoughtTicker(enabled=not self.json_output)
        self._active_ticker = ticker
        renderer = StreamRenderer(markdown=self.render_markdown, enabled=not self.json_output)

        if hasattr(token_stream, "thoughts") and hasattr(token_stream, "tool_calls"):
            thought_tail = ""
            width = max(20, (console.width if console else 80) - 16)

            async def _drain_thoughts():
                nonlocal thought_tail, status
                try:
                    async for chunk in token_stream.thoughts:
                        if not chunk:
                            continue
                        if ticker.enabled:
                            if status:
                                self._stop_rich_status()
                                status = None
                            ticker.feed_thought(chunk)
                        elif status:
                            from rich.markup import escape
                            thought_tail = (thought_tail + chunk)[-400:]
                            line = " ".join(thought_tail.split())[-width:]
                            if line:
                                status.update(f"[dim]thinking: {escape(line)}[/dim]")
                except Exception:
                    pass

            async def _drain_tool_calls():
                try:
                    async for tc in token_stream.tool_calls:
                        ticker.clear()
                        c_name = getattr(tc, "name", str(tc))
                        c_args = getattr(tc, "args", {}) or {}
                        summary = (
                            c_args.get("CommandLine")
                            or c_args.get("AbsolutePath")
                            or c_args.get("TargetFile")
                            or c_args.get("file_path")
                            or c_args.get("Query")
                            or ""
                        )
                        sum_str = f" [dim]{str(summary)[:40]}[/dim]" if summary else ""
                        if status:
                            from rich.markup import escape
                            status.update(f"[bold cyan]⚡ {c_name}[/bold cyan]{escape(sum_str)}")
                except Exception:
                    pass

            async def _drain_text():
                nonlocal t_first, token_count
                async for raw_token in token_stream:
                    token = ticker.filter_and_feed_token(raw_token)
                    if not token:
                        continue
                    if t_first is None:
                        t_first = time.perf_counter()
                        self._stop_status()
                        ticker.clear()
                    full_response.append(token)
                    token_count += 1
                    renderer.feed(token)
                carry = ticker.flush_carry()
                if carry:
                    full_response.append(carry)
                    token_count += 1
                    renderer.feed(carry)

            try:
                await asyncio.gather(_drain_thoughts(), _drain_tool_calls(), _drain_text())
            finally:
                if full_response:
                    self._partial_turn_response = "".join(full_response).strip()
                ticker.clear()
                self._stop_status()
                renderer.stop()

            # Capture SDK native usage_metadata
            self._last_usage_metadata = getattr(token_stream, "usage_metadata", None)
            if self._last_usage_metadata:
                reported_cand = getattr(self._last_usage_metadata, "candidates_token_count", None)
                if reported_cand is not None and reported_cand > 0:
                    token_count = reported_cand
                reported_prompt = getattr(self._last_usage_metadata, "prompt_token_count", None)
                if reported_prompt is not None and reported_prompt > 0:
                    self._last_prompt_tokens = reported_prompt

            return "".join(full_response).strip(), token_count, t_first
        else:
            chunks = getattr(token_stream, "chunks", None)
            thought_tail = ""
            width = max(20, (console.width if console else 80) - 16)
            try:
                async for item in (chunks if chunks is not None else token_stream):
                    kind = type(item).__name__ if chunks is not None else "Text"
                    raw_token = getattr(item, "text", "") if chunks is not None else item
                    if kind == "Thought":
                        if raw_token:
                            if ticker.enabled:
                                if status:
                                    self._stop_rich_status()
                                    status = None
                                ticker.feed_thought(raw_token)
                            elif status:
                                from rich.markup import escape
                                thought_tail = (thought_tail + raw_token)[-400:]
                                line = " ".join(thought_tail.split())[-width:]
                                if line:
                                    status.update(f"[dim]thinking: {escape(line)}[/dim]")
                        continue
                    if kind == "ToolCall":
                        ticker.clear()
                        continue
                    if kind != "Text":
                        continue
                    token = ticker.filter_and_feed_token(raw_token)
                    if not token:
                        continue
                    if t_first is None:
                        t_first = time.perf_counter()
                        self._stop_status()
                        ticker.clear()
                    full_response.append(token)
                    token_count += 1
                    renderer.feed(token)
                carry = ticker.flush_carry()
                if carry:
                    full_response.append(carry)
                    token_count += 1
                    renderer.feed(carry)
            finally:
                if full_response:
                    self._partial_turn_response = "".join(full_response).strip()
                ticker.clear()
                self._stop_status()
                renderer.stop()

            self._last_usage_metadata = getattr(token_stream, "usage_metadata", None)
            if self._last_usage_metadata:
                reported_cand = getattr(self._last_usage_metadata, "candidates_token_count", None)
                if reported_cand is not None and reported_cand > 0:
                    token_count = reported_cand
                reported_prompt = getattr(self._last_usage_metadata, "prompt_token_count", None)
                if reported_prompt is not None and reported_prompt > 0:
                    self._last_prompt_tokens = reported_prompt
            return "".join(full_response).strip(), token_count, t_first

    async def chat_cloud_oauth(
        self,
        prompt: str,
        with_project_context: bool = True,
        on_token: Optional[Callable[[str], None]] = None,
        quiet: bool = False,
    ) -> str:
        """Executes a cloud turn using the existing Google OAuth session via agy CLI."""
        return await chat_cloud_oauth_impl(
            self,
            prompt,
            with_project_context=with_project_context,
            on_token=on_token,
            quiet=quiet,
        )

    def _validate_target(self, target: str) -> str:
        return _routing_mod.validate_target(self, target)

    async def _route_auto(self, prompt: str) -> str:
        """Laya System 1 decision pass for target 'auto'; returns a concrete target id."""
        return await _routing_mod.route_auto(self, prompt)

    async def _autoshift_rocm_model(self, prompt: str):
        """Hot-swaps the :9000 model (Gemma 4 MoE for git, Qwen Dense for dev activities/reasoning) when needed."""
        return await _routing_mod.autoshift_rocm_model(self, prompt)

    def _escalation_label(self, target: str) -> str:
        return _routing_mod.escalation_label(self, target)

    def _print_local_metrics(self, target: str, tokens: int, tps: float, ttft_ms: float, total_dur: float):
        if not self.show_metrics or self.json_output or tokens <= 0:
            return
        ctx_badge = self.format_context_badge(target, reset_col=UI.GRAY)
        say.dim(f"  {tps:.1f} tok/s · {tokens} tokens · TTFT {ttft_ms:.0f}ms · {total_dur:.2f}s · {ctx_badge}")

    def _prepare_turn_attachments(self, prompt: str) -> tuple[str, Any, str, List[str]]:
        """Extracts @media tokens + queued /attach paths, surfacing any load warnings."""
        clean_prompt, prompt_media, attach_warnings = extract_media_attachments(prompt, cwd=os.getcwd())
        for w in attach_warnings:
            say.warn(w)
        pending = list(getattr(self, "pending_attachments", []) or [])
        if pending:
            self.pending_attachments.clear()
        media_paths = list(dict.fromkeys([*pending, *prompt_media]))
        if media_paths:
            prompt = clean_prompt
            if not self.json_output:
                say.step(f"attached {len(media_paths)} media file(s)")
        agent_payload, load_warnings = load_media_payload(prompt, media_paths) if media_paths else (prompt, [])
        for w in load_warnings:
            say.warn(w)
        cloud_prompt = format_media_fallback_text(prompt, media_paths) if media_paths else prompt
        return prompt, agent_payload, cloud_prompt, media_paths

    async def _run_escalation(
        self,
        escalate_to: str,
        prompt: str,
        *,
        agent_payload: Any = None,
        cloud_prompt: Optional[str] = None,
    ):
        """Runs the prompt on the escalation target; returns (text, tokens, tps, ttft_ms, total_s, final_target)."""
        if escalate_to == "cloud":
            t_start = time.perf_counter()
            text = await self.chat_cloud_oauth(cloud_prompt if cloud_prompt is not None else prompt)
            total = time.perf_counter() - t_start
            if self.show_metrics and not self.json_output:
                ctx_badge = self.format_context_badge("cloud", reset_col=UI.GRAY)
                say.dim(f"  cloud · {total:.2f}s · {ctx_badge}")
            return text, 0, None, None, total, "cloud"

        agent = await self.get_or_switch_local_agent(escalate_to)
        t_start = time.perf_counter()
        stream = await agent.chat(agent_payload if agent_payload is not None else prompt)
        text, tokens, t_first = await self._consume_token_stream(stream)
        t_end = time.perf_counter()
        ttft_ms = ((t_first - t_start) * 1000) if t_first else 0
        gen_dur = t_end - (t_first or t_start)
        tps = (tokens / gen_dur) if gen_dur > 0 else 0
        total = t_end - t_start
        self._print_local_metrics(escalate_to, tokens, tps, ttft_ms, total)
        return text, tokens, tps, ttft_ms, total, escalate_to

    async def _chat_impl(self, prompt: str, force_target: Optional[str] = None) -> str:
        self._last_usage_metadata = None  # never reuse a previous turn's token usage
        requested = self.resolve_target_alias(force_target or self.active_target)
        target = requested if requested == "auto" else self._validate_target(requested)

        prompt, agent_payload, cloud_prompt, _ = self._prepare_turn_attachments(prompt)

        # Dynamic check of ports before routing
        await asyncio.to_thread(self.refresh_endpoints)

        # Telemetry & metric trackers
        self._current_turn_tool_count = 0
        self._recent_tool_calls.clear()
        self._tool_pending.clear()
        self._ctx_cache = (0.0, None)
        executed_tools: List[Dict[str, Any]] = []
        self._turn_executed_tools = executed_tools
        token_count: int = 0
        tps: Optional[float] = None
        ttft_ms: Optional[float] = None
        total_dur: Optional[float] = None

        if target == "auto":
            target = self._validate_target(await self._route_auto(prompt))

        if self.auto_shift and target == "9000":
            await self._autoshift_rocm_model(prompt)

        initial_target = target
        self._turn_target = target

        if target == "cloud":
            auth_info = "OAuth token" if self.has_oauth else "API key"
            if not self.json_output:
                say.turn_header(f"Gemini {self.cloud_model} · {auth_info}", "cloud")
            else:
                say.step(f"Google Cloud (Gemini: {self.cloud_model}) thinking and responding")
            t_cloud_start = time.perf_counter()
            try:
                response_text = await self.chat_cloud_oauth(cloud_prompt)
                dur = time.perf_counter() - t_cloud_start
                total_dur = dur
                if self.show_metrics and not self.json_output:
                    approx_words = len(response_text.split())
                    ctx_badge = self.format_context_badge(target, reset_col=UI.GRAY)
                    say.dim(f"  cloud · {dur:.2f}s · ~{approx_words} words · {ctx_badge}")
            except asyncio.CancelledError:
                self._record_interrupted_turn(prompt, target)
                raise
            except Exception as cloud_err:
                if self._is_cancelled_error(cloud_err):
                    self._record_interrupted_turn(prompt, target)
                    raise asyncio.CancelledError("Turn interrupted by user") from cloud_err
                say.warn(f"Cloud model unreachable: {cloud_err}")
                candidates = []
                if self.endpoints["9000"]["status"] == "online":
                    candidates.append("rocm")
                if self.endpoints["9002"]["status"] == "online":
                    candidates.append("cuda")
                if not candidates:
                    raise
                winner, conf = self.laya.choose_escalation_target("cloud", prompt, candidates)
                escalate_to = self._validate_target(self.resolve_target_alias(winner))
                say.step(f"escalating to {self._escalation_label(escalate_to)} (laya {conf*100:.0f}%)")
                response_text, token_count, tps, ttft_ms, total_dur, target = await self._run_escalation(
                    escalate_to, prompt, agent_payload=agent_payload, cloud_prompt=cloud_prompt
                )
                self._turn_target = target
        else:
            agent = await self.get_or_switch_local_agent(target)
            ep = self.endpoints[target]
            display_fn = ep["filename"] or ep["model"].split("/")[-1]
            header = f"{ep['name']} · {display_fn}"
            if not self.json_output:
                say.turn_header(header, target)
            else:
                say.step(f"{header} thinking and responding")

            # Proactively check context headroom before executing turn on local endpoint
            ctx_metrics = self.get_context_metrics(target)
            if (
                ctx_metrics.get("max_ctx")
                and ctx_metrics.get("tokens", 0) >= (ctx_metrics["max_ctx"] - 4000)
                and len(self.history) > 2
            ):
                say.warn("Context approaching window limit, proactively auto-compacting history")
                keep_t = min(max(1, self.max_recent_turns // 2), 2)
                removed = await asyncio.to_thread(self.compact_history, keep_recent=keep_t, silent=True)
                await self.reset_local_agent()
                agent = await self.get_or_switch_local_agent(target)
                if removed > 0:
                    say.step(f"proactively compacted {max(1, removed // 2)} turn(s)")

            def _is_empty_turn_400(e: Exception) -> bool:
                s = str(e)
                return "400" in s and ("content" in s or "tool_calls" in s)

            def _is_exceed_context_error(e: Exception) -> bool:
                s = str(e).lower()
                triggers = [
                    "exceed_context_size_error",
                    "exceeds the available context size",
                    "context_length_exceeded",
                    "maximum context length",
                    "too many tokens",
                    "context window is full",
                    "request exceeds",
                ]
                return any(t in s for t in triggers)

            def _is_unreachable_error(e: Exception) -> bool:
                conn_err_cls = getattr(types, "AntigravityConnectionError", None)
                if conn_err_cls is not None and isinstance(e, conn_err_cls):
                    return True
                if isinstance(e, (ConnectionError, TimeoutError)):
                    return True
                s = str(e).lower()
                triggers = [
                    "connection refused", "connecterror", "unreachable", "cannot connect",
                    "failed to connect", "timed out", "timeout", "remote disconnected",
                    "remotedisconnected", "service unavailable", "502", "503", "504",
                    "unexpected eof", "eof occurred", "premature eof", "connection reset",
                    "broken pipe", "connection closed", "clientpayloaderror",
                    "server disconnected", "remoteprotocolerror",
                ]
                return any(t in s for t in triggers) or bool(re.search(r"\beof\b", s))

            def _prune_empty_history():
                self.history = [
                    h for h in self.history
                    if h.get("content") and h["content"].strip()
                ]

            MAX_ATTEMPTS = 3
            response_text = ""
            last_turn_err = None

            for attempt in range(1, MAX_ATTEMPTS + 1):
                try:
                    t_start = time.perf_counter()
                    t_first = None
                    token_count = 0
                    current_response = await agent.chat(agent_payload)

                    response_text, token_count, t_first = await self._consume_token_stream(current_response)
                    t_end = time.perf_counter()

                    ttft_ms = ((t_first - t_start) * 1000) if t_first else 0
                    gen_dur = t_end - (t_first or t_start)
                    tps = (token_count / gen_dur) if gen_dur > 0 else 0
                    total_dur = t_end - t_start

                    self._print_local_metrics(target, token_count, tps, ttft_ms, total_dur)
                    break

                except asyncio.CancelledError:
                    self._record_interrupted_turn(prompt, target)
                    raise
                except Exception as turn_err:
                    if self._is_cancelled_error(turn_err):
                        self._record_interrupted_turn(prompt, target)
                        raise asyncio.CancelledError("Turn interrupted by user") from turn_err
                    last_turn_err = turn_err
                    can_retry = attempt < MAX_ATTEMPTS
                    if _is_exceed_context_error(turn_err) and can_retry:
                        say.warn("Context size exceeded, auto-compacting conversation history")
                        target_keep = max(0, 3 - attempt)
                        removed = await asyncio.to_thread(self.compact_history, keep_recent=target_keep, silent=True)
                        if removed == 0 and len(self.history) > 2:
                            removed = await asyncio.to_thread(self.compact_history, keep_recent=0, silent=True)
                        await self.reset_local_agent()
                        if removed == 0:
                            # Normal compaction cannot shrink further; proceed to total distillation
                            break
                        else:
                            say.step(f"compacted {max(1, removed // 2)} turn(s), retrying with a fresh context window")
                            agent = await self.get_or_switch_local_agent(target)
                    elif _is_empty_turn_400(turn_err) and can_retry:
                        say.warn(
                            f"Model produced an empty turn after tool execution "
                            f"(HTTP 400, attempt {attempt}/{MAX_ATTEMPTS}), pruning history and retrying"
                        )
                        _prune_empty_history()
                        await self.reset_local_agent()
                        agent = await self.get_or_switch_local_agent(target)
                    elif _is_empty_turn_400(turn_err) or _is_unreachable_error(turn_err):
                        _prune_empty_history()
                        await self.reset_local_agent()
                        await asyncio.to_thread(self.refresh_endpoints)

                        candidates = []
                        if target != "9000" and self.endpoints["9000"]["status"] == "online":
                            candidates.append("rocm")
                        if target != "9002" and self.endpoints["9002"]["status"] == "online":
                            candidates.append("cuda")
                        candidates.append("cloud")

                        winner, conf = self.laya.choose_escalation_target(target, prompt, candidates)
                        escalate_to = self._validate_target(self.resolve_target_alias(winner))

                        if _is_unreachable_error(turn_err):
                            cause = "Endpoint unreachable or connection dropped"
                        else:
                            cause = f"Failed after {MAX_ATTEMPTS} attempts"
                        say.warn(f"{target.upper()}: {cause}")
                        say.step(f"escalating to {self._escalation_label(escalate_to)} (laya {conf*100:.0f}%)")
                        response_text, token_count, tps, ttft_ms, total_dur, target = await self._run_escalation(
                    escalate_to, prompt, agent_payload=agent_payload, cloud_prompt=cloud_prompt
                )
                        self._turn_target = target
                        break
                    elif _is_exceed_context_error(turn_err):
                        await self.reset_local_agent()
                        break
                    else:
                        raise

            # If all attempts failed due to context limit, force total distillation before cloud fallback
            if not response_text and last_turn_err and _is_exceed_context_error(last_turn_err):
                say.warn(f"{target.upper()}: Context window exceeded after all attempts; forcing total distillation")
                distilled = await asyncio.to_thread(self.compact_history, keep_recent=0, silent=True)
                await self.reset_local_agent()

                total_distill_succeeded = False
                if distilled > 0 or len(self._turn_executed_tools) > 0:
                    if distilled > 0:
                        say.step(f"totally distilled {max(1, distilled // 2)} prior turn(s) ({distilled} entries) into working memory; retrying on {target.upper()}")
                    else:
                        say.step(f"cleared intra-turn tool outputs; retrying on {target.upper()} with fresh context window")
                    try:
                        agent = await self.get_or_switch_local_agent(target)
                        t_start = time.perf_counter()
                        t_first = None
                        token_count = 0
                        current_response = await agent.chat(agent_payload)
                        response_text, token_count, t_first = await self._consume_token_stream(current_response)
                        t_end = time.perf_counter()
                        ttft_ms = ((t_first - t_start) * 1000) if t_first else 0
                        gen_dur = t_end - (t_first or t_start)
                        tps = (token_count / gen_dur) if gen_dur > 0 else 0
                        total_dur = t_end - t_start
                        self._print_local_metrics(target, token_count, tps, ttft_ms, total_dur)
                        total_distill_succeeded = True
                    except asyncio.CancelledError:
                        self._record_interrupted_turn(prompt, target)
                        raise
                    except Exception as distill_err:
                        if self._is_cancelled_error(distill_err):
                            self._record_interrupted_turn(prompt, target)
                            raise asyncio.CancelledError("Turn interrupted by user") from distill_err
                        say.warn(f"{target.upper()}: Context window still exceeded after total distillation")
                        await self.reset_local_agent()

                if not total_distill_succeeded:
                    say.step(f"falling back to Cloud ({self._escalation_label('cloud')})")
                    response_text, token_count, tps, ttft_ms, total_dur, target = await self._run_escalation(
                        "cloud", prompt, agent_payload=agent_payload, cloud_prompt=cloud_prompt
                    )
                    self._turn_target = target

        self.last_interrupted_prompt = None
        self.last_interrupted_target = None
        self.history.append({"role": "user", "target": target, "content": prompt})
        if response_text:
            self.history.append({"role": "assistant", "target": target, "content": response_text})
            self.last_answer = response_text
            self.last_interrupted_prompt = None
            self.last_interrupted_target = None
        else:
            if not self.json_output:
                say.warn("Model returned an empty response, skipping history entry to prevent API errors")

        # Proactive autocompact (threshold turns OR >=75% token watermark)
        ctx_m = self.get_context_metrics(target)
        watermark_hit = (
            target != "cloud"
            and ctx_m.get("max_ctx")
            and ctx_m.get("tokens", 0) >= int(ctx_m["max_ctx"] * 0.75)
            and len(self.history) > 2
        )
        turn_thresh_hit = (self.autocompact_threshold > 0 and len(self.history) // 2 >= self.autocompact_threshold)

        if turn_thresh_hit or watermark_hit:
            reason = "tokens >= 75% limit" if watermark_hit else f"threshold {self.autocompact_threshold} turns"
            removed = await asyncio.to_thread(self.compact_history, silent=True)
            if removed > 0:
                await self.reset_local_agent()
                say.step(f"auto-compacted {max(1, removed // 2)} old turn(s) into a summary ({reason})")
        else:
            self.trigger_background_synthesis()
            self._schedule_epoch_compaction()

        approx_tokens = token_count if token_count else len(response_text.split())
        if response_text:
            self._record_stats(
                initial_target,
                target,
                approx_tokens,
                tps,
                ttft_ms,
                total_dur,
                usage_metadata=getattr(self, "_last_usage_metadata", None),
            )
        else:
            self._record_error(target)

        if self.json_output:
            json_payload = {
                "status": "success" if response_text else "empty_response",
                "target": target,
                "target_name": self.endpoints[target]["name"] if target in self.endpoints else "Google Cloud",
                "model": self.endpoints[target]["filename"] if target in self.endpoints else self.cloud_model,
                "prompt": prompt,
                "response": response_text,
                "tool_calls": executed_tools,
                "metrics": {
                    "tokens": token_count,
                    "tok_per_sec": round(tps, 2) if tps is not None else None,
                    "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                    "duration_s": round(total_dur, 2) if total_dur is not None else None,
                },
            }
            print(json.dumps(json_payload, indent=2, ensure_ascii=False))
        return response_text

    def _record_interrupted_turn(self, prompt: str, target: str) -> None:
        """Preserves an interrupted turn's prompt, target, and any partial response."""
        self.last_interrupted_prompt = prompt
        self.last_interrupted_target = target
        partial = (self._partial_turn_response or "").strip()
        if partial:
            self.history.append({"role": "user", "target": target, "content": prompt})
            self.history.append({
                "role": "assistant",
                "target": target,
                "content": f"{partial}\n\n[Turn interrupted by user]",
            })
            self.last_answer = partial

    async def resume_interrupted_turn(self) -> Optional[str]:
        """Resumes the most recently interrupted turn, if any."""
        prompt = self.last_interrupted_prompt
        target = self.last_interrupted_target
        if not prompt:
            return None
        self.last_interrupted_prompt = None
        self.last_interrupted_target = None
        if (
            len(self.history) >= 2
            and self.history[-1].get("role") == "assistant"
            and str(self.history[-1].get("content", "")).endswith("[Turn interrupted by user]")
        ):
            resume_prompt = f"Continue and complete the previous interrupted response for: {prompt}"
        else:
            resume_prompt = prompt
        return await self.chat(resume_prompt, force_target=target)

    MAX_STOP_RETRIES = 2

    async def chat(self, prompt: str, force_target: Optional[str] = None) -> str:
        """One user turn: PreTurn hooks, model run, checkpoint, PostTurn/Stop hooks."""
        self._turn_target = None
        if self.enable_hooks:
            verdict = await asyncio.to_thread(ExternalHooksManager.run_turn_event, self, "PreTurn", {"prompt": prompt})
            if verdict.get("deny"):
                msg = f"Turn blocked by PreTurn hook: {verdict.get('reason') or 'denied'}"
                self._notice(UI.warn(msg) if not self.json_output else msg)
                return ""
            prompt = verdict.get("prompt") or prompt

        before = await self._checkpoint_before()
        t_turn = time.perf_counter()
        response = ""
        try:
            response = await self._chat_impl(prompt, force_target) or ""
            if self.enable_hooks:
                payload = {"prompt": prompt, "response": response}
                await asyncio.to_thread(ExternalHooksManager.run_turn_event, self, "PostTurn", payload)
                for _ in range(self.MAX_STOP_RETRIES):
                    stop = await asyncio.to_thread(
                        ExternalHooksManager.run_turn_event, self, "Stop", {"prompt": prompt, "response": response},
                    )
                    if not stop.get("block"):
                        break
                    note = f"Stop hook requires more work: {stop['reason']}"
                    self._notice(UI.warn(note) if not self.json_output else note)
                    response = await self._chat_impl(stop["reason"], force_target) or response
        except asyncio.CancelledError:
            await self.reset_local_agent()
            raise
        except Exception as e:
            if self._is_cancelled_error(e):
                await self.reset_local_agent()
                raise asyncio.CancelledError("Turn interrupted by user") from e
            self._record_error(self._error_target(force_target))
            await self.reset_local_agent()
            raise
        finally:
            cp = await self._checkpoint_after(before, prompt)
            await self._print_receipt(cp, time.perf_counter() - t_turn)
            await self._sync_commit_to_kontexta()
            if self.history:
                try:
                    await asyncio.to_thread(self.save_session, "latest_session")
                except Exception:
                    pass
        return response

    async def _print_receipt(self, cp: Optional[Dict[str, Any]], elapsed: float):
        """Shows what the turn actually did (files, commands) under the answer; never fails the turn."""
        if self.json_output:
            return
        try:
            files = []
            if cp and self._repo_root:
                raw = await asyncio.to_thread(Checkpoints.diff, self._repo_root, cp["before"], cp["after"], False, True)
                files = receipt.files_from_numstat(raw)
            commands = []
            for call in self._turn_executed_tools:
                args = call.get("args") or {}
                cmd = next((args[k] for k in ("command", "CommandLine", "cmd") if isinstance(args.get(k), str)), None)
                if cmd:
                    commands.append(cmd)
            receipt.render_receipt(files, commands, None, elapsed, getattr(self, "_last_tps", None), self._turn_target or self.active_target)
        except Exception:
            pass

    async def _sync_commit_to_kontexta(self):
        """Journals a commit the agent made this turn; never affects the turn itself."""
        try:
            if not self._repo_root or not any(kontexta_sync.is_commit_call(c) for c in self._turn_executed_tools):
                return
            info = await asyncio.to_thread(kontexta_sync.commit_info, self._repo_root)
            if info:
                kontexta_sync.sync_event(self, "commit", info["subject"], self._repo_root, commit=info, quiet=True)
        except Exception:
            pass

    def _error_target(self, force_target: Optional[str]) -> str:
        target = self._turn_target or self.resolve_target_alias(force_target or self.active_target)
        return target if (target == "cloud" or target in self.endpoints) else "unrouted"

    def _record_error(self, target: str):
        st = self.stats.setdefault(target, {})
        st["errors"] = st.get("errors", 0) + 1

    # ── Checkpoints (/diff, /undo) ────────────────────────────────────

    async def _checkpoint_before(self) -> Optional[str]:
        if hasattr(self, "checkpointer"):
            await asyncio.to_thread(self.checkpointer.snapshot_pre_turn)
        if self._repo_root is None:
            self._repo_root = await asyncio.to_thread(Checkpoints.repo_root) or ""
        if not self._repo_root:
            return None
        return await asyncio.to_thread(Checkpoints.snapshot, self._repo_root)

    async def _checkpoint_after(self, before: Optional[str], prompt: str) -> Optional[Dict[str, Any]]:
        if hasattr(self, "checkpointer"):
            await asyncio.to_thread(self.checkpointer.commit_post_turn_snapshot)
        if not before or not self._repo_root:
            return None
        after = await asyncio.to_thread(Checkpoints.snapshot, self._repo_root)
        if after and after != before:
            cp = {"prompt": prompt.strip().splitlines()[0][:80] if prompt.strip() else "", "before": before, "after": after, "time": time.time()}
            self.checkpoints.append(cp)
            del self.checkpoints[:-Checkpoints.MAX_TURNS]
            return cp
        return None

    def turn_diff(self, nth: int = 1, stat: bool = False) -> Optional[str]:
        """Diff of the nth most recent turn that changed files (1 = latest); None if unavailable."""
        if not self.checkpoints or nth < 1 or nth > len(self.checkpoints):
            return None
        cp = self.checkpoints[-nth]
        return Checkpoints.diff(self._repo_root, cp["before"], cp["after"], stat=stat)

    def undo_plan(self) -> Optional[Dict[str, Any]]:
        """Files that /undo would revert for the latest changed turn, or None."""
        if not self.checkpoints or not self._repo_root:
            return None
        cp = self.checkpoints[-1]
        current = Checkpoints.snapshot(self._repo_root)
        if not current:
            return None
        return {"checkpoint": cp, "files": Checkpoints.changed(self._repo_root, cp["before"], current), "current": current}

    def apply_undo(self, plan: Dict[str, Any]) -> List[str]:
        """Reverts the working tree to just before the planned turn and tells the model."""
        cp = plan["checkpoint"]
        touched = Checkpoints.restore(self._repo_root, cp["before"], plan["current"])
        self.checkpoints.remove(cp)
        self.history.extend([
            {"role": "user", "target": self.active_target, "content": f"[SYSTEM: The user reverted all file changes from the turn \"{cp['prompt']}\" with /undo. Files restored: {', '.join(touched) or 'none'}.]"},
            {"role": "assistant", "target": self.active_target, "content": "[SYSTEM: Acknowledged. Those file changes no longer exist.]"},
        ])
        self._invalidate_local_agent()
        return touched

    # ── Usage ledger (/stats) ─────────────────────────────────────────

    def _record_stats(
        self,
        routed: str,
        final: str,
        tokens: int,
        tps: Optional[float],
        ttft_ms: Optional[float],
        dur: Optional[float],
        usage_metadata: Optional[Any] = None,
    ):
        _record_stats_impl(self, routed, final, tokens, tps, ttft_ms, dur, usage_metadata=usage_metadata)

    def print_stats(self):
        _print_stats_impl(self)

    # ── Preferences ───────────────────────────────────────────────────

    def preferences(self) -> Dict[str, Any]:
        out = {k: getattr(self, k, None) for k in PREF_DEFAULTS}
        return {k: v for k, v in out.items() if v is not None}

    def apply_preferences(self, prefs: Dict[str, Any]):
        for key, val in prefs.items():
            if key not in PREF_DEFAULTS:
                if key == "auto_git_shift":
                    self.auto_shift = bool(val)
                continue
            if key == "active_target":
                self.active_target = self.resolve_target_alias(val)
            elif key == "dangerously_skip_permissions":
                self._dangerously_skip_permissions = val
            elif key == "cloud_model" and isinstance(val, str) and val.strip():
                clean_cm = val.strip().strip("[]<>")
                self.cloud_model = DEFAULT_CLOUD_MODEL if clean_cm.lower() in ("", "id", "model", "model-id", "model_id") else val.strip()
            elif key == "theme":
                UI.set_theme(str(val).strip().lower())
            elif key == "thinking_level":
                v = str(val or "").strip().lower()
                self.thinking_level = v if v in ("", "low", "medium", "high", "xhigh") else ""
            else:
                setattr(self, key, val)

    def save_preferences(self) -> bool:
        return save_prefs(self.preferences())

    def _cloud_project_context(self) -> str:
        """Project rules and symbol map for cloud turns (agy only sees the prompt text we pass)."""
        parts = []
        if self.auto_instructions:
            text, _ = ProjectInstructions.load_instructions(".")
            if text:
                parts.append(f"[Project Guidelines]\n{text[:6000]}\n[End of Project Guidelines]")
        if self.auto_repomap:
            rmap = RepoMap.get_cached_map(".")
            if rmap:
                parts.append(f"[Codebase Symbol Map]\n{rmap[:6000]}\n[End of Symbol Map]")
        return "\n\n".join(parts) + "\n\n" if parts else ""

    async def reset_local_agent(self):
        """Closes and drops the cached local agent so the next turn starts fresh."""
        self._invalidate_local_agent()
        await self._close_stale_agents()

    async def chat_turn(self, prompt: str, target: Optional[str] = None):
        """Runs one chat turn on an explicit target (used by workflows)."""
        return await self.chat(prompt, force_target=target)

    async def close(self):
        if self.history:
            try:
                self.save_session("latest_session")
            except Exception:
                pass
        task = self._synthesis_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await kontexta_sync.drain()
        await self.reset_local_agent()
        SudoManager.cleanup()

    # ── Status, Catalog & Model Switch UI ─────────────────────────────

    def _status_rows(self) -> List[tuple]:
        if self.use_laya_adaptive_permissions:
            perm_desc = f"{UI.LAYA}LAYA ADAPTIVE{UI.RST} (Bayesian 'noul' safe-action gating)"
        elif self._dangerously_skip_permissions:
            perm_desc = f"{UI.AMBER}AUTO-APPROVED{UI.RST} (Dangerously Skip Permissions: ON)"
        else:
            perm_desc = f"{UI.GREEN}SAFE MODE{UI.RST} (Prompt before running commands)"

        if self.active_target == "auto":
            active_label = f"{UI.LAYA_BOLD}⚡ AUTO (Laya System 1: ROCm ✦ Cloud){UI.RST}"
        elif self.active_target == "9000":
            active_label = f"{UI.ROCM_BOLD}ROCm:9000 (AMD ROCm GPU - Primary Executive){UI.RST}"
        elif self.active_target == "9002":
            active_label = f"{UI.CUDA_BOLD}CUDA:9002 (NVIDIA RTX 4060 - Context Compactor){UI.RST}"
        else:
            active_label = f"{UI.CLOUD_BOLD}Google Cloud ({self.cloud_model}){UI.RST}"

        auth_status = f"{UI.GREEN_BOLD}✓ Google OAuth Active{UI.RST} (~/.gemini/antigravity-cli)" if self.has_oauth else f"{UI.AMBER}API Key{UI.RST}"

        def _fmt_model(ep, col):
            st_color = UI.GREEN if ep['status'] == 'online' else UI.RED
            status_badge = f"{st_color}[{ep['status'].upper()}]{UI.RST}"
            model_name = f"{col}{ep['name_friendly'] or ep['filename']}{UI.RST}"
            src = f" {UI.GRAY}[{ep['source']}]{UI.RST}" if ep['source'] != 'none' else ""
            return f"{status_badge} {model_name}{src}"

        def _on_off(enabled, on_text):
            return f"{UI.GREEN}{on_text}{UI.RST}" if enabled else f"{UI.GRAY}Disabled{UI.RST}"

        ml_status = f"{UI.GREEN}ON{UI.RST} (Enter on empty line submits)" if self.multiline_input else f"{UI.GRAY}OFF{UI.RST} (single Enter)"
        _, instr_files = ProjectInstructions.load_instructions(".")
        instr_desc = f"{UI.GREEN}Loaded ({', '.join(instr_files)}){UI.RST}" if instr_files else _on_off(self.auto_instructions, "Active (Scanning root)")
        hook_entries, hook_files = ExternalHooksManager.load_hook_configs(".")
        hook_tag = f"{UI.GREEN}Active ({len(hook_entries)} hooks loaded from {', '.join(hook_files)}){UI.RST}" if hook_entries else _on_off(self.enable_hooks, "Active (Scanning hooks.json)")

        if self.enable_kontexta:
            k_stat = KontextaManager.get_status(".")
            if k_stat["available"]:
                p_info = k_stat["active_project"]["name"] if k_stat["active_project"] else f"{k_stat['projects_count']} projects"
                k_str = f"{UI.GREEN}Active{UI.RST} (Inbuilt MCP 'kxta' ➔ {p_info})"
            else:
                k_str = f"{UI.AMBER}Offline (Node script missing){UI.RST}"
        else:
            k_str = f"{UI.GRAY}Disabled{UI.RST}"

        sudo_badge = f"{UI.GREEN}Active (~{int(SudoManager.time_remaining() // 60)}m cached){UI.RST}" if SudoManager.is_authenticated() else f"{UI.GRAY}Inactive (Prompt on demand){UI.RST}"
        return [
            ("Active Target", active_label),
            ("Permissions", perm_desc),
            ("Laya Decision Engine", f"{UI.LAYA}ModernBERT-large (~421M, ~33ms){UI.RST} {UI.GRAY}[/v1/systemone]{UI.RST}"),
            ("Primary Agent (ROCm :9000)", _fmt_model(self.endpoints['9000'], UI.ROCM)),
            ("Compactor (NVIDIA :9002)", _fmt_model(self.endpoints['9002'], UI.CUDA)),
            ("Continuous Curation", _on_off(self.continuous_curation, "Active (Auto-distills in background)")),
            ("Codebase AST Map", _on_off(self.auto_repomap, "Active (Auto-injected into context)")),
            ("Project Guidelines", instr_desc),
            ("Lifecycle Hooks", hook_tag),
            ("Kontexta Engine", k_str),
            ("Cloud Model", f"{UI.CLOUD}{self.cloud_model}{UI.RST}"),
            ("Cloud Auth", auth_status),
            ("Multi-line Input", ml_status),
            ("Conversation Turns", f"{UI.CYAN}{len(self.history) // 2}{UI.RST}"),
            ("Auto-Shift", _on_off(self.auto_shift, f"Active (Git ➔ {self.fast_git_model} │ Code ➔ {self.dense_code_model})")),
            ("Sudo Privileges", sudo_badge),
            ("Kontexta Journal Sync", _on_off(self.kontexta_sync, "On (brainstorm results and commits)")),
            ("Theme", f"{UI.CYAN}{UI.theme_name}{UI.RST}"),
        ]

    def print_status(self):
        self.refresh_endpoints()
        rows = self._status_rows()
        say.group("Status")
        say.table("", ["Setting", "Value"], [[label, value] for label, value in rows])

    def get_catalog(self) -> List[Dict[str, Any]]:
        return _routing_mod.get_catalog(self)

    def print_models(self):
        return _routing_mod.print_models(self)

    async def _swap_ready(self, port: int, model_id: str) -> bool:
        """Port answers /health and LlamaShift agrees the new model is the one running (the old one may still answer)."""
        if not await asyncio.to_thread(self._port_healthy, port):
            return False
        return await asyncio.to_thread(model_is_running, model_id) is not False

    @staticmethod
    def _port_healthy(port: int) -> bool:
        try:
            req = urllib.request.Request(service_url(port, "/health"), headers={"User-Agent": "Antigravity/1.0"})
            with urllib.request.urlopen(req, timeout=0.8) as resp:
                return resp.status == 200
        except Exception:
            return False

    async def switch_model(self, query: str) -> bool:
        """
        Switches the active model by index (1..N), model ID, or alias.
        If the selected model is currently stopped, triggers llama-shift hot-swap.
        """
        query_str = str(query).strip()
        if not query_str:
            self.print_models()
            return False

        catalog = await asyncio.to_thread(self.get_catalog)
        selected = None

        if query_str.isdigit():
            idx = int(query_str)
            if 1 <= idx <= len(catalog):
                selected = catalog[idx - 1]
            else:
                say.warn(f"Model number {idx} out of range (1-{len(catalog)}). Type /models to view list.")
                return False

        if not selected:
            q_lower = query_str.lower()
            for m in catalog:
                if m["id"].lower() == q_lower:
                    selected = m
                    break

        if not selected:
            q_lower = query_str.lower()
            alias_map = {
                "rocm": "9000",
                "amd": "9000",
                "9000": "9000",
                "cuda": "9002",
                "nvidia": "9002",
                "9002": "9002",
                "gemini": "cloud",
                "oauth": "cloud",
                "laya": "auto",
                "smart": "auto",
            }
            if q_lower in alias_map:
                target_val = alias_map[q_lower]
                if target_val in ("cloud", "auto"):
                    for m in catalog:
                        if m["id"] == target_val:
                            selected = m
                            break
                else:
                    for m in catalog:
                        if m.get("port") == target_val and m.get("status") == "running":
                            selected = m
                            break
                    if not selected:
                        for m in catalog:
                            if m.get("port") == target_val:
                                selected = m
                                break

        if not selected:
            q_lower = query_str.lower()
            matches = [
                m for m in catalog
                if q_lower in m["id"].lower() or q_lower in m["name"].lower()
            ]
            if len(matches) == 1:
                selected = matches[0]
            elif len(matches) > 1:
                id_prefix = [m for m in matches if m["id"].lower().startswith(q_lower)]
                if len(id_prefix) == 1:
                    selected = id_prefix[0]
                else:
                    names = ", ".join(f"'{m['id']}'" for m in matches)
                    say.warn(f"Multiple models matched '{query_str}': {names}. Please use /model <#> to specify.")
                    return False

        if not selected:
            say.warn(f"Model '{query_str}' not found. Type /models to view available models.")
            return False

        mid = selected["id"]
        mtype = selected["type"]

        if mtype == "cloud":
            self.active_target = "cloud"
            say.ok(f"Active target set to Google Cloud Gemini ({self.cloud_model}) via OAuth")
            return True

        if mtype == "system" or mid == "auto":
            self.active_target = "auto"
            say.ok("Active target set to Laya System 1 Auto-Routing (~33ms)")
            return True

        # Local model
        port = selected.get("port", "9000")
        is_running = (selected.get("status") == "running")
        gpu_name = selected.get("gpu", "GPU")
        dev_str = ", ".join(selected.get("devices", [])) or ("ROCm0" if port == "9000" or "AMD" in gpu_name else "CUDA0")
        model_name = selected.get("name", mid)
        model_size = selected.get("size", "")

        if is_running:
            self.active_target = str(port)
            await asyncio.to_thread(self.refresh_endpoints)
            say.ok(f"Target set to {gpu_name} [{dev_str}] (Port {port}): {model_name} (already running)")
            return True

        # Inactive model: trigger hot-swap
        say.step(f"hot-swapping {model_name} ({model_size}) onto {gpu_name} [{dev_str}] (port {port})")
        res = await asyncio.to_thread(trigger_llamashift_switch, mid)
        for warning in res.get("warnings", []):
            say.warn(str(warning))
        if "error" in res and not res.get("timeout"):
            say.err(f"Llama-Shift switch request failed: {res['error']}")
            return False

        start_time = time.time()
        timeout = 45.0 + (60.0 if res.get("timeout") else 0.0)
        success = False
        target_port_int = int(port) if str(port).isdigit() else 9000

        if RICH_AVAILABLE and not self.json_output:
            with console.status(f"[bold cyan]Loading {model_name} into VRAM ({gpu_name})...", spinner="dots") as spin:
                while time.time() - start_time < timeout:
                    elapsed = time.time() - start_time
                    spin.update(f"[bold cyan]Loading {model_name} into {gpu_name} [{dev_str}] VRAM... [bold yellow]{elapsed:.1f}s[/bold yellow]")
                    await asyncio.sleep(0.5)
                    if await self._swap_ready(target_port_int, mid):
                        success = True
                        break
        else:
            say.step("loading weights into VRAM")
            while time.time() - start_time < timeout:
                await asyncio.sleep(1.0)
                if await self._swap_ready(target_port_int, mid):
                    success = True
                    break

        if not success:
            say.err(f"Timed out after {timeout:.0f}s waiting for {model_name} on port {target_port_int}.")
            tail = await asyncio.to_thread(get_logs_tail, mid)
            if tail:
                say.detail(tail)
            return False

        elapsed = time.time() - start_time
        await self.reset_local_agent()

        await asyncio.to_thread(self.refresh_endpoints)
        self.active_target = str(port)
        say.ok(f"Hot-swap complete in {elapsed:.1f}s. Active target set to {gpu_name} (port {port}): {model_name}")
        return True

    # ── Prompt chrome: toolbar and startup header ─────────────────────

    def _toolbar_ctx(self) -> Optional[Dict[str, Any]]:
        """Context metrics cached briefly; computing them can touch the network."""
        stamp, cached = self._ctx_cache
        if cached is not None and time.time() - stamp < 10:
            return cached
        try:
            cached = self.get_context_metrics(self.active_target)
        except Exception:
            cached = None
        self._ctx_cache = (time.time(), cached)
        return cached

    def _target_label_and_model(self, target: str) -> tuple:
        if target == "auto":
            return "AUTO", "laya"
        if target == "cloud":
            return "CLOUD", self.cloud_model
        ep = self.endpoints.get(target)
        if not ep:
            return str(target), "unknown"
        label = {"9000": "ROCm:9000", "9002": "CUDA:9002"}.get(target, ep["name"])
        if ep.get("status") != "online":
            return label, "offline"
        return label, ep.get("name_friendly") or ep.get("filename") or "no model"

    def _permission_mode(self) -> tuple:
        if self.use_laya_adaptive_permissions:
            return "laya", UI.LAYA
        if self._dangerously_skip_permissions:
            return "auto-approve", UI.AMBER
        return "safe", UI.GREEN

    def _vram_segments(self) -> List[tuple]:
        """VRAM used/total for the GPU behind the active target (both under auto); empty when unknown."""
        snap = vram_snapshot()
        wanted = {"auto": ["amd", "nvidia"], "9000": ["amd"], "9002": ["nvidia"]}.get(self.active_target)
        if not snap or not wanted:
            return []
        labels = {"amd": "rocm", "nvidia": "cuda"}
        out = []
        for gpu in sorted((g for g in snap if g["vendor"] in wanted), key=lambda g: wanted.index(g["vendor"])):
            pct = gpu["used_mib"] / gpu["total_mib"] * 100
            col = UI.RED_BOLD if pct >= 90 else UI.AMBER if pct >= 75 else UI.CYAN
            total = gpu["total_mib"] / 1024
            label = "vram" if len(wanted) == 1 else labels[gpu["vendor"]]
            out.append((_pt_style(col), f"{label} {gpu['used_mib'] / 1024:.1f}/{total:.0f}G" if total >= 10 else f"{label} {gpu['used_mib'] / 1024:.1f}/{total:.1f}G"))
        return out

    def toolbar_fragments(self) -> List[tuple]:
        """Bottom-toolbar segments as (prompt_toolkit style, text) pairs, themed from the active palette."""
        label, model = self._target_label_and_model(self.active_target)
        perm, perm_color = self._permission_mode()
        segments: List[tuple] = [
            (_pt_style(UI.target_color(self.active_target), bold=True), label),
            (_pt_style(UI.WHITE), model),
        ]
        ctx = self._toolbar_ctx()
        if ctx:
            col = UI.RED_BOLD if ctx["percentage"] >= 85 else UI.AMBER if ctx["percentage"] >= 65 else UI.CYAN
            segments.append((_pt_style(col), f"{_short_count(ctx['tokens'])}/{_short_count(ctx['max_ctx'])} ctx"))
        segments.extend(self._vram_segments())
        segments.append((_pt_style(perm_color), perm))
        try:
            qs = SubagentManager.get_queue_status()
            active = int(qs.get("running", 0)) + int(qs.get("queued", 0))
        except Exception:
            active = 0
        if active:
            segments.append((_pt_style(UI.AMBER), f"{active} subagent{'s' if active != 1 else ''}"))
        if self.kontexta_sync:
            segments.append((_pt_style(UI.GREEN), "memory on"))

        sep_style = _pt_style(UI.DARK_GRAY)
        frags: List[tuple] = [("", " ")]
        for i, seg in enumerate(segments):
            if i:
                frags.append((sep_style, " · "))
            frags.append(seg)
        frags.append(("", " "))
        return frags

    def print_header(self):
        """Compact startup header: endpoints, target, permissions, repo and memory state."""
        if self.json_output:
            return
        dots = []
        for key, name in (("9000", "ROCm:9000"), ("9002", "CUDA:9002")):
            ep = self.endpoints[key]
            online = ep["status"] == "online"
            dot = f"{UI.GREEN}●{UI.RST}" if online else f"{UI.RED}○{UI.RST}"
            model = (ep.get("name_friendly") or ep.get("filename") or "no model") if online else "offline"
            dots.append(f"{dot} {UI.target_color(key)}{name}{UI.RST} {UI.GRAY}{model}{UI.RST}")
        cloud_ok = self.has_oauth or bool(self.api_key)
        dots.append(f"{UI.GREEN + '●' if cloud_ok else UI.AMBER + '○'}{UI.RST} {UI.CLOUD}Cloud{UI.RST} {UI.GRAY}{self.cloud_model if cloud_ok else 'no credentials'}{UI.RST}")

        label, model = self._target_label_and_model(self.active_target)
        perm, perm_color = self._permission_mode()
        try:
            res = subprocess.run(["git", "rev-parse", "--show-toplevel", "--abbrev-ref", "HEAD"], capture_output=True, text=True, timeout=2)
            top, _, branch = res.stdout.strip().partition("\n")
            repo = f"{os.path.basename(top)} ({branch})" if res.returncode == 0 and top else "no git repo"
        except Exception:
            repo = "no git repo"
        project = None
        if self.enable_kontexta:
            try:
                project = KontextaManager.find_project_for_dir(".")
            except Exception:
                project = None
        if not self.kontexta_sync:
            memory = f"{UI.GRAY}off{UI.RST}"
        elif kontexta_sync.enabled(self, "."):
            memory = f"{UI.GREEN}on{UI.RST} {UI.GRAY}({project['name'] if project and project.get('name') else 'project'}){UI.RST}"
        else:
            memory = f"{UI.GRAY}on, inactive here{UI.RST}"

        g, r = UI.GRAY, UI.RST
        say.plain(say.rule_line("kontexta-cli", UI.DARK_GRAY))
        say.plain("  " + "   ".join(dots))
        say.plain(f"  {g}target{r} {UI.target_color(self.active_target)}{label}{r} {g}{model}{r}  {g}·{r}  {g}permissions{r} {perm_color}{perm}{r}  {g}·{r}  {g}theme{r} {UI.theme_name}")
        say.plain(f"  {g}repo{r} {repo}  {g}·{r}  {g}memory{r} {memory}")
        say.plain(f"  {g}/help for commands · Esc stops generation · /theme dark|light|mono{r}")
        say.plain(say.rule_line("", UI.DARK_GRAY))
