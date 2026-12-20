"""Minimal stand-in for the google.antigravity SDK so tests run without it."""

import sys
import types as pytypes
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class HookResult:
    allow: bool = True
    message: str = ""


@dataclass
class ToolCall:
    name: str = ""
    args: dict = field(default_factory=dict)
    id: Optional[str] = None
    canonical_path: Optional[str] = None


@dataclass
class ToolResult:
    result: Any = None
    error: Any = None
    call: Any = None
    id: Optional[str] = None
    name: str = ""


class AntigravityConnectionError(RuntimeError):
    pass


class AntigravityExecutionError(RuntimeError):
    pass


class AntigravityCancelledError(RuntimeError):
    pass


class AntigravityValidationError(ValueError):
    pass


class ThinkingLevel:
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    EXTRA_HIGH = "xhigh"

    def __new__(cls, value: str):
        return value


class McpStdioServer:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class McpStreamableHttpServer(McpStdioServer):
    pass


class _Cfg:
    def __init__(self, *a, **kw):
        self.args, self.kwargs = a, kw
        self.__dict__.update(kw)


class Agent:
    def __init__(self, config):
        self.config = config

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _from_file(path, description=None):
    return _Cfg(path=str(path), description=description)


def install():
    if "google.antigravity" in sys.modules and getattr(sys.modules["google.antigravity"], "_is_stub", False):
        return

    google = sys.modules.get("google") or pytypes.ModuleType("google")
    ag = pytypes.ModuleType("google.antigravity")
    ag._is_stub = True
    types_mod = pytypes.ModuleType("google.antigravity.types")
    types_mod.HookResult, types_mod.ToolCall, types_mod.ToolResult = HookResult, ToolCall, ToolResult
    types_mod.McpStdioServer, types_mod.McpStreamableHttpServer = McpStdioServer, McpStreamableHttpServer
    types_mod.AntigravityConnectionError = AntigravityConnectionError
    types_mod.AntigravityExecutionError = AntigravityExecutionError
    types_mod.AntigravityCancelledError = AntigravityCancelledError
    types_mod.AntigravityValidationError = AntigravityValidationError
    types_mod.CompactionConfig = _Cfg
    types_mod.ToolOutputTruncationConfig = _Cfg
    types_mod.UsageMetadata = _Cfg
    types_mod.CustomSystemInstructions = _Cfg
    types_mod.TemplatedSystemInstructions = _Cfg
    types_mod.SystemInstructionSection = _Cfg
    types_mod.InlineSkill = _Cfg

    models_mod = pytypes.ModuleType("google.antigravity.models")
    models_mod.ModelTarget = _Cfg
    models_mod.GeminiAPIEndpoint = _Cfg
    models_mod.GeminiModelOptions = _Cfg
    models_mod.ThinkingLevel = ThinkingLevel
    models_mod.DEFAULT_MODEL = "gemini-4-hydrogen"

    hooks_mod = pytypes.ModuleType("google.antigravity.hooks")
    hooks_mod.pre_tool_call_decide = lambda f: f
    hooks_mod.post_tool_call = lambda f: f
    hooks_mod.on_compaction = lambda f: f
    policy_mod = pytypes.SimpleNamespace(
        allow_all=lambda: "allow_all",
        confirm_run_command=lambda handler: ["confirm", handler],
    )
    hooks_mod.policy = policy_mod

    ag.Agent, ag.LocalAgentConfig, ag.LocalOpenAIAgentConfig, ag.CapabilitiesConfig, ag.CompactionConfig = Agent, _Cfg, _Cfg, _Cfg, _Cfg
    ag.CustomSystemInstructions = _Cfg
    ag.TemplatedSystemInstructions = _Cfg
    ag.SystemInstructionSection = _Cfg
    ag.InlineSkill = _Cfg
    ag.ModelTarget = _Cfg
    ag.GeminiAPIEndpoint = _Cfg
    ag.GeminiModelOptions = _Cfg
    ag.ThinkingLevel = ThinkingLevel
    ag.from_file = _from_file
    ag.types, ag.hooks, ag.models = types_mod, hooks_mod, models_mod
    sys.modules.update({
        "google": google,
        "google.antigravity": ag,
        "google.antigravity.types": types_mod,
        "google.antigravity.hooks": hooks_mod,
        "google.antigravity.models": models_mod,
    })
