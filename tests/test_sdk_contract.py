"""Real-SDK contract tests run in a clean subprocess without tests/sdk_stub.py."""

import subprocess
import sys

import pytest


def _has_real_sdk() -> bool:
    proc = subprocess.run(
        [sys.executable, "-c", "import google.antigravity as ag; assert not getattr(ag, '_is_stub', False)"],
        capture_output=True,
    )
    return proc.returncode == 0


def _run_py(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.sdk
def test_real_sdk_configs_and_types():
    if not _has_real_sdk():
        pytest.skip("google-antigravity SDK not installed")
    code = """
import inspect
import pathlib
import tempfile
import google.antigravity as ag
from google.antigravity import types
from kontexta_cli.core.attachments import SUPPORTED_MEDIA_EXTS
from kontexta_cli.core.cloud import build_cloud_model_target

tsi = ag.TemplatedSystemInstructions(
    identity="You are Antigravity.",
    sections=[ag.SystemInstructionSection(title="Rules", content="Be concise.")],
)
mt = build_cloud_model_target("gemini-4-hydrogen-high", "test-key", thinking_level="xhigh", max_output_tokens=8192)
cloud_cfg = ag.LocalAgentConfig(model=mt, api_key="test-key", system_instructions=tsi)
cloud_strat = cloud_cfg.create_strategy(tool_runner=None, hook_runner=None)
cloud_hc = cloud_strat._build_harness_config()
assert cloud_hc.models, "Expected at least one model in serialized harness config"
first_model = cloud_hc.models[0]
assert first_model.name == "gemini-4-hydrogen"
assert first_model.gemini_api_endpoint.options.thinking_level == "xhigh"
assert first_model.gemini_api_endpoint.options.max_output_tokens == 8192

with tempfile.TemporaryDirectory() as d:
    skill_dir = pathlib.Path(d) / "demo"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("---\\nname: demo\\ndescription: Demo\\n---\\nSteps\\n")
    local_cfg = ag.LocalOpenAIAgentConfig(
        model="test-model",
        base_url="http://127.0.0.1:9000/v1",
        system_instructions=tsi,
        capabilities=ag.CapabilitiesConfig(mcp_max_output_bytes=65536),
        mcp_servers=[types.McpStdioServer(name="t", command="echo", force_all_tools_eager=True)],
        skills_paths=[d],
    )
    local_strat = local_cfg.create_strategy(tool_runner=None, hook_runner=None)
    local_hc = local_strat._build_harness_config()
    assert local_cfg.capabilities.mcp_max_output_bytes == 65536
    assert list(local_hc.skills_paths) == [d]

    # Every extension in SUPPORTED_MEDIA_EXTS must actually be accepted by ag.from_file()
    for ext in sorted(SUPPORTED_MEDIA_EXTS):
        sample = pathlib.Path(d) / f"sample{ext}"
        sample.write_bytes(b"data")
        media = ag.from_file(sample)
        assert media is not None, f"from_file returned None for {ext}"

assert "path" in inspect.signature(ag.from_file).parameters
assert "id" in types.ToolCall.model_fields
assert "canonical_path" in types.ToolCall.model_fields
assert "id" in types.ToolResult.model_fields
assert hasattr(types, "AntigravityConnectionError")
print("OK")
"""
    res = _run_py(code)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"


@pytest.mark.sdk
def test_real_sdk_sigint_isolation_patch():
    if not _has_real_sdk():
        pytest.skip("google-antigravity SDK not installed")
    code = """
import asyncio
import os
import types as pytypes
import kontexta_cli.core.session  # triggers _install_harness_sigint_isolation
from google.antigravity.connections.local import local_connection as lc

fn = lc.LocalConnectionStrategy._spawn_harness_and_connect_ws
assert getattr(fn, "_kxtc_isolated", False) is True

class _StopAfterPopen(Exception):
    pass

recorded = []
orig_popen = lc.subprocess.Popen

def fake_popen(*args, **kwargs):
    recorded.append((args, kwargs))
    raise _StopAfterPopen()

lc.subprocess.Popen = fake_popen
dummy_self = pytypes.SimpleNamespace(_env={}, _save_dir="", _binary_path="/nonexistent/localharness")

try:
    try:
        asyncio.run(fn(dummy_self))
        raise AssertionError("Expected _StopAfterPopen sentinel")
    except _StopAfterPopen:
        pass
finally:
    assert lc.subprocess.Popen is fake_popen, "subprocess.Popen was not restored after wrapper exited"
    lc.subprocess.Popen = orig_popen

assert len(recorded) == 1
if os.name == "posix":
    assert recorded[0][1].get("start_new_session") is True
print("OK")
"""
    res = _run_py(code)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
