import asyncio
import json

import pytest

from kontexta_cli.agents import compactor
from kontexta_cli.agents.compactor import ContextCurator
from kontexta_cli.core.coordinator import CudaCoordinator


@pytest.fixture(autouse=True)
def no_real_llamashift(monkeypatch):
    monkeypatch.setattr(compactor, "wake_compactor", lambda port=9002, **k: {"ok": False, "reason": "disabled in tests", "log_tail": "", "elapsed": 0.0, "warnings": []})


def _history(n):
    return [{"role": "user", "target": "9000", "content": f"turn {n_}"} for n_ in range(n)]


def test_background_synthesis_runs_and_releases_slot(session, monkeypatch):
    calls = []
    monkeypatch.setattr(ContextCurator, "synthesize_context_cuda_sync", staticmethod(lambda s, t: calls.append(len(t)) or "SUMMARY"))
    session.history = _history(24)  # 12 turns; the default window keeps 6 turns (12 entries)

    async def go():
        ContextCurator.trigger_background_synthesis(session)
        await asyncio.sleep(0.2)

    asyncio.run(go())
    assert calls == [12]
    assert CudaCoordinator.state() == "idle"
    assert len(session.history) == 14  # 2 summary entries + 12 recent entries


def test_subagent_preempts_compaction_and_slot_recovers(session, monkeypatch):
    monkeypatch.setattr(ContextCurator, "synthesize_context_cuda_sync", staticmethod(lambda s, t: "SUMMARY"))
    session.history = _history(24)

    async def go():
        ContextCurator.trigger_background_synthesis(session)
        CudaCoordinator.reserve_for_subagent()
        await asyncio.sleep(0.2)
        assert CudaCoordinator.state() == "subagent"
        await CudaCoordinator.release_from_subagent()

    asyncio.run(go())
    assert CudaCoordinator.can_compact()


def test_no_synthesis_when_history_short(session, monkeypatch):
    calls = []
    monkeypatch.setattr(ContextCurator, "synthesize_context_cuda_sync", staticmethod(lambda s, t: calls.append(1)))
    session.history = _history(4)

    async def go():
        ContextCurator.trigger_background_synthesis(session)
        await asyncio.sleep(0.1)

    asyncio.run(go())
    assert calls == [] and CudaCoordinator.state() == "idle"


def test_recent_window_is_measured_in_turns_not_entries(session, monkeypatch):
    calls = []
    monkeypatch.setattr(ContextCurator, "synthesize_context_cuda_sync", staticmethod(lambda s, t: calls.append(len(t)) or "S"))
    session.max_recent_turns = 3
    session.history = _history(6)  # exactly 3 turns: nothing is older than the window

    async def go():
        ContextCurator.trigger_background_synthesis(session)
        await asyncio.sleep(0.1)

    asyncio.run(go())
    assert calls == [] and len(session.history) == 6

    session.history = _history(10)  # 5 turns: 2 turns (4 entries) are older than the window
    asyncio.run(go())
    assert calls == [4]
    assert len(session.history) == 2 + 6


def test_compact_history_default_keeps_window_in_entries(session, monkeypatch):
    monkeypatch.setattr(ContextCurator, "synthesize_context_cuda_sync", staticmethod(lambda s, t: "S"))
    session.max_recent_turns = 2
    session.history = _history(10)
    removed = ContextCurator.compact_history(session, silent=True)
    assert removed == 6
    assert len(session.history) == 2 + 4


def test_context_estimate_does_not_summarize(session, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("estimate must not run inference")
    monkeypatch.setattr(session, "summarize_history_sync", boom)
    session.history = _history(30)
    metrics = ContextCurator.get_context_metrics(session, "cloud")
    assert metrics["tokens"] > 0


def test_completion_parser_handles_reasoning_and_thinking_tags():
    from kontexta_cli.agents.compactor import _parse_completion_response

    # Standard content
    assert _parse_completion_response({"choices": [{"message": {"content": "Clean summary"}}]}) == "Clean summary"

    # Empty content with reasoning_content fallback
    assert _parse_completion_response({"choices": [{"message": {"content": "", "reasoning_content": "Reasoning summary"}}]}) == "Reasoning summary"

    # None content with reasoning_content fallback
    assert _parse_completion_response({"choices": [{"message": {"content": None, "reasoning_content": "Deep reasoning"}}]}) == "Deep reasoning"

    # Content with <think>...</think> and post-think output
    assert _parse_completion_response({"choices": [{"message": {"content": "<think>pondering</think>Final working memory"}}]}) == "Final working memory"

    # Content where thinking consumed everything (no post-think)
    assert _parse_completion_response({"choices": [{"message": {"content": "<think>Thinking summary extracted</think>"}}]}) == "Thinking summary extracted"

    # Unclosed <think> tag (thinking was in flight or truncated)
    assert _parse_completion_response({"choices": [{"message": {"content": "<think>Incomplete thinking that did not close"}}]}) == "Incomplete thinking that did not close"

    # Fully empty response returns None
    assert _parse_completion_response({"choices": [{"message": {"content": "   ", "reasoning_content": ""}}]}) is None
    assert _parse_completion_response({}) is None


def test_fallback_to_rocm_when_cuda_returns_empty(session, monkeypatch):
    monkeypatch.setattr(ContextCurator, "synthesize_context_cuda_sync", staticmethod(lambda s, t: None))
    monkeypatch.setattr(ContextCurator, "synthesize_context_rocm_sync", staticmethod(lambda s, t: "ROCM SUMMARY"))
    session.endpoints["9000"]["status"] = "online"
    session.history = _history(10)

    removed = ContextCurator.compact_history(session, keep_recent=4, silent=True)
    assert removed == 6
    assert "ROCM SUMMARY" in session.history[0]["content"]
    assert "AMD ROCm (:9000)" in session.history[0]["content"]


def test_fallback_to_cloud_when_local_gpus_return_empty(session, monkeypatch):
    monkeypatch.setattr(ContextCurator, "synthesize_context_cuda_sync", staticmethod(lambda s, t: None))
    monkeypatch.setattr(ContextCurator, "synthesize_context_rocm_sync", staticmethod(lambda s, t: None))
    monkeypatch.setattr(ContextCurator, "synthesize_context_cloud_sync", staticmethod(lambda s, t: "CLOUD SUMMARY"))
    session.has_oauth = True
    session.history = _history(10)

    removed = ContextCurator.compact_history(session, keep_recent=4, silent=True)
    assert removed == 6
    assert "CLOUD SUMMARY" in session.history[0]["content"]
    assert "Google Cloud" in session.history[0]["content"]


def test_fallback_to_deterministic_extractor_when_all_fail(session, monkeypatch):
    monkeypatch.setattr(ContextCurator, "synthesize_context_cuda_sync", staticmethod(lambda s, t: None))
    monkeypatch.setattr(ContextCurator, "synthesize_context_rocm_sync", staticmethod(lambda s, t: None))
    monkeypatch.setattr(ContextCurator, "synthesize_context_cloud_sync", staticmethod(lambda s, t: None))
    session.has_oauth = False

    session.history = [
        {"role": "user", "target": "9000", "content": "Fix bug in terminal/cli.py and run pytest"},
        {"role": "assistant", "target": "9000", "content": "Ran pytest and modified terminal/cli.py. Error: Traceback occurred."},
        {"role": "user", "target": "9000", "content": "Now update core/session.py"},
        {"role": "assistant", "target": "9000", "content": "Updated core/session.py successfully."},
        {"role": "user", "target": "9000", "content": "recent 1"},
        {"role": "assistant", "target": "9000", "content": "recent 2"},
    ]

    removed = ContextCurator.compact_history(session, keep_recent=2, silent=True)
    assert removed == 4
    content = session.history[0]["content"]
    assert "Deterministic Extractive Synthesizer" in content
    assert "Goals & Requirements" in content
    assert "Fix bug in terminal/cli.py" in content
    assert "`terminal/cli.py`" in content or "`core/session.py`" in content
    assert "Traceback" in content or "pytest" in content


def test_compaction_sanitizes_empty_turns(session, monkeypatch):
    monkeypatch.setattr(ContextCurator, "synthesize_context_cuda_sync", staticmethod(lambda s, t: "OK"))
    session.history = [
        {"role": "user", "target": "9000", "content": "old turn 1"},
        {"role": "assistant", "target": "9000", "content": "old turn 2"},
        {"role": "user", "target": "9000", "content": "recent turn 1"},
        {"role": "assistant", "target": "9000", "content": "   "},  # Corrupted empty turn
        {"role": "user", "target": "9000", "content": "recent turn 2"},
    ]

    removed = ContextCurator.compact_history(session, keep_recent=3, silent=True)
    assert removed == 2
    # Ensure no empty content message remains in history
    for entry in session.history:
        assert entry["content"].strip() != ""


def test_subsequent_compaction_compacts_conversation_turns(session, monkeypatch):
    """Ensures repeated compactions do not get stuck just re-compacting the summary entries."""
    monkeypatch.setattr(ContextCurator, "synthesize_context_cuda_sync", staticmethod(lambda s, t: "SYNTHESIS"))
    session.history = [
        {"role": "user", "target": "9000", "content": "turn 1 u"},
        {"role": "assistant", "target": "9000", "content": "turn 1 a"},
        {"role": "user", "target": "9000", "content": "turn 2 u"},
        {"role": "assistant", "target": "9000", "content": "turn 2 a"},
        {"role": "user", "target": "9000", "content": "turn 3 u"},
        {"role": "assistant", "target": "9000", "content": "turn 3 a"},
    ]
    # First compaction: keeps 2 entries (1 turn verbatim), compacts turns 1 and 2
    removed1 = ContextCurator.compact_history(session, keep_recent=2, silent=True)
    assert removed1 == 4
    assert len(session.history) == 2 + 2  # summary + companion + turn 3

    # Add 2 more turns (turns 4 and 5)
    session.history.extend([
        {"role": "user", "target": "9000", "content": "turn 4 u"},
        {"role": "assistant", "target": "9000", "content": "turn 4 a"},
        {"role": "user", "target": "9000", "content": "turn 5 u"},
        {"role": "assistant", "target": "9000", "content": "turn 5 a"},
    ])
    # Now session.history has: summary pair + turn 3 + turn 4 + turn 5 (8 entries)
    # Second compaction: keep recent 2 entries (turn 5). It must compact prior summary + turns 3 & 4!
    removed2 = ContextCurator.compact_history(session, keep_recent=2, silent=True)
    assert removed2 == 2 + 4  # prior summary (2) + turns 3 and 4 (4)
    assert len(session.history) == 2 + 2  # summary + companion + turn 5
    assert session.history[2]["content"] == "turn 5 u"
    assert session.history[3]["content"] == "turn 5 a"


def test_compaction_prunes_massive_tool_outputs(session, monkeypatch):
    """Ensures large tool/terminal outputs in preserved recent turns are pruned to save tokens."""
    monkeypatch.setattr(ContextCurator, "synthesize_context_cuda_sync", staticmethod(lambda s, t: "OK"))
    huge_output = "Line of grep/cat output\n" * 200  # ~4800 chars
    session.history = [
        {"role": "user", "target": "9000", "content": "read big file"},
        {"role": "assistant", "target": "9000", "content": "old output"},
        {"role": "user", "target": "9000", "content": "run command"},
        {"role": "assistant", "target": "9000", "content": huge_output},
    ]
    ContextCurator.compact_history(session, keep_recent=2, silent=True)
    # The recent assistant output should be pruned
    recent_entry = session.history[-1]
    assert len(recent_entry["content"]) < len(huge_output)
    assert "Elided" in recent_entry["content"]


def test_cloud_synthesis_duration_flag(session, monkeypatch):
    """Verifies that agy CLI receives a valid Go duration string for --print-timeout."""
    captured_cmd = []

    def mock_run(cmd, **kwargs):
        captured_cmd.extend(cmd)
        class Res:
            returncode = 0
            stdout = "SYNTHESIZED WORKING MEMORY"
        return Res()

    monkeypatch.setattr("subprocess.run", mock_run)
    session.has_oauth = True
    turns = [{"role": "user", "content": "test"}]
    res = ContextCurator.synthesize_context_cloud_sync(session, turns)
    assert res == "SYNTHESIZED WORKING MEMORY"
    assert "--print-timeout" in captured_cmd
    idx = captured_cmd.index("--print-timeout")
    timeout_val = captured_cmd[idx + 1]
    assert timeout_val.endswith("s") and timeout_val[:-1].isdigit()


def test_query_local_endpoint_passes_enable_thinking_false_and_max_tokens(monkeypatch):
    """Verifies that _query_local_endpoint sets enable_thinking: False and max_tokens=2048."""
    import urllib.request
    from kontexta_cli.agents import compactor
    from kontexta_cli.agents.compactor import _query_local_endpoint

    posted_json = []

    class MockResp:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def read(self):
            return json.dumps({"choices": [{"message": {"content": "Compact summary"}}]}).encode("utf-8")

    def mock_urlopen(req, timeout=None):
        posted_json.append(json.loads(req.data.decode("utf-8")))
        return MockResp()

    monkeypatch.setattr(compactor.urllib.request, "urlopen", mock_urlopen)
    res = _query_local_endpoint("http://127.0.0.1:9002/v1", "granite", "sys", "log")
    assert res == "Compact summary"
    assert len(posted_json) == 1
    payload = posted_json[0]
    assert payload["max_tokens"] == 2048
    assert payload.get("chat_template_kwargs") == {"enable_thinking": False}


def test_query_local_endpoint_fails_fast_on_connection_refused(monkeypatch):
    """Verifies that connection refused fails immediately without wasting a retry."""
    import urllib.error
    from kontexta_cli.agents.compactor import _query_local_endpoint

    post_attempts = 0

    def mock_urlopen(req, timeout=None):
        nonlocal post_attempts
        post_attempts += 1
        raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))

    monkeypatch.setattr(compactor.urllib.request, "urlopen", mock_urlopen)
    res = _query_local_endpoint("http://127.0.0.1:9002/v1", "granite", "sys", "log")
    assert res is None
    assert post_attempts == 1


