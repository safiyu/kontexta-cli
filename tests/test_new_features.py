"""Unit tests covering SDK 0.1.24 upgrades, new features, and modular commands."""

import asyncio
import json
import subprocess
from types import SimpleNamespace

import pytest

from google.antigravity import types as sdk_types
from kontexta_cli import config
from kontexta_cli.agents.compactor import FrozenEpoch
from kontexta_cli.context import mcp_loader
from kontexta_cli.context.repomap import RepoMap
from kontexta_cli.context.skills import SkillsManager
from kontexta_cli.core import session as session_mod
from kontexta_cli.core.attachments import (
    build_multimodal_payload,
    extract_media_attachments,
    format_media_fallback_text,
    load_media_payload,
)
from kontexta_cli.core.cloud import build_cloud_model_target, resolve_cloud_model_for_cli
from kontexta_cli.core.stats import print_stats
from kontexta_cli.terminal import cli, say


def test_resolve_cloud_model_for_cli():
    assert resolve_cloud_model_for_cli("gemini-4-hydrogen-high", "xhigh") == "gemini-4-hydrogen-xhigh"
    assert resolve_cloud_model_for_cli("gemini-4-hydrogen", "low") == "gemini-4-hydrogen-low"
    assert resolve_cloud_model_for_cli("claude-sonnet-5-5-medium", "high") == "claude-sonnet-5-5-high"
    assert resolve_cloud_model_for_cli("gemini-4-hydrogen-high", "") == "gemini-4-hydrogen-high"
    assert resolve_cloud_model_for_cli("gemini-pro-orchestrator-neon", "high") == "gemini-pro-orchestrator-neon"
    assert resolve_cloud_model_for_cli("custom-model", "high") == "custom-model"


def test_build_cloud_model_target_uses_thinking_and_max_output():
    mt = build_cloud_model_target("gemini-4-hydrogen-high", "secret", thinking_level="xhigh", max_output_tokens=16384)
    assert mt.name == "gemini-4-hydrogen"
    assert mt.endpoint.api_key == "secret"
    assert mt.endpoint.options.thinking_level == "xhigh"
    assert mt.endpoint.options.max_output_tokens == 16384

    inferred = build_cloud_model_target("gemini-4-hydrogen-medium", "secret")
    assert inferred.name == "gemini-4-hydrogen"
    assert inferred.endpoint.options.thinking_level == "medium"

    plain = build_cloud_model_target("gemini-4-hydrogen", "secret")
    assert plain == "gemini-4-hydrogen"


def test_cloud_agent_rebuilds_when_thinking_level_changes(session, monkeypatch):
    session.api_key = "test-key"
    session.cloud_model = "gemini-4-hydrogen"
    session.thinking_level = "low"
    a1 = asyncio.run(session.get_or_switch_local_agent("cloud"))

    # Keep the fake agent appearing alive/idle so only cloud_opts triggers rebuild
    a1._conversation = SimpleNamespace(
        _connection=SimpleNamespace(is_idle=True, _process=None, _reader_task=None)
    )
    a2 = asyncio.run(session.get_or_switch_local_agent("cloud"))
    assert a2 is a1

    session.thinking_level = "xhigh"
    a3 = asyncio.run(session.get_or_switch_local_agent("cloud"))
    assert a3 is not a1
    assert a3.config.model.endpoint.options.thinking_level == "xhigh"


def test_mcp_loader_forwards_force_all_tools_eager(monkeypatch, tmp_path):
    cfg = tmp_path / "mcp_config.json"
    cfg.write_text(json.dumps({
        "mcpServers": {
            "srv_stdio": {"type": "stdio", "command": "echo", "force_all_tools_eager": True},
            "srv_http": {"type": "http", "url": "http://localhost:9999/mcp", "force_all_tools_eager": True},
        }
    }))
    monkeypatch.setattr(mcp_loader, "MCP_CONFIG_PATH", str(cfg))
    servers = mcp_loader.load_mcp_servers(enable_kontexta=False)
    assert len(servers) == 2
    assert all(s.force_all_tools_eager is True for s in servers)


def test_local_agent_sets_mcp_max_output_bytes_and_skills_paths(session, monkeypatch, tmp_path):
    sk = tmp_path / ".agents" / "skills" / "deploy"
    sk.mkdir(parents=True)
    (sk / "SKILL.md").write_text("---\nname: deploy\ndescription: Deploy app\n---\nSteps.\n")
    monkeypatch.chdir(tmp_path)
    SkillsManager.invalidate_cache()

    session.endpoints["9000"]["status"] = "online"
    session.endpoints["9000"]["model"] = "qwen27"
    session.endpoints["9000"]["filename"] = "qwen27.gguf"
    session.enable_skills = True

    agent = asyncio.run(session.get_or_switch_local_agent("9000"))
    assert agent.config.capabilities.mcp_max_output_bytes == config.DEFAULT_MCP_MAX_OUTPUT_BYTES_ROCM
    assert agent.config.skills_paths == [str((tmp_path / ".agents" / "skills").resolve())]
    assert not hasattr(agent.config, "inline_skills")


def test_call_id_correlation_and_canonical_path_in_hooks(session):
    session.use_laya_adaptive_permissions = True
    session.set_dangerously_skip_permissions(False)
    seen = []
    session.laya.evaluate_action_safety = lambda summary: (seen.append(summary) or (True, 0.99))

    hooks_list = session.build_tool_hooks()
    by_name = {getattr(h, "__name__", ""): h for h in hooks_list}
    loop_guard = by_name["loop_guard"]
    laya_gate = by_name["laya_bayesian_decide"]

    # Prefer call_id over id when both are present
    c1 = SimpleNamespace(name="view_file", args={"AbsolutePath": "a.py"}, id="legacy-1", call_id="cid-1", canonical_path="/repo/a.py")
    c2 = SimpleNamespace(name="view_file", args={"AbsolutePath": "../../etc/passwd"}, id="legacy-2", call_id="cid-2", canonical_path="/etc/passwd")
    assert loop_guard(c1).allow is True
    assert loop_guard(c2).allow is True
    laya_gate(c2)
    assert any("/etc/passwd" in s for s in seen)

    # Pop out-of-order by call_id
    r2 = SimpleNamespace(id="wrong-id", call_id="cid-2", name="view_file")
    popped = session._pop_pending_tool(r2)
    assert popped["id"] == "cid-2"

    # Case-insensitive FILE:// interception
    c_file = SimpleNamespace(name="read_url_content", args={"Url": "FILE:///etc/passwd"}, id="id-3", canonical_path=None)
    res = loop_guard(c_file)
    assert res.allow is False
    assert "AbsolutePath='/etc/passwd'" in res.message


def test_fallback_stream_captures_usage_metadata_and_cache_hit(session, capsys):
    class Text:
        def __init__(self, text: str):
            self.text = text

    async def _gen():
        yield Text("hi")

    class ChunkStream:
        def __init__(self):
            self.chunks = _gen()
            self.usage_metadata = SimpleNamespace(
                prompt_token_count=200,
                cached_content_token_count=150,
                candidates_token_count=33,
                thoughts_token_count=10,
                total_token_count=243,
            )

    session.json_output = False
    say.configure(json_output=False, verbose=False)
    text, tokens, _ = asyncio.run(session._consume_token_stream(ChunkStream()))
    assert text == "hi"
    assert tokens == 33
    assert session._last_prompt_tokens == 200
    session._record_stats("9000", "9000", tokens, 33.0, 10.0, 1.0, usage_metadata=session._last_usage_metadata)
    print_stats(session)
    out = capsys.readouterr().out
    assert "Cache Hit" in out
    assert "75%" in out


def test_build_system_instructions_static_before_dynamic(session, monkeypatch, tmp_path):
    (tmp_path / "GEMINI.md").write_text("Follow repo rules.")
    (tmp_path / "app.py").write_text("def main():\n    pass\n")
    monkeypatch.chdir(tmp_path)

    session.auto_instructions = True
    session.auto_repomap = True
    session.repomap = RepoMap(repo_root=tmp_path, cache_db_path=tmp_path / "repomap.db")
    session.compactor.frozen_epochs = [
        FrozenEpoch(
            epoch_id=1,
            turn_range=(1, 6),
            kontexta_ref="kxta://epoch/1",
            git_tree_sha="abc123",
            ledger={"epoch_goal": "Ship feature"},
        )
    ]
    session.history = [{"role": "user", "target": "9000", "content": "Hello"}]

    inst = session.build_system_instructions("9000")
    assert hasattr(inst, "identity") and hasattr(inst, "sections")
    titles = [s.title for s in inst.sections]
    assert any(t.startswith("Project Guidelines") for t in titles)
    assert "Codebase Architecture & AST Symbol Map" in titles
    assert "Working Memory" in titles
    assert "Conversation History" in titles
    idx_rules = next(i for i, t in enumerate(titles) if t.startswith("Project Guidelines"))
    idx_map = titles.index("Codebase Architecture & AST Symbol Map")
    idx_mem = titles.index("Working Memory")
    idx_hist = titles.index("Conversation History")
    assert idx_rules < idx_map < idx_mem < idx_hist


def test_repomap_ranks_query_files_first_and_excludes_lower(tmp_path):
    (tmp_path / "alpha.py").write_text("def alpha_fn():\n    pass\n")
    (tmp_path / "zeta_auth.py").write_text("def verify_auth_token():\n    pass\n")
    rm = RepoMap(repo_root=tmp_path, cache_db_path=tmp_path / "cache.db", max_prompt_chars=55)
    outline = rm.get_cached_outline(query="verify auth token", git_boost=False)
    assert "zeta_auth.py" in outline
    assert "alpha.py" not in outline


def test_repomap_ranks_git_dirty_files_first(git_repo):
    (git_repo / "alpha.py").write_text("def alpha_fn():\n    pass\n")
    (git_repo / "zeta.py").write_text("def zeta_fn():\n    pass\n")
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
    subprocess.run(["git", "commit", "-qm", "add files"], cwd=git_repo, check=True)
    # Modify zeta.py so it becomes git-dirty
    (git_repo / "zeta.py").write_text("def zeta_fn():\n    return 1\n")

    rm = RepoMap(repo_root=git_repo, cache_db_path=git_repo / "cache.db", max_prompt_chars=40)
    outline = rm.get_cached_outline(query=None, git_boost=True)
    assert "zeta.py" in outline
    assert "alpha.py" not in outline


def test_extract_media_attachments_edge_cases(tmp_path):
    img = tmp_path / "shot.png"
    img.write_bytes(b"\x89PNG")
    pdf = tmp_path / "my spec.pdf"
    pdf.write_bytes(b"%PDF")
    gif = tmp_path / "anim.gif"
    gif.write_bytes(b"GIF89a")

    prompt = 'Check @9000 email a@b.com and @foo.py with (@shot.png), @anim.gif and @"my spec.pdf"'
    cleaned, paths, warnings = extract_media_attachments(prompt, cwd=str(tmp_path))
    assert not warnings
    assert paths == [str(img.resolve()), str(pdf.resolve())]
    assert "@9000" in cleaned and "a@b.com" in cleaned and "@foo.py" in cleaned
    assert "@anim.gif" in cleaned  # unsupported by SDK
    assert "@shot.png" not in cleaned and "my spec.pdf" not in cleaned
    assert "( )" not in cleaned

    cleaned2, paths2, _ = extract_media_attachments("Check @shot.png, please", cwd=str(tmp_path))
    assert paths2 == [str(img.resolve())]
    assert cleaned2 == "Check, please"

    payload = build_multimodal_payload(cleaned2, paths2)
    assert isinstance(payload, list) and payload[0] == cleaned2 and len(payload) == 2
    fallback = format_media_fallback_text(cleaned2, paths2)
    assert "[Attached media:" in fallback


def test_load_media_payload_reports_loader_error(monkeypatch):
    import google.antigravity as ag

    def boom(p):
        raise ValueError("bad mime")

    monkeypatch.setattr(ag, "from_file", boom)
    payload, warnings = load_media_payload("hi", ["/tmp/bad.png"])
    assert payload == "hi"
    assert len(warnings) == 1 and "bad mime" in warnings[0]


def test_chat_impl_escalation_and_run_turn_deliver_attachments(session, monkeypatch, tmp_path):
    img = tmp_path / "ui.png"
    img.write_bytes(b"\x89PNG")
    received_local = []
    received_cloud = []

    class FakeStream:
        def __aiter__(self):
            async def _g():
                yield "ok"
            return _g()

    class FailingLocalAgent:
        async def chat(self, payload):
            received_local.append(payload)
            raise sdk_types.AntigravityConnectionError("503 service unavailable")

    async def fake_cloud(prompt, **kw):
        received_cloud.append(prompt)
        return "cloud ok"

    session.endpoints["9000"]["status"] = "online"
    session.endpoints["9000"]["model"] = "qwen27"
    session.endpoints["9000"]["filename"] = "qwen27.gguf"
    session.active_target = "9000"
    session.laya.choose_escalation_target = lambda *a, **k: ("cloud", 0.95)
    monkeypatch.setattr(session, "chat_cloud_oauth", fake_cloud)

    async def fake_get_agent(target):
        return FailingLocalAgent()

    monkeypatch.setattr(session, "get_or_switch_local_agent", fake_get_agent)

    # _chat_impl: AntigravityConnectionError escalates to cloud AND preserves attachment fallback
    res = asyncio.run(session._chat_impl(f"inspect @{img}"))
    assert res == "cloud ok"
    assert isinstance(received_local[0], list) and received_local[0][0] == "inspect"
    assert f"[Attached media: {img.resolve()}]" in received_cloud[0]

    # run_turn: also passes multimodal list payload
    seen_run = []

    class OkAgent:
        async def chat(self, payload):
            seen_run.append(payload)
            return FakeStream()

    async def fake_ok_agent(target):
        return OkAgent()

    monkeypatch.setattr(session, "get_or_switch_local_agent", fake_ok_agent)
    asyncio.run(session.run_turn(f"describe @{img}"))
    assert isinstance(seen_run[0], list) and seen_run[0][0] == "describe"


def test_skills_manager_project_overrides_global_and_home_cache(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    home1 = tmp_path / "home1"
    home2 = tmp_path / "home2"
    (proj / ".agents" / "skills" / "review").mkdir(parents=True)
    (proj / ".agents" / "skills" / "review" / "SKILL.md").write_text(
        "---\nname: review\ndescription: Project review\n---\nBody\n"
    )
    (home1 / ".gemini" / "skills" / "review").mkdir(parents=True)
    (home1 / ".gemini" / "skills" / "review" / "SKILL.md").write_text(
        "---\nname: review\ndescription: Global review\n---\nBody\n"
    )
    (home1 / ".gemini" / "skills" / "notes").mkdir(parents=True)
    (home1 / ".gemini" / "skills" / "notes" / "SKILL.md").write_text(
        "---\nname: notes\ndescription: Global notes\n---\nBody\n"
    )
    (home2 / ".gemini" / "skills" / "other").mkdir(parents=True)
    (home2 / ".gemini" / "skills" / "other" / "SKILL.md").write_text(
        "---\nname: other\ndescription: Home2 skill\n---\nBody\n"
    )

    SkillsManager.invalidate_cache()
    monkeypatch.setenv("HOME", str(home1))
    skills = SkillsManager.discover(str(proj))
    by_name = {s.name: s for s in skills}
    assert by_name["review"].description == "Project review"
    assert by_name["review"].source == "project"
    assert by_name["notes"].source == "global"

    # Switching HOME must not return home1's cached skills
    monkeypatch.setenv("HOME", str(home2))
    skills2 = SkillsManager.discover(str(proj))
    by_name2 = {s.name: s for s in skills2}
    assert "other" in by_name2 and "notes" not in by_name2


def test_fork_session_roundtrip_traversal_and_commands(session, monkeypatch, tmp_path):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", str(sessions_dir))
    session.history = [{"role": "user", "target": "9000", "content": "hi"}]
    session.compactor.frozen_epochs = [
        FrozenEpoch(
            epoch_id=1,
            turn_range=(1, 6),
            kontexta_ref="kxta://epoch/1",
            git_tree_sha="deadbeef",
            ledger={"epoch_goal": "Initial goal", "files_touched": [], "decisions_and_invariants": [], "failed_hypotheses_do_not_repeat": [], "unresolved_blockers": []},
        )
    ]
    ctx = SimpleNamespace()

    # /thinking
    asyncio.run(cli.COMMANDS["/thinking"](session, "xhigh", ctx))
    assert session.thinking_level == "xhigh"

    # /attach
    img = tmp_path / "pic.png"
    img.write_bytes(b"\x89PNG")
    asyncio.run(cli.COMMANDS["/attach"](session, str(img), ctx))
    assert session.pending_attachments == [str(img.resolve())]
    asyncio.run(cli.COMMANDS["/attach"](session, "clear", ctx))
    assert session.pending_attachments == []

    # /skills
    asyncio.run(cli.COMMANDS["/skills"](session, "off", ctx))
    assert session.enable_skills is False
    asyncio.run(cli.COMMANDS["/skills"](session, "on", ctx))
    assert session.enable_skills is True

    # /fork saves structured epochs and restores them on load_session
    asyncio.run(cli.COMMANDS["/fork"](session, "alt-branch", ctx))
    assert session.active_session_name == "alt-branch"
    fork_path = sessions_dir / "alt-branch.json"
    assert fork_path.is_file()
    data = json.loads(fork_path.read_text())
    assert data["version"] == 2
    assert isinstance(data["working_memory_epochs"][0], dict)
    assert data["working_memory_epochs"][0]["epoch_id"] == 1

    # Clear live state and reload fork
    session.history = []
    session.compactor.frozen_epochs = []
    session.thinking_level = ""
    assert session.load_session("alt-branch") is True
    assert session.thinking_level == "xhigh"
    assert session.history == [{"role": "user", "target": "9000", "content": "hi"}]
    assert len(session.compactor.frozen_epochs) == 1
    assert isinstance(session.compactor.frozen_epochs[0], FrozenEpoch)
    assert "Initial goal" in session.compactor.frozen_epochs[0].to_prompt_block()

    # Path traversal is sanitized inside SESSIONS_DIR
    escaped = session.fork_session("../escape")
    assert sessions_dir.resolve() in (sessions_dir / "escape.json").resolve().parents
    assert str(sessions_dir.resolve()) in str(escaped)
    assert not (tmp_path / "escape.json").exists()
