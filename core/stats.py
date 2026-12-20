"""Session telemetry dataclasses and usage ledger (/stats)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from ..terminal import say


@dataclass(slots=True)
class ContextZoneTelemetry:
    target: str
    model_id: str
    n_ctx_max: int                    # Hardware slot max context (e.g., 32768 on :9000, 16384 on :9002)
    kv_cached_tokens: int             # Actual n_past tokens held in llama-server KV slot 0

    # Zone 1: Static System Prefix (100% KV-cached)
    instructions_tokens: int          # GEMINI.md / antigravity.md / AGENTS.md
    repomap_tokens: int               # <1.5ms AST symbol outline
    mcp_schema_tokens: int            # Kontexta (kxta) + tool declarations

    # Zone 2: Append-Only Frozen Epochs (KV-cached prefix)
    frozen_epoch_count: int
    frozen_epoch_tokens: int

    # Zone 3: Sliding Active Window
    pruned_turn_tokens: int           # Tier-0 pruned tool outputs (Turns N-5 .. N-3)
    verbatim_turn_tokens: int         # Unpruned recent turns (Turns N-2 .. N)
    tier0_saved_tokens: int           # Tokens saved by Tier-0 deterministic pruning

    # Compactor trigger watermark (e.g., 75% of n_ctx_max)
    compaction_watermark_ratio: float = 0.75

    @property
    def zone1_tokens(self) -> int:
        return self.instructions_tokens + self.repomap_tokens + self.mcp_schema_tokens

    @property
    def zone2_tokens(self) -> int:
        return self.frozen_epoch_tokens

    @property
    def zone3_tokens(self) -> int:
        return self.pruned_turn_tokens + self.verbatim_turn_tokens

    @property
    def total_used_tokens(self) -> int:
        return self.zone1_tokens + self.zone2_tokens + self.zone3_tokens

    @property
    def headroom_tokens(self) -> int:
        return max(0, self.n_ctx_max - self.total_used_tokens)

    @property
    def utilization_pct(self) -> float:
        return (self.total_used_tokens / self.n_ctx_max * 100.0) if self.n_ctx_max else 0.0

    @property
    def kv_prefix_hit_pct(self) -> float:
        if self.total_used_tokens == 0:
            return 100.0
        cached = min(self.kv_cached_tokens, self.total_used_tokens)
        return (cached / self.total_used_tokens) * 100.0


@dataclass
class TurnReceipt:
    target: str
    model_id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_tokens: int = 0
    ttft_ms: float = 0.0
    elapsed_s: float = 0.0
    files_changed: int = 0
    commands_run: int = 0

    @property
    def tok_per_sec(self) -> float:
        return self.completion_tokens / self.elapsed_s if self.elapsed_s > 0 else 0.0


def _short_count(n: float) -> str:
    n = int(n)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M".replace(".0M", "M")
    if n >= 100_000:
        return f"{n / 1000:.0f}k"
    if n >= 1000:
        return f"{n / 1000:.1f}k".replace(".0k", "k")
    return str(n)


def record_stats(
    session: Any,
    routed: str,
    final: str,
    tokens: int,
    tps: Optional[float],
    ttft_ms: Optional[float],
    dur: Optional[float],
    usage_metadata: Optional[Any] = None,
) -> None:
    session._last_tps = tps
    st = session.stats.setdefault(final, {})
    st["turns"] = st.get("turns", 0) + 1
    st["tokens"] = st.get("tokens", 0) + tokens
    st["seconds"] = st.get("seconds", 0.0) + (dur or 0.0)
    if usage_metadata:
        st["prompt_tokens"] = st.get("prompt_tokens", 0) + (getattr(usage_metadata, "prompt_token_count", 0) or 0)
        st["candidates_tokens"] = st.get("candidates_tokens", 0) + (getattr(usage_metadata, "candidates_token_count", 0) or 0)
        st["cached_tokens"] = st.get("cached_tokens", 0) + (getattr(usage_metadata, "cached_content_token_count", 0) or 0)
        st["thoughts_tokens"] = st.get("thoughts_tokens", 0) + (getattr(usage_metadata, "thoughts_token_count", 0) or 0)
        st["total_tokens"] = st.get("total_tokens", 0) + (getattr(usage_metadata, "total_token_count", 0) or 0)
    if tps:
        st["tps_sum"] = st.get("tps_sum", 0.0) + tps
        st["tps_n"] = st.get("tps_n", 0) + 1
    if ttft_ms:
        st["ttft_sum"] = st.get("ttft_sum", 0.0) + ttft_ms
        st["ttft_n"] = st.get("ttft_n", 0) + 1
    if routed != final:
        origin = session.stats.setdefault(routed, {})
        origin["escalations"] = origin.get("escalations", 0) + 1


def print_stats(session: Any) -> None:
    if not session.stats:
        say.dim("(no turns recorded yet this session)")
        return
    rows = []
    for tgt, st in sorted(session.stats.items()):
        tps = f"{st['tps_sum'] / st['tps_n']:.1f}" if st.get("tps_n") else "-"
        ttft = f"{st['ttft_sum'] / st['ttft_n']:.0f}ms" if st.get("ttft_n") else "-"
        label = session.endpoints[tgt]["name"] if tgt in session.endpoints else ("Cloud" if tgt == "cloud" else tgt)
        rows.append([
            label,
            str(int(st.get("turns", 0))),
            str(int(st.get("tokens", 0))),
            tps,
            ttft,
            f"{st.get('seconds', 0.0):.1f}s",
            str(int(st.get("escalations", 0))),
            str(int(st.get("errors", 0))),
        ])
    say.group("Session usage")
    say.table("", ["Target", "Turns", "Tokens", "Avg tok/s", "Avg TTFT", "Time", "Escalated away", "Errors"], rows)

    has_telemetry = any(
        st.get("prompt_tokens") or st.get("thoughts_tokens") or st.get("candidates_tokens")
        for st in session.stats.values()
    )
    if has_telemetry:
        meta_rows = []
        for tgt, st in sorted(session.stats.items()):
            if st.get("prompt_tokens") or st.get("thoughts_tokens") or st.get("candidates_tokens"):
                label = session.endpoints[tgt]["name"] if tgt in session.endpoints else ("Cloud" if tgt == "cloud" else tgt)
                prompt_tok = int(st.get("prompt_tokens", 0))
                cached_tok = int(st.get("cached_tokens", 0))
                cache_hit = f"{(cached_tok / prompt_tok * 100):.0f}%" if prompt_tok > 0 else "-"
                meta_rows.append([
                    label,
                    str(prompt_tok),
                    str(cached_tok),
                    cache_hit,
                    str(int(st.get("thoughts_tokens", 0))),
                    str(int(st.get("candidates_tokens", 0))),
                    str(int(st.get("total_tokens", 0))),
                ])
        if meta_rows:
            say.table(
                "SDK Usage Metadata Telemetry",
                ["Target", "Prompt Tok", "Cached Tok", "Cache Hit", "Thinking Tok", "Candidate Tok", "Total Tok"],
                meta_rows,
            )
    else:
        say.dim("Cloud token counts are word-count estimates.")
