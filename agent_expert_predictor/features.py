"""Feature extraction for expert prediction.

Two feature views are provided, and they differ by *exactly* the block the
research question is about:

``adept``
    [layer one-hot, log1p(delta_t)/5, prev_expert one-hot]
    This is the ADEPT-style locality view: layer identity, recency of the
    last decision at this layer, and which experts the previous token used.
    It contains no agent information at all.

``agent``
    adept block
    + prompt-bucket one-hot (32 stable buckets of the system+task prompt hash)
    + last-tool one-hot (8 tool types + explicit ``unknown``)
    + workflow-state one-hot (explore / patch / test; ``unknown`` is the
      all-zero vector so it stays distinguishable from a real state)

``prompt``
    [layer one-hot, prompt-bucket one-hot] -- the static-signal-only control.

All features are float32 and dense; the vectors are tiny (<= ~140 dims) so a
forward pass is tens of microseconds, well inside the 5 ms/call budget.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .context import TOOL_VOCAB, WORKFLOW_STATES, AgentContext

DELTA_SCALE = 5.0  # log1p(delta_t) / DELTA_SCALE keeps the scalar O(1)


@dataclass(frozen=True)
class FeatureConfig:
    num_layers: int = 26
    num_experts: int = 64
    top_k: int = 6
    prompt_buckets: int = 32
    tools: Tuple[str, ...] = TOOL_VOCAB  # last entry is the explicit "unknown" bucket
    workflows: Tuple[str, ...] = WORKFLOW_STATES
    use_token_history: bool = False  # ablation: append a token-id bucket block

    @property
    def num_tools(self) -> int:
        return len(self.tools)

    @property
    def num_workflows(self) -> int:
        return len(self.workflows)

    @property
    def adept_dim(self) -> int:
        return self.num_layers + 1 + self.num_experts

    @property
    def prompt_dim(self) -> int:
        return self.num_layers + self.prompt_buckets

    @property
    def agent_dim(self) -> int:
        extra = self.prompt_buckets if self.use_token_history else 0
        return self.adept_dim + self.prompt_buckets + self.num_tools + self.num_workflows + extra


def prompt_bucket(prompt_hash: str, num_buckets: int) -> int:
    """Stable, process-independent bucketing of a prompt hash.

    md5 (not builtin hash) because Python string hashing is randomised per
    process, which would make online learning non-reproducible.
    """
    digest = hashlib.md5(prompt_hash.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % max(1, num_buckets)


def tool_index(last_tool: Optional[str], tools: Tuple[str, ...]) -> int:
    if last_tool is None:
        return len(tools) - 1  # explicit unknown bucket
    if last_tool in tools:
        return tools.index(last_tool)
    return len(tools) - 1


def workflow_index(state: str, workflows: Tuple[str, ...] = WORKFLOW_STATES) -> Optional[int]:
    if state in workflows:
        return workflows.index(state)
    return None


def _layer_block(v: np.ndarray, ctx: AgentContext) -> None:
    if 0 <= ctx.layer_id < len(v):
        v[ctx.layer_id] = 1.0


def _prev_expert_block(v: np.ndarray, ctx: AgentContext, num_experts: int, top_k: int, offset: int) -> None:
    for expert in list(ctx.prev_experts)[:top_k]:
        e = int(expert)
        if 0 <= e < num_experts:
            v[offset + e] = 1.0


def encode_adept(ctx: AgentContext, delta_t: int, cfg: FeatureConfig) -> np.ndarray:
    """ADEPT-style locality features: [layer, delta_t, prev_expert one-hot]."""
    v = np.zeros(cfg.adept_dim, dtype=np.float32)
    _layer_block(v, ctx)
    v[cfg.num_layers] = math.log1p(max(0, int(delta_t))) / DELTA_SCALE
    _prev_expert_block(v, ctx, cfg.num_experts, cfg.top_k, cfg.num_layers + 1)
    return v


def encode_prompt(ctx: AgentContext, cfg: FeatureConfig) -> np.ndarray:
    """Static prompt signal only: [layer one-hot, prompt bucket one-hot]."""
    v = np.zeros(cfg.prompt_dim, dtype=np.float32)
    _layer_block(v, ctx)
    v[cfg.num_layers + prompt_bucket(ctx.prompt_hash, cfg.prompt_buckets)] = 1.0
    return v


def encode_agent(ctx: AgentContext, delta_t: int, cfg: FeatureConfig) -> np.ndarray:
    """ADEPT features + static prompt + dynamic workflow/tool signals."""
    v = np.zeros(cfg.agent_dim, dtype=np.float32)
    offset = 0
    # --- ADEPT block ---
    _layer_block(v, ctx)
    v[cfg.num_layers] = math.log1p(max(0, int(delta_t))) / DELTA_SCALE
    _prev_expert_block(v, ctx, cfg.num_experts, cfg.top_k, cfg.num_layers + 1)
    offset = cfg.adept_dim
    # --- static agent signal: prompt hash bucket ---
    v[offset + prompt_bucket(ctx.prompt_hash, cfg.prompt_buckets)] = 1.0
    offset += cfg.prompt_buckets
    # --- dynamic agent signal: last tool (incl. unknown bucket) ---
    v[offset + tool_index(ctx.last_tool, cfg.tools)] = 1.0
    offset += cfg.num_tools
    # --- dynamic agent signal: workflow state (unknown => all zeros) ---
    idx = workflow_index(ctx.workflow_state, cfg.workflows)
    if idx is not None:
        v[offset + idx] = 1.0
    offset += cfg.num_workflows
    if cfg.use_token_history:
        # Ablation only: a bucket for the most recent token id.  Raw token ids
        # carry no semantic content in the synthetic generator, so this block
        # is expected to be redundant with last_tool.
        if ctx.token_history:
            digest = hashlib.md5(str(int(ctx.token_history[-1])).encode()).digest()
            bucket = int.from_bytes(digest[:4], "little") % max(1, cfg.prompt_buckets)
            v[offset + bucket] = 1.0
    return v


FEATURE_ENCODERS = {
    "adept": encode_adept,
    "prompt": encode_prompt,
    "agent": encode_agent,
}


def encode(kind: str, ctx: AgentContext, delta_t: int, cfg: FeatureConfig) -> np.ndarray:
    try:
        encoder = FEATURE_ENCODERS[kind]
    except KeyError as exc:
        raise ValueError(f"unknown feature kind {kind!r}; expected one of {sorted(FEATURE_ENCODERS)}") from exc
    if kind == "prompt":
        return encoder(ctx, cfg)
    return encoder(ctx, delta_t, cfg)


def feature_dim(kind: str, cfg: FeatureConfig) -> int:
    if kind == "adept":
        return cfg.adept_dim
    if kind == "prompt":
        return cfg.prompt_dim
    if kind == "agent":
        return cfg.agent_dim
    raise ValueError(f"unknown feature kind {kind!r}")