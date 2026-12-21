"""Agent context and trace I/O.

The :class:`AgentContext` dataclass is the single object that crosses the
predictor/backend boundary.  It intentionally carries *no* expert ids for the
current token: a predictor may only look at the static agent context (prompt,
tool, workflow), the previous token's experts at this layer, and its own
internal state.  That is what makes the prediction causal and the benchmark
honest.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "AgentContext",
    "TracePair",
    "Trace",
    "make_prompt_hash",
    "load_trace",
    "trace_to_jsonl",
    "WORKFLOW_STATES",
    "TOOL_VOCAB",
]

WORKFLOW_STATES: Tuple[str, ...] = ("explore", "patch", "test")
TOOL_VOCAB: Tuple[str, ...] = (
    "read_file",
    "edit_file",
    "run_test",
    "grep",
    "write_file",
    "git_diff",
    "install_dep",
    "search_web",
    "unknown",
)


def make_prompt_hash(system_prompt: str, task_prompt: str) -> str:
    """Stable SHA-256 prefix of the concatenated system+task prompt.

    Uses sha256 (not builtin ``hash``) so buckets are identical across
    processes and machines -- important for reproducibility.
    """
    payload = system_prompt + "\x00" + task_prompt
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class AgentContext:
    prompt_hash: str              # hash of stable system+task prompt
    last_tool: Optional[str]      # e.g. "read_file", "edit_file", "run_test"
    workflow_state: str           # "explore" | "patch" | "test" | "unknown"
    token_history: List[int]      # last N token ids
    layer_id: int
    prev_experts: List[int] = field(default_factory=list)  # experts at layer-1

    def __post_init__(self) -> None:
        # Normalise cheaply so downstream code never has to defend itself.
        if self.workflow_state not in WORKFLOW_STATES and self.workflow_state != "unknown":
            self.workflow_state = "unknown"
        if self.last_tool is not None and self.last_tool not in TOOL_VOCAB:
            # Unknown tools map to the explicit "unknown" bucket rather than
            # silently creating new one-hot dimensions.
            self.last_tool = "unknown"
        self.prev_experts = [int(e) for e in self.prev_experts]
        self.token_history = [int(t) for t in self.token_history]

    # -- serialisation ----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentContext":
        return cls(
            prompt_hash=str(data["prompt_hash"]),
            last_tool=data.get("last_tool"),
            workflow_state=str(data.get("workflow_state", "unknown")),
            token_history=[int(t) for t in data.get("token_history", [])],
            layer_id=int(data["layer_id"]),
            prev_experts=[int(e) for e in data.get("prev_experts", [])],
        )


@dataclass
class TracePair:
    """One (token, layer) prediction event.

    A single decoded token activates every MoE layer, so a trace contains one
    pair per (token, layer).  Replaying a pair means: predict for that layer,
    then update with the ground-truth experts that the router actually picked.
    """

    ctx: AgentContext
    actual_experts: List[int]
    token_id: int = 0
    score: bool = True  # False for context-only pairs (ambiguous-history shared K)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "token_id": self.token_id,
            "layer_id": self.ctx.layer_id,
            "prompt_hash": self.ctx.prompt_hash,
            "last_tool": self.ctx.last_tool,
            "workflow_state": self.ctx.workflow_state,
            "prev_experts": list(self.ctx.prev_experts),
            "actual_experts": list(self.actual_experts),
            "token_history": list(self.ctx.token_history),
            "score": self.score,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TracePair":
        return cls(
            ctx=AgentContext.from_dict(data),
            actual_experts=[int(e) for e in data["actual_experts"]],
            token_id=int(data.get("token_id", 0)),
            score=bool(data.get("score", True)),
        )


@dataclass
class Trace:
    """Replayable trace: ordered (token, layer) pairs plus metadata."""

    pairs: List[TracePair]
    num_layers: int
    num_experts: int
    top_k: int
    expert_bytes: int
    bandwidth_bytes_per_s: float = 5_000_000_000.0
    compute_ms_per_token: float = 30.0
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_tokens(self) -> int:
        return max((p.token_id for p in self.pairs), default=-1) + 1 if self.pairs else 0

    def tokens(self) -> Iterable[List[TracePair]]:
        """Yield pairs grouped by token, in token order."""
        if not self.pairs:
            return
        current: Optional[int] = None
        bucket: List[TracePair] = []
        for pair in self.pairs:
            if current is None:
                current = pair.token_id
            if pair.token_id != current:
                yield bucket
                bucket = []
                current = pair.token_id
            bucket.append(pair)
        if bucket:
            yield bucket

    def to_jsonl(self, path: str) -> None:
        meta = {
            "type": "meta",
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "expert_bytes": self.expert_bytes,
            "bandwidth_bytes_per_s": self.bandwidth_bytes_per_s,
            "compute_ms_per_token": self.compute_ms_per_token,
        }
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(meta) + "\n")
            for pair in self.pairs:
                fh.write(json.dumps(pair.to_dict()) + "\n")


def load_trace(path: str) -> Trace:
    """Load a JSONL trace.

    Schema (one object per line; a ``"type": "meta"`` line is optional and
    supplies model geometry, the remaining lines are prediction events)::

        {"type": "meta", "num_layers": 26, "num_experts": 64, "top_k": 6,
         "expert_bytes": 4194304, "bandwidth_bytes_per_s": 5e9,
         "compute_ms_per_token": 30.0}
        {"token_id": 0, "layer_id": 0, "prompt_hash": "a1b2...",
         "last_tool": "read_file", "workflow_state": "explore",
         "prev_experts": [12, 7, 3], "actual_experts": [5, 9, 31],
         "token_history": [101, 205]}

    ``prev_experts`` are the router-selected experts at this layer for the
    previous token (empty for the first token of a layer).  Lines may arrive
    grouped by token or interleaved; replay order is preserved.
    """
    pairs: List[TracePair] = []
    meta: Dict[str, Any] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:  # pragma: no cover - malformed file
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            if data.get("type") == "meta":
                meta.update({k: v for k, v in data.items() if k != "type"})
                continue
            pairs.append(TracePair.from_dict(data))

    if not pairs:
        raise ValueError(f"{path}: trace contains no prediction events")

    num_layers = int(meta.get("num_layers", max(p.ctx.layer_id for p in pairs) + 1))
    num_experts = int(meta.get("num_experts", max(max(p.actual_experts) for p in pairs) + 1))
    top_k = int(meta.get("top_k", 6))
    expert_bytes = int(meta.get("expert_bytes", 4 * 1024 * 1024))
    bandwidth = float(meta.get("bandwidth_bytes_per_s", 5_000_000_000))
    compute_ms = float(meta.get("compute_ms_per_token", 30.0))

    # Keep layer ids dense and in range; the simulator indexes arrays by layer.
    for p in pairs:
        if not 0 <= p.ctx.layer_id < num_layers:
            raise ValueError(f"{path}: layer_id {p.ctx.layer_id} outside [0,{num_layers})")
        if not p.actual_experts:
            raise ValueError(f"{path}: empty actual_experts at token {p.token_id} layer {p.ctx.layer_id}")
        if any(e < 0 or e >= num_experts for e in p.actual_experts):
            raise ValueError(f"{path}: expert id out of range at token {p.token_id} layer {p.ctx.layer_id}")

    return Trace(
        pairs=pairs,
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        expert_bytes=expert_bytes,
        bandwidth_bytes_per_s=bandwidth,
        compute_ms_per_token=compute_ms,
        meta=meta,
    )