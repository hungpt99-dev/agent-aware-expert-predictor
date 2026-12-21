"""Synthetic coding-agent trace generator (no model download required).

The generator imitates a coding-agent loop::

    state = "explore"
    for step in range(num_steps):
        tool = sample_tool(state)          # read_file / edit_file / run_test / ...
        emit tool-call token sequence
        emit observation token sequence
        if tool == "run_test" and test_passes:
            state = "patch" if random() < 0.5 else "explore"

Every emitted token is replicated across all MoE layers, producing one
``(AgentContext, actual_experts)`` pair per (token, layer).  The ground-truth
expert set is drawn from a per-(tool, state, layer) distribution that overlaps
with but differs from the global distribution, plus a weaker per-prompt shift.
That is the signal the agent-aware predictor is supposed to exploit.

Modes
-----
``default``
    Expert distribution depends on (prompt, tool, state, layer).  Tool/state
    switches change the distribution abruptly, which is where token-history
    predictors (ADEPT) fail and agent-context predictors should win.

``static``
    The distribution depends only on (prompt, layer); tool/state are ignored.
    Negative control: if agent context is what drives the gain, the advantage
    must shrink to ~0 here.

``periodic``
    The tool/state follow a fixed six-step workflow cycle.  The cache cannot
    hold the whole cycle, so LRU thrashes while a one-step-ahead predictor
    can learn the repeating pattern and prefetch it.

Ground truth per (token, layer)::

    dist = normalize(global + tool_state_boost * tool_state_set
                     + prompt_boost * prompt_set
                     + layer_noise * global)
    actual = top_k(dist)
    if same (tool, state) as the previous token at this layer and coin < p:
        actual = previous actual          # temporal persistence
    elif coin < swap_prob:               # router is not perfectly deterministic
        swap one top-k member with the next-best expert

The generator is calibrated so that the per-layer working set (distinct experts
appearing in any top-k) is well above a 45% cache, i.e. LRU-only misses a
substantial fraction of experts and prefetching has headroom.  Check
``meta["working_set_median"]`` / ``meta["oracle_top_k_mass"]`` when changing
the knobs.

Run directly to write a JSONL trace::

    python benchmarks/traces/synthetic_agent.py --out traces.jsonl --num-steps 500
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Make the repo root importable both as a script and as a module.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from agent_expert_predictor.context import (  # noqa: E402
    AgentContext,
    Trace,
    TracePair,
    make_prompt_hash,
)

TOOLS: Tuple[str, ...] = (
    "read_file",
    "edit_file",
    "run_test",
    "grep",
    "write_file",
    "git_diff",
    "install_dep",
    "search_web",
)

PROMPTS: Dict[str, Tuple[str, str]] = {
    "fix_failing_test": (
        "You are a senior engineer on a fast-moving codebase. "
        "Reproduce the failure, read the relevant tests, then patch the minimal cause. "
        "Always run the test suite before finishing.",
        "Fix the failing integration test in the billing service without changing the public API.",
    ),
    "add_feature": (
        "You are a senior engineer on a fast-moving codebase. "
        "Explore the surrounding modules, keep changes small and reviewable, "
        "and add tests for new behaviour.",
        "Add cursor pagination to the search endpoint and update the client.",
    ),
    "refactor_module": (
        "You are a senior engineer on a fast-moving codebase. "
        "Refactor for clarity without changing behaviour; run the full suite after each step.",
        "Split the legacy notification service into policy and delivery concerns.",
    ),
}

STATES = ("explore", "patch", "test")
STATE_TRANSITIONS = {"explore": ("patch", "test"), "patch": ("explore", "test"), "test": ("explore", "patch")}


@dataclass
class GeneratorConfig:
    num_steps: int = 500
    num_layers: int = 26
    num_experts: int = 64
    top_k: int = 6
    tokens_per_step: int = 4
    seed: int = 0
    mode: str = "default"  # "default" | "static" | "periodic"
    tool_persistence: float = 0.15
    tool_switch_prob: float = 0.60  # probability of a free (non-workflow) tool choice
    prompt_switch_prob: float = 0.04
    tool_state_boost: float = 2.0
    prompt_boost: float = 0.20
    layer_noise: float = 0.15
    swap_prob: float = 0.10
    expert_bytes: int = 4 * 1024 * 1024
    bandwidth_bytes_per_s: float = 5_000_000_000.0
    compute_ms_per_token: float = 30.0
    vocab_size: int = 512
    history_len: int = 8
    set_sample_uniform: bool = True  # sample boost sets across all 64 experts
    n_groups: int = 48  # disjoint expert regions per task type (eviction pressure)
    group_core: int = 2  # always-hot experts shared by every group
    drift_interval: int = 75  # shift the hot set every N steps (0 disables)
    cold_prob: float = 0.05  # per-token chance of a cold expert outside the top-k
    ambiguous_history: bool = False  # paired same-history / different-context episodes
    ambiguous_k: int = 8  # shared token-history length in ambiguous mode


class SyntheticAgentTraceGenerator:
    """Generate a replayable agent trace with known ground truth."""

    def __init__(self, cfg: GeneratorConfig):
        self.cfg = cfg
        if cfg.mode not in ("default", "static"):
            raise ValueError("mode must be 'default' or 'static'")
        if cfg.num_experts < cfg.top_k:
            raise ValueError("num_experts must be >= top_k")
        self.rng = np.random.default_rng(cfg.seed)
        self._prompt_hashes = {
            name: make_prompt_hash(system, task) for name, (system, task) in PROMPTS.items()
        }
        self._build_distributions()

    # -- distributions ------------------------------------------------------
    def _build_distributions(self) -> None:
        cfg = self.cfg
        rng = self.rng
        E = cfg.num_experts

        # Global Zipf-like baseline: a few always-useful experts.
        ranks = np.arange(1, E + 1, dtype=np.float64)
        self.global_p = ranks ** (-0.9)
        self.global_p /= self.global_p.sum()

        # Per-prompt boost sets (14 experts) and per-(tool, state) boost sets
        # (20 experts).  Uniform sampling spreads the boost sets across the
        # expert table, keeping the per-layer working set well above a 45%
        # cache instead of collapsing onto the global top-10.
        probs = self.global_p / self.global_p.sum()
        set_p = None if cfg.set_sample_uniform else probs
        self.prompt_sets = {
            name: np.sort(rng.choice(E, size=min(14, E), replace=False, p=set_p))
            for name in PROMPTS
        }

        # Partition the expert table into disjoint regions and assign each
        # (tool, state) task type to one region.  This models task-specialized
        # expert groups and creates real eviction pressure: switching task type
        # moves the working set to a different region, which a small per-layer
        # cache cannot hold.  Two globally-useful core experts are added to
        # every region so the distributions still overlap.
        order = rng.permutation(E)
        groups = np.array_split(order, max(1, cfg.n_groups))
        core = np.sort(rng.choice(E, size=min(cfg.group_core, E), replace=False, p=probs))
        combos = [(tool, state) for tool in TOOLS for state in STATES]
        # Shuffle the group assignment: with a fixed (tool, state) ordering, a
        # cycling tool sequence would revisit groups periodically and the
        # cache would look artificially good.
        shuffled = [combos[i] for i in rng.permutation(len(combos))]
        self.ts_sets = {}
        for i, combo in enumerate(shuffled):
            region = np.sort(groups[i % len(groups)])
            self.ts_sets[combo] = np.sort(np.unique(np.concatenate([region, core])))

        # Per-layer multiplicative noise: layers differ, but not completely
        # independently, so cross-layer statistical strength remains usable.
        self.layer_noise = rng.normal(0.0, cfg.layer_noise, size=(cfg.num_layers, E)).astype(np.float64)

        self._cache: Dict[Tuple[int, str, str, str], np.ndarray] = {}

    def distribution(self, layer_id: int, prompt: str, tool: str, state: str) -> np.ndarray:
        key = (layer_id, prompt, tool, state)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        cfg = self.cfg
        v = self.global_p.copy()
        if cfg.mode == "default":
            v[self.ts_sets[(tool, state)]] += cfg.tool_state_boost
            v[self.prompt_sets[prompt]] += cfg.prompt_boost
        v = v * (1.0 + self.layer_noise[layer_id])
        np.clip(v, 1e-12, None, out=v)
        v /= v.sum()
        self._cache[key] = v
        return v

    def top_k(self, layer_id: int, prompt: str, tool: str, state: str, k: Optional[int] = None) -> List[int]:
        k = k or self.cfg.top_k
        d = self.distribution(layer_id, prompt, tool, state)
        return np.argsort(-d, kind="stable")[:k].tolist()

    def oracle_top_k_coverage(self) -> float:
        """Mean probability mass of the top-k under each context distribution.

        This is the mass ceiling for a perfect context model; it is *not* the
        prediction ceiling (the top-k is a deterministic function of context).
        """
        cfg = self.cfg
        total = 0.0
        count = 0
        for layer in range(cfg.num_layers):
            for prompt in PROMPTS:
                for tool in TOOLS:
                    for state in STATES:
                        d = self.distribution(layer, prompt, tool, state)
                        total += float(np.sort(d)[-cfg.top_k:].sum())
                        count += 1
        return total / count if count else 0.0

    def working_set(self) -> List[int]:
        """Distinct experts appearing in any top-k, per layer (over all contexts)."""
        cfg = self.cfg
        out = []
        for layer in range(cfg.num_layers):
            seen = set()
            for prompt in PROMPTS:
                for tool in TOOLS:
                    for state in STATES:
                        seen.update(self.top_k(layer, prompt, tool, state, cfg.top_k))
            out.append(len(seen))
        return out

    # -- trace construction --------------------------------------------------
    def generate(self) -> Trace:
        cfg = self.cfg
        if cfg.ambiguous_history:
            return self._generate_ambiguous()
        rng = self.rng
        L, E, k = cfg.num_layers, cfg.num_experts, cfg.top_k

        pairs: List[TracePair] = []
        history: List[int] = []
        prev_by_layer: Dict[int, Tuple[Optional[str], Optional[str], List[int]]] = {}
        cold_injections = 0

        state = "explore"
        tool = str(rng.choice(TOOLS))
        prompt = str(rng.choice(list(PROMPTS.keys())))
        prompt_hash = self._prompt_hashes[prompt]

        for step in range(cfg.num_steps):
            if cfg.drift_interval > 0 and step > 0 and step % cfg.drift_interval == 0:
                # Context drift: move the prompt and tool so the per-(tool,state)
                # region -- and therefore the hot set -- shifts to a different
                # group.  This is the agent switching files/tasks.
                prompt = str(rng.choice([p for p in PROMPTS if p != prompt]))
                tool = str(rng.choice(TOOLS))
            if rng.random() < cfg.prompt_switch_prob:
                prompt = str(rng.choice(list(PROMPTS.keys())))
                prompt_hash = self._prompt_hashes[prompt]
            # Workflow-conditioned tool sampling: each state has a preferred tool
            # mixture, so the next tool is often inferable from the current one
            # (explore -> read/grep, patch -> edit/write, test -> run_test).
            # This is the workflow signal the predictor is supposed to exploit.
            preferred = {
                "explore": ("read_file", "grep"),
                "patch": ("edit_file", "write_file", "git_diff"),
                "test": ("run_test",),
            }.get(state, TOOLS)
            if rng.random() < cfg.tool_switch_prob:
                tool = str(rng.choice(TOOLS))
            else:
                tool = str(rng.choice(preferred))
            # Rule-based state transitions after a test run (the coding-agent
            # loop: test -> patch or explore).
            if tool == "run_test" and rng.random() < 0.60:
                state = "patch" if rng.random() < 0.5 else "explore"

            for j in range(cfg.tokens_per_step):
                token_id = step * cfg.tokens_per_step + j
                token_value = int(rng.integers(0, cfg.vocab_size))
                history = (history + [token_value])[-cfg.history_len:]

                for layer in range(L):
                    prev_tool, prev_state, prev_experts = prev_by_layer.get(layer, (None, None, []))
                    same_ctx = prev_tool == tool and prev_state == state
                    if same_ctx and rng.random() < cfg.tool_persistence and prev_experts:
                        actual = list(prev_experts)
                    else:
                        actual = self.top_k(layer, prompt, tool, state, k)
                        if rng.random() < cfg.swap_prob and len(actual) == k:
                            d = self.distribution(layer, prompt, tool, state)
                            chosen = set(actual)
                            rest = [int(e) for e in np.argsort(-d, kind="stable") if int(e) not in chosen]
                            if rest:
                                actual = list(actual)
                                actual[int(rng.integers(0, k))] = rest[0]
                    if rng.random() < cfg.cold_prob:
                        # Cold injection: force one expert outside the current
                        # top-k, simulating a jump to a new file/task.
                        d = self.distribution(layer, prompt, tool, state)
                        chosen = set(actual)
                        rest = [int(e) for e in np.argsort(-d, kind="stable") if int(e) not in chosen]
                        if rest:
                            actual = list(actual)
                            actual[int(rng.integers(0, len(actual)))] = int(rng.choice(rest))
                            cold_injections += 1
                    ctx = AgentContext(
                        prompt_hash=prompt_hash,
                        last_tool=tool,
                        workflow_state=state,
                        token_history=list(history),
                        layer_id=layer,
                        prev_experts=list(prev_experts) if prev_experts else [],
                    )
                    pairs.append(TracePair(ctx=ctx, actual_experts=actual, token_id=token_id))
                    prev_by_layer[layer] = (tool, state, actual)

        ws = self.working_set()
        return Trace(
            pairs=pairs,
            num_layers=L,
            num_experts=E,
            top_k=k,
            expert_bytes=cfg.expert_bytes,
            bandwidth_bytes_per_s=cfg.bandwidth_bytes_per_s,
            compute_ms_per_token=cfg.compute_ms_per_token,
            meta={
                "generator": "synthetic_agent",
                "mode": cfg.mode,
                "seed": cfg.seed,
                "num_steps": cfg.num_steps,
                "tokens_per_step": cfg.tokens_per_step,
                "prompts": list(PROMPTS.keys()),
                "tools": list(TOOLS),
                "tool_persistence": cfg.tool_persistence,
                "tool_switch_prob": cfg.tool_switch_prob,
                "swap_prob": cfg.swap_prob,
                "n_groups": cfg.n_groups,
                "tool_state_boost": cfg.tool_state_boost,
                "drift_interval": cfg.drift_interval,
                "cold_prob": cfg.cold_prob,
                "cold_injections": cold_injections,
                "oracle_top_k_mass": self.oracle_top_k_coverage(),
                "working_set_median": float(np.median(ws)),
                "working_set_max": int(max(ws)),
            },
        )

    def _generate_ambiguous(self) -> Trace:
        """Paired same-history / different-context episodes.

        Each slot contains: a shared K-token segment, agent A's current token,
        the same shared K-token segment, then agent B's current token.  A and B
        therefore have identical last-K token histories and identical previous
        experts, but different prompt_hash/workflow_state/tool and different
        ground-truth experts.  A token-history-only predictor cannot tell them
        apart; an agent-context predictor can.
        """
        cfg = self.cfg
        rng = self.rng
        L, k = cfg.num_layers, cfg.top_k
        K = cfg.ambiguous_k
        tokens_per_slot = 2 * (K + 1)
        num_slots = max(1, (cfg.num_steps * cfg.tokens_per_step) // tokens_per_slot)
        agents = (
            ("agent_a", "add_feature", "edit_file", "explore"),
            ("agent_b", "refactor_module", "edit_file", "patch"),
        )
        shared_prompt, shared_tool, shared_state = "refactor_module", "grep", "test"

        pairs: List[TracePair] = []
        token_id = 0
        history: List[int] = []
        prev_by_layer: Dict[int, Tuple[Optional[str], Optional[str], List[int]]] = {}

        def emit(prompt: str, tool: str, state: str, token_value: int, score: bool = True) -> None:
            nonlocal token_id, history
            history = (history + [token_value])[-K:]
            hist = list(history)
            for layer in range(L):
                prev_tool, prev_state, prev_experts = prev_by_layer.get(layer, (None, None, []))
                actual = self.top_k(layer, prompt, tool, state, k)
                ctx = AgentContext(
                    prompt_hash=self._prompt_hashes[prompt],
                    last_tool=tool,
                    workflow_state=state,
                    token_history=list(hist),
                    layer_id=layer,
                    prev_experts=list(prev_experts) if prev_experts else [],
                )
                pairs.append(TracePair(ctx=ctx, actual_experts=actual, token_id=token_id, score=score))
                prev_by_layer[layer] = (tool, state, actual)
            token_id += 1

        for _ in range(num_slots):
            shared_values = [int(rng.integers(0, cfg.vocab_size)) for _ in range(K)]
            current_value = int(rng.integers(0, cfg.vocab_size))
            for rep, (_name, prompt, tool, state) in enumerate(agents):
                for value in shared_values:
                    emit(shared_prompt, shared_tool, shared_state, value, score=False)
                emit(prompt, tool, state, current_value, score=True)

        ws = self.working_set()
        return Trace(
            pairs=pairs,
            num_layers=L,
            num_experts=cfg.num_experts,
            top_k=k,
            expert_bytes=cfg.expert_bytes,
            bandwidth_bytes_per_s=cfg.bandwidth_bytes_per_s,
            compute_ms_per_token=cfg.compute_ms_per_token,
            meta={
                "generator": "synthetic_agent",
                "mode": "ambiguous",
                "seed": cfg.seed,
                "ambiguous_k": K,
                "num_slots": num_slots,
                "agents": [a[0] for a in agents],
                "oracle_top_k_mass": self.oracle_top_k_coverage(),
                "working_set_median": float(np.median(ws)),
                "working_set_max": int(max(ws)),
            },
        )


def generate_trace(
    num_steps: int = 500,
    num_layers: int = 26,
    num_experts: int = 64,
    top_k: int = 6,
    seed: int = 0,
    mode: str = "default",
    tokens_per_step: int = 2,
    n_groups: int = 48,
    tool_state_boost: float = 2.0,
    tool_switch_prob: float = 0.60,
    drift_interval: int = 75,
    cold_prob: float = 0.05,
    ambiguous_history: bool = False,
    ambiguous_k: int = 8,
    **kwargs,
) -> Trace:
    cfg = GeneratorConfig(
        num_steps=num_steps,
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        seed=seed,
        mode=mode,
        tokens_per_step=tokens_per_step,
        n_groups=n_groups,
        tool_state_boost=tool_state_boost,
        tool_switch_prob=tool_switch_prob,
        drift_interval=drift_interval,
        cold_prob=cold_prob,
        ambiguous_history=ambiguous_history,
        ambiguous_k=ambiguous_k,
        **kwargs,
    )
    return SyntheticAgentTraceGenerator(cfg).generate()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a synthetic coding-agent trace (JSONL).")
    parser.add_argument("--out", default=os.path.join("benchmarks", "results", "synthetic_trace.jsonl"))
    parser.add_argument("--num-steps", type=int, default=500)
    parser.add_argument("--num-layers", type=int, default=26)
    parser.add_argument("--num-experts", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--tokens-per-step", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", default="default", choices=["default", "static"])
    parser.add_argument("--ambiguous-history", action="store_true",
                        help="paired same-history/different-context episodes")
    parser.add_argument("--ambiguous-k", type=int, default=8)
    parser.add_argument("--drift-interval", type=int, default=75)
    parser.add_argument("--cold-prob", type=float, default=0.05)
    parser.add_argument("--n-groups", type=int, default=48)
    parser.add_argument("--tool-state-boost", type=float, default=2.0)
    parser.add_argument("--tool-switch-prob", type=float, default=0.60)
    args = parser.parse_args(argv)

    trace = generate_trace(
        num_steps=args.num_steps,
        num_layers=args.num_layers,
        num_experts=args.num_experts,
        top_k=args.top_k,
        seed=args.seed,
        mode=args.mode,
        tokens_per_step=args.tokens_per_step,
        n_groups=args.n_groups,
        tool_state_boost=args.tool_state_boost,
        tool_switch_prob=args.tool_switch_prob,
        drift_interval=args.drift_interval,
        cold_prob=args.cold_prob,
        ambiguous_history=args.ambiguous_history,
        ambiguous_k=args.ambiguous_k,
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    trace.to_jsonl(args.out)
    print(
        f"wrote {len(trace.pairs)} pairs ({trace.num_tokens} tokens x {trace.num_layers} layers) "
        f"to {args.out} (mode={args.mode}, oracle top-{args.top_k} mass="
        f"{trace.meta['oracle_top_k_mass']:.3f}, working-set median={trace.meta['working_set_median']:.0f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())