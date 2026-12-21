"""Tests for the v2 benchmark: shared-bandwidth mode, oracle-bounded gates,
calibrated r*, and the ambiguous-history trace."""

from __future__ import annotations

import pytest

from agent_expert_predictor import FeatureConfig, build_predictor
from agent_expert_predictor.adapters.base import PrefetchSimulator, SimConfig
from benchmarks.bench_predictor import (
    evaluate_gates,
    find_rstar,
    gates_markdown,
    oracle_bound,
)
from benchmarks.traces.synthetic_agent import generate_trace


def _trace(num_steps: int = 200, **kw):
    params = dict(
        num_steps=num_steps,
        tokens_per_step=4,
        num_layers=26,
        num_experts=64,
        top_k=6,
        seed=0,
        n_groups=48,
        tool_state_boost=2.0,
        tool_switch_prob=0.60,
        drift_interval=75,
        cold_prob=0.05,
    )
    params.update(kw)
    return generate_trace(**params)


def _sim(trace, capacity, bandwidth_mode):
    return SimConfig(
        capacity_per_layer=capacity,
        expert_bytes=trace.expert_bytes,
        bandwidth_bytes_per_s=trace.bandwidth_bytes_per_s,
        compute_ms_per_token=trace.compute_ms_per_token,
        prefetch_mode="budget",
        bandwidth_mode=bandwidth_mode,
    )


def _run(trace, name, capacity, bandwidth_mode):
    cfg = FeatureConfig(num_layers=trace.num_layers, num_experts=trace.num_experts, top_k=trace.top_k)
    predictor = None if name is None else build_predictor(name, cfg)
    return PrefetchSimulator(trace, _sim(trace, capacity, bandwidth_mode)).run(predictor, 0.12)


def test_shared_bandwidth_mode_contends_and_precision_translates():
    """Shared mode must slow prefetching (bandwidth contention) and let the
    higher-precision Agent-aware predictor beat ADEPT-like on tok/s."""
    trace = _trace(num_steps=250)
    capacity = max(trace.top_k, int(round(0.12 * trace.num_experts)))  # 8
    free = {name: _run(trace, name, capacity, "free") for name in (None, "adept_like", "agent_aware")}
    shared = {name: _run(trace, name, capacity, "shared") for name in (None, "adept_like", "agent_aware")}

    # LRU is identical in both modes (no prefetch traffic).
    assert shared[None].decode_tok_s == pytest.approx(free[None].decode_tok_s, rel=1e-9)
    # Prefetching in shared mode consumes bandwidth and stalls more than free mode.
    assert shared["adept_like"].stall_ms_per_token > free["adept_like"].stall_ms_per_token
    assert shared["adept_like"].decode_tok_s < free["adept_like"].decode_tok_s
    # Higher precision should produce a measurable shared-mode speedup.
    assert shared["agent_aware"].decode_tok_s > shared["adept_like"].decode_tok_s
    # The extra metadata exposes the shared-budget formula.
    assert shared["adept_like"].extra["shared_available_bw_mean_bps"] > 0
    assert shared["adept_like"].extra["shared_available_bw_mean_bps"] < trace.bandwidth_bytes_per_s


def test_free_mode_matches_legacy_behaviour():
    """The default free mode must not apply shared-bandwidth contention."""
    trace = _trace(num_steps=120)
    capacity = max(trace.top_k, int(round(0.12 * trace.num_experts)))
    free = _run(trace, "adept_like", capacity, "free")
    assert free.extra["shared_available_bw_mean_bps"] == 0.0
    assert free.stall_ms_per_token >= 0.0


def _fake_rows(residency, lru_tok, agent_tok, oracle_tok, lru_hit=0.9, agent_hit=0.9,
               agent_prec=0.7, adept_prec=0.6):
    def row(key, hit, prec, tok):
        return {
            "key": key,
            "predictor": key,
            "residency": residency,
            "hit_rate": hit,
            "prefetch_precision": prec,
            "decode_tok_s": tok,
            "latency_ms_max": 0.01,
            "bandwidth_mode": "free",
            "generator_mode": "default",
        }
    return [
        row("none", lru_hit, None, lru_tok),
        row("adept_like", lru_hit - 0.01, adept_prec, lru_tok * 1.02),
        row("agent_aware", agent_hit, agent_prec, agent_tok),
        row("oracle", 1.0, 1.0, oracle_tok),
    ]


def test_speedup_gate_is_na_when_oracle_ceiling_below_1_5():
    rows = _fake_rows(0.45, lru_tok=30.0, agent_tok=30.3, oracle_tok=33.0)  # bound 1.10x
    gates = evaluate_gates(rows, 0.45)
    speedup = next(g for g in gates if g["gate"].startswith("Speedup vs LRU-only"))
    assert speedup["pass"] is None
    assert speedup["result"].startswith("N/A (ceiling 1.10x < 1.5x)")
    md = gates_markdown(gates)
    assert "| Gate | Threshold | Result | Note |" in md
    assert "N/A (ceiling 1.10x < 1.5x)" in md
    # Never a FAIL for a ceiling-bound gate.
    assert not any(g["pass"] is False and g["gate"].startswith("Speedup") for g in gates)


def test_speedup_gate_evaluates_when_oracle_ceiling_reaches_1_5():
    rows = _fake_rows(0.12, lru_tok=20.0, agent_tok=22.0, oracle_tok=31.0)  # bound 1.55x, agent 1.10x
    gates = evaluate_gates(rows, 0.12)
    speedup = next(g for g in gates if g["gate"].startswith("Speedup vs LRU-only"))
    assert speedup["pass"] is False
    md = gates_markdown(gates)
    assert "FAIL" in md


def test_find_rstar_prefers_calibrated_lowest_residency():
    rows = []
    # 0.12: oracle 1.56x, LRU hit 87.12% -> calibrated r*
    rows += _fake_rows(0.12, lru_tok=21.35, agent_tok=23.50, oracle_tok=33.33,
                       lru_hit=0.8712, agent_hit=0.904)
    # 0.45: oracle 1.10x, LRU hit 97.8% -> not eligible
    rows += _fake_rows(0.45, lru_tok=30.42, agent_tok=30.71, oracle_tok=33.33,
                       lru_hit=0.978, agent_hit=0.9804)
    r, note = find_rstar(rows, [0.12, 0.45], "free", "default")
    assert r == 0.12
    assert "85-89" in note


def test_ambiguous_trace_scores_only_current_tokens_and_agent_wins_top1():
    trace = _trace(num_steps=300, ambiguous_history=True, ambiguous_k=8)
    assert any(not p.score for p in trace.pairs)
    assert any(p.score for p in trace.pairs)

    # There must be pairs with identical history/prev but different prompt hashes.
    groups = {}
    for p in trace.pairs:
        if p.ctx.layer_id != 0:
            continue
        key = (tuple(p.ctx.token_history), tuple(p.ctx.prev_experts))
        groups.setdefault(key, set()).add(p.ctx.prompt_hash)
    ambiguous = [hashes for hashes in groups.values() if len(hashes) > 1]
    assert ambiguous

    cfg = FeatureConfig(num_layers=trace.num_layers, num_experts=trace.num_experts, top_k=trace.top_k)
    capacity = max(trace.top_k, int(round(0.12 * trace.num_experts)))
    adept = PrefetchSimulator(trace, _sim(trace, capacity, "free")).run(
        build_predictor("adept_like", cfg), 0.12
    )
    agent = PrefetchSimulator(trace, _sim(trace, capacity, "free")).run(
        build_predictor("agent_aware", cfg), 0.12
    )
    # The isolating top-1 metric should favor agent context on the ambiguous
    # current pairs; set-level metrics can be tied by the shared group_core.
    assert agent.scored_top1_accuracy > adept.scored_top1_accuracy