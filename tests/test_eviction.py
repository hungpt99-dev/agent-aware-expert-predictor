"""Tests for prediction-based eviction.

Run with:  .venv/bin/python -m pytest tests/test_eviction.py -q

The tests cover the policy mechanics (next-use protection, hybrid LRU
tie-break, the 2 ms decision budget, oracle copy reduction, current-context
only, and predict_scores shape/side effects), plus the LRU baseline
equivalence against the original ExpertLRU.
"""

import numpy as np
import pytest

from agent_expert_predictor import FeatureConfig, build_predictor
from agent_expert_predictor.adapters.base import (
    ExpertCache,
    ExpertLRU,
    PrefetchSimulator,
    SimConfig,
)
from agent_expert_predictor.context import AgentContext
from benchmarks.traces.synthetic_agent import generate_trace

NUM_LAYERS = 26
NUM_EXPERTS = 64
TOP_K = 6
CAPACITY = 8  # 0.12 * 64, the calibrated r* capacity


def make_ctx(layer=0, prev=None, tool="read_file", state="explore", prompt="p1",
             history=(1, 2, 3)):
    return AgentContext(
        prompt_hash=prompt,
        last_tool=tool,
        workflow_state=state,
        token_history=list(history),
        layer_id=layer,
        prev_experts=list(prev or []),
    )


def make_trace(num_steps=30, tokens_per_step=2, seed=0):
    return generate_trace(
        num_steps=num_steps,
        tokens_per_step=tokens_per_step,
        num_layers=NUM_LAYERS,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        seed=seed,
        mode="default",
    )


def make_sim(policy, lookahead=16, alpha=0.7, beta=0.2, gamma=0.1):
    return SimConfig(
        capacity_per_layer=CAPACITY,
        expert_bytes=4 * 1024 * 1024,
        bandwidth_bytes_per_s=5.0 * 1024 ** 3,
        compute_ms_per_token=30.0,
        prefetch_mode="budget",
        bandwidth_mode="free",
        eviction_policy=policy,
        evict_alpha=alpha,
        evict_beta=beta,
        evict_gamma=gamma,
        eviction_lookahead=lookahead,
    )


def test_next_use_never_evicts_topk_next_layer():
    # A clearly cold expert (score 0) must not be evicted while a next-layer
    # top-K expert (score > 0) is resident.
    scores = np.zeros(NUM_EXPERTS)
    scores[3] = 0.90
    scores[7] = 0.80
    scores[11] = 0.70
    cache = ExpertCache(
        4,
        policy="next_use",
        score_fn=lambda layer, ctx, token_id: scores,
        layer_id=0,
    )
    for expert in [0, 1, 2, 3]:
        cache.put(expert, token_id=0)
    cache.put(4, token_id=1)
    assert 3 in cache
    victim = cache.eviction_records[-1]["expert"]
    assert victim in {0, 1, 2}, f"evicted top-K next-layer expert {victim}"


def test_hybrid_zero_weights_fall_back_to_lru_tiebreak():
    scores = np.zeros(NUM_EXPERTS)
    cache = ExpertCache(
        3,
        policy="hybrid",
        alpha=0.0,
        beta=0.0,
        gamma=0.0,
        score_fn=lambda layer, ctx, token_id: scores,
        layer_id=0,
    )
    for expert in [1, 2, 3]:
        cache.put(expert, token_id=0)
    cache.put(4, token_id=1)
    assert cache.eviction_records[-1]["expert"] == 1  # oldest, LRU tie-break


def test_eviction_decision_ms_within_budget():
    trace = make_trace(num_steps=100, tokens_per_step=4)
    cfg = FeatureConfig(num_layers=trace.num_layers, num_experts=trace.num_experts,
                        top_k=trace.top_k)
    predictor = build_predictor("agent_aware", cfg, seed=0)
    result = PrefetchSimulator(trace, make_sim("hybrid")).run(
        predictor, residency=CAPACITY / trace.num_experts
    )
    assert result.effective_eviction_policy == "hybrid"
    assert result.eviction_decisions > 0
    assert result.eviction_decision_ms_p99 <= 2.0, result.eviction_decision_ms_p99


def test_oracle_eviction_reduces_copies_vs_lru():
    trace = make_trace(num_steps=30, tokens_per_step=2)
    cfg = FeatureConfig(num_layers=trace.num_layers, num_experts=trace.num_experts,
                        top_k=trace.top_k)
    predictor = build_predictor("agent_aware", cfg, seed=0)
    lru = PrefetchSimulator(trace, make_sim("lru")).run(
        predictor, residency=CAPACITY / trace.num_experts
    )
    oracle = PrefetchSimulator(trace, make_sim("oracle")).run(
        predictor, residency=CAPACITY / trace.num_experts
    )
    assert oracle.expert_copies < lru.expert_copies, (
        lru.expert_copies,
        oracle.expert_copies,
    )


def test_eviction_uses_only_current_context():
    """The eviction scorer must never see a future AgentContext/actuals."""
    trace = make_trace(num_steps=60, tokens_per_step=2)
    cfg = FeatureConfig(num_layers=trace.num_layers, num_experts=trace.num_experts,
                        top_k=trace.top_k)
    inner = build_predictor("agent_aware", cfg, seed=0)
    records = []

    class Spy:
        name = "agent_aware"
        uses_oracle = False

        def predict_scores(self, ctx, layer_id=None):
            records.append(
                (
                    ctx.layer_id,
                    ctx.prompt_hash,
                    ctx.last_tool,
                    ctx.workflow_state,
                    tuple(ctx.token_history),
                    tuple(ctx.prev_experts),
                )
            )
            return inner.predict_scores(ctx, layer_id=layer_id)

        def predict(self, ctx, top_k=6):
            return inner.predict(ctx, top_k=top_k)

        def update(self, ctx, actual_experts):
            inner.update(ctx, actual_experts)

        def reset(self):
            inner.reset()

    spy = Spy()
    result = PrefetchSimulator(trace, make_sim("hybrid")).run(
        spy, residency=CAPACITY / trace.num_experts
    )
    assert result.eviction_decisions > 0
    assert records, "eviction scorer was never called"

    # Current (token, layer) contexts, for matching the recorded non-layer
    # fields.  The recorded layer_id is the lookahead layer; the non-layer
    # fields must come from a current pair at or before that layer.
    current = []
    for ti, token_pairs in enumerate(trace.tokens()):
        for pair in token_pairs:
            current.append((pair.ctx.layer_id, ti, pair.ctx))

    for layer, prompt, tool, state, history, prev in records:
        matches = [
            (pair_layer, ti, ctx)
            for (pair_layer, ti, ctx) in current
            if ctx.prompt_hash == prompt
            and ctx.last_tool == tool
            and ctx.workflow_state == state
            and tuple(ctx.token_history) == history
            and tuple(ctx.prev_experts) == prev
        ]
        assert matches, f"recorded context is not a current trace context: {prompt}/{tool}/{state}"
        # The recorded layer is a lookahead layer of the matched current pair.
        assert any(layer >= pair_layer for pair_layer, _, _ in matches)


def test_predict_scores_shape_side_effect_free_and_onehots():
    for name in ["frequency", "last_expert", "adept_like", "agent_aware", "oracle"]:
        predictor = build_predictor(name, FeatureConfig(
            num_layers=NUM_LAYERS, num_experts=NUM_EXPERTS, top_k=TOP_K
        ), seed=0)
        ctx = make_ctx(prev=[1, 2, 3])
        if name == "oracle":
            predictor.set_next_actual([4, 5, 6])
        first = predictor.predict_scores(ctx)
        second = predictor.predict_scores(ctx)
        assert first.shape == (NUM_EXPERTS,)
        assert np.all(np.isfinite(first))
        assert np.array_equal(first, second), f"{name}.predict_scores mutated state"
        if name == "last_expert":
            assert first[1] == first[2] == first[3] == 1.0
            assert np.count_nonzero(first) == 3
        if name == "oracle":
            assert set(np.flatnonzero(first).tolist()) == {4, 5, 6}


def test_lru_cache_matches_reference_ordering():
    sequence = [1, 2, 3, 4, 2, 5, 1, 6, 3, 7, 2, 8]
    new = ExpertCache(4, policy="lru")
    old = ExpertLRU(4)
    for i, expert in enumerate(sequence):
        new.put(expert, token_id=i)
        old.put(expert)
        assert list(new.keys()) == list(old.keys())
        assert new.evictions == old.evictions