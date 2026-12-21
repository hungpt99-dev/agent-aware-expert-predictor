"""Tests for the expert predictors.

Run with:  .venv/bin/python -m pytest tests/ -q
"""

import os

import numpy as np
import pytest

from agent_expert_predictor import FeatureConfig, build_predictor
from agent_expert_predictor.context import AgentContext

NUM_LAYERS = 8
NUM_EXPERTS = 32
TOP_K = 6

CFG = FeatureConfig(num_layers=NUM_LAYERS, num_experts=NUM_EXPERTS, top_k=TOP_K)

# Every registered predictor except the oracle (which needs look-ahead).
PREDICTORS = [
    "frequency",
    "last_expert",
    "adept_like",
    "adept_mlp",
    "agent_lr",
    "agent_aware",
    "prompt_only",
]


def make_ctx(layer=0, prev=None, tool="read_file", state="explore", prompt="p1", history=(1, 2, 3)):
    return AgentContext(
        prompt_hash=prompt,
        last_tool=tool,
        workflow_state=state,
        token_history=list(history),
        layer_id=layer,
        prev_experts=list(prev or []),
    )


def _random_experts(rng, k=TOP_K):
    return [int(e) for e in rng.choice(NUM_EXPERTS, size=k, replace=False)]


@pytest.mark.parametrize("name", PREDICTORS)
def test_predict_returns_exactly_top_k_ints(name):
    p = build_predictor(name, CFG, seed=0)
    ctx = make_ctx()
    out = p.predict(ctx, top_k=TOP_K)
    assert len(out) == TOP_K
    assert all(isinstance(e, int) for e in out)
    assert all(0 <= e < NUM_EXPERTS for e in out)
    assert len(set(out)) == TOP_K


@pytest.mark.parametrize("name", PREDICTORS)
def test_update_with_empty_prev_experts_does_not_crash(name):
    p = build_predictor(name, CFG, seed=0)
    ctx = make_ctx(prev=[])
    p.predict(ctx, top_k=TOP_K)
    p.update(ctx, [1, 2, 3])

    # update() without a preceding predict() must also be safe
    ctx2 = make_ctx(layer=3, prev=[])
    p.update(ctx2, [4, 5])
    out = p.predict(ctx2, top_k=TOP_K)
    assert len(out) == TOP_K


def test_save_load_roundtrip():
    p = build_predictor("agent_aware", CFG, seed=0)
    rng = np.random.default_rng(0)
    ctx = make_ctx()
    for i in range(30):
        p.predict(ctx, top_k=TOP_K)
        p.update(ctx, _random_experts(rng))

    before = p.predict(ctx, top_k=TOP_K)
    path = "/tmp/_test_predictor_roundtrip.npz"
    p.save(path)
    try:
        q = build_predictor("agent_aware", CFG, seed=0)
        q.load(path)
        after = q.predict(ctx, top_k=TOP_K)
    finally:
        if os.path.exists(path):
            os.remove(path)
    assert before == after


def test_agent_aware_deterministic_given_seed():
    a = build_predictor("agent_aware", CFG, seed=42)
    b = build_predictor("agent_aware", CFG, seed=42)
    seq = [
        ("read_file", "explore"),
        ("edit_file", "patch"),
        ("run_test", "test"),
        ("grep", "explore"),
        ("write_file", "patch"),
    ]
    for i, (tool, state) in enumerate(seq):
        ctx = make_ctx(layer=i % NUM_LAYERS, prev=[i, i + 1, i + 2], tool=tool, state=state)
        assert a.predict(ctx, top_k=TOP_K) == b.predict(ctx, top_k=TOP_K)
        actual = _random_experts(np.random.default_rng(i))
        a.update(ctx, actual)
        b.update(ctx, actual)
    for i, (tool, state) in enumerate(seq):
        ctx = make_ctx(layer=i % NUM_LAYERS, prev=[i, i + 1, i + 2], tool=tool, state=state)
        assert a.predict(ctx, top_k=TOP_K) == b.predict(ctx, top_k=TOP_K)


def test_oracle_returns_actuals():
    p = build_predictor("oracle", CFG, seed=0)
    ctx = make_ctx()
    actual = [5, 6, 7, 8, 9, 10]
    p.set_next_actual(actual)
    assert p.predict(ctx, top_k=TOP_K) == actual


def test_frequency_cold_start_and_updates():
    p = build_predictor("frequency", CFG, seed=0)
    ctx = make_ctx()
    assert p.predict(ctx, top_k=TOP_K) == list(range(TOP_K))  # deterministic cold start
    for _ in range(10):
        p.update(ctx, [0, 1, 2, 3, 4, 5])
    assert p.predict(ctx, top_k=TOP_K)[:3] == [0, 1, 2]


def test_last_expert_returns_prev():
    p = build_predictor("last_expert", CFG, seed=0)
    ctx = make_ctx(prev=[9, 8, 7, 6, 5, 4])
    assert p.predict(ctx, top_k=TOP_K) == [9, 8, 7, 6, 5, 4]


def test_layer_id_validation():
    p = build_predictor("agent_aware", CFG, seed=0)
    with pytest.raises(ValueError):
        p.predict(make_ctx(layer=NUM_LAYERS), top_k=TOP_K)
    with pytest.raises(ValueError):
        p.update(make_ctx(layer=-1), [0, 1, 2])


def test_top_k_larger_than_experts_is_clamped():
    p = build_predictor("agent_aware", CFG, seed=0)
    out = p.predict(make_ctx(), top_k=NUM_EXPERTS + 5)
    assert len(out) == NUM_EXPERTS
    assert len(set(out)) == NUM_EXPERTS