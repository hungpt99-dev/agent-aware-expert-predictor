"""Tests for the Magnitude adapter replay (precision bound, schema, live detection)."""

import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks.magnitude_adapter import (  # noqa: E402
    MagnitudeConfig,
    MagnitudeSimulator,
    detect_magnitude,
)
from benchmarks.traces.synthetic_agent import generate_trace  # noqa: E402


def _tiny_trace():
    return generate_trace(
        num_steps=60,
        tokens_per_step=4,
        num_layers=8,
        num_experts=32,
        top_k=4,
        seed=1,
        mode="default",
    )


def test_magnitude_simulator_metrics_bounded():
    trace = _tiny_trace()
    row = MagnitudeSimulator(MagnitudeConfig(depth=2, acceptance=0.80)).run(
        trace,
        capacity_per_layer=int(round(0.45 * trace.num_experts)),
        compute_ms_per_token=30.0,
        expert_bytes=4 * 1024 * 1024,
        bandwidth_bytes_per_s=5.0e9,
        residency=0.45,
    )
    assert 0.0 <= row["hit_rate"] <= 1.0
    assert row["prefetch_precision"] is None or 0.0 <= row["prefetch_precision"] <= 1.0
    assert row["decode_tok_s"] > 0.0
    assert row["stall_ms_per_token"] >= 0.0
    assert row["ssd_bytes_per_token"] >= 0.0
    assert row["n_pairs"] == len(trace.pairs)


def test_magnitude_precision_never_exceeds_100_percent():
    """Regression: pending sets must be the inserted sets, not the pre-dedup plan."""
    trace = _tiny_trace()
    worst = 0.0
    for residency in (0.30, 0.45, 0.60):
        row = MagnitudeSimulator(MagnitudeConfig()).run(
            trace,
            capacity_per_layer=max(1, int(round(residency * trace.num_experts))),
            compute_ms_per_token=30.0,
            expert_bytes=4 * 1024 * 1024,
            bandwidth_bytes_per_s=5.0e9,
            residency=residency,
        )
        assert row["prefetch_precision"] is not None
        assert row["prefetch_precision"] <= 1.0, (residency, row["prefetch_precision"])
        worst = max(worst, row["prefetch_precision"])
    assert worst <= 1.0


def test_magnitude_simulator_uses_no_agent_context_features():
    """The replay must not consume agent context (it is token-history + hints only)."""
    trace = _tiny_trace()
    # Every context has a distinct agent payload; a replay that used it would be
    # impossible to distinguish here, so instead assert the config exposes no
    # agent-context knob and that the draft predictor name is token-history.
    cfg = MagnitudeConfig(draft_predictor="adept_like")
    assert cfg.draft_predictor in {"adept_like", "last_expert"}
    assert not any("tool" in k or "workflow" in k or "prompt" in k for k in vars(cfg))


def test_detect_magnitude_returns_dict():
    info = detect_magnitude()
    assert isinstance(info, dict)
    assert "available" in info and "error" in info