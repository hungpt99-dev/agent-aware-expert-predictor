"""Tests for the real-Magnitude adapter and runner (TBD-safe, no engine required)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks import compare_real_magnitude as cr
from benchmarks.magnitude_real_adapter import detect_magnitude, parse_magnitude_log


def _row(key, residency=0.45, tok=31.0, hit=0.98, prec=0.65, ssd=14_000_000,
         stall=2.0, mode="free"):
    return {
        "key": key,
        "predictor": key,
        "residency": residency,
        "backend": "numpy_sim",
        "generator_mode": "default",
        "bandwidth_mode": mode,
        "hit_rate": hit,
        "prefetch_precision": prec,
        "decode_tok_s": tok,
        "stall_ms_per_token": stall,
        "ssd_bytes_per_token": ssd,
        "latency_ms_max": 0.02,
    }


def _aaep_rows():
    rows = []
    for key, tok, hit, prec in (
        ("none", 30.70, 0.9803, None),
        ("adept_like", 31.29, 0.9851, 0.5854),
        ("agent_aware", 31.33, 0.9853, 0.6502),
        ("oracle", 33.33, 1.0, 1.0),
    ):
        rows.append(_row(key, tok=tok, hit=hit, prec=prec))
    return rows


def _magnitude():
    return {
        "ready": False,
        "reason": "Magnitude not installed",
        "detection": {"available": False, "serving": False, "models": []},
        "model": None,
        "quantization": None,
        "tok_s": None,
        "tok_s_min": None,
        "tok_s_max": None,
        "ttft_s": None,
        "completion_tokens": None,
        "ssd_bytes_per_token": None,
        "hit_rate": None,
        "prefetch_precision": None,
        "log": {},
        "placement": {},
        "per_rep": [],
        "error": "Magnitude not installed",
    }


def test_parse_log_extracts_explicit_bytes_and_hit(tmp_path):
    log = tmp_path / "inference.log"
    log.write_text("req 1 read 10.0 MiB hit 95.0%\nreq 2 read 20.0 MiB hit 90.0%\n")
    out = parse_magnitude_log(log)
    assert out["available"]
    assert out["bytes_total"] == pytest.approx(30 * 1024**2)
    assert out["hit_rate_mean"] == pytest.approx(92.5)


def test_parse_log_tbd_when_only_tok_s(tmp_path):
    log = tmp_path / "inference.log"
    log.write_text("tok/s 30.2\n")
    out = parse_magnitude_log(log)
    assert not out["available"]
    assert "no explicit" in out["reason"]


def test_detect_magnitude_unavailable_without_binary_or_api(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr(
        "benchmarks.magnitude_real_adapter._http_json",
        lambda *a, **k: (_ for _ in ()).throw(ConnectionError("refused")),
    )
    det = detect_magnitude()
    assert not det.available
    assert not det.serving
    assert "not installed" in det.error


def test_gate_table_is_n_a_for_asymmetric_comparison():
    table = "\n".join(
        cr._gate_table({"ready": False, "reason": "not installed"}, _aaep_rows(), [0.45],
                      aaep_real=False)
    )
    assert table.count("| N/A |") == 3
    assert "asymmetric comparison" in table


def test_report_marks_magnitude_tbd_and_aaep_simulated(tmp_path):
    args = cr.parse_args([
        "--num-steps", "50", "--residencies", "0.45", "--reps", "1",
        "--output", str(tmp_path / "RESULTS_REAL.md"),
    ])
    text = cr._report(args, tmp_path, _aaep_rows(), "", _magnitude(), "{}", str(tmp_path / "r.json"))
    assert "TBD / not usable" in text
    assert "Magnitude not installed" in text
    assert "numpy_sim" in text
    assert "asymmetric comparison" in text
    assert "| N/A |" in text
    assert "31.33" in text  # AAEP Agent-aware @0.45 free


def test_runner_json_is_parseable_with_fake_aaep(tmp_path):
    # End-to-end shape check without rerunning the bench: reuse a small JSON.
    src = tmp_path / "aaep.json"
    src.write_text(json.dumps({"rows": _aaep_rows()}))
    rows = cr._extract_rows(json.loads(src.read_text()))
    assert len(rows) == 4
    assert cr._pick(rows, 0.45, "agent_aware", "free")["decode_tok_s"] == pytest.approx(31.33)