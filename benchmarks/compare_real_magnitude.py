"""One-command real-vs-simulated Magnitude comparison runner.

Default behaviour when Magnitude is not installed/serving:
  * run the AAEP side with the existing bench_predictor.py on the same hardened
    trace and residencies (0.30/0.45/0.60),
  * mark every Magnitude column TBD -- "Magnitude not installed" (or the exact
    detection reason),
  * write RESULTS_REAL.md with fairness caveats, gates N/A (asymmetric), and the
    exact commands to complete a real comparison.

When Magnitude is serving and a catalog model is supplied, it streams the same
chat transcript through the OpenAI-compatible API, measures tok/s and, when the
log/fs_usage exposes them, SSD bytes/token and hit/prefetch metrics. It never
invents a metric.

Examples:
  # Magnitude absent: AAEP simulator + TBD Magnitude + instructions
  python benchmarks/compare_real_magnitude.py --output RESULTS_REAL.md

  # Real Magnitude, catalog model, explicit transcript
  python benchmarks/compare_real_magnitude.py --model "<MODEL_ID>" \
    --quantization "<Q>" --messages-json transcript.json --reps 3 \
    --output RESULTS_REAL.md
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.magnitude_real_adapter import (  # noqa: E402
    DEFAULT_API_KEY,
    DEFAULT_BASE_URL,
    MagnitudeClient,
    detect_magnitude,
    messages_from_json,
    parse_magnitude_log,
    run_magnitude_benchmark,
    show_model,
    synthetic_chat_messages,
    TBD,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--residencies", type=float, nargs="+", default=[0.30, 0.45, 0.60])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--num-steps", type=int, default=500)
    p.add_argument("--tokens-per-step", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=26)
    p.add_argument("--num-experts", type=int, default=64)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--bandwidth-mode", default="both", choices=["both", "free", "shared"])
    p.add_argument("--aaep-backend", default="numpy_sim",
                   help="AAEP engine passed to bench_predictor.py (numpy_sim is the simulator)")
    p.add_argument("--output", default="RESULTS_REAL.md")
    p.add_argument("--json-out", default=None)
    p.add_argument("--workdir", default=None)
    p.add_argument("--aaep-json", default=None,
                   help="reuse an existing bench_predictor.py results.json instead of rerunning it")
    p.add_argument("--aaep-results-md", default=None)
    p.add_argument("--model", default=None, help="Magnitude model id (must be in /models)")
    p.add_argument("--quantization", default=None, help="record only; Magnitude controls the quant")
    p.add_argument("--magnitude-base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--magnitude-api-key", default=DEFAULT_API_KEY)
    p.add_argument("--magnitude-log", default=None,
                   help="path to inference.log for byte/hit counters (default: ~/.magnitude/logs/inference.log)")
    p.add_argument("--messages-json", default=None,
                   help="OpenAI-style chat transcript for an exact same-text replay")
    p.add_argument("--no-stream", action="store_true", help="disable streaming (TTFT then includes decode)")
    p.add_argument("--allow-unknown-model", action="store_true",
                   help="attempt a model even if it is not in /models (will surface API errors as TBD/error)")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# AAEP side (existing bench)
# ---------------------------------------------------------------------------


def _extract_rows(payload: Any) -> list[dict]:
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ("rows", "results", "data", "records"):
        value = payload.get(key)
        if isinstance(value, list):
            return [r for r in value if isinstance(r, dict)]
    for value in payload.values():
        if (
            isinstance(value, list)
            and value
            and isinstance(value[0], dict)
            and ("key" in value[0] or "predictor" in value[0])
        ):
            return [r for r in value if isinstance(r, dict)]
    return []


def _pick(rows: list[dict], residency: float, key: str,
          bandwidth_mode: Optional[str] = None) -> Optional[dict]:
    candidates = [
        r for r in rows
        if str(r.get("key") or r.get("predictor") or "") == key
        and abs(float(r.get("residency", -1.0)) - residency) < 1e-9
        and r.get("backend") in (None, "numpy_sim")
        and str(r.get("generator_mode") or "default") == "default"
    ]
    if bandwidth_mode is not None:
        filtered = [r for r in candidates if r.get("bandwidth_mode") == bandwidth_mode]
        if filtered:
            candidates = filtered
    return candidates[0] if candidates else None


def _run_aaep_bench(args: argparse.Namespace, workdir: Path) -> tuple[list[dict], str, str]:
    """Run the existing bench; return (rows, json_path, md_path)."""
    aaep_dir = workdir / "aaep"
    aaep_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "benchmarks/bench_predictor.py",
        "--num-steps", str(args.num_steps),
        "--tokens-per-step", str(args.tokens_per_step),
        "--num-layers", str(args.num_layers),
        "--num-experts", str(args.num_experts),
        "--top-k", str(args.top_k),
        "--residencies", *[f"{r:.2f}" for r in args.residencies],
        "--bandwidth-mode", args.bandwidth_mode,
        "--backends", args.aaep_backend,
        "--output", str(aaep_dir),
        "--results-md", str(aaep_dir / "aaep_RESULTS.md"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    json_path = aaep_dir / "results.json"
    md_path = aaep_dir / "aaep_RESULTS.md"
    if proc.returncode != 0:
        return [], str(json_path), f"AAEP bench failed rc={proc.returncode}: {proc.stderr[-2000:]}"
    try:
        payload = json.loads(json_path.read_text())
    except Exception as exc:  # noqa: BLE001
        return [], str(json_path), f"AAEP results.json unreadable: {exc}"
    return _extract_rows(payload), str(json_path), ""


def _fmt(value: Any, nd: int = 2, pct: bool = False, suffix: str = "") -> str:
    if value is None:
        return TBD
    if isinstance(value, str):
        return value
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if pct:
        return f"{v * 100:.{nd}f}%{suffix}"
    return f"{v:.{nd}f}{suffix}"


def _aaep_table(rows: list[dict], residencies: Sequence[float]) -> list[str]:
    lines = [
        "| Residency | Mode | Predictor | Hit rate | Precision | Decode tok/s | Stall ms/tok | SSD bytes/tok |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in residencies:
        for mode in (["free", "shared"] if any(
                x.get("bandwidth_mode") == "shared" for x in rows) else ["free"]):
            for key in ("none", "adept_like", "agent_aware", "oracle"):
                row = _pick(rows, r, key, mode)
                if row is None:
                    continue
                lines.append(
                    f"| {r:.2f} | {mode} | {key} | "
                    f"{_fmt(row.get('hit_rate'), 4, pct=True)} | "
                    f"{_fmt(row.get('prefetch_precision'), 4, pct=True)} | "
                    f"{_fmt(row.get('decode_tok_s'), 2)} | "
                    f"{_fmt(row.get('stall_ms_per_token'), 3)} | "
                    f"{_fmt(row.get('ssd_bytes_per_token'), 0, suffix='')} |"
                )
    return lines


# ---------------------------------------------------------------------------
# Magnitude side / report
# ---------------------------------------------------------------------------


def _magnitude_ready(args: argparse.Namespace, detection) -> tuple[bool, str]:
    if not detection.serving:
        return False, detection.error or "Magnitude API not serving"
    if not args.model:
        return False, "no --model supplied (choose one from the catalog)"
    in_catalog = any(str(m.get("id") or m.get("name")) == args.model for m in detection.models)
    if in_catalog or args.allow_unknown_model:
        return True, ""
    return False, f"model {args.model!r} not in the /models catalog; pull it first"


def _measure_magnitude(args: argparse.Namespace, workdir: Path) -> dict:
    detection = detect_magnitude(args.magnitude_base_url, args.magnitude_api_key)
    ready, reason = _magnitude_ready(args, detection)
    out = {
        "detection": detection.as_dict(),
        "ready": ready,
        "reason": reason,
        "model": args.model,
        "quantization": args.quantization,
        "tok_s": None,
        "tok_s_min": None,
        "tok_s_max": None,
        "ttft_s": None,
        "completion_tokens": None,
        "ssd_bytes_per_token": None,
        "hit_rate": None,
        "prefetch_precision": None,
        "log": None,
        "placement": None,
        "per_rep": [],
        "error": None,
    }
    if not ready:
        out["error"] = reason
        return out

    # Placement (documented from the CLI when available).
    binary = shutil.which("magnitude")
    if binary:
        out["placement"] = show_model(binary, args.model)
    else:
        out["placement"] = {"available": False, "reason": "magnitude CLI not on PATH"}

    messages: list[dict]
    if args.messages_json:
        messages = messages_from_json(args.messages_json)
    else:
        messages = synthetic_chat_messages(args.num_steps, args.tokens_per_step)
        out["messages_source"] = "synthetic_chat_messages (the synthetic trace has expert labels, not text; "
        "use --messages-json for an exact same-text replay)"

    client = MagnitudeClient(
        model=args.model,
        base_url=args.magnitude_base_url,
        api_key=args.magnitude_api_key,
        stream=not args.no_stream,
    )
    started = time.time()
    bench = run_magnitude_benchmark(client, messages, reps=args.reps)
    out["per_rep"] = bench.get("per_rep", [])
    if not bench.get("available"):
        out["error"] = bench.get("reason", "Magnitude request failed")
        return out
    out["tok_s"] = bench["tok_s_median"]
    out["tok_s_min"] = bench["tok_s_min"]
    out["tok_s_max"] = bench["tok_s_max"]
    out["ttft_s"] = bench.get("ttft_s_median")
    out["completion_tokens"] = bench.get("completion_tokens_median")

    # Observability: explicit log counters only (never infer hit rate from tok/s).
    log = parse_magnitude_log(args.magnitude_log, since=started)
    out["log"] = log
    tokens = out["completion_tokens"]
    if log.get("available") and log.get("bytes_total") and tokens:
        out["ssd_bytes_per_token"] = log["bytes_total"] / tokens
    if log.get("available") and log.get("hit_rate_mean") is not None:
        out["hit_rate"] = log["hit_rate_mean"] / 100.0
    if not log.get("available"):
        out.setdefault("log_reason", log.get("reason"))
    return out


def _gate_table(magnitude: dict, aaep_rows: list[dict], residencies: Sequence[float],
                aaep_real: bool) -> list[str]:
    both_real = bool(magnitude.get("ready")) and bool(aaep_real) and bool(aaep_rows)
    aaep_native = _pick(aaep_rows, 0.45, "agent_aware", "free")
    mag_tok = magnitude.get("tok_s")
    mag_ssd = magnitude.get("ssd_bytes_per_token")
    mag_hit = magnitude.get("hit_rate")
    aaep_tok = aaep_native.get("decode_tok_s") if aaep_native else None
    aaep_ssd = aaep_native.get("ssd_bytes_per_token") if aaep_native else None
    aaep_hit = aaep_native.get("hit_rate") if aaep_native else None

    def status(ok: Optional[bool], reason: str) -> tuple[str, str]:
        if ok is True:
            return "PASS", reason
        if ok is False:
            return "FAIL", reason
        return "N/A", reason

    if not both_real:
        if magnitude.get("ready") and not aaep_real:
            side = "AAEP is a simulator (numpy_sim) and Magnitude is real"
        elif aaep_real and not magnitude.get("ready"):
            side = "AAEP is real and Magnitude is TBD/not real"
        else:
            side = "AAEP is a simulator and Magnitude is TBD/not real"
        reason = (f"asymmetric comparison: {side}. The hard gates require both sides to be real "
                  "engines on the same model/trace.")
        return [
            "| Gate | Threshold | Result | Note |",
            "| :--- | :--- | :--- | :--- |",
            f"| AAEP beats Magnitude decode tok/s by >=1.2x | >=1.2x | N/A | {reason} |",
            f"| AAEP matches tok/s with >=20% lower SSD bytes/token | tok/s >=0.98x and SSD <=0.80x | N/A | {reason} |",
            f"| AAEP beats Magnitude hit rate by >=+5 pp | >=+5 pp | N/A | {reason} |",
        ]

    # Both real (or at least both measurement paths): evaluate what is measurable.
    rows_out = [
        "| Gate | Threshold | Result | Note |",
        "| :--- | :--- | :--- | :--- |",
    ]
    if mag_tok is not None and aaep_tok is not None:
        ratio = aaep_tok / mag_tok
        ok = ratio >= 1.2
        rows_out.append(
            f"| AAEP beats Magnitude decode tok/s by >=1.2x | >=1.2x | {status(ok, f'AAEP {aaep_tok:.2f} / Magnitude {mag_tok:.2f} = {ratio:.2f}x')[0]} | "
            f"measured tok/s; {'same model/trace assumed' if args_model_same(magnitude) else 'model/trace assumptions documented'} |"
        )
    else:
        rows_out.append("| AAEP beats Magnitude decode tok/s by >=1.2x | >=1.2x | N/A | Magnitude tok/s TBD (not exposed) |")
    if mag_tok is not None and aaep_tok is not None and mag_ssd is not None and aaep_ssd is not None:
        tok_ratio = aaep_tok / mag_tok
        ssd_ratio = aaep_ssd / mag_ssd
        ok = tok_ratio >= 0.98 and ssd_ratio <= 0.80
        rows_out.append(
            f"| AAEP matches tok/s with >=20% lower SSD bytes/token | tok/s >=0.98x and SSD <=0.80x | "
            f"{status(ok, f'tok/s {tok_ratio:.2f}x, SSD {ssd_ratio:.2f}x')[0]} | measured |"
        )
    else:
        rows_out.append("| AAEP matches tok/s with >=20% lower SSD bytes/token | tok/s >=0.98x and SSD <=0.80x | N/A | SSD bytes/token TBD on at least one side |")
    if mag_hit is not None and aaep_hit is not None:
        delta = (aaep_hit - mag_hit) * 100.0
        ok = delta >= 5.0
        rows_out.append(
            f"| AAEP beats Magnitude hit rate by >=+5 pp | >=+5 pp | {status(ok, f'delta {delta:+.2f} pp')[0]} | measured |"
        )
    else:
        rows_out.append("| AAEP beats Magnitude hit rate by >=+5 pp | >=+5 pp | N/A | hit rate TBD on at least one side (do not infer from tok/s) |")
    return rows_out


def args_model_same(magnitude: dict) -> bool:
    # The runner uses one model for both sides when it is real; the AAEP side is
    # a synthetic trace, so this is a documentation flag, not a strong claim.
    return bool(magnitude.get("ready") and magnitude.get("model"))


def _report(args: argparse.Namespace, workdir: Path, aaep_rows: list[dict],
           aaep_error: str, magnitude: dict, detection_text: str,
           aaep_json: str) -> str:
    aaep_real = args.aaep_backend not in ("numpy_sim", "pyrite_simulator")
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    machine = platform.platform()
    mem = os.popen("sysctl -n hw.memsize 2>/dev/null").read().strip()
    mem_gb = f"{int(mem) / 1024**3:.1f} GiB" if mem else "unknown"
    residencies = args.residencies
    lines: list[str] = []
    lines.append("# Real vs simulated Magnitude comparison — AAEP\n")
    lines.append(f"Generated by `benchmarks/compare_real_magnitude.py` at {now}.\n")
    lines.append("## Status\n")
    lines.append(f"- Magnitude: **{'SERVING' if magnitude.get('ready') else 'TBD / not usable'}** — "
                 f"{magnitude.get('reason') or 'measurement completed'}")
    lines.append(f"- Detection: `{detection_text}`")
    lines.append(f"- AAEP engine: **{args.aaep_backend}** "
                 f"({'deterministic simulator/trace replay' if args.aaep_backend == 'numpy_sim' else 'engine'})"
                 f"{' — ASYMMETRIC vs real Magnitude' if not magnitude.get('ready') else ''}")
    lines.append(f"- Machine: {machine}, {mem_gb}, macOS {platform.mac_ver()[0] or 'unknown'}")
    lines.append(f"- Trace: {args.num_steps} steps x {args.tokens_per_step} tokens, "
                 f"{args.num_layers} layers, {args.num_experts} experts, top-k {args.top_k}, "
                 f"residencies {', '.join(f'{r:.2f}' for r in residencies)}, reps {args.reps}")
    lines.append(f"- Model/quant: Magnitude `{magnitude.get('model') or 'TBD'}` / "
                 f"`{magnitude.get('quantization') or 'TBD'}`; AAEP synthetic MoE trace "
                 f"({args.num_experts} experts x 4 MiB, no real weights)")
    lines.append(f"- Placement: `{json.dumps(magnitude.get('placement') or {}, sort_keys=True)[:1200]}`")
    lines.append("")
    lines.append("## Required metrics table\n")
    lines.append("| Metric | Magnitude (real, this machine) | AAEP (real or simulated) | Delta |")
    lines.append("| :--- | :--- | :--- | :--- |")
    # native row: AAEP 0.45 free Agent-aware (the repo default) when available
    native_aaep = _pick(aaep_rows, 0.45, "agent_aware", "free")
    lru_aaep = _pick(aaep_rows, 0.45, "none", "free")
    mag_tok = magnitude.get("tok_s")
    mag_ssd = magnitude.get("ssd_bytes_per_token")
    mag_hit = magnitude.get("hit_rate")
    aaep_tok = native_aaep.get("decode_tok_s") if native_aaep else None
    aaep_ssd = native_aaep.get("ssd_bytes_per_token") if native_aaep else None
    aaep_hit = native_aaep.get("hit_rate") if native_aaep else None
    lines.append(
        f"| Decode tok/s @ native residency | "
        f"{_fmt(mag_tok, 2) if mag_tok is not None else 'TBD — ' + (magnitude.get('reason') or 'Magnitude not installed/serving')} | "
        f"{_fmt(aaep_tok, 2)} (AAEP 0.45 free, Agent-aware; simulator) | "
        f"{_fmt((aaep_tok / mag_tok) if (aaep_tok and mag_tok) else None, 2, suffix='x')} |"
    )
    for r in residencies:
        rows = []
        for key in ("none", "adept_like", "agent_aware", "oracle"):
            row = _pick(aaep_rows, r, key, "free")
            if row is not None:
                rows.append(f"{key} {_fmt(row.get('decode_tok_s'), 2)}")
        lines.append(
            f"| Decode tok/s @ {r:.2f} residency | TBD (not controllable; native placement above) | "
            f"{'; '.join(rows) or TBD} (AAEP simulator) | n/a |"
        )
    lines.append(
        f"| SSD bytes/token | "
        f"{_fmt(mag_ssd, 0) if mag_ssd is not None else 'TBD — ' + (magnitude.get('log_reason') or (magnitude.get('log') or {}).get('reason') or 'not observable/log absent')} | "
        f"{_fmt(aaep_ssd, 0)} (AAEP 0.45 free, Agent-aware; simulator) | "
        f"{_fmt((aaep_ssd / mag_ssd) if (aaep_ssd and mag_ssd) else None, 3, suffix='x')} |"
    )
    lines.append(
        f"| Hit rate | "
        f"{_fmt(mag_hit, 4, pct=True) if mag_hit is not None else 'TBD — not exposed by Magnitude; do not infer from tok/s'} | "
        f"{_fmt(aaep_hit, 4, pct=True) if aaep_hit is not None else TBD} (AAEP 0.45 free, Agent-aware; simulator) | "
        f"{_fmt(((aaep_hit - mag_hit) * 100) if (aaep_hit is not None and mag_hit is not None) else None, 2, suffix=' pp')} |"
    )
    lines.append(
        f"| Prefetch precision | "
        f"TBD — Magnitude does not expose per-token prefetch precision | "
        f"{_fmt(native_aaep.get('prefetch_precision'), 4, pct=True) if native_aaep else TBD} (AAEP 0.45 free, Agent-aware; simulator) | n/a |"
    )
    lines.append(
        f"| Model / quant | `{magnitude.get('model') or 'TBD'}` / `{magnitude.get('quantization') or 'TBD'}` | "
        f"synthetic MoE trace: {args.num_experts} experts, 4 MiB/expert, top-k {args.top_k}; no real weights | n/a |"
    )
    lines.append(
        f"| Trace length / layers / experts | "
        f"{'same chat transcript' if args.messages_json else 'synthetic chat transcript (not the expert-label trace)'} / "
        f"{args.num_layers} / {args.num_experts} | "
        f"{args.num_steps * args.tokens_per_step} tokens / {args.num_layers} / {args.num_experts} | n/a |"
    )
    lines.append("")
    lines.append("## AAEP measured side (existing bench_predictor.py)\n")
    if aaep_error:
        lines.append(f"AAEP bench error: `{aaep_error}`\n")
    if aaep_rows:
        lines.extend(_aaep_table(aaep_rows, residencies))
        lines.append("")
        lines.append(
            "The AAEP numbers come from `bench_predictor.py` with `--backends "
            f"{args.aaep_backend}` (deterministic trace replay; not a real streaming engine). "
            "Shared-mode rows are shown when present; the native row above uses free mode."
        )
    else:
        lines.append(f"AAEP side unavailable: `{aaep_error}`\n")
    lines.append("")
    lines.append("## Magnitude status and telemetry\n")
    lines.append(f"- Detection: `{json.dumps(magnitude.get('detection'), sort_keys=True)}`")
    lines.append(f"- Model: `{magnitude.get('model') or 'TBD'}`; quant: `{magnitude.get('quantization') or 'TBD'}`")
    lines.append(f"- Ready: `{magnitude.get('ready')}`; reason: `{magnitude.get('reason') or 'none'}`")
    lines.append(f"- Placement: `{json.dumps(magnitude.get('placement') or {}, sort_keys=True)[:2000]}`")
    lines.append(f"- Log parse: `{json.dumps(magnitude.get('log') or {}, sort_keys=True)[:2000]}`")
    lines.append(f"- tok/s median/min-max: "
                 f"{_fmt(magnitude.get('tok_s'), 2)} / "
                 f"{_fmt(magnitude.get('tok_s_min'), 2)}–{_fmt(magnitude.get('tok_s_max'), 2)}"
                 f"{'' if magnitude.get('tok_s') is not None else ' (TBD)'}")
    lines.append(f"- TTFT median: {_fmt(magnitude.get('ttft_s'), 3)} s; "
                 f"completion tokens median: {_fmt(magnitude.get('completion_tokens'), 0)}")
    lines.append(f"- SSD bytes/token: {_fmt(magnitude.get('ssd_bytes_per_token'), 0)}; "
                 f"hit rate: {_fmt(magnitude.get('hit_rate'), 4, pct=True)}; "
                 f"prefetch precision: {_fmt(magnitude.get('prefetch_precision'), 4, pct=True)}")
    if magnitude.get("error"):
        lines.append(f"- Error: `{magnitude['error']}`")
    lines.append("")
    lines.append("## Fairness caveats\n")
    lines.append("1. **Residency mismatch.** AAEP is swept at 0.30/0.45/0.60; Magnitude residency is not "
                 "directly controllable. The table reports Magnitude at its native memory-tier placement "
                 "(or TBD), and the 0.30/0.45/0.60 rows are AAEP-only. A native-vs-controlled comparison "
                 "is not apples-to-apples unless the model's placement is documented and the same tier is used.")
    lines.append("2. **Quantization mismatch.** AAEP uses a synthetic 4 MiB/expert trace with no real weights; "
                 "Magnitude uses its own quant/format. If they differ, document the expected speed/SSD effect.")
    lines.append("3. **Simulator-vs-real asymmetry.** " +
                 ("AAEP is `numpy_sim`, not a real streaming engine; this is engine-vs-simulator, not engine-vs-engine. "
                  "The hard gates are therefore N/A (asymmetric)." if not magnitude.get("ready") else
                  "Both sides must be real engines on the same model/trace for the hard gates; the runner evaluates them only then."))
    lines.append("4. **Trace conversion.** The repo's synthetic trace is expert-label-only (no text tokens). "
                 "Without `--messages-json`, the runner uses a deterministic chat transcript for smoke tests; "
                 "that is NOT a byte-for-byte replay of the expert-label trace. For a fair real run, export the "
                 "same token sequence to chat messages (or a token-id transcript) and pass `--messages-json`.")
    lines.append("5. **Metric estimation.** Streaming TTFT is excluded from decode tok/s when available; without "
                 "usage, tok/s uses a chars/4 estimate and is labeled. SSD bytes/token comes from explicit log "
                 "counters or an optional fs_usage sampling estimate (not a per-request counter). Hit rate/precision "
                 "are TBD unless the log exposes them; tok/s is never used to infer hit rate.")
    lines.append("5b. **Procedure.** Configurations run sequentially, not concurrently; reps are "
                 f"{args.reps} with median and min–max reported; background load/thermal state should be "
                 "held constant. The AAEP simulator is deterministic, so its reps are identical by construction.")
    lines.append("")
    lines.append("## What this does and does not prove\n")
    if magnitude.get("ready"):
        lines.append(
            "This run measures a real Magnitude engine on this machine against the AAEP path named above. "
            "It can support a relative tok/s/SSD comparison under the stated residency/quant/trace caveats. "
            "It does not prove generality to other models, quantizations, contexts, or production agents."
        )
    else:
        lines.append(
            "This run proves the comparison runner and the AAEP measurement path work, and it records the "
            "AAEP simulator's numbers. It does **not** prove any AAEP advantage over real Magnitude: "
            "Magnitude is TBD/not installed/serving, and AAEP is a simulator. The hard gates are N/A "
            "(asymmetric comparison). A real engine-vs-engine conclusion requires the commands below."
        )
    lines.append("")
    lines.append("## Hard gates\n")
    lines.extend(_gate_table(magnitude, aaep_rows, residencies, aaep_real))
    lines.append("")
    lines.append("## How to complete a real comparison\n")
    lines.append("```bash")
    lines.append("# 1. Install/serve Magnitude and verify the API")
    lines.append("which magnitude")
    lines.append("magnitude status")
    lines.append("curl -s http://127.0.0.1:10100/inference/v1/models")
    lines.append("")
    lines.append("# 2. If installed but no MoE model is pulled")
    lines.append("magnitude hardware")
    lines.append("magnitude models recommend --limit 5")
    lines.append("magnitude models pull \"<MODEL_ID>\"")
    lines.append("magnitude models list")
    lines.append("magnitude models show \"<MODEL_ID>\"   # record memory-tier placement")
    lines.append("")
    lines.append("# 3. Export the exact token/chat trace (or use a transcript you already have)")
    lines.append("#   --messages-json transcript.json  (OpenAI messages list)")
    lines.append("#   The synthetic trace is expert-label-only; for a same-text replay, export the token")
    lines.append("#   sequence to chat messages or a token-id transcript and pass it explicitly.")
    lines.append("")
    lines.append("# 4. Run the comparison (same machine, sequential, 3 reps, same quant if possible)")
    lines.append("python benchmarks/compare_real_magnitude.py \\")
    lines.append('  --model "<MODEL_ID>" --quantization "<Q>" \\')
    lines.append("  --messages-json transcript.json --reps 3 \\")
    lines.append("  --residencies 0.30 0.45 0.60 --output RESULTS_REAL.md")
    lines.append("```")
    lines.append("")
    lines.append("Model guidance: prefer a 64+-expert MoE that fits 16 GiB (e.g. DeepSeek-Coder-V2-Lite "
                 "if present in the catalog; otherwise the closest supported MoE). Record the exact model "
                 "ID, quant, and `magnitude models show` memory-tier placement in RESULTS_REAL.md. "
                 "Do not use Magnitude's published benchmark-page numbers.")
    lines.append("")
    lines.append("## Reproduction\n")
    lines.append("```bash")
    lines.append("python benchmarks/compare_real_magnitude.py \\")
    lines.append(f"  --num-steps {args.num_steps} --residencies {' '.join(f'{r:.2f}' for r in residencies)} \\")
    lines.append(f"  --reps {args.reps} --aaep-backend {args.aaep_backend} --output {args.output}")
    lines.append("```")
    lines.append("")
    lines.append(f"Raw AAEP results: `{aaep_json if 'aaep_json' in globals() else 'workdir/aaep/results.json'}`; "
                 f"AAEP report: `workdir/aaep/aaep_RESULTS.md`; JSON: `{args.json_out or 'none'}`.")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    workdir = Path(args.workdir or (Path.home() / ".hermes/cache/scratch/aape_real_work"))
    workdir.mkdir(parents=True, exist_ok=True)

    aaep_rows: list[dict] = []
    aaep_error = ""
    aaep_json = ""
    if args.aaep_json:
        aaep_json = str(Path(args.aaep_json))
        try:
            aaep_rows = _extract_rows(json.loads(Path(args.aaep_json).read_text()))
        except Exception as exc:  # noqa: BLE001
            aaep_error = f"cannot read --aaep-json: {exc}"
    else:
        aaep_rows, aaep_json, aaep_error = _run_aaep_bench(args, workdir)
        if not aaep_rows:
            aaep_error = aaep_error or "AAEP bench produced no rows"

    magnitude = _measure_magnitude(args, workdir)
    aaep_real = args.aaep_backend not in ("numpy_sim", "pyrite_simulator")
    report = _report(args, workdir, aaep_rows, aaep_error, magnitude,
                    detection_text=json.dumps(magnitude.get("detection"), sort_keys=True),
                    aaep_json=aaep_json)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps({
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "aaep_rows": aaep_rows,
            "aaep_error": aaep_error,
            "magnitude": magnitude,
            "report": str(out_path),
        }, indent=2, default=str))
    if not args.quiet:
        print(f"wrote {out_path}")
        print(f"AAEP engine: {args.aaep_backend}; rows: {len(aaep_rows)}")
        print(f"Magnitude ready: {magnitude.get('ready')} — {magnitude.get('reason') or 'measured'}")
        if magnitude.get("ready"):
            print(f"Magnitude tok/s: {magnitude.get('tok_s')} "
                  f"(min {magnitude.get('tok_s_min')}, max {magnitude.get('tok_s_max')})")
    # Non-zero only if the AAEP side (the deliverable's measured half) failed.
    return 1 if (not aaep_rows and aaep_error) else 0


if __name__ == "__main__":
    raise SystemExit(main())