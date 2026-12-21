# Benchmarking

Placeholder: `docs/` was missing when this README was written. This stub was
created from `benchmarks/` and `RESULTS.md`; it is not an original doc.

## AAEP predictor sweep (synthetic trace, no model/GPU)

```bash
python benchmarks/bench_predictor.py --num-steps 500 --residency 0.45
# full sweep + ablation:
python benchmarks/bench_predictor.py --num-steps 500 --tokens-per-step 4 \
  --num-layers 26 --num-experts 64 --top-k 6 \
  --residencies 0.30 0.45 0.60 --backends all \
  --output benchmarks/results/
```

Writes `benchmarks/results/results.json`, `results.csv`, and `RESULTS.md`.

## AAEP vs Magnitude replay

```bash
python benchmarks/compare_with_magnitude.py --num-steps 300 --reps 3 \
  --residencies 0.30 0.45 0.60 --output RESULTS_COMPARISON.md \
  --json-out benchmarks/results/magnitude_comparison.json
```

`--magnitude-mode auto|live|simulate` (default `auto`). `live` needs a Magnitude
binary/service plus `--live-cmd` emitting per-token expert log lines
(`token/layer/actual/prefetched/hits`); otherwise it falls back to a mechanistic
replay of Magnitude's documented policy. The current run uses the synthetic trace;
no real engine or weights are bundled.

## Metrics

`decode_tokens_per_sec`, `hit_rate`, `prefetch_precision` (primary);
`stall_time_ms_per_token`, `ssd_bytes_per_token`, `ttft_ms`,
`predictor_latency_ms` (secondary). Residency is a controlled variable:
`capacity = round(residency * num_experts)` per layer.

## Hard gates at 0.45

1. AAEP hit rate >= Magnitude +5 pp, or
2. AAEP tok/s >= 1.2x Magnitude, or
3. AAEP equal tok/s (>=0.98x) with >=20% lower SSD bytes/token.

All three failed in the bundled 300-step run (+0.67 pp, 1.03x, +1.0% SSD).

## Caveats

Synthetic trace; replay I/O model (4 MiB experts, 5 GB/s, 30 ms/token); no real
MoE engine or weights; replay estimates are not hardware measurements. See
`RESULTS_COMPARISON.md` for the full table, variance, and limitations.