# agent-aware-expert-predictor

Prefetches MoE experts from coding-agent context to speed up local inference on memory-constrained Apple Silicon.

Python 3.10+ · numpy · pytest · CPU-only · no GPU or model download required.

## 1. What this is / what this is not

| Is | Is NOT |
| --- | --- |
| A lightweight Python predictor + backend adapter that uses coding-agent context (last tool, workflow state, prompt hash) to predict next-token MoE experts and trigger prefetch. | An inference engine, agent harness, model, or replacement for Magnitude/Pyrite/llama.cpp. |
| Middleware for a streaming MoE backend (Pyrite Stream or a custom MLX wrapper) that exposes an OpenAI-compatible endpoint. | A drop-in OpenCode plugin; OpenCode does not provide `AgentContext`. |
| A research benchmark with a synthetic coding-agent trace and a replay I/O model. | A production library or a guaranteed speedup. |

AAEP does not run tokens, own weights, or schedule the engine. It predicts expert
IDs and asks the backend to prefetch them; the backend owns the cache, the storage
path, and the router. Treat it as middleware, not a backend.

## 2. How it works

```
coding-agent request
      |
      v
streaming MoE backend (Pyrite Stream / MLX wrapper)
  |-- AgentContext{prompt_hash, last_tool, workflow_state,
  |               token_history, layer_id, prev_experts}
  v
predictor.predict(ctx, top_k=6) -> top-K expert ids
  |-- update(ctx, actual_experts) after the router selects them
  v
adapter (PyriteStreamAdapter patches _get_expert_tensors, or PrefetchSimulator)
  |-- async prefetch of predicted experts
  v
backend cache (LRU) / SSD stream
  |
  +--> router selects actual experts -> hit/miss -> stall + SSD bytes
```

1. The backend builds an `AgentContext` from the request: prompt hash, last tool
   call, workflow state, token history, and the current layer.
2. `predict(ctx, top_k=6)` returns the top-K expert IDs. It is CPU-only and
   budgeted at ≤5 ms per call.
3. The adapter issues async prefetch for those experts before the router selects
   them; `update(ctx, actual_experts)` logs the ground truth for online learning.
4. **Eviction (new):** when a per-layer cache is full, the same predictor's
   `predict_scores(ctx)` supplies a next-use score. `ExpertCache` then evicts
   the lowest-score/lowest-retention resident (`--eviction next_use|hybrid`,
   W=16, weights 0.7/0.2/0.1) or the expert with the furthest ground-truth
   next use (`--eviction oracle`, the ceiling). `lru` remains the baseline and
   the prefetch path is untouched; the key new metric is `expert_copies` (SSD
   loads), not directly tok/s. See
   [RESULTS_EVICTION.md](RESULTS_EVICTION.md) for the full predictor x policy
   matrix, the oracle ceiling, and the gate result.

See [architecture](docs/architecture) for the trace → context → predictor →
adapter → cache → hit/miss flow.

### Prediction-based eviction at r* = 0.12

Agent-aware, 26 layers / 64 experts / top-6, 500 steps, free bandwidth
(`r*` is the v2 calibrated residency where the prefetch oracle bound crosses
1.5x and LRU hit is 85–89%):

| Eviction policy | Expert copies | Copy reduction vs lru | Next-use recall | tok/s | Decision p99 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| lru (baseline) | 52,306 | — | 0.2889 | 23.69 | 0.0004 ms |
| next_use | 40,521 | 22.5% | 0.3954 | 24.88 | 0.3851 ms |
| hybrid (0.7/0.2/0.1) | 38,804 | 25.8% | 0.4119 | 25.15 | 0.4226 ms |
| oracle eviction (ceiling) | 25,518 | 51.2% | 0.6820 | 28.11 | 0.0074 ms |

The hybrid reduces copies by 25.8% and improves tok/s from 23.69 to 25.15, but the
required gates are **not** met: copy reduction <30% and next-use recall
<0.80 (the oracle policy itself is 0.682 at capacity 8). This is reported as
a clean negative; the hybrid recovers 50.4% of the AgentAware oracle gap and
46.5% of the full-oracle gap. The
full matrix (all predictors x policies at 0.12/0.30/0.45/0.60), the oracle
ceiling, and the analysis/proposed fixes are in
[RESULTS_EVICTION.md](RESULTS_EVICTION.md). The LRU-only predictor with
next_use/hybrid falls back to the exact lru policy (no score function).

## 3. Benchmark results vs competitors

Numbers are from `RESULTS.md` (500-step primary run) and `RESULTS_COMPARISON.md`
(300-step AAEP-vs-Magnitude run). The Magnitude and AAEP rows use the same trace
and I/O model; the other rows are the AAEP predictor sweep on the 500-step trace.

| System | Mechanism | Hit rate @45% | Decode tok/s @45% | SSD bytes/tok @45% | Notes |
| --- | --- | --- | --- | --- | --- |
| No prediction (LRU only) | none | 96.33% | 28.73 | 24,010,293 | baseline floor; 500-step |
| Frequency predictor | per-layer frequency | 96.86% | 29.32 | 24,710,742 | weak baseline; 500-step |
| Last-expert predictor | prev-token experts | 96.63% | 29.06 | 24,448,598 | temporal baseline; 500-step |
| ADEPT-like (token history only) | `[layer, Δt, prev_expert]` | 97.18% | 29.68 | 25,824,329 | closest token-level baseline; 500-step |
| SeqMoE-style (sequence modeling) | sequence model | TBD | TBD | TBD | not implemented in this repo |
| **Magnitude** | speculative front rows + router hints + interest ledger | 96.66% | 29.09 | 22935852 | **STRONGEST baseline**; 300-step comparison, same trace as AAEP |
| **AAEP (agent-aware)** | agent context + token history | **97.33%** | **29.85** | **23173529** | this repo; 300-step comparison, same trace as Magnitude |
| Oracle (upper bound) | actual experts | 100% | 33.33 | 23,901,241 | ceiling only; not deployable; 500-step |

AAEP's 500-step primary number is 97.12% / 29.62 tok/s / 25,295,847 B; its
300-step comparison number is 97.33% / 29.85 / 23,173,529 B. Rows from different
traces are not one controlled experiment; the only same-trace pair is Magnitude
vs AAEP.

**Magnitude is the strongest baseline:** it already predicts and prefetches MoE
experts via speculative-decoding front rows, cross-layer router hints, and an
interest ledger, with no agent context. AAEP's hypothesis is that agent-context
features add value *beyond* that.

**Success criteria at 0.45 residency — all three hard gates failed:**

| Gate | Threshold | AAEP vs Magnitude | Result |
| --- | --- | --- | --- |
| Hit rate | ≥ +5 pp | +0.67 pp | FAIL |
| Decode tok/s | ≥ 1.2× | 1.03× | FAIL |
| SSD efficiency | ≥0.98× tok/s and ≥20% lower SSD | 1.03×, AAEP +1.0% SSD | FAIL |

Any one of the three gates would satisfy the success criteria; all three failed.

`RESULTS.md`'s own gates: hit rate ≥85% PASS (97.12%), precision ≥0.60 PASS
(72.90%), predictor latency ≤5 ms/call PASS (0.0184 ms max), speedup vs LRU
≥1.5× **FAIL** (1.03×), and agent-aware vs ADEPT-like -0.06% relative hit-rate
gain is REPORTED as a clean negative.

Residency sweep (hit rate, 300-step comparison):

| Residency | AAEP hit | Magnitude hit | Δ |
| --- | --- | --- | --- |
| 0.30 | 94.29% | 92.71% | +1.58 pp |
| 0.45 | 97.33% | 96.66% | +0.67 pp |
| 0.60 | 98.72% | 98.53% | +0.19 pp |

**Negative result:** AAEP did not beat Magnitude by any pre-registered margin at
0.45 residency. The agent-context features did not add measurable value because
the synthetic trace's regimes persist long enough that token-history drafting and
cross-layer hints capture most demand; at 45% residency the LRU already hits
~96%, leaving little headroom; and the replay's Magnitude model may understate
the real engine. AAEP was directionally ahead (+0.67 pp hit, +12.57 pp precision,
1.03× tok/s) but not by the thresholds.

**Real-hardware comparison (`RESULTS_REAL.md`):** the runner `benchmarks/compare_real_magnitude.py` + `benchmarks/magnitude_real_adapter.py` are in place. In this environment Magnitude is **not installed/serving**, so the Magnitude column is `TBD — Magnitude not installed` and all three hard gates are `N/A (asymmetric comparison)` (AAEP is `numpy_sim`, not a real streaming engine). The AAEP side was measured at 0.30/0.45/0.60: at 0.45 free, Agent-aware is 31.33 tok/s / 98.53% hit / 65.02% precision / 14,006,878 bytes/token, ADEPT-like 31.29 / 98.51% / 58.54%, LRU 30.70 / 98.03%, oracle 33.33 / 100%. To complete a real run, install/serve Magnitude, pull a 64+-expert MoE that fits 16 GiB, export the same token/chat trace, and run:
`python benchmarks/compare_real_magnitude.py --model "<MODEL_ID>" --quantization "<Q>" --messages-json transcript.json --reps 3 --output RESULTS_REAL.md`
See `RESULTS_REAL.md` for the exact commands, fairness caveats, and the N/A gate rules.

Full reproduction: [benchmarking](docs/benchmarking) ·
[RESULTS_COMPARISON.md](RESULTS_COMPARISON.md) · [RESULTS.md](RESULTS.md) ·
[RESULTS_REAL.md](RESULTS_REAL.md) ·
[RESULTS_EVICTION.md](RESULTS_EVICTION.md).

## 4. Use cases

### When to use AAEP

- Running a coding agent (OpenCode, Claude Code, Aider, Continue) with a MoE model
  larger than RAM on Apple Silicon or a low-VRAM GPU.
- A backend streams experts from SSD (Pyrite Stream or a custom MLX wrapper) and
  you observe I/O stalls the GPU waits on.
- The workload has repeated, structured agent actions (tool calls, workflow
  phases) that the predictor can exploit.

### When not to use AAEP

- The model fits in RAM/VRAM: there is no I/O stall to hide, so the predictor adds
  latency without benefit.
- The backend has no prefetch hook and you do not want to patch it.
- The workload is unstructured chat/free-form generation; agent signals are weak.
- You need a working coding agent today: use Magnitude, mini-infer, or oMLX with a
  7B–14B model instead.
- You need guaranteed speedups: AAEP is a research artifact; its benefit is
  workload-dependent and must be measured.

## 5. Quick start

```bash
# 1. Install
git clone https://github.com/hungpt99-dev/agent-aware-expert-predictor.git
cd agent-aware-expert-predictor
pip install -e ".[dev]"

# 2. Run the v2 benchmark (hardened 48-group trace, 0.10-0.60 sweep,
#    free+shared bandwidth, r* auto-selected, ambiguous + static controls;
#    writes RESULTS.md and benchmarks/results/results.json/.csv)
python benchmarks/bench_predictor.py --num-steps 500 --bandwidth-mode both \
  --backends all --output benchmarks/results/ --results-md RESULTS.md

# 2b. v1 report and raw data are archived, not deleted:
#  RESULTS_v1_archive.md, benchmarks/results/v1_results.{json,csv}

# 2c. Prediction-based eviction matrix (predictors x lru/next_use/hybrid/oracle
#     at r* and 0.30/0.45/0.60; writes RESULTS_EVICTION.md + eviction_matrix.json)
python benchmarks/bench_predictor.py --eviction-sweep --num-steps 500 \
  --num-layers 26 --num-experts 64 --top-k 6 \
  --eviction-output RESULTS_EVICTION.md \
  --eviction-json benchmarks/results/eviction_matrix.json

# 3. Real-vs-simulator Magnitude comparison (default writes TBD when Magnitude
#    is not installed; use --model/--messages-json for a real run)
python benchmarks/compare_real_magnitude.py --num-steps 500 \
  --residencies 0.30 0.45 0.60 --reps 3 \
  --output RESULTS_REAL.md \
  --json-out benchmarks/results/real_magnitude_comparison.json

# 4. Pyrite integration: library API only (no CLI entry point yet — TBD)
#    adapter = PyriteStreamAdapter(layer, predictor, context_provider=lambda: ctx)
#    adapter.attach()      # patches _get_expert_tensors to prefetch
#    ... decode ...
#    adapter.detach()
```

There is no separate OpenCode CLI; point OpenCode at the backend (step 5 in the
next section). The comparison script records `--model`/`--quantization` as
metadata but currently runs the synthetic expert trace; a real-model run needs
`--trace` with per-token expert labels and a live Magnitude backend with
telemetry. Note the flag is `--residencies` (one or more values), not
`--residency`.

## 6. Integration with OpenCode

AAEP does not plug directly into OpenCode. It plugs into a streaming MoE backend
(Pyrite Stream / MLX wrapper) that exposes an OpenAI-compatible endpoint;
OpenCode points at that endpoint.

```
OpenCode -> OpenAI-compatible backend -> AAEP adapter -> predictor -> cache/SSD
```

OpenCode does not provide `AgentContext`; the backend wrapper must infer
`last_tool` / `workflow_state` from the request payload.

```json
{
  "providers": {
    "aaep-pyrite": {
      "baseURL": "http://127.0.0.1:8091/v1",
      "apiKey": "ollama",
      "models": ["your-moe-model"]
    }
  }
}
```

See [architecture](docs/architecture) for the diagram and the wrapper contract.

## 7. Repository layout

| Path | Purpose |
| --- | --- |
| [agent_expert_predictor/](agent_expert_predictor) | Predictor library: `predict`/`update`, registry, save/load |
| [agent_expert_predictor/adapters/](agent_expert_predictor/adapters) | Pyrite patch + simulator and the base replay I/O model |
| [benchmarks/](benchmarks) | `bench_predictor.py`, `compare_with_magnitude.py`, `magnitude_adapter.py`, traces/, results/ |
| [tests/](tests) | pytest suite (25 tests) |
| [docs/](docs) | architecture, benchmarking, positioning (stubs created for linkage) |
| [RESULTS.md](RESULTS.md) / [RESULTS_COMPARISON.md](RESULTS_COMPARISON.md) | Generated benchmark output |
| [AGENTS.md](AGENTS.md) | Repository guidelines for AI agents |
| [pyproject.toml](pyproject.toml) | Packaging, numpy dependency, pytest dev extra |

The package is flat (`agent_expert_predictor/`), not under `src/`.

## 8. Documentation

- [Architecture](https://github.com/hungpt99-dev/agent-aware-expert-predictor/blob/main/docs/architecture.md)
- [Benchmarking](https://github.com/hungpt99-dev/agent-aware-expert-predictor/blob/main/docs/benchmarking.md)
- [Positioning vs prior work](https://github.com/hungpt99-dev/agent-aware-expert-predictor/blob/main/docs/positioning.md)
- [Results](https://github.com/hungpt99-dev/agent-aware-expert-predictor/blob/main/RESULTS.md)
- [Comparison with Magnitude](https://github.com/hungpt99-dev/agent-aware-expert-predictor/blob/main/RESULTS_COMPARISON.md)

## 9. Relation to prior work

- **DEP:** prompt-based static expert mask for pruning; AAEP uses prompt + dynamic
  agent signals for prefetching. Different objective.
- **ADEPT:** locality predictor using token history only; AAEP adds agent context
  on top.
- **SeqMoE:** sequence modeling for expert prediction; AAEP is complementary —
  agent context could feed such a model.
- **KEEP:** dynamic expert sparsification; not a predictor.
- **Magnitude:** strongest direct competitor — speculative front rows + router
  hints + interest ledger, no agent context. AAEP tests whether agent context adds
  value beyond it.
- **prefetchable-store-engine:** trained per-layer routers 2–4 layers ahead; no
  agent prompt/tool/workflow context.

See [positioning](docs/positioning) for the full table.

## 10. Status / disclaimer

AAEP is a research artifact, not a production library. The committed results come
from a MacBook Air M4 / 16 GB, macOS 26.6.2, arm64, CPU-only, using a synthetic
coding-agent trace and an explicit replay I/O model (4 MiB experts, 5 GB/s,
30 ms/token); they are not hardware measurements of a real MoE and may not
generalize. Integration with a real streaming backend is partial:
`PyriteStreamAdapter` patches `_get_expert_tensors` when `pyrite_stream` is
importable and otherwise falls back to an equivalent simulator; there is no serving
CLI and Pyrite Stream is not installed here. No real engine or model weights were
run for the Magnitude comparison — it is a mechanistic replay of the documented
policy.

## 11. License and citation

No `LICENSE` file is present and `pyproject.toml` declares no license; add one
before publishing (gap). There is no paper/preprint, so no citation block.

## Known gaps

- `docs/architecture.md`, `docs/benchmarking.md`, and `docs/positioning.md` did
  not exist; minimal stubs were created from the code and `RESULTS*.md` for
  linkage. They are not original design docs.
- `AGENTS.md` did not exist; a minimal OpenClaw-style file was created.
- No `LICENSE`, no CI, no `src/` layout (flat package), and no paper citation.
- SeqMoE-style prediction is not implemented (TBD in the comparison table).
- No Pyrite CLI/serving entry point; the adapter is library-only (TBD for a CLI).
- No real MoE engine or weights: all numbers are replay estimates on a synthetic
  trace, and the Magnitude row is a replay of its documented policy, not the Rust
  engine. Live mode requires a binary/service plus per-token telemetry.
- The public API is `predict(ctx, top_k=6)` (the context carries `layer_id`), not
  `predict(ctx, layer_id)`; the task's suggested `--residency`/`--model` flags
  differ from the actual `--residencies`/metadata-only behavior.