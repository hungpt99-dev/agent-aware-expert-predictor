# Positioning

Placeholder: `docs/` was missing when this README was written. This stub was
created from the package, `README.md`, and `RESULTS_COMPARISON.md`; it is not an
original positioning doc.

AAEP predicts next-token MoE experts from coding-agent context (last tool,
workflow state, prompt hash, token history) and prefetches them in a streaming
backend. It is middleware, not an inference engine.

| Method | Signal | Objective | Difference |
| --- | --- | --- | --- |
| DEP | prompt/task | per-request expert mask (pruning) | prunes; AAEP prefetches and never changes the compute graph |
| ADEPT | `[layer, delta_t, prev_expert]` | prefetch | token history only; no agent signal |
| SeqMoE | sequence model | prefetch | sequence modeling; no agent/workflow state |
| KEEP | activation sparsity | sparsification | not a next-token predictor |
| Magnitude | speculative front rows + router hints + interest ledger | prefetch | strongest baseline; no agent context |
| prefetchable-store-engine | trained routers, 2-4 layers ahead | prefetch | no agent prompt/tool/workflow context |

Research question: does adding agent-context features improve hit rate/precision
and decode speed for coding-agent workloads on memory-constrained Apple Silicon
vs token-history-only and prompt-only predictors?

Bundled result: AAEP is directionally ahead of ADEPT-like on precision and of
Magnitude on hit rate/precision/tok/s, but the pre-registered hard gates at 0.45
residency are not met (+0.67 pp hit, 1.03x tok/s, +1.0% SSD). See
`RESULTS_COMPARISON.md`.

This is a research artifact, not a production runtime.