# Architecture

Placeholder: `docs/` was missing when this README was written. This stub was
created from the package and `RESULTS.md`; it is not an original design doc.

```
coding-agent request
      |
      v
backend layer (e.g. Pyrite Stream / MLX wrapper)
  |-- builds AgentContext{prompt_hash, last_tool, workflow_state,
  |                       token_history, layer_id, prev_experts}
  v
predictor.predict(ctx, top_k=6) -> top-K expert ids
  |-- online update(ctx, actual_experts) after the router selects them
  v
adapter (PyriteStreamAdapter patches _get_expert_tensors, or PrefetchSimulator)
  |-- async prefetch of predicted experts
  v
backend cache (LRU) / SSD streaming
  |
  +--> router selects actual experts -> hit / miss -> stall + SSD bytes
```

Public API: `predict(ctx, top_k=6)` and `update(ctx, actual_experts)` on any
`BasePredictor`; `build_predictor(name, FeatureConfig, seed=..., use_prior=...)`.
`AgentContext` carries `layer_id`, so the prompt's `predict(ctx, layer_id)`
shape is realized by passing the context, which includes the layer.

See `README.md` 1.4/1.5 for the flow and results, and
`agent_expert_predictor/adapters/base.py` for the I/O model.

## OpenCode integration

OpenCode does not provide `AgentContext`; a backend wrapper must infer
`last_tool` / `workflow_state` from the request payload (tool name, phase in the
agent loop). AAEP plugs into that wrapper, not into OpenCode directly.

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