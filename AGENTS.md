# Repository guidelines (OpenClaw style)

- Keep docs concise; link to `docs/` instead of duplicating long content.
- No personal hostnames or machine-specific paths.
- Absolute GitHub URLs only in `README.md`; internal links are root-relative
  and omit `.md`.
- Do not invent numbers or flags. If a command/link is missing, write TBD and
  list it under "Known gaps".
- Verify every command and link before finishing.
- Layout: flat package `agent_expert_predictor/` (no `src/`), `benchmarks/`,
  `tests/`, `docs/`, generated `RESULTS*.md`.
- Install: `pip install -e ".[dev]"`; tests: `python -m pytest -q`
  (25 passing as of this writing).
- Benchmarks: `python benchmarks/bench_predictor.py ...` and
  `python benchmarks/compare_with_magnitude.py ...` (see `docs/benchmarking.md`).
- Known gaps: no LICENSE, no CI, no SeqMoE implementation, no Pyrite CLI/serving
  entry point, no real engine/weight runs.