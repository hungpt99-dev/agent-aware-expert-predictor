"""Magnitude adapter: live metrics extraction + mechanistic replay.

Magnitude (magnitudedev/magnitude) is a Rust inference engine that tiers sparse
MoE experts across VRAM/unified memory, RAM, and NVMe and prefetches ahead using
three documented signal sources:

  1. Speculative "front rows" -- a drafter (MTP / DFlash / embedded head) proposes
     future tokens; those rows run with only resident experts and their router
     choices become prefetch requests for the real token.  Accuracy is governed by
     the drafter's acceptance rate.
  2. Router hints -- cross-layer gate prefetch: a layer's upcoming experts are
     named from routing decisions a few layers away (the project documents a
     2-4 layer horizon).
  3. An interest ledger -- one owner of which experts are wanted, by when, and how
     surely; it prices/cancels reads and calibrates each prediction source against
     actual routing outcomes.

This module provides two ways to get Magnitude's numbers:

* ``live`` -- drive a real Magnitude CLI/service and extract per-token hit/precision
  from logs or metrics when exposed.  If the build does not expose per-token expert
  statistics, returns None/empty and the caller must use the proxy or simulator.
* ``simulate`` -- replay Magnitude's *policy* (front rows + cross-layer hints +
  interest-ledger budget allocation) on the same (token, layer) trace and the same
  I/O model used for AAEP.  This is a mechanistic replay of the documented
  strategy, not the Rust engine; it is labelled as such and its parameters are
  exposed.

The simulator uses NO agent-context features (no tool/state/prompt signal),
matching Magnitude's documented prediction signal: token-history drafting plus
cross-layer hints.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from agent_expert_predictor.context import AgentContext, Trace
from agent_expert_predictor.predictor import FeatureConfig, build_predictor


@dataclass
class MagnitudeConfig:
    """Magnitude's prefetch policy as a replayable approximation."""

    depth: int = 2                 # speculative front-row depth (tokens drafted)
    acceptance: float = 0.80       # per-token drafter acceptance probability
    hint_layers: Tuple[int, ...] = (2, 3, 4)  # cross-layer hint horizon
    ledger_lr: float = 0.10        # interest-ledger learning rate (documented for completeness)
    use_ledger: bool = True        # allocate the budget by source value vs. even split
    draft_predictor: str = "adept_like"  # token-history draft, NO agent context
    history_len: int = 8


def detect_magnitude() -> Dict[str, object]:
    """Look for a runnable Magnitude CLI/service.  Never raises."""
    info: Dict[str, object] = {"available": False, "binary": None, "service": None, "error": None}
    binary = shutil.which("magnitude") or shutil.which("magnitude-cli")
    if binary:
        info.update(binary=binary, available=True)
        return info
    for env in ("MAGMEND_URL", "MAGMA_URL", "MAGNETIC_URL"):
        if os.environ.get(env):
            info.update(service=os.environ[env], binary=f"service:{os.environ[env]}", available=True)
            return info
    info["error"] = "no `magnitude` binary on PATH and no Magnitude service URL in the environment"
    return info


def collect_live_metrics(cmd: Sequence[str], timeout_s: int = 3600) -> Optional[Dict[str, object]]:
    """Run a Magnitude benchmark command and collect lines that mention experts.

    Whether per-token expert outcomes are exposed depends on the build/flags.  If
    no line mentions hits/prefetch/actual, returns None so the caller falls back
    to the simulator or the SSD-bytes proxy.
    """
    try:
        proc = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout_s)
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    rows = [ln for ln in text.splitlines()
            if "expert" in ln.lower() and any(k in ln.lower() for k in ("hit", "prefetch", "actual"))]
    if not rows:
        return None
    return {"rows": rows, "raw_tail": text[-4000:], "returncode": proc.returncode}


def _parse_logged_rows(rows: Sequence[str]) -> Optional[List[Dict[str, object]]]:
    """Best-effort parse of ``key=value`` log lines into per-token records."""
    out = []
    for line in rows:
        kv = {}
        for part in line.replace(",", " ").split():
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k.strip().lower()] = v.strip()
        try:
            token = int(kv.get("token", kv.get("t", -1)))
            layer = int(kv.get("layer", kv.get("l", -1)))
            actual = int(kv.get("actual", kv.get("actual_experts", -1)))
            prefetched = int(kv.get("prefetched", kv.get("prefetch", -1)))
            hits = int(kv.get("hits", kv.get("expert_hits", -1)))
        except (TypeError, ValueError):
            continue
        if token >= 0 and layer >= 0 and actual >= 0:
            out.append({"token": token, "layer": layer, "actual": actual,
                       "prefetched": prefetched, "hits": hits})
    return out or None


class _LayerCache:
    __slots__ = ("capacity", "order", "evictions")

    def __init__(self, capacity: int):
        self.capacity = max(1, capacity)
        self.order: List[int] = []
        self.evictions = 0

    def contains(self, e: int) -> bool:
        return e in self.order

    def touch(self, e: int) -> None:
        if e in self.order:
            self.order.remove(e)
        self.order.append(e)
        while len(self.order) > self.capacity:
            self.order.pop(0)
            self.evictions += 1


class MagnitudeSimulator:
    """Replay Magnitude's documented prefetch policy on a trace.

    Per token/layer, with a per-layer LRU and the same I/O model as AAEP:

    * draft source: a token-history predictor (ADEPT-style or last-expert) drafts
      ``depth`` tokens autoregressively; each position has confidence
      ``acceptance ** d``.  Its names are prefetch candidates.
    * hint source: for layer ``l`` and each H in ``hint_layers``, the previous
      token's expert set at layer ``l - H`` -- the cross-layer gate hint.
    * interest ledger: per-layer per-source hit counters; the per-layer budget is
      allocated by recent source value (or split evenly when evidence is thin).
    * prefetches are installed at the end of the token (available next token) and
      charged as SSD reads; synchronous misses stall.  The ledger is credited when
      the next token's actuals arrive.
    """

    def __init__(self, cfg: Optional[MagnitudeConfig] = None):
        self.cfg = cfg or MagnitudeConfig()

    def run(self, trace: Trace, capacity_per_layer: int, compute_ms_per_token: float,
            expert_bytes: int, bandwidth_bytes_per_s: float, residency: float,
            seed: int = 0) -> Dict[str, object]:
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        feature_cfg = FeatureConfig(num_layers=trace.num_layers, num_experts=trace.num_experts,
                                   top_k=trace.top_k)
        draft = build_predictor(cfg.draft_predictor, feature_cfg, seed=seed, use_prior=True)

        read_ms = (expert_bytes / bandwidth_bytes_per_s) * 1000.0
        budget_bytes_per_layer = (compute_ms_per_token / 1000.0 * bandwidth_bytes_per_s
                                 / max(1, trace.num_layers))
        budget = int(budget_bytes_per_layer // expert_bytes)
        budget = max(0, budget)

        caches = [_LayerCache(capacity_per_layer) for _ in range(trace.num_layers)]
        ledger_hit = [[0, 0] for _ in range(trace.num_layers)]   # [draft, hint]
        ledger_tot = [[0, 0] for _ in range(trace.num_layers)]
        pending: List[Optional[Tuple[List[int], List[int]]]] = [None] * trace.num_layers

        # Fast lookup: (token_id, layer) -> actual experts.
        by_tl = {(p.token_id, p.ctx.layer_id): list(p.actual_experts) for p in trace.pairs}

        token_sequences = list(trace.tokens())
        hits = misses = prefetched = prefetched_hits = 0
        stall_ms = 0
        ssd_bytes = 0
        evictions = 0
        n_tokens = 0
        n_pairs = 0
        per_layer: Dict[int, Dict[str, float]] = {}

        for ti, token_pairs in enumerate(token_sequences):
            n_tokens += 1
            for pair in token_pairs:
                n_pairs += 1
                layer = pair.ctx.layer_id
                actual = list(pair.actual_experts)
                actual_set = set(actual)
                cache = caches[layer]

                # Credit the previous step's ledger entries with this token.
                prev = pending[layer]
                if prev is not None:
                    d_set, h_set = prev
                    d_hits = len(set(d_set) & actual_set)
                    h_hits = len(set(h_set) & actual_set)
                    ledger_hit[layer][0] += d_hits
                    ledger_hit[layer][1] += h_hits
                    ledger_tot[layer][0] += 1
                    ledger_tot[layer][1] += 1
                    used = len((set(d_set) | set(h_set)) & actual_set)
                    prefetched_hits += used
                    per_layer.setdefault(layer, {"hits": 0, "misses": 0, "prefetched": 0,
                                                 "prefetched_hits": 0})["prefetched_hits"] += used
                pending[layer] = None

                avail = set(cache.order)
                hit_set = avail & actual_set
                miss_set = actual_set - avail
                hits += len(hit_set)
                misses += len(miss_set)
                st = per_layer.setdefault(layer, {"hits": 0, "misses": 0, "prefetched": 0,
                                                 "prefetched_hits": 0})
                st["hits"] += len(hit_set)
                st["misses"] += len(miss_set)

                for e in miss_set:
                    cache.touch(e)
                stall_ms += len(miss_set) * read_ms
                ssd_bytes += len(miss_set) * expert_bytes
                evictions += cache.evictions

                # ---- plan prefetch for the NEXT token (no agent context) ----
                next_pair = next(((p.ctx.layer_id, p) for p in token_sequences[ti + 1]
                                  if p.ctx.layer_id == layer), None) if ti + 1 < len(token_sequences) else None
                if next_pair is not None and budget > 0:
                    # Draft source: autoregressive token-history draft.
                    draft_candidates: List[int] = []
                    dctx = pair.ctx
                    for d in range(max(1, cfg.depth)):
                        top = draft.predict(dctx, top_k=trace.top_k)
                        for e in top:
                            if e not in draft_candidates:
                                draft_candidates.append(e)
                        dctx = AgentContext(
                            prompt_hash=dctx.prompt_hash,
                            last_tool=dctx.last_tool,
                            workflow_state=dctx.workflow_state,
                            token_history=(list(dctx.token_history) + [d + 1])[-cfg.history_len:],
                            layer_id=dctx.layer_id,
                            prev_experts=list(top),
                        )
                    # Hint source: cross-layer gate hints from l-H (previous token).
                    hint_candidates: List[int] = []
                    for H in cfg.hint_layers:
                        src = layer - H
                        if src >= 0:
                            for e in by_tl.get((ti, src), []):
                                if e not in hint_candidates:
                                    hint_candidates.append(e)

                    # Interest-ledger budget allocation between sources.
                    d_tot, h_tot = ledger_tot[layer]
                    if cfg.use_ledger and (d_tot + h_tot) >= 4:
                        d_score = ledger_hit[layer][0] / d_tot if d_tot else 0.0
                        h_score = ledger_hit[layer][1] / h_tot if h_tot else 0.0
                        if d_score <= 0.0 and h_score <= 0.0:
                            n_d, n_h = max(1, budget // 2), budget - max(1, budget // 2)
                        else:
                            total = d_score + h_score
                            n_d = int(round(budget * d_score / total)) if total > 0 else budget
                            n_h = budget - n_d
                            if budget >= 2 and n_d == 0 and h_score > 0:
                                n_d, n_h = 1, budget - 1
                            if budget >= 2 and n_h == 0 and d_score > 0:
                                n_d, n_h = budget - 1, 1
                    else:
                        n_d, n_h = max(1, budget // 2), budget - max(1, budget // 2)
                    n_d, n_h = min(n_d, budget), max(0, budget - n_d)

                    d_pick = draft_candidates[:n_d]
                    h_pick = hint_candidates[:n_h]
                    chosen: List[int] = []
                    for e in d_pick + h_pick:
                        if e not in chosen:
                            chosen.append(e)
                    chosen = chosen[:budget]

                    inserted: List[int] = []
                    for e in chosen:
                        if e in cache.order:
                            continue
                        cache.touch(e)
                        inserted.append(e)
                    prefetched += len(inserted)
                    ssd_bytes += len(inserted) * expert_bytes
                    st["prefetched"] += len(inserted)
                    # Credit the exact inserted sets per source (never the
                    # pre-dedup/pre-cap picks), so precision cannot exceed 100%.
                    d_ins = [e for e in d_pick if e in inserted]
                    h_ins = [e for e in h_pick if e in inserted]
                    pending[layer] = (d_ins, h_ins)

                # Learn from the actuals (token-history draft only).
                draft.update(pair.ctx, actual)

        total_actual = sum(s["hits"] + s["misses"] for s in per_layer.values())
        total_prefetched = sum(s["prefetched"] for s in per_layer.values())
        total_prefetched_hits = sum(s["prefetched_hits"] for s in per_layer.values())
        decode_seconds = n_tokens * (compute_ms_per_token / 1000.0) + stall_ms / 1000.0
        tok_s = n_tokens / decode_seconds if decode_seconds > 0 else 0.0

        per_layer_out = {}
        for l, s in per_layer.items():
            actual_l = s["hits"] + s["misses"]
            per_layer_out[l] = {
                "hit_rate": s["hits"] / actual_l if actual_l else 0.0,
                "prefetch_precision": (s["prefetched_hits"] / s["prefetched"]) if s["prefetched"] else None,
                "actual_experts": actual_l,
                "prefetched": s["prefetched"],
                "prefetched_hits": s["prefetched_hits"],
            }

        return {
            "predictor": "magnitude_sim",
            "backend": "magnitude_sim",
            "residency": residency,
            "capacity_per_layer": capacity_per_layer,
            "prefetch_mode": "budget",
            "generator_mode": trace.meta.get("mode", "default"),
            "hit_rate": hits / total_actual if total_actual else 0.0,
            "prefetch_precision": (prefetched_hits / prefetched) if prefetched else None,
            "decode_tok_s": tok_s,
            "stall_ms_per_token": stall_ms / n_tokens if n_tokens else 0.0,
            "ssd_bytes_per_token": ssd_bytes / n_tokens if n_tokens else 0.0,
            "cache_evictions": evictions,
            "latency_ms_mean": 0.0,
            "latency_ms_p95": 0.0,
            "latency_ms_max": 0.0,
            "n_tokens": n_tokens,
            "n_pairs": n_pairs,
            "compute_ms_per_token": compute_ms_per_token,
            "per_layer": per_layer_out,
            "_magnitude_config": vars(cfg),
        }


def run_magnitude(trace: Trace, capacity_per_layer: int, compute_ms_per_token: float,
                  expert_bytes: int, bandwidth_bytes_per_s: float, residency: float,
                  seed: int = 0, config: Optional[MagnitudeConfig] = None,
                  live: bool = False, live_cmd: Optional[Sequence[str]] = None) -> Dict[str, object]:
    """Dispatch to live metrics (if requested and available) or the simulator."""
    if live:
        info = detect_magnitude()
        if not info.get("available"):
            return {"error": "magnitude not available; use simulate mode", "detection": info}
        if live_cmd is None:
            return {"error": "live mode needs live_cmd (benchmark command + log extraction)",
                    "detection": info}
        collected = collect_live_metrics(live_cmd)
        if collected is None:
            return {"error": "live run produced no parseable per-token expert metrics; "
                            "use simulate mode or the SSD-bytes proxy", "detection": info}
        parsed = _parse_logged_rows(collected.get("rows", []))
        if parsed is None:
            return {"error": "log lines found but not parseable into per-token records",
                    "detection": info}
        total_actual = sum(r["actual"] for r in parsed)
        total_hits = sum(r["hits"] for r in parsed)
        total_pref = sum(r["prefetched"] for r in parsed)
        return {
            "predictor": "magnitude_live",
            "backend": "magnitude_live",
            "residency": residency,
            "capacity_per_layer": capacity_per_layer,
            "prefetch_mode": "live",
            "generator_mode": trace.meta.get("mode", "default"),
            "hit_rate": total_hits / total_actual if total_actual else 0.0,
            "prefetch_precision": (sum(r["hits"] for r in parsed) / total_pref) if total_pref else None,
            "decode_tok_s": None,
            "stall_ms_per_token": None,
            "ssd_bytes_per_token": None,
            "cache_evictions": None,
            "latency_ms_mean": None,
            "latency_ms_p95": None,
            "latency_ms_max": None,
            "n_tokens": trace.num_tokens,
            "n_pairs": len(trace.pairs),
            "per_layer": {},
            "_live": True,
            "_raw_rows": parsed[:2000],
        }
    return MagnitudeSimulator(config).run(trace, capacity_per_layer, compute_ms_per_token,
                                        expert_bytes, bandwidth_bytes_per_s, residency, seed=seed)