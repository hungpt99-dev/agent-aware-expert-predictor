"""Backend interface + the I/O model used to score predictors.

Pyrite Stream itself is not installed in this environment, so the numbers come
from this trace-replay simulator.  It models the two costs that matter for a
streaming MoE and nothing else:

* **compute** -- a constant per token (``compute_ms_per_token``), representing
  the dense attention/MLP work that overlaps with expert loads.
* **expert I/O** -- an expert costs ``expert_bytes`` and the SSD delivers
  ``bandwidth_bytes_per_s``.  A synchronous read stalls the decoder; a
  background prefetch issued during the current token's compute is hidden if
  it fits in the per-layer prefetch budget (``compute_time / L * bandwidth``),
  otherwise it is dropped and will stall when actually used.

Cache: per-layer LRU with ``capacity_per_layer`` slots.  ``hit_rate`` is the
fraction of router-selected experts already present (resident + prefetched and
arrived) at selection time; ``prefetch_precision`` is the fraction of issued
prefetches that were used by the next token.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, Iterable
from ..context import AgentContext, List, Optional, Sequence, Tuple

import numpy as np

from ..context import Trace, TracePair
from ..predictor import BasePredictor


class ExpertLRU:
    """Per-layer LRU cache (same semantics as Pyrite Stream's ExpertLRUCache)."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._data: "OrderedDict[int, None]" = OrderedDict()
        self.evictions = 0

    def __contains__(self, expert: int) -> bool:
        return expert in self._data

    def __len__(self) -> int:
        return len(self._data)

    def get(self, expert: int) -> bool:
        if expert in self._data:
            self._data.move_to_end(expert)
            return True
        return False

    def put(self, expert: int) -> int:
        """Insert, evicting the oldest entry if full. Returns evictions caused."""
        if expert in self._data:
            self._data.move_to_end(expert)
            return 0
        if len(self._data) >= self.capacity:
            self._data.popitem(last=False)
            self.evictions += 1
        self._data[expert] = None
        return 1

    def keys(self) -> Iterable[int]:
        return list(self._data.keys())


@dataclass
class SimConfig:
    capacity_per_layer: int
    expert_bytes: int = 4 * 1024 * 1024
    bandwidth_bytes_per_s: float = 5_000_000_000.0
    compute_ms_per_token: float = 30.0
    prefetch_mode: str = "budget"  # "budget" | "all"
    bandwidth_mode: str = "free"  # "free" | "shared" (shared B between prefetch + misses)
    budget_fraction: float = 1.0
    buffer_capacity_per_layer: int = 0  # 0 = max(4, capacity // 2)

    def __post_init__(self) -> None:
        if self.prefetch_mode not in ("budget", "all"):
            raise ValueError("prefetch_mode must be 'budget' or 'all'")
        if self.bandwidth_mode not in ("free", "shared"):
            raise ValueError("bandwidth_mode must be 'free' or 'shared'")
        if self.capacity_per_layer <= 0:
            raise ValueError("capacity_per_layer must be positive")
        if self.buffer_capacity_per_layer <= 0:
            self.buffer_capacity_per_layer = max(4, self.capacity_per_layer // 2)


@dataclass
class LayerStats:
    layer_id: int
    actual_experts: int = 0
    hits: int = 0
    misses: int = 0
    prefetched: int = 0
    prefetched_hits: int = 0
    ssd_bytes: int = 0
    stall_ms: float = 0.0
    evictions: int = 0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.actual_experts if self.actual_experts else 0.0

    @property
    def precision(self) -> float:
        return self.prefetched_hits / self.prefetched if self.prefetched else 0.0


@dataclass
class SimResult:
    predictor: str
    backend: str
    residency: float
    capacity_per_layer: int
    prefetch_mode: str
    hit_rate: float
    prefetch_precision: Optional[float]
    decode_tok_s: float
    stall_ms_per_token: float
    ssd_bytes_per_token: float
    cache_evictions: int
    latency_ms_mean: float
    latency_ms_p95: float
    latency_ms_max: float
    n_tokens: int
    n_pairs: int
    compute_ms_per_token: float
    per_layer: Dict[int, LayerStats] = field(default_factory=dict)
    extra: Dict[str, float] = field(default_factory=dict)
    scored_hit_rate: float = 0.0
    scored_prefetch_precision: Optional[float] = None
    scored_pairs: int = 0
    top1_accuracy: float = 0.0
    scored_top1_accuracy: float = 0.0

    def row(self) -> Dict[str, object]:
        return {
            "predictor": self.predictor,
            "backend": self.backend,
            "residency": self.residency,
            "capacity_per_layer": self.capacity_per_layer,
            "prefetch_mode": self.prefetch_mode,
            "hit_rate": round(self.hit_rate, 4),
            "prefetch_precision": None if self.prefetch_precision is None else round(self.prefetch_precision, 4),
            "scored_hit_rate": round(self.scored_hit_rate, 4),
            "scored_prefetch_precision": None if self.scored_prefetch_precision is None else round(self.scored_prefetch_precision, 4),
            "scored_pairs": self.scored_pairs,
            "top1_accuracy": round(self.top1_accuracy, 4),
            "scored_top1_accuracy": round(self.scored_top1_accuracy, 4),
            "decode_tok_s": round(self.decode_tok_s, 2),
            "stall_ms_per_token": round(self.stall_ms_per_token, 3),
            "ssd_bytes_per_token": int(self.ssd_bytes_per_token),
            "cache_evictions": self.cache_evictions,
            "latency_ms_mean": round(self.latency_ms_mean, 4),
            "latency_ms_p95": round(self.latency_ms_p95, 4),
            "latency_ms_max": round(self.latency_ms_max, 4),
            "n_tokens": self.n_tokens,
            "n_pairs": self.n_pairs,
        }


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 1:
        return float(arr[0])
    return float(np.percentile(arr, q * 100.0))


class PrefetchSimulator:
    """Replay a trace through a predictor with an LRU + prefetch engine."""

    def __init__(
        self,
        trace: Trace,
        cfg: SimConfig,
        backend: str = "numpy_sim",
    ):
        self.trace = trace
        self.cfg = cfg
        self.backend = backend
        self.read_ms = (cfg.expert_bytes / cfg.bandwidth_bytes_per_s) * 1000.0
        # Per-layer prefetch budget: the bytes the current token's compute can
        # hide, divided across layers (fair-share scheduler, documented).
        self.budget_bytes_per_layer = (
            cfg.compute_ms_per_token / 1000.0 * cfg.bandwidth_bytes_per_s / max(1, trace.num_layers) * cfg.budget_fraction
        )
        self.budget_experts_per_layer = int(self.budget_bytes_per_layer // cfg.expert_bytes)

    # -- public ------------------------------------------------------------
    def run(
        self,
        predictor: Optional[BasePredictor],
        residency: float,
        label: Optional[str] = None,
    ) -> SimResult:
        trace = self.trace
        cfg = self.cfg
        caches = [ExpertLRU(cfg.capacity_per_layer) for _ in range(trace.num_layers)]
        # Experts prefetched for the next token, installed into the cache at
        # the end of the current step (async fill, no stall at issue time).
        pending: List[List[int]] = [[] for _ in range(trace.num_layers)]
        pending_top1: List[Optional[int]] = [None] * trace.num_layers
        stats = [LayerStats(layer_id=l) for l in range(trace.num_layers)]

        hits = misses = prefetched = prefetched_hits = 0
        scored_pairs = scored_hits = scored_actual = 0
        scored_prefetched = scored_prefetched_hits = 0
        scored_top1_hits = scored_top1_n = top1_hits = top1_n = 0
        stall_ms = 0.0
        latencies: List[float] = []
        tokens = 0
        pairs = 0
        token_sequences = list(trace.tokens())
        read_ms = self.read_ms
        shared_stall_ms = 0.0
        token_prefetch_bytes = 0
        token_miss_bytes = 0
        available_bw_sum = 0.0
        available_bw_n = 0

        if predictor is not None and not getattr(predictor, "uses_oracle", False):
            # Warm up lazy allocations/one-hots so the reported latency is
            # steady-state, then reset the online counters so the replay starts
            # from a clean slate (the warmup must not change the results).
            dummy = AgentContext(
                prompt_hash="warmup",
                last_tool="read_file",
                workflow_state="explore",
                token_history=[0, 1, 2],
                layer_id=0,
                prev_experts=[],
            )
            for _ in range(3):
                for l in range(trace.num_layers):
                    dummy.layer_id = l
                    predictor.predict(dummy, top_k=trace.top_k)
            reset = getattr(predictor, "reset", None)
            if reset is not None:
                reset()

        for ti, token_pairs in enumerate(token_sequences):
            tokens += 1
            next_by_layer: dict[int, object] = {}
            if ti + 1 < len(token_sequences):
                for p in token_sequences[ti + 1]:
                    next_by_layer[p.ctx.layer_id] = p

            for pair in token_pairs:
                pairs += 1
                layer = pair.ctx.layer_id
                actual = list(pair.actual_experts)
                actual_set = set(actual)
                cache = caches[layer]
                is_oracle = getattr(predictor, "uses_oracle", False)

                # 1. Score this token against the cache.  Prefetches issued at
                # the end of the previous step were already filled in, so they
                # count as available without stalling.
                available = set(cache.keys())
                eval_available = (available | actual_set) if is_oracle else available

                hit_set = eval_available & actual_set
                miss_set = actual_set - eval_available
                hits += len(hit_set)
                misses += len(miss_set)
                stats[layer].actual_experts += len(actual)
                stats[layer].hits += len(hit_set)
                stats[layer].misses += len(miss_set)

                # 2. Synchronous misses stall; background prefetches overlap
                # compute and are charged as SSD reads but not stalls.
                for expert in miss_set:
                    cache.put(expert)
                if cfg.bandwidth_mode == "shared":
                    token_miss_bytes += len(miss_set) * cfg.expert_bytes
                else:
                    stall_ms += len(miss_set) * read_ms
                stats[layer].ssd_bytes += len(miss_set) * cfg.expert_bytes

                # 3. Precision of the previous step's prefetch for this token.
                used = 0
                if pending[layer]:
                    used = len(set(pending[layer]) & actual_set)
                    prefetched_hits += used
                    stats[layer].prefetched_hits += used
                    if pair.score:
                        scored_prefetched += len(pending[layer])
                        scored_prefetched_hits += used
                if pair.score:
                    scored_pairs += 1
                    scored_actual += len(actual)
                    scored_hits += len(hit_set)
                if pending_top1[layer] is not None:
                    top1_n += 1
                    top1_hits += int(pending_top1[layer] == actual[0])
                    if pair.score:
                        scored_top1_n += 1
                        scored_top1_hits += int(pending_top1[layer] == actual[0])

                # 4. Issue the prefetch for the NEXT token.  In an agent loop
                # the next context (tool result / workflow state) is known at
                # the end of the current step, so the predictor runs one step
                # early and its I/O overlaps this token's compute.
                if is_oracle:
                    target = list(next_by_layer[layer].actual_experts) if layer in next_by_layer else []
                elif predictor is not None and layer in next_by_layer:
                    # One-step-ahead: current context -> the NEXT token's
                    # experts, which is the transition the engine has to hide.
                    t0 = time.perf_counter_ns()
                    target = list(predictor.predict(pair.ctx, top_k=trace.top_k))
                    latencies.append((time.perf_counter_ns() - t0) / 1e6)
                else:
                    target = []

                budget = len(target) if (cfg.prefetch_mode == "all" or is_oracle) else self.budget_experts_per_layer
                chosen = [e for e in target if e not in set(cache.keys())][:budget]
                inserted: List[int] = []
                for expert in chosen:
                    if expert in cache.keys():
                        continue
                    cache.put(expert)
                    inserted.append(expert)
                prefetched += len(inserted)
                stats[layer].prefetched += len(inserted)
                stats[layer].ssd_bytes += len(inserted) * cfg.expert_bytes
                token_prefetch_bytes += len(inserted) * cfg.expert_bytes
                pending[layer] = inserted
                pending_top1[layer] = target[0] if target else None

                # 5. Learn the transition (current context -> next token's
                #    experts), the exact target the prefetch predicts.  This
                #    must run in BOTH bandwidth modes; keeping it inside the
                #    shared-mode branch left free mode with a frozen prior and
                #    ~1/64 prefetch precision.
                if predictor is not None and not is_oracle and layer in next_by_layer:
                    predictor.update(pair.ctx, list(next_by_layer[layer].actual_experts))

            # Shared-bandwidth mode: prefetch traffic competes with on-demand
            # misses for the same SSD link.  Per token:
            #   available_bw_for_miss = B - prefetch_bw_used
            #   miss_time = bytes_needed / available_bw_for_miss
            # where prefetch_bw_used is the prefetch bytes spread over the
            # token's compute window (bytes/s).  Wasted prefetch therefore
            # reduces the bandwidth available to misses and slows the token.
            if cfg.bandwidth_mode == "shared":
                compute_s = cfg.compute_ms_per_token / 1000.0
                prefetch_bw_used = token_prefetch_bytes / compute_s
                available_bw = max(
                    cfg.bandwidth_bytes_per_s - prefetch_bw_used,
                    cfg.bandwidth_bytes_per_s * 0.01,
                )
                miss_time_s = token_miss_bytes / available_bw
                shared_stall_ms += miss_time_s * 1000.0
                available_bw_sum += available_bw
                available_bw_n += 1
                token_prefetch_bytes = 0
                token_miss_bytes = 0

        total_actual = sum(s.actual_experts for s in stats)
        total_prefetched = sum(s.prefetched for s in stats)
        total_prefetched_hits = sum(s.prefetched_hits for s in stats)
        total_stall_ms = shared_stall_ms if cfg.bandwidth_mode == "shared" else sum(s.misses * read_ms for s in stats)
        total_ssd_bytes = sum(s.ssd_bytes for s in stats)
        if cfg.bandwidth_mode != "shared":
            # The loop-level accumulator must agree with the per-layer one; catch
            # accounting drift rather than silently reporting a wrong number.
            assert abs(stall_ms - total_stall_ms) < 1e-6, (stall_ms, total_stall_ms)
        evictions = sum(c.evictions for c in caches)

        decode_seconds = tokens * (cfg.compute_ms_per_token / 1000.0) + total_stall_ms / 1000.0
        tok_s = tokens / decode_seconds if decode_seconds > 0 else 0.0
        name = label or (predictor.name if predictor is not None else "lru_only")

        return SimResult(
            predictor=name,
            backend=self.backend,
            residency=residency,
            capacity_per_layer=cfg.capacity_per_layer,
            prefetch_mode=cfg.prefetch_mode,
            hit_rate=hits / total_actual if total_actual else 0.0,
            prefetch_precision=(prefetched_hits / prefetched) if prefetched else None,
            scored_hit_rate=(scored_hits / scored_actual) if scored_actual else 0.0,
            scored_prefetch_precision=(scored_prefetched_hits / scored_prefetched) if scored_prefetched else None,
            scored_pairs=scored_pairs,
            top1_accuracy=(top1_hits / top1_n) if top1_n else 0.0,
            scored_top1_accuracy=(scored_top1_hits / scored_top1_n) if scored_top1_n else 0.0,
            decode_tok_s=tok_s,
            stall_ms_per_token=(total_stall_ms / tokens) if tokens else 0.0,
            ssd_bytes_per_token=(total_ssd_bytes / tokens) if tokens else 0.0,
            cache_evictions=evictions,
            latency_ms_mean=float(np.mean(latencies)) if latencies else 0.0,
            latency_ms_p95=_percentile(latencies, 0.95),
            latency_ms_max=float(np.max(latencies)) if latencies else 0.0,
            n_tokens=tokens,
            n_pairs=pairs,
            compute_ms_per_token=cfg.compute_ms_per_token,
            per_layer={s.layer_id: s for s in stats},
            extra={
                "bandwidth_mode": cfg.bandwidth_mode,
                "prefetch_bytes_per_token": (sum(s.prefetched for s in stats) * cfg.expert_bytes / tokens)
                if tokens else 0.0,
                "miss_bytes_per_token": (sum(s.misses for s in stats) * cfg.expert_bytes / tokens)
                if tokens else 0.0,
                "shared_available_bw_mean_bps": (available_bw_sum / available_bw_n)
                if available_bw_n else 0.0,
            },
        )