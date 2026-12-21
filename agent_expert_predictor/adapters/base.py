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

import bisect
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ..context import AgentContext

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


VALID_EVICTION_POLICIES = ("lru", "next_use", "hybrid", "oracle")


class ExpertCache:
    """Per-layer cache with a pluggable eviction policy.

    ``lru`` reproduces the old ``ExpertLRU`` order and behavior exactly (the
    benchmark baseline).  ``next_use``/``hybrid`` use a side-effect-free
    ``score_fn(layer, ctx, token_id) -> np.ndarray`` supplied by
    :class:`PrefetchSimulator`: the score is the max predicted next-use
    probability over the lookahead window, with zero for experts outside the
    union of the window's top-K (the task's "not predicted -> 0").  The
    predictor is never given future ground-truth experts; the oracle policy
    is the explicit ceiling and uses ground-truth next uses.

    ``hybrid`` interprets the task's ``evict_score`` as a *retention* score:
    high next-use, recency and frequency keep an expert, and the lowest
    retention is evicted.  Equivalently, this evicts the highest cost
    ``alpha*(1-next_use) + beta*age + gamma*frequency``; the age/frequency
    terms are min-max normalized across the resident set.  The defaults are
    heuristic and should be tuned on held-out traces.

    Metrics: ``copies`` (expert loads into this cache), ``evictions``,
    per-decision wall times, and eviction records for post-hoc recall.
    """

    def __init__(
        self,
        capacity: int,
        policy: str = "lru",
        alpha: float = 0.7,
        beta: float = 0.2,
        gamma: float = 0.1,
        lookahead: int = 16,
        score_fn: Optional[Callable[[int, Optional[AgentContext], int], np.ndarray]] = None,
        oracle_next_use: Optional[Callable[[int, int, int], float]] = None,
        layer_id: int = 0,
    ):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if policy not in VALID_EVICTION_POLICIES:
            raise ValueError(f"policy must be one of {VALID_EVICTION_POLICIES}")
        if policy in ("next_use", "hybrid") and score_fn is None:
            # Degrade to LRU rather than crash; the row documents the policy.
            pass
        self.capacity = int(capacity)
        self.policy = policy
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.lookahead = int(lookahead)
        self.score_fn = score_fn
        self.oracle_next_use = oracle_next_use
        self.layer_id = int(layer_id)
        self._data: "OrderedDict[int, None]" = OrderedDict()
        self.evictions = 0
        self.copies = 0
        self.decision_times_ms: List[float] = []
        self.eviction_records: List[Dict[str, object]] = []
        self.last_used_token: Dict[int, int] = {}
        self.freq: Dict[int, int] = {}

    @staticmethod
    def _norm01(values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return values
        lo, hi = float(values.min()), float(values.max())
        if hi - lo <= 1e-12:
            return np.zeros_like(values)
        return (values - lo) / (hi - lo)

    def __contains__(self, expert: int) -> bool:
        return int(expert) in self._data

    def __len__(self) -> int:
        return len(self._data)

    def keys(self) -> Iterable[int]:
        return list(self._data.keys())

    def note_use(self, expert: int, token_id: int) -> None:
        """Record an actual use (hit or just-loaded miss) for hybrid priors."""
        e = int(expert)
        t = int(token_id)
        if e not in self._data:
            return
        self.last_used_token[e] = t
        self.freq[e] = self.freq.get(e, 0) + 1
        self._data.move_to_end(e)

    def _choose_victim(
        self,
        ctx: Optional[AgentContext],
        token_id: int,
        is_prefetch: bool,
    ) -> int:
        keys = list(self._data.keys())
        if self.policy == "lru":
            return keys[0]
        if self.policy == "oracle":
            if self.oracle_next_use is None:
                return keys[0]
            best_e = keys[0]
            best_nxt = -1.0
            best_idx = 0
            for i, e in enumerate(keys):
                try:
                    nxt = float(self.oracle_next_use(self.layer_id, e, token_id))
                except Exception:  # noqa: BLE001 - fall back to LRU on a bad map
                    nxt = -1.0
                if nxt == float("inf"):
                    nxt = 1e300
                if nxt > best_nxt or (nxt == best_nxt and i < best_idx):
                    best_e, best_nxt, best_idx = e, nxt, i
            return best_e

        # next_use / hybrid: need a score vector; fall back to LRU if absent.
        if self.score_fn is None:
            return keys[0]
        try:
            scores = np.asarray(self.score_fn(self.layer_id, ctx, token_id), dtype=np.float64)
        except Exception:  # noqa: BLE001 - never let eviction crash the replay
            return keys[0]
        scores = np.nan_to_num(scores, nan=-1e30, posinf=1e30, neginf=-1e30)
        score_vec = np.array(
            [float(scores[e]) if 0 <= e < scores.size else 0.0 for e in keys],
            dtype=np.float64,
        )
        if self.policy == "next_use":
            best_i = min(range(len(keys)), key=lambda i: (float(score_vec[i]), i))
            return keys[best_i]

        # hybrid: retention = alpha*next_use + beta*recency + gamma*frequency.
        ages = np.array(
            [float(token_id - self.last_used_token.get(e, token_id)) for e in keys],
            dtype=np.float64,
        )
        freqs = np.array([float(self.freq.get(e, 0)) for e in keys], dtype=np.float64)
        age_n = self._norm01(ages)
        freq_n = self._norm01(freqs)
        retention = self.alpha * score_vec + self.beta * (1.0 - age_n) + self.gamma * freq_n
        best_i = min(range(len(keys)), key=lambda i: (float(retention[i]), i))
        return keys[best_i]

    def put(
        self,
        expert: int,
        ctx: Optional[AgentContext] = None,
        token_id: Optional[int] = None,
        is_prefetch: bool = False,
    ) -> int:
        """Insert an expert; returns 1 if a new copy was inserted, else 0.

        When full, a victim is chosen with the configured policy and the
        decision wall time is recorded.  Prefetch inserts do not count as
        actual uses for the hybrid frequency/age priors (they do occupy the
        LRU order, matching the old cache's behavior).
        """
        e = int(expert)
        t = int(token_id) if token_id is not None else 0
        if e in self._data:
            self._data.move_to_end(e)
            if not is_prefetch:
                self.last_used_token[e] = t
                self.freq[e] = self.freq.get(e, 0) + 1
            return 0
        if len(self._data) >= self.capacity:
            t0 = time.perf_counter_ns()
            victim = self._choose_victim(ctx, t, is_prefetch)
            self.decision_times_ms.append((time.perf_counter_ns() - t0) / 1e6)
            if victim is None:
                victim = next(iter(self._data))
            self._data.pop(victim, None)
            self.evictions += 1
            self.eviction_records.append(
                {
                    "layer": self.layer_id,
                    "token_id": t,
                    "expert": int(victim),
                    "policy": self.policy,
                    "prefetch": bool(is_prefetch),
                }
            )
        self._data[e] = None
        self.copies += 1
        self.last_used_token[e] = t
        if not is_prefetch:
            self.freq[e] = self.freq.get(e, 0) + 1
        return 1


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
    eviction_policy: str = "lru"  # "lru" | "next_use" | "hybrid" | "oracle"
    evict_alpha: float = 0.7
    evict_beta: float = 0.2
    evict_gamma: float = 0.1
    eviction_lookahead: int = 16

    def __post_init__(self) -> None:
        if self.prefetch_mode not in ("budget", "all"):
            raise ValueError("prefetch_mode must be 'budget' or 'all'")
        if self.bandwidth_mode not in ("free", "shared"):
            raise ValueError("bandwidth_mode must be 'free' or 'shared'")
        if self.capacity_per_layer <= 0:
            raise ValueError("capacity_per_layer must be positive")
        if self.eviction_policy not in VALID_EVICTION_POLICIES:
            raise ValueError(f"eviction_policy must be one of {VALID_EVICTION_POLICIES}")
        if self.eviction_lookahead < 1:
            raise ValueError("eviction_lookahead must be >= 1")
        for name, value in (
            ("evict_alpha", self.evict_alpha),
            ("evict_beta", self.evict_beta),
            ("evict_gamma", self.evict_gamma),
        ):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number")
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
    expert_copies: int = 0
    eviction_decisions: int = 0
    eviction_decision_ms_median: float = 0.0
    eviction_decision_ms_p99: float = 0.0
    next_use_recall: float = 0.0
    eviction_policy: str = "lru"
    effective_eviction_policy: str = "lru"
    eviction_lookahead: int = 16
    evict_alpha: float = 0.7
    evict_beta: float = 0.2
    evict_gamma: float = 0.1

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
            "expert_copies": self.expert_copies,
            "eviction_decisions": self.eviction_decisions,
            "eviction_decision_ms_median": round(self.eviction_decision_ms_median, 4),
            "eviction_decision_ms_p99": round(self.eviction_decision_ms_p99, 4),
            "next_use_recall": round(self.next_use_recall, 4),
            "eviction_policy": self.eviction_policy,
            "effective_eviction_policy": self.effective_eviction_policy,
            "eviction_lookahead": self.eviction_lookahead,
            "evict_alpha": self.evict_alpha,
            "evict_beta": self.evict_beta,
            "evict_gamma": self.evict_gamma,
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

        # Eviction support.  The oracle ceiling uses the ground-truth next-use
        # map; the predictor policies use a side-effect-free scorer that holds
        # the agent context constant and looks ahead W layers.  The scorer is
        # memoized per (layer, token) because several evictions can share the
        # same decision context.
        next_use_maps: List[Dict[int, List[int]]] = [dict() for _ in range(trace.num_layers)]
        for token_pairs in trace.tokens():
            for p in token_pairs:
                layer = p.ctx.layer_id
                for expert in p.actual_experts:
                    next_use_maps[layer].setdefault(int(expert), []).append(int(p.token_id))
        for layer_map in next_use_maps:
            for expert in layer_map:
                layer_map[expert].sort()

        def oracle_next_use(layer: int, expert: int, token_id: int) -> float:
            arr = next_use_maps[layer].get(int(expert))
            if not arr:
                return float("inf")
            idx = bisect.bisect_right(arr, int(token_id))
            return float(arr[idx]) if idx < len(arr) else float("inf")

        score_fn = None
        # A predictor-less run cannot score next use; it must fall back to the
        # exact LRU baseline (including its recency order), not to a
        # recency-updated variant that would silently "improve" the LRU row.
        effective_policy = cfg.eviction_policy
        if predictor is None and cfg.eviction_policy in ("next_use", "hybrid"):
            effective_policy = "lru"
        if cfg.eviction_policy in ("next_use", "hybrid") and predictor is not None:
            memo: Dict[Tuple[int, int], np.ndarray] = {}
            lookahead = max(1, int(cfg.eviction_lookahead))

            def score_fn(layer: int, ctx: AgentContext, token_id: int) -> np.ndarray:
                key = (int(layer), int(token_id))
                if key in memo:
                    return memo[key]
                max_scores = np.zeros(trace.num_experts, dtype=np.float64)
                union = set()
                last_layer = min(int(layer) + lookahead, trace.num_layers - 1)
                for future_layer in range(int(layer) + 1, last_layer + 1):
                    scores = predictor.predict_scores(
                        replace(ctx, layer_id=future_layer), layer_id=future_layer
                    )
                    scores = np.nan_to_num(scores, nan=-1e30, posinf=1e30, neginf=-1e30)
                    max_scores = np.maximum(max_scores, scores)
                    union.update(predictor.top_k_from_scores(scores, trace.top_k))
                out = np.zeros(trace.num_experts, dtype=np.float64)
                if union:
                    idx = np.fromiter(union, dtype=np.int64, count=len(union))
                    out[idx] = max_scores[idx]
                memo[key] = out
                return out

        caches = [
            ExpertCache(
                cfg.capacity_per_layer,
                policy=effective_policy,
                alpha=cfg.evict_alpha,
                beta=cfg.evict_beta,
                gamma=cfg.evict_gamma,
                lookahead=cfg.eviction_lookahead,
                score_fn=score_fn,
                oracle_next_use=oracle_next_use,
                layer_id=l,
            )
            for l in range(trace.num_layers)
        ]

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
                # Actual uses drive the hybrid age/frequency priors.  The LRU
                # baseline skips this so its recency order is untouched.
                if effective_policy != "lru":
                    for expert in hit_set:
                        cache.note_use(expert, ti)

                # 2. Synchronous misses stall; background prefetches overlap
                # compute and are charged as SSD reads but not stalls.
                for expert in miss_set:
                    cache.put(
                        expert,
                        ctx=pair.ctx,
                        token_id=ti,
                        is_prefetch=False,
                    )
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
                    if cache.put(expert, ctx=pair.ctx, token_id=ti, is_prefetch=True):
                        inserted.append(expert)
                prefetched += len(inserted)
                stats[layer].prefetched += len(inserted)
                stats[layer].ssd_bytes += len(inserted) * cfg.expert_bytes
                token_prefetch_bytes += len(inserted) * cfg.expert_bytes
                if effective_policy == "lru":
                    # Preserve the baseline's pending list exactly.
                    pending[layer] = inserted
                    pending_top1[layer] = target[0] if target else None
                else:
                    # An eviction policy can evict an expert inserted earlier in
                    # the same prefetch burst; pending must reflect what is
                    # actually resident, or precision would count a stale entry.
                    pending[layer] = [e for e in inserted if e in cache]
                    if target and target[0] in cache:
                        pending_top1[layer] = target[0]
                    else:
                        pending_top1[layer] = next((e for e in inserted if e in cache), None)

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
        total_copies = sum(c.copies for c in caches)
        decision_times = [t for c in caches for t in c.decision_times_ms]
        eviction_records = [r for c in caches for r in c.eviction_records]
        # Copies are exactly the misses plus the prefetches that were actually
        # inserted; assert the accounting rather than reporting a drift.
        assert total_copies == total_prefetched + misses, (
            total_copies,
            total_prefetched,
            misses,
        )
        assert len(decision_times) == evictions, (len(decision_times), evictions)

        def _next_use_recall(records, maps, window: int) -> float:
            correct = total = 0
            for rec in records:
                arr = maps[int(rec["layer"])].get(int(rec["expert"]))
                nxt = float("inf")
                if arr:
                    idx = bisect.bisect_right(arr, int(rec["token_id"]))
                    if idx < len(arr):
                        nxt = float(arr[idx])
                total += 1
                if nxt == float("inf") or nxt > int(rec["token_id"]) + int(window):
                    correct += 1
            return correct / total if total else 0.0

        next_recall = _next_use_recall(eviction_records, next_use_maps, cfg.eviction_lookahead)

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
            expert_copies=total_copies,
            eviction_decisions=evictions,
            eviction_decision_ms_median=_percentile(decision_times, 0.50),
            eviction_decision_ms_p99=_percentile(decision_times, 0.99),
            next_use_recall=next_recall,
            eviction_policy=cfg.eviction_policy,
            effective_eviction_policy=effective_policy,
            eviction_lookahead=cfg.eviction_lookahead,
            evict_alpha=cfg.evict_alpha,
            evict_beta=cfg.evict_beta,
            evict_gamma=cfg.evict_gamma,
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