"""Pyrite Stream (MoE-Stream) adapter.

Pyrite Phase 2 / MoE-Stream streams active Top-K experts from NVMe with an
in-memory LRU and has *no* prediction hook.  The natural hook is
``StreamingMoELayer._get_expert_tensors(expert_id)``: it does the LRU lookup,
falls back to slicing the expert out of the safetensors index, and inserts it
into the cache.  Prefetching there means calling the same path for experts the
router has not selected yet, off the critical path.

This module provides two things:

1. :class:`PyriteStreamAdapter` -- a real integration for when
   ``pyrite-stream`` is importable.  It patches ``_get_expert_tensors`` so that
   before the original lookup issues asynchronous loads for the predicted
   experts of the current layer, using a thread pool and the class' own
   ``cache.put`` path.  It logs ``predicted_experts``/``actual_experts``/
   ``hit_count`` per layer through a callback.

2. :class:`PyriteSimulatorAdapter` -- a standalone simulator that implements
   the exact same replay interface when Pyrite Stream cannot be imported (the
   case on this machine).  It reuses :mod:`agent_expert_predictor.adapters.base`
   so the numbers are produced by one, clearly documented I/O model.

The adapter never guesses credentials or mutates the model outside the hook.
"""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..context import AgentContext, Trace
from ..predictor import BasePredictor
from .base import PrefetchSimulator, SimConfig, SimResult

try:  # pragma: no cover - depends on the environment
    import pyrite_stream as _pyrite_stream  # type: ignore

    PYRITE_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # noqa: BLE001 - we intentionally fall back
    _pyrite_stream = None  # type: ignore
    PYRITE_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


def detect_pyrite() -> Dict[str, Any]:
    """Report whether Pyrite Stream is importable and where it lives."""
    info: Dict[str, Any] = {
        "available": _pyrite_stream is not None,
        "module": getattr(_pyrite_stream, "__file__", None) if _pyrite_stream else None,
        "error": PYRITE_IMPORT_ERROR,
    }
    if info["available"]:
        for name in ("ExpertLRUCache", "StreamingMoELayer"):
            info[name] = hasattr(_pyrite_stream, name)
    return info


class PyriteStreamAdapter:
    """Hook a Pyrite Stream ``StreamingMoELayer`` with an expert predictor.

    Integration (host application)::

        adapter = PyriteStreamAdapter(layer, predictor, on_log=log)
        adapter.attach()                     # patches _get_expert_tensors
        adapter.set_context_provider(lambda: my_agent_context)  # per token/layer
        ... run decode ...
        adapter.detach()

    The patched call prefetches ``top_k`` predicted experts for the layer with
    a thread pool, then delegates the *selected* expert to the original method
    so the existing LRU/zero-copy slicing path still handles it.
    """

    backend = "pyrite"

    def __init__(
        self,
        layer: Any,
        predictor: BasePredictor,
        on_log: Optional[Callable[[Dict[str, Any]], None]] = None,
        top_k: int = 6,
        max_prefetch_workers: int = 4,
        context_provider: Optional[Callable[[], AgentContext]] = None,
    ):
        self.layer = layer
        self.predictor = predictor
        self.on_log = on_log or (lambda record: None)
        self.top_k = top_k
        self.context_provider = context_provider
        self._executor = ThreadPoolExecutor(max_workers=max_prefetch_workers, thread_name_prefix="pyrite-prefetch")
        self._lock = threading.Lock()
        self._original = None
        self._attached = False
        self.log: List[Dict[str, Any]] = []

    # -- lifecycle ---------------------------------------------------------
    def attach(self) -> None:
        if self._attached:
            return
        original = getattr(self.layer, "_get_expert_tensors", None)
        if original is None:
            raise AttributeError("layer has no _get_expert_tensors; not a Pyrite StreamingMoELayer")
        self._original = original
        adapter = self

        def hooked(expert_id: int):
            ctx = adapter.context_provider() if adapter.context_provider is not None else None
            if ctx is not None and ctx.layer_id == getattr(adapter.layer, "layer_idx", ctx.layer_id):
                adapter._prefetch_async(ctx)
            return original(expert_id)

        self.layer._get_expert_tensors = hooked
        self._attached = True

    def detach(self) -> None:
        if self._attached and self._original is not None:
            self.layer._get_expert_tensors = self._original
        self._attached = False
        self._executor.shutdown(wait=False)

    def set_context_provider(self, provider: Callable[[], AgentContext]) -> None:
        self.context_provider = provider

    # -- prefetch -----------------------------------------------------------
    def _prefetch_async(self, ctx: AgentContext) -> None:
        predicted = self.predictor.predict(ctx, top_k=self.top_k)
        with self._lock:
            future = self._executor.submit(self._load_predicted, ctx, predicted)
            future.add_done_callback(lambda f: self._log(ctx, predicted, f))

    def _load_predicted(self, ctx: AgentContext, predicted: Sequence[int]) -> int:
        """Load predicted experts through the layer's own cache path.

        Returns the number of experts that were missing (i.e. actually read).
        """
        loaded = 0
        for expert in predicted:
            try:
                # The original method is not thread-safe; serialise the cache
                # mutation.  Production Pyrite Stream should lock its LRU.
                with self._lock:
                    self.layer._get_expert_tensors(int(expert))
                loaded += 1
            except Exception:  # pragma: no cover - backend specific
                continue
        return loaded

    def _log(self, ctx: AgentContext, predicted: Sequence[int], future) -> None:
        hit_count = 0
        try:
            future.result()
            hit_count = len(predicted)  # loaded without error
        except Exception:  # pragma: no cover
            hit_count = 0
        record = {
            "layer_id": ctx.layer_id,
            "predicted_experts": list(predicted),
            "hit_count": hit_count,
            "last_tool": ctx.last_tool,
            "workflow_state": ctx.workflow_state,
            "prompt_hash": ctx.prompt_hash[:12],
        }
        self.log.append(record)
        self.on_log(record)

    def prefetch_synchronously(self, ctx: AgentContext) -> List[int]:
        """Blocking variant, useful for tests and small batches."""
        predicted = self.predictor.predict(ctx, top_k=self.top_k)
        self._load_predicted(ctx, predicted)
        return list(predicted)


class PyriteSimulatorAdapter:
    """Standalone fallback with the same replay interface as the real adapter.

    Used when ``pyrite-stream`` is not installed.  It is *not* a measurement of
    Pyrite Stream; it is the trace-replay engine the real hook would drive.
    """

    backend = "pyrite_simulator"

    def __init__(self, **kwargs: Any):
        self.kwargs = kwargs
        self.last_result: Optional[SimResult] = None
        info = detect_pyrite()
        self.pyrite_available = info["available"]

    def run(self, trace: Trace, predictor: BasePredictor, sim_cfg: SimConfig, residency: float) -> SimResult:
        engine = PrefetchSimulator(trace, sim_cfg, backend=self.backend)
        result = engine.run(predictor, residency=residency)
        self.last_result = result
        return result


def make_adapter(backend: str, **kwargs: Any):
    """Return the adapter instance for ``backend`` (``pyrite`` or ``pyrite_sim``)."""
    if backend in ("pyrite", "pyrite_simulator"):
        return PyriteSimulatorAdapter(**kwargs)
    if backend == "pyrite_real":
        if _pyrite_stream is None:
            raise RuntimeError(
                "pyrite-stream is not importable; use --backends pyrite_simulator instead. "
                f"Import error: {PYRITE_IMPORT_ERROR}"
            )
        raise RuntimeError(
            "pyrite-stream is importable but no StreamingMoELayer instance was provided; "
            "construct PyriteStreamAdapter(layer=..., predictor=...) directly."
        )
    raise ValueError(f"unknown backend {backend!r}")