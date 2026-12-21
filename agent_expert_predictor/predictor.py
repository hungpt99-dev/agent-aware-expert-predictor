"""Predictors.

All predictors share :class:`BasePredictor`, which owns the online state that
the benchmark replay drives: per-layer expert counts (used by the frequency
baseline, the last-expert padding, and the optional log-count prior), and a
per-layer ``delta_t`` counter (tokens since the previous decision at that
layer -- the ADEPT locality signal).

Two parametric models are implemented in numpy, both trained online with
Adam on a softmax cross-entropy over the experts the router actually selected:

* :class:`_LinearSoftmax` -- multinomial logistic regression.  Used by
  :class:`ADEPTLikePredictor` (the reimplementation of ADEPT's locality
  predictor).
* :class:`_MLPSoftmax` -- 64-unit ReLU MLP (input -> 64 -> num_experts).
  Used by :class:`AgentAwarePredictor`.

Both receive the same additive log-count prior at inference time
(``log(counts + 0.1)``), so the ablation between them isolates *features*,
not the prior.  Set ``use_prior=False`` for the prior-free ablation.

The oracle is a look-ahead upper bound (it is handed the ground truth before
predicting); it is never deployable and is only used to measure the ceiling.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .context import AgentContext
from .features import FeatureConfig, encode, feature_dim


# ---------------------------------------------------------------------------
# Optimiser (minimal Adam, float32, no dependencies)
# ---------------------------------------------------------------------------
class _Adam:
    def __init__(self, shape: Tuple[int, ...], lr: float, betas=(0.9, 0.999), eps: float = 1e-8):
        self.lr = float(lr)
        self.b1, self.b2, self.eps = float(betas[0]), float(betas[1]), float(eps)
        self.m = np.zeros(shape, dtype=np.float32)
        self.v = np.zeros(shape, dtype=np.float32)
        self.t = 0

    def step(self, param: np.ndarray, grad: np.ndarray) -> None:
        self.t += 1
        self.m = self.b1 * self.m + (1.0 - self.b1) * grad
        self.v = self.b2 * self.v + (1.0 - self.b2) * (grad * grad)
        m_hat = self.m / (1.0 - self.b1 ** self.t)
        v_hat = self.v / (1.0 - self.b2 ** self.t)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class _LinearSoftmax:
    """Multinomial logistic regression: logits = x @ W.T + b."""

    def __init__(self, n_features: int, num_experts: int, lr: float = 0.05, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, 1e-2, size=(num_experts, n_features)).astype(np.float32)
        self.b = np.zeros(num_experts, dtype=np.float32)
        self.opt_w = _Adam(self.W.shape, lr)
        self.opt_b = _Adam((num_experts,), lr * 3.0)

    def logits(self, x: np.ndarray, extra: Optional[np.ndarray] = None) -> np.ndarray:
        z = x @ self.W.T + self.b
        if extra is not None:
            z = z + extra
        return z

    def update(self, x: np.ndarray, targets: Sequence[int]) -> None:
        z = self.logits(x)
        z = z - z.max()
        p = np.exp(z)
        p /= p.sum()
        y = np.zeros_like(p)
        y[list(targets)] = 1.0 / len(targets)
        g = p - y
        self.opt_w.step(self.W, np.outer(g, x))
        self.opt_b.step(self.b, g)

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {
            "W": self.W,
            "b": self.b,
            "opt_w_m": self.opt_w.m,
            "opt_w_v": self.opt_w.v,
            "opt_w_t": np.array(float(self.opt_w.t)),
            "opt_b_m": self.opt_b.m,
            "opt_b_v": self.opt_b.v,
            "opt_b_t": np.array(float(self.opt_b.t)),
        }

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        self.W = np.asarray(state["W"], dtype=np.float32)
        self.b = np.asarray(state["b"], dtype=np.float32)
        self.opt_w.m = np.asarray(state["opt_w_m"], dtype=np.float32)
        self.opt_w.v = np.asarray(state["opt_w_v"], dtype=np.float32)
        self.opt_w.t = int(state["opt_w_t"])
        self.opt_b.m = np.asarray(state["opt_b_m"], dtype=np.float32)
        self.opt_b.v = np.asarray(state["opt_b_v"], dtype=np.float32)
        self.opt_b.t = int(state["opt_b_t"])


class _MLPSoftmax:
    """input -> 64 (ReLU) -> num_experts, trained online with Adam.

    A linear skip connection is added so the model starts at the logistic
    regression solution and learns a nonlinear residual.  This matters online:
    a from-scratch MLP is much slower to converge per layer than a linear model
    on one-hot features, and the skip keeps the early (cold-start) predictions
    sane while the residual learns interactions (e.g. tool x layer).
    """

    def __init__(
        self,
        n_features: int,
        num_experts: int,
        hidden: int = 64,
        lr: float = 0.02,
        seed: int = 0,
        skip_linear: bool = True,
    ):
        rng = np.random.default_rng(seed)
        self.hidden = hidden
        self.skip_linear = skip_linear
        if skip_linear:
            self.Wl = rng.normal(0.0, 1e-2, size=(num_experts, n_features)).astype(np.float32)
            self.bl = np.zeros(num_experts, dtype=np.float32)
            self.opt_wl = _Adam(self.Wl.shape, lr)
            self.opt_bl = _Adam((num_experts,), lr * 3.0)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / n_features), size=(n_features, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, num_experts)).astype(np.float32)
        self.b2 = np.zeros(num_experts, dtype=np.float32)
        self.opt_w1 = _Adam(self.W1.shape, lr)
        self.opt_b1 = _Adam((hidden,), lr * 3.0)
        self.opt_w2 = _Adam(self.W2.shape, lr)
        self.opt_b2 = _Adam((num_experts,), lr * 3.0)

    def _forward(self, x: np.ndarray):
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(z1, 0.0)
        mlp_logits = a1 @ self.W2 + self.b2
        if self.skip_linear:
            mlp_logits = mlp_logits + (x @ self.Wl.T + self.bl)
        return z1, a1, mlp_logits

    def logits(self, x: np.ndarray, extra: Optional[np.ndarray] = None) -> np.ndarray:
        logits = self._forward(x)[2]
        if extra is not None:
            logits = logits + extra
        return logits

    def update(self, x: np.ndarray, targets: Sequence[int]) -> None:
        z1, a1, logits = self._forward(x)
        z = logits - logits.max()
        p = np.exp(z)
        p /= p.sum()
        y = np.zeros_like(p)
        y[list(targets)] = 1.0 / len(targets)
        g = p - y

        grad_w2 = np.outer(a1, g)
        grad_b2 = g
        grad_a1 = g @ self.W2.T
        grad_z1 = grad_a1 * (z1 > 0.0)
        grad_w1 = np.outer(x, grad_z1)
        grad_b1 = grad_z1

        self.opt_w2.step(self.W2, grad_w2)
        self.opt_b2.step(self.b2, grad_b2)
        self.opt_w1.step(self.W1, grad_w1)
        self.opt_b1.step(self.b1, grad_b1)
        if self.skip_linear:
            self.opt_wl.step(self.Wl, np.outer(g, x))
            self.opt_bl.step(self.bl, g)

    def state_dict(self) -> Dict[str, np.ndarray]:
        state = {
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
            "opt_w1_m": self.opt_w1.m,
            "opt_w1_v": self.opt_w1.v,
            "opt_w1_t": np.array(float(self.opt_w1.t)),
            "opt_b1_m": self.opt_b1.m,
            "opt_b1_v": self.opt_b1.v,
            "opt_b1_t": np.array(float(self.opt_b1.t)),
            "opt_w2_m": self.opt_w2.m,
            "opt_w2_v": self.opt_w2.v,
            "opt_w2_t": np.array(float(self.opt_w2.t)),
            "opt_b2_m": self.opt_b2.m,
            "opt_b2_v": self.opt_b2.v,
            "opt_b2_t": np.array(float(self.opt_b2.t)),
        }
        if self.skip_linear:
            state.update(
                {
                    "Wl": self.Wl,
                    "bl": self.bl,
                    "opt_wl_m": self.opt_wl.m,
                    "opt_wl_v": self.opt_wl.v,
                    "opt_wl_t": np.array(float(self.opt_wl.t)),
                    "opt_bl_m": self.opt_bl.m,
                    "opt_bl_v": self.opt_bl.v,
                    "opt_bl_t": np.array(float(self.opt_bl.t)),
                }
            )
        return state

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        self.W1 = np.asarray(state["W1"], dtype=np.float32)
        self.b1 = np.asarray(state["b1"], dtype=np.float32)
        self.W2 = np.asarray(state["W2"], dtype=np.float32)
        self.b2 = np.asarray(state["b2"], dtype=np.float32)
        for opt, prefix in (
            (self.opt_w1, "opt_w1"),
            (self.opt_b1, "opt_b1"),
            (self.opt_w2, "opt_w2"),
            (self.opt_b2, "opt_b2"),
        ):
            opt.m = np.asarray(state[f"{prefix}_m"], dtype=np.float32)
            opt.v = np.asarray(state[f"{prefix}_v"], dtype=np.float32)
            opt.t = int(state[f"{prefix}_t"])
        if self.skip_linear:
            self.Wl = np.asarray(state["Wl"], dtype=np.float32)
            self.bl = np.asarray(state["bl"], dtype=np.float32)
            for opt, prefix in ((self.opt_wl, "opt_wl"), (self.opt_bl, "opt_bl")):
                opt.m = np.asarray(state[f"{prefix}_m"], dtype=np.float32)
                opt.v = np.asarray(state[f"{prefix}_v"], dtype=np.float32)
                opt.t = int(state[f"{prefix}_t"])


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------
class BasePredictor(ABC):
    """Common interface and shared online state.

    Subclasses implement :meth:`_scores`, which maps a feature vector plus the
    per-layer log-count prior to a length-``num_experts`` score vector.
    """

    name: str = "base"
    uses_oracle: bool = False
    feature_kind: str = "adept"

    def __init__(
        self,
        cfg: FeatureConfig,
        seed: int = 0,
        use_prior: bool = True,
        hidden: int = 64,
        lr: float = 0.02,
    ):
        self.cfg = cfg
        self.seed = seed
        self.use_prior = use_prior
        self.hidden = hidden
        self.lr = lr
        self._counts = np.zeros((cfg.num_layers, cfg.num_experts), dtype=np.float64)
        self._pos = np.zeros(cfg.num_layers, dtype=np.int64)
        self._prev_pos = np.full(cfg.num_layers, -1, dtype=np.int64)
        self._last_delta = np.ones(cfg.num_layers, dtype=np.float64)
        self._pending_x: List[Optional[np.ndarray]] = [None] * cfg.num_layers
        self._model = self._build_model(seed)

    # -- to be implemented by subclasses -----------------------------------
    def _build_model(self, seed: int):
        raise NotImplementedError

    def _scores(self, x: np.ndarray, layer_id: int) -> np.ndarray:
        """Raw length-``num_experts`` scores for one feature vector.

        Overridden by parametric predictors; baseline predictors that implement
        ``predict`` directly (frequency, last-expert, oracle) need not.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement _scores() or predict()")

    # -- shared helpers ----------------------------------------------------
    def _tick(self, layer_id: int) -> int:
        """Advance the per-layer delta_t counter and return the new delta."""
        self._pos[layer_id] += 1
        if self._prev_pos[layer_id] < 0:
            delta = 1
        else:
            delta = int(self._pos[layer_id] - self._prev_pos[layer_id])
        self._prev_pos[layer_id] = self._pos[layer_id]
        self._last_delta[layer_id] = delta
        return delta

    def reset(self) -> None:
        """Reset online state (ticks/pending features), keeping learned weights."""
        self._pos[:] = 0
        self._prev_pos[:] = -1
        self._last_delta[:] = 1
        for i in range(self.cfg.num_layers):
            self._pending_x[i] = None

    def _prior(self, layer_id: int) -> np.ndarray:
        return np.log(self._counts[layer_id] + 0.1)

    def _record(self, ctx: AgentContext, actual_experts: Sequence[int]) -> None:
        if actual_experts:
            self._counts[ctx.layer_id, list(actual_experts)] += 1.0

    def _top_k(self, scores: np.ndarray, top_k: int) -> List[int]:
        """Deterministic top-K: by score desc, ties broken by expert id asc."""
        if top_k <= 0:
            return []
        if scores.size != self.cfg.num_experts:
            raise ValueError(f"expected {self.cfg.num_experts} scores, got {scores.size}")
        if not np.all(np.isfinite(scores)):
            scores = np.nan_to_num(scores, nan=-1e30, posinf=1e30, neginf=-1e30)
        order = np.lexsort((np.arange(scores.size, dtype=np.int64), -scores))
        return [int(i) for i in order[:top_k]]

    def top_k_from_scores(self, scores: np.ndarray, top_k: int) -> List[int]:
        """Public, side-effect-free top-K helper (used by eviction scoring)."""
        return self._top_k(np.asarray(scores, dtype=np.float64), top_k)

    def predict_scores(self, ctx: AgentContext, layer_id: Optional[int] = None) -> np.ndarray:
        """Return a length-``num_experts`` next-use score vector for ``ctx``.

        This is the eviction-facing inference API. It is deliberately
        side-effect-free: it does not tick the per-layer delta counter, does
        not update the model, and does not consume the pending feature. The
        caller (the cache) may call it repeatedly, including once per future
        layer in the lookahead window, without changing the predictor's
        online state or the prefetch prediction.

        ``layer_id`` overrides the context layer for lookahead: the agent
        fields (prompt/tool/state/token history/prev experts) stay at the
        current values while the layer-specific prior/features use ``layer_id``.
        The delta is the one the next ``predict()`` would use (last delta + 1,
        or 1 if the layer has not ticked yet), so the scores match the next
        prefetch prediction without mutating state.

        The Oracle predictor returns a one-hot of its next actual experts; it
        is explicitly not deployable. All other predictors use only current
        context and past observations.
        """
        layer = ctx.layer_id if layer_id is None else int(layer_id)
        if not 0 <= layer < self.cfg.num_layers:
            raise ValueError(f"layer_id {layer} outside [0,{self.cfg.num_layers})")
        if self._prev_pos[layer] < 0:
            delta = 1.0
        else:
            delta = float(self._last_delta[layer] + 1.0)
        ctx_layer = replace(ctx, layer_id=layer)
        x = encode(self.feature_kind, ctx_layer, delta, self.cfg)
        scores = np.asarray(self._scores(x, layer), dtype=np.float64)
        if scores.size != self.cfg.num_experts:
            raise ValueError(
                f"{type(self).__name__}._scores returned {scores.size} values, "
                f"expected {self.cfg.num_experts}"
            )
        return scores

    # -- public interface ---------------------------------------------------
    def predict(self, ctx: AgentContext, top_k: int = 6) -> List[int]:
        if not 0 <= ctx.layer_id < self.cfg.num_layers:
            raise ValueError(f"layer_id {ctx.layer_id} outside [0,{self.cfg.num_layers})")
        delta = self._tick(ctx.layer_id)
        x = encode(self.feature_kind, ctx, delta, self.cfg)
        self._pending_x[ctx.layer_id] = x
        scores = self._scores(x, ctx.layer_id)
        return self._top_k(scores, top_k)

    def update(self, ctx: AgentContext, actual_experts: List[int]) -> None:
        if not 0 <= ctx.layer_id < self.cfg.num_layers:
            raise ValueError(f"layer_id {ctx.layer_id} outside [0,{self.cfg.num_layers})")
        x = self._pending_x[ctx.layer_id]
        if x is None:  # update without a preceding predict: train on a fresh vector
            x = encode(self.feature_kind, ctx, 1, self.cfg)
        self._model.update(x, actual_experts)
        self._record(ctx, actual_experts)

    # -- persistence ---------------------------------------------------------
    def state_dict(self) -> Dict[str, np.ndarray]:
        raise NotImplementedError

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        raise NotImplementedError

    def save(self, path: str) -> None:
        import json

        state = self.state_dict()
        payload = {k: np.asarray(v) for k, v in state.items()}
        payload["__meta__"] = np.array(
            json.dumps(
                {
                    "name": self.name,
                    "seed": self.seed,
                    "use_prior": self.use_prior,
                    "hidden": getattr(self, "hidden", None),
                    "lr": self.lr,
                    "num_layers": self.cfg.num_layers,
                    "num_experts": self.cfg.num_experts,
                    "top_k": self.cfg.top_k,
                    "prompt_buckets": self.cfg.prompt_buckets,
                    "tools": list(self.cfg.tools),
                }
            )
        )
        np.savez(path, **payload)

    def load(self, path: str) -> None:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["__meta__"]))
            state = {k: data[k] for k in data.files if k != "__meta__"}
        if meta["name"] != self.name:
            raise ValueError(f"checkpoint is for {meta['name']!r}, not {self.name!r}")
        if (meta["num_layers"], meta["num_experts"]) != (self.cfg.num_layers, self.cfg.num_experts):
            raise ValueError("checkpoint geometry does not match the predictor config")
        self.load_state_dict(state)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
class FrequencyPredictor(BasePredictor):
    """Most frequent experts per layer so far (weak baseline)."""

    name = "frequency"
    feature_kind = "adept"

    def _build_model(self, seed: int):  # no parametric model
        return None

    def _scores(self, x: np.ndarray, layer_id: int) -> np.ndarray:
        return self._counts[layer_id]

    def predict(self, ctx: AgentContext, top_k: int = 6) -> List[int]:
        self._tick(ctx.layer_id)
        if self._counts[ctx.layer_id].sum() == 0:
            # Nothing observed yet: deterministic cold start.
            return list(range(min(top_k, self.cfg.num_experts)))
        return self._top_k(self._counts[ctx.layer_id], top_k)

    def predict_scores(self, ctx: AgentContext, layer_id: Optional[int] = None) -> np.ndarray:
        layer = ctx.layer_id if layer_id is None else int(layer_id)
        if not 0 <= layer < self.cfg.num_layers:
            raise ValueError(f"layer_id {layer} outside [0,{self.cfg.num_layers})")
        # Raw per-layer counts; no side effects (unlike predict()).
        return self._counts[layer].copy()

    def update(self, ctx: AgentContext, actual_experts: List[int]) -> None:
        self._record(ctx, actual_experts)

    def state_dict(self):
        return {"counts": self._counts}

    def load_state_dict(self, state):
        self._counts = np.asarray(state["counts"], dtype=np.float64)


class LastExpertPredictor(BasePredictor):
    """Return the previous token's experts at this layer (strong temporal baseline)."""

    name = "last_expert"
    feature_kind = "adept"

    def _build_model(self, seed: int):
        return None

    def predict(self, ctx: AgentContext, top_k: int = 6) -> List[int]:
        self._tick(ctx.layer_id)
        out: List[int] = []
        for expert in ctx.prev_experts:
            expert = int(expert)
            if 0 <= expert < self.cfg.num_experts and expert not in out:
                out.append(expert)
            if len(out) == top_k:
                break
        if len(out) < top_k:
            for expert in self._top_k(self._counts[ctx.layer_id], top_k):
                if expert not in out:
                    out.append(expert)
                if len(out) == top_k:
                    break
        for expert in range(self.cfg.num_experts):
            if len(out) == top_k:
                break
            if expert not in out:
                out.append(expert)
        return out[:top_k]

    def predict_scores(self, ctx: AgentContext, layer_id: Optional[int] = None) -> np.ndarray:
        layer = ctx.layer_id if layer_id is None else int(layer_id)
        if not 0 <= layer < self.cfg.num_layers:
            raise ValueError(f"layer_id {layer} outside [0,{self.cfg.num_layers})")
        # Previous-token one-hot; no side effects.
        scores = np.zeros(self.cfg.num_experts, dtype=np.float64)
        for expert in ctx.prev_experts:
            if 0 <= int(expert) < self.cfg.num_experts:
                scores[int(expert)] = 1.0
        return scores

    def update(self, ctx: AgentContext, actual_experts: List[int]) -> None:
        self._record(ctx, actual_experts)

    def state_dict(self):
        return {"counts": self._counts}

    def load_state_dict(self, state):
        self._counts = np.asarray(state["counts"], dtype=np.float64)


# ---------------------------------------------------------------------------
# Parametric predictors
# ---------------------------------------------------------------------------
class _ParametricPredictor(BasePredictor):
    """Shared online learner with a pluggable feature view and model."""

    model_kind = "linear"

    def _build_model(self, seed: int):
        n_features = feature_dim(self.feature_kind, self.cfg)
        if self.model_kind == "linear":
            return _LinearSoftmax(n_features, self.cfg.num_experts, lr=0.05, seed=seed)
        if self.model_kind == "mlp":
            return _MLPSoftmax(
                n_features,
                self.cfg.num_experts,
                hidden=self.hidden,
                lr=self.lr,
                seed=seed,
            )
        raise ValueError(f"unknown model_kind {self.model_kind!r}")

    def _scores(self, x: np.ndarray, layer_id: int) -> np.ndarray:
        extra = self._prior(layer_id) if self.use_prior else None
        return self._model.logits(x, extra)

    def state_dict(self) -> Dict[str, np.ndarray]:
        state = {f"model_{k}": v for k, v in self._model.state_dict().items()}
        state["counts"] = self._counts
        state["pos"] = self._pos
        state["prev_pos"] = self._prev_pos
        return state

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        model_keys = [k for k in state if k.startswith("model_")]
        self._model.load_state_dict({k[len("model_"):]: state[k] for k in model_keys})
        self._counts = np.asarray(state["counts"], dtype=np.float64)
        self._pos = np.asarray(state["pos"], dtype=np.int64)
        self._prev_pos = np.asarray(state["prev_pos"], dtype=np.int64)


class ADEPTLikePredictor(_ParametricPredictor):
    """ADEPT-style locality predictor: [layer, delta_t, prev_expert one-hot].

    Reimplements the two-stage locality idea (next-token expert prediction from
    layer id, elapsed time, and the previous token's expert) with a logistic
    regression trained online.  Contains *no* agent/prompt/tool information.
    """

    name = "adept_like"
    feature_kind = "adept"
    model_kind = "linear"


class _FeatureModelPredictor(_ParametricPredictor):
    """Generic (feature view, model) combination used for the 2x2 ablation."""

    def __init__(
        self,
        cfg: FeatureConfig,
        seed: int = 0,
        use_prior: bool = True,
        hidden: int = 64,
        lr: float = 0.02,
        feature_kind: str = "agent",
        model_kind: str = "mlp",
    ):
        self.feature_kind = feature_kind
        self.model_kind = model_kind
        super().__init__(cfg, seed=seed, use_prior=use_prior, hidden=hidden, lr=lr)


class ADEPTMLPPredictor(_FeatureModelPredictor):
    """ADEPT features + MLP (isolates model capacity from feature content)."""

    name = "adept_mlp"

    def __init__(self, cfg: FeatureConfig, **kwargs):
        kwargs.setdefault("feature_kind", "adept")
        kwargs.setdefault("model_kind", "mlp")
        super().__init__(cfg, **kwargs)


class AgentLRPredictor(_FeatureModelPredictor):
    """Agent features + logistic regression (isolates feature content)."""

    name = "agent_lr"

    def __init__(self, cfg: FeatureConfig, **kwargs):
        kwargs.setdefault("feature_kind", "agent")
        kwargs.setdefault("model_kind", "linear")
        super().__init__(cfg, **kwargs)


class AgentAwarePredictor(_ParametricPredictor):
    """The novel predictor: ADEPT features + static prompt + dynamic workflow.

    Adds a stable prompt-hash bucket, a last-tool one-hot (8 tools + unknown)
    and a workflow-state one-hot (explore/patch/test) to the ADEPT vector, and
    trades the linear model for a 64-unit ReLU MLP trained online with Adam.
    """

    name = "agent_aware"
    feature_kind = "agent"
    model_kind = "mlp"


class PromptOnlyPredictor(_ParametricPredictor):
    """Static-signal-only control: prompt bucket + layer, no tool/state/history."""

    name = "prompt_only"
    feature_kind = "prompt"
    model_kind = "linear"


class OraclePredictor(BasePredictor):
    """Look-ahead upper bound: returns the ground-truth experts.

    Not deployable.  The benchmark calls :meth:`set_next_actual` immediately
    before ``predict``; this exists only to measure the hit-rate ceiling.
    """

    name = "oracle"
    uses_oracle = True
    feature_kind = "adept"

    def __init__(self, cfg: FeatureConfig, seed: int = 0, **kwargs):
        super().__init__(cfg, seed=seed, use_prior=False, **kwargs)
        self._next_actual: Optional[List[int]] = None

    def _build_model(self, seed: int):
        return None

    def set_next_actual(self, actual_experts: Sequence[int]) -> None:
        self._next_actual = [int(e) for e in actual_experts]

    def predict(self, ctx: AgentContext, top_k: int = 6) -> List[int]:
        self._tick(ctx.layer_id)
        actual = self._next_actual or []
        out: List[int] = []
        for expert in actual:
            expert = int(expert)
            if 0 <= expert < self.cfg.num_experts and expert not in out:
                out.append(expert)
            if len(out) == top_k:
                break
        for expert in range(self.cfg.num_experts):
            if len(out) == top_k:
                break
            if expert not in out:
                out.append(expert)
        return out[:top_k]

    def predict_scores(self, ctx: AgentContext, layer_id: Optional[int] = None) -> np.ndarray:
        # Oracle: one-hot of the next actual experts (not deployable).
        layer = ctx.layer_id if layer_id is None else int(layer_id)
        if not 0 <= layer < self.cfg.num_layers:
            raise ValueError(f"layer_id {layer} outside [0,{self.cfg.num_layers})")
        scores = np.zeros(self.cfg.num_experts, dtype=np.float64)
        for expert in (self._next_actual or []):
            if 0 <= int(expert) < self.cfg.num_experts:
                scores[int(expert)] = 1.0
        return scores

    def update(self, ctx: AgentContext, actual_experts: List[int]) -> None:
        self._record(ctx, actual_experts)
        self._next_actual = None

    def state_dict(self):
        return {"counts": self._counts}

    def load_state_dict(self, state):
        self._counts = np.asarray(state["counts"], dtype=np.float64)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
PREDICTOR_REGISTRY = {
    "frequency": FrequencyPredictor,
    "last_expert": LastExpertPredictor,
    "adept_like": ADEPTLikePredictor,
    "adept_mlp": ADEPTMLPPredictor,
    "agent_lr": AgentLRPredictor,
    "agent_aware": AgentAwarePredictor,
    "prompt_only": PromptOnlyPredictor,
    "oracle": OraclePredictor,
}


def build_predictor(
    name: str,
    cfg: FeatureConfig,
    seed: int = 0,
    use_prior: bool = True,
    hidden: int = 64,
    lr: float = 0.02,
    **kwargs,
) -> BasePredictor:
    key = name.strip().lower()
    if key not in PREDICTOR_REGISTRY:
        raise ValueError(f"unknown predictor {name!r}; choose from {sorted(PREDICTOR_REGISTRY)}")
    if key == "oracle":
        return OraclePredictor(cfg, seed=seed, **kwargs)
    return PREDICTOR_REGISTRY[key](
        cfg,
        seed=seed,
        use_prior=use_prior,
        hidden=hidden,
        lr=lr,
        **kwargs,
    )