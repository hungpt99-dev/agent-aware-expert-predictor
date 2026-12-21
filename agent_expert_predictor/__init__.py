"""Agent-context expert prediction for streaming MoE inference.

Public surface::

    from agent_expert_predictor import AgentContext, build_predictor

The package is CPU-only and dependency-light (numpy).  Predictors run next to
the model, not on it: the budget is <= 5 ms per ``predict()`` call.
"""

from .context import (  # noqa: F401
    AgentContext,
    Trace,
    TracePair,
    load_trace,
    make_prompt_hash,
)
from .features import FeatureConfig, encode, feature_dim  # noqa: F401
from .predictor import (  # noqa: F401
    ADEPTLikePredictor,
    ADEPTMLPPredictor,
    AgentAwarePredictor,
    AgentLRPredictor,
    BasePredictor,
    FrequencyPredictor,
    LastExpertPredictor,
    OraclePredictor,
    PromptOnlyPredictor,
    build_predictor,
)

__version__ = "0.1.0"

__all__ = [
    "AgentContext",
    "Trace",
    "TracePair",
    "load_trace",
    "make_prompt_hash",
    "FeatureConfig",
    "encode",
    "feature_dim",
    "BasePredictor",
    "FrequencyPredictor",
    "LastExpertPredictor",
    "ADEPTLikePredictor",
    "ADEPTMLPPredictor",
    "AgentAwarePredictor",
    "AgentLRPredictor",
    "PromptOnlyPredictor",
    "OraclePredictor",
    "build_predictor",
    "__version__",
]