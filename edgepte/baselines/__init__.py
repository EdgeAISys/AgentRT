"""Strong agent-side baselines used to answer the "compare with more optimized
approaches" review concern.

These are deliberately *not* part of the AgentRT control plane. Each one models
a practice a careful engineer already applies on top of a stock agent framework
(few-shot tool prompting, retry-with-hint on an empty observation, unconditional
observation compaction, small-model tool routing). Keeping them in a separate
package makes the ablation boundary auditable: AgentRT's claims must hold
against these, not only against unguarded tool exposure.
"""

from edgepte.baselines.observation import (
    ObservationBaselineConfig,
    apply_observation_baselines,
    compact_observation,
    is_empty_observation,
    retry_hint_for,
)
from edgepte.baselines.router import RouterConfig, RouterDecision, decide_route

__all__ = [
    "ObservationBaselineConfig",
    "RouterConfig",
    "RouterDecision",
    "apply_observation_baselines",
    "compact_observation",
    "decide_route",
    "is_empty_observation",
    "retry_hint_for",
]
