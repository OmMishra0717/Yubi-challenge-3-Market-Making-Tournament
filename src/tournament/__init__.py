"""Head-to-head tournament arena and quantitative risk/return metrics."""

from src.tournament.arena import (
    ScenarioResult,
    StepFrame,
    TournamentArena,
    run_full_benchmark_suite,
)
from src.tournament.external_adapter import (
    DynamicBotRegistry,
    ExternalTournamentClient,
)
from src.tournament.metrics import AgentMetrics, AgentTracker

__all__ = [
    "AgentMetrics",
    "AgentTracker",
    "DynamicBotRegistry",
    "ExternalTournamentClient",
    "ScenarioResult",
    "StepFrame",
    "TournamentArena",
    "run_full_benchmark_suite",
]

