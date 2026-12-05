"""Abstract interface for plug-and-play market-making agents."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.core.types import AgentSnapshot, BookSnapshot, QuoteDecision


class BaseMarketMaker(ABC):
    """Unified contract for all competing market-making strategies."""

    def __init__(self, agent_id: str, display_name: str | None = None) -> None:
        self.agent_id = agent_id
        self.display_name = display_name or agent_id

    @abstractmethod
    def reset(self) -> None:
        """Reset all internal online estimators and state prior to a new episode."""

    @abstractmethod
    def on_step(self, book: BookSnapshot, state: AgentSnapshot) -> QuoteDecision:
        """Observe current L2 book + own fills and emit a quoting decision."""

