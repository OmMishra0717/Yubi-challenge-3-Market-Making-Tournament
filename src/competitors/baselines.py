"""Baseline and rival market-making algorithms for head-to-head tournaments."""

from __future__ import annotations

import math

from src.agent.base import BaseMarketMaker
from src.agent.risk_guard import RiskConfig, RiskGuard
from src.core.math_utils import EWMATracker, clamp
from src.core.types import AgentSnapshot, BookSnapshot, QuoteDecision


class NaiveSymmetricMM(BaseMarketMaker):
    """Fixed-spread symmetric quoter around mid-price with hard inventory cap."""

    def __init__(
        self,
        agent_id: str = "naive_sym",
        display_name: str = "Naive Symmetric MM",
        half_spread_ticks: int = 2,
        qty: int = 5,
        max_inventory: int = 35,
    ) -> None:
        super().__init__(agent_id, display_name)
        self.half_spread_ticks = half_spread_ticks
        self.qty = qty
        self.guard = RiskGuard(RiskConfig(max_inventory=max_inventory, max_drawdown_dollars=10_000.0))

    def reset(self) -> None:
        self.guard.reset()

    def on_step(self, book: BookSnapshot, state: AgentSnapshot) -> QuoteDecision:
        mid = book.mid_ticks
        if mid is None:
            return self.guard.sanitize(None, 0, None, 0, state.inventory, book, False, "NO_MID")
        bid = int(round(mid - self.half_spread_ticks))
        ask = int(round(mid + self.half_spread_ticks))
        return self.guard.sanitize(bid, self.qty, ask, self.qty, state.inventory, book, False)


class InventorySkewMM(BaseMarketMaker):
    """Linear inventory-skewed market maker with fixed base spread."""

    def __init__(
        self,
        agent_id: str = "inv_skew",
        display_name: str = "Inventory Skew MM",
        half_spread_ticks: float = 2.0,
        skew_per_unit: float = 0.08,
        qty: int = 5,
        max_inventory: int = 35,
    ) -> None:
        super().__init__(agent_id, display_name)
        self.half_spread_ticks = half_spread_ticks
        self.skew_per_unit = skew_per_unit
        self.qty = qty
        self.guard = RiskGuard(RiskConfig(max_inventory=max_inventory, max_drawdown_dollars=10_000.0))

    def reset(self) -> None:
        self.guard.reset()

    def on_step(self, book: BookSnapshot, state: AgentSnapshot) -> QuoteDecision:
        mid = book.mid_ticks
        if mid is None:
            return self.guard.sanitize(None, 0, None, 0, state.inventory, book, False, "NO_MID")
        res = mid - state.inventory * self.skew_per_unit
        bid = int(math.floor(res - self.half_spread_ticks))
        ask = int(math.ceil(res + self.half_spread_ticks))
        return self.guard.sanitize(bid, self.qty, ask, self.qty, state.inventory, book, False)


class VanillaAvellanedaStoikovMM(BaseMarketMaker):
    """Classical Avellaneda-Stoikov quoter without toxicity, spoof, or markout defense."""

    def __init__(
        self,
        agent_id: str = "vanilla_as",
        display_name: str = "Vanilla Avellaneda-Stoikov",
        gamma: float = 0.08,
        kappa: float = 1.4,
        qty: int = 5,
        max_inventory: int = 35,
    ) -> None:
        super().__init__(agent_id, display_name)
        self.gamma = gamma
        self.kappa = kappa
        self.qty = qty
        self.guard = RiskGuard(RiskConfig(max_inventory=max_inventory, max_drawdown_dollars=10_000.0))
        self._var_ewma = EWMATracker(alpha=0.10, initial_var=1.5)
        self._prev_mid: float | None = None

    def reset(self) -> None:
        self.guard.reset()
        self._var_ewma = EWMATracker(alpha=0.10, initial_var=1.5)
        self._prev_mid = None

    def on_step(self, book: BookSnapshot, state: AgentSnapshot) -> QuoteDecision:
        mid = book.mid_ticks
        if mid is None:
            return self.guard.sanitize(None, 0, None, 0, state.inventory, book, False, "NO_MID")

        if self._prev_mid is not None:
            ret = mid - self._prev_mid
            self._var_ewma.update(ret * ret)
        self._prev_mid = mid

        sigma2 = clamp(self._var_ewma.mean, 0.25, 45.0)
        res = mid - state.inventory * self.gamma * sigma2
        half = 0.5 * self.gamma * sigma2 + (1.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa)
        half = clamp(half, 1.0, 10.0)

        bid = int(math.floor(res - half))
        ask = int(math.ceil(res + half))
        return self.guard.sanitize(bid, self.qty, ask, self.qty, state.inventory, book, False)


class AggressiveUndercutterMM(BaseMarketMaker):
    """Tight-spread maker-rebate chaser that undercuts inside touch."""

    def __init__(
        self,
        agent_id: str = "undercutter",
        display_name: str = "Aggressive Undercutter",
        qty: int = 6,
        max_inventory: int = 35,
    ) -> None:
        super().__init__(agent_id, display_name)
        self.qty = qty
        self.guard = RiskGuard(RiskConfig(max_inventory=max_inventory, max_drawdown_dollars=10_000.0))

    def reset(self) -> None:
        self.guard.reset()

    def on_step(self, book: BookSnapshot, state: AgentSnapshot) -> QuoteDecision:
        bb = book.best_bid_ticks
        ba = book.best_ask_ticks
        if bb is None or ba is None:
            return self.guard.sanitize(None, 0, None, 0, state.inventory, book, False, "NO_BBO")

        spread = ba - bb
        if spread >= 3:
            bid = bb + 1
            ask = ba - 1
        else:
            mid = 0.5 * (bb + ba)
            skew = state.inventory * 0.04
            bid = int(math.floor(mid - skew - 1.0))
            ask = int(math.ceil(mid - skew + 1.0))
        return self.guard.sanitize(bid, self.qty, ask, self.qty, state.inventory, book, False)


class OBIMomentumMM(BaseMarketMaker):
    """Order-book imbalance follower (strong in normal flow, vulnerable to spoofing)."""

    def __init__(
        self,
        agent_id: str = "obi_momentum",
        display_name: str = "OBI Momentum MM",
        qty: int = 5,
        max_inventory: int = 35,
    ) -> None:
        super().__init__(agent_id, display_name)
        self.qty = qty
        self.guard = RiskGuard(RiskConfig(max_inventory=max_inventory, max_drawdown_dollars=10_000.0))

    def reset(self) -> None:
        self.guard.reset()

    def on_step(self, book: BookSnapshot, state: AgentSnapshot) -> QuoteDecision:
        mid = book.mid_ticks
        if mid is None:
            return self.guard.sanitize(None, 0, None, 0, state.inventory, book, False, "NO_MID")

        bid_vol = sum(l.qty for l in book.bids[:3])
        ask_vol = sum(l.qty for l in book.asks[:3])
        tot = bid_vol + ask_vol
        imbal = (bid_vol - ask_vol) / tot if tot > 0 else 0.0

        # Vulnerable to fake L2 depth (spoofers pull reservation price in wrong direction)
        fair_est = mid + 1.8 * imbal
        res = fair_est - state.inventory * 0.07
        bid = int(math.floor(res - 1.4))
        ask = int(math.ceil(res + 1.4))
        return self.guard.sanitize(bid, self.qty, ask, self.qty, state.inventory, book, False)


def build_default_competitors() -> list[BaseMarketMaker]:
    """Instantiate the standard roster of competing tournament strategies."""
    return [
        VanillaAvellanedaStoikovMM(),
        InventorySkewMM(),
        OBIMomentumMM(),
        AggressiveUndercutterMM(),
        NaiveSymmetricMM(),
    ]

