"""Exogenous adversarial, noise, spoofing, and background liquidity flow generators."""

from __future__ import annotations

import numpy as np

from src.core.types import OrderType, Side
from src.exchange.matching_engine import MatchingEngine
from src.simulation.market_process import MarketStepState
from src.simulation.scenarios import ScenarioConfig


class AdversarialFlowEngine:
    """Simulates realistic counterparties interacting with competing market makers."""

    BACKGROUND_ID = "__bg_liquidity__"
    NOISE_ID = "__noise_retail__"
    SNIPER_ID = "__informed_sniper__"
    SPOOFER_ID = "__spoofer_bot__"
    PREDATOR_ID = "__predator_sweeper__"

    def __init__(self, engine: MatchingEngine, config: ScenarioConfig) -> None:
        self.engine = engine
        self.config = config
        self.rng = np.random.default_rng(config.seed + 9973)

        for aid in (
            self.BACKGROUND_ID,
            self.NOISE_ID,
            self.SNIPER_ID,
            self.SPOOFER_ID,
            self.PREDATOR_ID,
        ):
            self.engine.register_agent(aid, initial_cash_dollars=50_000_000.0)

        self._active_predator_steps = 0
        self._predator_side = Side.BUY
        self._pending_spoof_orders: list[tuple[int, Side, int]] = []

    def regime_for_step(self, step: int) -> tuple[str, float, float, float]:
        """Return (label, sniper_mult, spoofer_mult, predator_mult) for dynamic regimes."""
        if not self.config.regime_switching:
            return "STATIC", 1.0, 1.0, 1.0

        phase = (step // 160) % 4
        if phase == 0:
            return "BALANCED", 0.4, 0.4, 0.3
        if phase == 1:
            return "SNIPER_STORM", 1.8, 0.5, 1.0
        if phase == 2:
            return "SPOOF_ATTACK", 0.7, 2.0, 0.8
        return "PREDATOR_SWEEP", 1.2, 0.8, 2.2

    def refresh_background_book(self, state: MarketStepState, timestamp: int) -> None:
        """Maintain outer-tier resting liquidity so the CLOB never goes permanently empty."""
        self.engine.book.set_timestamp(timestamp)
        self.engine.book.cancel_all(self.BACKGROUND_ID)

        fair_tick = state.fundamental_ticks
        for offset in (5, 7, 10, 14):
            qty = int(self.rng.integers(12, 26))
            bid_px = max(1, fair_tick - offset)
            ask_px = fair_tick + offset
            self.engine.submit_order(
                self.BACKGROUND_ID, Side.BUY, OrderType.POST_ONLY, qty, bid_px, timestamp
            )
            self.engine.submit_order(
                self.BACKGROUND_ID, Side.SELL, OrderType.POST_ONLY, qty, ask_px, timestamp
            )

    def run_pre_quote_adversaries(self, state: MarketStepState, timestamp: int) -> int:
        """Run pre-quote snipers on stale quotes and place layering spoofs before MMs quote."""
        _, sniper_mult, spoofer_mult, _ = self.regime_for_step(state.step)
        eff_sniper = min(1.0, self.config.sniper_intensity * sniper_mult)
        fair = state.fundamental_ticks
        sniped_qty = 0

        # 1. Informed Sniper hits stale quotes from step t-1 after fundamental moves
        if float(self.rng.random()) < eff_sniper:
            bb = self.engine.book.best_bid_ticks
            ba = self.engine.book.best_ask_ticks
            edge_thresh = 2 if abs(state.jump_occurred) < 0.002 else 1

            if ba is not None and ba <= fair - edge_thresh:
                sweep_qty = int(self.rng.integers(4, 16))
                _, fills = self.engine.submit_order(
                    self.SNIPER_ID,
                    Side.BUY,
                    OrderType.IOC,
                    sweep_qty,
                    price_ticks=fair - 1,
                    timestamp=timestamp,
                )
                sniped_qty += sum(f.qty for f in fills)

            if bb is not None and bb >= fair + edge_thresh:
                sweep_qty = int(self.rng.integers(4, 16))
                _, fills = self.engine.submit_order(
                    self.SNIPER_ID,
                    Side.SELL,
                    OrderType.IOC,
                    sweep_qty,
                    price_ticks=max(1, fair + 1),
                    timestamp=timestamp,
                )
                sniped_qty += sum(f.qty for f in fills)

        # 2. Spoofer places fake layering depth on one side so naive OBI/momentum MMs skew
        eff_spoof = min(0.95, self.config.spoofer_intensity * spoofer_mult)
        if float(self.rng.random()) < eff_spoof:
            spoof_side = Side.BUY if float(self.rng.random()) < 0.5 else Side.SELL
            for lvl in (2, 3):
                spoof_qty = int(self.rng.integers(22, 50))
                px = max(1, fair - lvl) if spoof_side is Side.BUY else fair + lvl
                order, _ = self.engine.submit_order(
                    self.SPOOFER_ID,
                    spoof_side,
                    OrderType.POST_ONLY,
                    spoof_qty,
                    px,
                    timestamp,
                )
                if order.is_active:
                    self._pending_spoof_orders.append((order.order_id, spoof_side, spoof_qty))

        return sniped_qty

    def run_post_quote_flow(self, state: MarketStepState, timestamp: int) -> None:
        """Cancel spoof traps, fire opposite-side spoof trades, noise, and predator sweeps."""
        _, sniper_mult, _, pred_mult = self.regime_for_step(state.step)
        fair = state.fundamental_ticks

        # 1. Spoofer immediately cancels fake depth and trades opposite side against skewed MMs
        if self._pending_spoof_orders:
            spoof_side = self._pending_spoof_orders[0][1]
            total_spoof_qty = sum(q for _, _, q in self._pending_spoof_orders)
            for oid, _, _ in self._pending_spoof_orders:
                self.engine.book.cancel_order(oid)
            self._pending_spoof_orders.clear()

            if float(self.rng.random()) < 0.70:
                opp_side = spoof_side.opposite
                trade_qty = max(2, min(8, total_spoof_qty // 10))
                limit_px = fair + 8 if opp_side is Side.BUY else max(1, fair - 8)
                self.engine.submit_order(
                    self.SPOOFER_ID, opp_side, OrderType.IOC, trade_qty, limit_px, timestamp
                )

        # 2. Uninformed two-sided retail / noise flow
        n_noise = int(self.rng.poisson(self.config.noise_rate))
        for _ in range(n_noise):
            side = Side.BUY if float(self.rng.random()) < 0.5 else Side.SELL
            qty = int(self.rng.integers(1, 7))
            if float(self.rng.random()) < 0.74:
                limit_px = fair + 12 if side is Side.BUY else max(1, fair - 12)
                self.engine.submit_order(
                    self.NOISE_ID, side, OrderType.IOC, qty, limit_px, timestamp
                )
            else:
                offset = int(self.rng.integers(1, 5))
                px = max(1, fair - offset) if side is Side.BUY else fair + offset
                self.engine.submit_order(
                    self.NOISE_ID, side, OrderType.POST_ONLY, qty, px, timestamp
                )

        # 3. Post-quote sniper sweeps mispriced quotes
        if float(self.rng.random()) < min(0.85, 0.5 * self.config.sniper_intensity * sniper_mult):
            bb = self.engine.book.best_bid_ticks
            ba = self.engine.book.best_ask_ticks
            if ba is not None and ba <= fair - 1:
                self.engine.submit_order(
                    self.SNIPER_ID,
                    Side.BUY,
                    OrderType.IOC,
                    int(self.rng.integers(3, 10)),
                    price_ticks=fair,
                    timestamp=timestamp,
                )
            if bb is not None and bb >= fair + 1:
                self.engine.submit_order(
                    self.SNIPER_ID,
                    Side.SELL,
                    OrderType.IOC,
                    int(self.rng.integers(3, 10)),
                    price_ticks=max(1, fair),
                    timestamp=timestamp,
                )

        # 4. Hawkes-like Predator Directional Sweep Burst
        if self._active_predator_steps <= 0:
            if float(self.rng.random()) < min(0.4, self.config.predator_burst_prob * pred_mult):
                self._active_predator_steps = int(self.rng.integers(4, 10))
                if state.jump_occurred > 0.001:
                    self._predator_side = Side.BUY
                elif state.jump_occurred < -0.001:
                    self._predator_side = Side.SELL
                else:
                    self._predator_side = Side.BUY if float(self.rng.random()) < 0.5 else Side.SELL

        if self._active_predator_steps > 0:
            self._active_predator_steps -= 1
            burst_qty = int(self.rng.integers(5, 14))
            limit_px = fair + 15 if self._predator_side is Side.BUY else max(1, fair - 15)
            self.engine.submit_order(
                self.PREDATOR_ID,
                self._predator_side,
                OrderType.IOC,
                burst_qty,
                price_ticks=limit_px,
                timestamp=timestamp,
            )
