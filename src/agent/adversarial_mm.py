"""Adversarial Adaptive Market-Making Agent (AAMM)."""

from __future__ import annotations

import math

from src.agent.base import BaseMarketMaker
from src.agent.estimators import KalmanFairValueFilter, VolatilityAndArrivalEstimator
from src.agent.risk_guard import RiskConfig, RiskGuard
from src.agent.toxicity import ToxicityMonitor
from src.core.math_utils import clamp
from src.core.types import AgentSnapshot, BookSnapshot, QuoteDecision


class AdversarialAdaptiveMM(BaseMarketMaker):
    """Avellaneda-Stoikov market maker fortified with Kalman, VPIN, spoof-filter, and markout defense."""

    def __init__(
        self,
        agent_id: str = "aamm",
        display_name: str = "Adversarial Adaptive MM (Ours)",
        base_gamma: float = 0.09,
        base_qty: int = 6,
        horizon: float = 1.0,
        risk_config: RiskConfig | None = None,
    ) -> None:
        super().__init__(agent_id=agent_id, display_name=display_name)
        self.base_gamma = base_gamma
        self.base_qty = base_qty
        self.horizon = horizon
        self.risk_guard = RiskGuard(risk_config or RiskConfig())

        self.toxicity = ToxicityMonitor()
        self.kalman = KalmanFairValueFilter()
        self.vol_est = VolatilityAndArrivalEstimator()

        self._last_bid_ticks: int | None = None
        self._last_ask_ticks: int | None = None

    def reset(self) -> None:
        self.risk_guard.reset()
        self.toxicity.reset()
        self.kalman.reset()
        self.vol_est.reset()
        self._last_bid_ticks = None
        self._last_ask_ticks = None

    def _compute_spoof_filtered_microprice(
        self,
        book: BookSnapshot,
        spoof_bid: float,
        spoof_ask: float,
    ) -> float | None:
        """Compute L2 volume-weighted microprice with spoof-layering attenuation."""
        if not book.bids and not book.asks:
            return None
        if not book.bids:
            return float(book.asks[0].price_ticks)
        if not book.asks:
            return float(book.bids[0].price_ticks)

        bb = float(book.best_bid_ticks)  # type: ignore[arg-type]
        ba = float(book.best_ask_ticks)  # type: ignore[arg-type]
        mid = 0.5 * (bb + ba)

        # Weight top 3 levels with exponential depth decay and spoof-confidence dampening
        bid_weight = 0.0
        for idx, lvl in enumerate(book.bids[:3]):
            bid_weight += lvl.qty * math.exp(-0.6 * idx)
        ask_weight = 0.0
        for idx, lvl in enumerate(book.asks[:3]):
            ask_weight += lvl.qty * math.exp(-0.6 * idx)

        eff_bid_w = max(1.0, bid_weight * (1.0 - 0.88 * clamp(spoof_bid, 0.0, 1.0)))
        eff_ask_w = max(1.0, ask_weight * (1.0 - 0.88 * clamp(spoof_ask, 0.0, 1.0)))

        # Stoikov imbalance-adjusted microprice bounded within [bb, ba]
        imbal = (eff_bid_w - eff_ask_w) / (eff_bid_w + eff_ask_w)
        half_spread = 0.5 * (ba - bb)
        return mid + clamp(imbal, -0.85, 0.85) * half_spread * 0.7

    def on_step(self, book: BookSnapshot, state: AgentSnapshot) -> QuoteDecision:
        """Produce optimal asymmetric bid/ask quotes given L2 book and private state."""
        tox = self.toxicity.update(book, state.own_fills, self.agent_id)
        micro = self._compute_spoof_filtered_microprice(book, tox.spoof_bid, tox.spoof_ask)

        # Blend recent trade VWAP with spoof-filtered microprice for observation
        obs_price = micro
        if book.recent_fills:
            latest_fill = book.recent_fills[-1]
            if latest_fill.timestamp >= book.timestamp - 1 and micro is not None:
                obs_price = 0.62 * float(latest_fill.price_ticks) + 0.38 * micro
            elif micro is None:
                obs_price = float(latest_fill.price_ticks)

        if obs_price is None:
            return self.risk_guard.sanitize(
                None, 0, None, 0, state.inventory, book, False, reason="NO_MARKET_DATA"
            )

        noise_mult = 1.0 + 2.5 * max(tox.spoof_bid, tox.spoof_ask) + 1.2 * tox.vpin_total
        fair_ticks, post_std, jump_alert = self.kalman.update(
            obs_price,
            realized_var_ticks=self.vol_est.sigma_ticks ** 2,
            noise_multiplier=noise_mult,
        )
        sigma = self.vol_est.update_price(fair_ticks)
        kappa = self.vol_est.update_arrival_intensity(tox.new_trade_count, book.spread_ticks)

        circuit_breaker = self.risk_guard.update_equity(
            state.cash_micros, state.inventory, fair_ticks
        )

        # Deadzone-filtered VPIN prevents false widening during normal balanced retail variance
        ex_vpin = clamp((tox.vpin_total - 0.24) / 0.76, 0.0, 1.0)
        ex_vpin_buy = clamp((tox.vpin_buy - 0.22) / 0.78, 0.0, 1.0)
        ex_vpin_sell = clamp((tox.vpin_sell - 0.22) / 0.78, 0.0, 1.0)

        # Directional toxicity scores (buy toxicity threatens our ASK; sell toxicity threatens our BID)
        buy_tox = clamp(
            1.45 * ex_vpin_buy
            + 0.95 * tox.adverse_selection_ask
            + 0.75 * tox.sweep_burst * max(0.0, tox.clean_ofi)
            + 1.05 * jump_alert,
            0.0,
            2.8,
        )
        sell_tox = clamp(
            1.45 * ex_vpin_sell
            + 0.95 * tox.adverse_selection_bid
            + 0.75 * tox.sweep_burst * max(0.0, -tox.clean_ofi)
            + 1.05 * jump_alert,
            0.0,
            2.8,
        )

        # Dynamic Avellaneda-Stoikov risk aversion & reservation price
        max_inv = float(self.risk_guard.config.max_inventory)
        inv_ratio = state.inventory / max_inv
        gamma_eff = self.base_gamma * (
            1.0
            + 2.0 * ex_vpin
            + 1.3 * max(tox.adverse_selection_bid, tox.adverse_selection_ask)
            + 1.6 * (inv_ratio * inv_ratio)
        )

        eff_var = sigma * sigma + 0.5 * post_std * post_std
        inv_skew = state.inventory * gamma_eff * eff_var * self.horizon
        ofi_alpha = 0.25 * tox.clean_ofi * (1.0 - 0.6 * max(tox.spoof_bid, tox.spoof_ask))
        reservation = fair_ticks - inv_skew + ofi_alpha

        # Optimal AS/GLT baseline half-spread
        base_half = 0.5 * gamma_eff * eff_var * self.horizon + (1.0 / gamma_eff) * math.log(
            1.0 + gamma_eff / max(0.25, kappa)
        )
        base_half = clamp(base_half, 0.85, 12.0)

        # Asymmetric adverse-selection widening + inventory-unwinding compression
        bid_half = base_half * (1.0 + 1.15 * sell_tox)
        ask_half = base_half * (1.0 + 1.15 * buy_tox)

        # When holding excess inventory, tighten the unwinding side slightly (staying >0.85 tick)
        if state.inventory > 5:
            ask_half = max(0.85, ask_half * (1.0 - 0.30 * clamp(inv_ratio, 0.0, 1.0)))
        elif state.inventory < -5:
            bid_half = max(0.85, bid_half * (1.0 - 0.30 * clamp(-inv_ratio, 0.0, 1.0)))

        raw_bid = int(round(reservation - bid_half))
        raw_ask = int(round(reservation + ask_half))

        # Dynamic inventory & toxicity-aware quote sizing
        bid_scale = clamp(1.0 - max(0.0, inv_ratio), 0.0, 1.0) * clamp(1.0 - 0.60 * sell_tox, 0.15, 1.0)
        ask_scale = clamp(1.0 - max(0.0, -inv_ratio), 0.0, 1.0) * clamp(1.0 - 0.60 * buy_tox, 0.15, 1.0)

        bid_qty = max(1, int(round(self.base_qty * bid_scale))) if bid_scale > 0.08 else 0
        ask_qty = max(1, int(round(self.base_qty * ask_scale))) if ask_scale > 0.08 else 0

        # One-sided toxic quote fading: pull exposed side if toxic storm is extreme
        reason = "NORMAL_QUOTING"
        if buy_tox > 0.95 and state.inventory <= 5:
            ask_qty = 0
            reason = "FADE_ASK_TOXIC_BUY"
        if sell_tox > 0.95 and state.inventory >= -5:
            bid_qty = 0
            reason = "FADE_BID_TOXIC_SELL"
        if buy_tox > 1.15 and sell_tox > 1.15:
            reason = "DUAL_TOXIC_WIDEN"

        # Multi-tier outer protective quote ladder only in genuinely calm/non-jump conditions
        extra_bids: tuple[tuple[int, int], ...] = ()
        extra_asks: tuple[tuple[int, int], ...] = ()
        if bid_qty > 0 and sell_tox < 0.30 and jump_alert < 0.15:
            extra_bids = ((max(1, raw_bid - 2), max(2, self.base_qty // 2)),)
        if ask_qty > 0 and buy_tox < 0.30 and jump_alert < 0.15:
            extra_asks = ((raw_ask + 2, max(2, self.base_qty // 2)),)

        # Trigger emergency IOC unwind when heavily exposed against extreme toxic pressure
        allow_ioc_unwind = (
            (state.inventory >= int(0.82 * max_inv) and sell_tox > 0.85)
            or (state.inventory <= -int(0.82 * max_inv) and buy_tox > 0.85)
        )
        if allow_ioc_unwind:
            reason = "TOXIC_IOC_UNWIND"

        telemetry = {
            "fair_ticks": round(fair_ticks, 3),
            "reservation_ticks": round(reservation, 3),
            "sigma_ticks": round(sigma, 4),
            "kappa": round(kappa, 3),
            "vpin": round(tox.vpin_total, 4),
            "buy_tox": round(buy_tox, 4),
            "sell_tox": round(sell_tox, 4),
            "spoof_bid": round(tox.spoof_bid, 4),
            "spoof_ask": round(tox.spoof_ask, 4),
            "as_bid": round(tox.adverse_selection_bid, 4),
            "as_ask": round(tox.adverse_selection_ask, 4),
            "jump_alert": round(jump_alert, 4),
            "drawdown_dollars": round(self.risk_guard.current_drawdown_dollars, 2),
        }

        decision = self.risk_guard.sanitize(
            bid_ticks=raw_bid,
            bid_qty=bid_qty,
            ask_ticks=raw_ask,
            ask_qty=ask_qty,
            inventory=state.inventory,
            book=book,
            circuit_breaker=circuit_breaker,
            reason=reason,
            telemetry=telemetry,
            extra_bids=extra_bids,
            extra_asks=extra_asks,
            allow_ioc_unwind=allow_ioc_unwind,
        )
        self._last_bid_ticks = decision.bid_ticks
        self._last_ask_ticks = decision.ask_ticks
        return decision
