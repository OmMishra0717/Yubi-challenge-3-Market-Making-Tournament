"""Regime-switching jump-diffusion & GARCH fundamental price process."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.core.math_utils import price_to_ticks, ticks_to_price


@dataclass(frozen=True, slots=True)
class MarketStepState:
    """True underlying state of the market at step t (never exposed directly to MMs)."""

    step: int
    fundamental_price: float
    fundamental_ticks: int
    instant_vol: float
    jump_occurred: float
    regime_label: str


class FundamentalProcess:
    """Generates latent fair value S_t via GARCH(1,1) + Merton jump-diffusion."""

    def __init__(
        self,
        initial_price: float = 100.0,
        base_vol: float = 0.0008,
        jump_prob: float = 0.015,
        jump_std: float = 0.006,
        drift: float = 0.0,
        mean_reversion: float = 0.002,
        garch_alpha: float = 0.12,
        garch_beta: float = 0.85,
        seed: int = 42,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.initial_price = initial_price
        self.price = initial_price
        self.base_vol = base_vol
        self.var = base_vol * base_vol
        self.base_var = base_vol * base_vol
        self.jump_prob = jump_prob
        self.jump_std = jump_std
        self.drift = drift
        self.mean_reversion = mean_reversion
        self.garch_alpha = garch_alpha
        self.garch_beta = garch_beta
        self.garch_omega = max(1e-12, self.base_var * max(0.01, 1.0 - garch_alpha - garch_beta))
        self.step_count = 0

    def step(
        self,
        vol_multiplier: float = 1.0,
        jump_prob_override: float | None = None,
        external_shock_pct: float = 0.0,
        regime_label: str = "NORMAL",
    ) -> MarketStepState:
        """Advance latent fundamental value by one discrete time step."""
        self.step_count += 1
        eff_vol = float(np.sqrt(max(1e-12, self.var))) * vol_multiplier
        diff_ret = self.drift + self.mean_reversion * (
            np.log(self.initial_price / max(1e-6, self.price))
        ) + eff_vol * float(self.rng.normal())

        jp = self.jump_prob if jump_prob_override is None else jump_prob_override
        jump_ret = 0.0
        if float(self.rng.random()) < jp:
            jump_ret = float(self.rng.normal(0.0, self.jump_std))

        total_ret = diff_ret + jump_ret + external_shock_pct
        total_ret = float(np.clip(total_ret, -0.15, 0.15))

        self.price = max(5.0, self.price * float(np.exp(total_ret)))

        # Update GARCH(1,1) conditional variance
        self.var = (
            self.garch_omega
            + self.garch_alpha * (total_ret * total_ret)
            + self.garch_beta * self.var
        )
        self.var = float(np.clip(self.var, self.base_var * 0.25, self.base_var * 64.0))

        return MarketStepState(
            step=self.step_count,
            fundamental_price=self.price,
            fundamental_ticks=price_to_ticks(self.price),
            instant_vol=float(np.sqrt(self.var)) * vol_multiplier,
            jump_occurred=jump_ret + external_shock_pct,
            regime_label=regime_label,
        )

    @property
    def current_ticks(self) -> int:
        return price_to_ticks(self.price)

    @property
    def current_price(self) -> float:
        return ticks_to_price(self.current_ticks)

