"""Online Kalman fair-value filter, bipower volatility, and arrival intensity estimators."""

from __future__ import annotations

import math
from collections import deque

from src.core.math_utils import EWMATracker, clamp


class KalmanFairValueFilter:
    """Jump-aware 1D Kalman filter separating permanent price moves from microstructure noise."""

    def __init__(
        self,
        base_process_var: float = 0.25,
        base_meas_var: float = 1.2,
        jump_z_threshold: float = 2.6,
    ) -> None:
        self.base_process_var = base_process_var
        self.base_meas_var = base_meas_var
        self.jump_z_threshold = jump_z_threshold
        self.x: float | None = None
        self.p: float = 4.0
        self.last_innovation_z: float = 0.0
        self.jump_alert: float = 0.0

    def reset(self) -> None:
        self.x = None
        self.p = 4.0
        self.last_innovation_z = 0.0
        self.jump_alert = 0.0

    def update(
        self,
        observation_ticks: float,
        realized_var_ticks: float,
        noise_multiplier: float = 1.0,
    ) -> tuple[float, float, float]:
        """Filter noisy microprice/trade price and return (fair_ticks, posterior_std, jump_alert)."""
        if not math.isfinite(observation_ticks) or observation_ticks <= 0.0:
            fair = self.x if self.x is not None else 10000.0
            return fair, math.sqrt(self.p), self.jump_alert

        if self.x is None:
            self.x = observation_ticks
            self.p = 2.0
            return self.x, math.sqrt(self.p), 0.0

        q = max(self.base_process_var, realized_var_ticks)
        r = self.base_meas_var * clamp(noise_multiplier, 0.5, 8.0)

        # Prediction step
        x_pred = self.x
        p_pred = self.p + q

        # Innovation & jump-aware adaptation
        innov = observation_ticks - x_pred
        s_innov = max(1e-6, p_pred + r)
        z = abs(innov) / math.sqrt(s_innov)
        self.last_innovation_z = z

        if z > self.jump_z_threshold:
            # Permanent information shock detected: inflate Q so filter snaps to new regime
            boost = clamp((z / self.jump_z_threshold) ** 2, 1.0, 12.0)
            p_pred = self.p + q * boost
            s_innov = max(1e-6, p_pred + r)
            self.jump_alert = clamp(0.65 * self.jump_alert + 0.35 * clamp((z - 1.5) / 3.0, 0.0, 1.0), 0.0, 1.0)
        else:
            self.jump_alert *= 0.82

        k = p_pred / s_innov
        self.x = x_pred + k * innov
        self.p = max(1e-4, (1.0 - k) * p_pred)

        return self.x, math.sqrt(self.p), self.jump_alert


class VolatilityAndArrivalEstimator:
    """Estimates tick volatility (EWMA + bipower) and order arrival decay kappa."""

    def __init__(self, alpha: float = 0.12, initial_sigma_ticks: float = 1.2) -> None:
        self.alpha = alpha
        self.initial_sigma_ticks = initial_sigma_ticks
        self.sigma_ticks = initial_sigma_ticks
        self.var_ewma = EWMATracker(alpha=alpha, initial_var=initial_sigma_ticks ** 2)
        self._prev_price: float | None = None
        self._abs_returns: deque[float] = deque(maxlen=24)
        self._kappa_ewma = EWMATracker(alpha=0.08, initial_var=0.2)
        self.kappa: float = 1.4

    def reset(self) -> None:
        self.sigma_ticks = self.initial_sigma_ticks
        self.var_ewma = EWMATracker(alpha=self.alpha, initial_var=self.initial_sigma_ticks ** 2)
        self._prev_price = None
        self._abs_returns.clear()
        self._kappa_ewma = EWMATracker(alpha=0.08, initial_var=0.2)
        self.kappa = 1.4

    def update_price(self, price_ticks: float) -> float:
        """Update tick volatility from latest filtered price or clean mid."""
        if self._prev_price is not None and math.isfinite(price_ticks):
            ret = price_ticks - self._prev_price
            self._abs_returns.append(abs(ret))
            self.var_ewma.update(ret * ret)

            # Bipower variation (jump-robust continuous diffusion estimate)
            if len(self._abs_returns) >= 6:
                arr = list(self._abs_returns)
                bpv = (math.pi / 2.0) * sum(
                    arr[i] * arr[i - 1] for i in range(1, len(arr))
                ) / (len(arr) - 1)
                blended_var = 0.65 * max(0.05, self.var_ewma.mean) + 0.35 * max(0.05, bpv)
            else:
                blended_var = max(0.05, self.var_ewma.mean)

            self.sigma_ticks = clamp(math.sqrt(blended_var), 0.35, 18.0)

        self._prev_price = price_ticks
        return self.sigma_ticks

    def update_arrival_intensity(self, new_trade_count: int, spread_ticks: float | None) -> float:
        """Adapt order-arrival decay parameter kappa from observed trade intensity."""
        if spread_ticks is None or spread_ticks <= 0:
            return self.kappa
        # Higher trade frequency at wider spreads implies higher liquidity demand (lower kappa)
        inst_kappa = clamp(1.8 / max(0.75, 0.5 * spread_ticks + 0.25 * new_trade_count), 0.35, 3.5)
        self.kappa = clamp(self._kappa_ewma.update(inst_kappa), 0.35, 3.5)
        return self.kappa

