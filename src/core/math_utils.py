"""Fixed-point integer arithmetic and online statistical utilities."""

from __future__ import annotations

import math

CASH_SCALE: int = 1_000_000  # 1.00 USD = 1,000,000 micro-dollars
TICK_MICROS: int = 10_000    # 1 price tick = $0.01 = 10,000 micro-dollars
TICK_SIZE: float = 0.01


def ticks_to_price(ticks: int) -> float:
    """Convert integer ticks to floating-point dollar price for display/analytics."""
    return ticks * TICK_SIZE


def price_to_ticks(price: float) -> int:
    """Round a dollar price to the nearest valid integer tick."""
    if not math.isfinite(price) or price <= 0.0:
        raise ValueError(f"Price must be finite and positive, got {price}")
    return max(1, int(round(price / TICK_SIZE)))


def micros_to_dollars(micros: int) -> float:
    """Convert exact integer micro-dollars to dollars."""
    return micros / CASH_SCALE


def compute_fee_micros(notional_micros: int, fee_ppm: int) -> int:
    """Compute exact integer fee/rebate in micro-dollars with symmetric truncation."""
    if notional_micros < 0:
        raise ValueError(f"Notional must be non-negative, got {notional_micros}")
    raw = notional_micros * fee_ppm
    if raw >= 0:
        return raw // 1_000_000
    return -((-raw) // 1_000_000)


def clamp(value: float, low: float, high: float) -> float:
    """Clamp value into [low, high]."""
    if value < low:
        return low
    if value > high:
        return high
    return value


class EWMATracker:
    """Numerically stable exponentially weighted moving average & variance."""

    __slots__ = ("alpha", "mean", "var", "count")

    def __init__(self, alpha: float = 0.1, initial_var: float = 1e-6) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.mean = 0.0
        self.var = initial_var
        self.count = 0

    def update(self, x: float) -> float:
        """Update with a new observation and return current EWMA mean."""
        if not math.isfinite(x):
            return self.mean
        if self.count == 0:
            self.mean = x
        else:
            diff = x - self.mean
            self.mean = self.mean + self.alpha * diff
            self.var = (1.0 - self.alpha) * (self.var + self.alpha * diff * diff)
        self.count += 1
        return self.mean

