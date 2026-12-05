"""Hard risk invariants, inventory bounds, and drawdown circuit breaker."""

from __future__ import annotations

from dataclasses import dataclass

from src.core.math_utils import TICK_MICROS, micros_to_dollars
from src.core.types import BookSnapshot, OrderType, QuoteDecision, Side


@dataclass(frozen=True, slots=True)
class RiskConfig:
    """Configurable non-negotiable risk boundaries."""

    max_inventory: int = 35
    soft_inventory: int = 22
    max_drawdown_dollars: float = 550.0
    cooldown_steps: int = 25
    min_spread_ticks: int = 2
    max_spread_ticks: int = 60
    enforce_post_only: bool = True


class RiskGuard:
    """Enforces hard inventory limits, non-crossed quotes, and drawdown circuit breakers."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()
        self.peak_equity_dollars: float | None = None
        self.current_drawdown_dollars: float = 0.0
        self.cooldown_remaining: int = 0

    def reset(self) -> None:
        self.peak_equity_dollars = None
        self.current_drawdown_dollars = 0.0
        self.cooldown_remaining = 0

    def update_equity(self, cash_micros: int, inventory: int, mark_ticks: float) -> bool:
        """Update equity high-water mark and return True if circuit breaker is active."""
        equity = micros_to_dollars(cash_micros + int(round(inventory * mark_ticks * TICK_MICROS)))
        if self.peak_equity_dollars is None or equity > self.peak_equity_dollars:
            self.peak_equity_dollars = equity
        self.current_drawdown_dollars = max(0.0, self.peak_equity_dollars - equity)

        if self.current_drawdown_dollars >= self.config.max_drawdown_dollars:
            self.cooldown_remaining = self.config.cooldown_steps
        elif self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        return self.cooldown_remaining > 0

    def sanitize(
        self,
        bid_ticks: int | None,
        bid_qty: int,
        ask_ticks: int | None,
        ask_qty: int,
        inventory: int,
        book: BookSnapshot,
        circuit_breaker: bool,
        reason: str = "OK",
        telemetry: dict[str, float] | None = None,
        extra_bids: tuple[tuple[int, int], ...] = (),
        extra_asks: tuple[tuple[int, int], ...] = (),
        allow_ioc_unwind: bool = False,
    ) -> QuoteDecision:
        """Clamp and validate quotes (including multi-tier & IOC unwind) so all invariants hold."""
        cfg = self.config
        out_bid = bid_ticks if (bid_ticks is not None and bid_qty > 0) else None
        out_bid_qty = max(0, bid_qty) if out_bid is not None else 0
        out_ask = ask_ticks if (ask_ticks is not None and ask_qty > 0) else None
        out_ask_qty = max(0, ask_qty) if out_ask is not None else 0

        # 1. Hard inventory ceiling: never quote on the side that would breach max_inventory
        if inventory >= cfg.max_inventory:
            out_bid = None
            out_bid_qty = 0
        if inventory <= -cfg.max_inventory:
            out_ask = None
            out_ask_qty = 0

        # 2. Circuit breaker: unwind-only mode (suppress risk-increasing side)
        if circuit_breaker:
            reason = "CIRCUIT_BREAKER_UNWIND"
            if inventory >= 0:
                out_bid = None
                out_bid_qty = 0
            if inventory <= 0:
                out_ask = None
                out_ask_qty = 0

        # 3. Positive price collar
        if out_bid is not None:
            out_bid = max(1, out_bid)
        if out_ask is not None:
            out_ask = max(2, out_ask)

        # 4. Prevent self-crossing and enforce minimum spread
        if out_bid is not None and out_ask is not None:
            if out_ask - out_bid < cfg.min_spread_ticks:
                mid = (out_bid + out_ask) / 2.0
                half = cfg.min_spread_ticks / 2.0
                out_bid = max(1, int(mid - half))
                out_ask = max(out_bid + cfg.min_spread_ticks, int(mid + half + 0.5))
            if out_ask - out_bid > cfg.max_spread_ticks:
                mid = (out_bid + out_ask) / 2.0
                half = cfg.max_spread_ticks / 2.0
                out_bid = max(1, int(mid - half))
                out_ask = max(out_bid + cfg.min_spread_ticks, int(mid + half))

        # 5. Keep POST_ONLY quotes strictly passive relative to existing opposing touch
        if cfg.enforce_post_only:
            if out_bid is not None and book.best_ask_ticks is not None:
                if out_bid >= book.best_ask_ticks:
                    out_bid = max(1, book.best_ask_ticks - 1)
            if out_ask is not None and book.best_bid_ticks is not None:
                if out_ask <= book.best_bid_ticks:
                    out_ask = book.best_bid_ticks + 1

        # Re-verify strict non-crossed invariant after passive nudging
        if out_bid is not None and out_ask is not None and out_bid >= out_ask:
            if inventory > 0:
                out_bid = None
                out_bid_qty = 0
            elif inventory < 0:
                out_ask = None
                out_ask_qty = 0
            else:
                out_ask = out_bid + 1

        # 6. Sanitize extra multi-tier ladder levels (strictly behind primary touch)
        clean_extra_bids: list[tuple[int, int]] = []
        if not circuit_breaker and inventory < cfg.max_inventory and out_bid is not None:
            max_allowed_bid = (
                min(out_bid - 1, book.best_ask_ticks - 2)
                if (cfg.enforce_post_only and book.best_ask_ticks is not None)
                else out_bid - 1
            )
            for px, qty in extra_bids:
                if px >= 1 and px <= max_allowed_bid and qty > 0:
                    clean_extra_bids.append((px, qty))

        clean_extra_asks: list[tuple[int, int]] = []
        if not circuit_breaker and inventory > -cfg.max_inventory and out_ask is not None:
            min_allowed_ask = (
                max(out_ask + 1, book.best_bid_ticks + 2)
                if (cfg.enforce_post_only and book.best_bid_ticks is not None)
                else out_ask + 1
            )
            for px, qty in extra_asks:
                if px >= min_allowed_ask and qty > 0:
                    clean_extra_asks.append((px, qty))

        # 7. Optional emergency IOC unwind (only reduces |inventory| cleanly)
        ioc_unwind: tuple[Side, int, int] | None = None
        if (circuit_breaker or allow_ioc_unwind) and inventory != 0:
            unwind_qty = max(1, min(abs(inventory), max(2, abs(inventory) // 2)))
            if inventory > 0 and book.best_bid_ticks is not None:
                ioc_unwind = (Side.SELL, max(1, book.best_bid_ticks - 1), unwind_qty)
            elif inventory < 0 and book.best_ask_ticks is not None:
                ioc_unwind = (Side.BUY, book.best_ask_ticks + 1, unwind_qty)

        return QuoteDecision(
            bid_ticks=out_bid,
            bid_qty=out_bid_qty,
            ask_ticks=out_ask,
            ask_qty=out_ask_qty,
            order_type=OrderType.POST_ONLY if cfg.enforce_post_only else OrderType.LIMIT,
            reason=reason,
            telemetry=telemetry or {},
            extra_bids=tuple(clean_extra_bids),
            extra_asks=tuple(clean_extra_asks),
            ioc_unwind=ioc_unwind,
        )

