"""Multi-agent CLOB matching engine with exact integer accounting & conservation checks."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.core.math_utils import CASH_SCALE, TICK_MICROS, micros_to_dollars
from src.core.types import AgentSnapshot, Fill, Order, OrderType, QuoteDecision, Side
from src.exchange.order_book import OrderBook


@dataclass(slots=True)
class AgentAccount:
    """Exact integer-micro-dollar ledger for a market participant."""

    agent_id: str
    initial_cash_micros: int
    cash_micros: int
    inventory: int = 0
    total_cost_micros: int = 0
    realized_pnl_micros: int = 0
    fees_micros: int = 0
    fill_count: int = 0
    volume_traded: int = 0
    maker_volume: int = 0
    taker_volume: int = 0
    recent_fills: list[Fill] = field(default_factory=list)

    def apply_trade(
        self,
        signed_qty: int,
        price_ticks: int,
        fee_micros: int,
        tick_micros: int,
        is_maker: bool,
        fill: Fill,
    ) -> None:
        """Apply a single execution atomically to cash, inventory, and realized PnL."""
        if signed_qty == 0:
            return
        abs_qty = abs(signed_qty)
        price_micros = price_ticks * tick_micros
        notional_micros = abs_qty * price_micros

        # Buying decreases cash; selling increases cash; fee always deducted (negative = rebate)
        if signed_qty > 0:
            self.cash_micros -= notional_micros
        else:
            self.cash_micros += notional_micros
        self.cash_micros -= fee_micros
        self.fees_micros += fee_micros
        self.realized_pnl_micros -= fee_micros

        # Update average-cost realized PnL
        if self.inventory == 0 or (self.inventory > 0 and signed_qty > 0) or (
            self.inventory < 0 and signed_qty < 0
        ):
            self.total_cost_micros += notional_micros
        else:
            inv_abs = abs(self.inventory)
            closed_qty = min(inv_abs, abs_qty)
            closed_cost = (self.total_cost_micros * closed_qty) // inv_abs
            if self.inventory > 0:
                self.realized_pnl_micros += closed_qty * price_micros - closed_cost
            else:
                self.realized_pnl_micros += closed_cost - closed_qty * price_micros
            self.total_cost_micros -= closed_cost

            rem_qty = abs_qty - closed_qty
            if rem_qty > 0:
                self.total_cost_micros = rem_qty * price_micros

        self.inventory += signed_qty
        if self.inventory == 0:
            self.total_cost_micros = 0

        self.fill_count += 1
        self.volume_traded += abs_qty
        if is_maker:
            self.maker_volume += abs_qty
        else:
            self.taker_volume += abs_qty
        self.recent_fills.append(fill)

    def equity_micros(self, mark_ticks: float) -> int:
        """Total mark-to-market equity in micro-dollars."""
        return self.cash_micros + int(round(self.inventory * mark_ticks * TICK_MICROS))

    def pnl_dollars(self, mark_ticks: float) -> float:
        """Net mark-to-market PnL in dollars relative to initial cash."""
        return micros_to_dollars(self.equity_micros(mark_ticks) - self.initial_cash_micros)


class MatchingEngine:
    """Coordinates CLOB execution, atomic settlement, and invariant auditing."""

    def __init__(
        self,
        maker_fee_bps: float = -0.5,
        taker_fee_bps: float = 2.0,
        tick_micros: int = TICK_MICROS,
    ) -> None:
        self.book = OrderBook(
            maker_fee_bps=maker_fee_bps,
            taker_fee_bps=taker_fee_bps,
            tick_micros=tick_micros,
        )
        self.tick_micros = tick_micros
        self.accounts: dict[str, AgentAccount] = {}
        self.exchange_fee_pool_micros: int = 0
        self._seen_exec_ids: set[int] = set()
        self._all_fills: list[Fill] = []

    def register_agent(self, agent_id: str, initial_cash_dollars: float = 100_000.0) -> AgentAccount:
        if agent_id in self.accounts:
            return self.accounts[agent_id]
        initial_micros = int(round(initial_cash_dollars * CASH_SCALE))
        acc = AgentAccount(
            agent_id=agent_id,
            initial_cash_micros=initial_micros,
            cash_micros=initial_micros,
        )
        self.accounts[agent_id] = acc
        return acc

    def submit_order(
        self,
        agent_id: str,
        side: Side,
        order_type: OrderType,
        qty: int,
        price_ticks: int = 0,
        timestamp: int | None = None,
    ) -> tuple[Order, list[Fill]]:
        if agent_id not in self.accounts:
            self.register_agent(agent_id)

        order, fills = self.book.submit_order(
            agent_id=agent_id,
            side=side,
            order_type=order_type,
            qty=qty,
            price_ticks=price_ticks,
            timestamp=timestamp,
        )

        for fill in fills:
            self._settle_fill(fill)

        return order, fills

    def submit_quotes(
        self,
        agent_id: str,
        decision: QuoteDecision,
        timestamp: int,
    ) -> tuple[list[Order], list[Fill]]:
        """Diff-update resting quotes to preserve FIFO queue priority on unchanged levels."""
        self.book.set_timestamp(timestamp)

        desired_bids: dict[int, int] = {}
        if decision.bid_ticks is not None and decision.bid_qty > 0:
            desired_bids[decision.bid_ticks] = decision.bid_qty
        for px, q in decision.extra_bids:
            if px > 0 and q > 0 and px not in desired_bids:
                desired_bids[px] = q

        desired_asks: dict[int, int] = {}
        if decision.ask_ticks is not None and decision.ask_qty > 0:
            desired_asks[decision.ask_ticks] = decision.ask_qty
        for px, q in decision.extra_asks:
            if px > 0 and q > 0 and px not in desired_asks:
                desired_asks[px] = q

        active = self.book.active_orders_for(agent_id)
        kept_bids: set[int] = set()
        kept_asks: set[int] = set()

        for order in active:
            target_map = desired_bids if order.side is Side.BUY else desired_asks
            kept_set = kept_bids if order.side is Side.BUY else kept_asks
            desired_q = target_map.get(order.price_ticks)
            # Preserve FIFO queue priority if same price & similar size already resting
            if (
                desired_q is not None
                and order.price_ticks not in kept_set
                and order.remaining == desired_q
            ):
                kept_set.add(order.price_ticks)
            else:
                self.book.cancel_order(order.order_id)

        orders: list[Order] = []
        fills: list[Fill] = []

        # Optional aggressive IOC emergency unwind executes before resting new quotes
        if decision.ioc_unwind is not None:
            u_side, u_px, u_qty = decision.ioc_unwind
            if u_qty > 0 and u_px > 0:
                o, f = self.submit_order(
                    agent_id=agent_id,
                    side=u_side,
                    order_type=OrderType.IOC,
                    qty=u_qty,
                    price_ticks=u_px,
                    timestamp=timestamp,
                )
                orders.append(o)
                fills.extend(f)

        for px, q in desired_bids.items():
            if px in kept_bids:
                continue
            o, f = self.submit_order(
                agent_id=agent_id,
                side=Side.BUY,
                order_type=decision.order_type,
                qty=q,
                price_ticks=px,
                timestamp=timestamp,
            )
            orders.append(o)
            fills.extend(f)

        for px, q in desired_asks.items():
            if px in kept_asks:
                continue
            o, f = self.submit_order(
                agent_id=agent_id,
                side=Side.SELL,
                order_type=decision.order_type,
                qty=q,
                price_ticks=px,
                timestamp=timestamp,
            )
            orders.append(o)
            fills.extend(f)

        return orders, fills

    def _settle_fill(self, fill: Fill) -> None:
        if fill.exec_id in self._seen_exec_ids:
            raise AssertionError(f"Duplicate exec_id detected (double-fill): {fill.exec_id}")
        if fill.maker_agent_id == fill.taker_agent_id:
            raise AssertionError(f"Self-trade invariant violated by {fill.maker_agent_id}")

        self._seen_exec_ids.add(fill.exec_id)
        self._all_fills.append(fill)

        maker_acc = self.accounts[fill.maker_agent_id]
        taker_acc = self.accounts[fill.taker_agent_id]

        taker_sign = fill.aggressor_side.sign
        maker_sign = -taker_sign

        maker_acc.apply_trade(
            signed_qty=maker_sign * fill.qty,
            price_ticks=fill.price_ticks,
            fee_micros=fill.maker_fee_micros,
            tick_micros=self.tick_micros,
            is_maker=True,
            fill=fill,
        )
        taker_acc.apply_trade(
            signed_qty=taker_sign * fill.qty,
            price_ticks=fill.price_ticks,
            fee_micros=fill.taker_fee_micros,
            tick_micros=self.tick_micros,
            is_maker=False,
            fill=fill,
        )
        self.exchange_fee_pool_micros += fill.maker_fee_micros + fill.taker_fee_micros

    def agent_snapshot(self, agent_id: str, clear_fills: bool = False) -> AgentSnapshot:
        acc = self.accounts[agent_id]
        fills = tuple(acc.recent_fills)
        if clear_fills:
            acc.recent_fills.clear()
        return AgentSnapshot(
            agent_id=acc.agent_id,
            inventory=acc.inventory,
            cash_micros=acc.cash_micros,
            realized_pnl_micros=acc.realized_pnl_micros,
            fees_micros=acc.fees_micros,
            fill_count=acc.fill_count,
            volume_traded=acc.volume_traded,
            own_fills=fills,
        )

    @property
    def all_fills(self) -> list[Fill]:
        return self._all_fills

    def verify_conservation(self) -> None:
        """Verify strict zero-leakage cash & inventory conservation across all participants."""
        total_inventory = sum(acc.inventory for acc in self.accounts.values())
        if total_inventory != 0:
            raise AssertionError(f"Inventory conservation violated: net={total_inventory}")

        total_initial_cash = sum(acc.initial_cash_micros for acc in self.accounts.values())
        total_current_cash = (
            sum(acc.cash_micros for acc in self.accounts.values())
            + self.exchange_fee_pool_micros
        )
        if total_current_cash != total_initial_cash:
            raise AssertionError(
                f"Cash conservation violated: current+fees={total_current_cash} != initial={total_initial_cash}"
            )

        self.book.verify_invariants()

