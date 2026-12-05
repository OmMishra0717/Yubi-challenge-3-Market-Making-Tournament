"""Price-Time Priority Central Limit Order Book (CLOB)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from sortedcontainers import SortedDict

from src.core.math_utils import TICK_MICROS, compute_fee_micros
from src.core.types import (
    BookLevel,
    BookSnapshot,
    Fill,
    MarketEvent,
    Order,
    OrderStatus,
    OrderType,
    Side,
)


@dataclass(slots=True)
class _PriceLevel:
    """FIFO queue at a single integer price tick."""

    price_ticks: int
    orders: deque[Order] = field(default_factory=deque)
    total_qty: int = 0
    active_count: int = 0


class OrderBook:
    """Deterministic Price-Time Priority CLOB with integer ticks and O(1) cancel.

    Invariants maintained after every operation:
      - If both bids and asks are non-empty, best_bid_ticks < best_ask_ticks.
      - Every resting order has remaining > 0 and is_active == True.
      - Every level's total_qty equals sum(o.remaining for o in level.orders if o.is_active).
      - Every order_id and exec_id is strictly monotonically increasing.
    """

    def __init__(
        self,
        maker_fee_bps: float = -0.5,
        taker_fee_bps: float = 2.0,
        tick_micros: int = TICK_MICROS,
    ) -> None:
        self.maker_fee_ppm: int = int(round(maker_fee_bps * 100))
        self.taker_fee_ppm: int = int(round(taker_fee_bps * 100))
        self.tick_micros: int = tick_micros

        # Bids keyed by -price_ticks so index 0 is highest bid
        self._bids: SortedDict[int, _PriceLevel] = SortedDict()
        # Asks keyed by +price_ticks so index 0 is lowest ask
        self._asks: SortedDict[int, _PriceLevel] = SortedDict()

        self._orders: dict[int, Order] = {}
        self._agent_orders: dict[str, set[int]] = {}

        self._next_order_id: int = 1
        self._next_exec_id: int = 1
        self._next_event_id: int = 1
        self._timestamp: int = 0

        self._recent_fills: deque[Fill] = deque(maxlen=256)
        self._recent_events: deque[MarketEvent] = deque(maxlen=512)

    @property
    def best_bid_ticks(self) -> int | None:
        if not self._bids:
            return None
        neg_price, _ = self._bids.peekitem(0)
        return -neg_price

    @property
    def best_ask_ticks(self) -> int | None:
        if not self._asks:
            return None
        price, _ = self._asks.peekitem(0)
        return price

    @property
    def mid_ticks(self) -> float | None:
        bb = self.best_bid_ticks
        ba = self.best_ask_ticks
        if bb is not None and ba is not None:
            return 0.5 * (bb + ba)
        if bb is not None:
            return float(bb)
        if ba is not None:
            return float(ba)
        return None

    def set_timestamp(self, timestamp: int) -> None:
        if timestamp < self._timestamp:
            raise ValueError(f"Non-monotonic timestamp: {timestamp} < {self._timestamp}")
        self._timestamp = timestamp

    def submit_order(
        self,
        agent_id: str,
        side: Side,
        order_type: OrderType,
        qty: int,
        price_ticks: int = 0,
        timestamp: int | None = None,
    ) -> tuple[Order, list[Fill]]:
        """Submit an order to the CLOB and return (Order, list[Fill])."""
        if timestamp is not None:
            self.set_timestamp(timestamp)
        if qty <= 0:
            raise ValueError(f"Order qty must be positive, got {qty}")
        if order_type is not OrderType.MARKET and price_ticks <= 0:
            raise ValueError(f"Limit/IOC/POST_ONLY price_ticks must be > 0, got {price_ticks}")

        order_id = self._next_order_id
        self._next_order_id += 1

        order = Order(
            order_id=order_id,
            agent_id=agent_id,
            side=side,
            order_type=order_type,
            price_ticks=0 if order_type is OrderType.MARKET else price_ticks,
            qty=qty,
            remaining=qty,
            timestamp=self._timestamp,
            status=OrderStatus.NEW,
        )

        # POST_ONLY check: reject immediately if it would cross any resting order
        if order_type is OrderType.POST_ONLY:
            if side is Side.BUY:
                ba = self.best_ask_ticks
                if ba is not None and price_ticks >= ba:
                    order.status = OrderStatus.REJECTED
                    order.remaining = 0
                    order.reject_reason = "POST_ONLY_WOULD_CROSS_ASK"
                    return order, []
            else:
                bb = self.best_bid_ticks
                if bb is not None and price_ticks <= bb:
                    order.status = OrderStatus.REJECTED
                    order.remaining = 0
                    order.reject_reason = "POST_ONLY_WOULD_CROSS_BID"
                    return order, []

        fills: list[Fill] = []
        if order_type is not OrderType.POST_ONLY:
            fills = self._match(order)

        if order.remaining > 0:
            if order_type in (OrderType.LIMIT, OrderType.POST_ONLY):
                self._rest_order(order)
            else:
                # MARKET or IOC unfilled remainder is cancelled
                order.status = (
                    OrderStatus.PARTIALLY_FILLED if fills else OrderStatus.CANCELLED
                )
                order.remaining = 0
        else:
            order.status = OrderStatus.FILLED

        return order, fills

    def cancel_order(self, order_id: int) -> bool:
        """Cancel an active resting order in O(1) amortized time."""
        order = self._orders.get(order_id)
        if order is None or not order.is_active:
            return False

        cancelled_qty = order.remaining
        book = self._bids if order.side is Side.BUY else self._asks
        key = -order.price_ticks if order.side is Side.BUY else order.price_ticks

        level = book.get(key)
        if level is not None:
            level.total_qty -= cancelled_qty
            level.active_count -= 1
            if level.active_count <= 0 or level.total_qty <= 0:
                del book[key]

        order.remaining = 0
        order.status = OrderStatus.CANCELLED

        agent_set = self._agent_orders.get(order.agent_id)
        if agent_set is not None:
            agent_set.discard(order_id)

        self._emit_event("CANCEL", order.side, order.price_ticks, cancelled_qty, order.agent_id)
        return True

    def _emit_event(
        self,
        event_type: str,
        side: Side,
        price_ticks: int,
        qty: int,
        agent_id: str,
    ) -> None:
        eid = self._next_event_id
        self._next_event_id += 1
        self._recent_events.append(
            MarketEvent(
                timestamp=self._timestamp,
                event_type=event_type,
                side=side,
                price_ticks=price_ticks,
                qty=qty,
                agent_id=agent_id,
                event_id=eid,
            )
        )

    def cancel_all(self, agent_id: str) -> int:
        """Cancel all active orders belonging to agent_id. Returns count cancelled."""
        order_ids = list(self._agent_orders.get(agent_id, ()))
        cancelled = 0
        for oid in order_ids:
            if self.cancel_order(oid):
                cancelled += 1
        return cancelled

    def _match(self, incoming: Order) -> list[Fill]:
        """Match incoming aggressive order against opposing side with Self-Trade Prevention."""
        fills: list[Fill] = []
        opp_book = self._asks if incoming.side is Side.BUY else self._bids

        while incoming.remaining > 0 and opp_book:
            best_key, level = opp_book.peekitem(0)
            level_price = level.price_ticks

            if incoming.order_type is not OrderType.MARKET:
                if incoming.side is Side.BUY and level_price > incoming.price_ticks:
                    break
                if incoming.side is Side.SELL and level_price < incoming.price_ticks:
                    break

            while incoming.remaining > 0 and level.orders:
                resting = level.orders[0]
                if not resting.is_active:
                    level.orders.popleft()
                    continue

                # Self-Trade Prevention (STP): cancel resting order of same agent
                if resting.agent_id == incoming.agent_id:
                    level.orders.popleft()
                    stp_qty = resting.remaining
                    level.total_qty -= stp_qty
                    level.active_count -= 1
                    resting.remaining = 0
                    resting.status = OrderStatus.CANCELLED
                    agent_set = self._agent_orders.get(resting.agent_id)
                    if agent_set is not None:
                        agent_set.discard(resting.order_id)
                    continue

                trade_qty = min(incoming.remaining, resting.remaining)
                exec_id = self._next_exec_id
                self._next_exec_id += 1

                notional_micros = level_price * self.tick_micros * trade_qty
                maker_fee = compute_fee_micros(notional_micros, self.maker_fee_ppm)
                taker_fee = compute_fee_micros(notional_micros, self.taker_fee_ppm)

                fill = Fill(
                    exec_id=exec_id,
                    timestamp=self._timestamp,
                    price_ticks=level_price,
                    qty=trade_qty,
                    maker_order_id=resting.order_id,
                    taker_order_id=incoming.order_id,
                    maker_agent_id=resting.agent_id,
                    taker_agent_id=incoming.agent_id,
                    aggressor_side=incoming.side,
                    maker_fee_micros=maker_fee,
                    taker_fee_micros=taker_fee,
                )
                fills.append(fill)
                self._recent_fills.append(fill)
                self._emit_event("TRADE", incoming.side, level_price, trade_qty, incoming.agent_id)

                incoming.remaining -= trade_qty
                resting.remaining -= trade_qty
                level.total_qty -= trade_qty

                if resting.remaining == 0:
                    resting.status = OrderStatus.FILLED
                    level.orders.popleft()
                    level.active_count -= 1
                    agent_set = self._agent_orders.get(resting.agent_id)
                    if agent_set is not None:
                        agent_set.discard(resting.order_id)
                else:
                    resting.status = OrderStatus.PARTIALLY_FILLED

            if level.active_count <= 0 or level.total_qty <= 0:
                del opp_book[best_key]

        if fills and incoming.remaining > 0:
            incoming.status = OrderStatus.PARTIALLY_FILLED
        return fills

    def _rest_order(self, order: Order) -> None:
        """Insert a non-crossing limit order into the passive book."""
        if order.status is OrderStatus.NEW:
            order.status = OrderStatus.OPEN

        book = self._bids if order.side is Side.BUY else self._asks
        key = -order.price_ticks if order.side is Side.BUY else order.price_ticks

        level = book.get(key)
        if level is None:
            level = _PriceLevel(price_ticks=order.price_ticks)
            book[key] = level

        level.orders.append(order)
        level.total_qty += order.remaining
        level.active_count += 1

        self._orders[order.order_id] = order
        self._agent_orders.setdefault(order.agent_id, set()).add(order.order_id)

        self._emit_event("ADD", order.side, order.price_ticks, order.remaining, order.agent_id)

    def snapshot(self, depth: int = 5, max_fills: int = 50, max_events: int = 100) -> BookSnapshot:
        """Produce an immutable L2 snapshot with recent observable fills and events."""
        bids: list[BookLevel] = []
        for _, level in self._bids.items()[:depth]:
            if level.total_qty > 0:
                bids.append(
                    BookLevel(
                        price_ticks=level.price_ticks,
                        qty=level.total_qty,
                        order_count=level.active_count,
                    )
                )

        asks: list[BookLevel] = []
        for _, level in self._asks.items()[:depth]:
            if level.total_qty > 0:
                asks.append(
                    BookLevel(
                        price_ticks=level.price_ticks,
                        qty=level.total_qty,
                        order_count=level.active_count,
                    )
                )

        recent_fills = tuple(list(self._recent_fills)[-max_fills:])
        recent_events = tuple(list(self._recent_events)[-max_events:])

        return BookSnapshot(
            timestamp=self._timestamp,
            best_bid_ticks=bids[0].price_ticks if bids else None,
            best_ask_ticks=asks[0].price_ticks if asks else None,
            bids=tuple(bids),
            asks=tuple(asks),
            recent_fills=recent_fills,
            recent_events=recent_events,
        )

    def active_orders_for(self, agent_id: str) -> list[Order]:
        """Return currently active orders for an agent."""
        ids = self._agent_orders.get(agent_id, set())
        return [self._orders[oid] for oid in ids if self._orders[oid].is_active]

    def verify_invariants(self) -> None:
        """Assert strict structural invariants on the CLOB state."""
        bb = self.best_bid_ticks
        ba = self.best_ask_ticks
        if bb is not None and ba is not None and bb >= ba:
            raise AssertionError(f"Crossed book invariant violated: best_bid={bb} >= best_ask={ba}")

        for book, expected_side in ((self._bids, Side.BUY), (self._asks, Side.SELL)):
            for key, level in book.items():
                expected_price = -key if expected_side is Side.BUY else key
                if level.price_ticks != expected_price:
                    raise AssertionError("Price level key mismatch")
                active_orders = [o for o in level.orders if o.is_active]
                if len(active_orders) != level.active_count:
                    raise AssertionError("Active order count mismatch")
                if sum(o.remaining for o in active_orders) != level.total_qty:
                    raise AssertionError("Level total_qty mismatch")
                if level.total_qty <= 0:
                    raise AssertionError("Empty level retained in SortedDict")
