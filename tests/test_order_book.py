"""Unit and edge-case tests for the Price-Time Priority CLOB OrderBook."""

import unittest

from src.core.types import OrderStatus, OrderType, Side
from src.exchange.order_book import OrderBook


class TestOrderBook(unittest.TestCase):
    def test_fifo_price_time_priority_and_partial_fill(self) -> None:
        book = OrderBook()
        o1, _ = book.submit_order("mm1", Side.SELL, OrderType.LIMIT, 5, 10005, timestamp=1)
        o2, _ = book.submit_order("mm2", Side.SELL, OrderType.LIMIT, 5, 10005, timestamp=2)
        o3, _ = book.submit_order("mm3", Side.SELL, OrderType.LIMIT, 5, 10003, timestamp=3)

        # Best ask must be 10003
        self.assertEqual(book.best_ask_ticks, 10003)

        # Aggressive buy of 8 lots sweeps o3 (5 @ 10003) then 3 from o1 (FIFO @ 10005)
        taker, fills = book.submit_order("taker", Side.BUY, OrderType.IOC, 8, 10006, timestamp=4)
        self.assertEqual(taker.status, OrderStatus.FILLED)
        self.assertEqual(len(fills), 2)
        self.assertEqual(fills[0].maker_agent_id, "mm3")
        self.assertEqual(fills[0].qty, 5)
        self.assertEqual(fills[0].price_ticks, 10003)
        self.assertEqual(fills[1].maker_agent_id, "mm1")
        self.assertEqual(fills[1].qty, 3)
        self.assertEqual(fills[1].price_ticks, 10005)

        self.assertEqual(o3.status, OrderStatus.FILLED)
        self.assertEqual(o1.remaining, 2)
        self.assertEqual(o1.status, OrderStatus.PARTIALLY_FILLED)
        self.assertEqual(o2.remaining, 5)
        book.verify_invariants()

    def test_post_only_rejects_crossing(self) -> None:
        book = OrderBook()
        book.submit_order("mm1", Side.SELL, OrderType.LIMIT, 10, 10002, timestamp=1)
        book.submit_order("mm1", Side.BUY, OrderType.LIMIT, 10, 9998, timestamp=2)

        bad_bid, fills = book.submit_order("mm2", Side.BUY, OrderType.POST_ONLY, 5, 10002, timestamp=3)
        self.assertEqual(bad_bid.status, OrderStatus.REJECTED)
        self.assertEqual(fills, [])

        bad_ask, fills2 = book.submit_order("mm2", Side.SELL, OrderType.POST_ONLY, 5, 9998, timestamp=4)
        self.assertEqual(bad_ask.status, OrderStatus.REJECTED)
        self.assertEqual(fills2, [])
        book.verify_invariants()

    def test_cancel_and_self_trade_prevention(self) -> None:
        book = OrderBook()
        o1, _ = book.submit_order("mm1", Side.SELL, OrderType.LIMIT, 10, 10005, timestamp=1)
        o2, _ = book.submit_order("mm1", Side.SELL, OrderType.LIMIT, 7, 10006, timestamp=2)
        self.assertTrue(book.cancel_order(o1.order_id))
        self.assertFalse(book.cancel_order(o1.order_id))
        self.assertEqual(book.best_ask_ticks, 10006)

        # Same agent submitting crossing BUY triggers STP (cancels resting o2, no fill)
        o_buy, fills = book.submit_order("mm1", Side.BUY, OrderType.LIMIT, 5, 10007, timestamp=3)
        self.assertEqual(fills, [])
        self.assertEqual(o2.status, OrderStatus.CANCELLED)
        self.assertEqual(book.best_bid_ticks, 10007)
        self.assertEqual(o_buy.remaining, 5)
        book.verify_invariants()

    def test_ioc_and_market_on_thin_book(self) -> None:
        book = OrderBook()
        book.submit_order("mm1", Side.SELL, OrderType.LIMIT, 4, 10000, timestamp=1)
        order, fills = book.submit_order("taker", Side.BUY, OrderType.MARKET, 10, timestamp=2)
        self.assertEqual(len(fills), 1)
        self.assertEqual(fills[0].qty, 4)
        self.assertEqual(order.status, OrderStatus.PARTIALLY_FILLED)
        self.assertEqual(order.remaining, 0)
        self.assertIsNone(book.best_ask_ticks)
        book.verify_invariants()


if __name__ == "__main__":
    unittest.main()

