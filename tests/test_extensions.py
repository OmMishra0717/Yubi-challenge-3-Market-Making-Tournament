"""Tests for queue-position preservation, multi-tier quoting, IOC unwind, replay, and remote client."""

import tempfile
import unittest
from pathlib import Path

from starlette.testclient import TestClient

from src.agent.risk_guard import RiskConfig, RiskGuard
from src.core.types import BookLevel, BookSnapshot, OrderType, QuoteDecision, Side
from src.exchange.matching_engine import MatchingEngine
from src.simulation.replay import HistoricalReplayArena, load_l2_csv, write_sample_l2_csv
from src.tournament.external_adapter import DynamicBotRegistry, ExternalTournamentClient
from src.ui.server import create_app


class TestExtensions(unittest.TestCase):
    def test_queue_position_preservation_and_multitier_ioc_unwind(self) -> None:
        engine = MatchingEngine()
        engine.register_agent("mm1")
        engine.register_agent("mm2")
        engine.register_agent("taker")

        # mm1 posts bid @ 10000 (qty 5) + extra tier @ 9998 (qty 4)
        dec1 = QuoteDecision(
            bid_ticks=10000,
            bid_qty=5,
            ask_ticks=10004,
            ask_qty=5,
            extra_bids=((9998, 4),),
            extra_asks=((10006, 4),),
        )
        o_first, _ = engine.submit_quotes("mm1", dec1, timestamp=1)
        first_bid_id = [o.order_id for o in o_first if o.side is Side.BUY and o.price_ticks == 10000][0]

        # mm2 joins same bid level @ 10000 (qty 5) behind mm1
        engine.submit_quotes("mm2", QuoteDecision(10000, 5, 10004, 5), timestamp=2)

        # mm1 re-submits identical bid @ 10000 (qty 5): MUST preserve first_bid_id FIFO priority!
        engine.submit_quotes("mm1", dec1, timestamp=3)
        bids_10000 = [
            o for o in engine.book.active_orders_for("mm1") if o.side is Side.BUY and o.price_ticks == 10000
        ]
        self.assertEqual(len(bids_10000), 1)
        self.assertEqual(bids_10000[0].order_id, first_bid_id)

        # Taker sells 5 @ 10000 -> must fill mm1 first, preserving FIFO priority
        _, fills = engine.submit_order("taker", Side.SELL, OrderType.IOC, 5, 10000, timestamp=4)
        self.assertEqual(len(fills), 1)
        self.assertEqual(fills[0].maker_agent_id, "mm1")
        self.assertEqual(engine.accounts["mm1"].inventory, 5)

        # mm1 triggers IOC unwind of 3 lots against mm2's bid @ 10000
        unwind_dec = QuoteDecision(
            bid_ticks=None,
            bid_qty=0,
            ask_ticks=10004,
            ask_qty=5,
            ioc_unwind=(Side.SELL, 10000, 3),
        )
        engine.submit_quotes("mm1", unwind_dec, timestamp=5)
        self.assertEqual(engine.accounts["mm1"].inventory, 2)
        engine.verify_conservation()

    def test_risk_guard_sanitizes_multitier_and_circuit_breaker_ioc(self) -> None:
        guard = RiskGuard(RiskConfig(max_inventory=20, max_drawdown_dollars=50.0))
        snap = BookSnapshot(1, 9998, 10002, (BookLevel(9998, 5, 1),), (BookLevel(10002, 5, 1),), (), ())
        guard.update_equity(100_000_000_000, 0, 10000.0)
        cb = guard.update_equity(99_000_000_000, 8, 10000.0)
        self.assertTrue(cb)

        dec = guard.sanitize(
            bid_ticks=9999,
            bid_qty=5,
            ask_ticks=10001,
            ask_qty=5,
            inventory=8,
            book=snap,
            circuit_breaker=cb,
            extra_bids=((9997, 4),),
            extra_asks=((10005, 4),),
        )
        self.assertIsNone(dec.bid_ticks)
        self.assertEqual(dec.extra_bids, ())
        self.assertIsNotNone(dec.ioc_unwind)
        self.assertEqual(dec.ioc_unwind[0], Side.SELL)  # type: ignore[index]

    def test_historical_l2_csv_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample_l2.csv"
            write_sample_l2_csv(csv_path, num_steps=120, seed=55)
            records = load_l2_csv(csv_path)
            self.assertEqual(len(records), 120)

            res = HistoricalReplayArena(records=records).run()
            self.assertTrue(res.invariants_verified)
            self.assertEqual(res.num_steps, 120)
            self.assertGreaterEqual(len(res.leaderboard), 6)

    def test_external_tournament_client_protocol(self) -> None:
        client = ExternalTournamentClient()
        self.assertIsNone(client.handle_message({"type": "reset"}))

        tick_msg = {
            "type": "tick",
            "book": {
                "timestamp": 1,
                "bids": [{"price": 99.98, "qty": 10}],
                "asks": [{"price": 100.02, "qty": 10}],
                "recent_fills": [],
                "recent_events": [],
            },
            "state": {"agent_id": "aamm", "inventory": 0, "cash_dollars": 100000.0, "own_fills": []},
        }
        resp = client.handle_message(tick_msg)
        self.assertIsNotNone(resp)
        assert resp is not None
        self.assertEqual(resp["type"], "quote")
        q = resp["quote"]
        self.assertLess(q["bid_ticks"], q["ask_ticks"])

    def test_dynamic_bot_registration_export_and_championship_ws(self) -> None:
        reg = DynamicBotRegistry()
        spec = reg.register("vanilla_as", "custom_as", "Custom AS Rival", {"gamma": 0.12})
        self.assertEqual(spec["agent_id"], "custom_as")

        client = TestClient(create_app())
        r_reg = client.post(
            "/api/agents/register",
            json={"strategy_type": "naive_sym", "agent_id": "guest_bot", "display_name": "Guest Bot"},
        )
        self.assertEqual(r_reg.status_code, 200)

        r_exp = client.get("/api/export/balanced_flow")
        self.assertEqual(r_exp.status_code, 200)
        self.assertIn("attachment", r_exp.headers.get("content-disposition", ""))
        ids = {m["agent_id"] for m in r_exp.json()["leaderboard"]}
        self.assertIn("guest_bot", ids)

        with client.websocket_connect("/ws/championship?speed_ms=0") as ws:
            msg = ws.receive_json()
            self.assertEqual(msg["type"], "step")
            self.assertEqual(msg["round"], 1)


if __name__ == "__main__":
    unittest.main()

