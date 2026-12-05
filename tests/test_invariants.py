"""Empirical invariant verification tests: conservation, determinism, risk bounds."""

import unittest

import numpy as np

from src.agent.adversarial_mm import AdversarialAdaptiveMM
from src.agent.risk_guard import RiskConfig, RiskGuard
from src.core.types import BookSnapshot, OrderType, Side
from src.exchange.matching_engine import MatchingEngine
from src.simulation.scenarios import SCENARIOS
from src.tournament.arena import TournamentArena


class TestSystemInvariants(unittest.TestCase):
    def test_exact_cash_and_inventory_conservation_under_random_flow(self) -> None:
        rng = np.random.default_rng(12345)
        engine = MatchingEngine(maker_fee_bps=-0.5, taker_fee_bps=2.0)
        agents = [f"ag_{i}" for i in range(6)]
        for a in agents:
            engine.register_agent(a, initial_cash_dollars=100_000.0)

        seen_exec_ids: set[int] = set()
        for step in range(1, 501):
            ag = agents[int(rng.integers(0, len(agents)))]
            side = Side.BUY if rng.random() < 0.5 else Side.SELL
            otype = OrderType(rng.choice(["LIMIT", "IOC", "POST_ONLY", "MARKET"]))
            qty = int(rng.integers(1, 15))
            px = int(rng.integers(9980, 10020)) if otype is not OrderType.MARKET else 0

            if rng.random() < 0.12:
                engine.book.cancel_all(ag)

            _, fills = engine.submit_order(ag, side, otype, qty, px, timestamp=step)
            for f in fills:
                self.assertNotIn(f.exec_id, seen_exec_ids)
                seen_exec_ids.add(f.exec_id)
                self.assertNotEqual(f.maker_agent_id, f.taker_agent_id)

            engine.verify_conservation()

    def test_risk_guard_enforces_inventory_non_crossed_and_circuit_breaker(self) -> None:
        cfg = RiskConfig(max_inventory=10, max_drawdown_dollars=100.0, cooldown_steps=5)
        guard = RiskGuard(cfg)
        snap = BookSnapshot(
            timestamp=1,
            best_bid_ticks=9995,
            best_ask_ticks=10005,
            bids=(),
            asks=(),
            recent_fills=(),
            recent_events=(),
        )

        # At +max_inventory, bid must be suppressed
        q1 = guard.sanitize(10000, 5, 10004, 5, inventory=10, book=snap, circuit_breaker=False)
        self.assertIsNone(q1.bid_ticks)
        self.assertEqual(q1.bid_qty, 0)
        self.assertEqual(q1.ask_qty, 5)

        # At -max_inventory, ask must be suppressed
        q2 = guard.sanitize(10000, 5, 10004, 5, inventory=-10, book=snap, circuit_breaker=False)
        self.assertIsNone(q2.ask_ticks)
        self.assertEqual(q2.ask_qty, 0)
        self.assertEqual(q2.bid_qty, 5)

        # Crossed input quotes must be repaired to strictly non-crossed
        q3 = guard.sanitize(10003, 5, 10001, 5, inventory=0, book=snap, circuit_breaker=False)
        self.assertIsNotNone(q3.bid_ticks)
        self.assertIsNotNone(q3.ask_ticks)
        self.assertLess(q3.bid_ticks, q3.ask_ticks)  # type: ignore[arg-type]

        # Drawdown triggers circuit breaker unwind-only mode ($100,000 -> $99,850 equity)
        guard.update_equity(100_000_000_000, 0, 10000.0)
        cb = guard.update_equity(99_350_000_000, 5, 10000.0)
        self.assertTrue(cb)
        q4 = guard.sanitize(9999, 5, 10002, 5, inventory=5, book=snap, circuit_breaker=cb)
        self.assertIsNone(q4.bid_ticks)
        self.assertEqual(q4.reason, "CIRCUIT_BREAKER_UNWIND")

    def test_deterministic_seed_reproducibility(self) -> None:
        sc = SCENARIOS["balanced_flow"]
        res1 = TournamentArena(sc, audit_every_step=True).run()
        res2 = TournamentArena(sc, audit_every_step=True).run()

        def strip_timing(d: dict[str, object]) -> dict[str, object]:
            return {k: v for k, v in d.items() if not k.endswith("_latency_us")}

        self.assertEqual(
            [strip_timing(m.to_dict()) for m in res1.leaderboard],
            [strip_timing(m.to_dict()) for m in res2.leaderboard],
        )
        self.assertEqual(res1.pnl_histories, res2.pnl_histories)
        self.assertTrue(res1.invariants_verified)

    def test_aamm_never_produces_nan_or_breaches_inventory(self) -> None:
        aamm = AdversarialAdaptiveMM(risk_config=RiskConfig(max_inventory=25))
        arena = TournamentArena(
            scenario=SCENARIOS["flash_crash_cascade"],
            agents=[aamm],
            audit_every_step=True,
        )
        res = arena.run()
        m = res.leaderboard[0]
        self.assertLessEqual(m.max_abs_inventory, 25)
        self.assertTrue(res.invariants_verified)


if __name__ == "__main__":
    unittest.main()
