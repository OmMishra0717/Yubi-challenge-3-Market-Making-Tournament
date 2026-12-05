"""Unit tests for VPIN, spoof detection, Kalman jump filter, and markout tracking."""

import unittest

from src.agent.adversarial_mm import AdversarialAdaptiveMM
from src.agent.estimators import KalmanFairValueFilter
from src.agent.toxicity import ToxicityMonitor
from src.core.types import BookLevel, BookSnapshot, Fill, MarketEvent, Side


class TestToxicitySignals(unittest.TestCase):
    def test_vpin_detects_one_sided_sweep_without_double_counting(self) -> None:
        mon = ToxicityMonitor(vpin_bucket_vol=10, vpin_window=4)
        fills = tuple(
            Fill(
                exec_id=i,
                timestamp=i,
                price_ticks=10000,
                qty=10,
                maker_order_id=i,
                taker_order_id=100 + i,
                maker_agent_id="mm",
                taker_agent_id="predator",
                aggressor_side=Side.BUY,
                maker_fee_micros=0,
                taker_fee_micros=0,
            )
            for i in range(1, 5)
        )
        snap = BookSnapshot(
            timestamp=4,
            best_bid_ticks=9999,
            best_ask_ticks=10001,
            bids=(BookLevel(9999, 10, 1),),
            asks=(BookLevel(10001, 10, 1),),
            recent_fills=fills,
            recent_events=(),
        )
        rep1 = mon.update(snap, (), "mm")
        self.assertAlmostEqual(rep1.vpin_buy, 1.0, places=4)
        self.assertAlmostEqual(rep1.vpin_sell, 0.0, places=4)
        self.assertEqual(rep1.new_trade_count, 4)

        # Re-passing same snapshot must yield 0 new trades (idempotent ingestion)
        rep2 = mon.update(snap, (), "mm")
        self.assertEqual(rep2.new_trade_count, 0)

    def test_spoof_filter_dampens_layered_fake_depth(self) -> None:
        aamm = AdversarialAdaptiveMM()
        events = []
        eid = 1
        for t in range(1, 15):
            events.append(MarketEvent(t, "ADD", Side.BUY, 9998, 40, "spoofer", eid))
            eid += 1
            events.append(MarketEvent(t, "CANCEL", Side.BUY, 9998, 38, "spoofer", eid))
            eid += 1

        snap = BookSnapshot(
            timestamp=15,
            best_bid_ticks=9998,
            best_ask_ticks=10002,
            bids=(BookLevel(9998, 120, 3), BookLevel(9997, 80, 2)),
            asks=(BookLevel(10002, 10, 1),),
            recent_fills=(),
            recent_events=tuple(events),
        )
        tox = aamm.toxicity.update(snap, (), aamm.agent_id)
        self.assertGreater(tox.spoof_bid, 0.5)
        self.assertLess(tox.spoof_ask, 0.25)

        clean_micro = aamm._compute_spoof_filtered_microprice(snap, tox.spoof_bid, tox.spoof_ask)
        naive_micro = aamm._compute_spoof_filtered_microprice(snap, 0.0, 0.0)
        assert clean_micro is not None and naive_micro is not None
        # Spoof-filtered microprice stays much closer to true mid (10000) than naive microprice
        self.assertLess(abs(clean_micro - 10000.0), abs(naive_micro - 10000.0))

    def test_kalman_filter_snaps_on_jump_shock(self) -> None:
        kf = KalmanFairValueFilter(base_process_var=0.25, base_meas_var=1.0, jump_z_threshold=2.5)
        for _ in range(10):
            kf.update(10000.0, realized_var_ticks=0.5)
        fair, _, alert = kf.update(10025.0, realized_var_ticks=0.5)
        self.assertGreater(alert, 0.1)
        # Rapid adaptation: moves > 15 ticks toward new regime in a single step
        self.assertGreater(fair, 10015.0)

    def test_markout_tracker_detects_adverse_selection(self) -> None:
        mon = ToxicityMonitor(markout_horizons=(2,))
        poisoned_fill = Fill(
            exec_id=1,
            timestamp=1,
            price_ticks=10000,
            qty=5,
            maker_order_id=1,
            taker_order_id=2,
            maker_agent_id="aamm",
            taker_agent_id="sniper",
            aggressor_side=Side.BUY,  # We sold on our ask at 10000
            maker_fee_micros=0,
            taker_fee_micros=0,
        )
        snap1 = BookSnapshot(1, 9999, 10001, (), (), (), ())
        mon.update(snap1, (poisoned_fill,), "aamm")

        # 2 steps later price jumped to 10010 -> our ask fill lost 10 ticks!
        snap3 = BookSnapshot(3, 10009, 10011, (), (), (), ())
        rep = mon.update(snap3, (), "aamm")
        self.assertGreater(rep.adverse_selection_ask, 0.5)
        self.assertEqual(rep.adverse_selection_bid, 0.0)


if __name__ == "__main__":
    unittest.main()

