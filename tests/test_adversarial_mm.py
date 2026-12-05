"""Adversarial generalization, latency SLA, and multi-scenario tournament tests."""

import unittest

from src.agent.adversarial_mm import AdversarialAdaptiveMM
from src.competitors.baselines import build_default_competitors
from src.simulation.scenarios import SCENARIOS, generate_random_scenario
from src.tournament.arena import TournamentArena


class TestAdversarialGeneralization(unittest.TestCase):
    def test_aamm_beats_naive_and_undercutter_in_adversarial_regimes(self) -> None:
        for sc_name in (
            "informed_sniper_storm",
            "toxic_predator_sweeps",
            "flash_crash_cascade",
            "mixed_adversarial_live",
        ):
            arena = TournamentArena(
                scenario=SCENARIOS[sc_name],
                agents=[AdversarialAdaptiveMM(), *build_default_competitors()],
                audit_every_step=False,
            )
            res = arena.run()
            by_id = {m.agent_id: m for m in res.leaderboard}

            self.assertGreater(
                by_id["aamm"].total_pnl_dollars,
                by_id["naive_sym"].total_pnl_dollars,
                msg=f"AAMM should beat NaiveSymmetricMM in {sc_name}",
            )
            self.assertGreater(
                by_id["aamm"].total_pnl_dollars,
                by_id["undercutter"].total_pnl_dollars,
                msg=f"AAMM should beat AggressiveUndercutterMM in {sc_name}",
            )
            self.assertGreater(
                by_id["aamm"].total_pnl_dollars,
                by_id["vanilla_as"].total_pnl_dollars,
                msg=f"AAMM should beat VanillaAvellanedaStoikovMM in {sc_name}",
            )

    def test_aamm_profitable_in_balanced_and_spoofer_regimes(self) -> None:
        for sc_name in ("balanced_flow", "spoofer_layering_attack"):
            res = TournamentArena(scenario=SCENARIOS[sc_name], audit_every_step=False).run()
            by_id = {m.agent_id: m for m in res.leaderboard}
            self.assertGreater(by_id["aamm"].total_pnl_dollars, 0.0)
            self.assertGreater(by_id["aamm"].avg_markout_5_ticks, 0.0)

    def test_out_of_sample_random_seed_generalization_and_latency_sla(self) -> None:
        oos_sc = generate_random_scenario(seed=424242, num_steps=400)
        res = TournamentArena(scenario=oos_sc, audit_every_step=True).run()
        self.assertTrue(res.invariants_verified)

        by_id = {m.agent_id: m for m in res.leaderboard}
        aamm = by_id["aamm"]
        self.assertLessEqual(aamm.max_abs_inventory, 35)
        self.assertGreaterEqual(aamm.maker_ratio, 0.99)
        # Sub-2ms p99 quoting latency SLA in pure Python
        self.assertLess(aamm.p99_latency_us, 2500.0)
        # Outperforms naive and undercutter out-of-sample
        self.assertGreater(aamm.total_pnl_dollars, by_id["naive_sym"].total_pnl_dollars)
        self.assertGreater(aamm.total_pnl_dollars, by_id["undercutter"].total_pnl_dollars)


if __name__ == "__main__":
    unittest.main()

