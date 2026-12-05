"""Head-to-head multi-agent tournament engine and full benchmark harness."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from src.agent.adversarial_mm import AdversarialAdaptiveMM
from src.agent.base import BaseMarketMaker
from src.competitors.baselines import build_default_competitors
from src.core.math_utils import ticks_to_price
from src.core.types import QuoteDecision
from src.exchange.matching_engine import MatchingEngine
from src.simulation.adversaries import AdversarialFlowEngine
from src.simulation.market_process import FundamentalProcess
from src.simulation.scenarios import SCENARIOS, ScenarioConfig, generate_random_scenario
from src.tournament.metrics import AgentMetrics, AgentTracker


@dataclass(frozen=True, slots=True)
class StepFrame:
    """Real-time frame streamed to WebSocket clients during live tournament playback."""

    step: int
    total_steps: int
    regime: str
    fundamental_price: float
    best_bid: float | None
    best_ask: float | None
    mid_price: float | None
    bids: list[dict[str, float | int]]
    asks: list[dict[str, float | int]]
    leaderboard: list[dict[str, object]]
    aamm_telemetry: dict[str, float]
    aamm_quotes: dict[str, float | int | None]


@dataclass(slots=True)
class ScenarioResult:
    """Complete result of a single multi-agent tournament scenario."""

    scenario_name: str
    scenario_title: str
    num_steps: int
    duration_ms: float
    invariants_verified: bool
    leaderboard: list[AgentMetrics]
    pnl_histories: dict[str, list[float]] = field(default_factory=dict)
    inventory_histories: dict[str, list[int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "scenario_name": self.scenario_name,
            "scenario_title": self.scenario_title,
            "num_steps": self.num_steps,
            "duration_ms": round(self.duration_ms, 2),
            "invariants_verified": self.invariants_verified,
            "leaderboard": [m.to_dict() for m in self.leaderboard],
        }


class TournamentArena:
    """Runs competing market makers head-to-head on a shared CLOB exchange."""

    def __init__(
        self,
        scenario: ScenarioConfig,
        agents: list[BaseMarketMaker] | None = None,
        initial_cash_dollars: float = 100_000.0,
        audit_every_step: bool = True,
    ) -> None:
        self.scenario = scenario
        self.agents: list[BaseMarketMaker] = agents or [
            AdversarialAdaptiveMM(),
            *build_default_competitors(),
        ]
        self.initial_cash_dollars = initial_cash_dollars
        self.audit_every_step = audit_every_step

    def iter_steps(self) -> Iterator[tuple[StepFrame, ScenarioResult | None]]:
        """Execute tournament step-by-step, yielding live UI frames and final result."""
        t_start = time.perf_counter()
        cfg = self.scenario
        engine = MatchingEngine(
            maker_fee_bps=cfg.maker_fee_bps,
            taker_fee_bps=cfg.taker_fee_bps,
        )
        fundamental = FundamentalProcess(
            initial_price=cfg.initial_price,
            base_vol=cfg.base_vol,
            jump_prob=cfg.jump_prob,
            jump_std=cfg.jump_std,
            seed=cfg.seed,
        )
        flow = AdversarialFlowEngine(engine=engine, config=cfg)

        trackers: dict[str, AgentTracker] = {}
        for ag in self.agents:
            ag.reset()
            engine.register_agent(ag.agent_id, initial_cash_dollars=self.initial_cash_dollars)
            trackers[ag.agent_id] = AgentTracker(ag.agent_id, ag.display_name)

        fundamental_ticks_series: list[int] = []
        n_agents = len(self.agents)

        for step_idx in range(1, cfg.num_steps + 1):
            shock = (
                cfg.flash_shock_pct
                if (cfg.flash_shock_step is not None and step_idx == cfg.flash_shock_step)
                else 0.0
            )
            regime_label, _, _, _ = flow.regime_for_step(step_idx)
            vol_mult = 1.6 if regime_label in ("SNIPER_STORM", "PREDATOR_SWEEP") else 1.0
            state = fundamental.step(
                vol_multiplier=vol_mult,
                external_shock_pct=shock,
                regime_label=regime_label,
            )
            fundamental_ticks_series.append(state.fundamental_ticks)

            ts = step_idx * 10
            flow.refresh_background_book(state, ts)
            flow.run_pre_quote_adversaries(state, ts + 1)

            # Rotate agent quoting order deterministically each step to eliminate queue bias
            decisions: dict[str, QuoteDecision] = {}
            latencies: dict[str, float] = {}
            for offset in range(n_agents):
                ag = self.agents[(step_idx + offset) % n_agents]
                snap_book = engine.book.snapshot(depth=5)
                snap_agent = engine.agent_snapshot(ag.agent_id, clear_fills=True)

                t0 = time.perf_counter_ns()
                decision = ag.on_step(snap_book, snap_agent)
                dt_us = (time.perf_counter_ns() - t0) / 1000.0

                decisions[ag.agent_id] = decision
                latencies[ag.agent_id] = dt_us
                engine.submit_quotes(ag.agent_id, decision, ts + 2 + offset)

            flow.run_post_quote_flow(state, ts + 2 + n_agents)

            if self.audit_every_step:
                engine.verify_conservation()

            # Record step telemetry & live leaderboard
            recent_fills = engine.all_fills[-30:]
            live_rows: list[dict[str, object]] = []
            for ag in self.agents:
                acc = engine.accounts[ag.agent_id]
                pnl = trackers[ag.agent_id].record_step(
                    step=step_idx,
                    account=acc,
                    mark_ticks=float(state.fundamental_ticks),
                    latency_us=latencies[ag.agent_id],
                    step_fills=recent_fills,
                )
                dec = decisions[ag.agent_id]
                live_rows.append(
                    {
                        "agent_id": ag.agent_id,
                        "display_name": ag.display_name,
                        "pnl_dollars": round(pnl, 2),
                        "inventory": acc.inventory,
                        "fills": acc.fill_count,
                        "volume": acc.volume_traded,
                        "bid": ticks_to_price(dec.bid_ticks) if dec.bid_ticks else None,
                        "ask": ticks_to_price(dec.ask_ticks) if dec.ask_ticks else None,
                        "reason": dec.reason,
                    }
                )
            live_rows.sort(key=lambda r: float(r["pnl_dollars"]), reverse=True)  # type: ignore[arg-type]

            book_snap = engine.book.snapshot(depth=5)
            aamm_dec = decisions.get("aamm") or next(iter(decisions.values()))

            frame = StepFrame(
                step=step_idx,
                total_steps=cfg.num_steps,
                regime=regime_label,
                fundamental_price=round(ticks_to_price(state.fundamental_ticks), 2),
                best_bid=ticks_to_price(book_snap.best_bid_ticks) if book_snap.best_bid_ticks else None,
                best_ask=ticks_to_price(book_snap.best_ask_ticks) if book_snap.best_ask_ticks else None,
                mid_price=round(ticks_to_price(int(round(book_snap.mid_ticks))), 2)
                if book_snap.mid_ticks is not None
                else None,
                bids=[
                    {"price": round(ticks_to_price(l.price_ticks), 2), "qty": l.qty}
                    for l in book_snap.bids
                ],
                asks=[
                    {"price": round(ticks_to_price(l.price_ticks), 2), "qty": l.qty}
                    for l in book_snap.asks
                ],
                leaderboard=live_rows,
                aamm_telemetry=aamm_dec.telemetry,
                aamm_quotes={
                    "bid_price": round(ticks_to_price(aamm_dec.bid_ticks), 2)
                    if aamm_dec.bid_ticks
                    else None,
                    "ask_price": round(ticks_to_price(aamm_dec.ask_ticks), 2)
                    if aamm_dec.ask_ticks
                    else None,
                    "bid_qty": aamm_dec.bid_qty,
                    "ask_qty": aamm_dec.ask_qty,
                },
            )

            final_result: ScenarioResult | None = None
            if step_idx == cfg.num_steps:
                engine.verify_conservation()
                metrics_list = [
                    trackers[ag.agent_id].finalize(
                        engine.accounts[ag.agent_id], fundamental_ticks_series
                    )
                    for ag in self.agents
                ]
                metrics_list.sort(key=lambda m: (m.total_pnl_dollars, m.sharpe_ratio), reverse=True)
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                final_result = ScenarioResult(
                    scenario_name=cfg.name,
                    scenario_title=cfg.title,
                    num_steps=cfg.num_steps,
                    duration_ms=elapsed_ms,
                    invariants_verified=True,
                    leaderboard=metrics_list,
                    pnl_histories={
                        aid: trackers[aid].pnl_series for aid in trackers
                    },
                    inventory_histories={
                        aid: trackers[aid].inventory_series for aid in trackers
                    },
                )
            yield frame, final_result

    def run(self) -> ScenarioResult:
        """Execute full tournament synchronously and return ScenarioResult."""
        result: ScenarioResult | None = None
        for _, res in self.iter_steps():
            if res is not None:
                result = res
        assert result is not None
        return result


def run_full_benchmark_suite(
    include_oos_random: int = 4,
    export_path: Path | None = Path("reports/benchmark_results.json"),
) -> dict[str, object]:
    """Run all core adversarial scenarios + out-of-sample randomized rounds."""
    scenario_list: list[ScenarioConfig] = list(SCENARIOS.values())
    for idx in range(include_oos_random):
        scenario_list.append(generate_random_scenario(seed=9000 + idx * 37, num_steps=500))

    results: list[ScenarioResult] = []
    aggregate_pnl: dict[str, float] = {}
    aggregate_wins: dict[str, int] = {}
    aggregate_sharpes: dict[str, list[float]] = {}
    aggregate_markouts: dict[str, list[float]] = {}
    agent_names: dict[str, str] = {}

    for sc in scenario_list:
        arena = TournamentArena(scenario=sc, audit_every_step=True)
        res = arena.run()
        results.append(res)

        if res.leaderboard:
            winner_id = res.leaderboard[0].agent_id
            aggregate_wins[winner_id] = aggregate_wins.get(winner_id, 0) + 1

        for m in res.leaderboard:
            agent_names[m.agent_id] = m.display_name
            aggregate_pnl[m.agent_id] = aggregate_pnl.get(m.agent_id, 0.0) + m.total_pnl_dollars
            aggregate_sharpes.setdefault(m.agent_id, []).append(m.sharpe_ratio)
            aggregate_markouts.setdefault(m.agent_id, []).append(m.avg_markout_5_ticks)

    overall_standings = []
    for aid, tot_pnl in aggregate_pnl.items():
        sharpes = aggregate_sharpes[aid]
        mos = aggregate_markouts[aid]
        overall_standings.append(
            {
                "agent_id": aid,
                "display_name": agent_names[aid],
                "total_pnl_dollars": round(tot_pnl, 2),
                "mean_sharpe": round(sum(sharpes) / len(sharpes), 3),
                "mean_markout_5_ticks": round(sum(mos) / len(mos), 4),
                "scenario_wins": aggregate_wins.get(aid, 0),
                "rounds_played": len(results),
            }
        )
    overall_standings.sort(key=lambda r: float(r["total_pnl_dollars"]), reverse=True)  # type: ignore[arg-type]

    report = {
        "total_scenarios": len(results),
        "all_invariants_verified": all(r.invariants_verified for r in results),
        "overall_leaderboard": overall_standings,
        "scenarios": [r.to_dict() for r in results],
    }

    if export_path is not None:
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report

