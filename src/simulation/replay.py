"""Historical L2 CSV tick-data replay loader and tournament backtester."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.agent.adversarial_mm import AdversarialAdaptiveMM
from src.agent.base import BaseMarketMaker
from src.competitors.baselines import build_default_competitors
from src.core.math_utils import price_to_ticks
from src.core.types import OrderType, Side
from src.exchange.matching_engine import MatchingEngine
from src.tournament.arena import ScenarioResult
from src.tournament.metrics import AgentTracker


@dataclass(frozen=True, slots=True)
class L2TickRecord:
    """Single historical L2 market observation row."""

    timestamp: int
    bid_ticks: int
    bid_qty: int
    ask_ticks: int
    ask_qty: int
    trade_ticks: int | None = None
    trade_qty: int = 0
    trade_side: Side | None = None


def load_l2_csv(path: Path) -> list[L2TickRecord]:
    """Load historical L2 snapshots & trades from a CSV file."""
    records: list[L2TickRecord] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader, start=1):
            ts = int(row.get("timestamp") or idx)
            bid_px = float(row["bid_px"])
            ask_px = float(row["ask_px"])
            bid_qty = max(1, int(float(row.get("bid_qty", 10))))
            ask_qty = max(1, int(float(row.get("ask_qty", 10))))

            trade_raw = (row.get("trade_px") or "").strip()
            t_ticks = price_to_ticks(float(trade_raw)) if trade_raw else None
            t_qty = int(float(row.get("trade_qty") or 0))
            t_side_raw = (row.get("trade_side") or "").strip().upper()
            t_side = Side(t_side_raw) if t_side_raw in ("BUY", "SELL") else None

            records.append(
                L2TickRecord(
                    timestamp=ts,
                    bid_ticks=price_to_ticks(bid_px),
                    bid_qty=bid_qty,
                    ask_ticks=price_to_ticks(ask_px),
                    ask_qty=ask_qty,
                    trade_ticks=t_ticks,
                    trade_qty=t_qty,
                    trade_side=t_side,
                )
            )
    if not records:
        raise ValueError(f"No L2 records found in {path}")
    return records


def write_sample_l2_csv(path: Path, num_steps: int = 300, seed: int = 77) -> Path:
    """Generate a realistic sample L2 CSV dataset for offline replay verification."""
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    mid = 100.00
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["timestamp", "bid_px", "bid_qty", "ask_px", "ask_qty", "trade_px", "trade_qty", "trade_side"]
        )
        for step in range(1, num_steps + 1):
            shock = 0.0
            if step == 120:
                shock = -0.35
            mid = max(20.0, mid + float(rng.normal(0.0, 0.015)) + shock)
            half = 0.02 if abs(shock) < 0.05 else 0.05
            bid_px = round(mid - half, 2)
            ask_px = round(mid + half, 2)
            bid_qty = int(rng.integers(6, 25))
            ask_qty = int(rng.integers(6, 25))
            if float(rng.random()) < 0.75:
                side = "BUY" if float(rng.random()) < 0.5 else "SELL"
                t_px = ask_px if side == "BUY" else bid_px
                t_qty = int(rng.integers(1, 8))
            else:
                side = ""
                t_px = ""
                t_qty = ""
            writer.writerow([step, f"{bid_px:.2f}", bid_qty, f"{ask_px:.2f}", ask_qty, t_px, t_qty, side])
    return path


class HistoricalReplayArena:
    """Replays historical L2 CSV data against competing market-making agents."""

    EXOGENOUS_ID = "__hist_replay_flow__"

    def __init__(
        self,
        records: list[L2TickRecord],
        agents: list[BaseMarketMaker] | None = None,
        initial_cash_dollars: float = 100_000.0,
        dataset_name: str = "historical_csv_replay",
    ) -> None:
        self.records = records
        self.agents = agents or [AdversarialAdaptiveMM(), *build_default_competitors()]
        self.initial_cash_dollars = initial_cash_dollars
        self.dataset_name = dataset_name

    def run(self) -> ScenarioResult:
        t0 = time.perf_counter()
        engine = MatchingEngine(maker_fee_bps=-0.5, taker_fee_bps=2.0)
        engine.register_agent(self.EXOGENOUS_ID, initial_cash_dollars=50_000_000.0)

        trackers: dict[str, AgentTracker] = {}
        for ag in self.agents:
            ag.reset()
            engine.register_agent(ag.agent_id, initial_cash_dollars=self.initial_cash_dollars)
            trackers[ag.agent_id] = AgentTracker(ag.agent_id, ag.display_name)

        mark_ticks_series: list[int] = []
        n_agents = len(self.agents)

        for idx, rec in enumerate(self.records):
            ts = (idx + 1) * 10
            mark_tick = (rec.bid_ticks + rec.ask_ticks) // 2
            mark_ticks_series.append(mark_tick)

            # Seed recorded L2 outer liquidity at historical BBO +/- 2 ticks
            engine.book.set_timestamp(ts)
            engine.book.cancel_all(self.EXOGENOUS_ID)
            engine.submit_order(
                self.EXOGENOUS_ID,
                Side.BUY,
                OrderType.POST_ONLY,
                rec.bid_qty,
                max(1, rec.bid_ticks - 2),
                ts,
            )
            engine.submit_order(
                self.EXOGENOUS_ID,
                Side.SELL,
                OrderType.POST_ONLY,
                rec.ask_qty,
                rec.ask_ticks + 2,
                ts,
            )

            latencies: dict[str, float] = {}
            for offset in range(n_agents):
                ag = self.agents[(idx + offset) % n_agents]
                snap_book = engine.book.snapshot(depth=5)
                snap_agent = engine.agent_snapshot(ag.agent_id, clear_fills=True)
                t_a = time.perf_counter_ns()
                dec = ag.on_step(snap_book, snap_agent)
                latencies[ag.agent_id] = (time.perf_counter_ns() - t_a) / 1000.0
                engine.submit_quotes(ag.agent_id, dec, ts + 1 + offset)

            # Replay recorded aggressive trade against the CLOB
            if rec.trade_ticks is not None and rec.trade_qty > 0 and rec.trade_side is not None:
                limit_px = (
                    rec.trade_ticks + 6 if rec.trade_side is Side.BUY else max(1, rec.trade_ticks - 6)
                )
                engine.submit_order(
                    self.EXOGENOUS_ID,
                    rec.trade_side,
                    OrderType.IOC,
                    rec.trade_qty,
                    limit_px,
                    ts + 1 + n_agents,
                )

            engine.verify_conservation()
            recent_fills = engine.all_fills[-25:]
            for ag in self.agents:
                trackers[ag.agent_id].record_step(
                    step=idx + 1,
                    account=engine.accounts[ag.agent_id],
                    mark_ticks=float(mark_tick),
                    latency_us=latencies[ag.agent_id],
                    step_fills=recent_fills,
                )

        metrics_list = [
            trackers[ag.agent_id].finalize(engine.accounts[ag.agent_id], mark_ticks_series)
            for ag in self.agents
        ]
        metrics_list.sort(key=lambda m: (m.total_pnl_dollars, m.sharpe_ratio), reverse=True)
        return ScenarioResult(
            scenario_name=self.dataset_name,
            scenario_title=f"Historical L2 Replay ({len(self.records)} ticks)",
            num_steps=len(self.records),
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            invariants_verified=True,
            leaderboard=metrics_list,
            pnl_histories={aid: trackers[aid].pnl_series for aid in trackers},
            inventory_histories={aid: trackers[aid].inventory_series for aid in trackers},
        )

