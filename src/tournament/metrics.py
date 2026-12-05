"""Quantitative performance, adverse-selection markout, and latency profiling metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from src.core.math_utils import micros_to_dollars
from src.core.types import Fill, Side
from src.exchange.matching_engine import AgentAccount


@dataclass(frozen=True, slots=True)
class AgentMetrics:
    """Summary risk, PnL, toxicity, and latency metrics for one agent in a round."""

    agent_id: str
    display_name: str
    total_pnl_dollars: float
    realized_pnl_dollars: float
    fees_dollars: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_dollars: float
    calmar_ratio: float
    fill_count: int
    volume_traded: int
    maker_ratio: float
    max_abs_inventory: int
    avg_abs_inventory: float
    avg_markout_5_ticks: float
    adverse_fill_pct: float
    p50_latency_us: float
    p95_latency_us: float
    p99_latency_us: float

    def to_dict(self) -> dict[str, object]:
        return {
            "agent_id": self.agent_id,
            "display_name": self.display_name,
            "total_pnl_dollars": round(self.total_pnl_dollars, 2),
            "realized_pnl_dollars": round(self.realized_pnl_dollars, 2),
            "fees_dollars": round(self.fees_dollars, 2),
            "sharpe_ratio": round(self.sharpe_ratio, 3),
            "sortino_ratio": round(self.sortino_ratio, 3),
            "max_drawdown_dollars": round(self.max_drawdown_dollars, 2),
            "calmar_ratio": round(self.calmar_ratio, 3),
            "fill_count": self.fill_count,
            "volume_traded": self.volume_traded,
            "maker_ratio": round(self.maker_ratio, 4),
            "max_abs_inventory": self.max_abs_inventory,
            "avg_abs_inventory": round(self.avg_abs_inventory, 2),
            "avg_markout_5_ticks": round(self.avg_markout_5_ticks, 4),
            "adverse_fill_pct": round(self.adverse_fill_pct, 4),
            "p50_latency_us": round(self.p50_latency_us, 1),
            "p95_latency_us": round(self.p95_latency_us, 1),
            "p99_latency_us": round(self.p99_latency_us, 1),
        }


@dataclass(slots=True)
class AgentTracker:
    """Collects per-step trajectories for an agent during a tournament run."""

    agent_id: str
    display_name: str
    pnl_series: list[float] = field(default_factory=list)
    inventory_series: list[int] = field(default_factory=list)
    latencies_us: list[float] = field(default_factory=list)
    fills_recorded: list[tuple[int, Side, int]] = field(default_factory=list)  # (step, side, px)
    _seen_exec_ids: set[int] = field(default_factory=set)

    def record_step(
        self,
        step: int,
        account: AgentAccount,
        mark_ticks: float,
        latency_us: float,
        step_fills: list[Fill],
    ) -> float:
        pnl = account.pnl_dollars(mark_ticks)
        self.pnl_series.append(pnl)
        self.inventory_series.append(account.inventory)
        self.latencies_us.append(latency_us)

        for f in step_fills:
            if f.exec_id in self._seen_exec_ids:
                continue
            if f.maker_agent_id == self.agent_id:
                self._seen_exec_ids.add(f.exec_id)
                self.fills_recorded.append((step, f.aggressor_side.opposite, f.price_ticks))
            elif f.taker_agent_id == self.agent_id:
                self._seen_exec_ids.add(f.exec_id)
                self.fills_recorded.append((step, f.aggressor_side, f.price_ticks))

        return pnl

    def finalize(self, account: AgentAccount, fundamental_ticks_series: list[int]) -> AgentMetrics:
        pnl_arr = np.asarray(self.pnl_series, dtype=np.float64)
        if len(pnl_arr) > 1:
            rets = np.diff(pnl_arr)
            mean_r = float(np.mean(rets))
            std_r = float(np.std(rets, ddof=1))
            scale = math.sqrt(len(rets))
            sharpe = (mean_r / std_r) * scale if std_r > 1e-9 else 0.0

            downside = rets[rets < 0.0]
            down_std = float(np.sqrt(np.mean(downside * downside))) if len(downside) > 0 else 0.0
            sortino = (mean_r / down_std) * scale if down_std > 1e-9 else (sharpe if mean_r > 0 else 0.0)

            running_peak = np.maximum.accumulate(np.insert(pnl_arr, 0, 0.0))
            drawdowns = running_peak[1:] - pnl_arr
            max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0
        else:
            sharpe = 0.0
            sortino = 0.0
            max_dd = 0.0

        total_pnl = float(pnl_arr[-1]) if len(pnl_arr) > 0 else 0.0
        calmar = total_pnl / max(1.0, max_dd)

        inv_arr = np.abs(np.asarray(self.inventory_series, dtype=np.float64))
        max_inv = int(np.max(inv_arr)) if len(inv_arr) > 0 else 0
        avg_inv = float(np.mean(inv_arr)) if len(inv_arr) > 0 else 0.0

        # Compute 5-step post-fill markout vs latent fundamental
        markouts: list[float] = []
        n_steps = len(fundamental_ticks_series)
        for fill_step, our_side, fill_px in self.fills_recorded:
            target_idx = min(n_steps - 1, fill_step + 4)  # 0-indexed step + 5 horizon
            if 0 <= target_idx < n_steps:
                future_s = float(fundamental_ticks_series[target_idx])
                mo = our_side.sign * (future_s - float(fill_px))
                markouts.append(mo)

        avg_mo = float(np.mean(markouts)) if markouts else 0.0
        adverse_pct = (
            float(sum(1 for m in markouts if m < 0.0) / len(markouts))
            if markouts
            else 0.0
        )

        lat_arr = np.asarray(self.latencies_us, dtype=np.float64)
        p50 = float(np.percentile(lat_arr, 50)) if len(lat_arr) > 0 else 0.0
        p95 = float(np.percentile(lat_arr, 95)) if len(lat_arr) > 0 else 0.0
        p99 = float(np.percentile(lat_arr, 99)) if len(lat_arr) > 0 else 0.0

        maker_ratio = (
            account.maker_volume / account.volume_traded
            if account.volume_traded > 0
            else 1.0
        )

        return AgentMetrics(
            agent_id=self.agent_id,
            display_name=self.display_name,
            total_pnl_dollars=total_pnl,
            realized_pnl_dollars=micros_to_dollars(account.realized_pnl_micros),
            fees_dollars=micros_to_dollars(account.fees_micros),
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown_dollars=max_dd,
            calmar_ratio=calmar,
            fill_count=account.fill_count,
            volume_traded=account.volume_traded,
            maker_ratio=maker_ratio,
            max_abs_inventory=max_inv,
            avg_abs_inventory=avg_inv,
            avg_markout_5_ticks=avg_mo,
            adverse_fill_pct=adverse_pct,
            p50_latency_us=p50,
            p95_latency_us=p95,
            p99_latency_us=p99,
        )

