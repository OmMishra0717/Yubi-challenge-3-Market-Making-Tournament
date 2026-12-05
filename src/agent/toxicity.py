"""Real-time microstructure toxicity, VPIN, spoofing filter, and markout tracker."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from src.core.math_utils import EWMATracker, clamp
from src.core.types import BookSnapshot, Fill, Side


@dataclass(frozen=True, slots=True)
class ToxicityReport:
    """Aggregated microstructure toxicity and spoofing telemetry."""

    vpin_total: float
    vpin_buy: float
    vpin_sell: float
    spoof_bid: float
    spoof_ask: float
    adverse_selection_bid: float
    adverse_selection_ask: float
    clean_ofi: float
    sweep_burst: float
    new_trade_count: int


@dataclass(slots=True)
class _PendingMarkout:
    fill: Fill
    horizon_step: int
    evaluated: bool = False


class ToxicityMonitor:
    """Computes VPIN, L2 spoof/cancel-burst scores, OFI, and multi-horizon markout loss."""

    def __init__(
        self,
        vpin_bucket_vol: int = 24,
        vpin_window: int = 12,
        markout_horizons: tuple[int, ...] = (2, 6, 15),
    ) -> None:
        self.vpin_bucket_vol = max(5, vpin_bucket_vol)
        self.vpin_window = max(3, vpin_window)
        self.markout_horizons = markout_horizons

        self._last_seen_exec_id: int = 0
        self._last_seen_event_id: int = 0
        self._last_seen_own_exec_id: int = 0

        # Volume buckets for VPIN: (buy_vol, sell_vol)
        self._buckets: deque[tuple[int, int]] = deque(maxlen=self.vpin_window)
        self._cur_buy: int = 0
        self._cur_sell: int = 0

        # Rolling add/cancel counts per side for spoof detection
        self._event_window: deque[tuple[str, Side, int]] = deque(maxlen=80)
        self._depth_history: deque[int] = deque(maxlen=60)

        # OFI & burst intensity
        self._ofi_ewma = EWMATracker(alpha=0.28, initial_var=1.0)
        self._burst_ewma = EWMATracker(alpha=0.30, initial_var=1.0)

        # Multi-horizon markout tracking on own fills
        self._pending_markouts: deque[_PendingMarkout] = deque(maxlen=400)
        self._as_bid_ewma = EWMATracker(alpha=0.22, initial_var=0.5)
        self._as_ask_ewma = EWMATracker(alpha=0.22, initial_var=0.5)
        self.vpin_buy: float = 0.0
        self.vpin_sell: float = 0.0
        self.vpin_total: float = 0.0

    def reset(self) -> None:
        self._last_seen_exec_id = 0
        self._last_seen_event_id = 0
        self._last_seen_own_exec_id = 0
        self._buckets.clear()
        self._cur_buy = 0
        self._cur_sell = 0
        self._event_window.clear()
        self._depth_history.clear()
        self._ofi_ewma = EWMATracker(alpha=0.28, initial_var=1.0)
        self._burst_ewma = EWMATracker(alpha=0.30, initial_var=1.0)
        self._pending_markouts.clear()
        self._as_bid_ewma = EWMATracker(alpha=0.22, initial_var=0.5)
        self._as_ask_ewma = EWMATracker(alpha=0.22, initial_var=0.5)
        self.vpin_buy = 0.0
        self.vpin_sell = 0.0
        self.vpin_total = 0.0

    def update(
        self,
        book: BookSnapshot,
        own_fills: tuple[Fill, ...],
        agent_id: str,
    ) -> ToxicityReport:
        """Process newly arrived trades, L2 events, and own fills without double-counting."""
        # 1. Process new public trades -> VPIN + signed OFI + sweep burst
        signed_flow = 0
        total_new_vol = 0
        new_trades = 0
        for fill in book.recent_fills:
            if fill.exec_id <= self._last_seen_exec_id:
                continue
            self._last_seen_exec_id = fill.exec_id
            new_trades += 1
            total_new_vol += fill.qty
            if fill.aggressor_side is Side.BUY:
                signed_flow += fill.qty
                self._ingest_vpin_volume(fill.qty, is_buy=True)
            else:
                signed_flow -= fill.qty
                self._ingest_vpin_volume(fill.qty, is_buy=False)

        self._compute_vpin()
        raw_ofi = self._ofi_ewma.update(float(signed_flow))
        burst_val = self._burst_ewma.update(float(total_new_vol))
        sweep_burst = clamp((burst_val - 12.0) / 30.0, 0.0, 1.0)

        # 2. Process new L2 events -> cancel-to-add & spoof detection
        for ev in book.recent_events:
            if ev.event_id <= self._last_seen_event_id:
                continue
            self._last_seen_event_id = ev.event_id
            self._event_window.append((ev.event_type, ev.side, ev.qty))

        spoof_bid, spoof_ask = self._compute_spoof_scores(book)

        # Dampen OFI when opposite side has spoof-cancel manipulation
        clean_ofi = clamp(raw_ofi / 20.0, -1.5, 1.5)
        if spoof_bid > 0.45 and clean_ofi > 0:
            clean_ofi *= 1.0 - 0.65 * spoof_bid
        if spoof_ask > 0.45 and clean_ofi < 0:
            clean_ofi *= 1.0 - 0.65 * spoof_ask

        # 3. Process own fills for multi-horizon realized markout (adverse selection)
        for fill in own_fills:
            if fill.exec_id <= self._last_seen_own_exec_id:
                continue
            self._last_seen_own_exec_id = fill.exec_id
            for h in self.markout_horizons:
                self._pending_markouts.append(
                    _PendingMarkout(fill=fill, horizon_step=fill.timestamp + h)
                )

        mid = book.mid_ticks
        if mid is not None:
            self._evaluate_markouts(book.timestamp, mid, agent_id)

        as_bid = clamp(-self._as_bid_ewma.mean / 2.2, 0.0, 1.5) if self._as_bid_ewma.count > 0 else 0.0
        as_ask = clamp(-self._as_ask_ewma.mean / 2.2, 0.0, 1.5) if self._as_ask_ewma.count > 0 else 0.0

        return ToxicityReport(
            vpin_total=self.vpin_total,
            vpin_buy=self.vpin_buy,
            vpin_sell=self.vpin_sell,
            spoof_bid=spoof_bid,
            spoof_ask=spoof_ask,
            adverse_selection_bid=as_bid,
            adverse_selection_ask=as_ask,
            clean_ofi=clean_ofi,
            sweep_burst=sweep_burst,
            new_trade_count=new_trades,
        )

    def _ingest_vpin_volume(self, qty: int, is_buy: bool) -> None:
        rem = qty
        while rem > 0:
            used = self._cur_buy + self._cur_sell
            space = self.vpin_bucket_vol - used
            take = min(rem, space)
            if is_buy:
                self._cur_buy += take
            else:
                self._cur_sell += take
            rem -= take
            if self._cur_buy + self._cur_sell >= self.vpin_bucket_vol:
                self._buckets.append((self._cur_buy, self._cur_sell))
                self._cur_buy = 0
                self._cur_sell = 0

    def _compute_vpin(self) -> None:
        if not self._buckets:
            # Partial bucket early warmup estimate
            tot = self._cur_buy + self._cur_sell
            if tot > 0:
                self.vpin_buy = clamp((self._cur_buy - self._cur_sell) / tot, 0.0, 1.0)
                self.vpin_sell = clamp((self._cur_sell - self._cur_buy) / tot, 0.0, 1.0)
                self.vpin_total = abs(self._cur_buy - self._cur_sell) / tot
            return

        tot_vol = sum(b + s for b, s in self._buckets)
        if tot_vol <= 0:
            return
        imbal_sum = sum(abs(b - s) for b, s in self._buckets)
        buy_excess = sum(max(0, b - s) for b, s in self._buckets)
        sell_excess = sum(max(0, s - b) for b, s in self._buckets)

        self.vpin_total = clamp(imbal_sum / tot_vol, 0.0, 1.0)
        self.vpin_buy = clamp(buy_excess / tot_vol, 0.0, 1.0)
        self.vpin_sell = clamp(sell_excess / tot_vol, 0.0, 1.0)

    def _compute_spoof_scores(self, book: BookSnapshot) -> tuple[float, float]:
        bid_add_qty = 0
        bid_cancel_qty = 0
        ask_add_qty = 0
        ask_cancel_qty = 0
        for ev_type, side, qty in self._event_window:
            if side is Side.BUY:
                if ev_type == "ADD":
                    bid_add_qty += qty
                elif ev_type == "CANCEL":
                    bid_cancel_qty += qty
            else:
                if ev_type == "ADD":
                    ask_add_qty += qty
                elif ev_type == "CANCEL":
                    ask_cancel_qty += qty

        bid_cancel_ratio = bid_cancel_qty / max(1, bid_add_qty)
        ask_cancel_ratio = ask_cancel_qty / max(1, ask_add_qty)

        # Depth concentration anomaly on levels 1..3
        bid_top3 = sum(lvl.qty for lvl in book.bids[:3])
        ask_top3 = sum(lvl.qty for lvl in book.asks[:3])
        self._depth_history.append(max(1, min(bid_top3, ask_top3)))
        sorted_hist = sorted(self._depth_history)
        med_depth = sorted_hist[len(sorted_hist) // 2] if sorted_hist else 20

        bid_spike = clamp((bid_top3 / max(10.0, float(med_depth)) - 1.8) / 2.2, 0.0, 1.0)
        ask_spike = clamp((ask_top3 / max(10.0, float(med_depth)) - 1.8) / 2.2, 0.0, 1.0)

        # Spoof signal fires when large depth appears alongside abnormal cancellation history
        spoof_bid = clamp(
            0.55 * clamp((bid_cancel_ratio - 0.55) / 0.45, 0.0, 1.0) + 0.45 * bid_spike,
            0.0,
            1.0,
        )
        spoof_ask = clamp(
            0.55 * clamp((ask_cancel_ratio - 0.55) / 0.45, 0.0, 1.0) + 0.45 * ask_spike,
            0.0,
            1.0,
        )
        return spoof_bid, spoof_ask

    def _evaluate_markouts(self, current_ts: int, current_mid: float, agent_id: str) -> None:
        while self._pending_markouts and self._pending_markouts[0].horizon_step <= current_ts:
            item = self._pending_markouts.popleft()
            f = item.fill
            if f.maker_agent_id == agent_id:
                our_side = f.aggressor_side.opposite
            elif f.taker_agent_id == agent_id:
                our_side = f.aggressor_side
            else:
                continue

            markout = our_side.sign * (current_mid - float(f.price_ticks))
            if our_side is Side.BUY:
                self._as_bid_ewma.update(markout)
            else:
                self._as_ask_ewma.update(markout)

