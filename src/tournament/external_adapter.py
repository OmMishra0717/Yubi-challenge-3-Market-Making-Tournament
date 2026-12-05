"""Networked Bonus Track tournament client adapter and dynamic bot registry."""

from __future__ import annotations

import json
from typing import Any

from src.agent.adversarial_mm import AdversarialAdaptiveMM
from src.agent.base import BaseMarketMaker
from src.competitors.baselines import (
    AggressiveUndercutterMM,
    InventorySkewMM,
    NaiveSymmetricMM,
    OBIMomentumMM,
    VanillaAvellanedaStoikovMM,
)
from src.core.math_utils import CASH_SCALE, price_to_ticks, ticks_to_price
from src.core.types import (
    AgentSnapshot,
    BookLevel,
    BookSnapshot,
    Fill,
    MarketEvent,
    QuoteDecision,
    Side,
)


def book_snapshot_from_dict(payload: dict[str, Any]) -> BookSnapshot:
    """Deserialize remote exchange L2 snapshot JSON into an internal BookSnapshot."""
    bids = tuple(
        BookLevel(
            price_ticks=int(lvl["price_ticks"])
            if "price_ticks" in lvl
            else price_to_ticks(float(lvl["price"])),
            qty=int(lvl["qty"]),
            order_count=int(lvl.get("order_count", 1)),
        )
        for lvl in payload.get("bids", [])
    )
    asks = tuple(
        BookLevel(
            price_ticks=int(lvl["price_ticks"])
            if "price_ticks" in lvl
            else price_to_ticks(float(lvl["price"])),
            qty=int(lvl["qty"]),
            order_count=int(lvl.get("order_count", 1)),
        )
        for lvl in payload.get("asks", [])
    )
    fills = tuple(
        Fill(
            exec_id=int(f["exec_id"]),
            timestamp=int(f["timestamp"]),
            price_ticks=int(f["price_ticks"])
            if "price_ticks" in f
            else price_to_ticks(float(f["price"])),
            qty=int(f["qty"]),
            maker_order_id=int(f.get("maker_order_id", 0)),
            taker_order_id=int(f.get("taker_order_id", 0)),
            maker_agent_id=str(f.get("maker_agent_id", "")),
            taker_agent_id=str(f.get("taker_agent_id", "")),
            aggressor_side=Side(str(f.get("aggressor_side", "BUY")).upper()),
            maker_fee_micros=int(f.get("maker_fee_micros", 0)),
            taker_fee_micros=int(f.get("taker_fee_micros", 0)),
        )
        for f in payload.get("recent_fills", [])
    )
    events = tuple(
        MarketEvent(
            timestamp=int(e["timestamp"]),
            event_type=str(e["event_type"]).upper(),
            side=Side(str(e["side"]).upper()),
            price_ticks=int(e["price_ticks"])
            if "price_ticks" in e
            else price_to_ticks(float(e["price"])),
            qty=int(e["qty"]),
            agent_id=str(e.get("agent_id", "")),
            event_id=int(e.get("event_id", 0)),
        )
        for e in payload.get("recent_events", [])
    )

    bb = bids[0].price_ticks if bids else None
    ba = asks[0].price_ticks if asks else None
    return BookSnapshot(
        timestamp=int(payload["timestamp"]),
        best_bid_ticks=bb,
        best_ask_ticks=ba,
        bids=bids,
        asks=asks,
        recent_fills=fills,
        recent_events=events,
    )


def agent_snapshot_from_dict(payload: dict[str, Any], default_agent_id: str) -> AgentSnapshot:
    """Deserialize private account/fill state from remote tournament server."""
    cash_micros = (
        int(payload["cash_micros"])
        if "cash_micros" in payload
        else int(round(float(payload.get("cash_dollars", 100_000.0)) * CASH_SCALE))
    )
    own_fills = tuple(
        Fill(
            exec_id=int(f["exec_id"]),
            timestamp=int(f["timestamp"]),
            price_ticks=int(f["price_ticks"])
            if "price_ticks" in f
            else price_to_ticks(float(f["price"])),
            qty=int(f["qty"]),
            maker_order_id=int(f.get("maker_order_id", 0)),
            taker_order_id=int(f.get("taker_order_id", 0)),
            maker_agent_id=str(f.get("maker_agent_id", default_agent_id)),
            taker_agent_id=str(f.get("taker_agent_id", "")),
            aggressor_side=Side(str(f.get("aggressor_side", "BUY")).upper()),
            maker_fee_micros=int(f.get("maker_fee_micros", 0)),
            taker_fee_micros=int(f.get("taker_fee_micros", 0)),
        )
        for f in payload.get("own_fills", [])
    )
    return AgentSnapshot(
        agent_id=str(payload.get("agent_id", default_agent_id)),
        inventory=int(payload.get("inventory", 0)),
        cash_micros=cash_micros,
        realized_pnl_micros=int(payload.get("realized_pnl_micros", 0)),
        fees_micros=int(payload.get("fees_micros", 0)),
        fill_count=int(payload.get("fill_count", 0)),
        volume_traded=int(payload.get("volume_traded", 0)),
        own_fills=own_fills,
    )


def quote_decision_to_dict(decision: QuoteDecision, agent_id: str) -> dict[str, Any]:
    """Serialize QuoteDecision for remote tournament server submission."""
    return {
        "agent_id": agent_id,
        "order_type": decision.order_type.value,
        "bid_ticks": decision.bid_ticks,
        "bid_price": round(ticks_to_price(decision.bid_ticks), 2) if decision.bid_ticks else None,
        "bid_qty": decision.bid_qty,
        "ask_ticks": decision.ask_ticks,
        "ask_price": round(ticks_to_price(decision.ask_ticks), 2) if decision.ask_ticks else None,
        "ask_qty": decision.ask_qty,
        "extra_bids": [
            {"price_ticks": px, "price": round(ticks_to_price(px), 2), "qty": q}
            for px, q in decision.extra_bids
        ],
        "extra_asks": [
            {"price_ticks": px, "price": round(ticks_to_price(px), 2), "qty": q}
            for px, q in decision.extra_asks
        ],
        "ioc_unwind": (
            {
                "side": decision.ioc_unwind[0].value,
                "price_ticks": decision.ioc_unwind[1],
                "qty": decision.ioc_unwind[2],
            }
            if decision.ioc_unwind is not None
            else None
        ),
        "reason": decision.reason,
        "telemetry": decision.telemetry,
    }


class ExternalTournamentClient:
    """WebSocket client connecting AdversarialAdaptiveMM to a remote Bonus Track server."""

    def __init__(self, agent: BaseMarketMaker | None = None) -> None:
        self.agent = agent or AdversarialAdaptiveMM()

    def handle_message(self, raw_message: str | dict[str, Any]) -> dict[str, Any] | None:
        """Process one incoming tournament message and return quote response payload."""
        msg = json.loads(raw_message) if isinstance(raw_message, str) else raw_message
        msg_type = str(msg.get("type", "tick")).lower()
        if msg_type in ("reset", "start"):
            self.agent.reset()
            return None
        if msg_type not in ("tick", "step", "book"):
            return None

        book = book_snapshot_from_dict(msg["book"])
        state = agent_snapshot_from_dict(msg.get("state", {}), self.agent.agent_id)
        decision = self.agent.on_step(book, state)
        return {
            "type": "quote",
            "timestamp": book.timestamp,
            "quote": quote_decision_to_dict(decision, self.agent.agent_id),
        }

    async def connect_and_trade(
        self,
        ws_url: str,
        auth_token: str | None = None,
        max_steps: int | None = None,
    ) -> int:
        """Connect over WebSocket to a live external exchange and stream quotes."""
        import websockets

        headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else None
        self.agent.reset()
        steps_handled = 0

        async with websockets.connect(ws_url, additional_headers=headers) as ws:
            async for raw in ws:
                resp = self.handle_message(raw)
                if resp is not None:
                    await ws.send(json.dumps(resp))
                    steps_handled += 1
                    if max_steps is not None and steps_handled >= max_steps:
                        break
        return steps_handled


class DynamicBotRegistry:
    """Registry supporting custom parameterized competitor agents in live arena rounds."""

    FACTORIES: dict[str, type[BaseMarketMaker]] = {
        "aamm": AdversarialAdaptiveMM,
        "vanilla_as": VanillaAvellanedaStoikovMM,
        "inv_skew": InventorySkewMM,
        "obi_momentum": OBIMomentumMM,
        "undercutter": AggressiveUndercutterMM,
        "naive_sym": NaiveSymmetricMM,
    }

    def __init__(self) -> None:
        self._custom_specs: list[dict[str, Any]] = []

    def register(
        self,
        strategy_type: str,
        agent_id: str,
        display_name: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if strategy_type not in self.FACTORIES:
            raise ValueError(
                f"Unknown strategy_type '{strategy_type}'. Valid: {sorted(self.FACTORIES)}"
            )
        clean_id = agent_id.strip()
        if not clean_id:
            raise ValueError("agent_id must be non-empty")
        spec = {
            "strategy_type": strategy_type,
            "agent_id": clean_id,
            "display_name": display_name.strip() or clean_id,
            "params": params or {},
        }
        # Replace if same agent_id already registered
        self._custom_specs = [s for s in self._custom_specs if s["agent_id"] != clean_id]
        self._custom_specs.append(spec)
        return spec

    def list_specs(self) -> list[dict[str, Any]]:
        return list(self._custom_specs)

    def clear(self) -> None:
        self._custom_specs.clear()

    def build_roster(self, base_agents: list[BaseMarketMaker]) -> list[BaseMarketMaker]:
        roster = list(base_agents)
        seen = {a.agent_id for a in roster}
        for spec in self._custom_specs:
            if spec["agent_id"] in seen:
                continue
            cls = self.FACTORIES[spec["strategy_type"]]
            agent = cls(
                agent_id=spec["agent_id"],
                display_name=spec["display_name"],
                **spec["params"],
            )
            roster.append(agent)
            seen.add(agent.agent_id)
        return roster

