"""Starlette HTTP + WebSocket server for the Yubi Market-Making Challenge Live UI."""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path

from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from src.agent.adversarial_mm import AdversarialAdaptiveMM
from src.competitors.baselines import build_default_competitors
from src.simulation.scenarios import SCENARIOS
from src.tournament.arena import TournamentArena
from src.tournament.external_adapter import DynamicBotRegistry

STATIC_DIR = Path(__file__).parent / "static"


def create_app() -> Starlette:
    """Create and configure the Starlette ASGI application."""
    bot_registry = DynamicBotRegistry()
    last_results: dict[str, dict[str, object]] = {}

    def _build_roster():  # type: ignore[no-untyped-def]
        return bot_registry.build_roster([AdversarialAdaptiveMM(), *build_default_competitors()])

    async def index_page(_request) -> HTMLResponse:  # type: ignore[no-untyped-def]
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(html)

    async def health_check(_request) -> JSONResponse:  # type: ignore[no-untyped-def]
        return JSONResponse({"status": "ok", "service": "yubi-adversarial-mm"})

    async def list_scenarios(_request) -> JSONResponse:  # type: ignore[no-untyped-def]
        items = [
            {
                "name": sc.name,
                "title": sc.title,
                "description": sc.description,
                "num_steps": sc.num_steps,
                "regime_switching": sc.regime_switching,
            }
            for sc in SCENARIOS.values()
        ]
        return JSONResponse({"scenarios": items, "custom_bots": bot_registry.list_specs()})

    async def register_bot(request) -> JSONResponse:  # type: ignore[no-untyped-def]
        body = await request.json()
        try:
            spec = bot_registry.register(
                strategy_type=str(body["strategy_type"]),
                agent_id=str(body["agent_id"]),
                display_name=str(body.get("display_name", body["agent_id"])),
                params=body.get("params") or {},
            )
            return JSONResponse({"registered": spec, "total_custom_bots": len(bot_registry.list_specs())})
        except (KeyError, TypeError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def run_scenario_api(request) -> JSONResponse:  # type: ignore[no-untyped-def]
        scenario_name = request.path_params["scenario_name"]
        if scenario_name not in SCENARIOS:
            return JSONResponse({"error": f"Unknown scenario: {scenario_name}"}, status_code=404)

        arena = TournamentArena(
            scenario=SCENARIOS[scenario_name],
            agents=_build_roster(),
            audit_every_step=True,
        )
        res = await asyncio.to_thread(arena.run)
        payload = res.to_dict()
        payload["pnl_histories"] = res.pnl_histories
        payload["inventory_histories"] = res.inventory_histories
        last_results[scenario_name] = payload
        return JSONResponse(payload)

    async def export_scenario_api(request) -> JSONResponse:  # type: ignore[no-untyped-def]
        scenario_name = request.path_params["scenario_name"]
        if scenario_name not in last_results:
            if scenario_name not in SCENARIOS:
                return JSONResponse({"error": f"Unknown scenario: {scenario_name}"}, status_code=404)
            arena = TournamentArena(
                scenario=SCENARIOS[scenario_name],
                agents=_build_roster(),
                audit_every_step=True,
            )
            res = await asyncio.to_thread(arena.run)
            payload = res.to_dict()
            payload["pnl_histories"] = res.pnl_histories
            last_results[scenario_name] = payload
        return JSONResponse(
            last_results[scenario_name],
            headers={
                "Content-Disposition": f'attachment; filename="{scenario_name}_report.json"'
            },
        )

    async def tournament_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        scenario_name = websocket.path_params["scenario_name"]
        if scenario_name not in SCENARIOS:
            await websocket.send_json({"type": "error", "message": f"Unknown scenario: {scenario_name}"})
            await websocket.close()
            return

        try:
            delay_s = max(0.0, min(0.5, float(websocket.query_params.get("speed_ms", "20")) / 1000.0))
        except ValueError:
            delay_s = 0.02

        arena = TournamentArena(
            scenario=SCENARIOS[scenario_name],
            agents=_build_roster(),
            audit_every_step=True,
        )
        try:
            for frame, final_res in arena.iter_steps():
                await websocket.send_json({"type": "step", "frame": dataclasses.asdict(frame)})
                if final_res is not None:
                    res_dict = final_res.to_dict()
                    last_results[scenario_name] = res_dict
                    await websocket.send_json({"type": "complete", "result": res_dict})
                if delay_s > 0:
                    await asyncio.sleep(delay_s)
        except WebSocketDisconnect:
            return

    async def championship_ws(websocket: WebSocket) -> None:
        """Stream all 6 core scenarios sequentially with cumulative Championship Points."""
        await websocket.accept()
        try:
            delay_s = max(0.0, min(0.2, float(websocket.query_params.get("speed_ms", "4")) / 1000.0))
        except ValueError:
            delay_s = 0.004

        cumulative_pnl: dict[str, float] = {}
        cumulative_points: dict[str, int] = {}
        wins: dict[str, int] = {}
        names: dict[str, str] = {}
        points_table = [10, 6, 4, 2, 1, 0]

        scenario_keys = list(SCENARIOS.keys())
        try:
            for round_idx, sc_name in enumerate(scenario_keys, start=1):
                arena = TournamentArena(
                    scenario=SCENARIOS[sc_name],
                    agents=_build_roster(),
                    audit_every_step=True,
                )
                for frame, final_res in arena.iter_steps():
                    # Emit every 4th step in championship mode for snappy multi-round streaming
                    if frame.step % 4 == 0 or final_res is not None:
                        await websocket.send_json(
                            {
                                "type": "step",
                                "round": round_idx,
                                "total_rounds": len(scenario_keys),
                                "scenario_title": SCENARIOS[sc_name].title,
                                "frame": dataclasses.asdict(frame),
                            }
                        )
                    if final_res is not None:
                        for rank_idx, m in enumerate(final_res.leaderboard):
                            names[m.agent_id] = m.display_name
                            cumulative_pnl[m.agent_id] = (
                                cumulative_pnl.get(m.agent_id, 0.0) + m.total_pnl_dollars
                            )
                            pts = points_table[rank_idx] if rank_idx < len(points_table) else 0
                            cumulative_points[m.agent_id] = cumulative_points.get(m.agent_id, 0) + pts
                            if rank_idx == 0:
                                wins[m.agent_id] = wins.get(m.agent_id, 0) + 1

                        standings = [
                            {
                                "agent_id": aid,
                                "display_name": names[aid],
                                "points": cumulative_points[aid],
                                "wins": wins.get(aid, 0),
                                "cumulative_pnl": round(cumulative_pnl[aid], 2),
                            }
                            for aid in cumulative_pnl
                        ]
                        standings.sort(
                            key=lambda r: (int(r["points"]), float(r["cumulative_pnl"])),
                            reverse=True,
                        )
                        await websocket.send_json(
                            {
                                "type": "round_complete",
                                "round": round_idx,
                                "scenario": sc_name,
                                "standings": standings,
                            }
                        )
                    if delay_s > 0:
                        await asyncio.sleep(delay_s)
            await websocket.send_json({"type": "championship_complete"})
        except WebSocketDisconnect:
            return

    routes = [
        Route("/", endpoint=index_page, methods=["GET"]),
        Route("/api/health", endpoint=health_check, methods=["GET"]),
        Route("/api/scenarios", endpoint=list_scenarios, methods=["GET"]),
        Route("/api/agents/register", endpoint=register_bot, methods=["POST"]),
        Route("/api/run/{scenario_name}", endpoint=run_scenario_api, methods=["POST"]),
        Route("/api/export/{scenario_name}", endpoint=export_scenario_api, methods=["GET"]),
        WebSocketRoute("/ws/tournament/{scenario_name}", endpoint=tournament_ws),
        WebSocketRoute("/ws/championship", endpoint=championship_ws),
    ]
    return Starlette(routes=routes)
