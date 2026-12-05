"""End-to-end tests for the Starlette tournament API and live WebSocket stream."""

import unittest

from starlette.testclient import TestClient

from src.ui.server import create_app


class TestTournamentUI(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(create_app())

    def test_health_and_scenarios_endpoints(self) -> None:
        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_sc = self.client.get("/api/scenarios")
        self.assertEqual(r_sc.status_code, 200)
        names = {s["name"] for s in r_sc.json()["scenarios"]}
        self.assertIn("mixed_adversarial_live", names)
        self.assertIn("informed_sniper_storm", names)

    def test_index_html_served(self) -> None:
        r_idx = self.client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("Yubi Market-Making Challenge", r_idx.text)

    def test_run_scenario_endpoint(self) -> None:
        r_run = self.client.post("/api/run/balanced_flow")
        self.assertEqual(r_run.status_code, 200)
        body = r_run.json()
        self.assertTrue(body["invariants_verified"])
        self.assertGreater(len(body["leaderboard"]), 1)

    def test_websocket_live_stream(self) -> None:
        with self.client.websocket_connect("/ws/tournament/balanced_flow?speed_ms=0") as ws:
            first_msg = ws.receive_json()
            self.assertEqual(first_msg["type"], "step")
            self.assertEqual(first_msg["frame"]["step"], 1)
            self.assertIn("leaderboard", first_msg["frame"])


if __name__ == "__main__":
    unittest.main()

