from __future__ import annotations

import json
import random
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from ofc.engine import new_hand
from ofc.state import HandPhase, PlayerId, get_player
from ofc.transitions import validate_action
from ofc_web.game import (
    DIFFICULTIES,
    HERO,
    apply_hero_action,
    bot_action,
    coach_analysis,
    match_summary,
    review_action,
    start_game,
)
from ofc_web.server import Handler


def coach_best_action(session) -> object:
    analysis = coach_analysis(session)
    best = analysis["best"]
    from ofc_analysis.action_codec import decode_action

    return decode_action({"action_type": best["action_type"], "payload": best["payload"]})


class GameSessionTests(unittest.TestCase):
    def test_difficulties_cover_four_levels(self) -> None:
        self.assertEqual(set(DIFFICULTIES), {"easy", "medium", "hard", "pro"})

    def test_start_game_deals_to_hero(self) -> None:
        session = start_game("medium", seed="test-start")
        self.assertEqual(session.difficulty, "medium")
        self.assertEqual(session.state.acting_player, HERO)
        self.assertEqual(session.state.phase, HandPhase.INITIAL_DEAL)
        hero = get_player(session.state, HERO)
        self.assertEqual(len(hero.current_private_draw), 5)

    def test_start_game_rejects_unknown_difficulty(self) -> None:
        with self.assertRaises(ValueError):
            start_game("impossible")

    def test_full_match_with_coach_actions(self) -> None:
        session = start_game("easy", seed="test-match")
        for _ in range(200):
            if len(session.hand_history) >= 2:
                break
            self.assertEqual(session.state.acting_player, HERO)
            apply_hero_action(session, coach_best_action(session))
        self.assertGreaterEqual(len(session.hand_history), 2)
        summary = match_summary(session)
        self.assertEqual(summary["hands_played"], len(session.hand_history))
        self.assertEqual(summary["opponent_total_points"], -summary["hero_total_points"])
        for hand in summary["hand_history"]:
            self.assertIn("hero_points", hand)
            self.assertIn("hero_fouled", hand)

    def test_bot_action_returns_legal_action(self) -> None:
        session = start_game("easy", seed="test-bot")
        action = bot_action(session.state, "easy", rng=random.Random(7))
        validate_action(session.state, action)

    def test_fantasyland_coach_and_set(self) -> None:
        session = start_game("medium", seed="test-fl")
        session.state = new_hand(
            button=PlayerId.PLAYER_1, seed=session.seed + ":fl", fantasyland_flags=(True, False)
        )
        self.assertEqual(session.state.phase, HandPhase.FANTASYLAND_SET)
        analysis = coach_analysis(session)
        self.assertEqual(analysis["phase"], "fantasyland_set")
        self.assertTrue(analysis["options"])
        action = coach_best_action(session)
        apply_hero_action(session, action)
        self.assertEqual(len(session.hand_history), 1)
        self.assertTrue(session.hand_history[0]["hero_fantasyland"])


class CoachReviewTests(unittest.TestCase):
    def test_review_records_matching_choice(self) -> None:
        session = start_game("medium", seed="test-review")
        analysis = coach_analysis(session)
        best = analysis["best"]
        from ofc_analysis.action_codec import decode_action

        action = decode_action({"action_type": best["action_type"], "payload": best["payload"]})
        review = review_action(session, action, analysis)
        self.assertIsNotNone(review)
        self.assertTrue(review["was_best"])
        self.assertEqual(review["ev_lost"], 0.0)
        self.assertEqual(len(session.decision_reviews), 1)

    def test_review_ignores_missing_coach(self) -> None:
        session = start_game("medium", seed="test-review-none")
        analysis = coach_analysis(session)
        best = analysis["best"]
        from ofc_analysis.action_codec import decode_action

        action = decode_action({"action_type": best["action_type"], "payload": best["payload"]})
        self.assertIsNone(review_action(session, action, None))


class GameServerRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read())

    def get(self, path: str) -> dict:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}") as response:
            return json.loads(response.read())

    def expect_error(self, path: str, payload: dict) -> str:
        data = json.dumps(payload).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(request)
        except urllib.error.HTTPError as exc:
            return json.loads(exc.read())["error"]
        raise AssertionError("expected HTTP error")

    def test_game_start_and_state_routes(self) -> None:
        result = self.post("/api/game/start", {"difficulty": "easy", "seed": "route-test"})
        session_id = result["session_id"]
        self.assertEqual(set(DIFFICULTIES), set(result["difficulties"]))
        state = result["state"]
        self.assertEqual(state["phase"], "initial_deal")
        self.assertEqual(state["acting_player"], "player_0")
        self.assertEqual(len(state["draw"]), 5)
        fetched = self.get(f"/api/game/state?session_id={session_id}")
        self.assertEqual(fetched["state"]["session_id"], session_id)
        by_post = self.post("/api/game/state", {"session_id": session_id})
        self.assertEqual(by_post["state"]["hand_number"], state["hand_number"])

    def test_game_start_rejects_unknown_difficulty(self) -> None:
        error = self.expect_error("/api/game/start", {"difficulty": "nope"})
        self.assertIn("Unsupported difficulty", error)

    def test_game_full_loop_with_coach(self) -> None:
        result = self.post("/api/game/start", {"difficulty": "medium", "seed": "route-loop"})
        state = result["state"]
        session_id = state["session_id"]
        for _ in range(200):
            if state["hands_played"] >= 1:
                break
            self.assertEqual(state["acting_player"], "player_0")
            coach = self.post("/api/game/coach", {"session_id": session_id})
            best = coach["best"]
            response = self.post(
                "/api/game/action",
                {
                    "session_id": session_id,
                    "action": {"action_type": best["action_type"], "payload": best["payload"]},
                    "coach": coach,
                },
            )
            state = response["state"]
            if response["review"] is not None:
                self.assertIsInstance(response["review"]["ev_lost"], float)
        self.assertGreaterEqual(state["hands_played"], 1)
        summary = self.post("/api/game/summary", {"session_id": session_id})
        self.assertGreaterEqual(summary["hands_played"], 1)
        self.assertGreaterEqual(summary["decisions_reviewed"], 1)

    def test_game_coach_requires_session(self) -> None:
        error = self.expect_error("/api/game/coach", {"session_id": "missing"})
        self.assertIn("not found", error)

    def test_game_action_requires_action_object(self) -> None:
        result = self.post("/api/game/start", {"difficulty": "easy", "seed": "route-act"})
        error = self.expect_error("/api/game/action", {"session_id": result["session_id"]})
        self.assertIn("action object is required", error)


if __name__ == "__main__":
    unittest.main()
