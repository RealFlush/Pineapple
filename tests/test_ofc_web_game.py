from __future__ import annotations

import json
import random
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from ofc.engine import new_hand
from ofc.state import HandPhase, PlayerId, get_player
from ofc.transitions import validate_action
from ofc_solver.fantasyland_solver import rank_fantasyland_sets
from ofc_web.game import (
    DIFFICULTIES,
    HERO,
    apply_hero_action,
    bot_action,
    coach_analysis,
    match_summary,
    record_review,
    start_game,
)
from ofc_web.persistence import MatchStore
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

    def test_bot_rng_stream_advances_per_action(self) -> None:
        """Bot decisions must not reuse the same random stream."""

        session = start_game("medium", seed="rng-stream")
        counter = session.bot_action_counter
        apply_hero_action(session, coach_best_action(session))
        self.assertGreater(session.bot_action_counter, counter)

    def test_match_is_reproducible_from_seed(self) -> None:
        def play() -> list[dict]:
            session = start_game("easy", seed="reproducible")
            for _ in range(200):
                if len(session.hand_history) >= 2:
                    break
                apply_hero_action(session, coach_best_action(session))
            return session.hand_history

        self.assertEqual(play(), play())

    def test_stale_version_is_rejected(self) -> None:
        session = start_game("medium", seed="stale")
        action = coach_best_action(session)
        with self.assertRaises(ValueError):
            apply_hero_action(session, action, expected_version=session.state_version + 5)
        apply_hero_action(session, action, expected_version=session.state_version)
        self.assertEqual(session.state_version, 1)

    def test_bot_action_returns_legal_action(self) -> None:
        session = start_game("easy", seed="test-bot")
        action = bot_action(session.state, "easy", rng=random.Random(7))
        validate_action(session.state, action)

    def test_fantasyland_solver_ranks_candidates(self) -> None:
        state = new_hand(button=PlayerId.PLAYER_1, seed="fl-solver", fantasyland_flags=(True, False))
        estimates = rank_fantasyland_sets(state, max_candidates=4, worlds=4, rng_seed="test")
        self.assertTrue(estimates)
        self.assertGreaterEqual(len(estimates), 2)
        values = [estimate.mean_value for estimate in estimates]
        self.assertEqual(values, sorted(values, reverse=True))
        for estimate in estimates:
            self.assertFalse(estimate.foul)
            validate_action(state, estimate.action)
            self.assertGreater(estimate.sample_count, 0)

    def test_fantasyland_coach_produces_ev_review(self) -> None:
        """Fantasyland reviews must use simulated EV, not the heuristic score."""

        session = start_game("medium", seed="test-fl")
        session.state = new_hand(
            button=PlayerId.PLAYER_1, seed=session.seed + ":fl", fantasyland_flags=(True, False)
        )
        self.assertEqual(session.state.phase, HandPhase.FANTASYLAND_SET)
        analysis = coach_analysis(session)
        self.assertEqual(analysis["phase"], "fantasyland_set")
        best = analysis["best"]
        self.assertIn("mean_value", best)
        self.assertIn("action_index", best)
        self.assertIn("root_foul_probability", best)
        from ofc_analysis.action_codec import decode_action

        action = decode_action({"action_type": best["action_type"], "payload": best["payload"]})
        review = record_review(session, action, analysis["coach_version"])
        self.assertIsNotNone(review)
        self.assertTrue(review["was_best"])
        self.assertEqual(review["ev_lost"], 0.0)
        apply_hero_action(session, action)
        self.assertEqual(len(session.hand_history), 1)
        self.assertTrue(session.hand_history[0]["hero_fantasyland"])


class CoachReviewTests(unittest.TestCase):
    def test_review_uses_server_snapshot_by_version(self) -> None:
        session = start_game("medium", seed="test-review")
        analysis = coach_analysis(session)
        best = analysis["best"]
        from ofc_analysis.action_codec import decode_action

        action = decode_action({"action_type": best["action_type"], "payload": best["payload"]})
        review = record_review(session, action, analysis["coach_version"])
        self.assertIsNotNone(review)
        self.assertTrue(review["was_best"])
        self.assertEqual(review["ev_lost"], 0.0)
        self.assertIn("board", review)
        self.assertIn("explanation", review)

    def test_review_rejects_stale_coach_version(self) -> None:
        session = start_game("medium", seed="test-review-stale")
        analysis = coach_analysis(session)
        best = analysis["best"]
        from ofc_analysis.action_codec import decode_action

        action = decode_action({"action_type": best["action_type"], "payload": best["payload"]})
        self.assertIsNone(record_review(session, action, analysis["coach_version"] + 100))

    def test_review_requires_coach(self) -> None:
        session = start_game("medium", seed="test-review-none")
        analysis = coach_analysis(session)
        session.coach_snapshots.clear()
        best = analysis["best"]
        from ofc_analysis.action_codec import decode_action

        action = decode_action({"action_type": best["action_type"], "payload": best["payload"]})
        self.assertIsNone(record_review(session, action, None))


class MatchStoreTests(unittest.TestCase):
    def test_record_list_and_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MatchStore(Path(tmp) / "matches.db")
            session = start_game("easy", seed="store-test")
            for _ in range(30):
                if session.hand_history:
                    break
                apply_hero_action(session, coach_best_action(session))
            store.record_match(match_summary(session), seed=session.seed)
            matches = store.list_matches()
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0]["session_id"], session.session_id)
            stats = store.stats_by_difficulty()
            self.assertEqual(len(stats), 1)
            self.assertEqual(stats[0].difficulty, "easy")
            self.assertGreaterEqual(stats[0].hands_played, 1)
            store.close()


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
        self.assertIn("state_version", state)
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

    def test_game_full_loop_with_coach_versions(self) -> None:
        result = self.post("/api/game/start", {"difficulty": "medium", "seed": "route-loop"})
        state = result["state"]
        session_id = state["session_id"]
        for _ in range(200):
            if state["hands_played"] >= 1:
                break
            self.assertEqual(state["acting_player"], "player_0")
            coach = self.post("/api/game/coach", {"session_id": session_id})
            self.assertEqual(coach["coach_version"], coach["state_version"])
            best = coach["best"]
            response = self.post(
                "/api/game/action",
                {
                    "session_id": session_id,
                    "action": {"action_type": best["action_type"], "payload": best["payload"]},
                    "expected_version": state["state_version"],
                    "coach_version": coach["coach_version"],
                },
            )
            state = response["state"]
            if response["review"] is not None:
                self.assertIn("board", response["review"])
                self.assertIsInstance(response["review"]["ev_lost"], float)
        self.assertGreaterEqual(state["hands_played"], 1)
        summary = self.post("/api/game/summary", {"session_id": session_id})
        self.assertGreaterEqual(summary["decisions_reviewed"], 1)
        self.assertGreaterEqual(len(summary["recent_reviews"]), 1)

    def test_game_action_rejects_stale_version(self) -> None:
        result = self.post("/api/game/start", {"difficulty": "easy", "seed": "route-stale"})
        coach = self.post("/api/game/coach", {"session_id": result["session_id"]})
        best = coach["best"]
        error = self.expect_error(
            "/api/game/action",
            {
                "session_id": result["session_id"],
                "action": {"action_type": best["action_type"], "payload": best["payload"]},
                "expected_version": 12345,
            },
        )
        self.assertIn("Stale game state", error)

    def test_game_coach_requires_session(self) -> None:
        error = self.expect_error("/api/game/coach", {"session_id": "missing"})
        self.assertIn("not found", error)

    def test_game_action_requires_action_object(self) -> None:
        result = self.post("/api/game/start", {"difficulty": "easy", "seed": "route-act"})
        error = self.expect_error("/api/game/action", {"session_id": result["session_id"]})
        self.assertIn("action object is required", error)

    def test_game_archive_reports_disabled_without_db(self) -> None:
        result = self.post("/api/game/archive", {})
        self.assertFalse(result["enabled"])

    def test_game_archive_with_store(self) -> None:
        import ofc_web.server as server_module

        with tempfile.TemporaryDirectory() as tmp:
            original = server_module.MATCH_STORE
            server_module.MATCH_STORE = MatchStore(Path(tmp) / "archive.db")
            try:
                result = self.post("/api/game/start", {"difficulty": "easy", "seed": "archive-test"})
                state = result["state"]
                for _ in range(30):
                    if state["hands_played"] >= 1:
                        break
                    coach = self.post("/api/game/coach", {"session_id": state["session_id"]})
                    response = self.post(
                        "/api/game/action",
                        {
                            "session_id": state["session_id"],
                            "action": {
                                "action_type": coach["best"]["action_type"],
                                "payload": coach["best"]["payload"],
                            },
                            "expected_version": state["state_version"],
                            "coach_version": coach["coach_version"],
                        },
                    )
                    state = response["state"]
                archive = self.post("/api/game/archive", {})
                self.assertTrue(archive["enabled"])
                self.assertGreaterEqual(len(archive["matches"]), 1)
            finally:
                server_module.MATCH_STORE = original


if __name__ == "__main__":
    unittest.main()
