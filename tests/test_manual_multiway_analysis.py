import unittest

from ofc_multiway.table_analysis import analyze_player_decision


class ManualMultiwayAnalysisTests(unittest.TestCase):
    def test_heads_up_initial_decision_uses_known_opponent_board(self):
        result = analyze_player_decision(
            player_count=2,
            phase="initial",
            cards=["As", "Kh", "Qd", "Jc", "Ts"],
            board={"top": [], "middle": [], "bottom": []},
            opponents=[{
                "top": ["2c"],
                "middle": ["3c", "4c"],
                "bottom": ["5c", "6c"],
            }],
            actual={"placements": [
                {"card": "As", "row": "top"},
                {"card": "Kh", "row": "top"},
                {"card": "Qd", "row": "middle"},
                {"card": "Jc", "row": "middle"},
                {"card": "Ts", "row": "bottom"},
            ]},
            n_sims=1,
            seed=7,
        )
        self.assertEqual(result["player_count"], 2)
        self.assertEqual(result["candidate_count"], 232)
        self.assertGreaterEqual(result["ev_lost"], 0)
        self.assertIn("stderr", result["best"])

    def test_three_max_draw_decision_reports_actual_error(self):
        result = analyze_player_decision(
            player_count=3,
            phase="draw",
            cards=["9h", "8s", "7d"],
            board={
                "top": ["As"],
                "middle": ["Kh", "Qd"],
                "bottom": ["Jc", "Ts"],
            },
            opponents=[
                {"top": ["2c"], "middle": ["3c", "4c"], "bottom": ["5c", "6c"]},
                {"top": ["2d"], "middle": ["3d", "4d"], "bottom": ["5d", "6d"]},
            ],
            actual={
                "placements": [
                    {"card": "9h", "row": "top"},
                    {"card": "8s", "row": "middle"},
                ],
                "discard": "7d",
            },
            n_sims=1,
            seed=11,
        )
        self.assertEqual(result["player_count"], 3)
        self.assertEqual(result["phase"], "draw")
        self.assertGreater(result["candidate_count"], 0)
        self.assertGreaterEqual(result["ev_lost"], 0)
        self.assertEqual(result["actual"]["discard"], "7d")

    def test_recommendation_only_initial_and_draw(self):
        initial = analyze_player_decision(
            player_count=2, phase="initial",
            cards=["As", "Kh", "Qd", "Jc", "Ts"],
            board={"top": [], "middle": [], "bottom": []},
            opponents=[{"top": [], "middle": [], "bottom": []}],
            n_sims=1, seed=3,
        )
        self.assertIsNone(initial["actual"])
        self.assertIsNone(initial["ev_lost"])
        draw = analyze_player_decision(
            player_count=2, phase="draw",
            cards=["9h", "8s", "7d"],
            board={"top": ["As"], "middle": ["Kh", "Qd"], "bottom": ["Jc", "Ts"]},
            opponents=[{"top": ["2c"], "middle": ["3c", "4c"], "bottom": ["5c", "6c"]}],
            n_sims=1, seed=4,
        )
        self.assertIsNone(draw["actual"])
        self.assertGreater(draw["candidate_count"], 0)

    def test_rejects_duplicate_cards_between_players(self):
        with self.assertRaisesRegex(ValueError, "more than one"):
            analyze_player_decision(
                player_count=2,
                phase="initial",
                cards=["As", "Kh", "Qd", "Jc", "Ts"],
                board={"top": [], "middle": [], "bottom": []},
                opponents=[{"top": ["As"], "middle": ["3c"], "bottom": ["4c", "5c", "6c"]}],
                actual={"placements": [
                    {"card": "As", "row": "top"},
                    {"card": "Kh", "row": "top"},
                    {"card": "Qd", "row": "middle"},
                    {"card": "Jc", "row": "middle"},
                    {"card": "Ts", "row": "bottom"},
                ]},
                n_sims=1,
            )


if __name__ == "__main__":
    unittest.main()
