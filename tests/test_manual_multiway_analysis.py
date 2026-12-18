import unittest

from ofc.board import Board
from ofc.cards import parse_card
from ofc_multiway.ev import _fantasyland_adjustment
from ofc_multiway.table_analysis import analyze_player_decision, score_completed_table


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
            n_sims=1, seed=4, dead_cards=["7c"],
        )
        self.assertEqual(draw["known_dead_card_count"], 1)
        self.assertIsNone(draw["actual"])
        self.assertGreater(draw["candidate_count"], 0)

    def test_fantasyland_continuation_value_is_added_only_for_qualifying_board(self):
        hero = Board(
            top=tuple(parse_card(card) for card in ["As", "Ah", "Ad"]),
            middle=tuple(parse_card(card) for card in ["2c", "2d", "2h", "3c", "3d"]),
            bottom=tuple(parse_card(card) for card in ["4c", "4d", "4h", "4s", "5c"]),
        )
        fouled_opponent = Board(
            top=tuple(parse_card(card) for card in ["Ks", "Kh", "Kd"]),
            middle=tuple(parse_card(card) for card in ["2s", "3s", "5h", "6d", "7h"]),
            bottom=tuple(parse_card(card) for card in ["6s", "6h", "7s", "8h", "9s"]),
        )
        adjustment, hero_qualifies, opponent_count = _fantasyland_adjustment(
            hero, [fouled_opponent], 15.0
        )
        self.assertTrue(hero_qualifies)
        self.assertEqual(opponent_count, 0)
        self.assertEqual(adjustment, 15.0)

    def test_manual_analysis_exposes_fantasyland_risk_metrics(self):
        result = analyze_player_decision(
            player_count=2,
            phase="initial",
            cards=["As", "Kh", "Qd", "Jc", "Ts"],
            board={"top": [], "middle": [], "bottom": []},
            opponents=[{"top": [], "middle": [], "bottom": []}],
            n_sims=1,
            seed=13,
            fantasyland_value_points=15.0,
        )
        self.assertIn("fantasyland_probability", result["best"])
        self.assertIn("fantasyland_ev", result["best"])
        self.assertIn("ev_without_fantasyland", result["best"])
        self.assertIn("foul_probability", result["best"])
        self.assertIn("opponent_foul_probability", result["best"])
        self.assertEqual(result["fantasyland_value_points"], 15.0)

    def test_known_discards_are_removed_from_future_deck(self):
        result = analyze_player_decision(
            player_count=2,
            phase="initial",
            cards=["As", "Kh", "Qd", "Jc", "Ts"],
            board={"top": [], "middle": [], "bottom": []},
            opponents=[{"top": [], "middle": [], "bottom": []}],
            dead_cards=["2c", "3c"],
            n_sims=1,
            seed=17,
            fantasyland_value_points=0.0,
        )
        self.assertEqual(result["known_dead_card_count"], 2)

    def test_known_discard_cannot_duplicate_a_visible_card(self):
        with self.assertRaisesRegex(ValueError, "more than one"):
            analyze_player_decision(
                player_count=2,
                phase="initial",
                cards=["As", "Kh", "Qd", "Jc", "Ts"],
                board={"top": [], "middle": [], "bottom": []},
                opponents=[{"top": [], "middle": [], "bottom": []}],
                dead_cards=["As"],
                n_sims=1,
                fantasyland_value_points=0.0,
            )

    def test_completed_table_reports_zero_sum_score_and_fantasyland(self):
        result = score_completed_table([
            {
                "top": ["As", "Ah", "Ad"],
                "middle": ["7c", "7d", "7h", "8c", "8d"],
                "bottom": ["9c", "9d", "9h", "9s", "Tc"],
            },
            {
                "top": ["2s", "2h", "Ks"],
                "middle": ["3s", "3h", "4s", "5h", "6s"],
                "bottom": ["4h", "4d", "8h", "Jd", "Qc"],
            },
        ])
        self.assertEqual(len(result["players"]), 2)
        self.assertTrue(result["players"][0]["fantasyland_qualified"])
        self.assertEqual(sum(player["total_points"] for player in result["players"]), 0)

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
