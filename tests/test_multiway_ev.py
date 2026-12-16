import unittest

from ofc.board import Board
from ofc.cards import parse_card
from ofc.scoring import score_terminal
from ofc_multiway.ev import legal_initial_placements, rank_placements


class MultiwayEVTests(unittest.TestCase):
    def setUp(self):
        self.cards = tuple(parse_card(t) for t in ("As", "Kh", "9d", "9c", "2h"))

    def test_legal_placement_count_respects_capacity(self):
        boards = legal_initial_placements(self.cards)
        # 3^5 assignments minus those putting 4 or 5 cards into the 3-slot top row.
        self.assertEqual(len(boards), 232)
        for b in boards:
            self.assertLessEqual(len(b.top), 3)
            self.assertLessEqual(len(b.middle), 5)
            self.assertLessEqual(len(b.bottom), 5)

    def test_rank_placements_sorted_and_finite(self):
        results = rank_placements(self.cards, n_sims=3, seed=7, workers=1)
        self.assertEqual(len(results), 232)
        evs = [r.ev for r in results]
        self.assertEqual(evs, sorted(evs, reverse=True))
        for r in results:
            self.assertEqual(r.ev, r.ev)  # not NaN

    def test_pairwise_scoring_is_zero_sum(self):
        def board(top, mid, bot):
            return Board(
                top=tuple(parse_card(t) for t in top.split()),
                middle=tuple(parse_card(t) for t in mid.split()),
                bottom=tuple(parse_card(t) for t in bot.split()),
            )

        a = board("2c 3d 4h", "5c 6d 7h 8s 9c", "Tc Jd Qh Ks Ac")
        b = board("2s 3h 4d", "5s 6h 7d 8h 9h", "Th Js Qs Kd Ad")
        left = score_terminal("a", a, "b", b).left.total_points
        right = score_terminal("b", b, "a", a).left.total_points
        self.assertEqual(left, -right)


if __name__ == "__main__":
    unittest.main()
