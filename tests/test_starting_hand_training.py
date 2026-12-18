import unittest

from ofc.board import Board
from ofc.cards import parse_card
from ofc_multiway.ev import PlacementEV
from ofc_multiway.training import _key, _parse_placements, _unique_ranked


class StartingHandTrainingTests(unittest.TestCase):
    def setUp(self):
        self.cards = tuple(parse_card(card) for card in ["As", "Kh", "Qd", "Jc", "Ts"])

    def test_row_order_permutations_are_one_layout(self):
        first = Board(
            top=(self.cards[0],),
            middle=(self.cards[1], self.cards[2]),
            bottom=(self.cards[3], self.cards[4]),
        )
        second = Board(
            top=(self.cards[0],),
            middle=(self.cards[2], self.cards[1]),
            bottom=(self.cards[4], self.cards[3]),
        )
        ranked = [
            PlacementEV(first, 3.0, 0.1),
            PlacementEV(second, 2.9, 0.1),
        ]
        unique = _unique_ranked(ranked)
        self.assertEqual(len(unique), 1)
        self.assertEqual(_key(first), _key(second))

    def test_placement_requires_every_dealt_card_exactly_once(self):
        board = _parse_placements(
            self.cards,
            [
                {"card": "As", "row": "top"},
                {"card": "Kh", "row": "middle"},
                {"card": "Qd", "row": "middle"},
                {"card": "Jc", "row": "bottom"},
                {"card": "Ts", "row": "bottom"},
            ],
        )
        self.assertEqual((len(board.top), len(board.middle), len(board.bottom)), (1, 2, 2))

    def test_duplicate_card_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "more than once"):
            _parse_placements(
                self.cards,
                [
                    {"card": "As", "row": "top"},
                    {"card": "As", "row": "middle"},
                    {"card": "Qd", "row": "middle"},
                    {"card": "Jc", "row": "bottom"},
                    {"card": "Ts", "row": "bottom"},
                ],
            )

    def test_overfilled_top_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at most 3"):
            _parse_placements(
                self.cards,
                [
                    {"card": "As", "row": "top"},
                    {"card": "Kh", "row": "top"},
                    {"card": "Qd", "row": "top"},
                    {"card": "Jc", "row": "top"},
                    {"card": "Ts", "row": "bottom"},
                ],
            )


if __name__ == "__main__":
    unittest.main()
