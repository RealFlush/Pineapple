from __future__ import annotations

import unittest

from ofc.cards import parse_card
from ofc.evaluator import compare_row_values, evaluate_five_card_row, evaluate_top_row
from ofc_solver.fantasyland_15 import optimize_fantasyland_15, simulate_fantasyland_15


class Fantasyland15OptimizerTest(unittest.TestCase):
    def test_optimizer_uses_thirteen_cards_and_discards_two(self) -> None:
        cards = tuple(parse_card(token) for token in (
            "Ah", "Kh", "Qh", "Jh", "Th",
            "9c", "9d", "9s", "9h",
            "2c", "3d", "4s", "5h", "6c", "7d",
        ))
        layout = optimize_fantasyland_15(cards)

        self.assertEqual(3, len(layout.top))
        self.assertEqual(5, len(layout.middle))
        self.assertEqual(5, len(layout.bottom))
        self.assertEqual(2, len(layout.discards))
        all_cards = layout.top + layout.middle + layout.bottom + layout.discards
        self.assertEqual(set(cards), set(all_cards))
        self.assertEqual(15, len(all_cards))
        self.assertGreaterEqual(
            compare_row_values(evaluate_five_card_row(layout.middle), evaluate_top_row(layout.top)),
            0,
        )
        self.assertGreaterEqual(
            compare_row_values(evaluate_five_card_row(layout.bottom), evaluate_five_card_row(layout.middle)),
            0,
        )
        self.assertEqual(
            layout.top_royalties + layout.middle_royalties + layout.bottom_royalties,
            layout.total_royalties,
        )

    def test_rejects_wrong_hand_size_and_duplicates(self) -> None:
        cards = tuple(parse_card(token) for token in (
            "Ah", "Kh", "Qh", "Jh", "Th",
            "9c", "9d", "9s", "9h",
            "2c", "3d", "4s", "5h", "6c", "7d",
        ))
        with self.assertRaises(ValueError):
            optimize_fantasyland_15(cards[:14])
        with self.assertRaises(ValueError):
            optimize_fantasyland_15(cards[:14] + (cards[0],))

    def test_simulation_is_reproducible(self) -> None:
        first = simulate_fantasyland_15(samples=1, seed=7, keep_examples=1)
        second = simulate_fantasyland_15(samples=1, seed=7, keep_examples=1)
        self.assertEqual(first.as_dict(), second.as_dict())
        self.assertEqual(1, first.samples)


if __name__ == "__main__":
    unittest.main()
