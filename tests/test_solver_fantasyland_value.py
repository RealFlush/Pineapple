from __future__ import annotations

import unittest

from ofc.board import Board
from ofc.cards import parse_card
from ofc.config import DEFAULT_CONFIG
from ofc.fantasyland import qualifies_for_fantasyland
from ofc.scoring import is_foul
from ofc_solver.fantasyland_value import (
    clear_fantasyland_value_cache,
    estimate_fantasyland_entry_value,
)
from ofc_solver.tunable_policy import TunableRolloutPolicy


class FantasylandValueTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_fantasyland_value_cache()

    def tearDown(self) -> None:
        clear_fantasyland_value_cache()

    def test_estimate_is_positive_and_cached(self) -> None:
        first = estimate_fantasyland_entry_value(DEFAULT_CONFIG, samples=8, rng_seed="fl-cached")
        second = estimate_fantasyland_entry_value(DEFAULT_CONFIG, samples=8, rng_seed="fl-cached")
        self.assertGreater(first, 0.0)
        self.assertEqual(first, second)

    def test_rejects_non_positive_samples(self) -> None:
        with self.assertRaises(ValueError):
            estimate_fantasyland_entry_value(DEFAULT_CONFIG, samples=0)


class CalibratedFantasylandPolicyTests(unittest.TestCase):
    def test_calibrated_bonus_tracks_simulated_value(self) -> None:
        board = Board(
            top=(parse_card("Qs"), parse_card("Qh"), parse_card("2d")),
            middle=(
                parse_card("Ks"),
                parse_card("Kh"),
                parse_card("Jc"),
                parse_card("9h"),
                parse_card("5s"),
            ),
            bottom=(
                parse_card("As"),
                parse_card("Ad"),
                parse_card("7c"),
                parse_card("6c"),
                parse_card("3c"),
            ),
        )
        self.assertFalse(is_foul(board))
        self.assertTrue(qualifies_for_fantasyland(board))

        fixed_policy = TunableRolloutPolicy(calibrate_fantasyland_value=False)
        calibrated_policy = TunableRolloutPolicy(
            calibrate_fantasyland_value=True,
            fantasyland_value_samples=8,
            fantasyland_value_seed="fl-calibrated-test",
        )
        fixed_score = fixed_policy._score_board(
            board,
            config=DEFAULT_CONFIG,
            fantasyland_active=False,
            discard=None,
        )
        calibrated_score = calibrated_policy._score_board(
            board,
            config=DEFAULT_CONFIG,
            fantasyland_active=False,
            discard=None,
        )

        expected_value = estimate_fantasyland_entry_value(
            DEFAULT_CONFIG,
            samples=8,
            rng_seed="fl-calibrated-test",
        )
        self.assertAlmostEqual(
            calibrated_score - fixed_score,
            40.0 * expected_value - 500.0,
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
