from __future__ import annotations

import unittest

from ofc.state import PlayerId
from ofc_solver.probability_engine import (
    estimate_board_prospects_from_state,
)


class ProbabilityEngineTests(unittest.TestCase):
    def test_near_complete_board_gives_deterministic_prospects(self) -> None:
        from ofc_analysis.scenario import load_scenario

        scenario = load_scenario("scenarios/regression/immediate_scoring.json")
        report = estimate_board_prospects_from_state(
            scenario.state,
            player_id=PlayerId.PLAYER_0,
            samples=25,
            rng_seed="prospect-deterministic",
        )
        self.assertEqual(0.0, report.foul_probability)
        self.assertGreater(report.expected_royalties, 0.0)
        for row in report.rows:
            self.assertAlmostEqual(1.0, sum(probability for _, probability in row.category_probabilities))
        self.assertEqual(1, len(report.rows[0].category_probabilities))

    def test_early_street_prospects_are_probabilistic_and_seeded(self) -> None:
        from ofc_analysis.scenario import load_scenario

        scenario = load_scenario("scenarios/regression/initial_deal.json")
        report = estimate_board_prospects_from_state(
            scenario.state,
            player_id=PlayerId.PLAYER_1,
            samples=40,
            rng_seed="prospect-seeded",
        )
        self.assertTrue(0.0 <= report.foul_probability <= 1.0)
        self.assertTrue(0.0 <= report.fantasyland_probability <= 1.0)
        self.assertGreaterEqual(report.expected_royalties, 0.0)
        row_names = {row.row for row in report.rows}
        self.assertEqual({"top", "middle", "bottom"}, row_names)

        repeat = estimate_board_prospects_from_state(
            scenario.state,
            player_id=PlayerId.PLAYER_1,
            samples=40,
            rng_seed="prospect-seeded",
        )
        self.assertEqual(report, repeat)

    def test_category_probabilities_sum_to_one_per_row(self) -> None:
        from ofc_analysis.scenario import load_scenario

        scenario = load_scenario("scenarios/regression/initial_deal.json")
        report = estimate_board_prospects_from_state(
            scenario.state,
            player_id=PlayerId.PLAYER_1,
            samples=30,
            rng_seed="prospect-sums",
        )
        for row in report.rows:
            total = sum(probability for _, probability in row.category_probabilities)
            self.assertAlmostEqual(1.0, total)

    def test_rejects_non_positive_samples(self) -> None:
        from ofc_analysis.scenario import load_scenario

        scenario = load_scenario("scenarios/regression/initial_deal.json")
        with self.assertRaises(ValueError):
            estimate_board_prospects_from_state(
                scenario.state,
                player_id=PlayerId.PLAYER_0,
                samples=0,
            )


if __name__ == "__main__":
    unittest.main()
