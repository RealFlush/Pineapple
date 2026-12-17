from __future__ import annotations

from pathlib import Path
import unittest

from ofc.state import PlayerId
from ofc_solver.benchmark import BenchmarkCase
from ofc_solver.ev_calibration import _validate_budgets, calibrate_case


class EVCalibrationTest(unittest.TestCase):
    def test_calibration_compares_low_budget_to_nested_reference(self) -> None:
        case = BenchmarkCase(
            name="immediate-scoring-calibration",
            scenario_path=Path("scenarios/regression/immediate_scoring.json"),
            observer=PlayerId.PLAYER_0,
            rollouts_per_action=1,
            rng_seed=1701,
            tags=("late_draw", "calibration_test"),
        )

        results = calibrate_case(
            case,
            budgets=(1, 2),
            reference_rollouts=3,
            policy_name="random",
        )

        self.assertEqual((1, 2), tuple(item.budget for item in results))
        self.assertTrue(all(item.reference_rollouts == 3 for item in results))
        self.assertTrue(all(item.reference_regret >= 0.0 for item in results))
        self.assertTrue(all(item.mean_absolute_ev_error >= 0.0 for item in results))
        self.assertTrue(all(item.phase == "draw" for item in results))

    def test_validation_requires_low_budgets_below_reference(self) -> None:
        with self.assertRaisesRegex(ValueError, "smaller than reference"):
            _validate_budgets((10, 20), 20)

    def test_validation_rejects_duplicate_budgets(self) -> None:
        with self.assertRaisesRegex(ValueError, "unique"):
            _validate_budgets((10, 10), 50)


if __name__ == "__main__":
    unittest.main()
