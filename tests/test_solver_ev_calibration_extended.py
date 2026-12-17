from __future__ import annotations

from pathlib import Path
import unittest

from ofc.state import PlayerId
from ofc_solver.benchmark import BenchmarkCase, BenchmarkManifest
from ofc_solver.ev_calibration import (
    IndependentEVCheck,
    calibrate_case,
    independent_selected_action_check,
    partition_manifest,
)


def _case(name: str, scenario: str, seed: int) -> BenchmarkCase:
    return BenchmarkCase(
        name=name,
        scenario_path=Path(scenario),
        observer=PlayerId.PLAYER_0,
        rollouts_per_action=1,
        rng_seed=seed,
        tags=("calibration_test",),
    )


class OutcomeAggregateCalibrationTests(unittest.TestCase):
    def test_calibration_reports_selected_outcome_aggregates(self) -> None:
        case = _case(
            "immediate-scoring-outcomes",
            "scenarios/regression/immediate_scoring.json",
            5150,
        )
        results = calibrate_case(
            case,
            budgets=(2,),
            reference_rollouts=4,
            policy_name="heuristic",
        )
        result = results[0]
        self.assertIsNotNone(result.selected_foul_probability)
        self.assertIsNotNone(result.selected_mean_royalties)
        self.assertIsNotNone(result.mean_absolute_foul_probability_error)

    def test_calibration_accepts_opponent_policy(self) -> None:
        case = _case(
            "immediate-scoring-opponent",
            "scenarios/regression/immediate_scoring.json",
            5151,
        )
        results = calibrate_case(
            case,
            budgets=(2,),
            reference_rollouts=4,
            policy_name="heuristic",
            opponent_policy_name="population",
        )
        self.assertEqual(1, len(results))


class HoldoutPartitionTests(unittest.TestCase):
    def test_partition_is_deterministic_and_disjoint(self) -> None:
        manifest = BenchmarkManifest(
            version="1",
            cases=tuple(
                _case(f"case-{index}", "scenarios/regression/immediate_scoring.json", 100 + index)
                for index in range(6)
            ),
        )
        tune_a, holdout_a = partition_manifest(manifest, holdout_fraction=0.4, holdout_seed=7)
        tune_b, holdout_b = partition_manifest(manifest, holdout_fraction=0.4, holdout_seed=7)
        self.assertEqual(4, len(tune_a.cases))
        self.assertEqual(2, len(holdout_a.cases))
        self.assertEqual(tune_a, tune_b)
        self.assertEqual(holdout_a, holdout_b)
        tune_names = {case.name for case in tune_a.cases}
        holdout_names = {case.name for case in holdout_a.cases}
        self.assertFalse(tune_names & holdout_names)
        self.assertEqual(tune_names | holdout_names, {case.name for case in manifest.cases})

    def test_partition_rejects_invalid_fraction(self) -> None:
        manifest = BenchmarkManifest(version="1", cases=())
        with self.assertRaises(ValueError):
            partition_manifest(manifest, holdout_fraction=0.0, holdout_seed=1)
        with self.assertRaises(ValueError):
            partition_manifest(manifest, holdout_fraction=1.0, holdout_seed=1)


class IndependentEVCheckTests(unittest.TestCase):
    def test_independent_check_reports_error_and_z_score(self) -> None:
        case = _case(
            "immediate-scoring-independent",
            "scenarios/regression/immediate_scoring.json",
            5152,
        )
        check = independent_selected_action_check(
            case,
            low_rollouts=2,
            independent_rollouts=6,
            policy_name="heuristic",
        )
        self.assertIsInstance(check, IndependentEVCheck)
        self.assertEqual(6, check.independent_rollouts)
        if check.independent_stddev > 0:
            self.assertIsNotNone(check.z_score)
        else:
            self.assertIsNone(check.z_score)

    def test_independent_check_requires_multiple_rollouts(self) -> None:
        case = _case(
            "immediate-scoring-independent-invalid",
            "scenarios/regression/immediate_scoring.json",
            5153,
        )
        with self.assertRaises(ValueError):
            independent_selected_action_check(
                case,
                low_rollouts=2,
                independent_rollouts=1,
                policy_name="heuristic",
            )


if __name__ == "__main__":
    unittest.main()
