"""Low-budget EV calibration against a nested high-budget reference run.

The reference uses the same deterministic scenario-seed prefix as each low-budget
run. This makes the comparison reproducible and reduces noise, but it is a
convergence reference, not an independent ground-truth EV oracle.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import statistics
from typing import Any

from ofc.state import PlayerId
from ofc_analysis.observation import project_observation
from ofc_analysis.scenario import load_scenario
from ofc_solver.benchmark import BenchmarkCase, load_benchmark_manifest
from ofc_solver.monte_carlo import rank_actions_from_observation
from ofc_solver.policy_registry import POLICY_NAMES, policy_from_name


@dataclass(frozen=True)
class EVCalibrationCase:
    name: str
    tags: tuple[str, ...]
    phase: str
    budget: int
    reference_rollouts: int
    low_top_action_index: int
    reference_top_action_index: int
    top1_agreement: bool
    reference_regret: float
    mean_absolute_ev_error: float
    root_mean_squared_ev_error: float
    reference_best_ev: float
    selected_action_reference_ev: float
    reference_top_gap: float


@dataclass(frozen=True)
class EVCalibrationSummary:
    budget: int
    case_count: int
    top1_agreement_rate: float
    mean_reference_regret: float
    median_reference_regret: float
    mean_absolute_ev_error: float
    root_mean_squared_ev_error: float


@dataclass(frozen=True)
class EVCalibrationReport:
    policy_name: str
    reference_rollouts: int
    seed_strategy: str
    case_results: tuple[EVCalibrationCase, ...]
    summaries: tuple[EVCalibrationSummary, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "reference_rollouts": self.reference_rollouts,
            "seed_strategy": self.seed_strategy,
            "case_count": len(self.case_results),
            "summaries": [asdict(item) for item in self.summaries],
            "cases": [asdict(item) for item in self.case_results],
        }


def calibrate_case(
    case: BenchmarkCase,
    *,
    budgets: tuple[int, ...],
    reference_rollouts: int,
    policy_name: str = "heuristic",
) -> tuple[EVCalibrationCase, ...]:
    """Compare several rollout budgets with a nested high-budget reference."""

    _validate_budgets(budgets, reference_rollouts)
    scenario = load_scenario(case.scenario_path)
    if scenario.state.acting_player != case.observer:
        raise ValueError(f"Case {case.name!r}: observer must be the acting player")
    observation = project_observation(scenario.state, case.observer)
    policy = policy_from_name(policy_name)

    reference = rank_actions_from_observation(
        observation,
        rollouts_per_action=reference_rollouts,
        rng_seed=case.rng_seed,
        policy=policy,
    )
    reference_values = {item.action_index: item.mean_value for item in reference.ranked_actions}
    if not reference_values:
        raise ValueError(f"Case {case.name!r}: solver returned no legal actions")
    reference_top = reference.ranked_actions[0]
    reference_best = reference_top.mean_value

    results: list[EVCalibrationCase] = []
    for budget in budgets:
        low = rank_actions_from_observation(
            observation,
            rollouts_per_action=budget,
            rng_seed=case.rng_seed,
            policy=policy,
        )
        low_values = {item.action_index: item.mean_value for item in low.ranked_actions}
        if low_values.keys() != reference_values.keys():
            raise ValueError(
                f"Case {case.name!r}: legal action set changed between budget {budget} "
                f"and reference {reference_rollouts}"
            )
        errors = tuple(low_values[index] - reference_values[index] for index in reference_values)
        selected_index = low.ranked_actions[0].action_index
        selected_reference_ev = reference_values[selected_index]
        regret = max(0.0, reference_best - selected_reference_ev)
        results.append(
            EVCalibrationCase(
                name=case.name,
                tags=case.tags,
                phase=scenario.state.phase.value,
                budget=budget,
                reference_rollouts=reference_rollouts,
                low_top_action_index=selected_index,
                reference_top_action_index=reference_top.action_index,
                top1_agreement=selected_index == reference_top.action_index,
                reference_regret=regret,
                mean_absolute_ev_error=sum(abs(value) for value in errors) / len(errors),
                root_mean_squared_ev_error=math.sqrt(sum(value * value for value in errors) / len(errors)),
                reference_best_ev=reference_best,
                selected_action_reference_ev=selected_reference_ev,
                reference_top_gap=(
                    reference_best - reference.ranked_actions[1].mean_value
                    if len(reference.ranked_actions) > 1
                    else 0.0
                ),
            )
        )
    return tuple(results)


def calibrate_manifest(
    manifest_path: str | Path,
    *,
    budgets: tuple[int, ...] = (25, 50, 100),
    reference_rollouts: int = 500,
    policy_name: str = "heuristic",
) -> EVCalibrationReport:
    """Run EV convergence calibration over every case in a fixed manifest."""

    _validate_budgets(budgets, reference_rollouts)
    if policy_name not in POLICY_NAMES:
        raise ValueError(f"Unsupported policy {policy_name!r}; choose from {', '.join(POLICY_NAMES)}")
    manifest = load_benchmark_manifest(manifest_path)
    case_results = tuple(
        result
        for case in manifest.cases
        for result in calibrate_case(
            case,
            budgets=budgets,
            reference_rollouts=reference_rollouts,
            policy_name=policy_name,
        )
    )
    summaries = []
    for budget in budgets:
        selected = tuple(item for item in case_results if item.budget == budget)
        regrets = tuple(item.reference_regret for item in selected)
        summaries.append(
            EVCalibrationSummary(
                budget=budget,
                case_count=len(selected),
                top1_agreement_rate=sum(item.top1_agreement for item in selected) / len(selected),
                mean_reference_regret=sum(regrets) / len(regrets),
                median_reference_regret=statistics.median(regrets),
                mean_absolute_ev_error=sum(item.mean_absolute_ev_error for item in selected) / len(selected),
                root_mean_squared_ev_error=math.sqrt(
                    sum(item.root_mean_squared_ev_error**2 for item in selected) / len(selected)
                ),
            )
        )
    return EVCalibrationReport(
        policy_name=policy_name,
        reference_rollouts=reference_rollouts,
        seed_strategy="nested common-random-number scenario seed prefixes",
        case_results=case_results,
        summaries=tuple(summaries),
    )


def _validate_budgets(budgets: tuple[int, ...], reference_rollouts: int) -> None:
    if not budgets:
        raise ValueError("At least one low rollout budget is required")
    if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in budgets):
        raise ValueError("Every rollout budget must be a positive integer")
    if len(set(budgets)) != len(budgets):
        raise ValueError("Rollout budgets must be unique")
    if not isinstance(reference_rollouts, int) or isinstance(reference_rollouts, bool) or reference_rollouts <= 0:
        raise ValueError("reference_rollouts must be a positive integer")
    if any(value >= reference_rollouts for value in budgets):
        raise ValueError("Every low rollout budget must be smaller than reference_rollouts")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate low-budget solver EV against a high-budget reference.")
    parser.add_argument("manifest", help="Path to a versioned solver benchmark manifest")
    parser.add_argument("--budgets", type=int, nargs="+", default=(25, 50, 100))
    parser.add_argument("--reference-rollouts", type=int, default=500)
    parser.add_argument("--policy", choices=POLICY_NAMES, default="heuristic")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    try:
        report = calibrate_manifest(
            args.manifest,
            budgets=tuple(args.budgets),
            reference_rollouts=args.reference_rollouts,
            policy_name=args.policy,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    payload = report.as_dict()
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"Policy: {report.policy_name}; reference: {report.reference_rollouts} rollouts")
        for summary in report.summaries:
            print(
                f"{summary.budget:>5} rollouts | top-1={summary.top1_agreement_rate:.1%} "
                f"| mean regret={summary.mean_reference_regret:.4f} "
                f"| MAE={summary.mean_absolute_ev_error:.4f} "
                f"| RMSE={summary.root_mean_squared_ev_error:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "EVCalibrationCase",
    "EVCalibrationReport",
    "EVCalibrationSummary",
    "calibrate_case",
    "calibrate_manifest",
]
