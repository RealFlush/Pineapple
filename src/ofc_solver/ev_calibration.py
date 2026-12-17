"""Low-budget EV calibration against a nested high-budget reference run.

The reference uses the same deterministic scenario-seed prefix as each low-budget
run. This makes the comparison reproducible and reduces noise, but it is a
convergence reference, not an independent ground-truth EV oracle. Two
complementary checks are provided:

- a held-out manifest partition so tuning-side and validation-side calibration
  never share cases;
- an optional independent outcome check that re-simulates the selected action
  with fresh, unpaired random streams and reports absolute EV error and a
  z-score against the low-budget estimate.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any

from ofc.state import PlayerId
from ofc_analysis.action_codec import decode_action
from ofc_analysis.observation import project_observation
from ofc_analysis.scenario import load_scenario
from ofc_solver.benchmark import BenchmarkCase, BenchmarkManifest, load_benchmark_manifest
from ofc_solver.monte_carlo import rank_actions_from_observation
from ofc_solver.policy_registry import POLICY_NAMES, policy_from_name
from ofc_solver.rollout import run_rollout
from ofc_solver.sampler import sample_state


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
    selected_foul_probability: float | None = None
    selected_fantasyland_probability: float | None = None
    selected_mean_royalties: float | None = None
    mean_absolute_foul_probability_error: float | None = None


@dataclass(frozen=True)
class EVCalibrationSummary:
    budget: int
    case_count: int
    top1_agreement_rate: float
    mean_reference_regret: float
    median_reference_regret: float
    mean_absolute_ev_error: float
    root_mean_squared_ev_error: float
    mean_selected_foul_probability: float | None = None
    mean_selected_fantasyland_probability: float | None = None
    mean_selected_royalties: float | None = None
    mean_absolute_foul_probability_error: float | None = None


@dataclass(frozen=True)
class IndependentEVCheck:
    """Absolute EV calibration of one selected action on fresh random streams."""

    case: str
    low_rollouts: int
    independent_rollouts: int
    low_estimate: float
    independent_mean: float
    independent_stddev: float
    error: float
    z_score: float | None


@dataclass(frozen=True)
class EVCalibrationReport:
    policy_name: str
    reference_rollouts: int
    seed_strategy: str
    case_results: tuple[EVCalibrationCase, ...]
    summaries: tuple[EVCalibrationSummary, ...]
    holdout_summaries: tuple[EVCalibrationSummary, ...] = ()
    holdout_case_results: tuple[EVCalibrationCase, ...] = ()
    holdout_fraction: float = 0.0
    holdout_seed: int | str | None = None
    independent_checks: tuple[IndependentEVCheck, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "reference_rollouts": self.reference_rollouts,
            "seed_strategy": self.seed_strategy,
            "case_count": len(self.case_results),
            "holdout_fraction": self.holdout_fraction,
            "holdout_seed": None if self.holdout_seed is None else str(self.holdout_seed),
            "tune_case_count": len(self.case_results) if self.holdout_fraction else None,
            "holdout_case_count": len(self.holdout_case_results),
            "summaries": [asdict(item) for item in self.summaries],
            "cases": [asdict(item) for item in self.case_results],
            "holdout_summaries": [asdict(item) for item in self.holdout_summaries],
            "holdout_cases": [asdict(item) for item in self.holdout_case_results],
            "independent_checks": [asdict(item) for item in self.independent_checks],
        }


def calibrate_case(
    case: BenchmarkCase,
    *,
    budgets: tuple[int, ...],
    reference_rollouts: int,
    policy_name: str = "heuristic",
    opponent_policy_name: str | None = None,
) -> tuple[EVCalibrationCase, ...]:
    """Compare several rollout budgets with a nested high-budget reference."""

    _validate_budgets(budgets, reference_rollouts)
    scenario = load_scenario(case.scenario_path)
    if scenario.state.acting_player != case.observer:
        raise ValueError(f"Case {case.name!r}: observer must be the acting player")
    observation = project_observation(scenario.state, case.observer)
    policy = policy_from_name(policy_name)
    opponent_policy = policy_from_name(opponent_policy_name) if opponent_policy_name else None

    reference = rank_actions_from_observation(
        observation,
        rollouts_per_action=reference_rollouts,
        rng_seed=case.rng_seed,
        policy=policy,
        opponent_policy=opponent_policy,
    )
    reference_values = {item.action_index: item.mean_value for item in reference.ranked_actions}
    if not reference_values:
        raise ValueError(f"Case {case.name!r}: solver returned no legal actions")
    reference_top = reference.ranked_actions[0]
    reference_best = reference_top.mean_value
    reference_by_index = {item.action_index: item for item in reference.ranked_actions}

    results: list[EVCalibrationCase] = []
    for budget in budgets:
        low = rank_actions_from_observation(
            observation,
            rollouts_per_action=budget,
            rng_seed=case.rng_seed,
            policy=policy,
            opponent_policy=opponent_policy,
        )
        low_values = {item.action_index: item.mean_value for item in low.ranked_actions}
        if low_values.keys() != reference_values.keys():
            raise ValueError(
                f"Case {case.name!r}: legal action set changed between budget {budget} "
                f"and reference {reference_rollouts}"
            )
        errors = tuple(low_values[index] - reference_values[index] for index in reference_values)
        low_by_index = {item.action_index: item for item in low.ranked_actions}
        selected = low.ranked_actions[0]
        selected_reference_ev = reference_values[selected.action_index]
        regret = max(0.0, reference_best - selected_reference_ev)
        foul_errors = []
        for index in reference_values:
            low_probability = low_by_index[index].root_foul_probability
            reference_probability = reference_by_index[index].root_foul_probability
            if low_probability is not None and reference_probability is not None:
                foul_errors.append(abs(low_probability - reference_probability))
        results.append(
            EVCalibrationCase(
                name=case.name,
                tags=case.tags,
                phase=scenario.state.phase.value,
                budget=budget,
                reference_rollouts=reference_rollouts,
                low_top_action_index=selected.action_index,
                reference_top_action_index=reference_top.action_index,
                top1_agreement=selected.action_index == reference_top.action_index,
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
                selected_foul_probability=selected.root_foul_probability,
                selected_fantasyland_probability=selected.fantasyland_probability,
                selected_mean_royalties=selected.mean_root_royalties,
                mean_absolute_foul_probability_error=(
                    sum(foul_errors) / len(foul_errors) if foul_errors else None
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
    opponent_policy_name: str | None = None,
    holdout_fraction: float = 0.0,
    holdout_seed: int | str = "holdout",
) -> EVCalibrationReport:
    """Run EV convergence calibration over every case in a fixed manifest.

    With ``holdout_fraction`` above zero the manifest is deterministically
    partitioned into a tuning partition (reported in ``summaries``) and a
    disjoint held-out validation partition (reported in ``holdout_summaries``).
    """

    _validate_budgets(budgets, reference_rollouts)
    if policy_name not in POLICY_NAMES:
        raise ValueError(f"Unsupported policy {policy_name!r}; choose from {', '.join(POLICY_NAMES)}")
    if opponent_policy_name is not None and opponent_policy_name not in POLICY_NAMES:
        raise ValueError(
            f"Unsupported opponent policy {opponent_policy_name!r}; choose from {', '.join(POLICY_NAMES)}"
        )
    if not 0.0 <= holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must be in [0, 1)")
    manifest = load_benchmark_manifest(manifest_path)
    if holdout_fraction > 0.0:
        tune_manifest, holdout_manifest = partition_manifest(
            manifest,
            holdout_fraction=holdout_fraction,
            holdout_seed=holdout_seed,
        )
    else:
        tune_manifest, holdout_manifest = manifest, None

    case_results = tuple(
        result
        for case in tune_manifest.cases
        for result in calibrate_case(
            case,
            budgets=budgets,
            reference_rollouts=reference_rollouts,
            policy_name=policy_name,
            opponent_policy_name=opponent_policy_name,
        )
    )
    holdout_case_results: tuple[EVCalibrationCase, ...] = ()
    if holdout_manifest is not None:
        holdout_case_results = tuple(
            result
            for case in holdout_manifest.cases
            for result in calibrate_case(
                case,
                budgets=budgets,
                reference_rollouts=reference_rollouts,
                policy_name=policy_name,
                opponent_policy_name=opponent_policy_name,
            )
        )
    return EVCalibrationReport(
        policy_name=policy_name,
        reference_rollouts=reference_rollouts,
        seed_strategy="nested common-random-number scenario seed prefixes",
        case_results=case_results,
        summaries=_summarize(case_results, budgets),
        holdout_summaries=_summarize(holdout_case_results, budgets),
        holdout_case_results=holdout_case_results,
        holdout_fraction=holdout_fraction,
        holdout_seed=holdout_seed if holdout_manifest is not None else None,
    )


def partition_manifest(
    manifest: BenchmarkManifest,
    *,
    holdout_fraction: float,
    holdout_seed: int | str,
) -> tuple[BenchmarkManifest, BenchmarkManifest]:
    """Deterministically split a manifest into tune and holdout partitions."""

    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must be in (0, 1) to partition")
    if len(manifest.cases) < 2:
        raise ValueError("Partitioning requires at least two manifest cases")
    cases = list(manifest.cases)
    random.Random(holdout_seed).shuffle(cases)
    holdout_count = max(1, min(len(cases) - 1, round(len(cases) * holdout_fraction)))
    holdout = tuple(cases[:holdout_count])
    tune = tuple(cases[holdout_count:])
    return (
        BenchmarkManifest(version=manifest.version, cases=tune),
        BenchmarkManifest(version=manifest.version, cases=holdout),
    )


def independent_selected_action_check(
    case: BenchmarkCase,
    *,
    low_rollouts: int,
    independent_rollouts: int,
    policy_name: str = "heuristic",
    opponent_policy_name: str | None = None,
) -> IndependentEVCheck:
    """Re-simulate the low-budget selected action on fresh unpaired streams.

    This is the only check here that compares the low-budget EV against
    outcomes from an independent random stream rather than the nested CRN
    reference, so it can detect absolute EV miscalibration on the selected
    action.
    """

    if independent_rollouts < 2:
        raise ValueError("independent_rollouts must be at least 2")
    scenario = load_scenario(case.scenario_path)
    if scenario.state.acting_player != case.observer:
        raise ValueError(f"Case {case.name!r}: observer must be the acting player")
    observation = project_observation(scenario.state, case.observer)
    policy = policy_from_name(policy_name)
    opponent_policy = policy_from_name(opponent_policy_name) if opponent_policy_name else None
    low = rank_actions_from_observation(
        observation,
        rollouts_per_action=low_rollouts,
        rng_seed=case.rng_seed,
        policy=policy,
        opponent_policy=opponent_policy,
    )
    selected = low.ranked_actions[0]
    action = decode_action(selected.action)
    values = []
    for index in range(independent_rollouts):
        sampled = sample_state(
            observation,
            rng=random.Random(f"{case.rng_seed}:independent-state:{index}"),
        )
        rollout = run_rollout(
            sampled.state,
            root_action=action,
            root_player=observation.observer,
            rng=random.Random(f"{case.rng_seed}:independent-rollout:{index}"),
            policy=policy,
            opponent_policy=opponent_policy,
        )
        values.append(rollout.total_value)
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    stddev = math.sqrt(variance)
    error = mean - selected.mean_value
    standard_error = stddev / math.sqrt(len(values))
    return IndependentEVCheck(
        case=case.name,
        low_rollouts=low_rollouts,
        independent_rollouts=independent_rollouts,
        low_estimate=selected.mean_value,
        independent_mean=mean,
        independent_stddev=stddev,
        error=error,
        z_score=error / standard_error if standard_error > 0 else None,
    )


def _summarize(
    case_results: tuple[EVCalibrationCase, ...],
    budgets: tuple[int, ...],
) -> tuple[EVCalibrationSummary, ...]:
    summaries = []
    for budget in budgets:
        selected = tuple(item for item in case_results if item.budget == budget)
        if not selected:
            continue
        regrets = tuple(item.reference_regret for item in selected)
        foul_probabilities = tuple(
            item.selected_foul_probability
            for item in selected
            if item.selected_foul_probability is not None
        )
        fantasyland_probabilities = tuple(
            item.selected_fantasyland_probability
            for item in selected
            if item.selected_fantasyland_probability is not None
        )
        royalties = tuple(
            item.selected_mean_royalties
            for item in selected
            if item.selected_mean_royalties is not None
        )
        foul_errors = tuple(
            item.mean_absolute_foul_probability_error
            for item in selected
            if item.mean_absolute_foul_probability_error is not None
        )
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
                mean_selected_foul_probability=(
                    sum(foul_probabilities) / len(foul_probabilities) if foul_probabilities else None
                ),
                mean_selected_fantasyland_probability=(
                    sum(fantasyland_probabilities) / len(fantasyland_probabilities)
                    if fantasyland_probabilities
                    else None
                ),
                mean_selected_royalties=(
                    sum(royalties) / len(royalties) if royalties else None
                ),
                mean_absolute_foul_probability_error=(
                    sum(foul_errors) / len(foul_errors) if foul_errors else None
                ),
            )
        )
    return tuple(summaries)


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
    parser.add_argument(
        "--opponent-policy",
        choices=POLICY_NAMES,
        default=None,
        help="Modeled opponent used in every calibration rollout.",
    )
    parser.add_argument(
        "--holdout-fraction",
        type=float,
        default=0.0,
        help="Fraction of manifest cases held out for a disjoint validation partition.",
    )
    parser.add_argument("--holdout-seed", default="holdout")
    parser.add_argument(
        "--independent-check",
        type=int,
        default=0,
        metavar="ROLLOUTS",
        help="Re-simulate each selected action with this many fresh unpaired rollouts.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    try:
        report = calibrate_manifest(
            args.manifest,
            budgets=tuple(args.budgets),
            reference_rollouts=args.reference_rollouts,
            policy_name=args.policy,
            opponent_policy_name=args.opponent_policy,
            holdout_fraction=args.holdout_fraction,
            holdout_seed=args.holdout_seed,
        )
        independent_checks: tuple[IndependentEVCheck, ...] = ()
        if args.independent_check > 0:
            manifest = load_benchmark_manifest(args.manifest)
            low_rollouts = min(args.budgets)
            independent_checks = tuple(
                independent_selected_action_check(
                    case,
                    low_rollouts=low_rollouts,
                    independent_rollouts=args.independent_check,
                    policy_name=args.policy,
                    opponent_policy_name=args.opponent_policy,
                )
                for case in manifest.cases
            )
        report = EVCalibrationReport(
            policy_name=report.policy_name,
            reference_rollouts=report.reference_rollouts,
            seed_strategy=report.seed_strategy,
            case_results=report.case_results,
            summaries=report.summaries,
            holdout_summaries=report.holdout_summaries,
            holdout_case_results=report.holdout_case_results,
            holdout_fraction=report.holdout_fraction,
            holdout_seed=report.holdout_seed,
            independent_checks=independent_checks,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    payload = report.as_dict()
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"Policy: {report.policy_name}; reference: {report.reference_rollouts} rollouts")
        for summary in report.summaries:
            print(_format_summary("tune", summary))
        for summary in report.holdout_summaries:
            print(_format_summary("holdout", summary))
        for check in report.independent_checks:
            z = "n/a" if check.z_score is None else f"{check.z_score:+.2f}"
            print(
                f"independent | {check.case} | low={check.low_estimate:.3f} "
                f"fresh={check.independent_mean:.3f} error={check.error:+.3f} z={z}"
            )
    return 0


def _format_summary(partition: str, summary: EVCalibrationSummary) -> str:
    foul = (
        "n/a"
        if summary.mean_selected_foul_probability is None
        else f"{summary.mean_selected_foul_probability:.1%}"
    )
    fantasyland = (
        "n/a"
        if summary.mean_selected_fantasyland_probability is None
        else f"{summary.mean_selected_fantasyland_probability:.1%}"
    )
    royalties = (
        "n/a" if summary.mean_selected_royalties is None else f"{summary.mean_selected_royalties:.2f}"
    )
    return (
        f"{partition:>8} | {summary.budget:>5} rollouts | top-1={summary.top1_agreement_rate:.1%} "
        f"| mean regret={summary.mean_reference_regret:.4f} "
        f"| MAE={summary.mean_absolute_ev_error:.4f} "
        f"| RMSE={summary.root_mean_squared_ev_error:.4f} "
        f"| foul={foul} | FL={fantasyland} | royalties={royalties}"
    )


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "EVCalibrationCase",
    "EVCalibrationReport",
    "EVCalibrationSummary",
    "IndependentEVCheck",
    "calibrate_case",
    "calibrate_manifest",
    "independent_selected_action_check",
    "partition_manifest",
]
