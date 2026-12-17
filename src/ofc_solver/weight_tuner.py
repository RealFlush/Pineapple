"""Evolutionary weight tuning for TunableRolloutPolicy via self-play.

Each iteration plays paired champion-versus-mutant matches with seat swapping,
across several independent seed blocks, and promotes the mutant only when the
paired advantage is statistically credible and the guardrail metrics hold.
An optional held-out validation set must confirm the advantage before the
candidate becomes champion. Everything is seeded and therefore reproducible.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from statistics import NormalDist
import argparse

from ofc_solver.selfplay import MatchSummary, play_match
from ofc_solver.tunable_policy import TunableRolloutPolicy, TunableWeights, WEIGHT_FIELDS


MIN_WEIGHT = 0.05
MIN_SIGMA = 0.01
MAX_SIGMA = 1.0
SUCCESS_TARGET = 0.2


@dataclass(frozen=True)
class TuningConfig:
    """Parameters of one tuning run."""

    hands_per_eval: int = 100
    iterations: int = 50
    mutation_scale: float = 0.15
    seed: int | str = "ofc-selfplay"
    fantasyland_bottom_options: int = 10
    accept_margin: float = 0.0
    workers: int = 1
    evals_per_iteration: int = 1
    confidence_level: float = 0.95
    max_foul_rate_increase: float = 0.05
    validation_hands: int = 0
    validation_seed: int | str = "ofc-validation"
    adapt_step_size: bool = True


@dataclass(frozen=True)
class PairedEvaluation:
    """One paired champion-versus-candidate evaluation block."""

    advantage: float
    candidate_foul_rate: float
    champion_foul_rate: float
    candidate_fantasyland_rate: float
    champion_fantasyland_rate: float


@dataclass(frozen=True)
class TuningIteration:
    """Outcome of one champion-versus-candidate evaluation."""

    iteration: int
    accepted: bool
    mean_paired_advantage: float
    ci_lower: float | None
    ci_upper: float | None
    sigma: float
    candidate_foul_rate: float
    champion_foul_rate: float
    validation_advantage: float | None
    candidate: TunableWeights


@dataclass(frozen=True)
class TuningResult:
    """Final champion weights plus the full iteration history."""

    champion: TunableWeights
    history: tuple[TuningIteration, ...]
    champion_match: MatchSummary
    final_sigma: float


def mutate_weights(
    weights: TunableWeights,
    *,
    rng: random.Random,
    scale: float,
) -> TunableWeights:
    """Return a copy of the weights with every component perturbed multiplicatively."""

    values = {}
    for name in WEIGHT_FIELDS:
        factor = 1.0 + rng.gauss(0.0, scale)
        values[name] = max(MIN_WEIGHT, getattr(weights, name) * factor)
    return TunableWeights(**values)


def _play_side_match(
    player_0_policy,
    player_1_policy,
    *,
    hands: int,
    seed: int | str,
    workers: int,
) -> MatchSummary:
    if workers <= 1:
        return play_match((player_0_policy, player_1_policy), hands=hands, seed=seed)
    bounds = _chunk_bounds(hands, workers)
    blocks = [
        ((player_0_policy, player_1_policy), size, seed, index)
        for index, (_, size) in enumerate(bounds)
    ]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return _combine_summaries(tuple(executor.map(_play_block, blocks)))


def evaluate_paired_advantage(
    candidate: TunableWeights,
    champion: TunableWeights,
    *,
    hands: int,
    seed: int | str,
    fantasyland_bottom_options: int = 10,
    workers: int = 1,
) -> PairedEvaluation:
    """Play seat-swapped matches and return the candidate's paired advantage.

    Match A gives the candidate PLAYER_0; match B gives the champion PLAYER_0.
    Averaging the two seat orders cancels seat bias, and the same seed pair is
    used for both orders so the difference is paired.
    """

    candidate_policy = TunableRolloutPolicy(
        weights=candidate,
        fantasyland_bottom_options=fantasyland_bottom_options,
    )
    champion_policy = TunableRolloutPolicy(
        weights=champion,
        fantasyland_bottom_options=fantasyland_bottom_options,
    )
    match_a = _play_side_match(
        candidate_policy,
        champion_policy,
        hands=hands,
        seed=f"{seed}:cand-p0",
        workers=workers,
    )
    match_b = _play_side_match(
        champion_policy,
        candidate_policy,
        hands=hands,
        seed=f"{seed}:champ-p0",
        workers=workers,
    )
    advantage = 0.5 * (match_a.mean_zero_sum_points - match_b.mean_zero_sum_points)
    candidate_foul_rate = 0.5 * (match_a.player_0_foul_rate + match_b.player_1_foul_rate)
    champion_foul_rate = 0.5 * (match_a.player_1_foul_rate + match_b.player_0_foul_rate)
    candidate_fantasyland_rate = 0.5 * (match_a.player_0_fantasyland_rate + match_b.player_1_fantasyland_rate)
    champion_fantasyland_rate = 0.5 * (match_a.player_1_fantasyland_rate + match_b.player_0_fantasyland_rate)
    return PairedEvaluation(
        advantage=advantage,
        candidate_foul_rate=candidate_foul_rate,
        champion_foul_rate=champion_foul_rate,
        candidate_fantasyland_rate=candidate_fantasyland_rate,
        champion_fantasyland_rate=champion_fantasyland_rate,
    )


def _chunk_bounds(total_hands: int, chunks: int) -> tuple[tuple[int, int], ...]:
    per_chunk, remainder = divmod(total_hands, chunks)
    bounds = []
    start = 0
    for index in range(chunks):
        size = per_chunk + (1 if index < remainder else 0)
        if size:
            bounds.append((start, size))
        start += size
    return tuple(bounds)


def _play_block(args: tuple) -> MatchSummary:
    policies, hands, seed, block_index = args
    return play_match(policies, hands=hands, seed=f"{seed}:block{block_index}")


def _combine_summaries(summaries: tuple[MatchSummary, ...]) -> MatchSummary:
    from ofc_solver.selfplay import summarize_hands

    all_hands = tuple(hand for summary in summaries for hand in summary.hands)
    return summarize_hands(all_hands)


def evaluate_weights(
    candidate: TunableWeights,
    opponent: TunableWeights,
    *,
    hands: int,
    seed: int | str,
    fantasyland_bottom_options: int = 10,
    workers: int = 1,
) -> MatchSummary:
    """Play candidate (PLAYER_0) against opponent (PLAYER_1) and return the match summary."""

    candidate_policy = TunableRolloutPolicy(
        weights=candidate,
        fantasyland_bottom_options=fantasyland_bottom_options,
    )
    opponent_policy = TunableRolloutPolicy(
        weights=opponent,
        fantasyland_bottom_options=fantasyland_bottom_options,
    )
    return _play_side_match(
        candidate_policy,
        opponent_policy,
        hands=hands,
        seed=seed,
        workers=workers,
    )


def _paired_interval(
    advantages: tuple[float, ...],
    confidence_level: float,
) -> tuple[float | None, float | None]:
    if len(advantages) < 2:
        return None, None
    mean = sum(advantages) / len(advantages)
    variance = sum((value - mean) ** 2 for value in advantages) / (len(advantages) - 1)
    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence_level) / 2.0)
    half_width = z * (variance / len(advantages)) ** 0.5
    return mean - half_width, mean + half_width


def tune_weights(config: TuningConfig) -> TuningResult:
    """Run iterative paired self-play and return the final champion."""

    if config.hands_per_eval < 1 or config.iterations < 1 or config.evals_per_iteration < 1:
        raise ValueError("Tuning requires positive iterations, evals per iteration, and hands")
    if not 0.0 < config.confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")

    rng = random.Random(f"{config.seed}:tuning")
    champion = TunableWeights()
    sigma = config.mutation_scale
    history: list[TuningIteration] = []
    recent_wins: list[bool] = []

    for iteration in range(1, config.iterations + 1):
        candidate = mutate_weights(champion, rng=rng, scale=sigma)
        evaluations = tuple(
            evaluate_paired_advantage(
                candidate,
                champion,
                hands=config.hands_per_eval,
                seed=f"{config.seed}:iter{iteration}:eval{eval_index}",
                fantasyland_bottom_options=config.fantasyland_bottom_options,
                workers=config.workers,
            )
            for eval_index in range(config.evals_per_iteration)
        )
        advantages = tuple(item.advantage for item in evaluations)
        mean_advantage = sum(advantages) / len(advantages)
        ci_lower, ci_upper = _paired_interval(advantages, config.confidence_level)
        candidate_foul_rate = sum(item.candidate_foul_rate for item in evaluations) / len(evaluations)
        champion_foul_rate = sum(item.champion_foul_rate for item in evaluations) / len(evaluations)
        candidate_fantasyland_rate = sum(item.candidate_fantasyland_rate for item in evaluations) / len(evaluations)
        champion_fantasyland_rate = sum(item.champion_fantasyland_rate for item in evaluations) / len(evaluations)

        if ci_lower is not None:
            statistically_credible = ci_lower > config.accept_margin
        else:
            statistically_credible = mean_advantage > config.accept_margin
        foul_guardrail = candidate_foul_rate <= champion_foul_rate + config.max_foul_rate_increase

        validation_advantage: float | None = None
        validation_ok = True
        if statistically_credible and foul_guardrail and config.validation_hands > 0:
            validation = evaluate_paired_advantage(
                candidate,
                champion,
                hands=config.validation_hands,
                seed=f"{config.seed}:validation:iter{iteration}",
                fantasyland_bottom_options=config.fantasyland_bottom_options,
                workers=config.workers,
            )
            validation_advantage = validation.advantage
            validation_ok = validation.advantage > config.accept_margin

        accepted = statistically_credible and foul_guardrail and validation_ok
        if accepted:
            champion = candidate
        history.append(
            TuningIteration(
                iteration=iteration,
                accepted=accepted,
                mean_paired_advantage=mean_advantage,
                ci_lower=ci_lower,
                ci_upper=ci_upper,
                sigma=sigma,
                candidate_foul_rate=candidate_foul_rate,
                champion_foul_rate=champion_foul_rate,
                validation_advantage=validation_advantage,
                candidate=candidate,
            )
        )

        if config.adapt_step_size:
            recent_wins.append(mean_advantage > 0)
            if len(recent_wins) >= 10:
                success_rate = sum(recent_wins) / len(recent_wins)
                sigma = sigma * 1.2 if success_rate > SUCCESS_TARGET else sigma / 1.2
                sigma = min(MAX_SIGMA, max(MIN_SIGMA, sigma))
                recent_wins.clear()

    champion_match = evaluate_weights(
        champion,
        TunableWeights(),
        hands=config.hands_per_eval,
        seed=f"{config.seed}:final",
        fantasyland_bottom_options=config.fantasyland_bottom_options,
        workers=config.workers,
    )
    return TuningResult(
        champion=champion,
        history=tuple(history),
        champion_match=champion_match,
        final_sigma=sigma,
    )


def save_tuning_result(result: TuningResult, path: Path) -> None:
    """Write the champion weights and history to a JSON file."""

    payload = {
        "champion_weights": asdict(result.champion),
        "accepted_iterations": sum(1 for entry in result.history if entry.accepted),
        "final_sigma": result.final_sigma,
        "history": [
            {
                "iteration": entry.iteration,
                "accepted": entry.accepted,
                "mean_paired_advantage": entry.mean_paired_advantage,
                "ci_lower": entry.ci_lower,
                "ci_upper": entry.ci_upper,
                "sigma": entry.sigma,
                "candidate_foul_rate": entry.candidate_foul_rate,
                "champion_foul_rate": entry.champion_foul_rate,
                "validation_advantage": entry.validation_advantage,
                "candidate_weights": asdict(entry.candidate),
            }
            for entry in result.history
        ],
        "final_match_vs_default_weights": {
            "mean_zero_sum_points": result.champion_match.mean_zero_sum_points,
            "player_0_foul_rate": result.champion_match.player_0_foul_rate,
            "player_1_foul_rate": result.champion_match.player_1_foul_rate,
            "player_0_fantasyland_rate": result.champion_match.player_0_fantasyland_rate,
            "player_1_fantasyland_rate": result.champion_match.player_1_fantasyland_rate,
        },
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_weights(path: Path) -> TunableWeights:
    """Load champion weights written by save_tuning_result."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if "champion_weights" in payload:
        payload = payload["champion_weights"]
    return TunableWeights(**{name: float(payload[name]) for name in WEIGHT_FIELDS})


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for weight tuning."""

    parser = argparse.ArgumentParser(
        prog="python3 -m ofc_solver.weight_tuner",
        description="Tune TunableRolloutPolicy weights by paired self-play evolution.",
    )
    parser.add_argument("--hands-per-eval", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--mutation-scale", type=float, default=0.15)
    parser.add_argument("--seed", default="ofc-selfplay")
    parser.add_argument("--fantasyland-bottom-options", type=int, default=10)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--evals-per-iteration", type=int, default=1)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--accept-margin", type=float, default=0.0)
    parser.add_argument(
        "--max-foul-rate-increase",
        type=float,
        default=0.05,
        help="Reject candidates whose foul rate exceeds the champion's by more than this.",
    )
    parser.add_argument(
        "--validation-hands",
        type=int,
        default=0,
        help="Held-out paired hands that must confirm the advantage before promotion.",
    )
    parser.add_argument("--validation-seed", default="ofc-validation")
    parser.add_argument("--no-adapt-step-size", action="store_true")
    parser.add_argument("--output", default="tuned_weights.json")
    args = parser.parse_args(argv)

    config = TuningConfig(
        hands_per_eval=args.hands_per_eval,
        iterations=args.iterations,
        mutation_scale=args.mutation_scale,
        seed=args.seed,
        fantasyland_bottom_options=args.fantasyland_bottom_options,
        workers=args.workers,
        evals_per_iteration=args.evals_per_iteration,
        confidence_level=args.confidence_level,
        accept_margin=args.accept_margin,
        max_foul_rate_increase=args.max_foul_rate_increase,
        validation_hands=args.validation_hands,
        validation_seed=args.validation_seed,
        adapt_step_size=not args.no_adapt_step_size,
    )
    result = tune_weights(config)
    output_path = Path(args.output)
    save_tuning_result(result, output_path)

    accepted = sum(1 for entry in result.history if entry.accepted)
    print(f"Tuned weights written to {output_path}")
    print(
        f"Iterations: {len(result.history)}, accepted: {accepted}, "
        f"final sigma: {result.final_sigma:.4f}, "
        f"champion mean score vs defaults: {result.champion_match.mean_zero_sum_points:.3f}"
    )
    print("Champion weights:")
    for name in WEIGHT_FIELDS:
        print(f"  {name}: {getattr(result.champion, name):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
