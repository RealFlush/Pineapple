"""Evolutionary weight tuning for TunableRolloutPolicy via self-play.

The champion weights play a match against mutated candidate weights each
iteration; a candidate becomes the new champion when it outscores the
champion on average. Everything is seeded and therefore reproducible.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import argparse

from ofc_solver.selfplay import MatchSummary, play_match
from ofc_solver.tunable_policy import TunableRolloutPolicy, TunableWeights, WEIGHT_FIELDS


MIN_WEIGHT = 0.05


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


@dataclass(frozen=True)
class TuningIteration:
    """Outcome of one champion-versus-candidate evaluation."""

    iteration: int
    accepted: bool
    mean_zero_sum_points: float
    candidate_foul_rate: float
    champion_foul_rate: float
    candidate: TunableWeights


@dataclass(frozen=True)
class TuningResult:
    """Final champion weights plus the full iteration history."""

    champion: TunableWeights
    history: tuple[TuningIteration, ...]
    champion_match: MatchSummary


def mutate_weights(
    weights: TunableWeights,
    *,
    rng: random.Random,
    scale: float,
) -> TunableWeights:
    """Return a copy of the weights with every component perturbed multiplicatively."""

    values = {}
    for name in WEIGHT_FIELDS:
        factor = 1.0 + rng.uniform(-scale, scale)
        values[name] = max(MIN_WEIGHT, getattr(weights, name) * factor)
    return TunableWeights(**values)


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
    if workers <= 1:
        return play_match((candidate_policy, opponent_policy), hands=hands, seed=seed)
    bounds = _chunk_bounds(hands, workers)
    blocks = [
        ((candidate_policy, opponent_policy), size, seed, index)
        for index, (_, size) in enumerate(bounds)
    ]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return _combine_summaries(tuple(executor.map(_play_block, blocks)))


def tune_weights(config: TuningConfig) -> TuningResult:
    """Run iterative champion-versus-mutant self-play and return the final champion."""

    if config.hands_per_eval < 1 or config.iterations < 1:
        raise ValueError("Tuning requires at least one iteration and one hand per evaluation")

    rng = random.Random(f"{config.seed}:tuning")
    champion = TunableWeights()
    history: list[TuningIteration] = []

    for iteration in range(1, config.iterations + 1):
        candidate = mutate_weights(champion, rng=rng, scale=config.mutation_scale)
        match = evaluate_weights(
            candidate,
            champion,
            hands=config.hands_per_eval,
            seed=f"{config.seed}:iter{iteration}",
            fantasyland_bottom_options=config.fantasyland_bottom_options,
            workers=config.workers,
        )
        accepted = match.mean_zero_sum_points > config.accept_margin
        if accepted:
            champion = candidate
        history.append(
            TuningIteration(
                iteration=iteration,
                accepted=accepted,
                mean_zero_sum_points=match.mean_zero_sum_points,
                candidate_foul_rate=match.player_0_foul_rate,
                champion_foul_rate=match.player_1_foul_rate,
                candidate=candidate,
            )
        )

    champion_match = evaluate_weights(
        champion,
        TunableWeights(),
        hands=config.hands_per_eval,
        seed=f"{config.seed}:final",
        fantasyland_bottom_options=config.fantasyland_bottom_options,
        workers=config.workers,
    )
    return TuningResult(champion=champion, history=tuple(history), champion_match=champion_match)


def save_tuning_result(result: TuningResult, path: Path) -> None:
    """Write the champion weights and history to a JSON file."""

    payload = {
        "champion_weights": asdict(result.champion),
        "accepted_iterations": sum(1 for entry in result.history if entry.accepted),
        "history": [
            {
                "iteration": entry.iteration,
                "accepted": entry.accepted,
                "mean_zero_sum_points": entry.mean_zero_sum_points,
                "candidate_foul_rate": entry.candidate_foul_rate,
                "champion_foul_rate": entry.champion_foul_rate,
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
        description="Tune TunableRolloutPolicy weights by self-play evolution.",
    )
    parser.add_argument("--hands-per-eval", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--mutation-scale", type=float, default=0.15)
    parser.add_argument("--seed", default="ofc-selfplay")
    parser.add_argument("--fantasyland-bottom-options", type=int, default=10)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", default="tuned_weights.json")
    args = parser.parse_args(argv)

    config = TuningConfig(
        hands_per_eval=args.hands_per_eval,
        iterations=args.iterations,
        mutation_scale=args.mutation_scale,
        seed=args.seed,
        fantasyland_bottom_options=args.fantasyland_bottom_options,
        workers=args.workers,
    )
    result = tune_weights(config)
    output_path = Path(args.output)
    save_tuning_result(result, output_path)

    accepted = sum(1 for entry in result.history if entry.accepted)
    print(f"Tuned weights written to {output_path}")
    print(
        f"Iterations: {len(result.history)}, accepted: {accepted}, "
        f"champion mean score vs defaults: {result.champion_match.mean_zero_sum_points:.3f}"
    )
    print("Champion weights:")
    for name in WEIGHT_FIELDS:
        print(f"  {name}: {getattr(result.champion, name):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
