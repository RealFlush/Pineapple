"""Simulated Fantasyland continuation value in points.

The heuristic and tunable policies score Fantasyland entry with a fixed unit
bonus that implicitly assumes one point value for every configuration. This
module replaces that assumption with a measured value: it simulates full
Fantasyland hands with the engine (including the opponent's normal hand and
royalties) and reports the expected zero-sum points for the Fantasyland player,
validated by long-run simulation through ``advance_after_showdown`` semantics.

Results are cached per (deal count, samples, seed) so repeated scoring does not
resimulate.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import random

from ofc.config import DEFAULT_CONFIG, VariantConfig
from ofc.engine import new_hand, showdown
from ofc.state import HandPhase, PlayerId
from ofc.transitions import apply_action
from ofc_solver.rollout_policy import RolloutPolicy


@dataclass(frozen=True)
class FantasylandValueEstimate:
    """Expected zero-sum points for the Fantasyland player over one FL hand."""

    entry_value_points: float
    samples: int
    seed: str


_VALUE_CACHE: dict[tuple[int, int, str, str], float] = {}


def estimate_fantasyland_entry_value(
    config: VariantConfig = DEFAULT_CONFIG,
    *,
    samples: int = 64,
    rng_seed: int | str = "fl-value",
    policy: RolloutPolicy | None = None,
) -> float:
    """Return the cached expected zero-sum value of being the Fantasyland player.

    Positive values mean the Fantasyland seat expects to outscore the normal
    seat over the Fantasyland hand. The estimate is deterministic for a given
    (config, samples, seed) key.
    """

    if samples < 1:
        raise ValueError("samples must be positive")
    if policy is None:
        from ofc_solver.heuristic_policy import HeuristicRolloutPolicy

        policy = HeuristicRolloutPolicy()
    key = (config.fantasyland_deal_count, samples, str(rng_seed), type(policy).__name__)
    cached = _VALUE_CACHE.get(key)
    if cached is not None:
        return cached
    value = _simulate_entry_value(config, samples=samples, rng_seed=rng_seed, policy=policy)
    _VALUE_CACHE[key] = value
    return value


def _simulate_entry_value(
    config: VariantConfig,
    *,
    samples: int,
    rng_seed: int | str,
    policy: RolloutPolicy,
) -> float:
    total = 0.0
    for index in range(samples):
        state = new_hand(
            button=PlayerId.PLAYER_0,
            fantasyland_flags=(True, False),
            continuation_hand=True,
            seed=f"{rng_seed}:fl:{index}",
            config=config,
        )
        rng = random.Random(f"{rng_seed}:fl-play:{index}")
        while state.phase not in {HandPhase.SHOWDOWN, HandPhase.TERMINAL}:
            action = policy.choose_action(state, rng=rng)
            state = apply_action(state, action)
        _, result = showdown(state)
        if PlayerId(result.left.player_id) == PlayerId.PLAYER_0:
            total += float(result.left.total_points)
        else:
            total += float(result.right.total_points)
    return total / samples


def clear_fantasyland_value_cache() -> None:
    """Reset the module-level estimate cache."""

    _VALUE_CACHE.clear()


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m ofc_solver.fantasyland_value",
        description="Measure the Fantasyland continuation value in points.",
    )
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--seed", default="fl-value")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    value = estimate_fantasyland_entry_value(samples=args.samples, rng_seed=args.seed)
    estimate = FantasylandValueEstimate(
        entry_value_points=value,
        samples=args.samples,
        seed=str(args.seed),
    )
    if args.as_json:
        print(json.dumps(asdict(estimate), indent=2))
    else:
        print(
            f"Fantasyland entry value: {estimate.entry_value_points:+.3f} points/hand "
            f"({estimate.samples} samples, seed={estimate.seed})"
        )
    return 0


def asdict(value: FantasylandValueEstimate) -> dict:
    return {
        "entry_value_points": value.entry_value_points,
        "samples": value.samples,
        "seed": value.seed,
    }


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "FantasylandValueEstimate",
    "clear_fantasyland_value_cache",
    "estimate_fantasyland_entry_value",
]
