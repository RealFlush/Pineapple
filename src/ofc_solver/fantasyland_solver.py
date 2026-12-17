"""Simulation-based evaluation of Fantasyland 14-card set decisions.

The heuristic policy proposes a bounded set of candidate 13+1 layouts. Each
candidate is scored by playing the rest of the hand to showdown: the deck and
the dealt cards are fixed by the engine state, so the only randomness across
candidates is the simulated opponent policy. Every candidate is evaluated
against the same opponent worlds (common random numbers), which makes the
mean-value comparison between candidates low-variance.

The reported value is the Fantasyland player's expected zero-sum points,
including row points, scoop, royalties, and the opponent's result. Foul risk
and Fantasyland continuation are deterministic properties of the candidate
layout and reported alongside the EV.
"""

from __future__ import annotations

from dataclasses import dataclass
import random

from ofc.actions import SetFantasylandHandAction
from ofc.config import DEFAULT_CONFIG, VariantConfig
from ofc.engine import showdown
from ofc.scoring import is_foul, royalties_for_board
from ofc.state import GameState, HandPhase, PlayerId, effective_board, get_player
from ofc.transitions import apply_action
from ofc.fantasyland import qualifies_to_stay_in_fantasyland
from ofc_solver.heuristic_policy import HeuristicRolloutPolicy
from ofc_solver.opponent_model import PopulationOpponentPolicy
from ofc_solver.rollout_policy import RolloutPolicy


@dataclass(frozen=True)
class FantasylandSetEstimate:
    """Simulation estimate for one Fantasyland set candidate."""

    action: SetFantasylandHandAction
    action_index: int
    heuristic_score: float
    reasons: tuple[str, ...]
    mean_value: float
    stddev: float
    foul: bool
    stays_in_fantasyland: bool
    mean_royalties: float
    sample_count: int


def rank_fantasyland_sets(
    state: GameState,
    *,
    max_candidates: int = 8,
    worlds: int = 8,
    opponent_policy: RolloutPolicy | None = None,
    rng_seed: int | str = "fantasyland-solver",
    config: VariantConfig = DEFAULT_CONFIG,
) -> tuple[FantasylandSetEstimate, ...]:
    """Rank Fantasyland set candidates by simulated expected points.

    Candidates come from the heuristic form policy; values come from paired
    opponent simulations. Results are sorted by mean value descending.
    """

    if state.phase != HandPhase.FANTASYLAND_SET:
        raise ValueError(f"Fantasyland set ranking requires FANTASYLAND_SET phase, got {state.phase.value}")
    if max_candidates < 1 or worlds < 1:
        raise ValueError("max_candidates and worlds must be positive")

    policy = opponent_policy if opponent_policy is not None else PopulationOpponentPolicy()
    scored = HeuristicRolloutPolicy().rank_actions(state)[:max_candidates]
    hero = state.acting_player

    estimates: list[FantasylandSetEstimate] = []
    for index, item in enumerate(scored):
        assert isinstance(item.action, SetFantasylandHandAction)
        action = item.action
        after_set = apply_action(state, action)
        hero_after = get_player(after_set, hero)
        hero_board = effective_board(hero_after, reveal_concealed=True)
        foul = is_foul(hero_board)
        stays = qualifies_to_stay_in_fantasyland(hero_board)
        royalties = 0 if foul else royalties_for_board(hero_board, config)

        values: list[float] = []
        for world_index in range(worlds):
            world = after_set
            rng = random.Random(f"{rng_seed}:w{world_index}")
            guard = 0
            while world.phase not in {HandPhase.SHOWDOWN, HandPhase.TERMINAL}:
                guard += 1
                if guard > 30:
                    raise RuntimeError("Fantasyland simulation exceeded safety limit")
                world = apply_action(world, policy.choose_action(world, rng=rng))
            _, result = showdown(world)
            left, right = result.left, result.right
            if PlayerId(left.player_id) == hero:
                values.append(float(left.total_points))
            else:
                values.append(float(right.total_points))

        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        estimates.append(
            FantasylandSetEstimate(
                action=action,
                action_index=index,
                heuristic_score=item.score,
                reasons=item.reasons,
                mean_value=mean,
                stddev=variance ** 0.5,
                foul=foul,
                stays_in_fantasyland=stays,
                mean_royalties=float(royalties),
                sample_count=len(values),
            )
        )
    return tuple(sorted(estimates, key=lambda estimate: -estimate.mean_value))


def best_fantasyland_action(
    state: GameState,
    *,
    opponent_policy: RolloutPolicy | None = None,
    rng_seed: int | str = "fantasyland-solver",
    max_candidates: int = 8,
    worlds: int = 8,
) -> SetFantasylandHandAction:
    """Return the highest-EV Fantasyland set action for the acting player."""

    return rank_fantasyland_sets(
        state,
        max_candidates=max_candidates,
        worlds=worlds,
        opponent_policy=opponent_policy,
        rng_seed=rng_seed,
    )[0].action


__all__ = [
    "FantasylandSetEstimate",
    "best_fantasyland_action",
    "rank_fantasyland_sets",
]
