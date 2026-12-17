"""Board prospect probabilities from joint simulation of future draws.

For a target player the engine simulates the remainder of the current hand many
times with sampled unseen cards and a fast placement policy, then aggregates the
final board outcomes. Because every sample deals the whole remaining hand, the
joint distribution is respected: one physical card can only end up in one row,
and shared unseen cards are consumed by both seats in correct turn order.

This module answers board-level questions (foul risk, Fantasyland chances,
expected royalties, per-row category odds). It does not rank moves; use the
Monte Carlo solver for that.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import random
from typing import Any

from ofc.board import Board, RowName, row_capacity
from ofc.evaluator import evaluate_five_card_row, evaluate_top_row
from ofc.fantasyland import qualifies_for_fantasyland, qualifies_to_stay_in_fantasyland
from ofc.scoring import is_foul, royalties_for_board
from ofc.state import GameState, HandPhase, PlayerId, effective_board, get_player
from ofc.transitions import apply_action
from ofc_analysis.observation import PlayerObservation, project_observation
from ofc_solver.rollout_policy import RolloutPolicy
from ofc_solver.sampler import sample_state
from ofc_solver.tunable_policy import TunableRolloutPolicy


ROW_ORDER = (RowName.TOP, RowName.MIDDLE, RowName.BOTTOM)


@dataclass(frozen=True)
class RowProspects:
    """Category distribution for one row's final composition."""

    row: str
    category_probabilities: tuple[tuple[str, float], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "row": self.row,
            "category_probabilities": [
                {"category": name, "probability": probability}
                for name, probability in self.category_probabilities
            ],
        }


@dataclass(frozen=True)
class ProspectReport:
    """Aggregated board prospects for one player over simulated hands."""

    samples: int
    foul_probability: float
    fantasyland_probability: float
    expected_royalties: float
    rows: tuple[RowProspects, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "samples": self.samples,
            "foul_probability": self.foul_probability,
            "fantasyland_probability": self.fantasyland_probability,
            "expected_royalties": self.expected_royalties,
            "rows": [row.as_dict() for row in self.rows],
        }


def estimate_board_prospects_from_state(
    state: GameState,
    *,
    player_id: PlayerId,
    samples: int = 200,
    rng_seed: int | str | None = None,
    policy: RolloutPolicy | None = None,
) -> ProspectReport:
    """Estimate board prospects for one player from an exact engine state."""

    observation = project_observation(state, player_id)
    return estimate_board_prospects_from_observation(
        observation,
        samples=samples,
        rng_seed=rng_seed,
        policy=policy,
    )


def estimate_board_prospects_from_observation(
    observation: PlayerObservation,
    *,
    samples: int = 200,
    rng_seed: int | str | None = None,
    policy: RolloutPolicy | None = None,
) -> ProspectReport:
    """Estimate board prospects for the observer from their information set.

    Every sample draws a fresh hidden-card assignment consistent with the
    observation, so the reported probabilities account for all unknown cards
    including the opponent's hidden discards.
    """

    if samples < 1:
        raise ValueError("samples must be positive")
    placement_policy = policy or TunableRolloutPolicy()
    player_id = observation.observer

    foul_count = 0
    fantasyland_count = 0
    royalties_total = 0
    category_counts: dict[str, dict[str, int]] = {row.value: {} for row in ROW_ORDER}

    for index in range(samples):
        sampled = sample_state(
            observation,
            rng=random.Random(f"{rng_seed}:prospect-state:{index}"),
        )
        final_state = _simulate_hand_to_terminal(
            sampled.state,
            policy=placement_policy,
            rng=random.Random(f"{rng_seed}:prospect-play:{index}"),
        )
        player_state = get_player(final_state, player_id)
        board = effective_board(player_state, reveal_concealed=True)
        if is_foul(board):
            foul_count += 1
        else:
            royalties_total += royalties_for_board(board, final_state.config)
        fantasyland_active = player_state.fantasyland_active
        qualifies = (
            qualifies_to_stay_in_fantasyland(board)
            if fantasyland_active
            else qualifies_for_fantasyland(board)
        )
        if qualifies:
            fantasyland_count += 1
        for row in ROW_ORDER:
            category = _row_category(board, row, final_state.config)
            category_counts[row.value][category] = category_counts[row.value].get(category, 0) + 1

    rows = tuple(
        RowProspects(
            row=row.value,
            category_probabilities=tuple(
                sorted(
                    (
                        (category, count / samples)
                        for category, count in category_counts[row.value].items()
                    ),
                    key=lambda item: -item[1],
                )
            ),
        )
        for row in ROW_ORDER
    )
    return ProspectReport(
        samples=samples,
        foul_probability=foul_count / samples,
        fantasyland_probability=fantasyland_count / samples,
        expected_royalties=royalties_total / samples,
        rows=rows,
    )


def _simulate_hand_to_terminal(
    state: GameState,
    *,
    policy: RolloutPolicy,
    rng: random.Random,
) -> GameState:
    while state.phase not in {HandPhase.SHOWDOWN, HandPhase.TERMINAL}:
        action = policy.choose_action(state, rng=rng)
        state = apply_action(state, action)
    return state


def _row_category(board: Board, row: RowName, config) -> str:
    cards = {
        RowName.TOP: board.top,
        RowName.MIDDLE: board.middle,
        RowName.BOTTOM: board.bottom,
    }[row]
    if len(cards) != row_capacity(row, config):
        return "incomplete"
    if row is RowName.TOP:
        return evaluate_top_row(cards).category.name
    return evaluate_five_card_row(cards).category.name


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m ofc_solver.probability_engine",
        description="Estimate board prospect probabilities for one seat.",
    )
    parser.add_argument("scenario", help="Path to a scenario JSON file")
    parser.add_argument("--observer", required=True, help="player_0 or player_1")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", default="prospects")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    from ofc_analysis.scenario import load_scenario

    scenario = load_scenario(args.scenario)
    observer = PlayerId(args.observer)
    report = estimate_board_prospects_from_state(
        scenario.state,
        player_id=observer,
        samples=args.samples,
        rng_seed=args.seed,
    )
    payload = report.as_dict()
    payload["observer"] = observer.value
    payload["phase"] = scenario.state.phase.value
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"Observer: {observer.value} ({scenario.state.phase.value}); {args.samples} samples")
        print(f"Foul probability:        {report.foul_probability:.1%}")
        print(f"Fantasyland probability: {report.fantasyland_probability:.1%}")
        print(f"Expected royalties:      {report.expected_royalties:.2f}")
        for row in report.rows:
            top = ", ".join(
                f"{category}={probability:.1%}"
                for category, probability in row.category_probabilities[:4]
            )
            print(f"  {row.row:>6}: {top}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "ProspectReport",
    "RowProspects",
    "estimate_board_prospects_from_observation",
    "estimate_board_prospects_from_state",
]
