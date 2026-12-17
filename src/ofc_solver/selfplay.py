"""Self-play arena: two policies play full OFC hands and matches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

from ofc.config import DEFAULT_CONFIG, VariantConfig
from ofc.deck import make_deck
from ofc.engine import new_hand, showdown
from ofc.scoring import TerminalResult, is_foul
from ofc.state import GameState, HandPhase, PlayerId, PLAYER_ORDER, effective_board
from ofc.transitions import advance_after_showdown, apply_action
from ofc_solver.rollout_policy import RandomRolloutPolicy, RolloutPolicy
from ofc_solver.tunable_policy import TunableRolloutPolicy, TunableWeights


@dataclass(frozen=True)
class HandSummary:
    """Aggregate outcome of one completed hand from PLAYER_0's perspective."""

    hand_number: int
    zero_sum_points: int
    player_0_foul: bool
    player_1_foul: bool
    player_0_fantasyland: bool
    player_1_fantasyland: bool
    next_fantasyland_flags: tuple[bool, bool]


@dataclass(frozen=True)
class MatchSummary:
    """Aggregate outcome of a multi-hand match between two policies."""

    hands: tuple[HandSummary, ...]
    player_0_total_points: int
    player_1_total_points: int
    mean_zero_sum_points: float
    player_0_foul_rate: float
    player_1_foul_rate: float
    player_0_fantasyland_rate: float
    player_1_fantasyland_rate: float

    @property
    def player_0_hand_win_rate(self) -> float:
        if not self.hands:
            return 0.0
        wins = sum(1 for hand in self.hands if hand.zero_sum_points > 0)
        return wins / len(self.hands)


def play_hand(
    policies: tuple[RolloutPolicy, RolloutPolicy],
    *,
    seed: int | str,
    button: PlayerId = PlayerId.PLAYER_0,
    fantasyland_flags: tuple[bool, bool] = (False, False),
    continuation_hand: bool = False,
    hand_number: int = 1,
    config: VariantConfig = DEFAULT_CONFIG,
) -> tuple[GameState, TerminalResult, HandSummary]:
    """Play one hand to showdown and return the terminal state, result, and summary."""

    if len(policies) != len(PLAYER_ORDER):
        raise ValueError("Self-play requires exactly two policies")

    state = new_hand(
        button=button,
        fantasyland_flags=fantasyland_flags,
        seed=seed,
        continuation_hand=continuation_hand,
        hand_number=hand_number,
        config=config,
    )
    rng_by_player = {
        player: random.Random(f"{seed}:{hand_number}:{player.value}") for player in PLAYER_ORDER
    }
    policy_by_player = dict(zip(PLAYER_ORDER, policies))

    while state.phase not in {HandPhase.SHOWDOWN, HandPhase.TERMINAL}:
        action = policy_by_player[state.acting_player].choose_action(
            state,
            rng=rng_by_player[state.acting_player],
        )
        state = apply_action(state, action)

    terminal_state, result = showdown(state)
    zero_sum = result.left.total_points - result.right.total_points
    if PlayerId(result.left.player_id) != PlayerId.PLAYER_0:
        zero_sum = -zero_sum
    boards = tuple(effective_board(player, reveal_concealed=True) for player in terminal_state.players)
    summary = HandSummary(
        hand_number=terminal_state.hand_number,
        zero_sum_points=zero_sum,
        player_0_foul=is_foul(boards[0]),
        player_1_foul=is_foul(boards[1]),
        player_0_fantasyland=terminal_state.players[0].fantasyland_active,
        player_1_fantasyland=terminal_state.players[1].fantasyland_active,
        next_fantasyland_flags=terminal_state.next_hand_fantasyland,
    )
    return terminal_state, result, summary


def play_match(
    policies: tuple[RolloutPolicy, RolloutPolicy],
    *,
    hands: int,
    seed: int | str,
    config: VariantConfig = DEFAULT_CONFIG,
) -> MatchSummary:
    """Play a multi-hand match with Fantasyland continuation hands."""

    if hands < 1:
        raise ValueError("A match requires at least one hand")

    summaries: list[HandSummary] = []
    button = PlayerId.PLAYER_0
    fantasyland_flags = (False, False)
    continuation_hand = False

    for hand_number in range(1, hands + 1):
        terminal_state, result, summary = play_hand(
            policies,
            seed=f"{seed}:{hand_number}",
            button=button,
            fantasyland_flags=fantasyland_flags,
            continuation_hand=continuation_hand,
            hand_number=hand_number,
            config=config,
        )
        summaries.append(summary)
        next_deck = make_deck(seed=f"{seed}:{hand_number + 1}")
        next_state = advance_after_showdown(terminal_state, result, next_deck)
        button = next_state.button
        fantasyland_flags = next_state.next_hand_fantasyland
        continuation_hand = any(fantasyland_flags)

    return summarize_hands(tuple(summaries))


def summarize_hands(summaries: tuple[HandSummary, ...]) -> MatchSummary:
    """Aggregate hand summaries into a match summary."""

    hand_count = len(summaries)
    if hand_count == 0:
        raise ValueError("Cannot summarize an empty hand list")
    player_0_total = sum(hand.zero_sum_points for hand in summaries)
    fouls_0 = sum(1 for hand in summaries if hand.player_0_foul)
    fouls_1 = sum(1 for hand in summaries if hand.player_1_foul)
    fantasyland_0 = sum(1 for hand in summaries if hand.player_0_fantasyland)
    fantasyland_1 = sum(1 for hand in summaries if hand.player_1_fantasyland)
    return MatchSummary(
        hands=summaries,
        player_0_total_points=player_0_total,
        player_1_total_points=-player_0_total,
        mean_zero_sum_points=player_0_total / hand_count,
        player_0_foul_rate=fouls_0 / hand_count,
        player_1_foul_rate=fouls_1 / hand_count,
        player_0_fantasyland_rate=fantasyland_0 / hand_count,
        player_1_fantasyland_rate=fantasyland_1 / hand_count,
    )


def policy_from_name(name: str, *, weights: TunableWeights | None = None) -> RolloutPolicy:
    """Return a self-play policy by stable CLI name."""

    if name == "random":
        return RandomRolloutPolicy()
    if name == "heuristic":
        from ofc_solver.heuristic_policy import HeuristicRolloutPolicy

        return HeuristicRolloutPolicy()
    if name == "tuned":
        return TunableRolloutPolicy(weights=weights or TunableWeights())
    if name == "population":
        from ofc_solver.opponent_model import PopulationOpponentPolicy

        return PopulationOpponentPolicy()
    raise ValueError(f"Unsupported self-play policy: {name!r}. Supported: random, heuristic, tuned, population.")


def _match_main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for playing a match between two policies."""

    import argparse
    from dataclasses import asdict
    import json

    from ofc_solver.weight_tuner import load_weights

    parser = argparse.ArgumentParser(
        prog="python3 -m ofc_solver.selfplay",
        description="Play a self-play match between two policies.",
    )
    parser.add_argument("--policy-a", default="heuristic", help="PLAYER_0 policy: random, heuristic, tuned, population")
    parser.add_argument("--policy-b", default="tuned", help="PLAYER_1 policy: random, heuristic, tuned, population")
    parser.add_argument("--weights-a", default=None, help="Weights JSON for a tuned PLAYER_0")
    parser.add_argument("--weights-b", default=None, help="Weights JSON for a tuned PLAYER_1")
    parser.add_argument("--hands", type=int, default=100)
    parser.add_argument("--seed", default="ofc-selfplay")
    args = parser.parse_args(argv)

    weights_a = load_weights(Path(args.weights_a)) if args.weights_a else None
    weights_b = load_weights(Path(args.weights_b)) if args.weights_b else None
    policies = (
        policy_from_name(args.policy_a, weights=weights_a),
        policy_from_name(args.policy_b, weights=weights_b),
    )
    match = play_match(policies, hands=args.hands, seed=args.seed)
    print(
        json.dumps(
            {
                "policy_a": args.policy_a,
                "policy_b": args.policy_b,
                "hands": args.hands,
                "seed": str(args.seed),
                "player_0_total_points": match.player_0_total_points,
                "player_0_hand_win_rate": match.player_0_hand_win_rate,
                "mean_zero_sum_points": match.mean_zero_sum_points,
                "player_0_foul_rate": match.player_0_foul_rate,
                "player_1_foul_rate": match.player_1_foul_rate,
                "player_0_fantasyland_rate": match.player_0_fantasyland_rate,
                "player_1_fantasyland_rate": match.player_1_fantasyland_rate,
                "hand_summaries": [asdict(hand) for hand in match.hands],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_match_main())


__all__ = [
    "HandSummary",
    "MatchSummary",
    "play_hand",
    "play_match",
    "policy_from_name",
    "summarize_hands",
]
