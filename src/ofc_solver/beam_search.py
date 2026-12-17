"""Multi-level beam search over sampled future draws.

Instead of scoring only the immediate placement, this module looks ahead over
several draw decisions: it expands legal placements level by level, prunes to a
beam of the most promising board shapes, and evaluates surviving leaves with
greedy-completed rollouts plus exact terminal scoring. Draw composition is
randomized per rollout by shuffling the remaining undealt cards, so leaf values
average over future-card uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import random

from ofc.actions import GameAction
from ofc.deck import DeckState
from ofc.engine import showdown
from ofc.state import GameState, HandPhase, PlayerId, effective_board, get_player, player_index
from ofc.scoring import is_foul
from ofc.transitions import advance_after_showdown, apply_action, legal_actions
from ofc_solver.rollout import RolloutResult, _simulate_to_terminal
from ofc_solver.rollout_policy import RolloutPolicy
from ofc_solver.tunable_policy import TunableRolloutPolicy


@dataclass(frozen=True)
class BeamSearchConfig:
    """Bounds for one multi-level search."""

    samples: int = 8
    beam_width: int = 6
    max_depth: int = 4


@dataclass(frozen=True)
class BeamActionResult:
    """Expected zero-sum outcome of one root action under beam search."""

    value: float
    root_player_fouled_rate: float
    opponent_fouled_rate: float
    root_player_next_fantasyland_rate: float
    opponent_next_fantasyland_rate: float
    nodes: int
    depth_reached: int


def evaluate_root_action_with_beam(
    state: GameState,
    action: GameAction,
    *,
    perspective: PlayerId,
    config: BeamSearchConfig | None = None,
    policy: RolloutPolicy | None = None,
    rng: random.Random,
) -> BeamActionResult:
    """Evaluate one legal root action with multi-level beam search."""

    effective_config = config or BeamSearchConfig()
    if effective_config.samples < 1 or effective_config.beam_width < 1 or effective_config.max_depth < 1:
        raise ValueError("beam search requires positive samples, beam width, and depth")
    completion_policy = policy or TunableRolloutPolicy()
    scorer = TunableRolloutPolicy()

    state_after_root = apply_action(state, action)
    beam = [state_after_root]
    nodes = 1
    depth_reached = 0

    for depth in range(1, effective_config.max_depth + 1):
        if all(item.phase in {HandPhase.SHOWDOWN, HandPhase.TERMINAL} for item in beam):
            break
        children: list[tuple[float, GameState]] = []
        for beam_state in beam:
            if beam_state.phase in {HandPhase.SHOWDOWN, HandPhase.TERMINAL}:
                children.append((_static_value(beam_state, perspective, scorer), beam_state))
                continue
            for child_action in legal_actions(beam_state):
                child = apply_action(beam_state, child_action)
                nodes += 1
                children.append((_static_value(child, perspective, scorer), child))
        if not children:
            break
        children.sort(key=lambda item: -item[0])
        beam = [child for _, child in children[: effective_config.beam_width]]
        depth_reached = depth

    values: list[float] = []
    root_fouls = 0
    opponent_fouls = 0
    root_fantasyland = 0
    opponent_fantasyland = 0
    rollout_count = 0

    for beam_state in beam:
        if beam_state.phase in {HandPhase.SHOWDOWN, HandPhase.TERMINAL}:
            terminal_state, result = (
                showdown(beam_state)
                if beam_state.phase == HandPhase.SHOWDOWN
                else (beam_state, _replay_terminal(beam_state))
            )
            leaf_value = _value_for_player(result, perspective)
            foul_flags = (
                is_foul(effective_board(terminal_state.players[0], reveal_concealed=True)),
                is_foul(effective_board(terminal_state.players[1], reveal_concealed=True)),
            )
            root_foul, opponent_foul = _flags_for_perspective(foul_flags, perspective)
            root_fl, opponent_fl = _flags_for_perspective(
                terminal_state.next_hand_fantasyland,
                perspective,
            )
            values.append(leaf_value)
            root_fouls += root_foul
            opponent_fouls += opponent_foul
            root_fantasyland += root_fl
            opponent_fantasyland += opponent_fl
            rollout_count += 1
            continue

        for sample_index in range(effective_config.samples):
            shuffled = _reshuffle_undealt(beam_state, rng)
            rollout_rng = random.Random(f"{rng.getrandbits(64)}:beam-leaf:{sample_index}")
            terminal_state, result, _ = _simulate_to_terminal(
                shuffled,
                rng=rollout_rng,
                policy=completion_policy,
                root_player=perspective,
            )
            leaf_value = _value_for_player(result, perspective)
            continuation = 0.0
            if any(terminal_state.next_hand_fantasyland):
                from ofc_solver.rollout import simulate_one_fantasyland_continuation

                continuation_result = simulate_one_fantasyland_continuation(
                    terminal_state,
                    result,
                    root_player=perspective,
                    rng=rollout_rng,
                    policy=completion_policy,
                )
                continuation = continuation_result.value
            values.append(leaf_value + continuation)
            root_foul = is_foul(
                effective_board(terminal_state.players[player_index(perspective)], reveal_concealed=True)
            )
            opponent_foul = is_foul(
                effective_board(
                    terminal_state.players[1 - player_index(perspective)],
                    reveal_concealed=True,
                )
            )
            root_fouls += root_foul
            opponent_fouls += opponent_foul
            root_fantasyland += terminal_state.next_hand_fantasyland[player_index(perspective)]
            opponent_fantasyland += terminal_state.next_hand_fantasyland[1 - player_index(perspective)]
            rollout_count += 1

    return BeamActionResult(
        value=sum(values) / len(values),
        root_player_fouled_rate=root_fouls / rollout_count,
        opponent_fouled_rate=opponent_fouls / rollout_count,
        root_player_next_fantasyland_rate=root_fantasyland / rollout_count,
        opponent_next_fantasyland_rate=opponent_fantasyland / rollout_count,
        nodes=nodes,
        depth_reached=depth_reached,
    )


def _static_value(state: GameState, perspective: PlayerId, scorer: TunableRolloutPolicy) -> float:
    """Fast board-shape score used for beam pruning."""

    perspective_score = _board_shape_score(state, perspective, scorer)
    opponent = perspective_score - 2.0 * _board_shape_score(
        state,
        PlayerId.PLAYER_1 if perspective == PlayerId.PLAYER_0 else PlayerId.PLAYER_0,
        scorer,
    )
    return perspective_score + 0.25 * (perspective_score - opponent)


def _board_shape_score(state: GameState, player_id: PlayerId, scorer: TunableRolloutPolicy) -> float:
    player = get_player(state, player_id)
    board = (
        player.concealed_fantasyland_board
        if player.fantasyland_active and player.concealed_fantasyland_board is not None
        else player.board
    )
    if board is None:
        return 0.0
    return scorer._score_board(
        board,
        config=state.config,
        fantasyland_active=player.fantasyland_active,
        discard=None,
    )


def _reshuffle_undealt(state: GameState, rng: random.Random) -> GameState:
    undealt = tuple(state.deck.undealt_cards)
    if not undealt:
        return state
    shuffled = list(undealt)
    rng.shuffle(shuffled)
    return replace(state, deck=DeckState(undealt_cards=tuple(shuffled)))


def _replay_terminal(state: GameState):
    from ofc.scoring import TerminalResult, score_terminal
    from ofc.state import effective_board as _board

    left = _board(state.players[0], reveal_concealed=True)
    right = _board(state.players[1], reveal_concealed=True)
    return score_terminal(
        state.players[0].player_id,
        left,
        state.players[1].player_id,
        right,
        state.config,
    )


def _value_for_player(result, player_id: PlayerId) -> float:
    if PlayerId(result.left.player_id) == player_id:
        return float(result.left.total_points)
    return float(result.right.total_points)


def _flags_for_perspective(flags: tuple[bool, bool], perspective: PlayerId) -> tuple[bool, bool]:
    index = player_index(perspective)
    return flags[index], flags[1 - index]


def rollout_result_from_beam(
    result: BeamActionResult,
    *,
    root_player: PlayerId,
) -> RolloutResult:
    """Wrap a beam result in a RolloutResult so ranking aggregates stay uniform."""

    return RolloutResult(
        root_player=root_player,
        total_value=result.value,
        current_hand_value=result.value,
        continuation_value=0.0,
        continuation_hands_simulated=0,
        root_player_fouled=bool(result.root_player_fouled_rate >= 0.5),
        opponent_fouled=bool(result.opponent_fouled_rate >= 0.5),
        root_player_next_fantasyland=bool(result.root_player_next_fantasyland_rate >= 0.5),
        opponent_next_fantasyland=bool(result.opponent_next_fantasyland_rate >= 0.5),
        root_player_royalties=0,
        opponent_royalties=0,
    )


__all__ = [
    "BeamActionResult",
    "BeamSearchConfig",
    "evaluate_root_action_with_beam",
    "rollout_result_from_beam",
]
