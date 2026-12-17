"""Linear rollout policy with tunable weights for self-play training."""

from __future__ import annotations

from dataclasses import dataclass, fields
import random

from ofc.actions import GameAction, SetFantasylandHandAction
from ofc.board import Board, RowName, board_card_count, board_full
from ofc.state import GameState, HandPhase, get_player
from ofc.transitions import apply_action, legal_actions
from ofc_solver.heuristic_policy import (
    HeuristicRolloutPolicy,
    _compare_cross_rows_cached,
    _five_row_score,
    _open_capacity_bonus,
    _score_discard,
    _shape_penalty,
    _survivability_penalty,
    _terminal_value_for_player,
    _top_row_score,
)
from ofc.scoring import is_foul, royalties_for_board
from ofc.fantasyland import qualifies_for_fantasyland, qualifies_to_stay_in_fantasyland


FOUL_SCORE = -10000.0
CROSS_ROW_VIOLATION_SCORE = -4000.0
ROYALTY_UNIT_SCORE = 40.0
FANTASYLAND_UNIT_SCORE = 500.0


@dataclass(frozen=True)
class TunableWeights:
    """Weights over board features; the defaults reproduce the heuristic scorer."""

    bottom_row: float = 1.25
    middle_row: float = 1.0
    top_row: float = 1.0
    open_capacity: float = 1.0
    shape_penalty: float = 1.0
    survivability: float = 1.0
    discard: float = 1.0
    royalties: float = 1.0
    fantasyland_bonus: float = 1.0


WEIGHT_FIELDS = tuple(field.name for field in fields(TunableWeights))


@dataclass(frozen=True)
class TunableRolloutPolicy:
    """Greedy policy scoring candidate actions by weighted board features.

    Foul and cross-row ordering penalties stay fixed so the tuner cannot
    train the policy toward fouled boards.
    """

    weights: TunableWeights = TunableWeights()
    fantasyland_bottom_options: int = 10
    calibrate_fantasyland_value: bool = False
    fantasyland_value_samples: int = 64
    fantasyland_value_seed: str = "fl-value"

    def choose_action(self, state: GameState, *, rng: random.Random) -> GameAction:
        """Return the highest-scoring legal action, breaking ties with rng."""

        actions = self._candidate_actions(state)
        scored = tuple((self._score_action(state, action), action) for action in actions)
        best_score = max(score for score, _ in scored)
        tied_best = tuple(action for score, action in scored if score == best_score)
        return tied_best[rng.randrange(len(tied_best))]

    def _candidate_actions(self, state: GameState) -> tuple[GameAction, ...]:
        if state.phase == HandPhase.FANTASYLAND_SET:
            return HeuristicRolloutPolicy(
                fantasyland_bottom_options=self.fantasyland_bottom_options,
            )._fantasyland_candidate_actions(state)
        actions = tuple(legal_actions(state))
        if not actions:
            raise ValueError(f"No rollout actions are available during {state.phase.value}")
        return actions

    def _score_action(self, state: GameState, action: GameAction) -> float:
        acting_player = state.acting_player
        next_state = apply_action(state, action)
        _, result = _showdown_if_ready(next_state)
        if result is not None:
            return _terminal_value_for_player(result, acting_player)
        player_after = get_player(next_state, acting_player)
        board = (
            player_after.concealed_fantasyland_board
            if isinstance(action, SetFantasylandHandAction)
            else player_after.board
        )
        if board is None:
            raise ValueError("Action did not produce a board for the acting player")
        return self._score_board(
            board,
            config=next_state.config,
            fantasyland_active=player_after.fantasyland_active,
            discard=getattr(action, "discard", None),
        )
        player_after = get_player(next_state, acting_player)
        board = (
            player_after.concealed_fantasyland_board
            if isinstance(action, SetFantasylandHandAction)
            else player_after.board
        )
        if board is None:
            raise ValueError("Action did not produce a board for the acting player")
        return self._score_board(
            board,
            config=next_state.config,
            fantasyland_active=player_after.fantasyland_active,
            discard=getattr(action, "discard", None),
        )

    def _score_board(
        self,
        board: Board,
        *,
        config,
        fantasyland_active: bool,
        discard=None,
    ) -> float:
        weights = self.weights
        fantasyland_unit_score = FANTASYLAND_UNIT_SCORE
        if self.calibrate_fantasyland_value:
            from ofc_solver.fantasyland_value import estimate_fantasyland_entry_value

            fantasyland_unit_score = ROYALTY_UNIT_SCORE * estimate_fantasyland_entry_value(
                config,
                samples=self.fantasyland_value_samples,
                rng_seed=self.fantasyland_value_seed,
            )
        score = 0.0
        if board_full(board, config):
            if is_foul(board):
                return FOUL_SCORE
            score += weights.royalties * ROYALTY_UNIT_SCORE * royalties_for_board(board, config)
            if fantasyland_active and qualifies_to_stay_in_fantasyland(board):
                score += weights.fantasyland_bonus * fantasyland_unit_score
            elif not fantasyland_active and qualifies_for_fantasyland(board):
                score += weights.fantasyland_bonus * fantasyland_unit_score
        else:
            survivability_penalty, _ = _survivability_penalty(board, config=config)
            score -= weights.survivability * survivability_penalty

        score += weights.bottom_row * _five_row_score(board.bottom, RowName.BOTTOM, config)
        score += weights.middle_row * _five_row_score(board.middle, RowName.MIDDLE, config)
        score += weights.top_row * _top_row_score(board.top, board=board, config=config)
        score += weights.open_capacity * _open_capacity_bonus(
            board,
            config=config,
            cards_on_board=board_card_count(board),
        )
        score -= weights.shape_penalty * _shape_penalty(board, config=config)

        if len(board.middle) == config.middle_row_capacity and len(board.top) == config.top_row_capacity:
            if _compare_cross_rows_cached(board.middle, board.top) < 0:
                score += CROSS_ROW_VIOLATION_SCORE
        if len(board.bottom) == config.bottom_row_capacity and len(board.middle) == config.middle_row_capacity:
            if _compare_cross_rows_cached(board.bottom, board.middle) < 0:
                score += CROSS_ROW_VIOLATION_SCORE

        if discard is not None:
            discard_score, _ = _score_discard(discard, board)
            score += weights.discard * discard_score
        return score


def _showdown_if_ready(state: GameState):
    if state.phase in {HandPhase.SHOWDOWN, HandPhase.TERMINAL}:
        from ofc.engine import showdown

        return showdown(state)
    return state, None


__all__ = ["TunableWeights", "TunableRolloutPolicy", "WEIGHT_FIELDS"]
