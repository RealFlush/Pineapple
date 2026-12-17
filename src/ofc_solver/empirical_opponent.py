"""Empirical, information-safe opponent policy trained from decision JSONL.

Records contain only the acting player's observation and the action they chose.
Opponent private cards, hidden discards, and undealt deck order are never features.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import random
import threading
from pathlib import Path
from typing import Iterable, Mapping

from ofc.actions import GameAction
from ofc.board import RowName, row_capacity_remaining
from ofc.cards import Card
from ofc.state import GameState, HandPhase, PlayerId, get_player
from ofc.transitions import legal_actions
from ofc_analysis.observation import project_observation
from ofc_solver.opponent_model import PopulationOpponentPolicy
from ofc_solver.rollout_policy import RolloutPolicy


@dataclass(frozen=True)
class DecisionRecord:
    """One observed decision; feature/action keys are stable JSON strings."""
    feature_key: str
    backoff_key: str
    phase_key: str
    action_key: str
    session_id: str | None = None
    player_id: str | None = None

    def to_dict(self) -> dict[str, str]:
        value = {"feature_key": self.feature_key, "backoff_key": self.backoff_key,
                 "phase_key": self.phase_key, "action_key": self.action_key}
        if self.session_id is not None:
            value["session_id"] = self.session_id
        if self.player_id is not None:
            value["player_id"] = self.player_id
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "DecisionRecord":
        fields = ("feature_key", "backoff_key", "phase_key", "action_key")
        if any(not isinstance(value.get(field), str) or not value[field] for field in fields):
            raise ValueError("Decision record requires non-empty string keys")
        session_id = value.get("session_id")
        player_id = value.get("player_id")
        if session_id is not None and not isinstance(session_id, str):
            raise ValueError("session_id must be a string")
        if player_id is not None and not isinstance(player_id, str):
            raise ValueError("player_id must be a string")
        return cls(*(str(value[field]) for field in fields), session_id, player_id)


def decision_record(
    state: GameState, action: GameAction, *, session_id: str | None = None
) -> DecisionRecord:
    """Build a training record from the acting player's information only."""
    if state.phase not in {HandPhase.INITIAL_DEAL, HandPhase.DRAW, HandPhase.FANTASYLAND_SET}:
        raise ValueError(f"Cannot record a decision during {state.phase.value}")
    if PlayerId(action.player_id) != state.acting_player:
        raise ValueError("Action player must be the acting player")
    observation = project_observation(state, state.acting_player)
    draw = observation.own_private_draw
    if not draw:
        raise ValueError("Acting player's private draw is required to record a decision")

    player = get_player(state, state.acting_player)
    board = observation.public_boards[0 if state.acting_player.value == "player_0" else 1]
    occupancy = (len(board.top), len(board.middle), len(board.bottom),
                 row_capacity_remaining(board, RowName.TOP, state.config),
                 row_capacity_remaining(board, RowName.MIDDLE, state.config),
                 row_capacity_remaining(board, RowName.BOTTOM, state.config))
    rank_counts = Counter(card.rank for card in draw)
    pairs = sum(count == 2 for count in rank_counts.values())
    trips = sum(count >= 3 for count in rank_counts.values())
    max_suit = max(Counter(card.suit for card in draw).values())
    ranks = sorted({int(card.rank) for card in draw})
    span = ranks[-1] - ranks[0] if len(ranks) > 1 else 0
    phase_key = state.phase.value
    backoff_key = json.dumps([phase_key, occupancy, player.fantasyland_active], separators=(",", ":"))
    feature_key = json.dumps([phase_key, occupancy, player.fantasyland_active,
                              len(draw), pairs, trips, max_suit, span], separators=(",", ":"))
    row_by_card = {placement.card: placement.row.value for placement in action.placements}
    discard = getattr(action, "discard", None)
    parts = ["D" if card == discard else row_by_card.get(card, "?") for card in draw]
    if "?" in parts:
        raise ValueError("Action does not account for every card in the private draw")
    return DecisionRecord(
        feature_key, backoff_key, phase_key, json.dumps(parts, separators=(",", ":")),
        session_id=session_id, player_id=state.acting_player.value,
    )


_APPEND_LOCK = threading.Lock()


def append_decision(
    path: str | Path, state: GameState, action: GameAction, *, session_id: str
) -> DecisionRecord:
    """Append one acting-player decision to a JSONL corpus.

    The caller must pass the state before applying the action. Session metadata
    supports leakage-safe train/validation splits by complete hand/session.
    """
    if not session_id:
        raise ValueError("session_id must be non-empty")
    record = decision_record(state, action, session_id=session_id)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record.to_dict(), sort_keys=True) + "\n"
    with _APPEND_LOCK:
        with destination.open("a", encoding="utf-8") as stream:
            stream.write(line)
    return record


def write_decisions(path: str | Path, records: Iterable[DecisionRecord]) -> int:
    """Write records as UTF-8 JSON Lines; returns the number written."""
    count = 0
    with Path(path).open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")
            count += 1
    return count


def load_decisions(path: str | Path) -> tuple[DecisionRecord, ...]:
    """Load and validate a JSONL decision corpus."""
    records: list[DecisionRecord] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("record must be an object")
                records.append(DecisionRecord.from_dict(value))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"Invalid decision record on line {line_number}: {exc}") from exc
    return tuple(records)


@dataclass
class EmpiricalOpponentPolicy:
    """Smoothed conditional action model with population-policy fallback.

    The caller must explicitly load a corpus. The policy samples only legal
    actions and backs off from exact context to occupancy and then street.
    """
    records: tuple[DecisionRecord, ...]
    smoothing: float = 0.25
    fallback: RolloutPolicy | None = None

    def __post_init__(self) -> None:
        if self.smoothing < 0:
            raise ValueError("smoothing must be non-negative")
        self._exact: dict[str, Counter[str]] = defaultdict(Counter)
        self._backoff: dict[str, Counter[str]] = defaultdict(Counter)
        self._phase: dict[str, Counter[str]] = defaultdict(Counter)
        for record in self.records:
            self._exact[record.feature_key][record.action_key] += 1
            self._backoff[record.backoff_key][record.action_key] += 1
            self._phase[record.phase_key][record.action_key] += 1
        if self.fallback is None:
            self.fallback = PopulationOpponentPolicy()

    @classmethod
    def from_jsonl(cls, path: str | Path, *, smoothing: float = 0.25) -> "EmpiricalOpponentPolicy":
        return cls(load_decisions(path), smoothing=smoothing)

    def choose_action(self, state: GameState, *, rng: random.Random) -> GameAction:
        # Fantasyland has a combinatorial action space; retain its bounded sampler.
        if state.phase == HandPhase.FANTASYLAND_SET:
            return self.fallback.choose_action(state, rng=rng)  # type: ignore[union-attr]
        legal = tuple(legal_actions(state))
        if not legal:
            raise ValueError(f"No legal actions during {state.phase.value}")
        try:
            context = decision_record(state, legal[0])
        except ValueError:
            return self.fallback.choose_action(state, rng=rng)  # type: ignore[union-attr]
        counts = (self._exact.get(context.feature_key) or
                  self._backoff.get(context.backoff_key) or self._phase.get(context.phase_key))
        if not counts:
            return self.fallback.choose_action(state, rng=rng)  # type: ignore[union-attr]
        draw = get_player(state, state.acting_player).current_private_draw
        weights = [float(counts.get(_action_key(action, draw), 0)) + self.smoothing for action in legal]
        total = sum(weights)
        if total <= 0:
            return self.fallback.choose_action(state, rng=rng)  # type: ignore[union-attr]
        threshold = rng.random() * total
        for action, weight in zip(legal, weights, strict=True):
            threshold -= weight
            if threshold < 0:
                return action
        return legal[-1]


def _action_key(action: GameAction, draw: tuple[Card, ...]) -> str:
    rows = {placement.card: placement.row.value for placement in action.placements}
    discard = getattr(action, "discard", None)
    return json.dumps(["D" if card == discard else rows.get(card, "?") for card in draw],
                      separators=(",", ":"))


__all__ = ["DecisionRecord", "EmpiricalOpponentPolicy", "append_decision",
           "decision_record", "load_decisions", "write_decisions"]
