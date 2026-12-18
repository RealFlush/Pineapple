"""Difficult five-card opening-deal training challenges.

A challenge is selected for decision ambiguity: the best distinct row layouts
have close estimated EVs. The player's answer is re-evaluated with a larger
Monte Carlo budget before feedback is returned.
"""
from __future__ import annotations

import random
import uuid
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ofc.board import Board
from ofc.cards import Card, format_card, full_deck, parse_card
from ofc_multiway.ev import PlacementEV, format_board, rank_placements
from ofc_solver.fantasyland_value import estimate_fantasyland_entry_value

_ROWS = ("top", "middle", "bottom")
_CAPACITY = {"top": 3, "middle": 5, "bottom": 5}


@dataclass(frozen=True)
class TrainingChallenge:
    challenge_id: str
    cards: tuple[Card, ...]
    seed: int
    preview_gap: float


_CHALLENGES: dict[str, TrainingChallenge] = {}


def _key(board: Board) -> tuple[tuple[str, ...], ...]:
    return tuple(
        tuple(sorted(format_card(card) for card in getattr(board, row)))
        for row in _ROWS
    )


def _unique_ranked(ranked: Sequence[PlacementEV]) -> list[PlacementEV]:
    """Collapse row-card permutations; only genuinely different layouts count."""
    seen: set[tuple[tuple[str, ...], ...]] = set()
    result: list[PlacementEV] = []
    for option in ranked:
        key = _key(option.board)
        if key not in seen:
            seen.add(key)
            result.append(option)
    return result


def _rank(cards: Sequence[Card], *, seed: int, samples: int) -> list[PlacementEV]:
    fl_value = estimate_fantasyland_entry_value(
        samples=32, rng_seed="difficult-starting-hand-trainer-v1"
    )
    ranked = rank_placements(
        cards,
        opps=(Board(),),
        n_sims=samples,
        seed=seed,
        workers=1,
        fantasyland_value_points=float(fl_value),
    )
    return _unique_ranked(ranked)


def new_challenge(*, search_attempts: int = 3, preview_samples: int = 8) -> dict[str, Any]:
    """Find a hand whose leading distinct layouts are close in estimated EV."""
    if not 1 <= search_attempts <= 8:
        raise ValueError("search_attempts must be between 1 and 8")
    if not 2 <= preview_samples <= 30:
        raise ValueError("preview_samples must be between 2 and 30")

    rng = random.Random()
    deck = full_deck()
    best: tuple[float, tuple[Card, ...], int] | None = None
    for _ in range(search_attempts):
        cards = tuple(rng.sample(deck, 5))
        seed = rng.randrange(1, 2**31 - 1)
        options = _rank(cards, seed=seed, samples=preview_samples)
        if len(options) < 2:
            continue
        gap = max(0.0, options[0].ev - options[1].ev)
        normalized_gap = gap / max(1.0, abs(options[0].ev))
        if best is None or normalized_gap < best[0]:
            best = (normalized_gap, cards, seed)

    if best is None:
        raise RuntimeError("Could not generate a valid training challenge")

    normalized_gap, cards, seed = best
    challenge_id = uuid.uuid4().hex
    preview_gap = normalized_gap
    _CHALLENGES[challenge_id] = TrainingChallenge(
        challenge_id=challenge_id,
        cards=cards,
        seed=seed,
        preview_gap=preview_gap,
    )
    # Keep the in-memory challenge cache bounded.
    while len(_CHALLENGES) > 100:
        _CHALLENGES.pop(next(iter(_CHALLENGES)))

    return {
        "challenge_id": challenge_id,
        "cards": [format_card(card) for card in cards],
        "difficulty": "Сложная стартовая пятёрка",
        "selection": "Подобрана по близости EV двух лучших различных раскладок.",
    }


def _parse_placements(cards: Sequence[Card], placements: Any) -> Board:
    if not isinstance(placements, list) or len(placements) != 5:
        raise ValueError("placements must contain exactly five {card, row} entries")
    dealt = set(cards)
    assigned: dict[str, list[Card]] = {row: [] for row in _ROWS}
    seen: set[Card] = set()
    for item in placements:
        if not isinstance(item, Mapping) or set(item) != {"card", "row"}:
            raise ValueError("Each placement must contain exactly card and row")
        card = parse_card(str(item["card"]))
        row = str(item["row"]).lower()
        if card not in dealt:
            raise ValueError(f"{format_card(card)} is not part of this challenge")
        if card in seen:
            raise ValueError(f"{format_card(card)} was placed more than once")
        if row not in assigned:
            raise ValueError("row must be top, middle or bottom")
        assigned[row].append(card)
        seen.add(card)
    if seen != dealt:
        raise ValueError("Every dealt card must be placed exactly once")
    for row, row_cards in assigned.items():
        if len(row_cards) > _CAPACITY[row]:
            raise ValueError(f"{row.upper()} can contain at most {_CAPACITY[row]} cards")
    return Board(
        top=tuple(assigned["top"]),
        middle=tuple(assigned["middle"]),
        bottom=tuple(assigned["bottom"]),
    )


def submit_challenge(challenge_id: str, placements: Any, *, samples: int = 100) -> dict[str, Any]:
    """Evaluate the learner's layout and return a grounded EV comparison."""
    if not isinstance(challenge_id, str) or challenge_id not in _CHALLENGES:
        raise ValueError("Training challenge not found; request a new one")
    if not isinstance(samples, int) or isinstance(samples, bool) or not 20 <= samples <= 1000:
        raise ValueError("samples must be an integer between 20 and 1000")

    challenge = _CHALLENGES[challenge_id]
    actual_board = _parse_placements(challenge.cards, placements)
    ranked = _rank(challenge.cards, seed=challenge.seed, samples=samples)
    actual_key = _key(actual_board)
    actual = next((option for option in ranked if _key(option.board) == actual_key), None)
    if actual is None:
        raise ValueError("The submitted layout is not a legal candidate")
    best = ranked[0]
    gap = max(0.0, best.ev - actual.ev)

    def option_payload(option: PlacementEV) -> dict[str, Any]:
        return {
            "ev": round(option.ev, 2),
            "stderr": round(option.stderr, 2),
            "board": {
                row: [format_card(card) for card in getattr(option.board, row)]
                for row in _ROWS
            },
            "board_text": format_board(option.board),
            "fantasyland_probability": round(option.fantasyland_probability * 100, 1),
            "foul_probability": round(option.foul_probability * 100, 1),
            "fantasyland_ev": round(option.fantasyland_ev, 2),
        }

    reasons = [
        f"EV лучшей раскладки: {best.ev:+.2f}; твоей: {actual.ev:+.2f}.",
        f"Разница по оценке solver: {gap:.2f} очка (± погрешность Monte Carlo).",
        (
            f"Вероятность Fantasyland у лучшего варианта: "
            f"{best.fantasyland_probability * 100:.1f}% против "
            f"{actual.fantasyland_probability * 100:.1f}% у твоего."
        ),
        (
            f"Риск фола: {best.foul_probability * 100:.1f}% у лучшего варианта "
            f"и {actual.foul_probability * 100:.1f}% у твоего."
        ),
        "EV учитывает продолжение раздачи, роялти, риск фола и оценочную ценность Fantasyland.",
    ]
    return {
        "cards": [format_card(card) for card in challenge.cards],
        "samples": samples,
        "best": option_payload(best),
        "actual": option_payload(actual),
        "ev_lost": round(gap, 2),
        "best_rank": next(i + 1 for i, option in enumerate(ranked) if _key(option.board) == actual_key),
        "unique_layouts": len(ranked),
        "explanation": reasons,
        "model_note": (
            "Это Monte Carlo оценка против случайного легального начального размещения "
            "с последующими упрощёнными rollout-ходами; это учебный ориентир, не точное GTO-решение."
        ),
    }


__all__ = ["new_challenge", "submit_challenge"]
