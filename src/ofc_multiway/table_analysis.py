"""Manual table decision analysis for heads-up and 3-max Pineapple OFC.

This is an approximate Monte Carlo training tool. It uses public opponent boards,
tracks known discards, and estimates Fantasyland continuation value pairwise.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence
import math

from ofc.board import Board, RowName
from ofc.fantasyland import qualifies_for_fantasyland
from ofc.scoring import score_terminal
from ofc.cards import Card, format_card, parse_card
from ofc_multiway.draw import DrawOption, rank_draw_options
from ofc_multiway.ev import PlacementEV, format_board, rank_placements
from ofc_solver.fantasyland_value import estimate_fantasyland_entry_value

_ROWS = {"top": RowName.TOP, "middle": RowName.MIDDLE, "bottom": RowName.BOTTOM}
_CAPACITY = {"top": 3, "middle": 5, "bottom": 5}


def _board(value: Any, label: str) -> Board:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object with top, middle and bottom arrays")
    if set(value) != set(_ROWS):
        raise ValueError(f"{label} must contain exactly top, middle and bottom")
    fields: dict[str, tuple[Card, ...]] = {}
    for row, capacity in _CAPACITY.items():
        raw = value[row]
        if not isinstance(raw, list):
            raise ValueError(f"{label}.{row} must be an array of cards")
        cards = tuple(parse_card(str(token)) for token in raw)
        if len(cards) > capacity:
            raise ValueError(f"{label}.{row} exceeds its {capacity}-card capacity")
        fields[row] = cards
    result = Board(**fields)
    visible = result.top + result.middle + result.bottom
    if len(set(visible)) != len(visible):
        raise ValueError(f"{label} contains duplicate cards")
    return result


def _placement_board(cards: Sequence[Card], placements: Any, expected: int) -> Board:
    if not isinstance(placements, list) or len(placements) != expected:
        raise ValueError(f"actual.placements must contain exactly {expected} placements")
    rows_by_card: dict[Card, RowName] = {}
    for item in placements:
        if not isinstance(item, Mapping) or set(item) != {"card", "row"}:
            raise ValueError("Each placement must contain exactly card and row")
        card = parse_card(str(item["card"]))
        row = _ROWS.get(str(item["row"]).lower())
        if row is None:
            raise ValueError("Placement row must be top, middle or bottom")
        if card in rows_by_card:
            raise ValueError(f"Card {format_card(card)} is placed more than once")
        if card not in cards:
            raise ValueError(f"Placed card {format_card(card)} is not in the dealt hand")
        rows_by_card[card] = row
    fields: dict[str, list[Card]] = {"top": [], "middle": [], "bottom": []}
    for card in cards:
        if card in rows_by_card:
            fields[rows_by_card[card].value].append(card)
    for row, capacity in _CAPACITY.items():
        if len(fields[row]) > capacity:
            raise ValueError(f"Actual placement overfills {row}")
    return Board(**{row: tuple(row_cards) for row, row_cards in fields.items()})


def _board_payload(board: Board) -> dict[str, list[str]]:
    return {
        "top": [format_card(card) for card in board.top],
        "middle": [format_card(card) for card in board.middle],
        "bottom": [format_card(card) for card in board.bottom],
    }


def _option_payload(option: PlacementEV | DrawOption, phase: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ev": round(option.ev, 4),
        "stderr": round(option.stderr, 4),
        "board": _board_payload(option.board),
        "board_text": format_board(option.board),
    }
    payload.update({
        "fantasyland_probability": round(option.fantasyland_probability, 4),
        "opponent_fantasyland_probability": round(option.opponent_fantasyland_probability, 4),
        "fantasyland_ev": round(option.fantasyland_ev, 4),
        "ev_without_fantasyland": round(option.ev - option.fantasyland_ev, 4),
        "foul_probability": round(option.foul_probability, 4),
        "opponent_foul_probability": round(option.opponent_foul_probability, 4),
    })
    if phase == "draw":
        payload["discard"] = format_card(option.discard)
    return payload


def analyze_player_decision(
    *,
    player_count: int,
    phase: str,
    cards: Sequence[str],
    board: Mapping[str, Any],
    opponents: Sequence[Mapping[str, Any]],
    actual: Mapping[str, Any] | None = None,
    n_sims: int = 100,
    seed: int = 1,
    fantasyland_value_points: float | None = None,
    dead_cards: Sequence[str] = (),
) -> dict[str, Any]:
    """Rank one player's actual decision against one or two manually entered boards."""

    if player_count not in (2, 3):
        raise ValueError("player_count must be 2 or 3")
    if len(opponents) != player_count - 1:
        raise ValueError("Provide exactly player_count - 1 opponent boards")
    if phase not in ("initial", "draw"):
        raise ValueError("phase must be initial or draw")
    if actual is not None and not isinstance(actual, Mapping):
        raise ValueError("actual must be an object when supplied")
    expected_cards = 5 if phase == "initial" else 3
    parsed_cards = tuple(parse_card(str(token)) for token in cards)
    if len(parsed_cards) != expected_cards or len(set(parsed_cards)) != expected_cards:
        raise ValueError(f"Exactly {expected_cards} distinct cards are required")
    parsed_dead_cards = tuple(parse_card(str(token)) for token in dead_cards)
    if len(set(parsed_dead_cards)) != len(parsed_dead_cards):
        raise ValueError("Known dead cards must be distinct")
    current_board = _board(board, "board")
    opponent_boards = tuple(_board(item, f"opponents[{index}]") for index, item in enumerate(opponents))
    all_known = [*parsed_cards, *parsed_dead_cards]
    all_known.extend(current_board.top + current_board.middle + current_board.bottom)
    for opponent in opponent_boards:
        all_known.extend(opponent.top + opponent.middle + opponent.bottom)
    if len(set(all_known)) != len(all_known):
        raise ValueError("A card appears in more than one hand or board")
    if not isinstance(n_sims, int) or isinstance(n_sims, bool) or not 1 <= n_sims <= 5000:
        raise ValueError("n_sims must be an integer between 1 and 5000")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if fantasyland_value_points is None:
        fantasyland_value_points = estimate_fantasyland_entry_value(
            samples=32, rng_seed="manual-table-analysis-fl-v1"
        )
    if (
        isinstance(fantasyland_value_points, bool)
        or not isinstance(fantasyland_value_points, (int, float))
        or not math.isfinite(float(fantasyland_value_points))
        or fantasyland_value_points < 0
    ):
        raise ValueError("fantasyland_value_points must be a finite non-negative number")

    expected_placements = 5 if phase == "initial" else 2
    chosen = None
    placed_board = _placement_board(parsed_cards, actual.get("placements"), expected_placements) if actual is not None else None
    if phase == "initial":
        chosen_board = placed_board
        for index, opponent in enumerate(opponent_boards):
            opponent_count = len(opponent.top) + len(opponent.middle) + len(opponent.bottom)
            if opponent_count not in (0, 5):
                raise ValueError(f"opponents[{index}] must have either 0 or 5 cards during initial-deal analysis")
        if placed_board is not None and set(chosen_board.top + chosen_board.middle + chosen_board.bottom) != set(parsed_cards):
            raise ValueError("Every initial-deal card must be placed")
        if current_board != Board():
            raise ValueError("Initial-deal analysis requires an empty actor board")
        if actual is not None and actual.get("discard") not in (None, ""):
            raise ValueError("There is no discard on the initial five-card deal")
        ranked = rank_placements(
            parsed_cards,
            opps=opponent_boards,
            n_sims=n_sims,
            seed=seed,
            workers=1,
            fantasyland_value_points=float(fantasyland_value_points),
            dead_cards=parsed_dead_cards,
        )
        if placed_board is not None:
            chosen = next((item for item in ranked if item.board == chosen_board), None)
    else:
        discard_token = actual.get("discard") if actual is not None else None
        if actual is not None and not isinstance(discard_token, str):
            raise ValueError("A discard card is required for a draw decision")
        discard = parse_card(discard_token) if isinstance(discard_token, str) else None
        if placed_board is not None:
            placed_cards = set(placed_board.top + placed_board.middle + placed_board.bottom)
            if discard is None or discard not in parsed_cards or discard in placed_cards or placed_cards != set(parsed_cards) - {discard}:
                raise ValueError("Discard must be the one dealt card that was not placed")
            chosen_board = Board(
                top=current_board.top + placed_board.top,
                middle=current_board.middle + placed_board.middle,
                bottom=current_board.bottom + placed_board.bottom,
            )
        ranked = rank_draw_options(
            current_board,
            parsed_cards,
            opponent_boards,
            n_sims=n_sims,
            seed=seed,
            workers=1,
            fantasyland_value_points=float(fantasyland_value_points),
            dead_cards=parsed_dead_cards,
        )
        if placed_board is not None:
            chosen = next(
                (item for item in ranked if item.board == chosen_board and item.discard == discard),
                None,
            )
    if actual is not None and chosen is None:
        raise ValueError("The submitted actual move is not a legal candidate")

    best = ranked[0]
    options = [_option_payload(item, phase) for item in ranked[:10]]
    return {
        "player_count": player_count,
        "phase": phase,
        "samples_per_option": n_sims,
        "known_dead_card_count": len(parsed_dead_cards),
        "fantasyland_value_points": round(float(fantasyland_value_points), 4),
        "fantasyland_value_method": "32-sample heads-up engine estimate, applied pairwise per opponent",
        "candidate_count": len(ranked),
        "best": _option_payload(best, phase),
        "actual": _option_payload(chosen, phase) if chosen is not None else None,
        "ev_lost": round(max(0.0, best.ev - chosen.ev), 4) if chosen is not None else None,
        "best_rank": next(index + 1 for index, item in enumerate(ranked) if item is chosen) if chosen is not None else None,
        "options": options,
        "perspective": "EV is reported from the analyzed player's perspective.",
        "model_limitations": [
            "Fantasyland entry is valued from a separate 32-sample heads-up engine estimate and applied pairwise; multiway Fantasyland continuation is approximate.",
            "Future opponent draws use a random legal-placement baseline; manually entered public boards are treated as known.",
            "Fantasyland qualification probabilities inherit the rollout policies and sample count used for each option.",
            "EV is an estimate; stderr and sample count are shown rather than treating it as exact.",
        ],
    }


def score_completed_table(boards: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score a completed 2- or 3-player table by summing pairwise OFC results."""

    if len(boards) not in (2, 3):
        raise ValueError("A completed table must contain exactly 2 or 3 player boards")
    parsed = tuple(_board(value, f"boards[{index}]") for index, value in enumerate(boards))
    all_cards: list[Card] = []
    for index, board in enumerate(parsed):
        counts = (len(board.top), len(board.middle), len(board.bottom))
        if counts != (3, 5, 5):
            raise ValueError(f"boards[{index}] must be complete with 3 top, 5 middle and 5 bottom cards")
        all_cards.extend(board.top + board.middle + board.bottom)
    if len(set(all_cards)) != len(all_cards):
        raise ValueError("A card appears on more than one player's completed board")

    totals = [
        {"seat": index + 1, "fouled": False, "row_points": 0, "sweep_bonus": 0,
         "royalties": 0, "total_points": 0,
         "fantasyland_qualified": qualifies_for_fantasyland(board)}
        for index, board in enumerate(parsed)
    ]
    for left_index in range(len(parsed)):
        for right_index in range(left_index + 1, len(parsed)):
            result = score_terminal(
                f"player_{left_index + 1}", parsed[left_index],
                f"player_{right_index + 1}", parsed[right_index],
            )
            for index, breakdown in (
                (left_index, result.left),
                (right_index, result.right),
            ):
                totals[index]["fouled"] = totals[index]["fouled"] or breakdown.fouled
                totals[index]["row_points"] += breakdown.row_points
                totals[index]["sweep_bonus"] += breakdown.sweep_bonus
                totals[index]["royalties"] += breakdown.royalties
                totals[index]["total_points"] += breakdown.total_points

    return {
        "player_count": len(parsed),
        "players": totals,
        "scoring": "Pairwise OFC scoring summed across all opponents.",
    }


__all__ = ["analyze_player_decision", "score_completed_table"]
