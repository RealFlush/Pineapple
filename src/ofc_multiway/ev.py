"""Monte Carlo expected value for placing the five initial cards in 3-player OFC."""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Iterable, Sequence

from ofc.board import Board, RowName, board_full
from ofc.cards import Card, full_deck, parse_card, format_card
from ofc.fantasyland import qualifies_for_fantasyland
from ofc.scoring import is_foul, royalties_for_board, score_terminal

ROWS = (RowName.TOP, RowName.MIDDLE, RowName.BOTTOM)
CAPACITY = {RowName.TOP: 3, RowName.MIDDLE: 5, RowName.BOTTOM: 5}
# Greedy weights for the hero's own later draws: bottom is built first.
_ROW_WEIGHT = {RowName.TOP: 0.7, RowName.MIDDLE: 0.9, RowName.BOTTOM: 1.0}
_HERO = "hero"
_OPP_COUNT = 2
_DEAL_BLOCK = 5


@dataclass(frozen=True)
class PlacementEV:
    board: Board
    ev: float
    stderr: float
    fantasyland_probability: float = 0.0
    opponent_fantasyland_probability: float = 0.0
    fantasyland_ev: float = 0.0
    foul_probability: float = 0.0
    opponent_foul_probability: float = 0.0


def _fantasyland_adjustment(
    hero: Board, opponents: Sequence[Board], value_points: float
) -> tuple[float, bool, int]:
    """Return pairwise-sum FL continuation adjustment and qualification flags."""

    hero_qualifies = qualifies_for_fantasyland(hero)
    opponent_qualifications = sum(qualifies_for_fantasyland(board) for board in opponents)
    adjustment = (len(opponents) * int(hero_qualifies) - opponent_qualifications) * value_points
    return adjustment, hero_qualifies, opponent_qualifications


def _foul_counts(hero: Board, opponents: Sequence[Board]) -> tuple[bool, int]:
    return is_foul(hero), sum(is_foul(board) for board in opponents)


def _with_card(board: Board, row: RowName, card: Card) -> Board:
    fields = {r.value: getattr(board, r.value) for r in ROWS}
    fields[row.value] = fields[row.value] + (card,)
    return Board(**fields)


def _with_cards(board: Board, placements: Iterable[tuple[RowName, Card]]) -> Board | None:
    """Add cards to rows, or return None if any row would overflow."""

    for row, card in placements:
        board = _with_card(board, row, card)
        if len(getattr(board, row.value)) > CAPACITY[row]:
            return None
    return board


def legal_initial_placements(cards: Sequence[Card]) -> list[Board]:
    """All ways to place the initial cards into the rows, respecting capacity."""

    boards: list[Board] = []
    for rows in itertools.product(ROWS, repeat=len(cards)):
        if all(rows.count(r) <= CAPACITY[r] for r in ROWS):
            board = Board()
            for row, card in zip(rows, cards):
                board = _with_card(board, row, card)
            boards.append(board)
    return boards


def _heuristic(board: Board) -> float:
    """Value of a (possibly partial) board for the hero's greedy draw choices."""

    if board_full(board):
        if is_foul(board):
            return -1000.0
        return 100.0 + royalties_for_board(board)
    total = 0.0
    for row in ROWS:
        cards = getattr(board, row.value)
        counts = Counter(c.rank for c in cards)
        max_multiplicity = max(counts.values(), default=0)
        pairs = sum(1 for n in counts.values() if n >= 2)
        rank_sum = sum(int(c.rank) for c in cards)
        total += _ROW_WEIGHT[row] * (3.0 * max_multiplicity + pairs + 0.05 * rank_sum)
    return total


def _draw_options(board: Board, cards: Sequence[Card]):
    """Yield every legal board after placing two of three cards (one discarded)."""

    for discard_index in range(len(cards)):
        kept = [c for i, c in enumerate(cards) if i != discard_index]
        for row_a in ROWS:
            for row_b in ROWS:
                nxt = _with_cards(board, ((row_a, kept[0]), (row_b, kept[1])))
                if nxt is not None:
                    yield nxt


def _greedy_draw(board: Board, cards: Sequence[Card]) -> Board:
    best_board: Board | None = None
    best_value = -math.inf
    for option in _draw_options(board, cards):
        value = _heuristic(option)
        if value > best_value:
            best_value, best_board = value, option
    assert best_board is not None
    return best_board


def _random_draw(board: Board, cards: Sequence[Card], rng: random.Random) -> Board:
    options = list(_draw_options(board, cards))
    return rng.choice(options)


def _random_initial(cards: Sequence[Card], rng: random.Random) -> Board:
    while True:
        board = Board()
        for card in cards:
            board = _with_card(board, rng.choice(ROWS), card)
        if all(len(getattr(board, r.value)) <= CAPACITY[r] for r in ROWS):
            return board


def _placed(board: Board) -> int:
    return len(board.top) + len(board.middle) + len(board.bottom)


def _rounds_left(board: Board) -> int:
    return (13 - _placed(board)) // 2


def _simulate_once(
    hero_board: Board,
    deck: list[Card],
    rng: random.Random,
    opp_boards: Sequence[Board],
    fantasyland_value_points: float = 0.0,
) -> tuple[float, bool, int, bool, int]:
    """Complete a sampled multiway hand and include next-hand FL value."""

    opponents = list(opp_boards)
    pos = 0
    for index, board in enumerate(opponents):
        if _placed(board) == 0:
            opponents[index] = _random_initial(deck[pos : pos + _DEAL_BLOCK], rng)
            pos += _DEAL_BLOCK

    players = [hero_board, *opponents]
    rounds = [_rounds_left(board) for board in players]
    while any(rounds):
        for index, board in enumerate(players):
            if rounds[index] <= 0:
                continue
            cards = deck[pos : pos + 3]
            if len(cards) != 3:
                raise ValueError("Not enough unknown cards to complete the table")
            pos += 3
            players[index] = _greedy_draw(board, cards) if index == 0 else _random_draw(board, cards, rng)
            rounds[index] -= 1

    total = 0.0
    for index, opponent in enumerate(players[1:]):
        result = score_terminal(_HERO, players[0], f"opp{index}", opponent)
        total += result.left.total_points
    fl_adjustment, hero_fl, opponent_fl_count = _fantasyland_adjustment(
        players[0], players[1:], fantasyland_value_points
    )
    hero_foul, opponent_foul_count = _foul_counts(players[0], players[1:])
    return total + fl_adjustment, hero_fl, opponent_fl_count, hero_foul, opponent_foul_count

def _evaluate_worker(args: tuple) -> PlacementEV:
    hero_cards, board, opp_boards, dead_cards, n_sims, seed, fantasyland_value_points = args
    known = [*hero_cards, *dead_cards]
    for opponent in opp_boards:
        known.extend(opponent.top + opponent.middle + opponent.bottom)
    if len(set(known)) != len(known):
        raise ValueError("Duplicate card across the hero hand and opponent boards")
    known_set = set(known)
    remaining = [card for card in full_deck() if card not in known_set]
    values: list[float] = []
    hero_fl_hits = 0
    opponent_fl_hits = 0
    hero_foul_hits = 0
    opponent_foul_hits = 0
    fl_adjustments: list[float] = []
    for i in range(n_sims):
        deck = remaining[:]
        random.Random(seed * 1_000_003 + i).shuffle(deck)
        rng = random.Random(seed * 1_000_003 + i + 500_000_000)
        value, hero_fl, opponent_fl, hero_foul, opponent_fouls = _simulate_once(
            board, deck, rng, opp_boards, fantasyland_value_points
        )
        values.append(value)
        hero_fl_hits += int(hero_fl)
        opponent_fl_hits += opponent_fl
        hero_foul_hits += int(hero_foul)
        opponent_foul_hits += opponent_fouls
        fl_adjustments.append((len(opp_boards) * int(hero_fl) - opponent_fl) * fantasyland_value_points)
    mean = sum(values) / n_sims
    if n_sims > 1:
        var = sum((value - mean) ** 2 for value in values) / (n_sims - 1)
        stderr = math.sqrt(var / n_sims)
    else:
        stderr = 0.0
    return PlacementEV(
        board=board,
        ev=mean,
        stderr=stderr,
        fantasyland_probability=hero_fl_hits / n_sims,
        opponent_fantasyland_probability=opponent_fl_hits / (n_sims * len(opp_boards)) if opp_boards else 0.0,
        fantasyland_ev=sum(fl_adjustments) / n_sims,
        foul_probability=hero_foul_hits / n_sims,
        opponent_foul_probability=opponent_foul_hits / (n_sims * len(opp_boards)) if opp_boards else 0.0,
    )

def rank_placements(
    hero_cards: Sequence[Card],
    *,
    opps: Sequence[Board] | None = None,
    n_sims: int = 300,
    seed: int = 1,
    workers: int | None = None,
    fantasyland_value_points: float = 0.0,
    dead_cards: Sequence[Card] = (),
) -> list[PlacementEV]:
    """Rank initial placements heads-up or 3-max against known public boards."""

    cards = tuple(hero_cards)
    if len(cards) != 5 or len(set(cards)) != 5:
        raise ValueError("Exactly five distinct cards are required")
    if n_sims < 1:
        raise ValueError("n_sims must be at least 1")
    opponent_boards = tuple(opps) if opps is not None else (Board(), Board())
    if len(opponent_boards) not in (1, 2):
        raise ValueError("Expected one opponent board for heads-up or two for 3-max")
    known = [*cards, *dead_cards]
    if len(set(known)) != len(known):
        raise ValueError("Duplicate card across the hero hand and known dead cards")
    for opponent in opponent_boards:
        known.extend(opponent.top + opponent.middle + opponent.bottom)
    if len(set(known)) != len(known):
        raise ValueError("Duplicate card across the hero hand and opponent boards")
    boards = legal_initial_placements(cards)
    jobs = [(cards, board, opponent_boards, tuple(dead_cards), n_sims, seed, fantasyland_value_points) for board in boards]
    if workers == 1:
        results = [_evaluate_worker(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_evaluate_worker, jobs, chunksize=4))
    results.sort(key=lambda result: result.ev, reverse=True)
    return results


def format_board(board: Board) -> str:
    def row_text(cards: tuple[Card, ...]) -> str:
        return " ".join(format_card(c) for c in cards) or "-"

    return f"top [{row_text(board.top)}] | mid [{row_text(board.middle)}] | bot [{row_text(board.bottom)}]"


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Rank placements of five cards by expected value (3-player OFC).")
    parser.add_argument("cards", nargs=5, help="Five cards, e.g. As Kh 9d 9c 2h")
    parser.add_argument("--sims", type=int, default=300, help="Simulations per placement (default 300)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--top", type=int, default=10, help="How many placements to print")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--html", help="Also write the top placements as an HTML board page to this path")
    args = parser.parse_args(argv)

    hero = [parse_card(t) for t in args.cards]
    results = rank_placements(hero, n_sims=args.sims, seed=args.seed, workers=args.workers)
    print(f"Placements evaluated: {len(results)}, simulations each: {args.sims}")
    for rank, res in enumerate(results[: args.top], start=1):
        print(f"{rank:>2}. EV {res.ev:+.3f} (±{res.stderr:.3f})  {format_board(res.board)}")
    if args.html:
        from ofc_multiway.render import write_page

        entries = [
            (f"#{rank} · EV {res.ev:+.2f} (±{res.stderr:.2f})", res.board)
            for rank, res in enumerate(results[: args.top], start=1)
        ]
        write_page(args.html, "Расстановка пяти карт", hero, entries)
        print(f"HTML written to {args.html}")
    return 0


__all__ = ["PlacementEV", "legal_initial_placements", "rank_placements", "format_board", "main"]
