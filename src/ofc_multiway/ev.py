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


def _simulate_once(hero_board: Board, deck: list[Card], rng: random.Random) -> float:
    """One sampled hand: returns the hero's total points against all opponents."""

    opp_boards = [
        _random_initial(deck[i * _DEAL_BLOCK : (i + 1) * _DEAL_BLOCK], rng) for i in range(_OPP_COUNT)
    ]
    pos = _OPP_COUNT * _DEAL_BLOCK
    hero = hero_board
    draws_per_player = 4
    for _ in range(draws_per_player):
        hero = _greedy_draw(hero, deck[pos : pos + 3])
        pos += 3
        for i in range(_OPP_COUNT):
            opp_boards[i] = _random_draw(opp_boards[i], deck[pos : pos + 3], rng)
            pos += 3

    total = 0.0
    for idx, opp in enumerate(opp_boards):
        result = score_terminal(_HERO, hero, f"opp{idx}", opp)
        total += result.left.total_points
    return total


def _evaluate_worker(args: tuple) -> PlacementEV:
    hero_cards, board, n_sims, seed = args
    remaining = [c for c in full_deck() if c not in hero_cards]
    values: list[float] = []
    for i in range(n_sims):
        deck = remaining[:]
        random.Random(seed * 1_000_003 + i).shuffle(deck)
        rng = random.Random(seed * 1_000_003 + i + 500_000_000)
        values.append(_simulate_once(board, deck, rng))
    mean = sum(values) / n_sims
    if n_sims > 1:
        var = sum((v - mean) ** 2 for v in values) / (n_sims - 1)
        stderr = math.sqrt(var / n_sims)
    else:
        stderr = 0.0
    return PlacementEV(board=board, ev=mean, stderr=stderr)


def rank_placements(
    hero_cards: Sequence[Card],
    *,
    n_sims: int = 300,
    seed: int = 1,
    workers: int | None = None,
) -> list[PlacementEV]:
    """Return every legal placement of ``hero_cards`` sorted by EV (best first)."""

    cards = tuple(hero_cards)
    if len(cards) != 5 or len(set(cards)) != 5:
        raise ValueError("Exactly five distinct cards are required")
    boards = legal_initial_placements(cards)
    jobs = [(cards, b, n_sims, seed) for b in boards]
    if workers == 1:
        results = [_evaluate_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_evaluate_worker, jobs, chunksize=4))
    results.sort(key=lambda r: r.ev, reverse=True)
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
