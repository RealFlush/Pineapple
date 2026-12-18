"""Expected value of a mid-hand Pineapple draw in 3-player OFC.

Situation: the hero already has placed cards on the board and is dealt three
new cards. One card is discarded (dead) and the other two are placed. For every
legal choice, the expected score is estimated by simulating the rest of the
hand: unknown cards are shuffled, opponents play randomly and the hero's later
draws use the greedy heuristic from ``ofc_multiway.ev``.

Opponent input is their visible (already placed) cards. Discards are hidden, so
opponents' future discards are unknown and simulated. Each opponent's placed
count must be 0 or 5 + 2k; an opponent with 0 placed cards is treated as not yet
dealt and receives five random cards first.

Fantasyland is not modelled.
"""

from __future__ import annotations

import argparse
import math
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Sequence

from ofc.board import Board, RowName, board_full
from ofc.cards import Card, format_card, full_deck, parse_card
from ofc.scoring import score_terminal
from ofc_multiway.render import write_page
from ofc_multiway.ev import (
    CAPACITY,
    ROWS,
    _greedy_draw,
    _random_draw,
    _random_initial,
    _with_cards,
    format_board,
    _fantasyland_adjustment,
    _foul_counts,
)

_TOTAL_SLOTS = 13
_HERO = "hero"
_OPP_LIMIT = 2
_ROW_ALIASES = {
    "top": RowName.TOP,
    "mid": RowName.MIDDLE,
    "middle": RowName.MIDDLE,
    "bot": RowName.BOTTOM,
    "bottom": RowName.BOTTOM,
}


@dataclass(frozen=True)
class DrawOption:
    discard: Card
    board: Board
    ev: float
    stderr: float
    fantasyland_probability: float = 0.0
    opponent_fantasyland_probability: float = 0.0
    fantasyland_ev: float = 0.0
    foul_probability: float = 0.0
    opponent_foul_probability: float = 0.0


def _placed(board: Board) -> int:
    return len(board.top) + len(board.middle) + len(board.bottom)


def _rounds_left(board: Board) -> int:
    """Pineapple rounds still to play: each round places 2 of 3 dealt cards."""

    return (_TOTAL_SLOTS - _placed(board)) // 2


def parse_board(spec: str) -> Board:
    """Parse ``"top:Ah Kd|mid:9c 2h 3s|bot:"`` into a Board (empty string = empty board)."""

    fields: dict[str, tuple[Card, ...]] = {"top": (), "middle": (), "bottom": ()}
    if spec.strip():
        for part in spec.split("|"):
            name, sep, cards = part.partition(":")
            if not sep:
                raise ValueError(f"Row spec must look like 'top:Ah Kd': {part!r}")
            row = _ROW_ALIASES.get(name.strip().lower())
            if row is None:
                raise ValueError(f"Unknown row {name!r}; use top, mid or bot")
            fields[row.value] = tuple(parse_card(t) for t in cards.split())
    board = Board(**fields)
    for row in ROWS:
        if len(getattr(board, row.value)) > CAPACITY[row]:
            raise ValueError(f"Row {row.value} holds more than {CAPACITY[row]} cards")
    return board


def _validate_hero(board: Board) -> None:
    n = _placed(board)
    if n < 5 or (n - 5) % 2:
        raise ValueError(f"Hero must have 5 + 2k placed cards before this draw, got {n}")


def _validate_opponent(board: Board) -> None:
    n = _placed(board)
    if n != 0 and (n < 5 or (n - 5) % 2):
        raise ValueError(f"Opponent must have 0 or 5 + 2k placed cards, got {n}")


def draw_options(hero: Board, new_cards: Sequence[Card]) -> list[tuple[Card, Board]]:
    """Every legal (discarded card, resulting hero board) for the three new cards."""

    options: list[tuple[Card, Board]] = []
    for i in range(3):
        kept = [c for j, c in enumerate(new_cards) if j != i]
        for row_a in ROWS:
            for row_b in ROWS:
                placed = _with_cards(hero, ((row_a, kept[0]), (row_b, kept[1])))
                if placed is not None:
                    options.append((new_cards[i], placed))
    return options


def _finish_hand(
    hero: Board,
    opps: list[Board],
    deck: list[Card],
    rng: random.Random,
    fantasyland_value_points: float = 0.0,
) -> tuple[float, bool, int, float, bool, int]:
    """Play out the hand and add the expected value of next-hand FL entry."""

    players = [hero] + list(opps)
    pos = 0
    for i in range(1, len(players)):
        if _placed(players[i]) == 0:
            if pos + 5 > len(deck):
                raise ValueError("Not enough unknown cards for the remaining deals")
            players[i] = _random_initial(deck[pos : pos + 5], rng)
            pos += 5

    rounds = [_rounds_left(b) for b in players]
    while any(r > 0 for r in rounds):
        for i in range(len(players)):
            if rounds[i] == 0:
                continue
            if pos + 3 > len(deck):
                raise ValueError("Not enough unknown cards for the remaining deals")
            cards = deck[pos : pos + 3]
            pos += 3
            if i == 0:
                players[0] = _greedy_draw(players[0], cards)
            else:
                players[i] = _random_draw(players[i], cards, rng)
            rounds[i] -= 1

    total = 0.0
    for j in range(1, len(players)):
        total += score_terminal(_HERO, players[0], f"opp{j - 1}", players[j]).left.total_points
    fl_adjustment, hero_fl, opponent_fl_count = _fantasyland_adjustment(
        players[0], players[1:], fantasyland_value_points
    )
    hero_foul, opponent_foul_count = _foul_counts(players[0], players[1:])
    return total + fl_adjustment, hero_fl, opponent_fl_count, fl_adjustment, hero_foul, opponent_foul_count

def _evaluate_option(args: tuple) -> DrawOption:
    discard, board, opps, known, n_sims, seed, fantasyland_value_points = args
    known_set = set(known)
    unknown = [c for c in full_deck() if c not in known_set]
    values: list[float] = []
    hero_fl_hits = 0
    opponent_fl_hits = 0
    hero_foul_hits = 0
    opponent_foul_hits = 0
    fl_adjustments: list[float] = []
    for i in range(n_sims):
        deck = unknown[:]
        random.Random(seed * 1_000_003 + i).shuffle(deck)
        rng = random.Random(seed * 1_000_003 + i + 500_000_000)
        value, hero_fl, opponent_fl, fl_adjustment, hero_foul, opponent_fouls = _finish_hand(
            board, list(opps), deck, rng, fantasyland_value_points
        )
        values.append(value)
        hero_fl_hits += int(hero_fl)
        opponent_fl_hits += opponent_fl
        hero_foul_hits += int(hero_foul)
        opponent_foul_hits += opponent_fouls
        fl_adjustments.append(fl_adjustment)
    mean = sum(values) / n_sims
    if n_sims > 1:
        var = sum((v - mean) ** 2 for v in values) / (n_sims - 1)
        stderr = math.sqrt(var / n_sims)
    else:
        stderr = 0.0
    return DrawOption(
        discard=discard,
        board=board,
        ev=mean,
        stderr=stderr,
        fantasyland_probability=hero_fl_hits / n_sims,
        opponent_fantasyland_probability=opponent_fl_hits / (n_sims * len(opps)) if opps else 0.0,
        fantasyland_ev=sum(fl_adjustments) / n_sims,
        foul_probability=hero_foul_hits / n_sims,
        opponent_foul_probability=opponent_foul_hits / (n_sims * len(opps)) if opps else 0.0,
    )

def rank_draw_options(
    hero: Board,
    new_cards: Sequence[Card],
    opps: Sequence[Board] = (),
    *,
    n_sims: int = 300,
    seed: int = 1,
    workers: int | None = None,
    fantasyland_value_points: float = 0.0,
    dead_cards: Sequence[Card] = (),
) -> list[DrawOption]:
    """Rank every legal discard/placement for the new cards by expected value."""

    new_cards = tuple(new_cards)
    opps = tuple(opps) if opps else (Board(), Board())
    if len(new_cards) != 3:
        raise ValueError("Exactly three new cards are required")
    _validate_hero(hero)
    for opp in opps:
        _validate_opponent(opp)

    visible = [*hero.top, *hero.middle, *hero.bottom, *new_cards, *dead_cards]
    for opp in opps:
        visible += [*opp.top, *opp.middle, *opp.bottom]
    if len(set(visible)) != len(visible):
        raise ValueError("Duplicate card in the input, including known discards")
    known = tuple(visible)

    options = draw_options(hero, new_cards)
    jobs = [(discard, board, opps, known, n_sims, seed, fantasyland_value_points) for discard, board in options]

    # Deal check: the hero's remaining rounds are the same for every option, so
    # one check on the largest requirement is enough.
    unknown_count = 52 - len(known)
    hero_after = _placed(hero) + 2
    need = 3 * ((_TOTAL_SLOTS - hero_after) // 2)
    for opp in opps:
        if _placed(opp) == 0:
            need += 5 + 3 * 4
        else:
            need += 3 * _rounds_left(opp)
    if need > unknown_count:
        raise ValueError(f"Not enough unknown cards: need {need}, have {unknown_count}")

    if workers == 1:
        results = [_evaluate_option(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_evaluate_option, jobs, chunksize=2))
    results.sort(key=lambda r: r.ev, reverse=True)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m ofc_multiway draw",
        description="Rank discard/placement choices for a mid-hand draw (3-player OFC).",
    )
    parser.add_argument("--hero", required=True, help='Hero placed cards, e.g. "top:Ah Kd|mid:9c 2h 3s|bot:"')
    parser.add_argument("--new", required=True, help='The three dealt cards, e.g. "Qs 7c 2d"')
    parser.add_argument(
        "--opp",
        action="append",
        default=[],
        help='Visible cards of an opponent (repeat up to 2 times). Omit for an opponent with no cards placed.',
    )
    parser.add_argument("--sims", type=int, default=300, help="Simulations per option (default 300)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--top", type=int, default=10, help="How many options to print")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--html", help="Also write the top options as an HTML board page to this path")
    args = parser.parse_args(argv)

    if len(args.opp) > _OPP_LIMIT:
        parser.error("At most two opponents are supported")
    hero = parse_board(args.hero)
    opps = [parse_board(spec) for spec in args.opp]
    new_cards = [parse_card(t) for t in args.new.split()]
    if len(new_cards) != 3:
        parser.error("--new must list exactly three cards")

    results = rank_draw_options(hero, new_cards, opps, n_sims=args.sims, seed=args.seed, workers=args.workers)
    print(f"Options: {len(results)}, simulations each: {args.sims}")
    for rank, res in enumerate(results[: args.top], start=1):
        print(
            f"{rank:>2}. EV {res.ev:+.3f} (±{res.stderr:.3f})  discard {res.discard}  "
            f"{format_board(res.board)}"
        )
    if args.html:
        entries = [
            (f"EV {res.ev:+.2f} (±{res.stderr:.2f}) · сброс {format_card(res.discard)}", res.board)
            for res in results[: args.top]
        ]
        write_page(args.html, "Варианты хода", new_cards, entries)
        print(f"HTML written to {args.html}")
    return 0


__all__ = ["DrawOption", "draw_options", "parse_board", "rank_draw_options", "main"]
