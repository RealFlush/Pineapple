"""Exact 15-card Fantasyland layout search and Monte Carlo statistics.

This is an opt-in analysis model for the 15-card house rule described in
`docs/fantasyland_15.md`. It does not change the engine's standard 14-card
Fantasyland transition (13 placed + 1 discard).
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations
import json
import random
from statistics import mean, median, pstdev
from typing import Iterable

from ofc.cards import Card, full_deck, format_card
from ofc.evaluator import (
    HandCategory,
    compare_row_values,
    evaluate_five_card_row,
    evaluate_top_row,
)


@dataclass(frozen=True)
class Fantasyland15Layout:
    top: tuple[Card, ...]
    middle: tuple[Card, ...]
    bottom: tuple[Card, ...]
    discards: tuple[Card, ...]
    top_royalties: int
    middle_royalties: int
    bottom_royalties: int
    total_royalties: int

    def as_dict(self) -> dict:
        return {
            "top": [format_card(c) for c in self.top],
            "middle": [format_card(c) for c in self.middle],
            "bottom": [format_card(c) for c in self.bottom],
            "discards": [format_card(c) for c in self.discards],
            "royalties": {
                "top": self.top_royalties,
                "middle": self.middle_royalties,
                "bottom": self.bottom_royalties,
                "total": self.total_royalties,
            },
        }


@dataclass(frozen=True)
class Fantasyland15Simulation:
    samples: int
    seed: int
    mean_royalties: float
    median_royalties: float
    stddev_royalties: float
    min_royalties: int
    max_royalties: int
    distribution: dict[int, int]
    best_examples: tuple[dict, ...]

    def as_dict(self) -> dict:
        return {
            "samples": self.samples,
            "seed": self.seed,
            "mean_royalties": self.mean_royalties,
            "median_royalties": self.median_royalties,
            "stddev_royalties": self.stddev_royalties,
            "min_royalties": self.min_royalties,
            "max_royalties": self.max_royalties,
            "distribution": {str(k): v for k, v in sorted(self.distribution.items())},
            "best_examples": list(self.best_examples),
        }


def _row_royalties(cards: tuple[Card, ...], row: str) -> int:
    if row == "top":
        value = evaluate_top_row(cards)
        if value.category == HandCategory.ONE_PAIR:
            rank = value.tiebreak[0]
            return max(0, rank - 5) if rank >= 6 else 0
        if value.category == HandCategory.THREE_OF_A_KIND:
            return value.tiebreak[0] + 8
        return 0

    value = evaluate_five_card_row(cards)
    if row == "bottom":
        return {
            HandCategory.STRAIGHT: 2,
            HandCategory.FLUSH: 4,
            HandCategory.FULL_HOUSE: 6,
            HandCategory.FOUR_OF_A_KIND: 10,
            HandCategory.STRAIGHT_FLUSH: 15,
            HandCategory.ROYAL_FLUSH: 25,
        }.get(value.category, 0)

    # Middle-row values follow the requested table. Full house was not assigned
    # a value in the specification, so it deliberately contributes zero.
    return {
        HandCategory.THREE_OF_A_KIND: 2,
        HandCategory.STRAIGHT: 4,
        HandCategory.FLUSH: 8,
        HandCategory.FOUR_OF_A_KIND: 16,
        HandCategory.STRAIGHT_FLUSH: 32,
        HandCategory.ROYAL_FLUSH: 32,
    }.get(value.category, 0)


def optimize_fantasyland_15(cards: Iterable[Card]) -> Fantasyland15Layout:
    """Find the exact maximum-royalty legal 3/5/5 layout from 15 cards.

    Exactly 13 cards are placed and two are discarded. Every possible
    partition is considered; no heuristic candidate truncation is used.
    """
    hand = tuple(cards)
    if len(hand) != 15:
        raise ValueError(f"Expected exactly 15 cards, got {len(hand)}")
    if len(set(hand)) != 15:
        raise ValueError("The 15-card hand contains duplicate cards")

    best: Fantasyland15Layout | None = None
    best_key: tuple | None = None

    # Iterate unordered row combinations. The two cards not assigned to a row
    # are the two discards. All 15-card partitions are visited exactly once.
    for top in combinations(hand, 3):
        top_value = evaluate_top_row(top)
        top_royalty = _row_royalties(top, "top")
        after_top = tuple(c for c in hand if c not in top)
        for middle in combinations(after_top, 5):
            middle_value = evaluate_five_card_row(middle)
            if compare_row_values(middle_value, top_value) < 0:
                continue
            middle_royalty = _row_royalties(middle, "middle")
            after_middle = tuple(c for c in after_top if c not in middle)
            for bottom in combinations(after_middle, 5):
                bottom_value = evaluate_five_card_row(bottom)
                if compare_row_values(bottom_value, middle_value) < 0:
                    continue
                bottom_royalty = _row_royalties(bottom, "bottom")
                total = top_royalty + middle_royalty + bottom_royalty
                discards = tuple(c for c in after_middle if c not in bottom)
                candidate = Fantasyland15Layout(
                    top=top,
                    middle=middle,
                    bottom=bottom,
                    discards=discards,
                    top_royalties=top_royalty,
                    middle_royalties=middle_royalty,
                    bottom_royalties=bottom_royalty,
                    total_royalties=total,
                )
                # Deterministic tie break: higher bottom, middle, then top
                # poker values; then stable card-token ordering.
                key = (
                    total,
                    (int(bottom_value.category), bottom_value.tiebreak),
                    (int(middle_value.category), middle_value.tiebreak),
                    (int(top_value.category), top_value.tiebreak),
                    tuple(sorted(format_card(c) for c in top)),
                    tuple(sorted(format_card(c) for c in middle)),
                    tuple(sorted(format_card(c) for c in bottom)),
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best = candidate

    if best is None:
        raise ValueError("No non-fouled 3/5/5 layout exists for this 15-card hand")
    return best


def simulate_fantasyland_15(
    *, samples: int = 100, seed: int = 20261218, keep_examples: int = 5
) -> Fantasyland15Simulation:
    """Monte Carlo over random 15-card deals; optimize each deal exactly."""
    if samples < 1:
        raise ValueError("samples must be positive")
    if keep_examples < 0:
        raise ValueError("keep_examples cannot be negative")

    rng = random.Random(seed)
    deck = full_deck()
    scores: list[int] = []
    examples: list[dict] = []
    for _ in range(samples):
        hand = tuple(rng.sample(deck, 15))
        layout = optimize_fantasyland_15(hand)
        scores.append(layout.total_royalties)
        if keep_examples:
            examples.append({"deal": [format_card(c) for c in hand], **layout.as_dict()})

    examples.sort(key=lambda item: item["royalties"]["total"], reverse=True)
    distribution = Counter(scores)
    return Fantasyland15Simulation(
        samples=samples,
        seed=seed,
        mean_royalties=mean(scores),
        median_royalties=float(median(scores)),
        stddev_royalties=pstdev(scores),
        min_royalties=min(scores),
        max_royalties=max(scores),
        distribution=dict(distribution),
        best_examples=tuple(examples[:keep_examples]),
    )


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exact 15-card Fantasyland layout search with Monte Carlo statistics."
    )
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = simulate_fantasyland_15(
        samples=args.samples, seed=args.seed, keep_examples=args.examples
    )
    if args.json:
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    else:
        print(f"Samples: {report.samples}; seed: {report.seed}")
        print(f"Mean royalties:   {report.mean_royalties:.3f}")
        print(f"Median royalties: {report.median_royalties:.1f}")
        print(f"Std. deviation:   {report.stddev_royalties:.3f}")
        print(f"Range:            {report.min_royalties}..{report.max_royalties}")
        print("Distribution:")
        for score, count in sorted(report.distribution.items()):
            print(f"  {score:>3}: {count:>6} ({count / report.samples:.2%})")
        for index, example in enumerate(report.best_examples, 1):
            print(f"\nBest example {index}: {example['deal']}")
            print(json.dumps({k: v for k, v in example.items() if k != "deal"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "Fantasyland15Layout",
    "Fantasyland15Simulation",
    "optimize_fantasyland_15",
    "simulate_fantasyland_15",
]
