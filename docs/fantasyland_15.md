# 15-card Fantasyland analysis model

This analysis model implements the requested **15-card** Fantasyland variant
without changing the game's standard rules.

## Layout contract

- Deal 15 cards.
- Place exactly 13 cards: Top 3, Middle 5, Bottom 5.
- Discard the remaining 2 cards.
- A layout is legal only when Bottom >= Middle >= Top, using the same row
  evaluator and cross-row comparison as the core engine.
- The optimizer enumerates every possible 3/5/5 partition of the 15 cards.
  For each deal, this is 7,567,560 candidate partitions before foul filtering.

## Royalty schedule

| Row | Combination | Points |
|---|---|---:|
| Bottom | Straight | 2 |
| Bottom | Flush | 4 |
| Bottom | Full house | 6 |
| Bottom | Four of a kind | 10 |
| Bottom | Straight flush | 15 |
| Bottom | Royal flush | 25 |
| Middle | Three of a kind | 2 |
| Middle | Straight | 4 |
| Middle | Flush | 8 |
| Middle | Four of a kind | 16 |
| Middle | Straight flush / royal flush | 32 |
| Top | Pair of sixes through aces | 1 through 9 |
| Top | Trips deuces through aces | 10 through 22 |

The requested middle-row schedule did not specify a full-house award, so this
model assigns it zero rather than silently importing a different schedule.
Royal flush is treated as the top end of straight flush for the middle-row
32-point award.

## Run

From the repository root:

```bash
python -m ofc_solver.fantasyland_15 --samples 100 --seed 20261218
python -m ofc_solver.fantasyland_15 --samples 1000 --seed 20261218 --json
```

Each sampled 15-card deal is optimized by exact enumeration; Monte Carlo is
used only to sample the starting deals. The JSON report includes mean,
median, population standard deviation, min/max, score frequencies, and the
highest-scoring example layouts.

## Important distinction from the live game engine

The canonical rules in `docs/rules.md` currently specify 14 Fantasyland cards:
13 placements plus one discard. The live `SetFantasylandHandAction` and
existing `fantasyland_solver.py` continue to enforce that standard rule.
This module is deliberately separate and models the 15-card / two-discard
analysis requested here. If 15 cards are intended to be the actual game rule,
the core transition and action validation must be changed in a separate,
explicit rules migration.
