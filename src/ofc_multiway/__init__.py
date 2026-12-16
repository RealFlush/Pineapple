"""Expected-value placement search for three-player (hero + 2 opponents) Pineapple OFC.

Reuses the single-hand rules from ``ofc`` (foul detection, row comparison,
royalties, dead-hand scoring). The hero's five dealt cards are placed in every
legal way and each placement is valued by Monte Carlo simulation.

Modelling assumptions (approximations, not solved strategy):
- Fantasyland is NOT modelled.
- Opponents place cards uniformly at random among legal options.
- The hero's later draws use a greedy heuristic (see ``_heuristic``), not an
  optimal policy, so EV values are estimates for ranking placements.
- Score per opponent is ``ofc.scoring.score_terminal`` (rows +-1, sweep +-3,
  royalties, dead hand), summed over both opponents.
"""

from ofc_multiway.ev import PlacementEV, legal_initial_placements, rank_placements

__all__ = ["PlacementEV", "legal_initial_placements", "rank_placements"]
