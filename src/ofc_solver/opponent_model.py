"""Configurable population-mixture opponent policy for heads-up Pineapple OFC.

The default weights are transparent priors, not empirically estimated player
frequencies. A component is sampled independently for each decision.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

from ofc.actions import GameAction
from ofc.state import GameState
from ofc_solver.heuristic_policy import HeuristicRolloutPolicy
from ofc_solver.rollout_policy import RandomRolloutPolicy, RolloutPolicy
from ofc_solver.tunable_policy import TunableRolloutPolicy


@dataclass(frozen=True)
class PopulationMixtureWeights:
    """Decision-level mixture weights for the opponent population."""

    random: float = 0.15
    heuristic: float = 0.55
    tuned: float = 0.30

    def __post_init__(self) -> None:
        values = (self.random, self.heuristic, self.tuned)
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("Opponent mixture weights must be finite and non-negative")
        if not math.isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Opponent mixture weights must sum to 1.0")


@dataclass(frozen=True)
class PopulationOpponentPolicy:
    """Sample a baseline behavior from a configurable opponent population.

    Sampling occurs on every decision. This is intentionally a simple,
    reproducible population prior; it is not an adaptive or data-trained model.
    """

    weights: PopulationMixtureWeights = PopulationMixtureWeights()

    def choose_action(self, state: GameState, *, rng: random.Random) -> GameAction:
        """Choose a legal action using one sampled component policy."""

        draw = rng.random()
        if draw < self.weights.random:
            policy: RolloutPolicy = RandomRolloutPolicy()
        elif draw < self.weights.random + self.weights.heuristic:
            policy = HeuristicRolloutPolicy()
        else:
            policy = TunableRolloutPolicy()
        return policy.choose_action(state, rng=rng)


__all__ = ["PopulationMixtureWeights", "PopulationOpponentPolicy"]
