from __future__ import annotations

import random
import unittest

from ofc.engine import new_hand
from ofc.state import PlayerId
from ofc.transitions import legal_actions
from ofc_solver.opponent_model import PopulationMixtureWeights, PopulationOpponentPolicy


class PopulationOpponentPolicyTests(unittest.TestCase):
    def test_default_weights_are_valid_and_sum_to_one(self) -> None:
        weights = PopulationMixtureWeights()
        self.assertAlmostEqual(weights.random + weights.heuristic + weights.tuned, 1.0)

    def test_rejects_invalid_mixture_weights(self) -> None:
        with self.assertRaisesRegex(ValueError, "sum to 1.0"):
            PopulationMixtureWeights(random=0.2, heuristic=0.2, tuned=0.2)
        with self.assertRaisesRegex(ValueError, "finite and non-negative"):
            PopulationMixtureWeights(random=-0.1, heuristic=0.6, tuned=0.5)

    def test_policy_is_seeded_and_returns_legal_action(self) -> None:
        state = new_hand(button=PlayerId.PLAYER_0, seed="population-opponent")
        policy = PopulationOpponentPolicy()
        first = policy.choose_action(state, rng=random.Random("fixed"))
        second = policy.choose_action(state, rng=random.Random("fixed"))
        self.assertEqual(first, second)
        self.assertIn(first, tuple(legal_actions(state)))

    def test_component_weights_can_select_single_policy(self) -> None:
        state = new_hand(button=PlayerId.PLAYER_0, seed="single-component")
        policy = PopulationOpponentPolicy(
            PopulationMixtureWeights(random=0.0, heuristic=1.0, tuned=0.0)
        )
        action = policy.choose_action(state, rng=random.Random(1))
        self.assertIn(action, tuple(legal_actions(state)))


if __name__ == "__main__":
    unittest.main()
