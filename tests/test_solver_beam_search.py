from __future__ import annotations

import random
import unittest

from ofc.engine import new_hand
from ofc.state import HandPhase, PlayerId
from ofc.transitions import apply_action, legal_actions
from ofc_solver.beam_search import (
    BeamSearchConfig,
    evaluate_root_action_with_beam,
)
from ofc_solver.heuristic_policy import HeuristicRolloutPolicy
from ofc_solver.monte_carlo import rank_actions_from_state
from ofc_solver.tunable_policy import TunableRolloutPolicy


def _early_draw_state(seed: str):
    state = new_hand(button=PlayerId.PLAYER_1, seed=seed)
    policy = HeuristicRolloutPolicy()
    while state.phase != HandPhase.DRAW:
        state = apply_action(state, policy.choose_action(state, rng=random.Random(seed)))
    return state


class BeamSearchTests(unittest.TestCase):
    def test_beam_result_is_deterministic_and_in_range(self) -> None:
        state = _early_draw_state("beam-determinism")
        action = next(iter(legal_actions(state)))
        result_a = evaluate_root_action_with_beam(
            state,
            action,
            perspective=state.acting_player,
            config=BeamSearchConfig(samples=2, beam_width=3, max_depth=2),
            rng=random.Random("beam-seed"),
        )
        result_b = evaluate_root_action_with_beam(
            state,
            action,
            perspective=state.acting_player,
            config=BeamSearchConfig(samples=2, beam_width=3, max_depth=2),
            rng=random.Random("beam-seed"),
        )
        self.assertEqual(result_a, result_b)
        self.assertTrue(0.0 <= result_a.root_player_fouled_rate <= 1.0)
        self.assertTrue(0.0 <= result_a.root_player_next_fantasyland_rate <= 1.0)
        self.assertGreater(result_a.nodes, 0)

    def test_beam_respects_width_and_depth_bounds(self) -> None:
        state = _early_draw_state("beam-bounds")
        action = next(iter(legal_actions(state)))
        small = evaluate_root_action_with_beam(
            state,
            action,
            perspective=state.acting_player,
            config=BeamSearchConfig(samples=1, beam_width=2, max_depth=1),
            rng=random.Random("beam-bounds"),
        )
        large = evaluate_root_action_with_beam(
            state,
            action,
            perspective=state.acting_player,
            config=BeamSearchConfig(samples=1, beam_width=8, max_depth=3),
            rng=random.Random("beam-bounds"),
        )
        self.assertLessEqual(small.nodes, large.nodes)
        self.assertEqual(1, small.depth_reached)
        self.assertEqual(3, large.depth_reached)

    def test_beam_rejects_invalid_config(self) -> None:
        state = _early_draw_state("beam-invalid")
        action = next(iter(legal_actions(state)))
        with self.assertRaises(ValueError):
            evaluate_root_action_with_beam(
                state,
                action,
                perspective=state.acting_player,
                config=BeamSearchConfig(samples=0),
                rng=random.Random("beam-invalid"),
            )

    def test_ranking_with_beam_search_reports_aggregates(self) -> None:
        state = _early_draw_state("beam-ranking")
        analysis = rank_actions_from_state(
            state,
            observer=state.acting_player,
            rollouts_per_action=2,
            rng_seed=11,
            policy=TunableRolloutPolicy(),
            beam_search=True,
            beam_search_config=BeamSearchConfig(samples=1, beam_width=2, max_depth=1),
        )
        estimate = analysis.ranked_actions[0]
        self.assertIsNotNone(estimate.root_foul_probability)
        self.assertIsNotNone(estimate.fantasyland_probability)


if __name__ == "__main__":
    unittest.main()
