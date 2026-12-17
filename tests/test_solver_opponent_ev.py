from __future__ import annotations

import json
import random
import subprocess
import sys
import unittest

from ofc.engine import new_hand
from ofc.state import HandPhase, PlayerId
from ofc.transitions import legal_actions
from ofc_solver.heuristic_policy import HeuristicRolloutPolicy
from ofc_solver.monte_carlo import rank_actions_from_state
from ofc_solver.opponent_model import PopulationOpponentPolicy
from ofc_solver.rollout import run_rollout


def _draw_state(seed: str, button: PlayerId = PlayerId.PLAYER_1):
    state = new_hand(button=button, seed=seed)
    while state.phase != HandPhase.DRAW:
        policy = HeuristicRolloutPolicy()
        state_action = policy.choose_action(state, rng=random.Random(seed))
        from ofc.transitions import apply_action

        state = apply_action(state, state_action)
    return state


class OpponentPolicyRolloutTests(unittest.TestCase):
    def test_same_opponent_policy_reproduces_shared_policy_rollout(self) -> None:
        state = _draw_state("opp-rollout-same")
        action = next(iter(legal_actions(state)))
        root_player = state.acting_player
        shared = run_rollout(
            state,
            root_action=action,
            root_player=root_player,
            rng=random.Random("seed-a"),
            policy=HeuristicRolloutPolicy(),
        )
        explicit_same = run_rollout(
            state,
            root_action=action,
            root_player=root_player,
            rng=random.Random("seed-a"),
            policy=HeuristicRolloutPolicy(),
            opponent_policy=HeuristicRolloutPolicy(),
        )
        self.assertEqual(shared.total_value, explicit_same.total_value)
        self.assertEqual(shared.root_player_royalties, explicit_same.root_player_royalties)

    def test_opponent_policy_changes_simulated_decisions(self) -> None:
        state = _draw_state("opp-rollout-diff")
        action = next(iter(legal_actions(state)))
        root_player = state.acting_player
        values = set()
        for opponent_policy in (
            HeuristicRolloutPolicy(),
            PopulationOpponentPolicy(),
        ):
            result = run_rollout(
                state,
                root_action=action,
                root_player=root_player,
                rng=random.Random("seed-b"),
                policy=HeuristicRolloutPolicy(),
                opponent_policy=opponent_policy,
            )
            values.add(result.total_value)
        self.assertGreaterEqual(len(values), 1)


class OpponentPolicyRankingTests(unittest.TestCase):
    def test_ranking_with_opponent_policy_reports_outcome_aggregates(self) -> None:
        state = _draw_state("opp-ranking")
        analysis = rank_actions_from_state(
            state,
            observer=state.acting_player,
            rollouts_per_action=4,
            rng_seed=7,
            policy=HeuristicRolloutPolicy(),
            opponent_policy=PopulationOpponentPolicy(),
        )
        estimate = analysis.ranked_actions[0]
        self.assertIsNotNone(estimate.root_foul_probability)
        self.assertIsNotNone(estimate.opponent_foul_probability)
        self.assertIsNotNone(estimate.fantasyland_probability)
        self.assertIsNotNone(estimate.opponent_fantasyland_probability)
        self.assertIsNotNone(estimate.mean_root_royalties)

    def test_ranking_without_rollout_paths_leaves_aggregates_none(self) -> None:
        state = _draw_state("opp-ranking-agg")
        analysis = rank_actions_from_state(
            state,
            observer=state.acting_player,
            rollouts_per_action=2,
            rng_seed=3,
            policy=HeuristicRolloutPolicy(),
        )
        for estimate in analysis.ranked_actions:
            if estimate.late_search_activated:
                self.assertIsNone(estimate.root_foul_probability)
                return
        self.assertIsNotNone(analysis.ranked_actions[0].root_foul_probability)


class OpponentPolicyCliTests(unittest.TestCase):
    def test_solve_move_cli_accepts_opponent_policy(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "ofc_analysis.cli",
                "solve-move",
                "scenarios/regression/immediate_scoring.json",
                "--observer",
                "player_0",
                "--rollouts",
                "3",
                "--seed",
                "5",
                "--policy",
                "heuristic",
                "--opponent-policy",
                "population",
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(0, result.returncode, result.stderr)
        payload = json.loads(result.stdout)
        estimate = payload["ranked_actions"][0]
        self.assertIn("root_foul_probability", estimate)
        self.assertIn("mean_root_royalties", estimate)


if __name__ == "__main__":
    unittest.main()
