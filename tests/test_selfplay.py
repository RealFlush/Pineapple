from __future__ import annotations

import random
import unittest

from ofc.engine import new_hand, showdown
from ofc.state import HandPhase, PlayerId
from ofc.transitions import apply_action
from ofc_solver.heuristic_policy import HeuristicRolloutPolicy
from ofc_solver.selfplay import play_hand, play_match, policy_from_name, summarize_hands
from ofc_solver.tunable_policy import TunableRolloutPolicy, TunableWeights, WEIGHT_FIELDS
from ofc_solver.weight_tuner import evaluate_paired_advantage, mutate_weights, tune_weights, TuningConfig


class TunablePolicyTests(unittest.TestCase):
    def test_default_weights_match_heuristic_on_regular_draws(self) -> None:
        """Default tunable weights reproduce the heuristic where late search is inactive."""

        tunable = TunableRolloutPolicy()
        heuristic = HeuristicRolloutPolicy()
        rng = random.Random("alignment-check")

        compared = 0
        state = new_hand(button=PlayerId.PLAYER_0, seed="alignment-check")
        while compared < 5:
            if state.phase in {HandPhase.SHOWDOWN, HandPhase.TERMINAL}:
                break
            if state.phase == HandPhase.DRAW:
                _, diagnostics = heuristic.choose_action_with_diagnostics(state, rng=rng)
                if not diagnostics.used_exact_late_search:
                    expected = heuristic.choose_action(state, rng=random.Random("fixed"))
                    actual = tunable.choose_action(state, rng=random.Random("fixed"))
                    self.assertEqual(expected, actual)
                    compared += 1
            policy = (
                heuristic
                if state.acting_player == PlayerId.PLAYER_0
                else TunableRolloutPolicy()
            )
            state = apply_action(state, policy.choose_action(state, rng=rng))
        self.assertGreater(compared, 0)

    def test_choose_action_returns_legal_action_in_every_phase(self) -> None:
        tunable = TunableRolloutPolicy()
        rng = random.Random("legality-check")
        state = new_hand(button=PlayerId.PLAYER_0, seed="legality-check")
        steps = 0
        while state.phase not in {HandPhase.SHOWDOWN, HandPhase.TERMINAL} and steps < 200:
            action = tunable.choose_action(state, rng=rng)
            from ofc.transitions import legal_actions

            self.assertIn(action, tuple(legal_actions(state)))
            state = apply_action(state, action)
            steps += 1
        self.assertIn(state.phase, {HandPhase.SHOWDOWN, HandPhase.TERMINAL})

    def test_mutate_weights_stays_positive_and_changes_values(self) -> None:
        weights = TunableWeights()
        rng = random.Random("mutation")
        mutated = mutate_weights(weights, rng=rng, scale=0.2)
        for name in WEIGHT_FIELDS:
            self.assertGreaterEqual(getattr(mutated, name), 0.05)
        self.assertNotEqual(mutated, weights)


class SelfPlayArenaTests(unittest.TestCase):
    def test_play_hand_zero_sum_symmetry(self) -> None:
        _, result, summary = play_hand(
            (HeuristicRolloutPolicy(), TunableRolloutPolicy()),
            seed="symmetry",
        )
        self.assertEqual(
            result.left.total_points + result.right.total_points,
            0,
        )
        self.assertEqual(summary.zero_sum_points, result.left.total_points - result.right.total_points)

    def test_play_match_aggregates_hands(self) -> None:
        match = play_match(
            (TunableRolloutPolicy(), HeuristicRolloutPolicy()),
            hands=3,
            seed="match-check",
        )
        self.assertEqual(len(match.hands), 3)
        self.assertEqual(match.player_0_total_points, sum(hand.zero_sum_points for hand in match.hands))
        self.assertEqual(match.player_0_total_points, -match.player_1_total_points)
        self.assertAlmostEqual(match.mean_zero_sum_points, match.player_0_total_points / 3)
        self.assertEqual(
            [hand.hand_number for hand in match.hands],
            [1, 2, 3],
        )

    def test_summarize_hands_rejects_empty_input(self) -> None:
        with self.assertRaises(ValueError):
            summarize_hands(())

    def test_policy_from_name_unknown_policy_raises(self) -> None:
        with self.assertRaises(ValueError):
            policy_from_name("does-not-exist")

    def test_policy_from_name_builds_each_supported_policy(self) -> None:
        for name in ("random", "heuristic", "tuned"):
            self.assertIsNotNone(policy_from_name(name))


class WeightTunerTests(unittest.TestCase):
    def test_tune_weights_runs_and_keeps_best_champion(self) -> None:
        result = tune_weights(
            TuningConfig(
                hands_per_eval=2,
                iterations=2,
                seed="tuner-check",
                fantasyland_bottom_options=4,
            )
        )
        self.assertEqual(len(result.history), 2)
        self.assertEqual(
            [entry.iteration for entry in result.history],
            [1, 2],
        )
        for name in WEIGHT_FIELDS:
            self.assertGreaterEqual(getattr(result.champion, name), 0.05)
        accepted = [entry for entry in result.history if entry.accepted]
        self.assertEqual(result.champion, accepted[-1].candidate if accepted else TunableWeights())

    def test_paired_evaluation_reports_rates_in_range(self) -> None:
        evaluation = evaluate_paired_advantage(
            TunableWeights(),
            TunableWeights(),
            hands=2,
            seed="paired-check",
            fantasyland_bottom_options=4,
        )
        self.assertIsInstance(evaluation.advantage, float)
        for rate in (
            evaluation.candidate_foul_rate,
            evaluation.champion_foul_rate,
            evaluation.candidate_fantasyland_rate,
            evaluation.champion_fantasyland_rate,
        ):
            self.assertTrue(0.0 <= rate <= 1.0)

    def test_tuning_with_multiple_evals_reports_confidence_interval(self) -> None:
        result = tune_weights(
            TuningConfig(
                hands_per_eval=2,
                iterations=1,
                evals_per_iteration=2,
                seed="tuner-ci",
                fantasyland_bottom_options=4,
            )
        )
        entry = result.history[0]
        self.assertIsNotNone(entry.ci_lower)
        self.assertIsNotNone(entry.ci_upper)
        self.assertLessEqual(entry.ci_lower, entry.mean_paired_advantage)
        self.assertGreaterEqual(entry.ci_upper, entry.mean_paired_advantage)

    def test_tuning_validation_gate_runs_before_promotion(self) -> None:
        result = tune_weights(
            TuningConfig(
                hands_per_eval=2,
                iterations=1,
                validation_hands=2,
                seed="tuner-validation",
                fantasyland_bottom_options=4,
            )
        )
        entry = result.history[0]
        if entry.validation_advantage is not None:
            self.assertTrue(entry.accepted)

    def test_step_size_stays_bounded(self) -> None:
        result = tune_weights(
            TuningConfig(
                hands_per_eval=2,
                iterations=3,
                seed="tuner-sigma",
                fantasyland_bottom_options=4,
            )
        )
        self.assertTrue(0.01 <= result.final_sigma <= 1.0)


if __name__ == "__main__":
    unittest.main()
