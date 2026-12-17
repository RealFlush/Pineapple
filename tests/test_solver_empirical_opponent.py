from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from ofc.engine import new_hand
from ofc.state import PlayerId
from ofc.transitions import legal_actions
from ofc_solver.empirical_opponent import (
    DecisionRecord, EmpiricalOpponentPolicy, decision_record, load_decisions, write_decisions,
)


class EmpiricalOpponentTests(unittest.TestCase):
    def test_decision_record_uses_acting_players_draw(self) -> None:
        state = new_hand(button=PlayerId.PLAYER_0, seed="empirical-record")
        action = next(iter(legal_actions(state)))
        record = decision_record(state, action)
        self.assertEqual("initial_deal", record.phase_key)
        self.assertIn('"initial_deal"', record.feature_key)
        self.assertTrue(record.action_key.startswith("["))

    def test_jsonl_round_trip(self) -> None:
        record = DecisionRecord("f", "b", "draw", '["top","middle","D"]')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "decisions.jsonl"
            self.assertEqual(1, write_decisions(path, [record]))
            self.assertEqual((record,), load_decisions(path))

    def test_policy_returns_legal_action_and_is_seeded(self) -> None:
        state = new_hand(button=PlayerId.PLAYER_0, seed="empirical-policy")
        record = decision_record(state, next(iter(legal_actions(state))))
        policy = EmpiricalOpponentPolicy((record,), smoothing=0.0)
        first = policy.choose_action(state, rng=random.Random(44))
        second = policy.choose_action(state, rng=random.Random(44))
        self.assertEqual(first, second)
        self.assertIn(first, tuple(legal_actions(state)))

    def test_empty_corpus_falls_back(self) -> None:
        state = new_hand(button=PlayerId.PLAYER_0, seed="empirical-fallback")
        action = EmpiricalOpponentPolicy(()).choose_action(state, rng=random.Random(3))
        self.assertIn(action, tuple(legal_actions(state)))


if __name__ == "__main__":
    unittest.main()
