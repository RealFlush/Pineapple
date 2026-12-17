from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ofc_solver.dataset import inspect_dataset, split_by_session
from ofc_solver.empirical_opponent import DecisionRecord, write_decisions


def record(session: str | None, phase: str = "draw", player: str = "player_0") -> DecisionRecord:
    return DecisionRecord("feature", "backoff", phase, '["top"]', session, player)


class DatasetTests(unittest.TestCase):
    def test_split_keeps_sessions_intact_and_is_deterministic(self) -> None:
        records = (
            record("s1"), record("s1", player="player_1"),
            record("s2"), record("s2", phase="initial_deal"),
            record("s3"), record("s4"),
        )
        train, validation = split_by_session(records, validation_fraction=0.5, seed="fixed")
        train_sessions = {item.session_id for item in train}
        validation_sessions = {item.session_id for item in validation}
        self.assertFalse(train_sessions & validation_sessions)
        self.assertEqual(set(item.session_id for item in records), train_sessions | validation_sessions)
        self.assertEqual(
            (train, validation),
            split_by_session(records, validation_fraction=0.5, seed="fixed"),
        )

    def test_split_rejects_missing_session_metadata(self) -> None:
        with self.assertRaisesRegex(ValueError, "lack session_id"):
            split_by_session((record(None), record("s2")))

    def test_split_requires_two_sessions(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least two"):
            split_by_session((record("only"),))

    def test_report_counts_sessions_phases_and_duplicates(self) -> None:
        rows = (record("s1"), record("s1"), record("s2", phase="initial_deal", player="player_1"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "decisions.jsonl"
            write_decisions(path, rows)
            report = inspect_dataset(path)
        self.assertEqual(3, report.records)
        self.assertEqual(2, report.sessions)
        self.assertEqual(1, report.duplicate_records)
        self.assertEqual({"draw": 2, "initial_deal": 1}, report.phases)
        self.assertEqual({"player_0": 2, "player_1": 1}, report.players)


if __name__ == "__main__":
    unittest.main()
