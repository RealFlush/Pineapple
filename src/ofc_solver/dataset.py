"""Dataset diagnostics and leakage-safe group splitting for empirical OFC decisions."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence

from ofc_solver.empirical_opponent import DecisionRecord, load_decisions, write_decisions


@dataclass(frozen=True)
class DatasetReport:
    records: int
    sessions: int
    missing_session_records: int
    duplicate_records: int
    phases: dict[str, int]
    players: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return {
            "records": self.records,
            "sessions": self.sessions,
            "missing_session_records": self.missing_session_records,
            "duplicate_records": self.duplicate_records,
            "phases": dict(sorted(self.phases.items())),
            "players": dict(sorted(self.players.items())),
        }


def inspect_dataset(path: str | Path) -> DatasetReport:
    """Load a JSONL corpus strictly and summarize coverage and hygiene."""
    records = load_decisions(path)
    sessions = {record.session_id for record in records if record.session_id}
    phases = Counter(record.phase_key for record in records)
    players = Counter(record.player_id or "unknown" for record in records)
    fingerprints = [json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":"))
                    for record in records]
    return DatasetReport(
        records=len(records),
        sessions=len(sessions),
        missing_session_records=sum(not record.session_id for record in records),
        duplicate_records=len(fingerprints) - len(set(fingerprints)),
        phases=dict(phases),
        players=dict(players),
    )


def split_by_session(
    records: Sequence[DecisionRecord], *, validation_fraction: float = 0.2, seed: str = "ofc-split"
) -> tuple[tuple[DecisionRecord, ...], tuple[DecisionRecord, ...]]:
    """Return (train, validation), assigning whole sessions deterministically."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    missing = [index for index, record in enumerate(records) if not record.session_id]
    if missing:
        raise ValueError(
            f"{len(missing)} records lack session_id; cannot make a leakage-safe split"
        )
    groups = sorted({record.session_id for record in records if record.session_id})
    if len(groups) < 2:
        raise ValueError("At least two distinct sessions are required for a train/validation split")

    ranked = sorted(
        groups,
        key=lambda session: hashlib.sha256(f"{seed}\0{session}".encode("utf-8")).digest(),
    )
    validation_count = max(1, min(len(groups) - 1, round(len(groups) * validation_fraction)))
    validation_sessions = set(ranked[:validation_count])
    train = tuple(record for record in records if record.session_id not in validation_sessions)
    validation = tuple(record for record in records if record.session_id in validation_sessions)
    return train, validation


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and split empirical OFC decision JSONL datasets")
    subparsers = parser.add_subparsers(dest="command", required=True)
    report_parser = subparsers.add_parser("report", help="validate and summarize a JSONL corpus")
    report_parser.add_argument("input")
    split_parser = subparsers.add_parser("split", help="split complete sessions into train/validation")
    split_parser.add_argument("input")
    split_parser.add_argument("--train", required=True)
    split_parser.add_argument("--validation", required=True)
    split_parser.add_argument("--validation-fraction", type=float, default=0.2)
    split_parser.add_argument("--seed", default="ofc-split")
    args = parser.parse_args(argv)

    try:
        if args.command == "report":
            print(json.dumps(inspect_dataset(args.input).to_dict(), indent=2, sort_keys=True))
            return 0
        records = load_decisions(args.input)
        train, validation = split_by_session(
            records, validation_fraction=args.validation_fraction, seed=args.seed
        )
        Path(args.train).parent.mkdir(parents=True, exist_ok=True)
        Path(args.validation).parent.mkdir(parents=True, exist_ok=True)
        write_decisions(args.train, train)
        write_decisions(args.validation, validation)
        print(json.dumps({
            "train_records": len(train),
            "train_sessions": len({record.session_id for record in train}),
            "validation_records": len(validation),
            "validation_sessions": len({record.session_id for record in validation}),
            "seed": args.seed,
        }, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["DatasetReport", "inspect_dataset", "main", "split_by_session"]
