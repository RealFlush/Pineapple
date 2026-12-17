"""SQLite persistence for match results and long-run statistics.

The store records one row per match session and refreshes it after every
completed hand, so an interrupted match still leaves its partial results.
In-play state is not serialized: a server restart keeps the archive and the
aggregate statistics, but live matches must be restarted. The store is opt-in
via ``python -m ofc_web.server --db data/matches.db``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    session_id TEXT PRIMARY KEY,
    difficulty TEXT NOT NULL,
    seed TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    hands_played INTEGER NOT NULL DEFAULT 0,
    hero_total_points INTEGER NOT NULL DEFAULT 0,
    opponent_total_points INTEGER NOT NULL DEFAULT 0,
    hero_foul_count INTEGER NOT NULL DEFAULT 0,
    hero_fantasyland_count INTEGER NOT NULL DEFAULT 0,
    opponent_foul_count INTEGER NOT NULL DEFAULT 0,
    decisions_reviewed INTEGER NOT NULL DEFAULT 0,
    best_decision_count INTEGER NOT NULL DEFAULT 0,
    total_ev_lost REAL NOT NULL DEFAULT 0,
    summary_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_matches_difficulty ON matches(difficulty);
"""


@dataclass(frozen=True)
class DifficultyStats:
    """Aggregate results for one difficulty level."""

    difficulty: str
    matches: int
    hands_played: int
    hero_mean_points: float
    foul_rate: float
    fantasyland_rate: float
    best_decision_rate: float | None
    mean_ev_lost_per_review: float | None


class MatchStore:
    """Thread-safe SQLite-backed archive of match results."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(str(self._path), check_same_thread=False)
        with self._lock:
            self._connection.executescript(_SCHEMA)
            self._connection.commit()

    def record_match(self, summary: dict[str, Any], *, seed: str = "") -> None:
        """Upsert the current aggregate state of one match session."""

        reviews = summary.get("decisions_reviewed", 0) or 0
        best_rate = summary.get("best_decision_rate")
        best_count = int(round(best_rate * reviews)) if best_rate is not None else 0
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO matches (
                    session_id, difficulty, seed, hands_played, hero_total_points,
                    opponent_total_points, hero_foul_count, hero_fantasyland_count,
                    opponent_foul_count, decisions_reviewed, best_decision_count,
                    total_ev_lost, summary_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(session_id) DO UPDATE SET
                    hands_played=excluded.hands_played,
                    hero_total_points=excluded.hero_total_points,
                    opponent_total_points=excluded.opponent_total_points,
                    hero_foul_count=excluded.hero_foul_count,
                    hero_fantasyland_count=excluded.hero_fantasyland_count,
                    opponent_foul_count=excluded.opponent_foul_count,
                    decisions_reviewed=excluded.decisions_reviewed,
                    best_decision_count=excluded.best_decision_count,
                    total_ev_lost=excluded.total_ev_lost,
                    summary_json=excluded.summary_json,
                    updated_at=datetime('now')
                """,
                (
                    summary["session_id"],
                    summary["difficulty"],
                    seed,
                    summary.get("hands_played", 0),
                    summary.get("hero_total_points", 0),
                    summary.get("opponent_total_points", 0),
                    summary.get("hero_foul_count", 0),
                    summary.get("hero_fantasyland_count", 0),
                    summary.get("opponent_foul_count", 0),
                    reviews,
                    best_count,
                    summary.get("total_ev_lost", 0.0),
                    json.dumps(summary.get("hand_history", []), ensure_ascii=False),
                ),
            )
            self._connection.commit()

    def list_matches(self, *, limit: int = 20) -> list[dict[str, Any]]:
        """Return the most recently updated matches, newest first."""

        with self._lock:
            rows = self._connection.execute(
                """
                SELECT session_id, difficulty, created_at, updated_at, hands_played,
                       hero_total_points, opponent_total_points, hero_foul_count,
                       hero_fantasyland_count, decisions_reviewed, best_decision_count,
                       total_ev_lost
                FROM matches ORDER BY updated_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        keys = [
            "session_id", "difficulty", "created_at", "updated_at", "hands_played",
            "hero_total_points", "opponent_total_points", "hero_foul_count",
            "hero_fantasyland_count", "decisions_reviewed", "best_decision_count",
            "total_ev_lost",
        ]
        return [dict(zip(keys, row)) for row in rows]

    def stats_by_difficulty(self) -> list[DifficultyStats]:
        """Aggregate per-difficulty statistics over all archived matches."""

        with self._lock:
            rows = self._connection.execute(
                """
                SELECT difficulty,
                       COUNT(*) AS matches,
                       SUM(hands_played) AS hands,
                       SUM(hero_total_points) AS hero_points,
                       SUM(hero_foul_count) AS fouls,
                       SUM(hero_fantasyland_count) AS fantasylands,
                       SUM(decisions_reviewed) AS reviews,
                       SUM(best_decision_count) AS bests,
                       SUM(total_ev_lost) AS ev_lost
                FROM matches GROUP BY difficulty ORDER BY difficulty
                """
            ).fetchall()
        stats = []
        for row in rows:
            difficulty, matches, hands, hero_points, fouls, fantasylands, reviews, bests, ev_lost = row
            hands = hands or 0
            reviews = reviews or 0
            stats.append(
                DifficultyStats(
                    difficulty=difficulty,
                    matches=matches,
                    hands_played=hands,
                    hero_mean_points=(hero_points or 0.0) / hands if hands else 0.0,
                    foul_rate=(fouls or 0) / hands if hands else 0.0,
                    fantasyland_rate=(fantasylands or 0) / hands if hands else 0.0,
                    best_decision_rate=(bests or 0) / reviews if reviews else None,
                    mean_ev_lost_per_review=(ev_lost or 0.0) / reviews if reviews else None,
                )
            )
        return stats

    def close(self) -> None:
        with self._lock:
            self._connection.close()


__all__ = ["DifficultyStats", "MatchStore"]
