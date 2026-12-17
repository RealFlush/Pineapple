# Empirical decision dataset workflow

The solver can collect player-visible decisions from the local browser trainer
with --decision-log. Before using those records for model evaluation, inspect
the corpus and split by complete session.

## 1. Collect decisions

    python -m ofc_web.server --decision-log data\hero_decisions.jsonl

The current browser trainer records only the human-controlled hero decisions.
It does not produce a representative opponent sample by itself.

## 2. Validate and inspect the corpus

    python -m ofc_solver.dataset report data\hero_decisions.jsonl

The report includes record/session counts, decisions by phase and player,
records missing session metadata, and exact duplicate records. Malformed JSONL
or invalid records fail the command with a line-specific error.

## 3. Create a leakage-safe split

    python -m ofc_solver.dataset split data\hero_decisions.jsonl --train data\train.jsonl --validation data\validation.jsonl --validation-fraction 0.2 --seed ofc-v1

All decisions with the same session_id are assigned to the same partition.
The seed makes assignment reproducible. At least two distinct sessions are
required. Legacy records without session ids are rejected instead of being
randomly split at decision level.

Use the training file for fitting/tuning and keep validation sessions untouched
until final model comparison. For stronger generalization estimates, retain a
third test partition from entirely separate sessions.

## Limitations

This workflow prepares and audits the project's own decision JSONL format; it
is not yet a parser for third-party hand-history exports. Importing external
formats requires a concrete sample and a documented mapping of player-visible
fields. Never ingest opponent hole cards, hidden discards, undealt deck order,
or concealed Fantasyland arrangements before showdown.
