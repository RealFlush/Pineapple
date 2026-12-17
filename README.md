# OFC Engine

This repo contains a deterministic Python engine for heads-up Pineapple Open-Face Chinese Poker with Fantasyland. The rules live in `docs/rules.md`; engine code stays in `src/ofc/` and is kept separate from analysis and solver code.

## Layout

- `src/ofc/`: core game engine, including cards, boards, actions, transitions, scoring, and Fantasyland rules.
- `src/ofc_analysis/`: scenario loading, player observations, deterministic rendering, and the CLI.
- `src/ofc_solver/`: simple Monte Carlo move-ranker for the acting player's current move, plus the self-play arena and weight tuner in `selfplay.py`, `tunable_policy.py`, and `weight_tuner.py`.
- `scenarios/regression/`: small canned exact-state JSON scenarios for CLI and solver regression tests.
- `tests/`: unit, integration, analysis, and solver tests.

## Run Tests

```bash
python3 -m unittest discover -s tests
```

## Inspect A Scenario

```bash
python3 -m ofc_analysis.cli show-state scenarios/regression/immediate_scoring.json
python3 -m ofc_analysis.cli list-actions scenarios/regression/immediate_scoring.json
```

## Run The Simple Solver

The current solver is a Monte Carlo ranker. By default it uses the original random rollout policy; pass `--policy heuristic` to use the greedy heuristic rollout policy.

```bash
python3 -m ofc_analysis.cli solve-move scenarios/regression/immediate_scoring.json --observer player_0 --rollouts 100 --seed 123
python3 -m ofc_analysis.cli solve-move scenarios/regression/immediate_scoring.json --observer player_0 --rollouts 100 --seed 123 --policy heuristic
```

Model the opponent inside EV: `--opponent-policy` plays the opponent's simulated rollout decisions with a different policy, so EV is estimated against the modeled opponent rather than against the root policy playing both seats. Each estimate also reports simulated foul probability, Fantasyland probability, and mean royalties:

```bash
python3 -m ofc_analysis.cli solve-move scenarios/regression/immediate_scoring.json --observer player_0 --rollouts 100 --seed 123 --policy heuristic --opponent-policy population --json
```

Look ahead over several draw decisions with multi-level beam search:

```bash
python3 -m ofc_analysis.cli solve-move scenarios/regression/immediate_scoring.json --observer player_0 --rollouts 3 --seed 123 --policy heuristic --beam-search --beam-samples 8 --beam-width 6 --beam-depth 4 --json
```

More rollouts usually produce less noisy estimates but take longer. The seed makes results reproducible.

## Run Solver Benchmarks

The checked-in benchmark manifest is small and stable. To generate a larger local diagnostic corpus, run the generator first; generated scenarios are ignored by git.

```bash
python3 -m ofc_analysis.cli benchmark-solver scenarios/benchmarks/solver_diagnostics.json --policy random --json
python3 -m ofc_analysis.cli benchmark-solver scenarios/benchmarks/solver_diagnostics.json --policy heuristic --json
python3 -m ofc_solver.benchmark_corpus
python3 -m ofc_analysis.cli benchmark-solver scenarios/benchmarks/solver_expansive.json --policy random --json > /tmp/ofcp_random_expansive.json
python3 -m ofc_analysis.cli benchmark-solver scenarios/benchmarks/solver_expansive.json --policy heuristic --json > /tmp/ofcp_heuristic_expansive.json
python3 -m ofc_analysis.cli compare-benchmarks /tmp/ofcp_random_expansive.json /tmp/ofcp_heuristic_expansive.json --json
```

## EV Optimization

The move ranker evaluates root actions on paired Monte Carlo scenarios (common random numbers): every candidate sees the same sampled hidden state and rollout random stream for each sample. This reduces noise in action-to-action EV comparisons while preserving reproducibility with `--seed`. The implementation roadmap and planned calibration, opponent-model, Fantasyland-value, and multi-street-search work are documented in `docs/solver_improvements.md`.

Calibrate EV estimates against a nested high-budget reference on the fixed benchmark corpus:

```bash
python3 -m ofc_solver.ev_calibration scenarios/benchmarks/solver_diagnostics.json --policy heuristic --budgets 25 50 100 --reference-rollouts 500 --json > ev_calibration.json
```

The report includes top-action agreement, reference regret, per-action EV error, and selected-action foul/Fantasyland/royalty aggregates. The reference is a higher-budget rollout estimate using the same scenario-seed prefix; it is a convergence reference, not independent ground truth. Use `--holdout-fraction` to split the manifest into disjoint tune and holdout partitions, and `--independent-check N` to re-simulate each selected action on fresh unpaired streams with absolute EV error and a z-score:

```bash
python3 -m ofc_solver.ev_calibration scenarios/benchmarks/solver_diagnostics.json --policy heuristic --budgets 25 50 --reference-rollouts 200 --holdout-fraction 0.3 --independent-check 100 --json > ev_calibration.json
```

## Board Prospects (Probability Engine)

Estimate board-level probabilities for one seat: foul risk, Fantasyland entry/stay chances, expected royalties, and per-row final category distributions. Every sample deals the whole remaining hand over a fresh hidden-card assignment, so row probabilities respect the joint distribution of unseen cards:

```bash
python3 -m ofc_solver.probability_engine scenarios/regression/initial_deal.json --observer player_1 --samples 200 --seed 42
python3 -m ofc_solver.probability_engine scenarios/regression/initial_deal.json --observer player_1 --samples 200 --seed 42 --json
```

## Self-Play Training

The self-play layer lets two bots play full hands and matches on your machine
and gradually improve card placement. `TunableRolloutPolicy` scores candidate
actions with a weighted linear board model whose default weights reproduce the
heuristic scorer; an evolutionary tuner perturbs those weights and keeps any
mutant that outscores the current champion in a seeded match.

Play a match between two bots (each hand is a full OFC hand with Fantasyland
continuation):

```bash
python3 -m ofc_solver.selfplay --policy-a heuristic --policy-b tuned --hands 100 --seed 42
```

Train tuned weights by champion-versus-mutant self-play:

```bash
python3 -m ofc_solver.weight_tuner --hands-per-eval 100 --iterations 50 --seed 42 --workers 4 --output tuned_weights.json
```

Compare a trained champion against the default weights or the heuristic:

```bash
python3 -m ofc_solver.selfplay --policy-a tuned --weights-a tuned_weights.json --policy-b heuristic --hands 500 --seed eval
```

The tuner writes the champion weights, the per-iteration history, and a final
champion-versus-defaults match to the output JSON. Foul and cross-row ordering
penalties stay fixed, so the tuner can never train the policy toward fouled
boards.

## Play Against The AI (Web)

The repository includes a browser match mode: you play heads-up Pineapple
against a solver-driven bot with automatic dealing, multi-hand scoring,
Fantasyland, difficulty levels (easy / medium / hard / pro), an EV coach, and
post-match decision statistics.

- Opponent simulations use the population opponent model instead of a single
  greedy policy; the `pro` level deepens the simulation budget on the leading
  actions adaptively.
- Fantasyland layouts are scored by `ofc_solver.fantasyland_solver`: paired
  opponent simulations over heuristic candidates, including royalties, foul
  risk, and Fantasyland continuation.
- Coach evaluations are computed and stored server-side and tied to the
  session state version; each session is locked during a turn and stale
  submissions are rejected. Match results can be archived in SQLite with
  `python3 -m ofc_web.server --db data/matches.db`.

```bash
python3 -m pip install -e .
python3 -m ofc_web.server
```

Open http://127.0.0.1:8765 and choose a difficulty. See `web/README.md` for the
match API and the coach endpoints.

## Play One Hand Interactively

Use `play-hand` to play one hand from a single hero seat. Hero turns show the top 3 solver suggestions;
opponent turns only ask for visible placements.

```bash
python3 -m ofc_analysis.cli play-hand --hero player_0 --button player_1 --no-fantasyland --rollouts 5 --seed manual --policy heuristic
```

For your own turns, enter all dealt cards and use `top`, `middle`, `bottom`, or `discard` in card order.
To choose a solver suggestion, type its displayed rank, such as `1` for the top suggestion.
To choose a specific legal action after typing `list`, use `action N`.
For opponent draw turns, enter only the 2 visible placed cards and then their rows;
hidden discards are tracked internally as unknown cards.


### Population opponent model

The solver includes a configurable population-mixture opponent policy built
from random, heuristic, and tunable behavior. Its default weights are a
transparent starting prior, not a claim about measured player frequencies.
Use `--policy population` in solver benchmarks or `population` in self-play.
