# Solver Improvement Log

This document records solver-focused improvements, why they were added, how to
run them, and what the latest benchmark results showed. The engine remains the
source of truth for rules and state transitions; solver improvements live in
`src/ofc_solver/` and analysis/benchmark support lives in `src/ofc_analysis/`.

## Baseline: Random Rollout Monte Carlo

The original solver ranked each legal root action by applying that action,
running Monte Carlo rollouts with uniformly random legal future actions, and
ranking actions by average zero-sum score.

This was useful as a baseline, but diagnostics showed a major artifact:
rollout values were heavily driven by random future fouls rather than coherent
OFC placement quality.

## Benchmark And Diagnostic Harness

Added a benchmark manifest and CLI workflow:

```bash
python3 -m ofc_analysis.cli benchmark-solver scenarios/benchmarks/solver_diagnostics.json --policy random --json
python3 -m ofc_solver.benchmark_corpus
python3 -m ofc_analysis.cli benchmark-solver scenarios/benchmarks/solver_expansive.json --policy random --json
```

The harness records:

- ranked root actions
- current-hand EV
- continuation-hand EV
- continuation frequency
- root, opponent, and both-foul rates
- root and opponent Fantasyland frequency
- rollout policy decision count
- exact late-search activation frequency and node counts
- labeled top-1/top-3 agreement when a benchmark case has an oracle
- elapsed runtime
- comparison slices by benchmark tag

Generated expansive benchmark scenarios are intentionally ignored by git.

## Heuristic Rollout Policy V1

Added `HeuristicRolloutPolicy` beside the original `RandomRolloutPolicy`.
Random remains the default baseline.

The heuristic policy:

- uses engine `legal_actions()` and `apply_action()` only
- greedily scores legal rollout actions
- uses seeded RNG only for exact score ties
- penalizes completed fouls and dangerous completed row ordering
- rewards legal royalties and Fantasyland entry/stay
- prefers stronger bottom and middle construction before top strength
- penalizes fragile top-heavy shapes
- scores discards based on missed pair, flush, and straight value
- uses bounded Fantasyland candidate generation instead of random
  14-card assignment

Commands:

```bash
python3 -m ofc_analysis.cli solve-move scenarios/regression/immediate_scoring.json --observer player_0 --rollouts 100 --seed 123 --policy heuristic
python3 -m ofc_analysis.cli benchmark-solver scenarios/benchmarks/solver_diagnostics.json --policy heuristic --json
```

## Heuristic Rollout Policy V1.1

The first follow-up improvement made final rollout decisions more exact:

- if a candidate rollout action immediately reaches showdown, score it by the
  actual terminal hand result for the acting player
- keep board-shape scoring for non-terminal rollout actions
- cache repeated solver-layer row evaluations and Fantasyland option rankings
  without changing engine APIs or rule logic

This keeps the policy interpretable while avoiding heuristic approximation in
positions where the engine can already score the result exactly.

## Heuristic Rollout Policy V1.2

The next improvement added bounded exact late-street search:

- when a `DRAW` state has a small remaining normal-action tree, enumerate that
  tree to showdown
- score actions by minimax terminal value from the acting player's perspective
- treat the opponent as choosing the response that minimizes the acting
  player's zero-sum terminal score
- keep the default exact search bounded to at most 3 remaining normal draw
  decisions and 100 enumerated tree nodes
- fall back to the existing heuristic when the remaining tree is too large or
  the state is not a normal draw state

This targets the observed "too greedy" behavior in late streets. The rollout
policy can now look through a small number of forced future decisions instead
of overvaluing a shape that gets punished by the opponent's final response.

## Benchmark Comparison

Added side-by-side benchmark comparison:

```bash
python3 -m ofc_analysis.cli compare-benchmarks /tmp/ofcp_random_expansive.json /tmp/ofcp_heuristic_expansive.json --json
```

The comparison reports aggregate deltas and top-action changes by case.

The comparison now separates two kinds of rates:

- all-action rates, which average diagnostics across every legal root action
- top-action rates, which only average the action each solver run actually
  ranked first in each benchmark case

This distinction matters because all-action root foul rate can be high even
when the chosen top actions are less foul-prone. It also exposes whether exact
late-street search activated during rollout decisions instead of guessing from
aggregate foul rates alone.

The comparison also includes tag slices, so generated final-draw stress cases
can be separated from initial, early, mid, late, Fantasyland, strategy, and
survivability cases.

## Diagnostic Finding: Root Foul Rate Interpretation

After adding top-action and exact-search diagnostics, the high root/both foul
rates should not be interpreted as a single failure mode.

The current evidence points to three separate causes:

- all-action aggregate root foul rate is inflated by bad legal root actions the
  solver did not choose
- many generated final-draw random-walk cases are already structurally doomed,
  so no late-street exact search can rescue them
- non-final top-action root foul rate is still meaningfully above zero, which
  means early greedy placement quality still needs work

## Heuristic Rollout Policy V1.3

V1.3 added a survivability component for incomplete boards:

- penalize unsupported top `QQ+` pairs
- penalize unsupported top trips more heavily
- penalize middle strength that outpaces bottom support
- penalize underbuilt bottom rows in early/mid shapes
- attach debug reasons such as `unsupported-top-pair`,
  `unsupported-top-trips`, `middle-over-bottom-pressure`, and
  `bottom-underbuilt`

It also added strategy/survivability generated benchmark cases and tag-sliced
benchmark comparison output.

## Latest Measured Result

On the generated expansive corpus with 56 cases:

| Metric | Random | Heuristic V1.3 | Delta |
| --- | ---: | ---: | ---: |
| Root foul rate | 0.6961 | 0.4269 | -0.2692 |
| Both-foul rate | 0.4771 | 0.1672 | -0.3099 |
| Top-action root foul rate | 0.3789 | 0.3230 | -0.0559 |
| Top-action both-foul rate | 0.3106 | 0.2360 | -0.0745 |
| Top-action continuation frequency | 0.0124 | 0.0683 | +0.0559 |
| Top-action exact-search activation | 0.0000 | 0.8696 | +0.8696 |
| Labeled top-1 agreement | 1.0000 | 1.0000 | 0.0000 |
| Labeled top-3 agreement | 1.0000 | 1.0000 | 0.0000 |
| Runtime | 7.18s | 124.46s | +117.28s |

Selected tag slices from the same run:

| Slice | Cases | Random Top Root Foul | Heuristic Top Root Foul | Random Top Both-Foul | Heuristic Top Both-Foul |
| --- | ---: | ---: | ---: | ---: | ---: |
| initial_deal | 10 | 0.0000 | 0.2143 | 0.0000 | 0.0714 |
| early_draw | 15 | 0.3902 | 0.1707 | 0.3902 | 0.0976 |
| mid_draw | 11 | 0.1515 | 0.1212 | 0.1212 | 0.1212 |
| late_draw | 8 | 0.4167 | 0.2083 | 0.1667 | 0.0833 |
| final_draw | 12 | 0.8571 | 0.8571 | 0.7429 | 0.7429 |
| strategy | 3 | 0.8889 | 0.5556 | 0.8889 | 0.3333 |

For heuristic top actions, excluding cases tagged `final_draw` gives root foul
rate 0.1746 and both-foul rate 0.0952. Excluding the newly added strategy
stress cases as well gives root foul rate 0.1453 and both-foul rate 0.0769.
Initial+early non-strategy cases improved from the previous 0.1667 root foul
baseline to 0.1333.

Interpretation:

- The heuristic materially reduced all-action foul-heavy rollout artifacts.
- Exact terminal scoring improved late rollout correctness where no heuristic
  approximation is needed.
- Bounded exact late-street search further reduced root and both-foul rates,
  but with a meaningful runtime increase.
- Exact late-search activates frequently on heuristic top actions, so the
  remaining root foul rate is not explained only by exact search failing to
  trigger.
- V1.3 helped early, mid, late, and strategy slices, but initial-deal top
  actions are still noisy and need direct root-action risk handling or more
  rollouts.
- The current bottleneck is still heuristic runtime, especially repeated action
  scoring through engine application during rollouts.
- The next solver-policy work should address root-action risk directly rather
  than relying only on rollout policy improvements after a root action is
  already fixed.

## Self-Play Weight Tuning

Added a self-play layer on top of the engine for gradual placement improvement:

- `TunableRolloutPolicy` in `src/ofc_solver/tunable_policy.py`: a greedy policy
  that scores candidate actions as a weighted linear combination of the same
  board features the heuristic uses (row strength, open capacity, shape,
  survivability, discard value, royalties, Fantasyland entry/stay). The default
  weights reproduce the heuristic scorer; foul and cross-row ordering penalties
  stay fixed and untunable.
- `src/ofc_solver/selfplay.py`: the arena. `play_hand` plays one full hand
  between two policies, and `play_match` plays a multi-hand match with real
  Fantasyland continuation hands via `advance_after_showdown`. Summaries track
  zero-sum points, foul rates, and Fantasyland rates.
- `src/ofc_solver/weight_tuner.py`: the trainer. Each iteration mutates the
  champion weights, plays a seeded champion-versus-mutant match, and promotes
  the mutant when it outscores the champion. Optional `--workers` splits the
  evaluation across processes. The output JSON contains the champion weights,
  the full history, and a final champion-versus-defaults match.

Commands:

```bash
python3 -m ofc_solver.selfplay --policy-a heuristic --policy-b tuned --hands 100 --seed 42
python3 -m ofc_solver.weight_tuner --hands-per-eval 100 --iterations 50 --seed 42 --workers 4 --output tuned_weights.json
python3 -m ofc_solver.selfplay --policy-a tuned --weights-a tuned_weights.json --policy-b heuristic --hands 500 --seed eval
```

A six-iteration smoke run (30 hands per evaluation) already produced a champion
that beat the default weights, confirming the loop improves placement without
any engine changes.


## EV Optimization Roadmap: Pineapple vs. Average Opponent

The optimization target is expected points per hand/match against a representative average opponent in Pineapple OFC with Fantasyland. The goal is not merely to increase self-play win rate: move ranking must estimate the value of each legal placement more reliably, and the evaluation opponent must be held fixed while candidate policies are compared.

### Phase 1: Paired Monte Carlo scenarios (implemented)

rank_actions_from_state and rank_actions_from_observation now use common random numbers when comparing root actions:

- a deterministic list of scenario seeds is generated once per ranking request;
- every candidate action is evaluated against the same sampled hidden state for each scenario;
- each candidate also receives the same independent rollout RNG stream for that scenario;
- the observation sampler and rollout RNG use separate streams, so sampling hidden cards does not shift the future-draw sequence;
- fixed seeds remain reproducible.

This is a variance-reduction technique for differences between actions. It does not make the rollout policy stronger and does not remove bias caused by a weak continuation policy. Each returned move estimate now also includes candidate-minus-leader paired EV gap and a normal-approximation 95% interval computed from per-scenario differences. The interval is descriptive after selecting the leader (not selection-adjusted); with one rollout the interval is omitted. This makes the common-random-number benefit visible instead of reporting only marginal per-action variance.

### Phase 2: EV calibration and benchmark quality

Build a fixed, versioned corpus stratified by street, board texture, opponent Fantasyland state, and our own Fantasyland state. For each case:

- compare low-budget estimates with high-budget reference estimates;
- record top-action stability, paired EV gaps, foul probability, royalties, Fantasyland entry/stay rates, and runtime;
- report confidence intervals and calibration error, not only top-1 agreement;
- keep a held-out validation corpus that is never used for policy tuning.

### Phase 3: Card probability and opponent model

Use the actual game configuration and visible-card accounting to model remaining-card distributions. Estimate joint outcomes rather than multiplying independent row probabilities, since a physical card can only be used once. The average-opponent model should be trained or calibrated from a documented baseline policy mix and evaluated on held-out hands.

### Phase 4: Fantasyland continuation value

Replace fixed Fantasyland bonuses in decision evaluation with a state-dependent continuation value. It must include the configured entry-card count, the probability of staying in Fantasyland, future Fantasyland hand value, opponent counter-Fantasyland probability, and the actual scoring/royalty rules. Validate this value by long-run simulation using advance_after_showdown.

### Phase 5: Multi-street search

Extend bounded search with sampled future draws and opponent responses. Use beam search to control branching, retain diverse board shapes, and evaluate leaves with a calibrated value function. Exact terminal scoring and legal-action validation remain authoritative.

### Phase 6: Policy optimization

Only after the evaluation harness is stable, optimize the placement policy. Use paired seeds and multiple opponent baselines, promote candidates only when the held-out paired score improvement is statistically credible, and track foul rate and Fantasyland outcomes as guardrails.

### Acceptance criteria

- all existing unit and regression tests pass;
- paired-scenario tests prove every root action receives the same scenario seed sequence;
- fixed-seed rankings are deterministic;
- no policy improvement is accepted solely on the training self-play sample;
- report mean points per hand, paired confidence interval, foul rate, Fantasyland entry/stay rates, and runtime against the frozen average-opponent suite.


### Phase 2a: Paired EV uncertainty (implemented)

`MoveEstimate` now exposes:

- `paired_ev_gap_to_top`: candidate mean EV minus the top-ranked action mean EV, using the same scenario index for both actions;
- `paired_ev_ci_lower_to_top` and `paired_ev_ci_upper_to_top`: a 95% normal-approximation interval over paired differences;
- intervals are `None` when only one rollout is available.

The interval is explicitly descriptive after choosing the leader; it is not a
selection-adjusted confidence interval and must not be interpreted as proof
that the selected action is truly optimal. The next calibration step is to
compare low-budget estimates against independent high-budget references on a
held-out corpus.


## Phase 2b: EV convergence calibration harness

Added `python -m ofc_solver.ev_calibration` to compare low rollout budgets
against a higher-budget reference on the same fixed benchmark manifest. It
reports, per budget:

- top-1 action agreement with the reference;
- reference regret: reference-best EV minus the reference EV of the action
  selected by the low-budget run;
- mean absolute and root-mean-squared EV error across legal root actions;
- per-case results with street, tags, selected actions, and reference top gap.

The low-budget and reference runs use the same deterministic scenario-seed
prefix (common random numbers), so the smaller run is nested inside the
reference sample. This makes convergence comparisons reproducible and reduces
noise, but the high-budget result is **not independent ground truth** and the
metrics do not measure bias shared by the rollout policy. A held-out corpus and
an independently validated opponent/outcome reference remain future work.

Example:

```bash
python3 -m ofc_solver.ev_calibration scenarios/benchmarks/solver_diagnostics.json --policy heuristic --budgets 25 50 100 --reference-rollouts 500 --json > ev_calibration.json
```


## Phase 3: Population opponent model (initial prior)

Added `PopulationOpponentPolicy`, a configurable behavioral mixture of the
existing random, heuristic, and tunable policies. The default mixture weights
(15% random, 55% heuristic, 30% tunable) are explicit starting priors, **not
empirically measured population frequencies**. A component is sampled on each
decision, so this models a population mixture at the decision level rather
than a persistent player archetype. The weights can be replaced when real
opponent-hand data becomes available.

Use it in solver benchmarks with `--policy population`, or in self-play with
`--policy-a population` / `--policy-b population`. Compare candidate policies
against this fixed baseline on a held-out seed range; do not tune and report
performance on the same seeds.


## Phase 3b: Empirical decision model (corpus-backed)

`src/ofc_solver/empirical_opponent.py` adds a corpus-backed policy. A JSONL row stores a coarse acting-player context and the chosen placement pattern (row assignment for each card in the acting player's draw). Context includes street, row occupancy/capacity, Fantasyland status, draw length, rank-pair/trips texture, suit concentration, and rank span.

Create records from a state/action pair with `decision_record(state, action)`, persist them with `write_decisions(path, records)`, and load them with `EmpiricalOpponentPolicy.from_jsonl(path)`. The model uses exact-context counts, then occupancy-level and street-level backoff, and samples only from engine-generated legal actions. If no matching data exists it falls back to the existing population prior.

**Data limitation:** this is an ingestion/model interface, not a trained population model. No real-player corpus is bundled, so the existing 15/55/30 prior remains the fallback. Records must be collected from player-visible decision logs; do not export opponent private draws, hidden discards, or concealed Fantasyland cards. Split data by player/session or hand before tuning and evaluation to prevent leakage.

## Phase 2c: Opponent policy inside EV ranking

`run_rollout`, the Fantasyland continuation simulation, and both ranking
entrypoints now accept an `opponent_policy`. When set, the non-root seat's
simulated decisions come from that policy, so EV is estimated against the
modeled opponent instead of the root policy playing both seats. `solve-move`
exposes `--opponent-policy`. Every `MoveEstimate` also aggregates rollout
outcomes: root/opponent foul probability, Fantasyland probability, and mean
root royalties. These are `None` when evaluation ran through exact search
paths without full rollouts.

## Phase 2d: Calibration extensions

The calibration harness gained three complements to the nested reference:

- outcome aggregates per case (selected-action foul probability, Fantasyland
  probability, mean royalties) and per-action foul-probability MAE against
  the reference;
- `--holdout-fraction` deterministically partitions a manifest into disjoint
  tune and holdout partitions reported side by side;
- `--independent-check N` re-simulates each selected action on fresh unpaired
  random streams and reports absolute EV error with a z-score. This is the
  only check that does not share the CRN prefix with the low-budget estimate.
- calibration rollouts accept `--opponent-policy`.

## Phase 3c: Board probability engine

`src/ofc_solver/probability_engine.py` estimates board-level prospects for one
seat by simulating the remaining hand many times over fresh hidden-card
assignments: foul probability, Fantasyland entry/stay probability, expected
royalties, and per-row final category distributions. Because each sample deals
the entire remainder of the hand, row probabilities respect the joint
distribution of unseen cards (one card cannot fill two rows, and shared unseen
cards are consumed in correct turn order). CLI:
`python3 -m ofc_solver.probability_engine scenario.json --observer ...`.

## Phase 4: Fantasyland continuation value

`src/ofc_solver/fantasyland_value.py` measures the Fantasyland entry value in
points by simulating full Fantasyland hands through the engine (expected
zero-sum for the Fantasyland seat, cached per config/samples/seed). With a
default configuration it measures roughly +15 points per hand; the previous
fixed 500-unit bonus implicitly assumed 12.5 points. `TunableRolloutPolicy`
accepts `calibrate_fantasyland_value=True` (plus `fantasyland_value_samples`
and `fantasyland_value_seed`) to replace the fixed bonus with
`ROYALTY_UNIT_SCORE * measured_value`; the default remains backward
compatible. The heuristic policy keeps its fixed bonus so existing benchmark
baselines stay comparable.

## Phase 5: Multi-level beam search

`src/ofc_solver/beam_search.py` extends bounded search across draw decisions:
expand legal placements level by level, prune to the most promising board
shapes with a fast static scorer, and evaluate surviving leaves with
greedy-completed rollouts, exact terminal scoring, and the standard one-hand
Fantasyland continuation. Future-card uncertainty is handled by shuffling the
remaining undealt cards per leaf rollout. `solve-move` exposes `--beam-search`
with `--beam-samples`, `--beam-width`, and `--beam-depth`.

## Phase 6: Paired tuner with promotion guardrails

The weight tuner now promotes candidates only when the improvement is
credible:

- every iteration plays seat-swapped champion-versus-mutant matches, so the
  paired advantage cancels seat bias;
- `--evals-per-iteration` independent seed blocks produce a normal-approx
  confidence interval; promotion requires the interval to clear
  `--accept-margin`;
- a foul-rate guardrail (`--max-foul-rate-increase`) rejects candidates that
  foul more than the champion;
- `--validation-hands` runs a held-out paired check that must confirm the
  advantage before promotion;
- Gaussian mutation with 1/5-rule step-size adaptation replaces uniform
  multiplicative mutation (`--no-adapt-step-size` disables it). CMA-ES remains
  the natural next optimizer once this harness is stable.

## Test fixes

Two main-branch tests could never pass and were corrected: the paired
scenario-seed test compared tuples against the lists it collected itself, and
the empirical-opponent session-metadata test expected the button player when
the first acting player is the non-button seat.
