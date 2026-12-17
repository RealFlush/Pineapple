"""Monte Carlo current-move ranking for the solver MVP."""

from __future__ import annotations

import math
import random
from dataclasses import replace
from typing import Callable, NamedTuple

from ofc.actions import GameAction
from ofc.state import GameState, HandPhase, PlayerId
from ofc.transitions import legal_actions
from ofc_analysis.action_codec import encode_action
from ofc_analysis.observation import PlayerObservation
from ofc_solver.beam_search import BeamSearchConfig, evaluate_root_action_with_beam, rollout_result_from_beam
from ofc_solver.early_search import EarlySearchCandidate, EarlySearchConfig, select_early_search_candidates
from ofc_solver.late_search import (
    FinalDrawAutoSearchConfig,
    LateSearchConfig,
    LateSearchResult,
    evaluate_final_draw_auto_root_action,
    evaluate_late_root_action,
)
from ofc_solver.models import SUPPORTED_ROOT_PHASES, MoveAnalysis, MoveEstimate
from ofc_solver.recommended import (
    RecommendedSolverConfig,
    RecommendedSolverDecision,
    choose_recommended_solver_policy,
)
from ofc_solver.root_action_risk import RootActionRiskAssessment, RootRiskConfig, score_root_action
from ofc_solver.rollout import run_rollout
from ofc_solver.rollout_policy import RandomRolloutPolicy, RolloutPolicy
from ofc_solver.sampler import sample_state


class _ActionEvaluation(NamedTuple):
    value: float
    late_search: LateSearchResult | None = None
    rollout: RolloutResult | None = None


def rank_actions_from_state(
    state: GameState,
    *,
    observer: PlayerId,
    rollouts_per_action: int,
    rng_seed: int | str | None,
    policy: RolloutPolicy | None = None,
    root_action_risk: bool = False,
    root_action_risk_config: RootRiskConfig | None = None,
    early_search: bool = False,
    early_search_config: EarlySearchConfig | None = None,
    late_search: bool = False,
    late_search_config: LateSearchConfig | None = None,
    final_draw_auto_search: bool = False,
    final_draw_auto_search_config: FinalDrawAutoSearchConfig | None = None,
    solver_mode: str = "manual",
    recommended_root_risk: bool = True,
    recommended_initial_early_search: bool = True,
    recommended_final_draw_auto: bool = True,
    opponent_policy: RolloutPolicy | None = None,
    beam_search: bool = False,
    beam_search_config: BeamSearchConfig | None = None,
) -> MoveAnalysis:
    """Rank legal root actions from an exact engine state.

    When ``opponent_policy`` is set, simulated opponent decisions in every
    rollout come from that policy instead of the root player's policy, so EV
    is estimated against the modeled opponent rather than against the root
    policy playing both seats.
    """

    _validate_rank_request(state.phase, state.acting_player, observer, rollouts_per_action)
    rng = random.Random(rng_seed)
    rollout_policy = policy or RandomRolloutPolicy()
    effective_early_search_config = early_search_config or EarlySearchConfig()
    effective_late_search_config = late_search_config or LateSearchConfig()
    effective_final_draw_auto_config = final_draw_auto_search_config or FinalDrawAutoSearchConfig()
    recommended_decision = _recommended_decision(
        state,
        solver_mode=solver_mode,
        final_draw_auto_config=effective_final_draw_auto_config,
        recommended_root_risk=recommended_root_risk,
        recommended_initial_early_search=recommended_initial_early_search,
        recommended_final_draw_auto=recommended_final_draw_auto,
    )
    effective_early_search = early_search or recommended_decision.early_search
    effective_root_action_risk = root_action_risk or recommended_decision.root_action_risk
    effective_final_draw_auto_search = final_draw_auto_search or recommended_decision.final_draw_auto_search
    candidate_set = (
        select_early_search_candidates(state, config=effective_early_search_config)
        if effective_early_search
        else None
    )
    root_actions = tuple(candidate.action for candidate in candidate_set.candidates) if candidate_set else tuple(legal_actions(state))
    action_indices = tuple(candidate.action_index for candidate in candidate_set.candidates) if candidate_set else None
    rollouts = (
        rollouts_per_action + effective_early_search_config.candidate_extra_rollouts
        if effective_early_search
        else rollouts_per_action
    )
    estimates = _rank_actions(
        root_actions,
        rollouts_per_action=rollouts,
        root_risk_fn=_root_risk_fn(state, root_action_risk_config) if effective_root_action_risk else None,
        action_indices=action_indices,
        candidates=candidate_set.candidates if candidate_set else None,
        scenario_seeds=_scenario_seeds(rng, rollouts),
        evaluate_fn=lambda action, scenario_seed: _evaluate_root_action(
            state,
            action,
            root_player=observer,
            rng=random.Random(_rollout_seed(scenario_seed)),
            policy=rollout_policy,
            opponent_policy=opponent_policy,
            late_search=late_search,
            late_search_config=effective_late_search_config,
            final_draw_auto_search=effective_final_draw_auto_search,
            final_draw_auto_search_config=effective_final_draw_auto_config,
            beam_search=beam_search,
            beam_search_config=beam_search_config,
        ),
    )
    return MoveAnalysis(
        observer=observer,
        phase=state.phase,
        rollouts_per_action=rollouts,
        rng_seed=rng_seed,
        ranked_actions=estimates,
        solver_mode=solver_mode,
        recommended_solver_enabled=recommended_decision.enabled,
        recommended_sub_policy=recommended_decision.sub_policy,
        recommended_root_risk_enabled=recommended_decision.root_action_risk,
        recommended_initial_early_search_enabled=recommended_decision.early_search,
        recommended_final_draw_auto_enabled=recommended_decision.final_draw_auto_search,
        recommended_final_draw_auto_candidate_count=recommended_decision.final_draw_auto_candidate_count,
        root_action_risk_enabled=effective_root_action_risk,
        early_search_enabled=effective_early_search,
        total_legal_actions=candidate_set.total_legal_actions if candidate_set else len(root_actions),
        candidate_count=len(root_actions),
        beam_size=effective_early_search_config.beam_size if effective_early_search else None,
        candidate_extra_rollouts=effective_early_search_config.candidate_extra_rollouts if effective_early_search else 0,
        draw_safe_candidates=effective_early_search_config.draw_safe_candidates if effective_early_search else False,
        draw_baseline_keep=effective_early_search_config.draw_baseline_keep if effective_early_search else 0,
        draw_safety_keep=effective_early_search_config.draw_safety_keep if effective_early_search else 0,
        late_search_enabled=late_search,
        late_search_mode=effective_late_search_config.mode if late_search else None,
        late_search_max_depth=effective_late_search_config.max_depth if late_search else None,
        late_search_max_nodes=effective_late_search_config.max_nodes if late_search else None,
        late_search_beam_size=effective_late_search_config.beam_size if late_search else None,
        final_draw_auto_search_enabled=effective_final_draw_auto_search,
        final_draw_auto_max_depth=effective_final_draw_auto_config.max_depth if effective_final_draw_auto_search else None,
        final_draw_auto_max_nodes=effective_final_draw_auto_config.max_nodes if effective_final_draw_auto_search else None,
        final_draw_auto_include_continuation=(
            effective_final_draw_auto_config.include_continuation if effective_final_draw_auto_search else False
        ),
        final_draw_continuation_rollouts=(
            effective_final_draw_auto_config.continuation_rollouts if effective_final_draw_auto_search else 0
        ),
    )


def rank_actions_from_observation(
    observation: PlayerObservation,
    *,
    rollouts_per_action: int,
    rng_seed: int | str | None,
    policy: RolloutPolicy | None = None,
    root_action_risk: bool = False,
    root_action_risk_config: RootRiskConfig | None = None,
    early_search: bool = False,
    early_search_config: EarlySearchConfig | None = None,
    late_search: bool = False,
    late_search_config: LateSearchConfig | None = None,
    final_draw_auto_search: bool = False,
    final_draw_auto_search_config: FinalDrawAutoSearchConfig | None = None,
    solver_mode: str = "manual",
    recommended_root_risk: bool = True,
    recommended_initial_early_search: bool = True,
    recommended_final_draw_auto: bool = True,
    opponent_policy: RolloutPolicy | None = None,
    beam_search: bool = False,
    beam_search_config: BeamSearchConfig | None = None,
) -> MoveAnalysis:
    """Rank legal root actions from an observer-facing information set.

    When ``opponent_policy`` is set, simulated opponent decisions in every
    rollout come from that policy instead of the root player's policy.
    """

    _validate_rank_request(observation.phase, observation.acting_player, observation.observer, rollouts_per_action)
    rng = random.Random(rng_seed)
    rollout_policy = policy or RandomRolloutPolicy()
    enumeration_state = sample_state(observation, rng=random.Random(rng_seed)).state
    effective_early_search_config = early_search_config or EarlySearchConfig()
    effective_late_search_config = late_search_config or LateSearchConfig()
    effective_final_draw_auto_config = final_draw_auto_search_config or FinalDrawAutoSearchConfig()
    recommended_decision = _recommended_decision(
        enumeration_state,
        solver_mode=solver_mode,
        final_draw_auto_config=effective_final_draw_auto_config,
        recommended_root_risk=recommended_root_risk,
        recommended_initial_early_search=recommended_initial_early_search,
        recommended_final_draw_auto=recommended_final_draw_auto,
    )
    effective_early_search = early_search or recommended_decision.early_search
    effective_root_action_risk = root_action_risk or recommended_decision.root_action_risk
    effective_final_draw_auto_search = final_draw_auto_search or recommended_decision.final_draw_auto_search
    candidate_set = (
        select_early_search_candidates(enumeration_state, config=effective_early_search_config)
        if effective_early_search
        else None
    )
    root_actions = tuple(candidate.action for candidate in candidate_set.candidates) if candidate_set else tuple(legal_actions(enumeration_state))
    action_indices = tuple(candidate.action_index for candidate in candidate_set.candidates) if candidate_set else None
    rollouts = (
        rollouts_per_action + effective_early_search_config.candidate_extra_rollouts
        if effective_early_search
        else rollouts_per_action
    )
    estimates = _rank_actions(
        root_actions,
        rollouts_per_action=rollouts,
        root_risk_fn=_root_risk_fn(enumeration_state, root_action_risk_config) if effective_root_action_risk else None,
        action_indices=action_indices,
        candidates=candidate_set.candidates if candidate_set else None,
        scenario_seeds=_scenario_seeds(rng, rollouts),
        evaluate_fn=lambda action, scenario_seed: _evaluate_root_action(
            sample_state(observation, rng=random.Random(scenario_seed)).state,
            action,
            root_player=observation.observer,
            rng=random.Random(_rollout_seed(scenario_seed)),
            policy=rollout_policy,
            opponent_policy=opponent_policy,
            late_search=late_search,
            late_search_config=effective_late_search_config,
            final_draw_auto_search=effective_final_draw_auto_search,
            final_draw_auto_search_config=effective_final_draw_auto_config,
            beam_search=beam_search,
            beam_search_config=beam_search_config,
        ),
    )
    return MoveAnalysis(
        observer=observation.observer,
        phase=observation.phase,
        rollouts_per_action=rollouts,
        rng_seed=rng_seed,
        ranked_actions=estimates,
        solver_mode=solver_mode,
        recommended_solver_enabled=recommended_decision.enabled,
        recommended_sub_policy=recommended_decision.sub_policy,
        recommended_root_risk_enabled=recommended_decision.root_action_risk,
        recommended_initial_early_search_enabled=recommended_decision.early_search,
        recommended_final_draw_auto_enabled=recommended_decision.final_draw_auto_search,
        recommended_final_draw_auto_candidate_count=recommended_decision.final_draw_auto_candidate_count,
        root_action_risk_enabled=effective_root_action_risk,
        early_search_enabled=effective_early_search,
        total_legal_actions=candidate_set.total_legal_actions if candidate_set else len(root_actions),
        candidate_count=len(root_actions),
        beam_size=effective_early_search_config.beam_size if effective_early_search else None,
        candidate_extra_rollouts=effective_early_search_config.candidate_extra_rollouts if effective_early_search else 0,
        draw_safe_candidates=effective_early_search_config.draw_safe_candidates if effective_early_search else False,
        draw_baseline_keep=effective_early_search_config.draw_baseline_keep if effective_early_search else 0,
        draw_safety_keep=effective_early_search_config.draw_safety_keep if effective_early_search else 0,
        late_search_enabled=late_search,
        late_search_mode=effective_late_search_config.mode if late_search else None,
        late_search_max_depth=effective_late_search_config.max_depth if late_search else None,
        late_search_max_nodes=effective_late_search_config.max_nodes if late_search else None,
        late_search_beam_size=effective_late_search_config.beam_size if late_search else None,
        final_draw_auto_search_enabled=effective_final_draw_auto_search,
        final_draw_auto_max_depth=effective_final_draw_auto_config.max_depth if effective_final_draw_auto_search else None,
        final_draw_auto_max_nodes=effective_final_draw_auto_config.max_nodes if effective_final_draw_auto_search else None,
        final_draw_auto_include_continuation=(
            effective_final_draw_auto_config.include_continuation if effective_final_draw_auto_search else False
        ),
        final_draw_continuation_rollouts=(
            effective_final_draw_auto_config.continuation_rollouts if effective_final_draw_auto_search else 0
        ),
    )


def _validate_rank_request(
    phase,
    acting_player: PlayerId,
    observer: PlayerId,
    rollouts_per_action: int,
) -> None:
    if phase not in SUPPORTED_ROOT_PHASES:
        raise ValueError(
            f"Unsupported root phase for solver ranking: {phase.value}. Supported phases: initial_deal, draw."
        )
    if observer != acting_player:
        raise ValueError("Solver MVP can only rank moves for the acting player")
    if rollouts_per_action <= 0:
        raise ValueError("rollouts_per_action must be positive")


def _recommended_decision(
    state: GameState,
    *,
    solver_mode: str,
    final_draw_auto_config: FinalDrawAutoSearchConfig,
    recommended_root_risk: bool,
    recommended_initial_early_search: bool,
    recommended_final_draw_auto: bool,
):
    if solver_mode not in {"manual", "recommended"}:
        raise ValueError("solver_mode must be one of: manual, recommended")
    if solver_mode != "recommended":
        return RecommendedSolverDecision(enabled=False, sub_policy=None)
    return choose_recommended_solver_policy(
        state,
        config=RecommendedSolverConfig(
            use_initial_early_search=recommended_initial_early_search,
            use_root_risk=recommended_root_risk,
            use_final_draw_auto=recommended_final_draw_auto,
        ),
        final_draw_auto_config=final_draw_auto_config,
    )


def _scenario_seeds(rng: random.Random, count: int) -> tuple[int, ...]:
    """Create one deterministic scenario seed per rollout, shared by every root action."""

    return tuple(rng.getrandbits(64) for _ in range(count))


def _rollout_seed(scenario_seed: int) -> int:
    """Derive a separate stream for future draws and policy tie-breaking."""

    return scenario_seed ^ 0x9E3779B97F4A7C15


def _rank_actions(
    actions: tuple[GameAction, ...],
    *,
    rollouts_per_action: int,
    scenario_seeds: tuple[int, ...],
    evaluate_fn: Callable[[GameAction, int], _ActionEvaluation],
    root_risk_fn: Callable[[GameAction], RootActionRiskAssessment] | None = None,
    action_indices: tuple[int, ...] | None = None,
    candidates: tuple[EarlySearchCandidate, ...] | None = None,
) -> tuple[MoveEstimate, ...]:
    """Rank actions on paired random scenarios (common random numbers).

    Every root action is evaluated against the same hidden-state sample and the
    same rollout random stream for a given sample index. This reduces variance
    in pairwise EV differences without changing the marginal rollout estimate.
    """

    if len(scenario_seeds) != rollouts_per_action:
        raise ValueError("scenario_seeds length must equal rollouts_per_action")
    estimates = []
    values_by_index: dict[int, tuple[float, ...]] = {}
    candidate_by_index = {} if candidates is None else {candidate.action_index: candidate for candidate in candidates}
    effective_indices = action_indices or tuple(range(len(actions)))
    for action_index, action in zip(effective_indices, actions, strict=True):
        evaluations = tuple(evaluate_fn(action, seed) for seed in scenario_seeds)
        values = tuple(evaluation.value for evaluation in evaluations)
        values_by_index[action_index] = values
        late_results = tuple(
            evaluation.late_search
            for evaluation in evaluations
            if evaluation.late_search is not None
        )
        root_risk = root_risk_fn(action) if root_risk_fn is not None else None
        estimates.append(
            _estimate(
                action_index,
                action,
                values,
                root_risk=root_risk,
                candidate=candidate_by_index.get(action_index),
                late_search_results=late_results,
                rollouts=tuple(
                    evaluation.rollout
                    for evaluation in evaluations
                    if evaluation.rollout is not None
                ),
            )
        )
    ranked = tuple(sorted(estimates, key=lambda estimate: (-estimate.mean_value, estimate.action_index)))
    if not ranked:
        return ranked
    # Compare every action with the selected leader on identical scenario indices.
    # This is a descriptive post-selection interval, not a selection-adjusted CI.
    leader_values = values_by_index[ranked[0].action_index]
    annotated = []
    for estimate in ranked:
        differences = tuple(
            value - leader_value
            for value, leader_value in zip(
                values_by_index[estimate.action_index], leader_values, strict=True
            )
        )
        gap = sum(differences) / len(differences)
        if len(differences) > 1:
            variance = sum((value - gap) ** 2 for value in differences) / (len(differences) - 1)
            half_width = 1.96 * math.sqrt(variance / len(differences))
            lower, upper = gap - half_width, gap + half_width
        else:
            lower = upper = None
        annotated.append(replace(
            estimate,
            paired_ev_gap_to_top=gap,
            paired_ev_ci_lower_to_top=lower,
            paired_ev_ci_upper_to_top=upper,
        ))
    return tuple(annotated)


def _root_risk_fn(
    state: GameState,
    config: RootRiskConfig | None,
) -> Callable[[GameAction], RootActionRiskAssessment]:
    effective_config = config or RootRiskConfig.default()
    return lambda action: score_root_action(state, action, config=effective_config)


def _estimate(
    action_index: int,
    action: GameAction,
    values: tuple[float, ...],
    *,
    root_risk: RootActionRiskAssessment | None = None,
    candidate: EarlySearchCandidate | None = None,
    late_search_results: tuple[LateSearchResult, ...] = (),
    rollouts: tuple[RolloutResult, ...] = (),
) -> MoveEstimate:
    mean_value = sum(values) / len(values)
    variance = sum((value - mean_value) ** 2 for value in values) / len(values)
    risk_score = 0.0 if root_risk is None else root_risk.contribution
    pattern_score = 0.0 if candidate is None else candidate.pattern_score
    final_score = mean_value + risk_score
    root_foul_probability = (
        sum(1 for rollout in rollouts if rollout.root_player_fouled) / len(rollouts)
        if rollouts
        else None
    )
    opponent_foul_probability = (
        sum(1 for rollout in rollouts if rollout.opponent_fouled) / len(rollouts)
        if rollouts
        else None
    )
    fantasyland_probability = (
        sum(1 for rollout in rollouts if rollout.root_player_next_fantasyland) / len(rollouts)
        if rollouts
        else None
    )
    opponent_fantasyland_probability = (
        sum(1 for rollout in rollouts if rollout.opponent_next_fantasyland) / len(rollouts)
        if rollouts
        else None
    )
    mean_root_royalties = (
        sum(rollout.root_player_royalties for rollout in rollouts) / len(rollouts)
        if rollouts
        else None
    )
    late_modes = {result.mode for result in late_search_results}
    fallback_reasons = tuple(
        reason
        for reason in (result.fallback_reason for result in late_search_results)
        if reason is not None
    )
    phase_auto_reasons = tuple(
        reason
        for reason in (result.phase_auto_search_reason for result in late_search_results)
        if reason is not None
    )
    continuation_reasons = tuple(
        reason
        for reason in (result.continuation_reason for result in late_search_results)
        if reason is not None
    )
    return MoveEstimate(
        action_index=action_index,
        action=encode_action(action_index, action),
        mean_value=final_score,
        stddev=math.sqrt(variance),
        sample_count=len(values),
        min_value=min(values),
        max_value=max(values),
        rollout_mean_value=mean_value,
        root_risk_score=risk_score,
        root_risk_reasons=() if root_risk is None else root_risk.reasons,
        pattern_score=pattern_score,
        pattern_reasons=() if candidate is None else candidate.reasons,
        selection_reasons=() if candidate is None else candidate.selection_reasons,
        candidate_rank=None if candidate is None else candidate.candidate_rank,
        final_score=final_score,
        late_search_activated=any(result.activated for result in late_search_results),
        late_search_mode=late_modes.pop() if len(late_modes) == 1 else "mixed" if late_modes else None,
        late_search_nodes=sum(result.nodes_searched for result in late_search_results),
        late_search_depth=max((result.depth_reached for result in late_search_results), default=0),
        late_search_candidate_count=sum(result.candidate_count for result in late_search_results),
        late_search_terminal_evaluations=sum(result.terminal_evaluations for result in late_search_results),
        late_search_fallback_reason=";".join(dict.fromkeys(fallback_reasons)) if fallback_reasons else None,
        phase_auto_search_activated=any(result.phase_auto_search_activated for result in late_search_results),
        phase_auto_search_reason=";".join(dict.fromkeys(phase_auto_reasons)) if phase_auto_reasons else None,
        phase_auto_search_tree_nodes=sum(result.phase_auto_search_tree_nodes for result in late_search_results),
        phase_auto_search_depth=max((result.phase_auto_search_depth for result in late_search_results), default=0),
        late_search_runtime_seconds=sum(result.runtime_seconds for result in late_search_results),
        final_draw_continuation_aware=any(result.continuation_aware for result in late_search_results),
        final_draw_continuation_triggered=any(result.continuation_triggered for result in late_search_results),
        final_draw_continuation_rollouts=sum(result.continuation_rollouts for result in late_search_results),
        final_draw_current_hand_value=_mean_or_zero(result.current_hand_value for result in late_search_results),
        final_draw_continuation_value=_mean_or_zero(result.continuation_value for result in late_search_results),
        final_draw_total_value=_mean_or_zero(result.value for result in late_search_results),
        final_draw_continuation_reason=(
            ";".join(dict.fromkeys(continuation_reasons)) if continuation_reasons else None
        ),
        final_draw_continuation_runtime_seconds=sum(
            result.continuation_runtime_seconds for result in late_search_results
        ),
        root_foul_probability=root_foul_probability,
        opponent_foul_probability=opponent_foul_probability,
        fantasyland_probability=fantasyland_probability,
        opponent_fantasyland_probability=opponent_fantasyland_probability,
        mean_root_royalties=mean_root_royalties,
    )


def _mean_or_zero(values) -> float:
    values = tuple(float(value) for value in values)
    if not values:
        return 0.0
    return sum(values) / len(values)


def _evaluate_root_action(
    state: GameState,
    action: GameAction,
    *,
    root_player: PlayerId,
    rng: random.Random,
    policy: RolloutPolicy,
    opponent_policy: RolloutPolicy | None = None,
    late_search: bool,
    late_search_config: LateSearchConfig,
    final_draw_auto_search: bool,
    final_draw_auto_search_config: FinalDrawAutoSearchConfig,
    beam_search: bool = False,
    beam_search_config: BeamSearchConfig | None = None,
) -> _ActionEvaluation:
    if beam_search and state.phase == HandPhase.DRAW:
        result = evaluate_root_action_with_beam(
            state,
            action,
            perspective=root_player,
            config=beam_search_config,
            policy=opponent_policy or policy,
            rng=rng,
        )
        return _ActionEvaluation(
            value=result.value,
            rollout=rollout_result_from_beam(result, root_player=root_player),
        )
    if late_search and state.phase == HandPhase.DRAW:
        result = evaluate_late_root_action(
            state,
            action,
            perspective=root_player,
            rng=rng,
            config=late_search_config,
            policy=policy,
        )
        return _ActionEvaluation(value=result.value, late_search=result)
    if final_draw_auto_search and state.phase == HandPhase.DRAW:
        result = evaluate_final_draw_auto_root_action(
            state,
            action,
            perspective=root_player,
            rng=rng,
            config=final_draw_auto_search_config,
            policy=policy,
        )
        return _ActionEvaluation(value=result.value, late_search=result)
    rollout = run_rollout(
        state,
        root_action=action,
        root_player=root_player,
        rng=rng,
        policy=policy,
        opponent_policy=opponent_policy,
    )
    return _ActionEvaluation(value=rollout.total_value, rollout=rollout)


__all__ = ["rank_actions_from_observation", "rank_actions_from_state"]
