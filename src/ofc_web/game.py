"""Game sessions: hero versus a solver-driven AI opponent.

Each session is a multi-hand match with automatic dealing, Fantasyland
continuation, per-hand scoring, coach reviews, and running statistics. The AI
opponent replaces the random legal-action baseline of the manual trainer: it
ranks its own legal actions with the repository solver under a difficulty
budget.

Correctness invariants:

- Bot randomness is derived from ``seed:bot:<counter>`` so a full match is
  reproducible from the original seed while successive bot decisions never
  reuse the same random stream.
- Coach snapshots are computed and stored server-side, keyed by the session's
  ``state_version``; decision reviews only use server-held snapshots, never
  evaluations supplied by the browser.
- Hero actions carry an optional ``expected_version`` so a stale double-submit
  is rejected instead of mutating the match twice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import random
import threading
import uuid
from typing import Any

from ofc.actions import GameAction
from ofc.engine import new_hand, showdown
from ofc.deck import make_deck
from ofc.cards import format_card
from ofc.state import GameState, HandPhase, PlayerId, get_player
from ofc.transitions import advance_after_showdown, apply_action, validate_action
from ofc_analysis.action_codec import decode_action
from ofc_analysis.observation import project_observation
from ofc_solver.early_search import EarlySearchConfig
from ofc_solver.fantasyland_solver import rank_fantasyland_sets
from ofc_solver.monte_carlo import rank_actions_from_observation
from ofc_solver.models import MoveAnalysis, MoveEstimate
from ofc_solver.opponent_model import PopulationOpponentPolicy
from ofc_solver.rollout_policy import RolloutPolicy
from ofc_solver.tunable_policy import TunableRolloutPolicy


HERO = PlayerId.PLAYER_0
OPPONENT = PlayerId.PLAYER_1

_COACH_ROLLOUTS = 4
_COACH_BEAM = 12
_COACH_TOP = 6
_COACH_REFINE_TOP = 3
_COACH_REFINE_ROLLOUTS = 10


@dataclass(frozen=True)
class DifficultyConfig:
    """Solver budget for one AI difficulty level."""

    name: str
    label: str
    rollouts: int
    beam: int
    opponent_policy: RolloutPolicy | None = None
    refine_top: int = 0
    refine_rollouts: int = 0
    fantasyland_worlds: int = 8
    fantasyland_candidates: int = 8
    description: str = ""


DIFFICULTIES: dict[str, DifficultyConfig] = {
    "easy": DifficultyConfig(
        name="easy",
        label="Легко",
        rollouts=0,
        beam=0,
        description="Быстрая жадная политика без симуляций.",
    ),
    "medium": DifficultyConfig(
        name="medium",
        label="Средне",
        rollouts=4,
        beam=8,
        opponent_policy=PopulationOpponentPolicy(),
        description="Monte Carlo против смешанной модели соперника.",
    ),
    "hard": DifficultyConfig(
        name="hard",
        label="Сложно",
        rollouts=6,
        beam=10,
        opponent_policy=PopulationOpponentPolicy(),
        fantasyland_worlds=12,
        description="Расширенный поиск против модели популяции соперников.",
    ),
    "pro": DifficultyConfig(
        name="pro",
        label="Про",
        rollouts=8,
        beam=12,
        opponent_policy=PopulationOpponentPolicy(),
        refine_top=5,
        refine_rollouts=16,
        fantasyland_worlds=16,
        fantasyland_candidates=10,
        description="Адаптивный бюджет: быстрая оценка, затем углубление лидеров.",
    ),
}

_GREEDY_POLICY = TunableRolloutPolicy()


@dataclass
class GameSession:
    """One hero-versus-AI match held in server memory."""

    session_id: str
    difficulty: str
    seed: str
    state: GameState
    hand_history: list[dict[str, Any]] = field(default_factory=list)
    decision_reviews: list[dict[str, Any]] = field(default_factory=list)
    state_version: int = 0
    bot_action_counter: int = 0
    coach_snapshots: dict[int, dict[str, Any]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def config(self) -> DifficultyConfig:
        return DIFFICULTIES[self.difficulty]


def start_game(difficulty: str, *, seed: int | str | None = None) -> GameSession:
    """Create a new match session with a dealt opening hand."""

    if difficulty not in DIFFICULTIES:
        supported = ", ".join(sorted(DIFFICULTIES))
        raise ValueError(f"Unsupported difficulty {difficulty!r}. Supported: {supported}")
    resolved_seed = str(seed) if seed is not None else uuid.uuid4().hex
    state = new_hand(button=OPPONENT, seed=resolved_seed)
    session = GameSession(
        session_id=uuid.uuid4().hex,
        difficulty=difficulty,
        seed=resolved_seed,
        state=state,
    )
    _run_until_hero_turn(session)
    return session


def bot_action(state: GameState, difficulty: str, *, rng: random.Random) -> GameAction:
    """Choose the AI opponent's action for the current acting state."""

    config = DIFFICULTIES[difficulty]
    if state.phase == HandPhase.FANTASYLAND_SET:
        if config.rollouts == 0:
            return _GREEDY_POLICY.choose_action(state, rng=rng)
        return _fantasyland_bot_action(state, config, rng)
    if config.rollouts == 0:
        return _GREEDY_POLICY.choose_action(state, rng=rng)
    analysis = _rank_with_budget(
        project_observation(state, state.acting_player),
        config,
        rng_seed=rng.getrandbits(64),
    )
    return decode_action(analysis.ranked_actions[0].action)


def _fantasyland_bot_action(state: GameState, config: DifficultyConfig, rng: random.Random) -> GameAction:
    from ofc_analysis.action_codec import encode_action

    estimates = rank_fantasyland_sets(
        state,
        max_candidates=config.fantasyland_candidates,
        worlds=config.fantasyland_worlds,
        opponent_policy=config.opponent_policy,
        rng_seed=rng.getrandbits(64),
    )
    return estimates[0].action


def _payload_key(payload: dict[str, Any]) -> str:
    """Stable hashable key for an encoded action payload."""

    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _rank_with_budget(
    observation,
    config: DifficultyConfig,
    *,
    rng_seed: int | str,
) -> MoveAnalysis:
    """Rank actions, optionally deepening the simulation on the leading few."""

    analysis = rank_actions_from_observation(
        observation,
        rollouts_per_action=config.rollouts,
        rng_seed=rng_seed,
        policy=_GREEDY_POLICY,
        opponent_policy=config.opponent_policy,
        early_search=True,
        early_search_config=EarlySearchConfig(
            beam_size=config.beam,
            candidate_extra_rollouts=0,
        ),
        solver_mode="manual",
        recommended_root_risk=False,
        recommended_initial_early_search=False,
        recommended_final_draw_auto=False,
    )
    if config.refine_top <= 0:
        return analysis
    leading = analysis.ranked_actions[: config.refine_top]
    leading_payloads = {_payload_key(estimate.action.payload) for estimate in leading}
    refined = rank_actions_from_observation(
        observation,
        rollouts_per_action=config.refine_rollouts,
        rng_seed=f"{rng_seed}:refine",
        policy=_GREEDY_POLICY,
        opponent_policy=config.opponent_policy,
        early_search=True,
        early_search_config=EarlySearchConfig(
            beam_size=config.beam,
            candidate_extra_rollouts=0,
        ),
        solver_mode="manual",
        recommended_root_risk=False,
        recommended_initial_early_search=False,
        recommended_final_draw_auto=False,
    )
    refined_by_payload = {_payload_key(estimate.action.payload): estimate for estimate in refined.ranked_actions}
    refined_top_payload = _payload_key(refined.ranked_actions[0].action.payload) if refined.ranked_actions else None
    stage1_top_payload = _payload_key(analysis.ranked_actions[0].action.payload) if analysis.ranked_actions else None
    merged: list[MoveEstimate] = []
    for estimate in refined.ranked_actions:
        if _payload_key(estimate.action.payload) in leading_payloads:
            merged.append(estimate)
    for estimate in analysis.ranked_actions:
        if _payload_key(estimate.action.payload) not in leading_payloads:
            merged.append(estimate)
    merged.sort(key=lambda estimate: -estimate.mean_value)
    merged_top_payload = _payload_key(merged[0].action.payload) if merged else None
    if merged_top_payload != refined_top_payload:
        merged = [
            _strip_paired_confidence(estimate) if _payload_key(estimate.action.payload) in refined_by_payload else estimate
            for estimate in merged
        ]
    if merged_top_payload != stage1_top_payload:
        merged = [
            _strip_paired_confidence(estimate) if _payload_key(estimate.action.payload) not in refined_by_payload else estimate
            for estimate in merged
        ]
    return MoveAnalysis(
        observer=analysis.observer,
        phase=analysis.phase,
        rollouts_per_action=analysis.rollouts_per_action,
        rng_seed=analysis.rng_seed,
        ranked_actions=tuple(merged),
        solver_mode=analysis.solver_mode,
        candidate_count=analysis.candidate_count,
        total_legal_actions=analysis.total_legal_actions,
    )


def apply_hero_action(
    session: GameSession,
    action: GameAction,
    *,
    expected_version: int | None = None,
) -> None:
    """Apply the hero's validated action, then run the AI and advance the match."""

    if expected_version is not None and expected_version != session.state_version:
        raise ValueError(
            f"Stale game state: expected version {expected_version}, current is {session.state_version}"
        )
    if session.state.acting_player != HERO:
        raise ValueError("It is not the hero's turn")
    validate_action(session.state, action)
    session.state = apply_action(session.state, action)
    session.state_version += 1
    _run_until_hero_turn(session)


def _strip_paired_confidence(estimate: MoveEstimate) -> MoveEstimate:
    """Return a copy whose paired-to-top statistics are dropped.

    Paired intervals are only meaningful against the top of their own
    analysis; after a merge the baseline can change, so invalid intervals are
    cleared instead of being presented as certainty.
    """

    from dataclasses import replace

    return replace(
        estimate,
        paired_ev_gap_to_top=None,
        paired_ev_ci_lower_to_top=None,
        paired_ev_ci_upper_to_top=None,
    )


def _run_until_hero_turn(session: GameSession) -> None:
    """Alternate AI decisions and hand transitions until the hero must act."""

    guard = 0
    while True:
        guard += 1
        if guard > 12:
            raise RuntimeError("Game loop exceeded safety limit")
        if session.state.phase in {HandPhase.SHOWDOWN, HandPhase.TERMINAL}:
            _complete_hand(session)
            continue
        if session.state.acting_player == OPPONENT:
            rng = random.Random(f"{session.seed}:bot:{session.bot_action_counter}")
            session.bot_action_counter += 1
            action = bot_action(session.state, session.difficulty, rng=rng)
            validate_action(session.state, action)
            session.state = apply_action(session.state, action)
            continue
        return


def _complete_hand(session: GameSession) -> None:
    """Score the finished hand, record history, and deal the next hand."""

    state = session.state
    if state.phase == HandPhase.SHOWDOWN:
        state, result = showdown(state)
    else:
        _, result = showdown(state)
    left, right = result.left, result.right
    hero_score = left if PlayerId(left.player_id) == HERO else right
    opponent_score = right if hero_score is left else left
    session.hand_history.append(
        {
            "hand_number": state.hand_number,
            "hero_points": hero_score.total_points,
            "opponent_points": opponent_score.total_points,
            "hero_fouled": hero_score.fouled,
            "opponent_fouled": opponent_score.fouled,
            "hero_royalties": hero_score.royalties,
            "opponent_royalties": opponent_score.royalties,
            "hero_fantasyland": get_player(state, HERO).fantasyland_active,
            "opponent_fantasyland": get_player(state, OPPONENT).fantasyland_active,
        }
    )
    next_deck = make_deck(seed=f"{session.seed}:{state.hand_number + 1}")
    session.state = advance_after_showdown(state, result, next_deck)
    session.state_version += 1
    session.coach_snapshots.clear()


def coach_analysis(session: GameSession) -> dict[str, Any]:
    """Rank the hero's legal actions with EV, risk, and an explanation.

    The resulting snapshot is stored server-side keyed by ``state_version``
    and returned with a ``coach_version`` handle the client must pass back
    when submitting the action.
    """

    state = session.state
    if state.acting_player != HERO:
        raise ValueError("Coach analysis is only available on the hero's turn")
    if state.phase not in {HandPhase.INITIAL_DEAL, HandPhase.DRAW, HandPhase.FANTASYLAND_SET}:
        raise ValueError(f"Coach does not support phase {state.phase.value}")
    if state.phase == HandPhase.FANTASYLAND_SET:
        snapshot = _fantasyland_coach(session)
    else:
        snapshot = _monte_carlo_coach(session)
    session.coach_snapshots.clear()
    session.coach_snapshots[session.state_version] = snapshot
    return snapshot


def _monte_carlo_coach(session: GameSession) -> dict[str, Any]:
    analysis = _rank_with_budget(
        project_observation(session.state, HERO),
        DifficultyConfig(
            name="coach",
            label="coach",
            rollouts=_COACH_ROLLOUTS,
            beam=_COACH_BEAM,
            opponent_policy=PopulationOpponentPolicy(),
            refine_top=_COACH_REFINE_TOP,
            refine_rollouts=_COACH_REFINE_ROLLOUTS,
        ),
        rng_seed=f"{session.seed}:{session.state.hand_number}:coach:{session.state_version}",
    )
    return _format_ranked(analysis.ranked_actions[:_COACH_TOP], analysis, session)


def _fantasyland_coach(session: GameSession) -> dict[str, Any]:
    state = session.state
    config = session.config
    estimates = rank_fantasyland_sets(
        state,
        max_candidates=config.fantasyland_candidates,
        worlds=config.fantasyland_worlds,
        opponent_policy=config.opponent_policy,
        rng_seed=f"{session.seed}:{state.hand_number}:coach:{session.state_version}",
    )
    options = []
    for estimate in estimates[:_COACH_TOP]:
        encoded = _action_payload(estimate.action)
        options.append(
            {
                "rank": 0,
                "action_index": estimate.action_index,
                "action_type": "set_fantasyland_hand",
                "payload": encoded,
                "mean_value": round(estimate.mean_value, 4),
                "mean_value_stddev": round(estimate.stddev, 4),
                "root_foul_probability": 1.0 if estimate.foul else 0.0,
                "fantasyland_probability": 1.0 if estimate.stays_in_fantasyland else 0.0,
                "mean_root_royalties": estimate.mean_royalties,
                "sample_count": estimate.sample_count,
                "selection_reasons": list(estimate.reasons),
                "heuristic_score": round(estimate.heuristic_score, 4),
            }
        )
    _finalize_options(options)
    best = options[0] if options else None
    return {
        "phase": state.phase.value,
        "state_version": session.state_version,
        "coach_version": session.state_version,
        "hand_number": state.hand_number,
        "board": _board_snapshot(session),
        "options": options,
        "best": best,
        "explanation": (
            "Fantasyland: варианты оценены симуляцией остатка раздачи против "
            "модели соперника (общие случайные миры); EV включает очки за ряды, "
            "роялти и результат соперника."
        ),
    }


def _finalize_options(options: list[dict[str, Any]]) -> None:
    """Fill ranks, EV gaps, and confidence labels relative to the top option."""

    if not options:
        return
    top = options[0]
    for rank, option in enumerate(options, start=1):
        option["rank"] = rank
        option["ev_gap_to_top"] = round(top["mean_value"] - option["mean_value"], 4)
    top["confidence"] = "decided" if len(options) > 1 and options[1].get("confidence") == "decided" else "tossup"


def _confidence_for_option(
    option: dict[str, Any],
    top_payload: Any,
) -> str:
    upper = option.get("paired_ev_ci_upper_to_top")
    if option.get("payload") == top_payload:
        return "tossup"
    if upper is not None and upper < 0:
        return "decided"
    return "tossup"


def _format_ranked(estimates, analysis: MoveAnalysis, session: GameSession) -> dict[str, Any]:
    options = []
    top_payload = estimates[0].action.payload if estimates else None
    for estimate in estimates:
        options.append(
            {
                "rank": 0,
                "action_index": estimate.action_index,
                "action_type": estimate.action.action_type,
                "payload": estimate.action.payload,
                "mean_value": round(estimate.mean_value, 4),
                "mean_value_stddev": round(estimate.stddev, 4),
                "paired_ev_gap_to_top": estimate.paired_ev_gap_to_top,
                "paired_ev_ci_lower_to_top": estimate.paired_ev_ci_lower_to_top,
                "paired_ev_ci_upper_to_top": estimate.paired_ev_ci_upper_to_top,
                "root_foul_probability": estimate.root_foul_probability,
                "fantasyland_probability": estimate.fantasyland_probability,
                "mean_root_royalties": estimate.mean_root_royalties,
                "sample_count": estimate.sample_count,
                "selection_reasons": list(estimate.selection_reasons),
                "confidence": _confidence_for_option(
                    {"payload": estimate.action.payload, "paired_ev_ci_upper_to_top": estimate.paired_ev_ci_upper_to_top},
                    top_payload,
                ),
            }
        )
    _finalize_options(options)
    best = options[0] if options else None
    explanation = _best_move_explanation(best)
    return {
        "phase": analysis.phase.value,
        "state_version": session.state_version,
        "coach_version": session.state_version,
        "hand_number": session.state.hand_number,
        "board": _board_snapshot(session),
        "rollouts_per_action": analysis.rollouts_per_action,
        "candidate_count": analysis.candidate_count,
        "total_legal_actions": analysis.total_legal_actions,
        "options": options,
        "best": best,
        "explanation": explanation,
    }


def _board_snapshot(session: GameSession) -> dict[str, list[str]]:
    from ofc.state import effective_board

    hero = get_player(session.state, HERO)
    board = effective_board(hero, reveal_concealed=True)
    return {
        "top": [format_card(card) for card in board.top],
        "middle": [format_card(card) for card in board.middle],
        "bottom": [format_card(card) for card in board.bottom],
    }


def _best_move_explanation(best: dict[str, Any] | None) -> str:
    if best is None:
        return "Нет доступных действий."
    parts = [f"Лучший ход: {_describe_action(best['payload'], best['action_type'])}"]
    parts.append(f"EV {best['mean_value']:+.2f} очков")
    if best.get("root_foul_probability") is not None:
        parts.append(f"риск фола {best['root_foul_probability']:.1%}")
    if best.get("fantasyland_probability") is not None:
        parts.append(f"Fantasyland {best['fantasyland_probability']:.1%}")
    if best.get("mean_root_royalties") is not None:
        parts.append(f"роялти {best['mean_root_royalties']:+.2f}")
    return " · ".join(parts)


def _describe_action(payload: dict[str, Any], action_type: str) -> str:
    placements = " · ".join(
        f"{item['row'].upper()}: {item['card']}" for item in payload.get("placements", [])
    )
    discard = payload.get("discard")
    suffix = f" · сброс {discard}" if discard else ""
    label = "старт" if action_type == "place_initial_five" else "ход"
    return f"{label}: {placements}{suffix}"


def record_review(
    session: GameSession,
    action: GameAction,
    coach_version: int | None = None,
) -> dict[str, Any] | None:
    """Record a decision review from the server-held coach snapshot.

    The browser never supplies evaluations: it only sends the coach version
    handle. Reviews require the snapshot to match the current state version,
    so an outdated analysis is never compared against a different position.
    """

    version = session.state_version if coach_version is None else coach_version
    coach = session.coach_snapshots.get(version)
    if coach is None or coach.get("state_version") != session.state_version:
        return None
    chosen_payload = _action_payload(action)
    chosen = None
    for option in coach.get("options", []):
        if option.get("payload") == chosen_payload:
            chosen = option
            break
    if chosen is None:
        return None
    best = coach.get("best") or {}
    best_ev = float(best.get("mean_value", 0.0))
    chosen_ev = float(chosen.get("mean_value", 0.0))
    review = {
        "hand_number": session.state.hand_number,
        "phase": session.state.phase.value,
        "board": coach.get("board"),
        "chosen_action": _describe_action(chosen["payload"], chosen["action_type"]),
        "best_action": _describe_action(best.get("payload", {}), best.get("action_type", "")),
        "chosen_ev": chosen_ev,
        "best_ev": best_ev,
        "ev_lost": max(0.0, best_ev - chosen_ev),
        "was_best": chosen.get("payload") == best.get("payload"),
        "best_reasons": list(best.get("selection_reasons", [])),
        "explanation": coach.get("explanation"),
    }
    session.decision_reviews.append(review)
    return review


def _action_payload(action: GameAction) -> dict[str, Any]:
    from ofc_analysis.action_codec import encode_action

    return encode_action(0, action).payload


def match_summary(session: GameSession) -> dict[str, Any]:
    """Aggregate match statistics, hand history, and decision quality."""

    history = session.hand_history
    hands = len(history)
    hero_total = sum(hand["hero_points"] for hand in history)
    reviews = session.decision_reviews
    ev_lost_total = sum(review["ev_lost"] for review in reviews)
    worst = sorted(reviews, key=lambda review: -review["ev_lost"])[:3]
    return {
        "session_id": session.session_id,
        "difficulty": session.difficulty,
        "hands_played": hands,
        "current_hand_number": session.state.hand_number,
        "state_version": session.state_version,
        "hero_total_points": hero_total,
        "opponent_total_points": -hero_total,
        "hero_mean_points": hero_total / hands if hands else 0.0,
        "hero_foul_count": sum(1 for hand in history if hand["hero_fouled"]),
        "hero_fantasyland_count": sum(1 for hand in history if hand["hero_fantasyland"]),
        "opponent_foul_count": sum(1 for hand in history if hand["opponent_fouled"]),
        "hand_history": history,
        "decisions_reviewed": len(reviews),
        "best_decision_rate": (
            sum(1 for review in reviews if review["was_best"]) / len(reviews) if reviews else None
        ),
        "total_ev_lost": round(ev_lost_total, 4),
        "worst_decisions": worst,
        "recent_reviews": reviews[-20:],
    }


__all__ = [
    "DIFFICULTIES",
    "GameSession",
    "apply_hero_action",
    "bot_action",
    "coach_analysis",
    "match_summary",
    "record_review",
    "start_game",
]
