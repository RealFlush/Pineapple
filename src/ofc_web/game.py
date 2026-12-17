"""Game sessions: hero versus a solver-driven AI opponent.

Each session is a multi-hand match with automatic dealing, Fantasyland
continuation, per-hand scoring, coach reviews, and running statistics. The AI
opponent replaces the random legal-action baseline of the manual trainer: it
ranks its own legal actions with the repository solver under a difficulty
budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
import uuid
from typing import Any

from ofc.actions import GameAction
from ofc.engine import new_hand, showdown
from ofc.deck import make_deck
from ofc.cards import format_card
from ofc.state import GameState, HandPhase, PlayerId, get_player
from ofc.transitions import advance_after_showdown, apply_action, legal_actions, validate_action
from ofc_analysis.action_codec import decode_action
from ofc_analysis.observation import project_observation
from ofc_solver.early_search import EarlySearchConfig
from ofc_solver.monte_carlo import rank_actions_from_observation
from ofc_solver.rollout_policy import RolloutPolicy
from ofc_solver.tunable_policy import TunableRolloutPolicy


HERO = PlayerId.PLAYER_0
OPPONENT = PlayerId.PLAYER_1

_COACH_ROLLOUTS = 4
_COACH_BEAM = 12
_COACH_TOP = 6


@dataclass(frozen=True)
class DifficultyConfig:
    """Solver budget for one AI difficulty level."""

    name: str
    label: str
    rollouts: int
    beam: int
    opponent_policy: RolloutPolicy | None = None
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
        description="Monte Carlo по лучшим кандидатам.",
    ),
    "hard": DifficultyConfig(
        name="hard",
        label="Сложно",
        rollouts=6,
        beam=10,
        opponent_policy=TunableRolloutPolicy(),
        description="Monte Carlo с моделью оппонента в rollout.",
    ),
    "pro": DifficultyConfig(
        name="pro",
        label="Про",
        rollouts=10,
        beam=14,
        opponent_policy=TunableRolloutPolicy(),
        description="Максимальный бюджет: широкий поиск и модель оппонента.",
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
    _run_until_hero_turn(session, random.Random(f"{resolved_seed}:bot"))
    return session


def bot_action(state: GameState, difficulty: str, *, rng: random.Random) -> GameAction:
    """Choose the AI opponent's action for the current acting state."""

    if state.phase == HandPhase.FANTASYLAND_SET:
        return _GREEDY_POLICY.choose_action(state, rng=rng)
    config = DIFFICULTIES[difficulty]
    if config.rollouts == 0:
        return _GREEDY_POLICY.choose_action(state, rng=rng)
    analysis = rank_actions_from_observation(
        project_observation(state, state.acting_player),
        rollouts_per_action=config.rollouts,
        rng_seed=int.from_bytes(rng.randbytes(8), "big"),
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
    return decode_action(analysis.ranked_actions[0].action)


def apply_hero_action(session: GameSession, action: GameAction) -> None:
    """Apply the hero's validated action, then run the AI and advance the match."""

    if session.state.acting_player != HERO:
        raise ValueError("It is not the hero's turn")
    validate_action(session.state, action)
    session.state = apply_action(session.state, action)
    rng = random.Random(f"{session.seed}:bot")
    _run_until_hero_turn(session, rng)


def _run_until_hero_turn(session: GameSession, rng: random.Random) -> None:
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


def coach_analysis(session: GameSession) -> dict[str, Any]:
    """Rank the hero's legal actions with EV, risk, and an explanation."""

    state = session.state
    if state.acting_player != HERO:
        raise ValueError("Coach analysis is only available on the hero's turn")
    if state.phase not in {HandPhase.INITIAL_DEAL, HandPhase.DRAW, HandPhase.FANTASYLAND_SET}:
        raise ValueError(f"Coach does not support phase {state.phase.value}")
    if state.phase == HandPhase.FANTASYLAND_SET:
        return _fantasyland_coach(state)
    analysis = rank_actions_from_observation(
        project_observation(state, HERO),
        rollouts_per_action=_COACH_ROLLOUTS,
        rng_seed=f"{session.seed}:{state.hand_number}:coach",
        policy=_GREEDY_POLICY,
        opponent_policy=TunableRolloutPolicy(),
        early_search=True,
        early_search_config=EarlySearchConfig(
            beam_size=_COACH_BEAM,
            candidate_extra_rollouts=0,
        ),
        solver_mode="manual",
        recommended_root_risk=False,
        recommended_initial_early_search=False,
        recommended_final_draw_auto=False,
    )
    return _format_ranked(analysis.ranked_actions[:_COACH_TOP], analysis)


def _fantasyland_coach(state: GameState) -> dict[str, Any]:
    """Coach support for Fantasyland setting via bounded candidate scoring."""

    from ofc_solver.heuristic_policy import HeuristicRolloutPolicy

    scored = HeuristicRolloutPolicy().rank_actions(state)[:_COACH_TOP]
    options = []
    for index, item in enumerate(scored, start=1):
        action = item.action
        payload = _action_payload(action)
        options.append(
            {
                "rank": index,
                "action_type": "set_fantasyland_hand",
                "payload": payload,
                "score": round(item.score, 4),
                "reasons": list(item.reasons),
            }
        )
    best = options[0] if options else None
    return {
        "phase": state.phase.value,
        "options": options,
        "best": best,
        "explanation": (
            "Fantasyland: показаны лучшие расклады по эвристике формы; "
            "полный Monte Carlo EV для 14 карт не считается."
        ),
    }


def _format_ranked(estimates, analysis) -> dict[str, Any]:
    options = []
    for rank, estimate in enumerate(estimates, start=1):
        options.append(
            {
                "rank": rank,
                "action_index": estimate.action_index,
                "action_type": estimate.action.action_type,
                "payload": estimate.action.payload,
                "mean_value": round(estimate.mean_value, 4),
                "paired_ev_gap_to_top": estimate.paired_ev_gap_to_top,
                "paired_ev_ci_lower_to_top": estimate.paired_ev_ci_lower_to_top,
                "paired_ev_ci_upper_to_top": estimate.paired_ev_ci_upper_to_top,
                "root_foul_probability": estimate.root_foul_probability,
                "fantasyland_probability": estimate.fantasyland_probability,
                "mean_root_royalties": estimate.mean_root_royalties,
                "sample_count": estimate.sample_count,
                "selection_reasons": list(estimate.selection_reasons),
            }
        )
    best = options[0] if options else None
    explanation = _best_move_explanation(best)
    return {
        "phase": analysis.phase.value,
        "rollouts_per_action": analysis.rollouts_per_action,
        "candidate_count": analysis.candidate_count,
        "total_legal_actions": analysis.total_legal_actions,
        "options": options,
        "best": best,
        "explanation": explanation,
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


def review_action(session: GameSession, action: GameAction, coach: dict[str, Any] | None) -> dict[str, Any] | None:
    """Record a decision review when the hero submitted it together with coach data."""

    if not coach:
        return None
    best = coach.get("best") or {}
    chosen = None
    for option in coach.get("options", []):
        if option.get("payload") == _action_payload(action):
            chosen = option
            break
    if chosen is None:
        return None
    best_ev = float(best.get("mean_value", 0.0))
    chosen_ev = float(chosen.get("mean_value", 0.0))
    review = {
        "hand_number": session.state.hand_number,
        "phase": session.state.phase.value,
        "chosen_action": _describe_action(chosen["payload"], chosen["action_type"]),
        "best_action": _describe_action(best.get("payload", {}), best.get("action_type", "")),
        "chosen_ev": chosen_ev,
        "best_ev": best_ev,
        "ev_lost": max(0.0, best_ev - chosen_ev),
        "was_best": chosen.get("action_index") == best.get("action_index"),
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
    }


__all__ = [
    "DIFFICULTIES",
    "GameSession",
    "apply_hero_action",
    "bot_action",
    "coach_analysis",
    "match_summary",
    "review_action",
    "start_game",
]
