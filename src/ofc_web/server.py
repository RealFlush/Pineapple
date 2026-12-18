"""Small local HTTP API for the Pineapple OFC browser trainer.

The server deliberately reuses the repository engine and information-set solver.
Sessions are in-memory for this first local prototype; restart the server to clear them.
"""
from __future__ import annotations

import json
import random
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ofc.actions import GameAction
from ofc.cards import Card, format_card, full_deck, parse_card
from ofc.engine import new_hand, showdown
from ofc.state import GameState, HandPhase, PlayerId, get_player
from ofc.transitions import apply_action, legal_actions, validate_action
from ofc_analysis.action_codec import decode_action
from ofc_analysis.observation import project_observation
from ofc_analysis.play import set_current_private_draw
from ofc_solver.empirical_opponent import append_decision
from ofc_solver.monte_carlo import rank_actions_from_observation
from ofc_web.game import (
    DIFFICULTIES,
    GameSession,
    apply_hero_action,
    coach_analysis,
    match_summary,
    record_review,
    start_game,
)
from ofc_web.persistence import MatchStore
from ofc_multiway.table_analysis import analyze_player_decision, score_completed_table
from ofc_multiway.training import new_challenge, submit_challenge

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"
SESSIONS: dict[str, GameState] = {}
GAME_SESSIONS: dict[str, GameSession] = {}
MATCH_STORE: MatchStore | None = None
LOCK = threading.RLock()
HERO = PlayerId.PLAYER_0
OPPONENT = PlayerId.PLAYER_1
DECISION_LOG_PATH: Path | None = None


def _cards(cards: tuple[Card, ...]) -> list[str]:
    return [format_card(card) for card in cards]


def _board(board) -> dict[str, list[str]]:
    return {
        "top": _cards(board.top),
        "middle": _cards(board.middle),
        "bottom": _cards(board.bottom),
    }


def _state_view(state: GameState, session_id: str) -> dict[str, Any]:
    hero = get_player(state, HERO)
    opponent = get_player(state, OPPONENT)
    draw_count = len(hero.current_private_draw) if state.acting_player == HERO else 0
    return {
        "session_id": session_id,
        "phase": state.phase.value,
        "acting_player": state.acting_player.value,
        "hero_board": _board(hero.board),
        "opponent_board": _board(opponent.board),
        "draw": _cards(hero.current_private_draw) if state.acting_player == HERO else [],
        "hero_discards": _cards(hero.hidden_discards),
        "opponent_discard_count": len(opponent.hidden_discards),
        "hero_draw_count": draw_count,
        "complete": state.phase in {HandPhase.SHOWDOWN, HandPhase.TERMINAL},
    }


def _game_state_view(session: GameSession) -> dict[str, Any]:
    state = session.state
    hero = get_player(state, HERO)
    opponent = get_player(state, OPPONENT)
    history = session.hand_history
    hero_total = sum(hand["hero_points"] for hand in history)
    is_hero_turn = state.acting_player == HERO
    draw_count = len(hero.current_private_draw) if is_hero_turn else 0
    if state.phase == HandPhase.FANTASYLAND_SET:
        expected_placements = state.config.fantasyland_placements
        expected_discards = state.config.fantasyland_discards
    elif state.phase == HandPhase.INITIAL_DEAL:
        expected_placements = state.config.initial_deal_count
        expected_discards = 0
    else:
        expected_placements = state.config.normal_draw_count - 1
        expected_discards = 1
    return {
        "session_id": session.session_id,
        "difficulty": session.difficulty,
        "state_version": session.state_version,
        "coach_version": session.state_version if session.coach_snapshots else None,
        "hand_number": state.hand_number,
        "phase": state.phase.value,
        "acting_player": state.acting_player.value,
        "hero_board": _board(hero.board),
        "opponent_board": _board(opponent.board),
        "draw": _cards(hero.current_private_draw) if is_hero_turn else [],
        "hero_discards": _cards(hero.hidden_discards),
        "opponent_discard_count": len(opponent.hidden_discards),
        "hero_draw_count": draw_count,
        "expected_placements": expected_placements,
        "expected_discards": expected_discards,
        "hero_fantasyland_active": hero.fantasyland_active,
        "opponent_fantasyland_active": opponent.fantasyland_active,
        "hands_played": len(history),
        "hero_total_points": hero_total,
        "opponent_total_points": -hero_total,
        "last_hand": history[-1] if history else None,
        "button": state.button.value if hasattr(state, "button") else None,
    }


def _game_session(body: dict[str, Any]) -> GameSession:
    session_id = body.get("session_id")
    if not isinstance(session_id, str):
        raise ValueError("session_id is required")
    with LOCK:
        session = GAME_SESSIONS.get(session_id)
    if session is None:
        raise ValueError("Game session not found; start a new match")
    return session


def _parse_cards(value: Any, expected: int) -> tuple[Card, ...]:
    if not isinstance(value, list) or len(value) != expected:
        raise ValueError(f"Expected a JSON array containing exactly {expected} card tokens")
    cards = tuple(parse_card(str(token)) for token in value)
    if len(set(cards)) != len(cards):
        raise ValueError("Cards in one draw must be unique")
    return cards


def _hero_expected_draw(state: GameState) -> int:
    if state.phase == HandPhase.INITIAL_DEAL:
        return state.config.initial_deal_count
    if state.phase == HandPhase.DRAW:
        return state.config.normal_draw_count
    raise ValueError(f"Hero cannot enter a draw during {state.phase.value}")


def _simulate_opponent_until_hero(state: GameState, seed: int | None = None) -> GameState:
    """Play opponent turns with legal random actions until hero acts again."""
    rng = random.Random(seed)
    guard = 0
    while state.acting_player == OPPONENT and state.phase not in {HandPhase.SHOWDOWN, HandPhase.TERMINAL}:
        guard += 1
        if guard > 3:
            raise RuntimeError("Opponent turn loop exceeded safety limit")
        actions = tuple(legal_actions(state))
        if not actions:
            raise RuntimeError(f"No legal opponent actions during {state.phase.value}")
        action = rng.choice(actions)
        state = apply_action(state, action)
    return state


def _recommend(state: GameState, rollouts: int, seed: int | None) -> dict[str, Any]:
    if state.acting_player != HERO:
        raise ValueError("Recommendations are only available on the hero's turn")
    if state.phase not in {HandPhase.INITIAL_DEAL, HandPhase.DRAW}:
        raise ValueError(f"Solver does not support phase {state.phase.value}")
    analysis = rank_actions_from_observation(
        project_observation(state, HERO),
        rollouts_per_action=rollouts,
        rng_seed=seed,
        solver_mode="manual",
    )
    result = []
    for estimate in analysis.ranked_actions[:10]:
        encoded = estimate.action
        result.append({
            "action_index": estimate.action_index,
            "action_type": encoded.action_type,
            "payload": encoded.payload,
            "mean_value": round(estimate.mean_value, 4),
            "stddev": round(estimate.stddev, 4),
            "sample_count": estimate.sample_count,
            "root_risk_score": round(estimate.root_risk_score, 4),
            "pattern_score": round(estimate.pattern_score, 4),
            "selection_reasons": list(estimate.selection_reasons),
        })
    return {
        "phase": analysis.phase.value,
        "rollouts_per_action": analysis.rollouts_per_action,
        "candidate_count": analysis.candidate_count,
        "total_legal_actions": analysis.total_legal_actions,
        "ranked_actions": result,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "PineappleTrainer/0.1"

    def _send(self, status: int, payload: Any, content_type: str = "application/json; charset=utf-8") -> None:
        raw = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 1_000_000:
            raise ValueError("Request body is too large")
        data = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object")
        return data

    def do_OPTIONS(self) -> None:
        self._send(204, b"")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            try:
                self._send(200, (WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            except OSError:
                self._send(404, {"error": "web/index.html not found"})
            return
        if path in {"/table-analysis", "/table-analysis.html"}:
            try:
                self._send(200, (WEB_DIR / "table-analysis.html").read_bytes(), "text/html; charset=utf-8")
            except OSError:
                self._send(404, {"error": "web/table-analysis.html not found"})
            return
        if path in {"/training", "/training.html"}:
            try:
                self._send(200, (WEB_DIR / "training.html").read_bytes(), "text/html; charset=utf-8")
            except OSError:
                self._send(404, {"error": "web/training.html not found"})
            return
        if path == "/api/health":
            self._send(200, {"ok": True, "service": "pineapple-ofc", "sessions": len(SESSIONS)})
            return
        if path == "/api/game/state":
            query = dict(pair.split("=", 1) for pair in urlparse(self.path).query.split("&") if "=" in pair)
            session = _game_session({"session_id": query.get("session_id")})
            with session.lock:
                self._send(200, {"state": _game_state_view(session)})
            return
        self._send(404, {"error": "Not found"})

    def do_POST(self) -> None:
        try:
            body = self._body()
            path = urlparse(self.path).path
            if path == "/api/start":
                self._start(body)
            elif path == "/api/recommend":
                self._recommend_route(body)
            elif path == "/api/action":
                self._action(body)
            elif path == "/api/game/start":
                self._game_start(body)
            elif path == "/api/game/state":
                self._game_state_route(body)
            elif path == "/api/game/action":
                self._game_action(body)
            elif path == "/api/game/coach":
                self._game_coach(body)
            elif path == "/api/game/summary":
                self._game_summary(body)
            elif path == "/api/game/archive":
                self._game_archive(body)
            elif path == "/api/table/analyze":
                self._table_analyze(body)
            elif path == "/api/table/score":
                self._table_score(body)
            elif path == "/api/training/new":
                self._training_new(body)
            elif path == "/api/training/submit":
                self._training_submit(body)
            else:
                self._send(404, {"error": "Not found"})
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            self._send(400, {"error": str(exc)})
        except Exception as exc:  # Keep the local API alive and return actionable errors.
            self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    def _start(self, body: dict[str, Any]) -> None:
        hero_cards = _parse_cards(body.get("hero_cards"), 5)
        seed = body.get("seed")
        state = new_hand(
            button=OPPONENT,
            seed=seed,
            preset_order=[format_card(card) for card in full_deck()],
        )
        state = set_current_private_draw(state, HERO, hero_cards, hero_player=HERO)
        session_id = uuid.uuid4().hex
        with LOCK:
            SESSIONS[session_id] = state
        self._send(201, {"state": _state_view(state, session_id)})

    def _session(self, body: dict[str, Any]) -> tuple[str, GameState]:
        session_id = body.get("session_id")
        if not isinstance(session_id, str):
            raise ValueError("session_id is required")
        with LOCK:
            state = SESSIONS.get(session_id)
        if state is None:
            raise ValueError("Session not found; start a new hand")
        return session_id, state

    def _recommend_route(self, body: dict[str, Any]) -> None:
        session_id, state = self._session(body)
        if "hero_cards" in body:
            state = set_current_private_draw(
                state, HERO, _parse_cards(body["hero_cards"], _hero_expected_draw(state)), hero_player=HERO
            )
            with LOCK:
                SESSIONS[session_id] = state
        rollouts = int(body.get("rollouts_per_action", 2))
        if not 1 <= rollouts <= 50:
            raise ValueError("rollouts_per_action must be between 1 and 50")
        seed = body.get("seed")
        seed = int(seed) if seed is not None else None
        result = _recommend(state, rollouts, seed)
        result["state"] = _state_view(state, session_id)
        self._send(200, result)

    def _action(self, body: dict[str, Any]) -> None:
        session_id, state = self._session(body)
        if state.acting_player != HERO:
            raise ValueError("It is not the hero's turn")
        if "hero_cards" in body:
            state = set_current_private_draw(
                state, HERO, _parse_cards(body["hero_cards"], _hero_expected_draw(state)), hero_player=HERO
            )
        action_value = body.get("action")
        if not isinstance(action_value, dict):
            raise ValueError("action object is required")
        action: GameAction = decode_action(action_value)
        validate_action(state, action)
        decision_recorded = False
        if DECISION_LOG_PATH is not None:
            # This route accepts only hero decisions; opponent private cards and
            # simulated opponent actions are deliberately never exported.
            append_decision(DECISION_LOG_PATH, state, action, session_id=session_id)
            decision_recorded = True
        state = apply_action(state, action)
        state = _simulate_opponent_until_hero(state, seed=body.get("seed"))
        if state.phase == HandPhase.SHOWDOWN:
            state, result = showdown(state)
            score = {
                "hero": result.left.total_points,
                "opponent": result.right.total_points,
                "hero_fouled": result.left.fouled,
                "opponent_fouled": result.right.fouled,
                "hero_royalties": result.left.royalties,
                "opponent_royalties": result.right.royalties,
            }
        else:
            score = None
        with LOCK:
            SESSIONS[session_id] = state
        self._send(200, {
            "state": _state_view(state, session_id),
            "showdown_score": score,
            "decision_recorded": decision_recorded,
        })

    def _game_start(self, body: dict[str, Any]) -> None:
        difficulty = body.get("difficulty", "medium")
        if not isinstance(difficulty, str):
            raise ValueError("difficulty must be a string")
        seed = body.get("seed")
        session = start_game(difficulty, seed=seed)
        with LOCK:
            GAME_SESSIONS[session.session_id] = session
        self._send(201, {
            "session_id": session.session_id,
            "difficulty": session.difficulty,
            "state": _game_state_view(session),
            "difficulties": {
                name: {
                    "label": config.label,
                    "description": config.description,
                }
                for name, config in DIFFICULTIES.items()
            },
        })

    def _game_state_route(self, body: dict[str, Any]) -> None:
        session = _game_session(body)
        with session.lock:
            self._send(200, {"state": _game_state_view(session)})

    def _game_action(self, body: dict[str, Any]) -> None:
        session = _game_session(body)
        action_value = body.get("action")
        if not isinstance(action_value, dict):
            raise ValueError("action object is required")
        coach_version = body.get("coach_version")
        if coach_version is not None and not isinstance(coach_version, int):
            raise ValueError("coach_version must be an integer when provided")
        expected_version = body.get("expected_version")
        if expected_version is not None and not isinstance(expected_version, int):
            raise ValueError("expected_version must be an integer when provided")
        action = decode_action(action_value)
        with session.lock:
            # The whole apply-and-simulate sequence is serialized per session:
            # a concurrent duplicate submit is rejected by the version check
            # instead of mutating the match twice.
            review = record_review(session, action, coach_version)
            apply_hero_action(session, action, expected_version=expected_version)
            if MATCH_STORE is not None and session.hand_history:
                with LOCK:
                    MATCH_STORE.record_match(match_summary(session), seed=session.seed)
            with LOCK:
                GAME_SESSIONS[session.session_id] = session
            response = {
                "state": _game_state_view(session),
                "review": review,
            }
        self._send(200, response)

    def _game_coach(self, body: dict[str, Any]) -> None:
        session = _game_session(body)
        with session.lock:
            analysis = coach_analysis(session)
        self._send(200, analysis)

    def _game_summary(self, body: dict[str, Any]) -> None:
        session = _game_session(body)
        with session.lock:
            self._send(200, match_summary(session))

    def _table_score(self, body: dict[str, Any]) -> None:
        boards = body.get("boards")
        if not isinstance(boards, list):
            raise ValueError("boards must be an array of completed player boards")
        self._send(200, score_completed_table(boards))

    def _table_analyze(self, body: dict[str, Any]) -> None:
        player_count = body.get("player_count")
        phase = body.get("phase")
        cards = body.get("cards")
        board = body.get("board")
        opponents = body.get("opponents")
        actual = body.get("actual")
        if not isinstance(player_count, int) or isinstance(player_count, bool):
            raise ValueError("player_count must be 2 or 3")
        if not isinstance(phase, str):
            raise ValueError("phase must be initial or draw")
        if not isinstance(cards, list):
            raise ValueError("cards must be an array of dealt card tokens")
        if not isinstance(opponents, list):
            raise ValueError("opponents must be an array of public boards")
        if actual is not None and not isinstance(actual, dict):
            raise ValueError("actual must be an object when supplied")
        n_sims = body.get("n_sims", 100)
        seed = body.get("seed", 1)
        fantasyland_value_points = body.get("fantasyland_value_points")
        dead_cards = body.get("dead_cards", [])
        if not isinstance(dead_cards, list):
            raise ValueError("dead_cards must be an array of previously discarded card tokens")
        result = analyze_player_decision(
            player_count=player_count,
            phase=phase,
            cards=cards,
            board=board,
            opponents=opponents,
            actual=actual,
            n_sims=n_sims,
            seed=seed,
            fantasyland_value_points=fantasyland_value_points,
            dead_cards=dead_cards,
        )
        self._send(200, result)

    def _training_new(self, body: dict[str, Any]) -> None:
        attempts = body.get("search_attempts", 3)
        preview_samples = body.get("preview_samples", 8)
        if not isinstance(attempts, int) or isinstance(attempts, bool):
            raise ValueError("search_attempts must be an integer")
        if not isinstance(preview_samples, int) or isinstance(preview_samples, bool):
            raise ValueError("preview_samples must be an integer")
        self._send(201, new_challenge(search_attempts=attempts, preview_samples=preview_samples))

    def _training_submit(self, body: dict[str, Any]) -> None:
        challenge_id = body.get("challenge_id")
        placements = body.get("placements")
        samples = body.get("samples", 100)
        if not isinstance(challenge_id, str):
            raise ValueError("challenge_id is required")
        self._send(200, submit_challenge(challenge_id, placements, samples=samples))

    def _game_archive(self, body: dict[str, Any]) -> None:
        if MATCH_STORE is None:
            self._send(200, {
                "enabled": False,
                "note": "Start the server with --db PATH to persist matches.",
            })
            return
        limit = body.get("limit", 20)
        if not isinstance(limit, int) or not 1 <= limit <= 200:
            raise ValueError("limit must be an integer between 1 and 200")
        with LOCK:
            matches = MATCH_STORE.list_matches(limit=limit)
            stats = MATCH_STORE.stats_by_difficulty()
        self._send(200, {
            "enabled": True,
            "matches": matches,
            "stats": [
                {
                    "difficulty": stat.difficulty,
                    "matches": stat.matches,
                    "hands_played": stat.hands_played,
                    "hero_mean_points": round(stat.hero_mean_points, 4),
                    "foul_rate": round(stat.foul_rate, 4),
                    "fantasyland_rate": round(stat.fantasyland_rate, 4),
                    "best_decision_rate": (
                        round(stat.best_decision_rate, 4) if stat.best_decision_rate is not None else None
                    ),
                    "mean_ev_lost_per_review": (
                        round(stat.mean_ev_lost_per_review, 4) if stat.mean_ev_lost_per_review is not None else None
                    ),
                }
                for stat in stats
            ],
        })


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the local Pineapple OFC browser trainer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--decision-log",
        type=Path,
        default=None,
        help="Append player-visible hero decisions to this JSONL file (disabled by default)",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Persist match results and statistics to this SQLite database (disabled by default)",
    )
    args = parser.parse_args()
    global DECISION_LOG_PATH, MATCH_STORE
    DECISION_LOG_PATH = args.decision_log
    if args.db is not None:
        MATCH_STORE = MatchStore(args.db)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Pineapple OFC trainer: http://{args.host}:{args.port}")
    print("Sessions are stored in memory and will be cleared when the server stops.")
    if DECISION_LOG_PATH is not None:
        print(f"Hero decision dataset: {DECISION_LOG_PATH.resolve()}")
    if MATCH_STORE is not None:
        print(f"Match archive: {args.db.resolve()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if MATCH_STORE is not None:
            MATCH_STORE.close()


if __name__ == "__main__":
    main()
