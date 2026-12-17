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

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"
SESSIONS: dict[str, GameState] = {}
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
        if path == "/api/health":
            self._send(200, {"ok": True, "service": "pineapple-ofc", "sessions": len(SESSIONS)})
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
    args = parser.parse_args()
    global DECISION_LOG_PATH
    DECISION_LOG_PATH = args.decision_log
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Pineapple OFC trainer: http://{args.host}:{args.port}")
    print("Sessions are stored in memory and will be cleared when the server stops.")
    if DECISION_LOG_PATH is not None:
        print(f"Hero decision dataset: {DECISION_LOG_PATH.resolve()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
