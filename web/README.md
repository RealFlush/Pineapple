# Local web trainer API

The browser app is served by a small Python standard-library HTTP server.
It reuses the existing `ofc` engine, observation projection, action codec, and Monte Carlo solver.

## Run on Windows 11

From the repository root, with Python 3.12+:

```powershell
python -m pip install -e .
python -m ofc_web.server
```

Open http://127.0.0.1:8765.

## Match mode: play against the AI

The default page is a full heads-up match against a solver-driven bot:

- Automatic dealing for every hand; the match continues hand after hand with running score.
- Four difficulty levels (`easy`, `medium`, `hard`, `pro`) that bound the bot's
  rollout, beam-search, and opponent-model budget (see `src/ofc_web/game.py`).
- Automatic foul checking, royalties, Fantasyland entry and continuation.
- A coach panel: EV per candidate action, foul probability, Fantasyland
  probability, mean royalties, plus a one-click "play best move".
- Post-hand review: every coach-reviewed decision records EV lost versus the
  best option, and the sidebar shows foul/FL counts, best-decision rate, and
  the worst decisions of the match.

### Match API

- `POST /api/game/start` — body: `{"difficulty":"medium","seed":"optional"}`; starts a match and returns the opening state plus difficulty descriptions.
- `POST /api/game/state` or `GET /api/game/state?session_id=…` — current boards, hero draw, hand number, running score.
- `POST /api/game/coach` — ranks the hero's legal actions with Monte Carlo EV (with common random numbers), foul/FL probabilities, and an explanation. In Fantasyland it returns the best 13+1 layouts from the form policy.
- `POST /api/game/action` — body: `{"session_id":"…","action":{"action_type":"place_draw","payload":{…}},"coach":{…}}`; applies the hero action, lets the bot play until the hero acts again, scores finished hands automatically, and (when the coach snapshot is passed back) records a decision review.
- `POST /api/game/summary` — match statistics, hand history, decision quality.

Sessions are held in memory and are cleared when the server stops. The API does
not expose the opponent's hidden cards or discards.

## Legacy manual trainer API

- `GET /api/health` — server status.
- `POST /api/start` — body: `{"hero_cards":["As","Kh","Qd","Jc","Ts"]}`; starts a hand with the hero acting first.
- `POST /api/recommend` — body: `{"session_id":"…","hero_cards":["As","Kh","Qd"],"rollouts_per_action":1}` on draw turns; returns ranked legal actions and Monte Carlo estimates. On the first turn the five cards are already registered by `/api/start`.
- `POST /api/action` — submits an encoded legal action. Include `hero_cards` with the full five-card initial deal or all three cards from the current draw, so the server can replace its placeholder draw with the cards you actually saw. The action placements must use those cards exactly once; draw actions also include the one discarded card.

The opponent in the legacy trainer still takes a random legal action after the
hero; the match mode replaces it with the solver-driven bot. Sessions are held
in memory and are cleared when the server stops. The API does not expose the
opponent's hidden cards or discards.


## Collect hero decision data (optional)

To append each submitted hero decision to a local JSONL dataset, start the
server with an explicit log path:

```powershell
python -m ofc_web.server --decision-log data\hero_decisions.jsonl
```

The file is created automatically. Each row contains the hero's own dealt
cards encoded as placement/discard roles, the public board context, street,
player id, and session id. Session ids let you split complete hands between
training and validation. Collection is disabled unless `--decision-log` is
provided. The trainer records only the human-controlled hero action; it does
not export the simulated opponent's private draw, hidden discard, or action.

The current browser prototype uses a random simulated opponent. Therefore this
log is useful for capturing your own decisions, not a representative sample of
average opponents. To train an average-player model, import player-visible
hand histories from actual opponents or collect consented multi-player sessions.
