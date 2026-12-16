# Local web trainer API

The browser prototype is served by a small Python standard-library HTTP server.
It reuses the existing `ofc` engine, observation projection, action codec, and Monte Carlo solver.

## Run on Windows 11

From the repository root, with Python 3.12+:

```powershell
python -m pip install -e .
python -m ofc_web.server
```

Open http://127.0.0.1:8765.

## API

- `GET /api/health` — server status.
- `POST /api/start` — body: `{"hero_cards":["As","Kh","Qd","Jc","Ts"]}`; starts a hand with the hero acting first.
- `POST /api/recommend` — body: `{"session_id":"…","hero_cards":["As","Kh","Qd"],"rollouts_per_action":1}` on draw turns; returns ranked legal actions and Monte Carlo estimates. On the first turn the five cards are already registered by `/api/start`.
- `POST /api/action` — submits an encoded legal action. Include `hero_cards` with the full five-card initial deal or all three cards from the current draw, so the server can replace its placeholder draw with the cards you actually saw. The action placements must use those cards exactly once; draw actions also include the one discarded card.

The opponent currently takes a random legal action after the hero. This is intentionally a baseline opponent model, not a claim of optimal play. Sessions are held in memory and are cleared when the server stops. The API does not expose the opponent's hidden cards or discards.
