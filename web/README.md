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
- `POST /api/recommend` — body: `{"session_id":"…","rollouts_per_action":2}`; returns ranked legal actions and Monte Carlo estimates.
- `POST /api/action` — body: `{"session_id":"…","action":{"action_type":"place_initial_five","payload":{"player_id":"player_0","placements":[{"row":"top","card":"As"},{"row":"top","card":"Kh"},{"row":"middle","card":"Qd"},{"row":"middle","card":"Jc"},{"row":"bottom","card":"Ts"}]}}}`; validates and applies a hero action.

The opponent currently takes a random legal action after the hero. This is intentionally a baseline opponent model, not a claim of optimal play. Sessions are held in memory and are cleared when the server stops. The API does not expose the opponent's hidden cards or discards.
