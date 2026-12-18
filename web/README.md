# Local web app API

The browser app is served by a small Python standard-library HTTP server.
It reuses the existing `ofc` engine, observation projection, action codec, and Monte Carlo solver.

## Run on Windows 11

From the repository root, with Python 3.12+:

```powershell
python -m pip install -e .
python -m ofc_web.server
```

Open http://127.0.0.1:8765.

To persist match results and long-run statistics across server restarts, add
an SQLite database path:

```powershell
python -m ofc_web.server --db data\matches.db
```

Live sessions stay in memory; the database stores the archive of match
results and the aggregate statistics shown at `/api/game/archive`.

## Match mode: play against the AI

The default page is a full heads-up match against a solver-driven bot:

- Automatic dealing for every hand; the match continues hand after hand with running score.
- Difficulty levels (`easy`, `medium`, `hard`, `pro`) in `src/ofc_web/game.py`:
  - `easy` — greedy form policy, no simulations.
  - `medium` — Monte Carlo against the `PopulationOpponentPolicy` mixture.
  - `hard` — wider beam search against the same opponent model.
  - `pro` — adaptive budget: a fast pass over all candidates, then a deeper
    re-evaluation of the leading actions, plus the widest Fantasyland analysis.
- Fantasyland is played by `src/ofc_solver/fantasyland_solver.py`: candidate
  13+1 layouts from the form policy are evaluated by simulating the rest of
  the hand against the opponent model with common random numbers, including
  royalties, foul detection, and Fantasyland continuation.
- Automatic foul checking, royalties, Fantasyland entry and continuation.
- A coach panel: EV per candidate action, EV gap to the best option with a
  95% paired confidence interval, standard deviation, sample count, foul and
  Fantasyland probabilities, mean royalties, and a confidence badge. An option
  is marked "уверенно хуже" only when its paired interval separates it from
  the leader; otherwise the interface shows "близко" instead of a false
  ranking.
- Post-hand review: every coach-reviewed decision records EV lost versus the
  best option, a board snapshot, the reasoning of the best option, and the
  worst decisions of the match.

### Correctness model

- Bot randomness is derived from `seed:bot:<counter>`: a full match is
  reproducible from the original seed, and successive bot decisions never
  reuse the same random stream.
- Coach snapshots are computed and stored server-side, keyed by the session's
  `state_version`. The browser only sends back the `coach_version` handle; EV
  lost is computed on the server, so client-supplied evaluations cannot bias
  statistics.
- Each session has its own lock and a monotonic `state_version`. The whole
  apply-and-simulate sequence is serialized per session, and an action
  carrying an outdated `expected_version` is rejected with `Stale game state`
  instead of being applied twice.

### Match API

- `POST /api/game/start` — body: `{"difficulty":"medium","seed":"optional"}`; starts a match and returns the opening state plus difficulty descriptions.
- `POST /api/game/state` or `GET /api/game/state?session_id=…` — current boards, hero draw, hand number, running score, `state_version`.
- `POST /api/game/coach` — ranks the hero's legal actions; the response carries `coach_version` and, in Fantasyland, simulated EV per layout.
- `POST /api/game/action` — body: `{"session_id":"…","action":{"action_type":"place_draw","payload":{…}},"expected_version":N,"coach_version":M}`; applies the hero action under the session lock, lets the bot play until the hero acts again, scores finished hands automatically, and (when the coach version matches the current position) records a server-side decision review.
- `POST /api/game/summary` — match statistics, hand history, decision quality, recent reviews with board snapshots.
- `POST /api/game/archive` — persisted match list and per-difficulty statistics (requires `--db`); reports `{"enabled": false}` otherwise.

Sessions are held in memory and are cleared when the server stops. The API
does not expose the opponent's hidden cards or discards.

## Manual table analysis (heads-up / 3-max)

Open `http://127.0.0.1:8765/table-analysis` or use the link in the main game header.
This is a separate manual-analysis workspace: enter the analyzed player's dealt
cards and actual placement, then enter the other players' public boards. Select
2 players (you + one opponent) or 3 players (you + two opponents).

The same workspace can analyze an opponent's mistake: enter that opponent's
dealt cards as the analyzed hand, record the actual placement/discard, and enter
the other players' boards. The report compares the actual action with the best
sampled action and estimates EV lost from the analyzed player's perspective.
For your own hand, EV is your expected score against the entered opponent boards.

- `POST /api/table/analyze` — stateless analysis request. Required fields:
  `player_count` (2 or 3), `phase` (`initial` or `draw`), `cards`,
  `board` (analyzed player's board before the action), `opponents` (one or
  two public boards), and `actual` (`placements`, plus `discard` on draw turns).
  Optional fields: `n_sims` (1–5000, default 100) and integer `seed`.
- Initial deals require five dealt cards and five actual placements. Draw turns
  require three dealt cards, two placements, and one discard.
- Every displayed EV includes a Monte Carlo standard error and the report shows
  the number of candidates and samples.

### Model limitations

This first manual multiway version does not yet model Fantasyland. Future
opponent draws are sampled using a random legal-placement baseline; the manually
entered current boards are treated as known public information. Therefore EV is
a comparative estimate, not a solved multiway strategy or a guaranteed result.
Opponent mistake EV is measured from that opponent's own perspective; it is not
automatically equal to the exact number of points transferred to you.

## Legacy manual trainer API

The legacy single-hand trainer endpoints are unchanged and still use a random
legal-action opponent; only these endpoints (not the match mode) are affected:

- `GET /api/health` — server status.
- `POST /api/start` — body: `{"hero_cards":["As","Kh","Qd","Jc","Ts"]}`; starts a hand with the hero acting first.
- `POST /api/recommend` — body: `{"session_id":"…","hero_cards":["As","Kh","Qd"],"rollouts_per_action":1}` on draw turns; returns ranked legal actions and Monte Carlo estimates.
- `POST /api/action` — submits an encoded legal action with the cards you actually saw; the random opponent plays after the hero.
