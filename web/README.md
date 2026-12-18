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

## Sequential manual table review (heads-up / 3-max)

Open `http://127.0.0.1:8765/table-analysis` or use the link in the main game header.
This is a turn-by-turn review of a real 2- or 3-player Pineapple OFC hand:

- Choose the number of seats, your seat, and the first player.
- Round 1: enter five dealt cards and the actual five-card placement for each player in turn.
- Rounds 2–5: enter three dealt cards for each player in turn, the two actual placements, and the discarded card.
- Only when it is your turn does the page offer solver recommendations. Opponent turns are manual entry only.
- Each confirmed action updates that player's board and the turn history. Placed cards and all previously discarded cards are removed from future simulated deals; the same card cannot be entered twice in the hand.
- Each actual decision is compared with the best sampled option from that player's perspective. The final report groups per-decision EV gaps, shows each board and hand decision, and calculates the exact final pairwise score for the entered 2- or 3-player boards, including fouls, royalties, and Fantasyland qualification.

The UI calls `POST /api/table/analyze` twice per decision type: without `actual` to obtain recommendations on the hero's turn, and with `actual` to score the move that was entered. At the end it calls `POST /api/table/score` with all completed boards to calculate pairwise showdown points, foul status, royalties, and next-hand Fantasyland qualification. Required fields are `player_count` (2 or 3), `phase` (`initial` or `draw`), `cards`, `board` (actor's board before the action), and `opponents` (one or two public boards). Optional `dead_cards` contains all previously discarded cards known from the manual hand log. For scoring an actual action, also supply `actual.placements` and, on draw turns, `actual.discard`. Optional fields: `n_sims` (1–5000, default 100), integer `seed`, and `fantasyland_value_points` (non-negative override; omitted means a cached 32-sample engine estimate).

Each option reports the acting player's Fantasyland qualification chance and foul probability, average opponent qualification/foul probabilities, the net Fantasyland EV adjustment, and EV with/without that adjustment. A qualifying non-foul board earns the continuation value; a qualifying opponent board subtracts the corresponding value from the analyzed player's multiway EV.

### Model limitations

Fantasyland is now included as a continuation-value adjustment. Its point value is estimated by the existing heads-up game engine over 32 simulated Fantasyland hands, then applied pairwise against each opponent in the multiway score. This is a practical approximation, not an exact 3-player Fantasyland simulator; it does not model a full multi-hand chain of retained Fantasyland. Future opponent draws still use a random legal-placement baseline, while public boards entered at each turn are treated as known. EV is a comparative estimate, not a solved multiway strategy or a guaranteed result. Each player's EV loss is measured from that player's perspective and is not automatically equal to the exact points transferred to you. The final score is the sum of the engine's exact heads-up scoring result against each opponent; this matches the repository's pairwise multiway EV convention.
 
## Difficult starting-hand training

Open `http://127.0.0.1:8765/training` or use the new link in the main game header.
The trainer searches several random five-card deals and selects one where the
best distinct row layouts have a close estimated EV. It then lets the learner
place all five cards into TOP / MIDDLE / BOTTOM and returns a larger-budget
Monte Carlo comparison with the best layout.

- `POST /api/training/new` — returns a challenge ID and five cards. Optional
  `search_attempts` (1–8, default 3) controls how many candidate deals are
  compared; `preview_samples` (2–30, default 8) controls the quick selection pass.
- `POST /api/training/submit` — body:
  `{"challenge_id":"…","placements":[{"card":"As","row":"top"}, ...],"samples":100}`.
  All five cards must be placed exactly once; TOP holds at most three cards.
  The response reports the submitted layout's EV, the best layout, EV lost,
  rank among distinct layouts, Fantasyland probability, and foul probability.
- Equivalent card orders inside one row are collapsed, so cosmetic permutations
  do not inflate the ranking or make an easy hand look difficult.
- Progress counters are stored in browser local storage on that device. The
  challenge cache itself is in server memory and is cleared when the server restarts.

Difficulty is based on the small EV gap between the top two distinct layouts
from a quick preview search. Final feedback re-evaluates the submitted hand with
100 simulations by default. This is a training heuristic, not a proof that the
selected hand is objectively difficult against every opponent population.
The underlying rollout model is approximate and its EV has Monte Carlo error.

## Legacy manual trainer API

The legacy single-hand trainer endpoints are unchanged and still use a random
legal-action opponent; only these endpoints (not the match mode) are affected:

- `GET /api/health` — server status.
- `POST /api/start` — body: `{"hero_cards":["As","Kh","Qd","Jc","Ts"]}`; starts a hand with the hero acting first.
- `POST /api/recommend` — body: `{"session_id":"…","hero_cards":["As","Kh","Qd"],"rollouts_per_action":1}` on draw turns; returns ranked legal actions and Monte Carlo estimates.
- `POST /api/action` — submits an encoded legal action with the cards you actually saw; the random opponent plays after the hero.
