# NBA Multi-Factor Fantasy AI Co-Manager (Read-Only Advisor + Hovering Side Panel)

## 1. Non-Negotiable Safety & Stability Rules
- **100% STRICTLY READ-ONLY:** This app MUST NEVER modify any user's fantasy team.
  - NEVER send write/POST/PUT/DELETE requests to Sleeper, ESPN, or Yahoo.
  - NEVER auto-add/drop players, auto-set lineups, or submit trades.
  - Yahoo OAuth must request read-only scope (`fspt-r`) only.
- **ZERO-CRASH / FAULT-TOLERANT DESIGN (CRITICAL):**
  - Never let an API timeout, missing player stat, typo in a League ID/username, rate limit, or off-day schedule crash the app with a Python traceback.
  - Wrap every external API call (NBA, Sleeper, ESPN, Yahoo) in structured error handling with timeouts, retry/backoff, safe defaults, and clear plain-English error banners in the UI.
  - Always fall back cleanly to cached data or Demo Mode if a live source is unreachable.

## 2. Owner & Teaching Workflow
- Owner is a high school junior who plays basketball and is learning software engineering by building with Claude Code.
- Keep code modular, clean, and well-commented.
- **Work ONE phase at a time** from `progress.json`. Before creating/editing files for a phase, give a 4–6 bullet plain-English plan and wait for the user to reply `"go"`.
- After a phase finishes and all `pytest` checks pass, explain what was built in **5 simple plain-English bullets** (no heavy jargon) and ask **1 quick check-in question**.

## 3. Core Architecture

### A. Universal League Adapter (`src/adapters/`) — One Active League at a Time
Every platform normalizes seamlessly into one `LeagueContext` dataclass (`src/adapters/base.py`) so the user never has to manually build custom scoring rules:
- **`demo_adapter.py`**: Built-in realistic league with toggleable **Points** and **9-Cat** scoring so everything works offline/instantly.
- **`sleeper_adapter.py`** (Read-Only GET `https://api.sleeper.app/v1`):
  - Takes Sleeper username -> lets user pick their active NBA league -> pulls `scoring_settings`, `roster_positions`, waiver/FAAB rules, all rosters, weekly `matchups`, `transactions`, trending waiver adds, and active player pool (cached locally once/24h in `data/player_cache.json`).
- **`espn_adapter.py`** (Read-Only via `espn_api.basketball.League`):
  - Uses `League(league_id, year=2027, espn_s2=..., swid=...)` (cookies optional for public leagues). Pulls `league.settings` (exact point weights or categories, roster slots, weekly acquisition limits), `league.teams`, `league.box_scores()`, and `league.free_agents(size=150)`.
- **`yahoo_adapter.py`** (Read-Only via `yfpy.YahooFantasySportsQuery`):
  - Uses `.env` credentials (`YAHOO_CONSUMER_KEY`, `YAHOO_CONSUMER_SECRET`) with graceful setup instructions if keys aren't set yet. Pulls `get_league_settings()`, all team rosters, weekly scoreboard, and available waiver/FA pool.
- **What `LeagueContext` MUST capture:**
  1. Exact scoring system (`points` weights OR `h2h_categories` / `roto` categories + lower-is-better flags like `TOV`).
  2. Roster slots (`PG, SG, SF, PF, C, G, F, UTIL, BE, IR`), waiver type (`faab`/`rolling`/`fa`), remaining FAAB or priority, and **weekly acquisitions remaining (`adds_remaining_this_week`)**.
  3. Full league state: `my_team`, `all_teams` (for realistic trade finding), `current_matchup` (live scores/category gaps), and `waiver_pool` (top 150–200 unrostered players).

### B. Multi-Factor NBA Performance & Shot Quality Engine (`src/model/` & `src/factors/`)
Combines an ML Shot Quality model with real-world basketball context factors so we distinguish **lucky streaks** from **real breakouts**:
1. **ML Shot Quality (`xPTS` & `xFG%`)**:
   - Local-only script `src/fetch_training_data.py` (with `time.sleep(0.6)`) pulls historical shot data + `--sample` fast test mode.
   - `src/train.py` trains `XGBoost` / `HistGradientBoostingClassifier` on `xLegacy`, `yLegacy`, `shotDistance`, `actionType` (`2pt`/`3pt`), `subType` (layup, dunk, pull-up, step-back, etc.), `period`, and `clock`.
   - Saves `models/xpts_model.joblib` and logs **Brier Score, Log Loss, and naive baseline comparison** in `models/metrics.json`.
   - Runtime web/API code (`src/live_nba.py`) MUST ONLY call `nba_api.live.nba.endpoints` (`ScoreBoard`, `BoxScore`, `PlayByPlay` via `cdn.nba.com`)—NEVER `stats.nba.com` (cloud IPs get blocked).
   - **Official Video Clips (Zero Video-AI Cost):** Attach direct clickable NBA.com play-clip URLs (`https://www.nba.com/stats/events/?GameEventID={actionNumber}&GameID={gameId}&Season=2026-27&flag=1`) next to flagged hot/cold shots so the user can watch the real footage in 1 click.
2. **Context & Breakout Factors (`src/factors/context_engine.py`)**:
   - **Minutes & Usage Surge:** Compares Last 5 games vs. season average (`minutes_delta`, `usage_proxy_delta`, `fga_delta`) to detect real role expansion.
   - **Teammate Injury Boost:** Checks injured/Out teammates on the same NBA team (especially high-usage starters) to boost expected touches/minutes for active beneficiaries.
   - **Opponent Defense & Pace:** Adjusts projections for upcoming opponents' defensive rating, pace, and points allowed.
   - **Schedule & Fatigue:** Flags back-to-backs (2nd night of B2B fatigue penalty), 3-games-in-4-nights / 4-in-6-nights wear, and rest advantage.
   - **Arena / Stadium & Altitude Factor (`data/nba_arenas.json`):** Static lookup table of all 30 NBA arenas with city, elevation (feet), home-court factor, and time-zone shift. Applies explicit **high-altitude adjustments** for visiting teams playing at **Denver (Ball Arena, ~5,280 ft)** and **Utah (Delta Center, ~4,226 ft)**—especially severe on the 2nd night of a road back-to-back—plus player/team home-vs-road splits.
3. **Universal Player Matcher (`src/player_matcher.py`)**:
   - Strips Unicode accents (`unicodedata.normalize("NFKD")`), punctuation, and suffixes (`Jr`, `Sr`, `II`, `III`, `IV`) + fuzzy fallback so Sleeper, ESPN, Yahoo, and NBA.com player IDs match cleanly without crashes.

### C. Deep Optimization & Priority Advisor (`src/advisor/`)
Instead of shallow one-liners, the optimizer runs a multi-step evaluation across the entire league and outputs a **Ranked Priority Action Plan** (with transparent step-by-step reasoning and exact projected fantasy impact):
1. **`scoring_translator.py`**: Translates every player's ML Shot Quality + Context Factors into exact **Projected Fantasy Points (`xFPTS`)** & **Luck Delta** (Points leagues) or **Category Z-Score Impact** (Category leagues) using the league's actual settings.
2. **`streaming_optimizer.py` (Niche 1-Day & Multi-Day Back-to-Back Pickups):**
   - Reads the remaining NBA schedule for the current fantasy week day-by-day + the user's `adds_remaining_this_week` and daily roster slot openings.
   - Explicitly hunts for **high-leverage niche streamers**:
     - **Back-to-Back / Multi-Day Gems:** Available waiver players playing **2 days in a row (B2B)** or **3 games in 4 days** so 1 single waiver acquisition yields 2–3 extra games.
     - **Low-Volume Day Plugs:** Players playing on light NBA slate days (e.g., Tue/Thu) when the user's bench isn't full, avoiding wasted bench-clogged adds on heavy 12-game nights.
     - **Single-Day Matchup Savers:** Niche 1-day pickups tailored to close category gaps (e.g., a specialist for blocks/steals/3PM on Sunday) or maximizing total points with your last weekly add.
   - Always pairs each pickup with the **safest drop candidate** (protecting required positional eligibility) and suggests FAAB % or priority urgency.
3. **`trade_optimizer.py` (Sell-High / Buy-Low Trade Engine):**
   - Identifies **🔥 Sell-High Heaters** on `my_team` (high positive `Actual PTS - xPTS` without a real minutes/usage jump) and **❄️ Buy-Low Targets** on opponent rosters (high `xPTS` + rising minutes/injury opportunity whose shots haven't dropped yet).
   - Scans `all_teams` for **mutually beneficial 1-for-1 and 2-for-1 deals** based on positional/category needs so proposed trades are realistic, not lopsided spam.
4. **`matchup_optimizer.py` (Start/Sit & Master Priority Queue):**
   - Evaluates active lineup vs. bench (flagging injured starters, active IR opportunities, altitude/B2B downgrades, and matchup-specific category advice).
   - Merges Streaming, Trades, and Start/Sit into one **Top Priorities Feed (`#1 Urgent`, `#2 High Impact`, `#3 Opportunistic`)**.

### D. Public Accuracy Tracker (`src/tracker.py`)
- Logs flagged Heaters, Cold Shooters, and Streamer calls into `data/predictions_log.csv` and grades outcomes against actual subsequent games to display a verified public accuracy record.

## 4. Two User Surfaces (Hovering Side Panel + Mobile Web App)
1. **Chrome Extension Hovering Side Panel (`extension/` — Manifest V3):**
   - Uses Chrome's native `chrome.sidePanel` API (`"permissions": ["sidePanel", "activeTab"]`, `side_panel.default_path: "sidepanel.html"`, `openPanelOnActionClick: true`) so the AI Co-Manager stays persistently docked on the right side of **`fantasy.espn.com`**, **`basketball.fantasysports.yahoo.com`**, and **`sleeper.com`** while the user clicks around their league.
   - Also injects lightweight non-intrusive **🔥 Sell High / ❄️ Buy Low / 🎯 B2B Stream** badges next to visible player names on the page (strictly read-only DOM overlay—never alters fantasy buttons/forms).
   - Displays a clean **"Calculating & Optimizing..."** step indicator while querying our FastAPI backend (`api/server.py`), then renders prioritized recommendations, factor breakdowns (Shot Quality + Minutes + Injury + Opponent + Altitude/Fatigue), and clickable NBA play-clip links.
2. **Mobile & Laptop Companion Web App (`app.py` in Streamlit):**
   - Responsive mobile-first layout (acts like a native phone app via "Add to Home Screen") + full desktop view.
   - 5 tabs: **1. AI Priority Action Plan**, **2. Niche Streamers & Waivers (B2B / 1-Day Optimizer)**, **3. Sell-High / Buy-Low Trade Finder**, **4. Live NBA Shot Charts + Video Clips (Plotly Half-Court)**, **5. AI Accuracy Scoreboard**.
   - Includes **Replay Recent Game** and **Demo League** fallbacks so it works 24/7 even on NBA off-days.

## 5. Repo Structure
```text
AI_MODEL_NBA/
├── CLAUDE.md
├── progress.json
├── requirements.txt
├── .env.example
├── data/
│   ├── nba_arenas.json         # All 30 NBA arenas, elevations (Denver/Utah altitude), time zones
│   ├── sample_shots.csv        # Committed sample so tests & offline demo always pass
│   ├── player_cache.json       # Daily cached player map
│   └── predictions_log.csv     # Verified public accuracy log
├── models/
│   ├── xpts_model.joblib
│   └── metrics.json
├── src/
│   ├── fetch_training_data.py  # Local-only shot fetcher (0.6s sleep + --sample mode)
│   ├── features.py
│   ├── train.py
│   ├── live_nba.py             # ONLY uses nba_api.live.nba.endpoints (cdn.nba.com) + clip URLs
│   ├── player_matcher.py
│   ├── tracker.py
│   ├── factors/
│   │   └── context_engine.py   # Minutes/usage surge, injuries, opponent def/pace, B2B, altitude/stadium
│   ├── adapters/
│   │   ├── base.py             # Unified LeagueContext schema + safe error wrapper
│   │   ├── demo_adapter.py
│   │   ├── sleeper_adapter.py
│   │   ├── espn_adapter.py
│   │   └── yahoo_adapter.py
│   └── advisor/
│       ├── scoring_translator.py
│       ├── streaming_optimizer.py  # B2B / 2-in-2 / low-volume / 1-day niche pickups
│       ├── trade_optimizer.py      # Sell-high / buy-low mutual-need trades
│       └── matchup_optimizer.py    # Start/sit + ranked Priority Action Plan
├── api/
│   └── server.py               # Read-only FastAPI server with CORS + graceful error JSON
├── extension/                  # Manifest V3 Chrome Side Panel Extension
│   ├── manifest.json
│   ├── background.js           # Enables sidePanel on ESPN/Yahoo/Sleeper + action click
│   ├── content.js              # Read-only player badge overlay
│   ├── sidepanel.html
│   └── sidepanel.js
├── app.py                      # Mobile-responsive Streamlit Companion App
└── tests/
    ├── test_features.py
    ├── test_factors.py
    ├── test_matcher.py
    ├── test_adapters.py
    ├── test_advisor.py
    └── test_api.py

## 6. Phase 8 (Built After Phases 1-7)

### 8A: Verified League Settings, ROS/Playoff Engine, "See More" UI (done)
- **Settings audit** (`src/advisor/league_summary.py`): both screens show the detected scoring formula, team count, slots, weekly add limit, replacement level, never-drop line and playoff dates.
- **Two horizons** (`src/advisor/horizon.py`, `long_term.py`): every pickup has a this-week value and a rest-of-season (ROS) value. Labels: `Short-Term Stream (This Week)`, `Long-Term ROS Upgrade`, `Playoff Stash / Buy-Low`.
- **Fantasy playoffs = fantasy weeks 19-22**; the All-Star break counts as one long week (2026-27: Mar 1 - Mar 28). Light night = 6 NBA games or fewer.
- **Drop floor rule:** the top 75% of (teams × non-IR slots) by season value is never a streaming drop. ESPN preseason projections are blended in until 20 games, so injured stars stay protected.
- Trades carry `Playoff Schedule Buy` / `Sell Before Bad Playoff Schedule`.
- The side panel has 5 tabs with "See more"; Streamlit now has 6 (adds **Long-Term**).

### 8B: Daily Sync, Official Injury Report and News (done)
- `python -m src.sync_daily` (or the **Sync Latest Data** button / `POST /sync`): downloads only games we don't have, rebuilds hot/cold shooting, refreshes injuries and news, grades the log. `.github/workflows/daily_sync.yml` runs it daily.
- The season is computed from today's date (`src/season.py`, rolls over October 1). Never hardcode a season.
- `src/injury_report.py`: official 15-minute NBA PDF, walked backward to the newest one. It overrides the league site's status **only for the game date it names**.
- `src/news.py`: ESPN news and injury blurbs (two hosts). Shown to the user, never changes a number.
- `src/factors/return_ramp.py`: -18% / -11% / -5% for the first three games after a multi-week absence.
- The demo league gets no live updates, so it stays instant and offline.
- Uses `ak-static.cms.nba.com` and `cdn.nba.com` only (still never `stats.nba.com`).

### 8C: Backtested Accuracy Upgrades (done)
**Gate rule:** a projection signal is used only if walk-forward error (MAE) is no worse on BOTH the validation slice and the held-out games. Re-run with `python -m src.factors.backtest_factors --through 2026-12-27`; flags live in `src/factors/phase8c.py` and a test keeps them matching `models/context_metrics.json`.

| Model | Held-out MAE |
| --- | --- |
| Before (Phase 4) | 7.3442 |
| + 8B first-game-back dampener | 7.3257 |
| **Shipped (+ minutes model + redistribution)** | **7.2819** |

- **On:** projected minutes (EWMA over 5 and 10 games) x FP/min, weighted 25%.
- **On:** position-aware redistribution of an absent starter's minutes.
- **Off:** net-rating blowout trim / bench bump (7.3261 vs 7.3257 alone: slightly worse). The small Phase 4 blowout penalty remains.
- **Floor/median/ceiling** (`src/quantiles.py`, 20th/50th/80th): beat each player's own history; Start/Sit favors the floor with a 10%+ lead and the ceiling when 10%+ behind (categories: two thirds).
