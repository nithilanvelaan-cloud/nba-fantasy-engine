# NBA Multi-Factor Fantasy Co-Manager

A read-only advisor for NBA fantasy leagues. It reads your league from Sleeper,
ESPN or Yahoo, works out which hot and cold streaks are luck and which are real,
and gives you a ranked list of what to do next: pickups, trades and start/sit
moves, with the reasons behind each one.

**It never changes your team.** No adding, dropping, lineup setting or trading.
The only POST sent to a fantasy site is Yahoo's sign-in token request.

## Quick Start for Beginners

No coding needed. You need Google Chrome, an internet connection, and
[Python 3.12](https://www.python.org/downloads/release/python-31210/) (on the
page, scroll to **Files** and pick the macOS or Windows installer). Macs that
already have Python 3.9 or newer work too, with fewer features (see below).
On Windows, tick **Add python.exe to PATH** while installing.

1. **Download:** on this GitHub page, click the green **Code** button, then
   **Download ZIP**. Unzip it (double-click on Mac; right-click, **Extract All**
   on Windows).
2. **Start the server:** open the unzipped folder and double-click
   **`start.command`** (Mac) or **`start.bat`** (Windows). The first run takes a
   few minutes. **Leave that window open** while you use the extension.
3. **Add the extension:** in Chrome, type `chrome://extensions` in the address
   bar, turn on **Developer mode** (top right), click **Load unpacked**, and
   choose the `extension` folder inside the unzipped folder.
4. **Use it:** open your league on ESPN, Sleeper or Yahoo and click the
   extension's icon (under the puzzle-piece button in Chrome's toolbar).

Next time, just do step 2. Keep the folder where it is, or Chrome loses the
extension.

**Privacy:** never send anyone your ESPN cookies (`espn_s2`, `SWID`) or your
league ID, and don't post screenshots that show them. The cookies work like your
password. You never need to type them in: sign in to ESPN in Chrome as usual.

### Troubleshooting

- **Mac says `start.command` can't be opened** (first time only): click **Done**,
  open **System Settings**, **Privacy & Security**, scroll down, click
  **Open Anyway**, then double-click it again. On older macOS, right-click the
  file and choose **Open**. If Terminal asks to access your Downloads folder,
  click **Allow**.
- **Mac says you don't have permission to run it:** open Terminal, type `bash `
  (with a space), drag `start.command` into the window, and press Return.
- **Windows shows "Windows protected your PC":** click **More info**, then
  **Run anyway**.
- **The panel can't reach the server:** check that the starter window is still
  open.

### Which Python?

| Python | What you get |
| --- | --- |
| 3.12 or 3.13 | Everything |
| 3.10 or 3.11 | No floor/median/ceiling projections |
| 3.9 | No floor/median/ceiling projections, and no Yahoo leagues |

To switch, install the newer Python, delete the hidden `.venv` folder (in Finder,
press Command + Shift + . to see it), and run the starter again.

## What it does

- **Shot quality:** estimates the chance an average NBA shooter makes each shot,
  then compares that with what actually happened (the "luck delta").
- **Context:** minutes and usage changes, teammate injuries, opponent defense and
  pace, back-to-backs, travel and altitude (Denver, Utah).
- **Advice:** streaming pickups, sell-high and buy-low trades, start/sit, a
  this-week and rest-of-season value for every pickup, and floor/median/ceiling
  projections.
- **Honesty:** real-league calls are logged and graded against later games.
- **Demo Mode:** a built-in points or 9-category league that needs no sign-in.

## Architecture

```text
 Public NBA feeds, injury report, ESPN news      Your league (Sleeper / ESPN / Yahoo)
              |                                              |
              v                                              v
   ML pipeline (src/)                          Read-only adapters (src/adapters/)
   shot model, context factors,                one common LeagueContext
   minutes model, quantiles                                  |
              |                                              |
              +----------------------+-----------------------+
                                     v
                          Advisor (src/advisor/)
                    pickups, trades, start/sit, priorities
                          |                        |
                          v                        v
               Streamlit app (app.py)     FastAPI server (api/server.py)
               phone and laptop web app   127.0.0.1:8765 only
                                                   |
                                                   v
                                  Chrome side panel (extension/, Manifest V3)
                                  docked beside ESPN, Yahoo and Sleeper,
                                  with read-only player badges
```

| Part | What it is |
| --- | --- |
| ML pipeline | XGBoost shot-make model, context engine, projected-minutes model, quantile models |
| Streamlit app | Action plan, long-term view, streamers, trades, shot charts, model and accuracy |
| FastAPI server | Local, read-only JSON for the extension; refuses web-page origins |
| Chrome extension | Side panel plus small player badges; reads your ESPN cookies to load private leagues and sends them only to the local server |
| Daily sync | `python -m src.sync_daily`, also run by GitHub Actions |

## Accuracy

Numbers come from [`models/context_metrics.json`](models/context_metrics.json)
and [`models/metrics.json`](models/metrics.json), measured on December 28, 2026.

### Fantasy point projections (walk-forward)

Each game is predicted using only earlier games. Weights are tuned on the earlier
60% of player-games (4,811) and scored on the later 40% (3,286 games, December 3
to December 27). Lower is better. Scoring:
`PTS + 1.2 REB + 1.5 AST + 3 STL + 3 BLK - TOV`.

| Projection | MAE | RMSE |
| --- | --- | --- |
| Season average (naive baseline) | 7.4283 | 9.4843 |
| Before the accuracy upgrades | 7.3442 | 9.3602 |
| **Shipped now** | **7.2819** | **9.2776** |

The gain is real but small: 0.85% less error than before, and 2.0% less than just
using the season average. Single NBA games are very noisy.

Read these with two caveats. The backtest knows who sat out before tip-off;
without that, MAE is 7.3118. The later games also helped decide which signals to
switch on, so they are not a completely untouched test.

Floor, median and ceiling (20th, 50th, 80th percentile) each beat the player's
own game history on pinball loss.

### Shot quality model

Trained on 2025-26 shots (144,917) and tested on 2026-27 shots it never saw
(83,153). Lower is better.

| Model | Brier score | Log loss |
| --- | --- | --- |
| League average for every shot | 0.2485 | 0.6902 |
| 2-pointer vs 3-pointer average | 0.2402 | 0.6732 |
| **XGBoost** | **0.2245** | **0.6383** |

## Developer setup

Python 3.9 to 3.13 (3.12 recommended). On a Mac, if `xgboost` won't import, run
`brew install libomp` (`start.command` handles this without Homebrew).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Web app (opens Demo Mode)
.venv/bin/streamlit run app.py

# Tests
.venv/bin/python -m pytest
```

To use your own saved sign-ins, copy `.env.example` to `.env`, fill it in, and run
on your own computer only:

```bash
OWNER_MODE=1 .venv/bin/streamlit run app.py --server.address localhost
```

Full box scores and shot data are too big to keep in git, so a fresh copy starts
from a built-in sample. To download this season's data:

```bash
.venv/bin/python -m src.sync_daily
```

## Chrome side panel

1. Start the local server and leave it running:
   ```bash
   .venv/bin/python -m api.server
   ```
2. Open `chrome://extensions` in Chrome (version 116 or newer).
3. Turn on **Developer mode** (top right).
4. Click **Load unpacked** and choose the `extension/` folder.
5. Open your league on `fantasy.espn.com`, `basketball.fantasysports.yahoo.com`
   or `sleeper.com`, then click the extension's toolbar button.

For a private ESPN league, sign in at fantasy.espn.com in the same Chrome.

## Daily sync on GitHub

`.github/workflows/daily_sync.yml` runs at 14:00 UTC, and you can run it by hand
from the **Actions** tab (**Daily NBA data sync**, then **Run workflow**). It
commits `data/nba_schedule.json` and `data/recent_shooting.csv` when they change.
The NBA's servers sometimes block cloud machines, so check the run's log.

Run `git pull` before your own work, since the workflow adds commits.

## Privacy and safety

- Keep `.env`, sign-in tokens and your call log out of git (`.gitignore` does).
- ESPN cookies work like your password. Never paste them into an issue or commit.
- The `.joblib` model files can run code when loaded. Only load ones you trust.

This is a personal learning project, not affiliated with the NBA, ESPN, Yahoo or
Sleeper.
