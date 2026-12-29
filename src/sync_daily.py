"""Bring the saved data up to date. Safe to run every day, and safe to run twice.

    python -m src.sync_daily            # everything new since the last sync
    python -m src.sync_daily --quick    # don't wait if the NBA feed blocks us

It only downloads games we don't have yet, then rebuilds the hot/cold summaries,
refreshes the injury report and news, and grades the accuracy log.

READ-ONLY toward every outside site (GET only). It never raises, and a failed
step leaves the files it would have changed exactly as they were.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from src import live_updates, season, tracker
from src.adapters.sleeper_adapter import PLAYER_CACHE, _player_map
from src.adapters.base import CACHE_DIR
from src.advisor import player_stats
from src.factors.game_data import (DATA_DIR, GAMES_FILE, SAMPLE_FILE, SCHEDULE_FILE,
                                   load_games, load_schedule)
from src.features import SHOT_COLUMNS, shots_from_actions
from src.fetch_game_logs import COOLDOWNS, PAUSE_SECONDS, FetchStopped, fetch_games, fetch_schedule
from src.live_nba import get_play_by_play
from src.xpts import load_model, score_shots

QUICK_GAMES = 80        # the Sync button stops here, so you aren't kept waiting
QUICK_SHOT_GAMES = 80
MIN_SHOT_COVERAGE = 0.9  # rebuild hot/cold only if we have shots for this much
LOCK_STALE_SECONDS = 30 * 60


@dataclass
class Paths:
    games: Path = GAMES_FILE
    schedule: Path = SCHEDULE_FILE
    shots: Path = player_stats.SHOTS_FILE
    shooting: Path = player_stats.SHOOTING_FILE
    log: Path = tracker.LOG_FILE
    status: Path = DATA_DIR / "sync_status.json"
    lock: Path = CACHE_DIR / "sync.lock"


def _read_status(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_json(path: Path, data: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)
    except OSError:
        pass


def data_through(paths: Paths | None = None) -> tuple[str, bool]:
    """(newest game date we have, is it only the built-in sample?)"""
    paths = paths or Paths()
    loaded = load_games(paths.games, SAMPLE_FILE)
    if loaded.data.empty:
        return "", loaded.from_cache
    return str(loaded.data["date"].max()), loaded.from_cache


def freshness(paths: Paths | None = None) -> dict:
    """What the screens show as 'Data fresh through: ...'."""
    paths = paths or Paths()
    through, sample = data_through(paths)
    status = _read_status(paths.status)
    return {"data_through": through, "sample": sample, "season": season.label(),
            "last_sync": status.get("last_sync", "")}


# --- Steps ---

def _sync_schedule(paths: Paths, messages: list) -> list[dict]:
    try:
        return fetch_schedule(paths.schedule)
    except FetchStopped as error:
        messages.append(f"{error} Using the saved schedule.")
    except Exception as error:
        messages.append(f"Couldn't update the schedule ({type(error).__name__}).")
    saved = load_schedule(paths.schedule)
    if saved.message:
        messages.append(saved.message)
    return saved.data.to_dict("records")


def _game_ids(path: Path) -> set[str]:
    try:
        ids = pd.read_csv(path, usecols=["gameId"], dtype=str)["gameId"]
        return set(ids[ids.str.startswith(season.prefix())])
    except (OSError, ValueError, KeyError):
        return set()


def _sync_games(games: list[dict], paths: Paths, patient: bool, sleep, messages: list) -> int:
    before = _game_ids(paths.games)
    waiting = [g for g in games if g["final"] and g["gameId"] not in before]
    if not patient and len(waiting) > QUICK_GAMES:
        messages.append(f"{len(waiting)} games are missing. Fetched the first {QUICK_GAMES}; "
                        "press Sync again, or run `python -m src.sync_daily`.")
    try:
        fetch_games(games, paths.games, max_games=None if patient else QUICK_GAMES,
                    sleep=sleep, cooldowns=COOLDOWNS if patient else ())
    except FetchStopped as error:
        messages.append(str(error))
    except Exception as error:
        messages.append(f"Couldn't download new games ({type(error).__name__}).")
    added = len(_game_ids(paths.games) - before)
    left = len(waiting) - added
    if left and not any("Sync again" in m or "blocking" in m for m in messages):
        messages.append(f"{left} finished game(s) aren't available from the NBA feed yet.")
    return added


def _sync_shots(paths: Paths, patient: bool, sleep, messages: list) -> int:
    wanted = _game_ids(paths.games)
    missing = sorted(wanted - _game_ids(paths.shots))
    if not missing:
        return 0
    if not patient and len(missing) > QUICK_SHOT_GAMES:
        messages.append("Too much shot data is missing for a quick sync. Run: "
                        "python -m src.fetch_training_data")
        return 0
    added = failed = 0
    for game_id in missing:
        result = get_play_by_play(game_id, cache_dir=None, attempts=2)
        sleep(PAUSE_SECONDS)
        done = result.ok and any(a.get("actionType") == "game" and a.get("subType") == "end"
                                 for a in result.data)
        shots = shots_from_actions(result.data, game_id) if done else None
        if shots is None or shots.empty:
            failed += 1
            if failed >= 5:
                messages.append("Stopped fetching shots: the NBA feed isn't answering.")
                break
            continue
        failed = 0
        paths.shots.parent.mkdir(parents=True, exist_ok=True)
        shots.to_csv(paths.shots, mode="a", header=not paths.shots.exists(), index=False,
                     columns=SHOT_COLUMNS)
        added += 1
    return added


def _rebuild_shooting(paths: Paths, messages: list) -> bool:
    games, shot_games = _game_ids(paths.games), _game_ids(paths.shots)
    if not games or len(games & shot_games) < MIN_SHOT_COVERAGE * len(games):
        messages.append("Kept the saved hot/cold summary: shot data doesn't cover enough games.")
        return False
    model = load_model()
    if not model.ok:
        messages.append(model.message)
        return False
    shots = pd.read_csv(paths.shots, dtype={"gameId": str})
    shots = shots[shots["gameId"].str.startswith(season.prefix())]
    shots = shots.drop_duplicates(["gameId", "actionNumber"])
    table = player_stats.summarize_shooting(score_shots(shots, model.data))
    if table.empty:
        return False
    temp = paths.shooting.with_name(paths.shooting.name + ".tmp")
    table.to_csv(temp, index=False)
    temp.replace(paths.shooting)
    return True


def _grade(paths: Paths) -> dict:
    saved = tracker.read_log(paths.log)
    if not saved.ok or saved.data.empty:
        return {"hits": 0, "misses": 0, "pending": 0}
    graded = tracker.grade(saved.data, load_games(paths.games, SAMPLE_FILE).data)
    counts = graded["status"].value_counts()
    return {"hits": int(counts.get("Hit", 0)), "misses": int(counts.get("Miss", 0)),
            "pending": int(counts.get("Pending", 0))}


def _lock(path: Path) -> bool:
    """Stop two syncs (say, the web app and the side panel) writing at once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if time.time() - path.stat().st_mtime > LOCK_STALE_SECONDS:
            path.unlink()  # left behind by a sync that was killed
    except OSError:
        pass
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def sync(paths: Paths | None = None, patient: bool = True, sleep=time.sleep,
         refresh_live: bool = True) -> dict:
    """Run every step. Returns a plain summary and never raises."""
    paths = paths or Paths()
    messages: list[str] = []
    out = {"ok": False, "season": season.label(), "new_games": 0, "new_shot_games": 0,
           "shooting_rebuilt": False, "grades": {}, "injury_report": "", "messages": messages}
    try:
        if not _lock(paths.lock):
            messages.append("A sync is already running.")
            return out | freshness(paths)
    except OSError:
        messages.append("Couldn't start a sync (the data folder isn't writable).")
        return out | freshness(paths)

    def step(what, action, default):
        try:
            return action()
        except Exception as error:  # one broken step must not stop the others
            messages.append(f"Couldn't {what} ({type(error).__name__}).")
            return default

    try:
        games = step("update the schedule", lambda: _sync_schedule(paths, messages), [])
        out["new_games"] = step(
            "download new games",
            lambda: _sync_games(games, paths, patient, sleep, messages), 0)
        out["new_shot_games"] = step(
            "download new shots", lambda: _sync_shots(paths, patient, sleep, messages), 0)
        if out["new_shot_games"] or not paths.shooting.exists():
            out["shooting_rebuilt"] = step(
                "rebuild hot and cold shooting",
                lambda: _rebuild_shooting(paths, messages), False)
        if refresh_live:
            players = step("refresh the player list",
                           lambda: _player_map(CACHE_DIR, PLAYER_CACHE), None)
            if players is not None and players.message:
                messages.append(players.message)
            updates = step("refresh injuries and news",
                           lambda: live_updates.load_updates(force=True), None)
            if updates is not None:
                messages += updates.messages
                out["injury_report"] = updates.report_label
        out["grades"] = step("grade past calls", lambda: _grade(paths), {})
        out["ok"] = True
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        _write_json(paths.status, {**out, "last_sync": stamp})
    finally:
        paths.lock.unlink(missing_ok=True)
    return out | freshness(paths)


# --- Background runs, for the Sync button ---

_job_lock = threading.Lock()
_job: dict = {"running": False, "result": None}


def job_status() -> dict:
    with _job_lock:
        return {**_job, **freshness()}


def start_background(on_done=None) -> dict:
    """Start a quick sync unless one is already going."""
    with _job_lock:
        if _job["running"]:
            return {**_job}
        _job.update(running=True, result=None)

    def run():
        result = None
        try:
            result = sync(patient=False)
            if on_done:
                on_done()
        except Exception as error:
            result = {"ok": False, "messages": [f"Sync failed ({type(error).__name__})."]}
        finally:
            with _job_lock:
                _job.update(running=False, result=result)

    threading.Thread(target=run, daemon=True).start()
    return {"running": True, "result": None}


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync the latest NBA data.")
    parser.add_argument("--quick", action="store_true",
                        help="give up right away if the NBA feed blocks us")
    args = parser.parse_args()
    result = sync(patient=not args.quick)
    print(f"Season {result['season']}: {result['new_games']} new game(s), shots for "
          f"{result['new_shot_games']}. Data fresh through: {result['data_through'] or 'unknown'}")
    if result["injury_report"]:
        print(f"Official injury report: {result['injury_report']}")
    grades = result["grades"]
    if grades:
        print(f"Accuracy log: {grades['hits']} hit, {grades['misses']} miss, "
              f"{grades['pending']} pending")
    for message in result["messages"]:
        print(f"NOTE: {message}")


if __name__ == "__main__":
    main()
