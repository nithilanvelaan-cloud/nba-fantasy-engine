"""LOCAL-ONLY script: download this season's schedule and box scores.

    python -m src.fetch_game_logs            # everything played so far
    python -m src.fetch_game_logs --sample   # 3 games, a quick test
    python -m src.fetch_game_logs --refresh  # re-download saved games (adds FGM/FTM)

Saves data/nba_schedule.json and data/player_games.csv. The app never runs this.
It only reads cdn.nba.com, pauses between games, and can be stopped and restarted.

THIS SEASON ONLY (worked out from today's date): role changes, pace and defense
describe it, so games from any other season are refused.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests
from nba_api.live.nba.library.http import NBALiveHTTP

from src import season
from src.factors.game_data import (GAME_COLUMNS, GAMES_FILE, SCHEDULE_FILE,
                                   rows_from_boxscore, trim_schedule)
from src.live_nba import get_boxscore

SCHEDULE_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"
PAUSE_SECONDS = 1.0  # polite gap between games
MISSES_BEFORE_WAIT = 5
COOLDOWNS = (60, 300, 900)  # seconds to wait each time the feed blocks us


class FetchStopped(Exception):
    """The download is NOT complete. The message says why."""


def fetch_schedule(out_file: Path = SCHEDULE_FILE) -> list[dict]:
    """Download the season schedule, keeping only the few fields we use."""
    # The same request headers nba_api sends to cdn.nba.com; bare requests get a 403.
    headers = NBALiveHTTP.headers | {"Accept-Encoding": "gzip, deflate"}
    try:
        response = requests.get(SCHEDULE_URL, headers=headers, timeout=30)
        response.raise_for_status()
        league = response.json()["leagueSchedule"]
        if league["seasonYear"] != season.label():
            raise FetchStopped(f"The schedule file is for {league['seasonYear']}, "
                               f"not {season.label()}.")
        games = trim_schedule(league)
    except (requests.RequestException, ValueError, KeyError, TypeError) as error:
        raise FetchStopped(f"Couldn't download the schedule ({type(error).__name__}).") from None
    out_file.parent.mkdir(parents=True, exist_ok=True)
    temp = out_file.with_name(out_file.name + ".tmp")
    temp.write_text(json.dumps({"season": season.label(), "games": games}), encoding="utf-8")
    temp.replace(out_file)
    return games


def fetch_games(games: list[dict], out_file: Path = GAMES_FILE, max_games: int | None = None,
                sleep=time.sleep, cooldowns: tuple = COOLDOWNS) -> int:
    """Add this season's finished games to out_file. Returns how many were added.

    cooldowns=() gives up at once when blocked, for when someone is waiting."""
    done: set[str] = set()
    if out_file.exists():
        if list(pd.read_csv(out_file, nrows=0).columns) != GAME_COLUMNS:
            raise FetchStopped(f"{out_file.name} has old columns. Run: "
                               "python -m src.fetch_game_logs --refresh")
        done = set(pd.read_csv(out_file, usecols=["gameId"], dtype=str)["gameId"])

    todo = [g for g in games
            if g["gameId"].startswith(season.prefix()) and g["final"] and g["gameId"] not in done]
    todo = todo[:max_games]
    added = misses = blocks = index = 0
    while index < len(todo):
        game = todo[index]
        result = get_boxscore(game["gameId"], cache_dir=None, attempts=2)
        sleep(PAUSE_SECONDS)
        rows = rows_from_boxscore(result.data) if result.ok else []
        index += 1
        if not rows:
            misses += 1
            if misses >= MISSES_BEFORE_WAIT:
                if blocks >= len(cooldowns):
                    raise FetchStopped("The NBA feed is still blocking us. Wait an hour and "
                                       "run this again; it picks up where it stopped.")
                print(f"Feed blocked. Waiting {cooldowns[blocks]} seconds...", flush=True)
                sleep(cooldowns[blocks])
                blocks += 1
                index -= misses  # go back and retry the games we missed
                misses = 0
            continue
        misses = blocks = 0
        pd.DataFrame(rows, columns=GAME_COLUMNS).to_csv(
            out_file, mode="a", header=not out_file.exists(), index=False)
        added += 1
        if added % 50 == 0:
            print(f"{added} of {len(todo)} games downloaded", flush=True)
    return added


def refresh_games(games_file: Path = GAMES_FILE, sleep=time.sleep) -> int:
    """Download the already-saved games again, to pick up new columns.

    Progress goes to a checkpoint file, so a blocked or stopped run resumes where it
    left off. The main file is replaced only after every saved row has been matched.
    """
    checkpoint = games_file.with_name(games_file.stem + ".refresh.csv")
    try:
        old = pd.read_csv(games_file, dtype={"gameId": str})
        old = old[old["gameId"].str.startswith(season.prefix())]
    except (OSError, ValueError, KeyError):
        raise FetchStopped("There's no saved game file to refresh yet.") from None
    wanted = list(dict.fromkeys(old["gameId"]))
    fetch_games([{"gameId": g, "final": True} for g in wanted], checkpoint, sleep=sleep)
    if not checkpoint.exists():
        raise FetchStopped("Nothing was downloaded. The saved file is unchanged.")

    new = pd.read_csv(checkpoint, dtype={"gameId": str})
    new = new.drop_duplicates(["gameId", "personId"])

    def keys(frame):
        return set(zip(frame["gameId"], frame["personId"]))

    short = {game for game, _ in keys(old) - keys(new)}
    short |= set(new[new[["fgm", "ftm"]].isna().any(axis=1)]["gameId"])
    if short:  # drop the incomplete games so the next run fetches them again
        new[~new["gameId"].isin(short)].to_csv(checkpoint, index=False)
        raise FetchStopped(f"{len(short)} games aren't complete yet. The saved file is "
                           "unchanged; run this again to finish.")
    order = {game: i for i, game in enumerate(wanted)}
    new = new.sort_values("gameId", key=lambda ids: ids.map(order), kind="stable")
    temp = games_file.with_name(games_file.name + ".tmp")
    new[GAME_COLUMNS].to_csv(temp, index=False)
    temp.replace(games_file)
    checkpoint.unlink()
    return len(wanted)


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Download {season.label()} schedule and box scores.")
    parser.add_argument("--sample", action="store_true", help="3 games only, for a quick test")
    parser.add_argument("--refresh", action="store_true",
                        help="re-download the saved games (resumable)")
    args = parser.parse_args()
    try:
        if args.refresh:
            print(f"Refreshed {refresh_games()} games in {GAMES_FILE}")
            return
        games = fetch_schedule()
        out_file = GAMES_FILE
        if args.sample:
            out_file = GAMES_FILE.parent / "cache" / "sample_games_fetch.csv"
            out_file.parent.mkdir(exist_ok=True)
        added = fetch_games(games, out_file, max_games=3 if args.sample else None)
    except FetchStopped as error:
        raise SystemExit(str(error))
    print(f"Added {added} games to {out_file}")


if __name__ == "__main__":
    main()
