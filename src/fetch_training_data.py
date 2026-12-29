"""LOCAL-ONLY script: download past shots to train the shot quality model.

    python -m src.fetch_training_data            # this season's games so far
    python -m src.fetch_training_data --seasons 2025 2026   # also fill in 2025-26
    python -m src.fetch_training_data --sample   # 3 games, a quick test

The app never runs this. It reads the same play-by-play feed as the live app,
pauses 1s between games, and can be stopped and restarted safely.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src import season
from src.features import SHOT_COLUMNS, shots_from_actions
from src.live_nba import get_play_by_play

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PAUSE_SECONDS = 1.0  # 0.6s got us temporarily blocked after about 600 games
GAMES_PER_SEASON = 1230
STOP_AFTER_MISSES = 15  # this many missing games in a row = stop and find out why
KNOWN_GAME = "0022500001"  # an old game that should always download
LATE_BLOCK_START = 1201  # some December games are numbered here, out of order
COOLDOWNS = (60, 300, 900)  # seconds to wait each time the feed blocks us


class FeedBlocked(Exception):
    """The NBA feed stopped answering, so the download is NOT complete."""


def feed_is_up() -> bool:
    return get_play_by_play(KNOWN_GAME, cache_dir=None, attempts=2).ok


def fetch_season(season_start: int, out_file: Path, max_games: int = GAMES_PER_SEASON,
                 sleep=time.sleep, first_game: int = 1) -> int:
    """Add one regular season's shots to out_file. Returns how many games were added.

    A game that hasn't been played and a blocked request look the same, so after
    many misses in a row we check a known game to tell which one it is.
    """
    done: set[str] = set()
    if out_file.exists():
        done = set(pd.read_csv(out_file, usecols=["gameId"], dtype=str)["gameId"])

    added = misses = blocks = 0
    number = first_game
    while number <= max_games:
        game_id = f"002{season_start % 100:02d}{number:05d}"
        number += 1
        if game_id in done:
            misses = 0
            continue
        result = get_play_by_play(game_id, cache_dir=None, attempts=2)
        sleep(PAUSE_SECONDS)
        shots = shots_from_actions(result.data, game_id) if result.ok else None
        # A game still being played would be saved half-finished, so skip it.
        finished = result.ok and any(
            a.get("actionType") == "game" and a.get("subType") == "end" for a in result.data)
        if not finished or shots.empty:
            misses += 1
            if misses < STOP_AFTER_MISSES:
                continue
            if feed_is_up():
                break  # the feed works, so these games really haven't been played
            if blocks >= len(COOLDOWNS):
                raise FeedBlocked(f"The NBA feed is still blocking us at game {game_id}. "
                                  "Wait an hour and run this again; it picks up where it stopped.")
            print(f"Feed blocked. Waiting {COOLDOWNS[blocks]} seconds...", flush=True)
            sleep(COOLDOWNS[blocks])
            blocks += 1
            number -= misses  # go back and retry the games we missed
            misses = 0
            continue
        misses = blocks = 0
        shots.to_csv(out_file, mode="a", header=not out_file.exists(), index=False,
                     columns=SHOT_COLUMNS)
        done.add(game_id)
        added += 1
        if added % 100 == 0:
            print(f"{season_start}: {added} games downloaded", flush=True)
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description="Download shot data for training.")
    parser.add_argument("--sample", action="store_true", help="3 games only, for a quick test")
    parser.add_argument("--seasons", type=int, nargs="+", default=[season.start_year()],
                        help="season start years, e.g. 2025 2026 (default: the current season)")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    if args.sample:
        out_file = DATA_DIR / "cache" / "sample_fetch.csv"
        out_file.parent.mkdir(exist_ok=True)
        print(f"Added {fetch_season(2025, out_file, max_games=3)} games to {out_file}")
        return
    out_file = DATA_DIR / "training_shots.csv"
    try:
        for season_start in args.seasons:
            added = fetch_season(season_start, out_file)
            added += fetch_season(season_start, out_file, first_game=LATE_BLOCK_START)
            print(f"{season_start}: added {added} games", flush=True)
    except FeedBlocked as error:
        raise SystemExit(str(error))
    print(f"Saved to {out_file}")


if __name__ == "__main__":
    main()
