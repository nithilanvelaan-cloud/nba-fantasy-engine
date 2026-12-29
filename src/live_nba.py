"""Read NBA games from cdn.nba.com and build links to the official video clips.

RULE: this file only uses nba_api.live.nba.endpoints. Never stats.nba.com,
which blocks cloud servers.

Every function returns a Result (see src/adapters/base.py) and never raises.
If the NBA feed is down we show the last saved copy and say so.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Callable

from nba_api.live.nba.endpoints import BoxScore, PlayByPlay, ScoreBoard

from src.adapters.base import Result, _load_cache, _save_cache

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
GAME_ID = re.compile(r"00\d{8}")  # NBA game IDs are 10 digits starting with 00


def _fetch(
    action: Callable[[], Any],
    cache_name: str,
    cache_dir: Path | None,
    attempts: int,
    sleep: Callable[[float], None],
) -> Result:
    """Try the NBA feed a few times, then fall back to the saved copy."""
    cache_file = Path(cache_dir) / cache_name if cache_dir else None
    attempts = max(1, attempts)
    for attempt in range(attempts):
        try:
            data = action()
            _save_cache(cache_file, data)
            return Result(ok=True, data=data)
        except Exception:  # nba_api can raise many error types; none may crash us
            if attempt < attempts - 1:
                sleep(float(2 ** attempt))

    cached = _load_cache(cache_file)
    if cached is not None:
        return Result(ok=True, data=cached, from_cache=True,
                      message="The NBA live feed isn't responding. Showing saved data, "
                              "which may be out of date.")
    return Result(ok=False, message="The NBA live feed isn't responding, or this game hasn't "
                                    "started yet. Try again soon, or use Demo Mode.")


def _bad_game_id() -> Result:
    return Result(ok=False, message="That doesn't look like an NBA game ID (10 digits).")


def get_scoreboard(cache_dir: Path | None = CACHE_DIR, timeout: float = 10.0,
                   attempts: int = 3, sleep: Callable[[float], None] = time.sleep) -> Result:
    """Today's games. data is a list, which is empty on an off day."""
    def action() -> list:
        return ScoreBoard(timeout=timeout).get_dict()["scoreboard"]["games"]

    result = _fetch(action, "scoreboard.json", cache_dir, attempts, sleep)
    if result.ok and not result.data and not result.message:
        result.message = "There are no NBA games today."
    return result


def get_boxscore(game_id: str, cache_dir: Path | None = CACHE_DIR, timeout: float = 10.0,
                 attempts: int = 3, sleep: Callable[[float], None] = time.sleep) -> Result:
    """One game's box score (teams, players, minutes, stats)."""
    if not GAME_ID.fullmatch(str(game_id)):
        return _bad_game_id()

    def action() -> dict:
        return BoxScore(game_id=game_id, timeout=timeout).get_dict()["game"]

    return _fetch(action, f"boxscore_{game_id}.json", cache_dir, attempts, sleep)


def get_play_by_play(game_id: str, cache_dir: Path | None = CACHE_DIR, timeout: float = 10.0,
                     attempts: int = 3, sleep: Callable[[float], None] = time.sleep) -> Result:
    """Every play in one game. data is a list of actions."""
    if not GAME_ID.fullmatch(str(game_id)):
        return _bad_game_id()

    def action() -> list:
        return PlayByPlay(game_id=game_id, timeout=timeout).get_dict()["game"]["actions"]

    return _fetch(action, f"playbyplay_{game_id}.json", cache_dir, attempts, sleep)


def season_of(game_id: str) -> str:
    """'0022600458' -> '2026-27'. Digits 4 and 5 are the season's starting year."""
    start = int(str(game_id)[3:5])
    return f"20{start:02d}-{(start + 1) % 100:02d}"


def clip_url(game_id: Any, action_number: Any) -> str | None:
    """Link to the NBA.com video of one play, or None if we can't build it."""
    game_id = str(game_id)
    try:
        event = int(action_number)
    except (TypeError, ValueError, OverflowError):
        return None
    if not GAME_ID.fullmatch(game_id) or event < 0:
        return None
    return (f"https://www.nba.com/stats/events/?GameEventID={event}&GameID={game_id}"
            f"&Season={season_of(game_id)}&flag=1")
