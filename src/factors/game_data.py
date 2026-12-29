"""Read the saved schedule, box scores, arena table and player positions.

Loading never raises: missing files fall back to the committed sample or to empty
tables, with a plain-English message.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from src import season
from src.adapters.base import Result, normalize_team
from src.player_matcher import normalize_name

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
GAMES_FILE = DATA_DIR / "player_games.csv"
SAMPLE_FILE = DATA_DIR / "sample_games.csv"
SCHEDULE_FILE = DATA_DIR / "nba_schedule.json"
ARENAS_FILE = DATA_DIR / "nba_arenas.json"
PLAYERS_FILE = DATA_DIR / "player_cache.json"

GAME_COLUMNS = ["gameId", "date", "personId", "name", "team", "opp", "home", "minutes",
                "pts", "fga", "fta", "tov", "oreb", "reb", "ast", "stl", "blk", "fg3m",
               "fgm", "ftm"]
# Added later. A file without them still loads; the makes are just "unknown".
SHOOTING_COLUMNS = ["fgm", "ftm"]
BASE_COLUMNS = [c for c in GAME_COLUMNS if c not in SHOOTING_COLUMNS]
NUMBER_COLUMNS = BASE_COLUMNS[7:]
SCHEDULE_COLUMNS = ["gameId", "date", "home", "away", "city", "neutral", "final"]


def minutes_to_float(text: Any) -> float:
    """'PT34M30.00S' -> 34.5. Anything unreadable counts as 0."""
    match = re.fullmatch(r"PT(\d+)M([\d.]+)S", str(text))
    return int(match[1]) + float(match[2]) / 60 if match else 0.0


def rows_from_boxscore(game: Any) -> list[dict]:
    """One row per player who played. Empty unless it's a finished game this season."""
    try:
        game_id = str(game["gameId"])
        if not game_id.startswith(season.prefix()) or game["gameStatus"] != 3:
            return []
        rows = []
        sides = (game["homeTeam"], game["awayTeam"])
        for side, other, home in ((sides[0], sides[1], 1), (sides[1], sides[0], 0)):
            for player in side["players"]:
                stats = player.get("statistics") or {}
                minutes = minutes_to_float(stats.get("minutes"))
                if minutes <= 0:
                    continue
                rows.append({
                    "gameId": game_id, "date": str(game["gameEt"])[:10],
                    "personId": player["personId"], "name": player["name"],
                    "team": side["teamTricode"], "opp": other["teamTricode"], "home": home,
                    "minutes": round(minutes, 2), "pts": stats.get("points", 0),
                    "fga": stats.get("fieldGoalsAttempted", 0),
                    "fta": stats.get("freeThrowsAttempted", 0),
                    "tov": stats.get("turnovers", 0),
                    "oreb": stats.get("reboundsOffensive", 0),
                    "reb": stats.get("reboundsTotal", 0), "ast": stats.get("assists", 0),
                    "stl": stats.get("steals", 0), "blk": stats.get("blocks", 0),
                    "fg3m": stats.get("threePointersMade", 0),
                    # No default: a missing make must stay unknown, never become 0.
                    "fgm": stats.get("fieldGoalsMade"),
                    "ftm": stats.get("freeThrowsMade"),
                })
        return rows
    except (KeyError, TypeError, AttributeError):
        return []


def trim_schedule(league: dict) -> list[dict]:
    """Keep this season's regular-season games and only the fields we use."""
    games = []
    for day in league["gameDates"]:
        for game in day["games"]:
            if not str(game["gameId"]).startswith(season.prefix()):
                continue
            if game.get("postponedStatus") == "Y":
                continue
            games.append({
                "gameId": game["gameId"], "date": game["gameDateEst"][:10],
                "home": game["homeTeam"]["teamTricode"], "away": game["awayTeam"]["teamTricode"],
                "city": game.get("arenaCity", ""), "neutral": bool(game.get("isNeutral")),
                "final": game.get("gameStatus") == 3,
            })
    return games


def empty_games() -> pd.DataFrame:
    return pd.DataFrame(columns=GAME_COLUMNS)


def _read_games(path: Path) -> pd.DataFrame | None:
    try:
        frame = pd.read_csv(path, dtype={"gameId": str, "date": str, "name": str, "team": str})
        frame = frame.reindex(columns=GAME_COLUMNS) if set(BASE_COLUMNS) <= set(frame) else None
        if frame is None:
            return None
    except (OSError, ValueError, KeyError):
        return None
    frame = frame[frame["gameId"].str.startswith(season.prefix(), na=False)].copy()
    for column in NUMBER_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    for column in SHOOTING_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["date", "name", "team", "opp"])
    frame = frame.drop_duplicates(["gameId", "personId"])
    return None if frame.empty else frame.sort_values(["date", "gameId"])


def load_games(path: Path = GAMES_FILE, sample: Path = SAMPLE_FILE) -> Result:
    """Every player's games this season, or the sample if there's no download yet."""
    frame = _read_games(Path(path))
    if frame is not None:
        return Result(ok=True, data=frame)
    frame = _read_games(Path(sample))
    if frame is not None:
        return Result(ok=True, data=frame, from_cache=True,
                      message="Using sample game data. Run `python -m src.fetch_game_logs` "
                              "for the latest games.")
    return Result(ok=False, data=empty_games(),
                  message="No game data found, so role, injury and matchup factors are off.")


def load_schedule(path: Path = SCHEDULE_FILE) -> Result:
    try:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        if saved["season"] != season.label():
            raise ValueError("wrong season")
        frame = pd.DataFrame(saved["games"], columns=SCHEDULE_COLUMNS).dropna()
        for game_day in frame["date"]:
            date.fromisoformat(game_day)
        return Result(ok=True, data=frame.sort_values("date"))
    except (OSError, ValueError, KeyError, TypeError):
        return Result(ok=False, data=pd.DataFrame(columns=SCHEDULE_COLUMNS),
                      message="No schedule found, so rest, travel and arena factors are off.")


def load_arenas(path: Path = ARENAS_FILE) -> Result:
    try:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        teams = {normalize_team(k): v for k, v in saved["arenas"].items()}
        return Result(ok=True, data={"arenas": teams,
                                     "neutral_sites": saved.get("neutral_sites", {})})
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return Result(ok=False, data={"arenas": {}, "neutral_sites": {}},
                      message="The arena table is missing, so altitude and travel are off.")


def position_group(position: Any) -> str | None:
    """'PG' -> 'G', 'PF' -> 'F', 'C' -> 'C'. Unknown -> None."""
    return {"PG": "G", "SG": "G", "G": "G", "SF": "F", "PF": "F", "F": "F",
            "C": "C"}.get(str(position or "").upper())


def load_positions(path: Path = PLAYERS_FILE) -> Result:
    """{normalized name: "G" / "F" / "C"} from the saved Sleeper player list."""
    try:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        found: dict[str, dict[bool, set]] = {}  # name -> {is on a team: groups}
        for info in saved.values():
            if not isinstance(info, dict):
                continue
            name = normalize_name(info.get("full_name") or
                                  f"{info.get('first_name', '')} {info.get('last_name', '')}")
            eligible = [info.get("position")] + list(info.get("fantasy_positions") or [])
            group = next((g for g in map(position_group, eligible) if g), None)
            if name and group:
                on_team = bool(info.get("active") and info.get("team"))
                found.setdefault(name, {}).setdefault(on_team, set()).add(group)
        # A player on a team beats a retired namesake. Still unsure means leave it out.
        positions = {}
        for name, by_status in found.items():
            groups = by_status.get(True) or by_status.get(False)
            if len(groups) == 1:
                positions[name] = next(iter(groups))
        return Result(ok=True, data=positions)
    except (OSError, ValueError, TypeError, AttributeError):
        return Result(ok=False, data={},
                      message="No player positions saved, so position defense is off. "
                              "Run `python -m src.fetch_positions`.")
