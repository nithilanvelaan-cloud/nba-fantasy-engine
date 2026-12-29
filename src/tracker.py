"""The public accuracy record: log each call, grade it on games played afterwards.

    data/predictions_log.csv holds the calls. It is only ever added to.

Grades are worked out fresh from the game logs, so nobody can hand-edit a "Hit"
into the file. No league names or usernames are saved.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.adapters.base import LeagueContext, Result
from src.factors.game_data import DATA_DIR
from src.player_matcher import normalize_name

LOG_FILE = DATA_DIR / "predictions_log.csv"
COLUMNS = ["call_date", "data_through", "kind", "personId", "player", "platform"]

KINDS = {"sell_high": "Sell-High", "buy_low": "Buy-Low", "breakout": "Hold (real breakout)",
         "streamer": "Streamer"}
FLAG_GAMES = 5        # trade calls are graded on the player's next 5 games
BEFORE_GAMES = 10     # ...compared with the 10 games the shooting flag was based on
KEEP_SHARE = 0.9      # holds and streamers must keep at least 90% of their level
REPEAT_DAYS = 7       # the same call isn't logged twice within a week
STREAMERS_LOGGED = 3

RULES = [
    "Sell-High is a Hit if the player averages fewer points over their next 5 games "
    "than over the 10 before the call.",
    "Buy-Low is a Hit if they average more points over their next 5 games.",
    "Hold (real breakout) is a Hit if they keep at least 90% of their fantasy production "
    "over their next 5 games.",
    "Streamer is a Hit if, for the rest of that fantasy week, they average at least 90% "
    "of their season fantasy average at the time of the call.",
    "Only games after the call date count. Fantasy production is always "
    "PTS + 1.2 REB + 1.5 AST + 3 STL + 3 BLK - TOV, so every league is graded alike.",
    "A Hit doesn't prove skill: hot and cold streaks often even out on their own.",
]


def fantasy_points(games: pd.DataFrame) -> pd.Series:
    return (games["pts"] + 1.2 * games["reb"] + 1.5 * games["ast"]
            + 3 * games["stl"] + 3 * games["blk"] - games["tov"])


def read_log(path: Path | str = LOG_FILE) -> Result:
    """data is always a table. ok is False if the file exists but can't be read."""
    empty = pd.DataFrame(columns=COLUMNS)
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return Result(ok=True, data=empty)
    try:
        log = pd.read_csv(path, dtype=str)
        if not set(COLUMNS) <= set(log.columns):
            raise ValueError("missing columns")
        log = log[COLUMNS].dropna()
        for column in ("call_date", "data_through"):
            log = log[pd.to_datetime(log[column], format="%Y-%m-%d", errors="coerce").notna()]
        return Result(ok=True, data=log.reset_index(drop=True))
    except (OSError, ValueError, KeyError):
        return Result(ok=False, data=empty,
                      message="The accuracy log is damaged, so nothing was changed. "
                              "Check data/predictions_log.csv.")


def _person_ids(games: pd.DataFrame) -> dict[str, str | None]:
    ids: dict[str, str | None] = {}
    for person, name in games.drop_duplicates("personId")[["personId", "name"]].values:
        key = normalize_name(name)
        ids[key] = None if key in ids else str(int(person))  # namesakes: trust neither
    return ids


def calls_from_plan(plan) -> list[tuple[str, str]]:
    """[(kind, player name)] for everything in a plan that can be graded."""
    calls = [(f.label, f.name) for f in plan.flags]
    return calls + [("streamer", s.name) for s in plan.streamers[:STREAMERS_LOGGED]]


def log_calls(plan, league: LeagueContext, games: pd.DataFrame, today: date,
              path: Path | str = LOG_FILE) -> Result:
    """Add this plan's new calls to the log. data = how many were added. Never raises."""
    if league.is_demo:
        return Result(ok=True, data=0, message="Demo calls are never added to the record.")
    saved = read_log(path)
    if not saved.ok:
        return Result(ok=False, data=0, message=saved.message)
    try:
        if games.empty:
            return Result(ok=True, data=0, message="No game data, so no calls were logged.")
        log, ids = saved.data, _person_ids(games)
        newest = str(games["date"].max())
        cutoff = (today - timedelta(REPEAT_DAYS)).isoformat()
        recent = {(r.kind, r.personId) for r in log[log["call_date"] > cutoff].itertuples()}
        rows = []
        for kind, name in calls_from_plan(plan):
            person = ids.get(normalize_name(name))
            if person is None or (kind, person) in recent:
                continue
            recent.add((kind, person))
            rows.append([today.isoformat(), newest, kind, person, name, league.platform])
        if rows:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + ".tmp")
            added = pd.DataFrame(rows, columns=COLUMNS)
            (added if log.empty else pd.concat([log, added])).to_csv(temp, index=False)
            temp.replace(path)
        return Result(ok=True, data=len(rows))
    except (OSError, ValueError, KeyError, TypeError) as error:
        return Result(ok=False, data=0,
                      message=f"Couldn't save to the accuracy log ({type(error).__name__}).")


def _grade_one(call, games: pd.DataFrame, newest: str) -> tuple[str, str]:
    """(status, detail). games is this player's own games, oldest first."""
    called = date.fromisoformat(call.call_date)
    before = games[(games["date"] <= call.data_through) & (games["date"] < call.call_date)]
    after = games[(games["date"] > call.call_date) & (games["date"] > call.data_through)]
    if before.empty:
        return "No games", "No games before the call to compare with."

    if call.kind == "streamer":
        week_end = (called + timedelta(6 - called.weekday())).isoformat()
        after = after[after["date"] <= week_end]
        if newest < week_end:
            return "Pending", f"Waiting for the week to end ({week_end})."
        if after.empty:
            return "No games", "Didn't play again that week."
        then, now = fantasy_points(before).mean(), fantasy_points(after).mean()
        hit, unit = now >= KEEP_SHARE * then, "fantasy pts"
    else:
        after, before = after.head(FLAG_GAMES), before.tail(BEFORE_GAMES)
        if len(after) < FLAG_GAMES:
            return "Pending", f"{len(after)} of {FLAG_GAMES} games played."
        if call.kind == "breakout":
            then, now = fantasy_points(before).mean(), fantasy_points(after).mean()
            hit, unit = now >= KEEP_SHARE * then, "fantasy pts"
        else:
            then, now = before["pts"].mean(), after["pts"].mean()
            hit, unit = (now < then if call.kind == "sell_high" else now > then), "points"
    return ("Hit" if hit else "Miss"), f"{then:.1f} → {now:.1f} {unit} a game"


def grade(log: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """The log plus "status" (Hit, Miss, Pending, No games) and "detail"."""
    out = log.copy()
    newest = "" if games.empty else str(games["date"].max())
    people = {} if games.empty else {
        str(int(person)): rows.sort_values("date") for person, rows in games.groupby("personId")}
    results = []
    for call in out.itertuples():
        if call.kind not in KINDS:
            results.append(("No games", "Unknown kind of call."))
        elif call.personId not in people:
            results.append(("Pending", "No game data for this player yet."))
        else:
            results.append(_grade_one(call, people[call.personId], newest))
    out["status"] = [r[0] for r in results]
    out["detail"] = [r[1] for r in results]
    return out


def record(graded: pd.DataFrame) -> list[dict]:
    """One row per kind of call: hits, misses, pending and hit rate (None until graded)."""
    rows = []
    for kind, label in KINDS.items():
        status = graded.loc[graded["kind"] == kind, "status"]
        hits, misses = int((status == "Hit").sum()), int((status == "Miss").sum())
        rows.append({"kind": label, "hits": hits, "misses": misses,
                     "pending": int((status == "Pending").sum()),
                     "hit_rate": hits / (hits + misses) if hits + misses else None})
    return rows
