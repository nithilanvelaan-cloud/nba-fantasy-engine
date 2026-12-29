"""Per-game stats for every player, with small samples pulled toward average.

    python -m src.advisor.player_stats   # rebuild data/recent_shooting.csv

The league's own averages win. Anything it doesn't send (Sleeper sends none) is
filled from this season's game logs, matched by player name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src import season
from src.adapters.base import LeagueContext, Player
from src.factors.game_data import DATA_DIR, position_group
from src.player_matcher import match_player, normalize_name

COUNTING = ["MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "3PM", "3PA", "FGM", "FGA",
            "FTM", "FTA", "OREB", "DREB", "DD", "TD"]
LOG_COLUMNS = {"minutes": "MIN", "pts": "PTS", "reb": "REB", "ast": "AST", "stl": "STL",
               "blk": "BLK", "tov": "TOV", "fg3m": "3PM", "fga": "FGA", "fta": "FTA",
               "oreb": "OREB"}
TYPICAL_FT_PCT = 0.78     # only used to estimate makes when a file has none
LOW_CONFIDENCE_GAMES = 5  # fewer games than this = "Low confidence"
SHRINK_GAMES = 5          # 2 games count 29%, 4 count 44%, 20 count 80%

SHOTS_FILE = DATA_DIR / "training_shots.csv"
SHOOTING_FILE = DATA_DIR / "recent_shooting.csv"
SHOOTING_WINDOW = 10      # each player's last 10 games
SHOOTING_MIN_GAMES, SHOOTING_MIN_SHOTS = 5, 40


@dataclass
class PlayerStats:
    games: int | None               # None = we don't know
    raw: dict[str, float] = field(default_factory=dict)     # as played
    shrunk: dict[str, float] = field(default_factory=dict)  # used for rankings
    estimated: bool = False         # makes were estimated, not counted

    @property
    def low_confidence(self) -> bool:
        return self.games is None or self.games < LOW_CONFIDENCE_GAMES


def log_averages(games: pd.DataFrame) -> dict[str, dict]:
    """{normalized name: per-game averages plus "GP" and "estimated"}."""
    if games is None or games.empty:
        return {}
    frame = games.reindex(columns=list(games.columns.union(["fgm", "ftm"]))).copy()
    missing = frame["fgm"].isna() | frame["ftm"].isna()
    ftm = frame["ftm"].astype(float).fillna(frame["fta"] * TYPICAL_FT_PCT)
    fgm = frame["fgm"].astype(float).fillna(
        ((frame["pts"] - frame["fg3m"] - ftm) / 2).clip(lower=0))
    frame["FTM"], frame["FGM"], frame["estimated"] = ftm, fgm.clip(upper=frame["fga"]), missing
    frame = frame.rename(columns=LOG_COLUMNS)
    frame["DREB"] = frame["REB"] - frame["OREB"]
    tens = (frame[["PTS", "REB", "AST", "STL", "BLK"]] >= 10).sum(axis=1)
    frame["DD"], frame["TD"] = (tens >= 2).astype(float), (tens >= 3).astype(float)
    columns = [c for c in COUNTING if c in frame]

    out: dict[str, dict] = {}
    for _, rows in frame.groupby("personId", sort=False):
        name = normalize_name(rows["name"].iloc[-1])
        averages = {c: float(rows[c].mean()) for c in columns}
        averages.update(GP=len(rows), estimated=bool(rows["estimated"].any()))
        out[name] = None if name in out else averages  # two namesakes: trust neither
    return out


def _find(name: str, logs: dict) -> dict | None:
    key = normalize_name(name)
    if key not in logs:
        key = match_player(name, logs).name
    return logs.get(key)


def raw_stats(player: Player, logs: dict) -> PlayerStats:
    """League averages first, game logs for whatever is missing."""
    log = _find(player.name, logs)
    raw = {k: float(log[k]) for k in COUNTING if k in log} if log else {}
    estimated = bool(log and log["estimated"])
    theirs = {k: player.stat(k) for k in COUNTING if player.has_stat(k)}
    for makes, tries, pct in (("FGM", "FGA", "FG%"), ("FTM", "FTA", "FT%")):
        if makes not in theirs and tries in theirs and player.has_stat(pct):
            theirs[makes] = theirs[tries] * player.stat(pct)
    if "FGM" in theirs and "FTM" in theirs:
        estimated = False
    raw.update(theirs)
    games = log["GP"] if log else (0 if logs else None)
    if player.has_stat("GP"):
        games = int(player.stat("GP"))
    return PlayerStats(games=games, raw=raw, estimated=estimated)


def _group(player: Player) -> str:
    return next((g for g in map(position_group, player.positions) if g), "F")


def league_stats(league: LeagueContext, games: pd.DataFrame) -> dict[str, PlayerStats]:
    """Every rostered and waiver player, keyed by player_id."""
    logs = log_averages(games)
    players = [p for t in league.all_teams for p in t.roster] + league.waiver_pool
    stats = {p.player_id: raw_stats(p, logs) for p in players}

    # What a typical player at each position does (from players with enough games).
    solid = [(_group(p), stats[p.player_id].raw) for p in players
             if not stats[p.player_id].low_confidence and stats[p.player_id].raw]

    def average(rows: list[dict]) -> dict[str, float]:
        return {k: sum(r.get(k, 0.0) for r in rows) / len(rows)
                for k in COUNTING if any(k in r for r in rows)} if rows else {}

    overall = average([r for _, r in solid])
    typical = {g: average([r for group, r in solid if group == g]) or overall
               for g in ("G", "F", "C")}

    for player in players:
        mine = stats[player.player_id]
        if mine.games is None:  # unknown sample: don't adjust, just flag it
            mine.shrunk = dict(mine.raw)
            continue
        base = typical[_group(player)]
        weight = mine.games / (mine.games + SHRINK_GAMES) if mine.raw else 0.0
        if not base:
            mine.shrunk = dict(mine.raw)
            continue
        mine.shrunk = {k: weight * mine.raw.get(k, base.get(k, 0.0))
                       + (1 - weight) * base.get(k, mine.raw.get(k, 0.0))
                       for k in set(mine.raw) | set(base)}
    return stats


# --- Shooting luck (actual points vs. our shot model's xPTS) ---

def summarize_shooting(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per player over their last games. scored comes from xpts.score_shots."""
    rows = []
    for person, shots in scored.groupby("personId"):
        ordered = sorted(shots["gameId"].unique())
        recent = ordered[-SHOOTING_WINDOW:]
        earlier = shots[shots["gameId"].isin(ordered[:-SHOOTING_WINDOW])]
        shots = shots[shots["gameId"].isin(recent)]
        rows.append({"name": str(shots["playerNameI"].iloc[-1]),
                     "team": str(shots["teamTricode"].iloc[-1]), "personId": int(person),
                     "games": len(recent), "shots": len(shots),
                     "points": int(shots["points"].sum()),
                     "xpts": round(float(shots["xpts"].sum()), 1),
                     "earlier_games": len(ordered) - len(recent),
                     "earlier_xpts": round(float(earlier["xpts"].sum()), 1)})
    return pd.DataFrame(rows)


def load_shooting(league: LeagueContext, games: pd.DataFrame,
                  path: Path = SHOOTING_FILE) -> dict[str, dict]:
    """{player_id: {"points", "xpts", "games"}}. Empty if there's no saved file."""
    try:
        saved = pd.read_csv(path)
        by_person = {}
        for r in saved.itertuples():
            if r.games < SHOOTING_MIN_GAMES or r.shots < SHOOTING_MIN_SHOTS:
                continue
            entry = {"points": r.points, "xpts": r.xpts, "games": r.games}
            before = getattr(r, "earlier_games", 0)
            if before >= SHOOTING_MIN_GAMES:  # is shot quality itself rising?
                entry["xpts_trend"] = r.xpts / r.games - r.earlier_xpts / before
            by_person[int(r.personId)] = entry
        ids: dict[str, int | None] = {}
        for person, name in games.drop_duplicates("personId")[["personId", "name"]].values:
            key = normalize_name(name)
            ids[key] = None if key in ids else int(person)
    except (OSError, ValueError, AttributeError, KeyError):
        return {}
    out = {}
    for player in [p for t in league.all_teams for p in t.roster] + league.waiver_pool:
        key = normalize_name(player.name)
        if key not in ids:
            key = match_player(player.name, ids).name
        if ids.get(key) in by_person:
            out[player.player_id] = by_person[ids[key]]
    return out


def main() -> None:
    from src.xpts import load_model, score_shots

    model = load_model()
    if not model.ok:
        raise SystemExit(model.message)
    try:
        shots = pd.read_csv(SHOTS_FILE, dtype={"gameId": str})
    except OSError:
        raise SystemExit("No shot data. Run: python -m src.fetch_training_data")
    shots = shots[shots["gameId"].str.startswith(season.prefix())]
    table = summarize_shooting(score_shots(shots, model.data))
    table.to_csv(SHOOTING_FILE, index=False)
    print(f"Saved recent shooting for {len(table)} players to {SHOOTING_FILE}")


if __name__ == "__main__":
    main()
