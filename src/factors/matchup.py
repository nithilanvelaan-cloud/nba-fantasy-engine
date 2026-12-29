"""Opponent strength: defense, pace, defense by position, and blowout risk."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

TEAM_SHRINK = 10        # games; early ratings are pulled toward average
DVP_SHRINK = 15
BLOWOUT_GAP = 8.0       # net-rating points per 100 possessions
BLOWOUT_PER_POINT, BLOWOUT_CAP = 0.002, 0.025
BLOWOUT_B2B = 1.3
STARTER_MINUTES = 26.0
GROUP_NAMES = {"G": "guards", "F": "forwards", "C": "centers"}


@dataclass
class TeamRating:
    defense: float  # points allowed per 100 possessions
    pace: float     # possessions per 48 minutes
    net: float      # scoring margin per 100 possessions
    games: int


def team_ratings(team_games: pd.DataFrame) -> dict[str, TeamRating]:
    ratings = {}
    for name, rows in team_games.groupby("team"):
        poss, minutes = rows["game_poss"].sum(), rows["minutes"].sum()
        if poss > 0 and minutes > 0:
            ratings[name] = TeamRating(
                float(100 * rows["allowed"].sum() / poss), float(240 * poss / minutes),
                float(100 * (rows["pts"].sum() - rows["allowed"].sum()) / poss), len(rows))
    return ratings


def position_defense(games: pd.DataFrame) -> dict[tuple[str, str], float]:
    """{(defending team, group): +0.05 if that group does 5% better than usual there}.

    Measured per minute, and compared with how the team does against everyone, so
    it doesn't repeat the overall defense factor.
    """
    known = games[games["group"].notna()]
    if known.empty:
        return {}
    by_group = known.groupby("group")[["production", "minutes"]].sum()
    league = by_group["production"] / by_group["minutes"]
    known = known.assign(expected=known["group"].map(league) * known["minutes"])
    cells = known.groupby(["opp", "group"]).agg(
        production=("production", "sum"), expected=("expected", "sum"),
        games=("gameId", "nunique"))
    overall = known.groupby("opp")[["production", "expected"]].sum()
    out = {}
    for (team, group), cell in cells.iterrows():
        base = overall.loc[team, "production"] / overall.loc[team, "expected"]
        if cell["expected"] > 0 and base > 0:
            ratio = cell["production"] / cell["expected"] / base - 1
            out[(team, group)] = float(ratio * cell["games"] / (cell["games"] + DVP_SHRINK))
    return out


def averages(ratings: dict[str, TeamRating]) -> tuple[float, float]:
    """League average (defense, pace)."""
    count = len(ratings)
    return (sum(r.defense for r in ratings.values()) / count,
            sum(r.pace for r in ratings.values()) / count)


def shrink(value: float, games: int) -> float:
    return value * games / (games + TEAM_SHRINK)


def blowout_risk(mine: TeamRating | None, theirs: TeamRating | None, minutes: float,
                 back_to_back: bool) -> tuple[float, float]:
    """(penalty as a negative number, net-rating gap). Starters only."""
    if mine is None or theirs is None:
        return 0.0, 0.0
    gap = abs(shrink(mine.net, mine.games) - shrink(theirs.net, theirs.games))
    if gap <= BLOWOUT_GAP or minutes < STARTER_MINUTES:
        return 0.0, gap
    penalty = BLOWOUT_PER_POINT * (gap - BLOWOUT_GAP) * (BLOWOUT_B2B if back_to_back else 1.0)
    return -min(BLOWOUT_CAP, penalty), gap
