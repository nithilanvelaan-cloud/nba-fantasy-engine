"""Who is missing from a team's rotation, and who benefits.

Works from box scores, so it also sees teammates nobody in the league rosters.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.factors.form import usage

ROTATION_MINUTES = 15.0
ROTATION_WINDOW = 10      # look at the team's last 10 games
ROTATION_APPEARANCES = 3
ABSENCE_WINDOW = 5        # out longer than this = already in everyone's numbers
STAR_USAGE, STARTER_MINUTES = 24.0, 24.0
STAR_BOOST, STARTER_BOOST = 0.05, 0.025
SAME_POSITION, OTHER_POSITION = 1.3, 0.7
WOWY_MIN_GAMES = 3        # games needed both with and without the teammate
WOWY_SHRINK = 8
WOWY_RANGE = (-0.05, 0.12)
INFERRED_WEIGHT = 0.5     # half credit when we only guess they're out
MAX_SIGNAL = 0.12


@dataclass
class Mate:
    key: str
    name: str
    group: str | None
    minutes: float
    usage: float
    games: frozenset


def rotation(team: str, team_games: list, rosters: dict, logs: dict, positions: dict) -> list[Mate]:
    """Regular players whose most recent game was for this team."""
    window = set(team_games[-ROTATION_WINDOW:])
    found = []
    for key in rosters.get(team, ()):
        rows = logs.get(key)
        if rows is None:
            continue
        mine = rows[rows["team"] == team]
        if len(mine) < ROTATION_APPEARANCES:
            continue
        played = frozenset(mine["gameId"])
        minutes = float(mine["minutes"].mean())
        if minutes < ROTATION_MINUTES or len(played & window) < ROTATION_APPEARANCES:
            continue
        found.append(Mate(key, mine["name"].iloc[-1], positions.get(key), minutes,
                          usage(mine), played))
    return found


def missing(mates: list[Mate], team_games: list, reported_out: set, listed: set,
            infer: bool = True) -> dict[str, float]:
    """{teammate: how sure we are} for key players who will miss the next game.

    Reported Out or Doubtful = 1.0. Otherwise, a player no league lists who sat
    out the team's last game is probably still out (INFERRED_WEIGHT).
    """
    recent = set(team_games[-ABSENCE_WINDOW:])
    out = {}
    for mate in mates:
        if mate.usage < STAR_USAGE and mate.minutes < STARTER_MINUTES:
            continue  # not a key player
        if not recent & mate.games:
            continue
        if mate.key in reported_out:
            out[mate.key] = 1.0
        elif infer and mate.key not in listed and team_games[-1] not in mate.games:
            out[mate.key] = INFERRED_WEIGHT
    return out


def with_without(rows: pd.DataFrame, team: str, mate: Mate) -> float | None:
    """How much better this player has done when the teammate sat, shrunk for small samples."""
    mine = rows[rows["team"] == team]
    sat = ~mine["gameId"].isin(mate.games)
    without, overall = mine[sat], mine["production"].mean()
    if len(without) < WOWY_MIN_GAMES or len(mine) - len(without) < WOWY_MIN_GAMES or overall <= 0:
        return None
    change = without["production"].mean() / overall - 1
    change *= len(without) / (len(without) + WOWY_SHRINK)
    return float(max(WOWY_RANGE[0], min(WOWY_RANGE[1], change)))


def role_boost(mate: Mate, group: str | None) -> float:
    """Fallback estimate when there aren't enough games to measure."""
    boost = STAR_BOOST if mate.usage >= STAR_USAGE else STARTER_BOOST
    if group and mate.group:
        boost *= SAME_POSITION if group == mate.group else OTHER_POSITION
    return boost


def teammate_boost(rows: pd.DataFrame, team: str, group: str | None, mates: list[Mate],
                   out: dict[str, float]) -> tuple[float, list[str]]:
    """(combined boost, plain-English reasons)."""
    total, reasons = 0.0, []
    for mate in mates:
        if mate.key not in out:
            continue
        measured = with_without(rows, team, mate)
        how = "measured with/without" if measured is not None else "estimated"
        value = measured if measured is not None else role_boost(mate, group)
        total += value * out[mate.key]
        guess = ", missed last game" if out[mate.key] < 1 else ""
        reasons.append(f"{mate.name} ({how} {value:+.0%}{guess})")
    return max(WOWY_RANGE[0], min(MAX_SIGNAL, total)), reasons
