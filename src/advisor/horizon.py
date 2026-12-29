"""The long view: rest-of-season (ROS) value and the fantasy playoffs.

    this week   what a player adds before Sunday
    ROS         (value above replacement) x (games left, playoff games counted extra)

Fantasy playoffs are fantasy weeks 19-22. Week 1 is the week of opening night, and
the All-Star break counts as one long week, which is how the fantasy sites do it.
A "light night" has 6 NBA games or fewer, when your player is most likely to
actually get into the lineup.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

PLAYOFF_WEEKS = (19, 20, 21, 22)
LIGHT_SLATE = 6      # NBA games in a day, or fewer = a light night
PLAYOFF_BONUS = 1.0  # a playoff game counts this much extra (so, double)
LIGHT_BONUS = 0.5    # and a light-night playoff game this much more
ALL_STAR_GAP = 4     # this many days with no games in February = the break


@dataclass
class TeamSchedule:
    games_left: int = 0
    playoff_games: int = 0
    playoff_light: int = 0


@dataclass
class Outlook:
    """One player's short-term and long-term worth."""
    per_game: float       # season value per game (projection-blended if few games)
    games_left: int
    playoff_games: int
    playoff_light: int    # playoff games on light nights
    ros_value: float      # above replacement, over the rest of the season
    playoff_value: float  # above replacement, playoff weeks only

    @property
    def weighted_games(self) -> float:
        return weighted_games(self.games_left, self.playoff_games, self.playoff_light)


def weighted_games(games_left: int, playoff_games: int, playoff_light: int) -> float:
    return games_left + PLAYOFF_BONUS * playoff_games + LIGHT_BONUS * playoff_light


def _monday(day: date) -> date:
    return day - timedelta(day.weekday())


def fantasy_weeks(schedule: pd.DataFrame) -> dict[int, tuple[date, date]]:
    """{week number: (first day, last day)} for the season in this schedule."""
    if schedule.empty:
        return {}
    days = sorted({date.fromisoformat(d) for d in schedule["date"]})
    # The All-Star break is February's LONGEST gap. The week after it joins the one before.
    gaps = [(after - before, after) for before, after in zip(days, days[1:])
            if before.month == 2 and (after - before).days > ALL_STAR_GAP
            and _monday(before) != _monday(after)]
    merged = {_monday(max(gaps)[1])} if gaps else set()
    weeks: dict[int, tuple[date, date]] = {}
    number, monday = 0, _monday(days[0])
    while monday <= days[-1]:
        end = monday + timedelta(6)
        if monday in merged and number:
            weeks[number] = (weeks[number][0], end)
        else:
            number += 1
            weeks[number] = (monday, end)
        monday += timedelta(7)
    return weeks


def playoff_window(schedule: pd.DataFrame) -> tuple[date, date] | None:
    weeks = fantasy_weeks(schedule)
    found = [weeks[w] for w in PLAYOFF_WEEKS if w in weeks]
    return (found[0][0], found[-1][1]) if found else None


def light_days(schedule: pd.DataFrame) -> set[str]:
    if schedule.empty:
        return set()
    counts = schedule["date"].value_counts()
    return set(counts[counts <= LIGHT_SLATE].index)


class SeasonOutlook:
    """Counts each NBA team's remaining and playoff games once."""

    def __init__(self, schedule: pd.DataFrame, as_of: date):
        self.as_of = as_of
        self.window = playoff_window(schedule)
        self.light = light_days(schedule)
        self.dates: dict[str, list[str]] = {}
        ahead = schedule[(schedule["date"] >= as_of.isoformat())
                         & ~schedule["final"].astype(bool)] if not schedule.empty else schedule
        for game in ahead.itertuples():
            for team in (game.home, game.away):
                self.dates.setdefault(team, []).append(game.date)

    def team(self, team: str, not_before: str = "") -> TeamSchedule:
        """not_before: skip games before an expected injury return."""
        dates = [d for d in self.dates.get(team, []) if d >= not_before]
        if self.window:
            start, end = (d.isoformat() for d in self.window)
            playoffs = [d for d in dates if start <= d <= end]
        else:
            playoffs = []
        return TeamSchedule(len(dates), len(playoffs), sum(d in self.light for d in playoffs))

    def averages(self) -> TeamSchedule:
        """The typical NBA team, for judging whether a schedule is good or bad."""
        teams = [self.team(t) for t in self.dates]
        if not teams:
            return TeamSchedule()
        return TeamSchedule(*(round(sum(getattr(t, f) for t in teams) / len(teams), 1)
                              for f in ("games_left", "playoff_games", "playoff_light")))

    def outlook(self, team: str, per_game: float, replacement: float,
                not_before: str = "") -> Outlook:
        s = self.team(team, not_before)
        above = per_game - replacement
        # Below replacement, a busy schedule earns nothing: you'd stream the spot.
        ros = above * weighted_games(s.games_left, s.playoff_games, s.playoff_light) \
            if above > 0 else above
        playoff = above * (s.playoff_games + LIGHT_BONUS * s.playoff_light) if above > 0 else above
        return Outlook(per_game, s.games_left, s.playoff_games, s.playoff_light,
                       round(ros, 2), round(playoff, 2))
