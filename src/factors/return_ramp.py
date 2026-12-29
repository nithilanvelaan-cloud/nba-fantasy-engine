"""First game back: a player returning from a multi-week absence is usually on a
minute limit, so don't project a full night yet.
"""

from __future__ import annotations

from datetime import date

LONG_GAP_DAYS = 14   # "multi-week"
MIN_MISSED = 5       # and the team really did play without them
MIN_MINUTES = 15.0   # bench players who sit for coach's reasons don't count
# Trim by games already played since returning: 0 means this is the first one back.
TRIMS = (0.18, 0.11, 0.05)


def games_since_return(played: list[str], team_dates: list[str], next_game: str) -> int | None:
    """Games played since the latest multi-week absence. 0 = not back yet.

    played: the dates this player appeared, oldest first. team_dates: the dates
    their team has played. None means there was no such absence.
    """
    if not played or not team_dates:
        return None

    def absence(after: str, before: str) -> bool:
        missed = sum(after < d < before for d in team_dates)
        return missed >= MIN_MISSED \
            and (date.fromisoformat(before) - date.fromisoformat(after)).days >= LONG_GAP_DAYS

    if absence(played[-1], next_game):
        return 0
    for index in range(len(played) - 1, 0, -1):
        if absence(played[index - 1], played[index]):
            return len(played) - index
    # Out from opening night until their first game.
    missed = [d for d in team_dates if d < played[0]]
    if len(missed) >= MIN_MISSED \
            and (date.fromisoformat(played[0]) - date.fromisoformat(missed[0])).days >= LONG_GAP_DAYS:
        return len(played)
    return None


def trim(since: int | None, games_ahead: int = 0) -> float:
    """games_ahead: unplayed team games before the one being projected."""
    if since is None:
        return 0.0
    index = since + max(0, games_ahead)
    return TRIMS[index] if index < len(TRIMS) else 0.0
