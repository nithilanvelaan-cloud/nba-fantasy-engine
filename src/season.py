"""Which NBA season is it? Worked out from today's date, so nothing needs editing
when a new season starts.

A season is named for the year it starts. From October 1 we're in the new one;
January to September belongs to the season that started the autumn before.
"""

from __future__ import annotations

from datetime import date

ROLLOVER_MONTH = 10


def today() -> date:  # one place to get the date, so tests can pin it
    return date.today()


def start_year(day: date | None = None) -> int:
    day = day or today()
    return day.year if day.month >= ROLLOVER_MONTH else day.year - 1


def label(day: date | None = None) -> str:
    """'2026-27'."""
    year = start_year(day)
    return f"{year}-{(year + 1) % 100:02d}"


def prefix(day: date | None = None) -> str:
    """Regular-season game IDs start with this: '00226' for 2026-27."""
    return f"002{start_year(day) % 100:02d}"


def espn_year(day: date | None = None) -> int:
    """ESPN names a season by the year it ends: 2027 is 2026-27."""
    return start_year(day) + 1
