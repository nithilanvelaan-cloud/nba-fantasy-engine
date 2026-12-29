"""Work out which league a browser tab is showing, and load it (read-only)."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, unquote, urlsplit

from src.adapters.base import Result, run_safely
from src.adapters.espn_adapter import load_espn_league
from src.adapters.sleeper_adapter import load_sleeper_league
from src.adapters.yahoo_adapter import load_yahoo_league


def detect(url: str | None) -> dict | None:
    """{"platform", "league_id", "team_id", "season"} for a league page, else None."""
    try:
        parts = urlsplit(url or "")
        host, path = (parts.hostname or "").lower(), parts.path
        if parts.scheme != "https":
            return None
        if host == "fantasy.espn.com" and path.startswith("/basketball"):
            query = parse_qs(parts.query)
            league = query.get("leagueId", [""])[0]
            if re.fullmatch(r"\d{1,15}", league):
                team = query.get("teamId", [""])[0]
                season = query.get("seasonId", [""])[0]
                return {"platform": "espn", "league_id": league,
                        "team_id": team if re.fullmatch(r"\d{1,4}", team) else None,
                        "season": int(season) if re.fullmatch(r"20\d\d", season) else None}
        elif host == "sleeper.com":
            found = re.match(r"/leagues/(\d{1,25})(/|$)", path)
            if found:
                return {"platform": "sleeper", "league_id": found[1], "team_id": None,
                        "season": None}
        elif host == "basketball.fantasysports.yahoo.com":
            found = re.match(r"/nba/(\d{1,15})(/|$)", path)
            if found:
                return {"platform": "yahoo", "league_id": found[1], "team_id": None,
                        "season": None}
    except ValueError:
        pass
    return None


def _braced(swid: str | None) -> str | None:
    """ESPN wants {XXXX-...}: decoded, with its braces. (espn_s2 is left untouched.)"""
    inner = unquote(swid or "").strip().strip("{}")
    return "{" + inner + "}" if inner else None


def load(found: dict, chosen_team: str | None, espn_s2: str | None, swid: str | None) -> Result:
    """Load the detected league. Never raises.

    chosen_team is a team the user picked from a list, so it wins over everything.
    """
    platform, league_id = found["platform"], found["league_id"]

    def action() -> Result:
        if platform == "espn":
            # use_env_cookies=False: only this browser's sign-in, never written to disk.
            result = load_espn_league(
                league_id, chosen_team, espn_s2=espn_s2,
                swid=_braced(swid), year=found.get("season"), use_env_cookies=False,
                fallback_team_id=found["team_id"])
            if not result.ok and "private" in result.message:
                result.message = ("ESPN refused access to this private league. Sign in at "
                                  "fantasy.espn.com in this Chrome, then press Retry."
                                  if espn_s2 and swid else
                                  "The extension couldn't read your ESPN sign-in. Reload the "
                                  "extension, sign in at fantasy.espn.com, then press Retry.")
            return result
        if platform == "sleeper":
            return load_sleeper_league(None, league_id, roster_id=chosen_team)
        return load_yahoo_league(league_id)

    outer = run_safely(platform.title() if platform != "espn" else "ESPN", action)
    return outer.data if outer.ok else outer
