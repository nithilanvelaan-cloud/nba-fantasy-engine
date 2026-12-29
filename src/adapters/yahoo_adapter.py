"""Read a Yahoo fantasy basketball league with the yfpy library.

READ-ONLY: we ask for the read-only scope (fspt-r) and every league request is a
GET. The one POST in this whole project is _request_token() below: Yahoo only
hands out a login token that way. It cannot change a team.

We do the login ourselves because the libraries would otherwise stop to wait for
typed input, retry a refused request, or quit the whole program.
"""

from __future__ import annotations

import json
import os
import time
from datetime import date
from pathlib import Path
from urllib.parse import urlencode

import requests

try:
    from yfpy.query import YahooFantasySportsQuery
except ImportError:  # not installed on Python 3.9: everything except Yahoo still works
    YahooFantasySportsQuery = object

from src.adapters.base import (
    CACHE_DIR, POSITIONS, ROOT, LeagueContext, Matchup, Player, Result, ScoringSettings,
    Team, Transaction, load_env, normalize_injury, normalize_team, save_league,
    use_saved_league,
)

API = "https://fantasysports.yahooapis.com/fantasy/v2"
AUTHORIZE_URL = "https://api.login.yahoo.com/oauth2/request_auth"
TOKEN_URL = "https://api.login.yahoo.com/oauth2/get_token"
APPROVAL_URL = "https://sports.yahoo.com/developer/access/"
SCOPE = "fspt-r"  # read-only. Never change this to fspt-w.
TOKEN_FILE = ROOT / "data" / "yahoo_token.json"
TIMEOUT = 10.0
FREE_AGENT_PAGES = 6  # 25 players each

APPROVAL_MESSAGE = (f"Yahoo hasn't approved this app to read fantasy data. Request access at "
                    f"{APPROVAL_URL}, wait for Yahoo's approval, then sign in again.")
SETUP_MESSAGE = (
    "Yahoo isn't set up yet:\n"
    f"1. Request fantasy API access at {APPROVAL_URL} (Yahoo approves it by hand; "
    "ask for read-only).\n"
    "2. Put your app's key and secret in .env as YAHOO_CONSUMER_KEY and "
    "YAHOO_CONSUMER_SECRET.\n"
    "3. Run: .venv/bin/python -m src.try_league yahoo-login")
NO_YFPY_MESSAGE = ("Yahoo leagues need Python 3.10 or newer. Install Python 3.12 from "
                   "python.org, delete the .venv folder, then run the starter again.")

# Yahoo's stat numbers for basketball.
STAT_IDS = {"0": "GP", "2": "MIN", "3": "FGA", "4": "FGM", "5": "FG%", "6": "FTA", "7": "FTM",
            "8": "FT%", "9": "3PA", "10": "3PM", "11": "3PT%", "12": "PTS", "13": "OREB",
            "14": "DREB", "15": "REB", "16": "AST", "17": "STL", "18": "BLK", "19": "TOV",
            "27": "DD", "28": "TD"}
PERCENTAGES = {"FG%", "FT%", "3PT%"}
SLOT_NAMES = {"Util": "UTIL", "BN": "BE", "IL": "IR", "IL+": "IR"}
LOWER_IS_BETTER = {"TOV"}


class YahooProblem(Exception):
    """A plain-English failure. temporary=True means saved data is a fair stand-in."""

    def __init__(self, message: str, temporary: bool = False):
        super().__init__(message)
        self.temporary = temporary


# ---------------------------------------------------------------------------
# Signing in
# ---------------------------------------------------------------------------

def _keys() -> tuple[str, str]:
    load_env()
    key = (os.environ.get("YAHOO_CONSUMER_KEY") or "").strip()
    secret = (os.environ.get("YAHOO_CONSUMER_SECRET") or "").strip()
    if not key or not secret:
        raise YahooProblem(SETUP_MESSAGE)
    return key, secret


def _redirect_uri() -> str:
    return (os.environ.get("YAHOO_REDIRECT_URI") or "oob").strip()


def _needs_approval(response) -> bool:
    return response.status_code == 403 or "additional_authorization_required" in (response.text or "")


def _request_token(fields: dict) -> dict:
    """Trade a sign-in code (or refresh token) for an access token. Tried once only."""
    key, secret = _keys()
    try:
        response = requests.post(TOKEN_URL, data={"redirect_uri": _redirect_uri(), **fields},
                                 auth=(key, secret), timeout=TIMEOUT)
    except requests.RequestException:
        raise YahooProblem("Couldn't reach Yahoo to sign in.", temporary=True)
    if _needs_approval(response):
        raise YahooProblem(APPROVAL_MESSAGE)
    if response.status_code >= 500 or response.status_code == 429:
        raise YahooProblem("Yahoo's sign-in is having trouble right now.", temporary=True)
    try:
        data = response.json()
        return {"access_token": data["access_token"],
                "refresh_token": data.get("refresh_token") or fields["refresh_token"],
                "token_type": data.get("token_type", "bearer"),
                "guid": data.get("xoauth_yahoo_guid"),
                "token_time": time.time()}
    except (ValueError, KeyError, TypeError, AttributeError):
        raise YahooProblem("Yahoo didn't accept the sign-in. Check your key and secret, then run "
                           "the yahoo-login command again.")


def _save_token(token: dict, path: Path) -> None:
    """Keep the login on this computer only, readable by you alone."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(token, file)
    except OSError:
        raise YahooProblem("Signed in, but couldn't save the login on this computer.")


def yahoo_login_url() -> Result:
    """The page where you approve read-only access."""
    try:
        key, _ = _keys()
    except YahooProblem as problem:
        return Result(ok=False, message=str(problem))
    query = urlencode({"client_id": key, "redirect_uri": _redirect_uri(),
                       "response_type": "code", "scope": SCOPE})
    return Result(ok=True, data=f"{AUTHORIZE_URL}?{query}")


def yahoo_finish_login(code: str, token_file: Path = TOKEN_FILE) -> Result:
    code = str(code or "").strip()
    if not code:
        return Result(ok=False, message="Paste the code Yahoo showed you.")
    try:
        _save_token(_request_token({"grant_type": "authorization_code", "code": code}), token_file)
    except YahooProblem as problem:
        return Result(ok=False, message=str(problem))
    return Result(ok=True, message="Signed in to Yahoo (read-only).")


def _current_token(token_file: Path) -> dict:
    key, secret = _keys()
    try:
        token = json.loads(token_file.read_text(encoding="utf-8"))
        age = time.time() - float(token["token_time"])
        refresh = token["refresh_token"]
    except (OSError, ValueError, KeyError, TypeError):
        raise YahooProblem(SETUP_MESSAGE)
    if age > 3000:  # tokens last an hour
        token = _request_token({"grant_type": "refresh_token", "refresh_token": refresh})
        _save_token(token, token_file)
    return {**token, "consumer_key": key, "consumer_secret": secret}


# ---------------------------------------------------------------------------
# Reading data
# ---------------------------------------------------------------------------

class _ReadOnlyQuery(YahooFantasySportsQuery):
    """yfpy, but each request is one GET with a time limit and no retry loop."""

    def get_response(self, url: str):
        try:
            response = self.oauth.session.get(url, params={"format": "json"}, timeout=TIMEOUT)
        except requests.Timeout:
            raise YahooProblem("Yahoo took too long to respond.", temporary=True)
        except requests.RequestException:
            raise YahooProblem("Couldn't connect to Yahoo.", temporary=True)
        status = response.status_code
        if _needs_approval(response):
            raise YahooProblem(APPROVAL_MESSAGE)
        if status == 401:
            raise YahooProblem("Your Yahoo sign-in expired. Run the yahoo-login command again.")
        if status in (429, 999):
            raise YahooProblem("Yahoo is getting too many requests right now.", temporary=True)
        if status >= 500:
            raise YahooProblem("Yahoo is having server trouble right now.", temporary=True)
        if status != 200:
            raise YahooProblem(f"Yahoo didn't accept the request (code {status}). "
                               "Double-check the league ID.")
        try:
            if not response.json().get("fantasy_content"):
                raise ValueError
        except (ValueError, AttributeError):
            raise YahooProblem("Yahoo sent back data we couldn't read.", temporary=True)
        return response


def _make_query(league_id: str, token: dict):
    return _ReadOnlyQuery(league_id=league_id, game_code="nba", yahoo_access_token_json=token,
                          env_var_fallback=False, browser_callback=False, retries=0)


def _get(obj, key, default=None):
    """Read a field from a yfpy object or a plain dict."""
    if isinstance(obj, dict):
        value = obj.get(key)
    else:
        value = getattr(obj, key, None)
        if value is None:
            value = (getattr(obj, "_extracted_data", None) or {}).get(key)
    return default if value is None else value


def _text(value) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value or "")


def _items(value, key: str) -> list:
    """yfpy returns one item on its own, not in a list. Always give back a list."""
    if not value:
        return []
    values = value if isinstance(value, list) else [value]
    return [_get(v, key, v) if isinstance(v, dict) else v for v in values]


def _number(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _stat_values(stats) -> dict[str, float]:
    found = {}
    for stat in _items(stats, "stat"):
        name = STAT_IDS.get(str(_get(stat, "stat_id")))
        value = _number(_get(stat, "value"))  # "-" means no value
        if name and value is not None:
            found[name] = value
    return found


def _averages(season_totals: dict[str, float]) -> dict[str, float]:
    """Yahoo gives season totals. Turn them into per-game averages."""
    games = season_totals.get("GP")
    if not games:
        return {}
    return {name: value if name in PERCENTAGES else round(value / games, 3)
            for name, value in season_totals.items() if name != "GP"}


def _player(raw, slot: str | None, stats: dict) -> Player:
    eligible = [_get(p, "position", p) for p in _items(_get(raw, "eligible_positions"), "position")]
    player_id = str(_get(raw, "player_id", ""))
    return Player(
        player_id=player_id,
        name=_text(_get(raw, "full_name")) or f"Unknown player {player_id}",
        nba_team=normalize_team(_get(raw, "editorial_team_abbr")),
        positions=[p for p in eligible if p in POSITIONS],
        injury_status=normalize_injury(_get(raw, "status", "")),
        lineup_slot=slot,
        stats=stats,
    )


def _scoring(settings) -> ScoringSettings:
    enabled = {}
    for stat in _items(_get(_get(settings, "stat_categories"), "stats"), "stat"):
        stat_id = str(_get(stat, "stat_id"))
        if _get(stat, "enabled", 1) and not _get(stat, "is_only_display_stat", 0):
            enabled[stat_id] = STAT_IDS.get(stat_id) or str(_get(stat, "display_name", stat_id))
    kind = {"roto": "roto", "point": "points",
            "headpoint": "points"}.get(_get(settings, "scoring_type"), "h2h_categories")
    if kind == "points":
        weights = {}
        for stat in _items(_get(_get(settings, "stat_modifiers"), "stats"), "stat"):
            stat_id = str(_get(stat, "stat_id"))
            value = _number(_get(stat, "value"))
            if value:
                weights[STAT_IDS.get(stat_id, enabled.get(stat_id, stat_id))] = value
        return ScoringSettings(kind=kind, point_weights=weights)
    categories = list(enabled.values())
    return ScoringSettings(kind=kind, categories=categories,
                           lower_is_better=LOWER_IS_BETTER & set(categories))


def load_yahoo_league(league_id: str | int, token_file: Path = TOKEN_FILE,
                      cache_dir: Path = CACHE_DIR, today: date | None = None) -> Result:
    """Build a LeagueContext. Never raises."""
    number = str(league_id or "").strip()
    if not number.isdigit():
        return Result(ok=False, message="A Yahoo league ID is a number. It's the number after "
                                        "/nba/ in your league's web address.")
    if YahooFantasySportsQuery is object:
        return Result(ok=False, message=NO_YFPY_MESSAGE)
    cache = Path(cache_dir) / f"yahoo_{number}.json"
    try:
        query = _make_query(number, _current_token(token_file))
        result = _build(query, number, today or date.today())
        if result.ok:
            save_league(result.data, cache)
        return result
    except YahooProblem as problem:
        if problem.temporary:
            return use_saved_league(cache, str(problem))
        return Result(ok=False, message=str(problem))
    except (Exception, SystemExit) as error:  # yfpy calls sys.exit() on some mistakes
        return use_saved_league(cache, f"Yahoo sent something we couldn't read "
                                       f"({type(error).__name__}).")


def _build(query, number: str, today: date) -> Result:
    notices: list[str] = []

    def optional(what, action, default):
        try:
            return action()
        except YahooProblem as problem:
            if not problem.temporary:
                raise  # approval or sign-in trouble affects everything
            notices.append(f"Couldn't load {what}. {problem}")
        except Exception as error:
            notices.append(f"Couldn't load {what} from Yahoo ({type(error).__name__}).")
        return default

    query.league_key = query.get_league_key()  # look it up once, not before every request
    meta = query.get_league_metadata()
    settings = query.get_league_settings()
    raw_teams = _items(query.get_league_teams(), "team")
    mine = next((t for t in raw_teams if _get(t, "is_owned_by_current_login")), None)
    if mine is None:
        return Result(ok=False, message="The Yahoo account you signed in with has no team "
                                        "in this league.")
    week = int(_get(meta, "current_week", 0) or 0)

    slots = []
    for slot in _items(_get(settings, "roster_positions"), "roster_position"):
        name = str(_get(slot, "position", ""))
        slots += [SLOT_NAMES.get(name, name)] * int(_get(slot, "count", 0))

    teams = []
    for raw in raw_teams:
        team_id = str(_get(raw, "team_id"))
        base = f"{API}/team/{query.league_key}.t.{team_id}/roster"
        players = _items(query.query(f"{base};date={today.isoformat()}/players",
                                     ["team", "roster", "0", "players"]), "player")
        stats = optional("player averages", lambda: {
            str(_get(p, "player_id")): _averages(_stat_values(_get(p, "stats")))
            for p in _items(query.get_team_roster_player_stats(team_id), "player")}, {})
        roster = []
        for p in players:
            slot = str(_get(p, "selected_position_value", "") or "BN")
            roster.append(_player(p, SLOT_NAMES.get(slot, slot),
                                  stats.get(str(_get(p, "player_id")), {})))
        teams.append(Team(team_id, _text(_get(raw, "name")) or f"Team {team_id}", roster))
    my_team = next(t for t in teams if t.team_id == str(_get(mine, "team_id")))

    scoring = _scoring(settings)

    def this_matchup():
        for game in _items(query.get_league_scoreboard_by_week(week).matchups, "matchup"):
            sides = {str(_get(t, "team_id")): t for t in _items(_get(game, "teams"), "team")}
            if my_team.team_id not in sides or len(sides) != 2:
                continue
            other = next(i for i in sides if i != my_team.team_id)
            found = Matchup(week=week, opponent_team_id=other)
            if scoring.kind == "points":
                found.my_score = _number(_get(sides[my_team.team_id], "points"))
                found.opponent_score = _number(_get(sides[other], "points"))
            else:
                def totals(team):
                    values = _stat_values(_get(_get(team, "team_stats"), "stats"))
                    return {k: v for k, v in values.items() if k in scoring.categories}
                found.my_categories = totals(sides[my_team.team_id])
                found.opponent_categories = totals(sides[other])
            return found
        return None

    def free_agents():
        pool = []
        for page in range(FREE_AGENT_PAGES):
            url = (f"{API}/league/{query.league_key}/players;status=A;sort=AR;"
                   f"start={page * 25};count=25/stats")
            found = _items(query.query(url, ["league", "players"]), "player")
            pool += [_player(p, None, _averages(_stat_values(_get(p, "stats")))) for p in found]
            if len(found) < 25:
                break
        return pool

    def moves():
        found = []
        for move in _items(query.get_league_transactions(), "transaction")[:25]:
            added, dropped, team_key = [], [], ""
            for p in _items(_get(move, "players"), "player"):
                data = _get(p, "transaction_data")
                data = data[0] if isinstance(data, list) else data
                name = _text(_get(p, "full_name"))
                if _get(data, "type") == "drop":
                    dropped.append(name)
                    team_key = team_key or str(_get(data, "source_team_key", ""))
                else:
                    added.append(name)
                    team_key = str(_get(data, "destination_team_key", "")) or team_key
            found.append(Transaction(str(_get(move, "type", "move")),
                                     team_key.rsplit(".t.", 1)[-1], added, dropped))
        return found

    matchup = optional("this week's matchup", this_matchup, None) if week else None
    pool = optional("free agents", free_agents, [])
    transactions = optional("recent moves", moves, [])

    uses_faab = bool(_get(settings, "uses_faab", 0))
    limit = _number(_get(settings, "max_weekly_adds"))
    used = _number(_get(mine, "roster_adds_value"))
    adds_left = max(0, int(limit - used)) if limit is not None and used is not None else None

    league = LeagueContext(
        platform="yahoo", league_id=number,
        league_name=_text(_get(meta, "name")) or "Yahoo league",
        season=str(_get(meta, "season", "")), scoring=scoring, roster_slots=slots,
        waiver_type="faab" if uses_faab else "rolling",
        faab_remaining=_number(_get(mine, "faab_balance")) if uses_faab else None,
        waiver_priority=_get(mine, "waiver_priority"),
        adds_remaining_this_week=adds_left,
        weekly_add_limit=int(limit) if limit is not None else None,
        my_team=my_team, all_teams=teams, current_matchup=matchup, waiver_pool=pool,
        transactions=transactions, notices=list(dict.fromkeys(notices)),
    )
    league.notices += league.problems()
    return Result(ok=True, data=league)
