"""Read an ESPN fantasy basketball league with the espn_api library (GET only).

Public leagues need just the league ID. Private leagues also need the espn_s2 and
SWID cookies, kept in .env as ESPN_S2 and ESPN_SWID.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import requests
from espn_api.basketball import League
from espn_api.basketball.constant import POSITION_MAP, STATS_MAP
from espn_api.requests import espn_requests

from src import season
from src.adapters.base import (
    CACHE_DIR, POSITIONS, LeagueContext, Matchup, Player, Result, ScoringSettings,
    Team, Transaction, load_env, normalize_injury, normalize_team, save_league,
    use_saved_league,
)

TIMEOUT = 10.0
ATTEMPTS = 2
FREE_AGENTS = 150


_seen = threading.local()  # the last HTTP status on this thread. Never any contents.


class _ReadOnlyRequests:
    """Stands in for `requests` inside espn_api.

    The library sets no time limit, so a slow ESPN could freeze the app. This adds
    one, and offers only get(), so the library has no way to write anything.
    """

    @staticmethod
    def get(url, **kwargs):
        kwargs.setdefault("timeout", TIMEOUT)
        response = requests.get(url, **kwargs)
        _seen.status = response.status_code
        return response


espn_requests.requests = _ReadOnlyRequests()

SLOT_NAMES = {"UT": "UTIL"}
STAT_NAMES = {"TO": "TOV"}


def _stat_name(name: str) -> str:
    return STAT_NAMES.get(name, name)


def load_espn_league(league_id: str | int, team_id: str | int | None = None,
                     espn_s2: str | None = None, swid: str | None = None,
                     year: int | None = None, cache_dir: Path = CACHE_DIR,
                     sleep=time.sleep, use_env_cookies: bool = True,
                     fallback_team_id: str | int | None = None) -> Result:
    """Build a LeagueContext. Never raises.

    team_id is the team you picked. fallback_team_id (e.g. from the web address)
    is used only if the SWID doesn't identify you.
    If we can't tell which team is yours, ok is False and data holds
    {"teams": [(team_id, name), ...]} so the screen can ask.
    """
    year = year or season.espn_year()
    try:
        number = int(str(league_id).strip())
        if number <= 0:
            raise ValueError
    except ValueError:
        return Result(ok=False, message="An ESPN league ID is a number. Copy it from the "
                                        "leagueId= part of your league's web address.")
    # A shared website must pass use_env_cookies=False, so visitors never borrow
    # the owner's private ESPN sign-in.
    espn_s2 = (espn_s2 or "").strip() or None
    swid = (swid or "").strip() or None
    typed = bool(espn_s2 or swid)
    if use_env_cookies and not typed:  # never mix typed and saved sign-ins
        load_env()
        espn_s2 = os.environ.get("ESPN_S2", "").strip() or None
        swid = os.environ.get("ESPN_SWID", "").strip() or None
    # A league read with someone's typed sign-in, or on a shared website, is never
    # written to disk: another visitor must not be shown it during an outage.
    cache = None if typed or not use_env_cookies \
        else Path(cache_dir) / f"espn_{number}_{year}.json"

    problem = "ESPN could not be reached."
    _seen.status = None

    def failed(message):
        return Result(ok=False, message=message, data={"http_status": _seen.status})

    for attempt in range(ATTEMPTS):
        try:
            league = League(league_id=number, year=year, espn_s2=espn_s2, swid=swid)
            result = _build(league, number, year, team_id, swid, fallback_team_id)
            if result.ok and cache:
                save_league(result.data, cache)
            return result
        # These two won't fix themselves, so don't retry or show old data.
        except espn_requests.ESPNAccessDenied:
            return failed("ESPN says this league is private. Enter your espn_s2 and SWID, "
                          "or copy fresh ones if you already did.")
        except espn_requests.ESPNInvalidLeague:
            return failed("ESPN couldn't find that league. Double-check the league ID.")
        except requests.Timeout:
            problem = "ESPN took too long to respond."
        except requests.ConnectionError:
            problem = "Couldn't connect to ESPN. Check your internet connection."
        except Exception as error:  # the library can fail in many ways; only show the type
            problem = f"ESPN sent something we couldn't read ({type(error).__name__})."
        if attempt < ATTEMPTS - 1:
            sleep(2.0)
    if cache is None:
        return failed(f"{problem} Try again soon, or use Demo Mode.")
    return use_saved_league(cache, problem)


def _player(raw, year: int, slot: str | None) -> Player:
    def per_game(split):
        averages = (raw.stats.get(f"{year}_{split}") or {}).get("avg") or {}
        return {_stat_name(k): v for k, v in averages.items() if isinstance(v, (int, float))}

    back = getattr(raw, "expected_return_date", None)
    eligible = [p for p in raw.eligibleSlots if p in POSITIONS]
    return Player(
        player_id=str(raw.playerId),
        name=raw.name or f"Unknown player {raw.playerId}",
        nba_team=normalize_team(raw.proTeam),
        positions=eligible,
        # ESPN sends an empty list when a player has no injury status.
        injury_status=normalize_injury(raw.injuryStatus),
        lineup_slot=slot,
        stats=per_game("total"),
        projected_stats=per_game("projected"),
        return_date=back.isoformat() if hasattr(back, "isoformat") else "",
    )


def _find_my_team(league, team_id, swid):
    if team_id is not None:
        return next((t for t in league.teams if str(t.team_id) == str(team_id).strip()), None)
    if swid:  # the SWID cookie is your ESPN member ID
        wanted = swid.strip("{}").lower()
        for team in league.teams:
            for owner in team.owners:
                owner_id = owner.get("id", "") if isinstance(owner, dict) else str(owner)
                if owner_id.strip("{}").lower() == wanted:
                    return team
    return None


def _scoring(settings) -> ScoringSettings:
    kind = {"H2H_CATEGORY": "h2h_categories", "H2H_MOST_CATEGORIES": "h2h_categories",
            "ROTO": "roto"}.get(settings.scoring_type, "points")
    items = settings._raw_scoring_settings.get("scoringItems") or []
    named = [(_stat_name(STATS_MAP.get(str(i.get("statId")), f"STAT{i.get('statId')}")), i)
             for i in items]
    if kind == "points":
        weights = {}
        for name, item in named:
            overrides = list((item.get("pointsOverrides") or {}).values())
            value = item.get("points") or item.get("pointsOverride") \
                or (overrides[0] if overrides else 0)
            if value:
                weights[name] = float(value)
        return ScoringSettings(kind=kind, point_weights=weights)
    return ScoringSettings(kind=kind, categories=[name for name, _ in named],
                           lower_is_better={n for n, i in named if i.get("isReverseItem")})


def _matchup(league, my_team, kind: str) -> Matchup | None:
    for box in league.box_scores():
        sides = {side: getattr(getattr(box, f"{side}_team"), "team_id", getattr(box, f"{side}_team"))
                 for side in ("home", "away")}
        for mine, theirs in (("home", "away"), ("away", "home")):
            if sides[mine] != my_team.team_id or not sides[theirs]:  # 0 means a bye
                continue
            matchup = Matchup(week=league.currentMatchupPeriod,
                              opponent_team_id=str(sides[theirs]))
            if kind == "points":
                matchup.my_score = getattr(box, f"{mine}_score", None)
                matchup.opponent_score = getattr(box, f"{theirs}_score", None)
            else:
                def totals(side):
                    stats = getattr(box, f"{side}_stats", {}) or {}
                    return {_stat_name(k): v.get("value") for k, v in stats.items()}
                matchup.my_categories, matchup.opponent_categories = totals(mine), totals(theirs)
            return matchup
    return None


def _build(league, number: int, year: int, team_id, swid, fallback_team_id=None) -> Result:
    notices: list[str] = []

    def optional(what, action, default):
        """A missing extra shouldn't stop the whole league from loading."""
        try:
            return action()
        except Exception as error:
            notices.append(f"Couldn't load {what} from ESPN ({type(error).__name__}).")
            return default

    mine = _find_my_team(league, team_id, swid)
    if mine is None and team_id is None and fallback_team_id is not None:
        mine = _find_my_team(league, fallback_team_id, None)
        if mine is not None:
            notices.append(f"Showing {mine.team_name}, the team in the web address.")
    if mine is None:
        choices = [(str(t.team_id), t.team_name) for t in league.teams]
        return Result(ok=False, data={"teams": choices}, message="Which team is yours? Pick it "
                      "from the list (or add your ESPN_SWID so we can tell).")

    # The library drops roster slots and add limits, so read those settings ourselves.
    raw = optional("roster settings", lambda: league.espn_request.league_get(
        params={"view": ["mSettings", "mTeam"]}), {})
    raw_settings = raw.get("settings") or {}
    counts = (raw_settings.get("rosterSettings") or {}).get("lineupSlotCounts") or {}
    slots = []
    for slot_id, count in sorted(counts.items(), key=lambda x: int(x[0])):
        name = POSITION_MAP.get(int(slot_id), "")
        slots += [SLOT_NAMES.get(name, name)] * (int(count) if name else 0)

    teams = [Team(str(t.team_id), t.team_name,
                  [_player(p, year, SLOT_NAMES.get(p.lineupSlot, p.lineupSlot) or "BE")
                   for p in t.roster])
             for t in league.teams]
    my_team = next(t for t in teams if t.team_id == str(mine.team_id))

    scoring = _scoring(league.settings)
    acquisition = raw_settings.get("acquisitionSettings") or {}
    raw_team = next((t for t in raw.get("teams") or [] if t.get("id") == mine.team_id), {})

    faab = None
    if league.settings.faab:
        waiver_type = "faab"
        faab = float(league.settings.acquisition_budget - mine.acquisition_budget_spent)
    else:
        waiver_type = "fa" if acquisition.get("acquisitionType") == "FREEAGENCY" else "rolling"

    limit = acquisition.get("matchupAcquisitionLimit")
    adds_left = None  # -1 means unlimited
    if isinstance(limit, (int, float)) and limit >= 0 and raw_team:
        used = ((raw_team.get("transactionCounter") or {}).get("matchupAcquisitionTotals")
                or {}).get(str(league.currentMatchupPeriod), 0)
        adds_left = max(0, int(limit) - int(used))

    matchup = optional("this week's matchup",
                       lambda: _matchup(league, mine, scoring.kind), None)
    pool = optional("free agents", lambda: [
        _player(p, year, None) for p in league.free_agents(size=FREE_AGENTS)], [])

    def moves():
        found = []
        for t in league.transactions():
            if t.status != "EXECUTED":
                continue
            found.append(Transaction(
                kind=t.type, team_id=str(getattr(t.team, "team_id", "")),
                added=[i.player for i in t.items if i.type == "ADD"],
                dropped=[i.player for i in t.items if i.type == "DROP"]))
        return found

    context = LeagueContext(
        platform="espn", league_id=str(number), league_name=league.settings.name,
        season=f"{year - 1}-{str(year)[2:]}", scoring=scoring, roster_slots=slots,
        waiver_type=waiver_type, faab_remaining=faab,
        waiver_priority=raw_team.get("waiverRank"), adds_remaining_this_week=adds_left,
        weekly_add_limit=int(limit) if isinstance(limit, (int, float)) and limit >= 0 else None,
        my_team=my_team, all_teams=teams, current_matchup=matchup, waiver_pool=pool,
        transactions=optional("recent moves", moves, []), notices=notices,
    )
    context.notices += context.problems()
    return Result(ok=True, data=context)
