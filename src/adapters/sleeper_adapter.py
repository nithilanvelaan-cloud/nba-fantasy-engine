"""Read a Sleeper NBA league. Sleeper needs no password, and we only ever GET.

Sleeper's documented API has no per-game player stats, so Player.stats stays
empty here. Missing is not the same as zero: use Player.has_stat() to check.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from urllib.parse import quote

from src import season as seasons
from src.adapters.base import (
    CACHE_DIR, POSITIONS, ROOT, LeagueContext, Matchup, Player, Result, ScoringSettings,
    Team, Transaction, normalize_injury, normalize_team, run_safely, safe_get,
)

API = "https://api.sleeper.app/v1"
PLAYER_CACHE = ROOT / "data" / "player_cache.json"
DAY = 24 * 60 * 60
WAIVER_POOL_SIZE = 200

# Sleeper's names for the stats we know. Anything else keeps Sleeper's own name.
STAT_NAMES = {"pts": "PTS", "reb": "REB", "ast": "AST", "stl": "STL", "blk": "BLK",
              "to": "TOV", "tpm": "3PM", "tpa": "3PA", "fgm": "FGM", "fga": "FGA",
              "ftm": "FTM", "fta": "FTA", "oreb": "OREB", "dreb": "DREB",
              "dd": "DD", "td": "TD", "fgmi": "FGMI", "ftmi": "FTMI", "tpmi": "3PMI"}
SLOT_NAMES = {"BN": "BE", "IR": "IR", "UTIL": "UTIL"}


def _get(path: str, cache_dir: Path, cache_name: str, params: dict | None = None) -> Result:
    return safe_get(f"{API}/{path}", "Sleeper", params=params, cache_file=cache_dir / cache_name)


def _clean_id(value: object) -> str:
    """Only letters and numbers, so an ID can't change the web address or file path."""
    return re.sub(r"[^A-Za-z0-9]", "", str(value or ""))


def list_leagues(username: str, season: str | None = None,
                 cache_dir: Path = CACHE_DIR) -> Result:
    """Find a username's NBA leagues. data = {"user_id", "leagues": [...]}."""
    name = str(username or "").strip()
    if not name:
        return Result(ok=False, message="Type your Sleeper username first.")
    safe_name = quote(name, safe="")

    user = _get(f"user/{safe_name}", cache_dir, f"sleeper_user_{_clean_id(name).lower()}.json")
    if not user.ok:
        return user
    # Sleeper answers "null" (not an error) for a username that doesn't exist.
    if not isinstance(user.data, dict) or not user.data.get("user_id"):
        return Result(ok=False, message="Sleeper has no user with that name. Check the spelling.")
    user_id = _clean_id(user.data["user_id"])

    if season is None:
        state = _get("state/nba", cache_dir, "sleeper_state.json")
        if not state.ok:
            return state
        season = str((state.data or {}).get("league_season") or seasons.start_year())

    found = _get(f"user/{user_id}/leagues/nba/{_clean_id(season)}", cache_dir,
                 f"sleeper_leagues_{user_id}_{_clean_id(season)}.json")
    if not found.ok:
        return found
    leagues = [{"league_id": str(x["league_id"]), "name": x.get("name") or "Unnamed league"}
               for x in found.data or [] if isinstance(x, dict) and x.get("league_id")]
    if not leagues:
        return Result(ok=False, message=f"No NBA leagues found for that username in {season}.")
    return Result(ok=True, data={"user_id": user_id, "leagues": leagues},
                  message=user.message or found.message)


def _player_map(cache_dir: Path, cache_file: Path) -> Result:
    """Sleeper's full player list. It is large, so download it at most once a day."""
    try:
        if time.time() - cache_file.stat().st_mtime < DAY:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                return Result(ok=True, data=data)
    except (OSError, ValueError):
        pass  # missing or damaged: download a fresh copy
    return safe_get(f"{API}/players/nba", "Sleeper", cache_file=cache_file, timeout=30)


def _player(player_id: str, info: dict, slot: str | None) -> Player:
    info = info or {}
    name = info.get("full_name") or " ".join(
        x for x in (info.get("first_name"), info.get("last_name")) if x)
    eligible = info.get("fantasy_positions") or [info.get("position")]
    return Player(
        player_id=player_id,
        name=name or f"Unknown player {player_id}",
        nba_team=normalize_team(info.get("team")),
        positions=[p for p in eligible if p in POSITIONS],
        injury_status=normalize_injury(info.get("injury_status")),
        lineup_slot=slot,
    )


def _roster(raw: dict, starting_slots: list[str], players: dict) -> list[Player]:
    """Sleeper lists starters in the same order as the league's starting slots."""
    starters = [str(x) for x in raw.get("starters") or []]
    slot_of = {pid: starting_slots[i] for i, pid in enumerate(starters)
               if i < len(starting_slots) and pid != "0"}  # "0" is an empty slot
    reserve = {str(x) for x in raw.get("reserve") or []}
    return [_player(pid, players.get(pid), slot_of.get(pid, "IR" if pid in reserve else "BE"))
            for pid in dict.fromkeys(str(x) for key in ("players", "reserve", "taxi")
                                     for x in raw.get(key) or [])]


def load_sleeper_league(username: str, league_id: str, season: str | None = None,
                        cache_dir: Path = CACHE_DIR,
                        player_cache: Path = PLAYER_CACHE,
                        roster_id: str | None = None) -> Result:
    """Build a LeagueContext for one of this user's leagues. Never raises.

    With username=None, roster_id says which team is yours. If it doesn't match,
    ok is False and data holds {"teams": [(roster_id, name), ...]} to choose from.
    """
    result = run_safely("Sleeper", lambda: _load(username, _clean_id(league_id), season,
                                                 cache_dir, player_cache, roster_id))
    return result.data if result.ok else result


def _load(username, league_id, season, cache_dir, player_cache, roster_id) -> Result:
    if not league_id:
        return Result(ok=False, message="Pick a Sleeper league first.")
    user_id, notices = None, []
    if username is not None:
        mine = list_leagues(username, season, cache_dir)
        if not mine.ok:
            return mine
        user_id = mine.data["user_id"]
        notices = [mine.message] if mine.message else []

    def fetch(path, name, required=True, params=None):
        result = _get(path, cache_dir, f"sleeper_{league_id}_{name}.json", params)
        if result.message:
            notices.append(result.message if result.ok
                           else f"Couldn't load {name}. {result.message}")
        if required and not result.ok:
            raise _Stop(result)
        return result.data if result.ok else None

    try:
        info = fetch(f"league/{league_id}", "league")
        rosters = fetch(f"league/{league_id}/rosters", "rosters")
        users = fetch(f"league/{league_id}/users", "users", required=False) or []
        if not isinstance(info, dict) or not isinstance(rosters, list) or not rosters:
            return Result(ok=False, message="Sleeper couldn't find that league. "
                                            "Double-check the league ID.")
        if info.get("sport") not in (None, "nba"):
            return Result(ok=False, message="That Sleeper league isn't a basketball league.")
        names = {str(u.get("user_id")): ((u.get("metadata") or {}).get("team_name")
                                         or u.get("display_name")) for u in users}

        def team_name(raw):
            return names.get(str(raw.get("owner_id"))) or f"Team {raw.get('roster_id')}"

        # Ask which team before the big player download, so the question is quick.
        if username is None and str(roster_id) not in {str(r.get("roster_id")) for r in rosters}:
            return Result(ok=False, message="Which team is yours?", data={"teams": [
                (str(r.get("roster_id")), team_name(r)) for r in rosters]})
        state = _get("state/nba", cache_dir, "sleeper_state.json").data or {}
        players_result = _player_map(cache_dir, player_cache)
        if not players_result.ok:
            return players_result
        players = players_result.data
        if players_result.message:
            notices.append(players_result.message)

        week = int(state.get("leg") or state.get("week") or 0)
        matchups = transactions = []
        if week:
            matchups = fetch(f"league/{league_id}/matchups/{week}", "matchups",
                             required=False) or []
            transactions = fetch(f"league/{league_id}/transactions/{week}", "transactions",
                                 required=False) or []
        trending = fetch("players/nba/trending/add", "trending", required=False,
                         params={"limit": 50}) or []
    except _Stop as stop:
        return stop.result

    settings = info.get("settings") or {}
    slots = [SLOT_NAMES.get(s, s) for s in info.get("roster_positions") or []]
    starting_slots = [s for s in slots if s not in ("BE", "IR")]
    slots += ["IR"] * max(0, int(settings.get("reserve_slots") or 0) - slots.count("IR"))

    teams, my_team, my_roster = [], None, None
    for raw in rosters:
        team = Team(str(raw.get("roster_id")), team_name(raw),
                    _roster(raw, starting_slots, players))
        teams.append(team)
        owners = [str(raw.get("owner_id")), *map(str, raw.get("co_owners") or [])]
        if (user_id in owners) if username is not None else team.team_id == str(roster_id):
            my_team, my_roster = team, raw
    if my_team is None:
        return Result(ok=False, message="That username doesn't own a team in this league.")

    weights = {STAT_NAMES.get(k, k.upper()): float(v)
               for k, v in (info.get("scoring_settings") or {}).items() if v}
    scoring = ScoringSettings(kind="points", point_weights=weights)

    # Sleeper: waiver_type 2 means bidding with a budget (FAAB).
    is_faab = settings.get("waiver_type") == 2
    mine_settings = my_roster.get("settings") or {}
    faab = None
    if is_faab and settings.get("waiver_budget") is not None:
        faab = float(settings["waiver_budget"]) - float(mine_settings.get("waiver_budget_used") or 0)

    matchup = None
    by_roster = {str(m.get("roster_id")): m for m in matchups}
    me = by_roster.get(my_team.team_id)
    if me and me.get("matchup_id") is not None:
        for roster_id, other in by_roster.items():
            if roster_id != my_team.team_id and other.get("matchup_id") == me["matchup_id"]:
                matchup = Matchup(week=week, opponent_team_id=roster_id,
                                  my_score=me.get("points"), opponent_score=other.get("points"))

    def names_of(moves):
        return [_player(str(pid), players.get(str(pid)), None).name for pid in moves or {}]

    moves = [Transaction(kind=str(t.get("type") or "move"),
                         team_id=str((t.get("roster_ids") or [""])[0]),
                         added=names_of(t.get("adds")), dropped=names_of(t.get("drops")))
             for t in transactions if t.get("status") == "complete"]

    rostered = {p.player_id for t in teams for p in t.roster}
    hot = [str(x.get("player_id")) for x in trending if isinstance(x, dict)]
    hot_rank = {pid: i for i, pid in enumerate(hot)}
    free = [pid for pid, p in players.items()
            if pid not in rostered and isinstance(p, dict) and p.get("active") and p.get("team")]
    free.sort(key=lambda pid: (hot_rank.get(pid, len(hot)),
                               players[pid].get("search_rank") or 10**9))

    notices.append("Sleeper doesn't share player averages, so stats are blank for now.")
    notices.append("Sleeper doesn't tell us your weekly add limit. Check it in the app.")
    league = LeagueContext(
        platform="sleeper", league_id=league_id,
        league_name=info.get("name") or "Sleeper league",
        season=str(info.get("season") or season or ""),
        scoring=scoring, roster_slots=slots,
        waiver_type="faab" if is_faab else "rolling",
        faab_remaining=faab,
        waiver_priority=mine_settings.get("waiver_position"),
        my_team=my_team, all_teams=teams, current_matchup=matchup,
        waiver_pool=[_player(pid, players[pid], None) for pid in free[:WAIVER_POOL_SIZE]],
        notices=list(dict.fromkeys(notices)),
        transactions=moves,
        trending_adds=[pid for pid in hot if pid not in rostered],
    )
    league.notices += league.problems()
    return Result(ok=True, data=league, message=players_result.message)


class _Stop(Exception):
    """Carries a failed Result out of a required request."""

    def __init__(self, result: Result):
        super().__init__(result.message)
        self.result = result
