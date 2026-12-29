"""Sleeper, ESPN, and Yahoo adapters, tested with made-up replies (no internet)."""

import json
import time
from types import SimpleNamespace as NS

import pytest
import requests

from src.adapters import base, espn_adapter, sleeper_adapter, yahoo_adapter

needs_yfpy = pytest.mark.skipif(yahoo_adapter.YahooFantasySportsQuery is object,
                                reason="yfpy needs Python 3.10 or newer")


class Reply:
    def __init__(self, data=None, status=200, text=None):
        self.status_code = status
        self.headers = {}
        self._data = data
        self.text = text if text is not None else json.dumps(data)

    def json(self):
        if self._data is None:
            raise ValueError("not JSON")
        return self._data


@pytest.fixture(autouse=True)
def no_real_secrets_or_network(monkeypatch):
    for module in (espn_adapter, yahoo_adapter):
        monkeypatch.setattr(module, "load_env", lambda: None)
    for name in ("ESPN_S2", "ESPN_SWID", "YAHOO_CONSUMER_KEY", "YAHOO_CONSUMER_SECRET",
                 "YAHOO_REDIRECT_URI"):
        monkeypatch.delenv(name, raising=False)

    def blocked(*args, **kwargs):
        raise AssertionError("A test tried to use the real internet")

    monkeypatch.setattr(requests.Session, "request", blocked)


# ---------------------------------------------------------------------------
# Sleeper
# ---------------------------------------------------------------------------

def sleeper_player(name, team="DEN", positions=("C",), **extra):
    return {"full_name": name, "team": team, "fantasy_positions": list(positions),
            "active": True, **extra}


SLEEPER = {
    "user/hoops": {"user_id": "u1"},
    "state/nba": {"leg": 11, "league_season": "2026"},
    "user/u1/leagues/nba/2026": [{"league_id": "99", "name": "Friends"}],
    "league/99": {
        "name": "Friends", "season": "2026",
        "roster_positions": ["PG", "C", "BN"],
        "scoring_settings": {"pts": 1.0, "to": -1.0, "tpm": 0.5, "bonus_pt_40p": 2.0, "dd": 0},
        "settings": {"waiver_type": 2, "waiver_budget": 100, "reserve_slots": 1},
    },
    "league/99/rosters": [
        {"roster_id": 1, "owner_id": "u1", "players": ["1", "2", "3"], "starters": ["2", "0"],
         "reserve": ["3"], "settings": {"waiver_budget_used": 30, "waiver_position": 4}},
        {"roster_id": 2, "owner_id": "u2", "players": ["4"], "starters": ["4"]},
    ],
    "league/99/users": [{"user_id": "u1", "metadata": {"team_name": "My Squad"}},
                        {"user_id": "u2", "display_name": "Rival"}],
    "league/99/matchups/11": [{"roster_id": 1, "matchup_id": 7, "points": 50.5},
                              {"roster_id": 2, "matchup_id": 7, "points": 61.0}],
    "league/99/transactions/11": [{"type": "free_agent", "status": "complete",
                                   "roster_ids": [2], "adds": {"4": 2}, "drops": None}],
    "players/nba/trending/add": [{"player_id": "6", "count": 9}, {"player_id": "4", "count": 8}],
    "players/nba": {
        "1": sleeper_player("Bench Guy", injury_status="DTD"),
        "2": sleeper_player("Starter Guy", "PHO", ("PG", "SG")),
        "3": sleeper_player("Hurt Guy", injury_status="IR"),
        "4": sleeper_player("Rival Guy"),
        "5": sleeper_player("Famous Free Agent", search_rank=1),
        "6": sleeper_player("Trending Free Agent", search_rank=300),
        "7": sleeper_player("Retired Guy", team=None),
    },
}


@pytest.fixture
def sleeper(monkeypatch, tmp_path):
    """Run the Sleeper adapter against SLEEPER. Edit `replies` to break things."""
    replies, calls = dict(SLEEPER), []

    def fake_get(url, params=None, timeout=None):
        assert timeout, "every request needs a time limit"
        path = url.removeprefix(sleeper_adapter.API + "/")
        calls.append(path)
        reply = replies.get(path, Reply(status=404))
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, Reply) else Reply(reply)

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(base.time, "sleep", lambda s: None)
    monkeypatch.setattr(base.safe_get, "__defaults__", (None, None, 8.0, 3, lambda s: None))

    def load(username="hoops", league_id="99"):
        return sleeper_adapter.load_sleeper_league(
            username, league_id, cache_dir=tmp_path, player_cache=tmp_path / "players.json")

    return NS(load=load, replies=replies, calls=calls)


def test_sleeper_builds_league(sleeper):
    result = sleeper.load()
    assert result.ok, result.message
    league = result.data
    assert league.problems() == []
    assert league.scoring.point_weights == {"PTS": 1, "TOV": -1, "3PM": 0.5, "BONUS_PT_40P": 2}
    assert league.roster_slots == ["PG", "C", "BE", "IR"]
    assert [(p.name, p.lineup_slot) for p in league.my_team.roster] == [
        ("Bench Guy", "BE"), ("Starter Guy", "PG"), ("Hurt Guy", "IR")]
    assert league.my_team.roster[1].nba_team == "PHX"
    assert [p.injury_status for p in league.my_team.roster] == ["QUESTIONABLE", "ACTIVE", "OUT"]
    assert not league.my_team.roster[0].has_stat("PTS")  # blank, not zero
    assert (league.waiver_type, league.faab_remaining, league.waiver_priority) == ("faab", 70, 4)
    assert (league.current_matchup.my_score, league.current_matchup.opponent_score) == (50.5, 61.0)
    assert [p.name for p in league.waiver_pool] == ["Trending Free Agent", "Famous Free Agent"]
    assert league.trending_adds == ["6"]
    assert league.transactions[0].added == ["Rival Guy"]


def test_sleeper_player_list_is_downloaded_once_a_day(sleeper):
    sleeper.load()
    sleeper.load()
    assert sleeper.calls.count("players/nba") == 1


@pytest.mark.parametrize("path, reply, words", [
    ("user/hoops", Reply(None, text="null"), "Sleeper"),
    ("user/hoops", {}, "no user with that name"),
    ("league/99", Reply(status=404), "Double-check"),
    ("league/99/rosters", requests.Timeout(), "took too long"),
])
def test_sleeper_failures_are_messages(sleeper, path, reply, words):
    sleeper.replies[path] = reply
    result = sleeper.load()
    assert not result.ok
    assert words in result.message


def test_sleeper_optional_failure_and_saved_data(sleeper):
    sleeper.replies["league/99/transactions/11"] = Reply(status=500)
    assert sleeper.load().ok
    sleeper.replies["league/99/rosters"] = requests.ConnectionError()
    result = sleeper.load()
    assert result.ok
    assert any("saved data" in n for n in result.data.notices)


def test_sleeper_odd_data_does_not_crash(sleeper):
    sleeper.replies["league/99/rosters"] = ["not a roster"]
    result = sleeper.load()
    assert not result.ok and "ran into a problem" in result.message
    assert not sleeper.load(username="  ").ok
    assert not sleeper.load(league_id="").ok


# ---------------------------------------------------------------------------
# ESPN
# ---------------------------------------------------------------------------

def espn_entry(player_id, name, slot, injury="ACTIVE"):
    return {"playerId": player_id, "lineupSlotId": slot, "playerPoolEntry": {"player": {
        "id": player_id, "fullName": name, "defaultPositionId": 1, "eligibleSlots": [0, 5, 11, 12],
        "proTeamId": 21, "injuryStatus": injury,
        "stats": [{"seasonId": 2027, "id": "002027", "scoringPeriodId": 0, "appliedTotal": 100,
                   "stats": {"0": 200, "11": 30},
                   "averageStats": {"0": 20.0, "11": 3.0}}]}}}


def espn_team(team_id, name, owner, entry):
    return {"id": team_id, "abbrev": name[:3], "name": name, "divisionId": 0, "playoffSeed": 1,
            "rankCalculatedFinal": 0, "owners": [owner], "waiverRank": 2,
            "record": {"overall": {"wins": 1, "losses": 0, "ties": 0,
                                   "pointsFor": 1, "pointsAgainst": 1}},
            "transactionCounter": {"acquisitionBudgetSpent": 15,
                                   "matchupAcquisitionTotals": {"10": 3}},
            "roster": {"entries": [entry]}}


def espn_league(scoring_type="H2H_POINTS"):
    def side(team_id, total, points):
        return {"teamId": team_id, "totalPoints": total, "totalPointsLive": points,
                "cumulativeScore": {"wins": 1, "losses": 0, "ties": 0,
                                    "scoreByStat": {"0": {"score": total, "result": "WIN"}}}}

    return {
        "seasonId": 2027, "scoringPeriodId": 60,
        "status": {"currentMatchupPeriod": 10, "firstScoringPeriod": 1,
                   "finalScoringPeriod": 170, "previousSeasons": []},
        "members": [{"id": "{ME}"}, {"id": "{THEM}"}],
        "settings": {
            "name": "Office League", "size": 2,
            "scheduleSettings": {"matchupPeriodCount": 20, "matchupPeriods": {},
                                 "playoffTeamCount": 4, "playoffSeedingRule": "H2H"},
            "tradeSettings": {"vetoVotesRequired": 4}, "draftSettings": {"keeperCount": 0},
            "scoringSettings": {
                "scoringType": scoring_type, "matchupTieRule": "NONE",
                "playoffMatchupTieRule": "NONE",
                "scoringItems": [{"statId": 0, "points": 1.0},
                                 {"statId": 11, "points": -2.0, "isReverseItem": True}]},
            "acquisitionSettings": {"isUsingAcquisitionBudget": True, "acquisitionBudget": 100,
                                    "matchupAcquisitionLimit": 7},
            "rosterSettings": {"lineupSlotCounts": {"0": 1, "11": 1, "12": 2, "13": 1, "14": 0}},
        },
        "teams": [espn_team(1, "Alpha", "{ME}", espn_entry(11, "My Star", 0, [])),
                  espn_team(2, "Bravo", "{THEM}", espn_entry(22, "Their Star", 11, "OUT"))],
        "schedule": [{"matchupPeriodId": 10, "winner": "UNDECIDED",
                      "home": side(2, 300, 310.5), "away": side(1, 280, 290.0)}],
    }


@pytest.fixture
def espn(monkeypatch, tmp_path):
    state = NS(league=espn_league(), status=200, error=None, calls=0)

    def fake_get(url, params=None, headers=None, cookies=None, timeout=None):
        assert timeout, "every request needs a time limit"
        state.calls += 1
        if state.error:
            raise state.error
        if state.status != 200:
            return Reply({}, status=state.status)
        view = (params or {}).get("view")
        if view == "proTeamSchedules_wl":
            return Reply({"settings": {"proTeams": []}})
        if url.endswith("/players"):
            return Reply([{"id": 11, "fullName": "My Star"}, {"id": 33, "fullName": "Free Man"}])
        if view == "mDraftDetail":
            return Reply({"draftDetail": {}})
        if view == "kona_player_info":
            return Reply({"players": [{"player": espn_entry(33, "Free Man", 0)
                                       ["playerPoolEntry"]["player"]}]})
        if view == "mTransactions2":
            return Reply({"transactions": [{
                "teamId": 2, "type": "FREEAGENT", "status": "EXECUTED", "scoringPeriodId": 60,
                "items": [{"type": "ADD", "playerId": 33}]}]})
        return Reply(state.league)

    monkeypatch.setattr(requests, "get", fake_get)

    def load(league_id="555", **kwargs):
        return espn_adapter.load_espn_league(league_id, cache_dir=tmp_path,
                                             sleep=lambda s: None, **kwargs)

    state.load = load
    return state


def test_espn_builds_points_league(espn):
    result = espn.load(team_id=1)
    assert result.ok, result.message
    league = result.data
    assert league.problems() == []
    assert not [n for n in league.notices if "Couldn't load" in n]
    assert league.scoring.point_weights == {"PTS": 1.0, "TOV": -2.0}
    assert league.roster_slots == ["PG", "UTIL", "BE", "BE", "IR"]
    mine = league.my_team.roster[0]
    assert (mine.name, mine.nba_team, mine.positions, mine.lineup_slot) == (
        "My Star", "PHX", ["PG"], "PG")
    assert (mine.stat("PTS"), mine.stat("TOV"), mine.injury_status) == (20.0, 3.0, "ACTIVE")
    assert (league.faab_remaining, league.adds_remaining_this_week, league.waiver_priority) == (
        85, 4, 2)
    assert (league.current_matchup.opponent_team_id, league.current_matchup.my_score,
            league.current_matchup.opponent_score) == ("2", 290.0, 310.5)
    assert [p.name for p in league.waiver_pool] == ["Free Man"]
    assert league.transactions[0].added == ["Free Man"]


def test_espn_category_league_and_swid(espn):
    espn.league = espn_league("H2H_CATEGORY")
    result = espn.load(espn_s2="cookie", swid="{ME}")
    assert result.ok, result.message
    league = result.data
    assert league.my_team.name == "Alpha"
    assert league.scoring.categories == ["PTS", "TOV"]
    assert league.scoring.lower_is_better == {"TOV"}
    assert league.current_matchup.my_categories == {"PTS": 280}


def test_espn_asks_which_team(espn):
    result = espn.load()
    assert not result.ok
    assert result.data["teams"] == [("1", "Alpha"), ("2", "Bravo")]


@pytest.mark.parametrize("status, words", [(401, "private"), (404, "Double-check")])
def test_espn_permanent_errors(espn, status, words):
    espn.status = status
    result = espn.load(team_id=1)
    assert not result.ok and words in result.message


def test_espn_outage_uses_saved_league(espn):
    espn.error = requests.Timeout()
    result = espn.load(team_id=1)
    assert not result.ok and "took too long" in result.message and espn.calls == 2
    espn.error = None
    fresh = espn.load(team_id=1).data
    espn.error = requests.ConnectionError()
    saved = espn.load(team_id=1)
    assert saved.ok and saved.from_cache and "out of date" in saved.message
    assert saved.data.my_team == fresh.my_team
    assert saved.data.scoring == fresh.scoring


def test_espn_bad_league_id(espn):
    assert not espn.load("abc").ok
    assert espn.calls == 0


# ---------------------------------------------------------------------------
# Yahoo
# ---------------------------------------------------------------------------

@pytest.fixture
def yahoo_keys(monkeypatch, tmp_path):
    monkeypatch.setenv("YAHOO_CONSUMER_KEY", "key")
    monkeypatch.setenv("YAHOO_CONSUMER_SECRET", "secret")
    token_file = tmp_path / "token.json"
    token_file.write_text(json.dumps({"access_token": "a", "refresh_token": "r", "guid": None,
                                      "token_type": "bearer", "token_time": time.time()}))
    return token_file


def yahoo_session(monkeypatch, reply):
    """Make the real yfpy code talk to a fake Yahoo. Returns the list of requests."""
    calls = []

    def fake_get(url, params=None, timeout=None):
        assert timeout
        calls.append(url)
        if isinstance(reply, Exception):
            raise reply
        return reply

    real = yahoo_adapter._ReadOnlyQuery._authenticate

    def authenticate(self):
        real(self)
        self.oauth.session = NS(get=fake_get)

    monkeypatch.setattr(yahoo_adapter._ReadOnlyQuery, "_authenticate", authenticate)
    return calls


@needs_yfpy
def test_yahoo_not_set_up(tmp_path):
    for result in (yahoo_adapter.load_yahoo_league("1", cache_dir=tmp_path),
                   yahoo_adapter.yahoo_login_url()):
        assert not result.ok
        assert "https://sports.yahoo.com/developer/access/" in result.message
    assert not yahoo_adapter.load_yahoo_league("abc").ok


@needs_yfpy
def test_yahoo_keys_but_not_signed_in(yahoo_keys, tmp_path):
    result = yahoo_adapter.load_yahoo_league("1", token_file=tmp_path / "none.json")
    assert not result.ok and "yahoo-login" in result.message


def test_yahoo_asks_for_read_only(yahoo_keys):
    url = yahoo_adapter.yahoo_login_url().data
    assert "scope=fspt-r" in url and "secret" not in url


@needs_yfpy
@pytest.mark.parametrize("reply", [
    Reply({"error": {"description": "Forbidden"}}, status=403),
    Reply({"error": {"description": "additional_authorization_required"}}, status=401),
])
def test_yahoo_unapproved_is_asked_once(monkeypatch, yahoo_keys, tmp_path, reply):
    calls = yahoo_session(monkeypatch, reply)
    result = yahoo_adapter.load_yahoo_league("1", token_file=yahoo_keys, cache_dir=tmp_path)
    assert not result.ok
    assert "https://sports.yahoo.com/developer/access/" in result.message
    assert len(calls) == 1


@needs_yfpy
@pytest.mark.parametrize("reply, words", [
    (Reply({}, status=500), "server trouble"),
    (Reply({}, status=999), "too many requests"),
    (requests.Timeout(), "took too long"),
    (Reply(None, text="<html>"), "couldn't read"),
])
def test_yahoo_outages(monkeypatch, yahoo_keys, tmp_path, reply, words):
    calls = yahoo_session(monkeypatch, reply)
    result = yahoo_adapter.load_yahoo_league("1", token_file=yahoo_keys, cache_dir=tmp_path)
    assert not result.ok and words in result.message
    assert len(calls) == 1


def test_yahoo_login_refused_once(monkeypatch, yahoo_keys, tmp_path):
    calls = []

    def fake_post(url, **kwargs):
        calls.append(url)
        return Reply({"error": "additional_authorization_required"}, status=400)

    monkeypatch.setattr(requests, "post", fake_post)
    result = yahoo_adapter.yahoo_finish_login("code", token_file=tmp_path / "t.json")
    assert not result.ok and "developer/access" in result.message
    assert calls == [yahoo_adapter.TOKEN_URL]


def test_yahoo_login_saves_private_token_and_refreshes(monkeypatch, yahoo_keys, tmp_path):
    monkeypatch.setattr(requests, "post", lambda url, **kw: Reply(
        {"access_token": "new", "refresh_token": "r2", "token_type": "bearer"}))
    path = tmp_path / "t.json"
    assert yahoo_adapter.yahoo_finish_login("code", token_file=path).ok
    assert path.stat().st_mode & 0o777 == 0o600
    assert "secret" not in path.read_text()

    old = {**json.loads(path.read_text()), "access_token": "old", "token_time": 0}
    path.write_text(json.dumps(old))
    assert yahoo_adapter._current_token(path)["access_token"] == "new"


class FakeYahooQuery:
    """Returns objects shaped like yfpy's."""

    def get_league_key(self):
        return "428.l.1"

    def get_league_metadata(self):
        return NS(name=b"Yahoo Pals", current_week=10, season=2026)

    def get_league_settings(self):
        stats = [NS(stat_id=12, enabled=1), NS(stat_id=19, enabled=1),
                 NS(stat_id=4, enabled=1, is_only_display_stat=1)]
        return NS(scoring_type="head", uses_faab=1, max_weekly_adds=4,
                  stat_categories=NS(stats=stats),
                  roster_positions=[NS(position="PG", count=1), NS(position="Util", count=1),
                                    NS(position="BN", count=1), NS(position="IL", count=1)])

    def get_league_teams(self):
        return [NS(team_id=1, name=b"Mine", is_owned_by_current_login=1, faab_balance=40,
                   waiver_priority=3, roster_adds_value=1),
                NS(team_id=2, name=b"Theirs")]

    def _player(self, pid, **extra):
        return NS(player_id=pid, full_name=f"Player {pid}", editorial_team_abbr="GS",
                  eligible_positions=["PG", "G", "Util"], **extra)

    def get_team_roster_player_stats(self, team_id):
        stats = [NS(stat_id=0, value=10), NS(stat_id=12, value=250), NS(stat_id=5, value=".480")]
        return [self._player(int(team_id), stats=stats)]

    def query(self, url, keys):
        if "/roster;date=2026-12-28/" in url:
            team_id = int(url.split(".t.")[1].split("/")[0])
            return [self._player(team_id, selected_position_value="Util", status="INJ")]
        stats = [NS(stat_id=12, value="-")]
        return {"player": self._player(9, stats=stats)}  # yfpy doesn't list a single item

    def get_league_scoreboard_by_week(self, week):
        def team(team_id, points):
            return NS(team_id=team_id, team_stats={"stats": [
                {"stat": {"stat_id": "12", "value": points}}]})
        return NS(matchups=[NS(teams=[team(1, "100"), team(2, "90")])])

    def get_league_transactions(self):
        return [NS(type="add", players=[NS(full_name="Player 9", transaction_data=NS(
            type="add", destination_team_key="428.l.1.t.2"))])]


@needs_yfpy
def test_yahoo_builds_league(monkeypatch, yahoo_keys, tmp_path):
    monkeypatch.setattr(yahoo_adapter, "_make_query", lambda *a: FakeYahooQuery())
    result = yahoo_adapter.load_yahoo_league(
        "1", token_file=yahoo_keys, cache_dir=tmp_path,
        today=__import__("datetime").date(2026, 12, 28))
    assert result.ok, result.message
    league = result.data
    assert league.problems() == []
    assert not [n for n in league.notices if "Couldn't load" in n]
    assert league.league_name == "Yahoo Pals"
    assert league.scoring.categories == ["PTS", "TOV"]
    assert league.scoring.lower_is_better == {"TOV"}
    assert league.roster_slots == ["PG", "UTIL", "BE", "IR"]
    player = league.my_team.roster[0]
    assert (player.nba_team, player.lineup_slot, player.injury_status, player.positions) == (
        "GSW", "UTIL", "OUT", ["PG"])
    assert (player.stat("PTS"), player.stat("FG%")) == (25.0, 0.48)
    assert (league.faab_remaining, league.adds_remaining_this_week) == (40, 3)
    assert league.current_matchup.opponent_categories == {"PTS": 90}
    assert [p.name for p in league.waiver_pool] == ["Player 9"]
    assert not league.waiver_pool[0].has_stat("PTS")
    assert league.transactions[0].team_id == "2"



def test_espn_typed_cookies_are_never_written_to_disk(espn, tmp_path, monkeypatch):
    monkeypatch.setenv("ESPN_S2", "owners-own")
    for options in ({"espn_s2": "visitor-secret", "swid": "{ME}"},
                    {"use_env_cookies": False}):
        assert espn.load(team_id=1, **options).ok
    assert not list(tmp_path.iterdir())
    espn.error = requests.ConnectionError()
    failed = espn.load(team_id=1, espn_s2="visitor-secret", swid="{ME}")
    assert not failed.ok and "visitor-secret" not in failed.message
