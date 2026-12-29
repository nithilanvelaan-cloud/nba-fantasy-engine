"""No test here uses the internet. Website replies are faked with monkeypatch."""
import inspect
import re
from pathlib import Path

import pytest
import requests

from src.adapters import base
from src.adapters.base import Player, run_safely, safe_get
from src.adapters.demo_adapter import NINE_CATEGORIES, ROSTER_SLOTS, load_demo_league
from src.factors.game_data import GAMES_FILE, load_games
from src.player_matcher import normalize_name

URL = "https://example.test/league"


class FakeResponse:
    def __init__(self, status=200, data=None, headers=None):
        self.status_code, self._data, self.headers = status, data, headers or {}

    def json(self):
        if isinstance(self._data, Exception):
            raise self._data
        return self._data


@pytest.fixture
def web(monkeypatch):
    """Queue fake replies; the last one repeats. Records the number of calls."""
    class Web:
        replies, calls, waits = [], 0, []

        def get(self, url, params=None, timeout=None):
            assert timeout, "every request needs a timeout"
            reply = self.replies[min(self.calls, len(self.replies) - 1)]
            self.calls += 1
            if isinstance(reply, Exception):
                raise reply
            return reply

        def fetch(self, *replies, **kwargs):
            self.replies, self.calls, self.waits = list(replies), 0, []
            return safe_get(URL, "Sleeper", sleep=self.waits.append, **kwargs)

    fake = Web()
    monkeypatch.setattr(base.requests, "get", fake.get)
    return fake


# --- Demo league -----------------------------------------------------------

@pytest.mark.parametrize("kind", ["points", "h2h_categories"])
def test_demo_league_is_complete(kind):
    league = load_demo_league(kind)
    assert league.problems() == []
    assert league.is_demo and "sample data" in league.notices[0]
    assert league.scoring.kind == kind
    assert league.adds_remaining_this_week == 3 and league.faab_remaining == 63
    assert league.my_team in league.all_teams and len(league.all_teams) == 6
    assert len(league.waiver_pool) == 20


def test_demo_scoring_modes_differ():
    points, cats = load_demo_league("points"), load_demo_league("h2h_categories")
    assert points.scoring.point_weights["TOV"] < 0
    assert points.current_matchup.my_score > 0 and points.current_matchup.opponent_score > 0
    assert cats.scoring.categories == NINE_CATEGORIES
    assert cats.scoring.lower_is_better == {"TOV"}
    for totals in (cats.current_matchup.my_categories, cats.current_matchup.opponent_categories):
        assert set(totals) == set(NINE_CATEGORIES)
        assert 0 < totals["FG%"] < 1 and 0 < totals["FT%"] < 1


def test_demo_rosters_are_legal():
    league = load_demo_league()
    everyone = [p for t in league.all_teams for p in t.roster] + league.waiver_pool
    assert len({p.name for p in everyone}) == len(everyone)
    assert len({p.player_id for p in everyone}) == len(everyone)
    for team in league.all_teams:
        assert [p.lineup_slot for p in team.roster] == ROSTER_SLOTS[:len(team.roster)]
        assert all(p.can_play(p.lineup_slot) for p in team.roster)
        assert all(p.injury_status == "OUT" for p in team.roster if p.lineup_slot == "IR")
    assert all(p.lineup_slot is None for p in league.waiver_pool)


def test_unknown_demo_scoring_falls_back():
    league = load_demo_league("banana")
    assert league.scoring.kind == "points" and len(league.notices) == 2


def test_each_demo_load_is_independent():
    load_demo_league().my_team.roster.clear()
    assert load_demo_league().my_team.roster


def test_problems_are_reported():
    league = load_demo_league()
    league.scoring.point_weights = {}
    league.all_teams = league.all_teams[1:]
    assert len(league.problems()) == 2


def test_missing_stats_do_not_crash():
    player = Player("1", "Test", stats={"PTS": None, "REB": "N/A", "AST": float("nan"), "STL": 0})
    assert [player.stat(k) for k in ("PTS", "REB", "AST", "BLK")] == [0, 0, 0, 0]
    assert player.has_stat("STL") and not player.has_stat("PTS")


# --- Safety net ------------------------------------------------------------

def test_success(web):
    result = web.fetch(FakeResponse(data={"ok": 1}))
    assert result.ok and result.data == {"ok": 1} and not result.message


@pytest.mark.parametrize("failure, words", [
    (requests.Timeout(), "too long"),
    (requests.ConnectionError(), "connect"),
    (FakeResponse(429), "too many"),
    (FakeResponse(503), "server trouble"),
    (FakeResponse(data=ValueError("bad json")), "couldn't read"),
])
def test_temporary_failures_retry_then_explain(web, failure, words):
    result = web.fetch(failure)
    assert not result.ok and words in result.message and "Demo Mode" in result.message
    assert web.calls == 3 and len(web.waits) == 2


@pytest.mark.parametrize("status, words", [(404, "league ID"), (401, "private"), (403, "private"), (400, "400")])
def test_permanent_failures_do_not_retry(web, status, words):
    result = web.fetch(FakeResponse(status))
    assert not result.ok and words in result.message and web.calls == 1


def test_recovers_on_retry(web):
    result = web.fetch(requests.Timeout(), FakeResponse(data=[1]))
    assert result.ok and result.data == [1] and web.calls == 2


@pytest.mark.parametrize("header, wait", [("4", 4), ("9999", 10), ("soon", 1), ("nan", 1)])
def test_retry_after_is_capped(web, header, wait):
    web.fetch(FakeResponse(429, headers={"Retry-After": header}))
    assert web.waits[0] == wait


def test_cache_fallback(web, tmp_path):
    cache = tmp_path / "sub" / "league.json"
    web.fetch(FakeResponse(data={"week": 1}), cache_file=cache)
    result = web.fetch(requests.Timeout(), cache_file=cache)
    assert result.ok and result.from_cache and result.data == {"week": 1}
    assert "out of date" in result.message
    # A wrong league ID must be reported, not hidden behind saved data.
    assert not web.fetch(FakeResponse(404), cache_file=cache).ok
    cache.write_text("{broken")
    assert not web.fetch(requests.Timeout(), cache_file=cache).ok


def test_unwritable_cache_does_not_break_success(web, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert web.fetch(FakeResponse(data=1), cache_file=blocker / "cache.json").ok


def test_run_safely_hides_error_text():
    result = run_safely("ESPN", lambda: {}["secret-cookie"])
    assert not result.ok and "ESPN" in result.message and "secret-cookie" not in result.message
    assert run_safely("ESPN", lambda: 5).data == 5


# --- Read-only rule --------------------------------------------------------

def test_no_code_can_send_writes():
    assert not {"method", "data", "json"} & set(inspect.signature(safe_get).parameters)
    writes = re.compile(r"\.(post|put|patch|delete|request)\s*\(", re.IGNORECASE)
    found = [(file.name, match.group(1))
             for file in (Path(__file__).parent.parent / "src").rglob("*.py")
             for match in writes.finditer(file.read_text(encoding="utf-8"))]
    # The one approved exception: Yahoo only issues a sign-in token through a POST.
    assert found == [("yahoo_adapter.py", "post")]
    assert "requests.post(TOKEN_URL," in (
        Path(__file__).parent.parent / "src/adapters/yahoo_adapter.py").read_text(encoding="utf-8")


def test_demo_teams_match_this_seasons_box_scores():
    """Uses the local download; skipped on a fresh copy that doesn't have it."""
    if not GAMES_FILE.exists():
        pytest.skip("run `python -m src.fetch_game_logs` first")
    latest = {normalize_name(g.name): g.team for g in load_games().data.itertuples()}
    league = load_demo_league()
    players = [p for t in league.all_teams for p in t.roster] + league.waiver_pool
    wrong = {p.name: (p.nba_team, latest[normalize_name(p.name)]) for p in players
             if normalize_name(p.name) in latest and p.nba_team != latest[normalize_name(p.name)]}
    # A later trade will show up here: update the player's row in demo_adapter.py.
    assert not wrong


# --- Phase 7 regressions ---

@pytest.mark.parametrize("query,season", [
    ("leagueId=1&teamId=4&seasonId=2027", 2027), ("seasonId=2026&leagueId=1", 2026),
    ("leagueId=1", None), ("leagueId=1&seasonId=abc", None), ("leagueId=1&seasonId=99", None),
])
def test_season_id_is_read_from_the_address(query, season):
    from api.leagues import detect

    assert detect(f"https://fantasy.espn.com/basketball/team?{query}")["season"] == season


def test_espn_requests_use_the_season_and_report_the_status(monkeypatch, tmp_path):
    from src.adapters.espn_adapter import load_espn_league

    addresses = []

    class Refused:
        status_code = 401

        def json(self):
            return {}

    monkeypatch.setattr(requests, "get",
                        lambda url, **k: addresses.append(url) or Refused())
    result = load_espn_league("5", year=2026, cache_dir=tmp_path, use_env_cookies=False)
    assert not result.ok and result.data == {"http_status": 401}
    assert addresses and all("2026" in url for url in addresses)


def test_nobody_rostered_on_any_team_can_be_in_the_waiver_pool():
    from src.adapters.base import LeagueContext, Player, ScoringSettings, Team

    mine = Team("1", "Me", [Player("10", "My Guy", lineup_slot="PG")])
    other = Team("2", "Them", [Player("20", "Luka Dončić", lineup_slot="BE")])
    league = LeagueContext(
        platform="espn", league_id="1", league_name="L", season="2026-27",
        scoring=ScoringSettings("points", {"PTS": 1}), roster_slots=["PG", "BE"],
        waiver_type="fa", my_team=mine, all_teams=[mine, other],
        waiver_pool=[Player("20", "Different Spelling"), Player("999", "Luka Doncic"),
                     Player("10", "My Guy"), Player("30", "Truly Free")])
    assert [p.name for p in league.waiver_pool] == ["Truly Free"]
