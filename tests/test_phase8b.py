"""Phase 8B: daily sync, season math, injury report, news and the return dampener.
Offline: the PDF and JSON files in tests/fixtures are made up."""

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

from api import server
from api.report import build_report
from src import fetch_game_logs, injury_report, live_updates, news, season, sync_daily
from src.adapters.base import Result
from src.adapters.demo_adapter import load_demo_league
from src.factors import return_ramp
from src.factors.context_engine import ContextEngine
from src.factors.game_data import load_schedule
from src.factors.game_data import GAME_COLUMNS
from tests.test_factors import row, schedule as make_schedule

FIXTURES = Path(__file__).parent / "fixtures"


def make_games(rows):
    return pd.DataFrame(rows, columns=GAME_COLUMNS)
PDF = (FIXTURES / "injury_report.pdf").read_bytes()
NOW = datetime(2026, 12, 28, 17, 40, tzinfo=injury_report.EASTERN)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        raise requests.ConnectionError("tests are offline")

    monkeypatch.setattr(requests, "get", blocked)


class Reply:
    def __init__(self, status=200, content=b"", data=None):
        self.status_code, self.content, self.data = status, content, data

    def json(self):
        if self.data is None:
            raise ValueError("not JSON")
        return self.data


# --- Season ---

@pytest.mark.parametrize("day,label,prefix,espn", [
    (date(2026, 10, 1), "2026-27", "00226", 2027),
    (date(2027, 4, 15), "2026-27", "00226", 2027),
    (date(2027, 9, 30), "2026-27", "00226", 2027),
    (date(2027, 10, 1), "2027-28", "00227", 2028),
    (date(2099, 11, 1), "2099-00", "00299", 2100),
])
def test_season_is_worked_out_from_the_date(day, label, prefix, espn):
    assert (season.label(day), season.prefix(day), season.espn_year(day)) == (label, prefix, espn)


def test_next_season_needs_no_code_change(monkeypatch, tmp_path):
    path = tmp_path / "schedule.json"
    path.write_text(json.dumps({"season": "2027-28", "games": [
        {"gameId": "0022700001", "date": "2027-10-19", "home": "DEN", "away": "UTA",
         "city": "Denver", "neutral": False, "final": False}]}))
    assert not load_schedule(path).ok  # still 2026-27
    monkeypatch.setattr(season, "today", lambda: date(2027, 10, 5))
    assert len(load_schedule(path).data) == 1


# --- Injury report ---

def test_report_address_uses_12_hour_eastern_time():
    assert injury_report.report_url(NOW.replace(minute=30)).endswith(
        "Injury-Report_2026-12-28_05_30PM.pdf")
    first, second = list(injury_report.slots(NOW, 2))
    assert (first.minute, second.minute) == (30, 15)


def test_parsing_the_report():
    report = injury_report.parse_pages(injury_report.pdf_fragments(PDF))
    found = {e["name"]: e for e in report["entries"]}
    assert found["Alex Sample"] == {
        "name": "Alex Sample", "status": "OUT", "reason": "Injury/Illness - Left Knee Surgery",
        "matchup": "NOP@TOR", "game_time": "07:30 (ET)", "team": "NOP",
        "game_date": "2026-12-28"}
    assert found["Casey Wrap-Around"]["reason"].endswith("Shin /Tibia Inflammation")
    assert found["Jordan Tester Jr."]["status"] == "QUESTIONABLE"
    assert found["Over Carry"]["team"] == "TOR"  # carried onto page two
    assert report["not_submitted"] == [{"team": "GSW", "game_date": "2026-12-28"}]


def test_walks_back_to_the_last_published_report(tmp_path):
    asked = []

    def getter(url, timeout):
        asked.append(url)
        return Reply(200, PDF) if len(asked) == 4 else Reply(403)

    result = injury_report.latest_report(NOW, cache_file=tmp_path / "r.json", getter=getter)
    assert result.ok and len(asked) == 4 and asked[-1].endswith("04_45PM.pdf")
    assert result.data["report_time"].startswith("2026-12-28T16:45")
    again = injury_report.latest_report(NOW + timedelta(minutes=5),
                                        cache_file=tmp_path / "r.json", getter=getter)
    assert again.from_cache and len(asked) == 4  # reused for 15 minutes


def test_report_falls_back_to_saved_copy_then_to_nothing(tmp_path):
    cache = tmp_path / "r.json"
    assert injury_report.latest_report(NOW, cache_file=cache, getter=lambda *a, **k: Reply(200, PDF)).ok

    def dead(*a, **k):
        raise requests.Timeout()

    later = injury_report.latest_report(NOW + timedelta(hours=2), cache_file=cache, getter=dead)
    assert later.ok and later.from_cache and "saved" in later.message
    stale = injury_report.latest_report(NOW + timedelta(days=4), force=True, cache_file=cache,
                                        getter=dead)
    assert not stale.ok and "Couldn't reach" in stale.message  # too old to mean anything


@pytest.mark.parametrize("content", [b"<html>nope</html>", b"%PDF-1.4 garbage"])
def test_a_changed_or_damaged_report_never_crashes(tmp_path, content):
    result = injury_report.latest_report(NOW, cache_file=tmp_path / "r.json",
                                         getter=lambda *a, **k: Reply(200, content))
    assert not result.ok and result.message


# --- News ---

def feed(url, params=None, timeout=None):
    name = "espn_news.json" if url.endswith("/news") else "espn_injuries.json"
    return Reply(data=json.loads((FIXTURES / name).read_text()))


def test_news_falls_back_to_the_second_espn_address(tmp_path):
    asked = []

    def getter(url, params=None, timeout=None):
        asked.append(url)
        return Reply(500) if "site.web.api" in url else feed(url)

    result = news.latest_news(cache_file=tmp_path / "n.json", getter=getter)
    assert result.ok and "site.web.api" in asked[0] and "site.api.espn.com" in asked[1]
    assert result.data["injuries"]["alex sample"]["text"].startswith("Sample (knee)")
    assert result.data["articles"][0]["athletes"] == ["Alex Sample"]


def test_news_offline_is_a_message(tmp_path):
    result = news.latest_news(cache_file=tmp_path / "n.json")
    assert not result.ok and "couldn't be reached" in result.message


def fixture_updates():
    report = injury_report.parse_pages(injury_report.pdf_fragments(PDF))
    report["report_time"] = NOW.isoformat()
    found = {"articles": news.parse_news(feed("x/news").json()),
             "injuries": news.parse_injuries(feed("x/injuries").json())}
    return live_updates.build(report, found)


def test_official_status_applies_to_its_own_game_only():
    games = make_games([row(i, f"2026-12-{i:02d}", 1, "Alex Sample", "NOP", "TOR")
                        for i in range(1, 13)])
    sched = make_schedule(("2026-12-28", "TOR", "NOP"), ("2026-12-30", "NOP", "TOR"))
    engine = ContextEngine(games, sched, {"arenas": {}, "neutral_sites": {}},
                           date(2026, 12, 28), {}, updates=fixture_updates())
    from src.adapters.base import Player
    alex = Player("1", "Alex Sample", "NOP")  # the league site still says ACTIVE
    tonight = engine.evaluate(alex)
    assert not tonight.playing and "Out" in tonight.official and "Knee" in tonight.official
    assert tonight.news.startswith("ESPN (2026-12-28)")
    later = engine.evaluate(alex, game=engine.schedule.iloc[1])
    assert later.playing and later.official == ""


def test_factor_breakdown_shows_status_reason_and_news(monkeypatch):
    league = load_demo_league()
    league.is_demo = False
    updates = fixture_updates()
    for player in league.my_team.roster:
        updates.blurbs[live_updates.normalize_name(player.name)] = {
            "text": "Feeling good.", "date": "2026-12-28", "status": "Day-To-Day"}
    monkeypatch.setattr(live_updates, "load_updates", lambda force=False: updates)
    data = build_report(league)
    mine = [data["players"][p.name]["lines"] for p in league.my_team.roster
            if p.name in data["players"]]
    assert mine and all(any("Feeling good." in line for line in lines) for lines in mine)
    assert data["freshness"]["injury_report"] == "Dec 28, 5:40 PM ET"


def test_all_live_feeds_down_still_gives_advice():
    updates = live_updates.load_updates()
    assert updates.entries == {} and len(updates.messages) == 2
    league = load_demo_league()
    league.is_demo = False
    data = build_report(league)
    assert data["actions"] and any("injury report" in n for n in data["notices"])


def test_highlight_reels_are_not_shown_as_player_news():
    article = {"headline": "Game Highlights", "text": "", "date": "2026-12-28",
               "athletes": ["Alex Sample"]}
    assert live_updates.build(None, {"articles": [article]}).news_for("Alex Sample") == ""


# --- First game back ---

TEAM = [(date(2026, 11, 1) + timedelta(2 * i)).isoformat() for i in range(30)]


def test_games_since_a_multi_week_absence():
    early, late = TEAM[:5], TEAM[15:]
    assert return_ramp.games_since_return(early, TEAM[:15], TEAM[15]) == 0
    assert return_ramp.games_since_return(early + late[:2], TEAM[:17], TEAM[17]) == 2
    assert return_ramp.games_since_return(TEAM[:12], TEAM[:12], TEAM[12]) is None
    assert return_ramp.games_since_return(TEAM[:12] + TEAM[14:16], TEAM[:16], TEAM[16]) is None
    assert return_ramp.games_since_return(TEAM[10:12], TEAM[:12], TEAM[12]) == 2  # season debut
    assert return_ramp.games_since_return([], TEAM, TEAM[-1]) is None


def test_trim_shrinks_and_ends_after_three_games():
    trims = [return_ramp.trim(i) for i in range(5)]
    assert trims[0] > trims[1] > trims[2] > 0 and trims[3] == trims[4] == 0
    assert return_ramp.trim(0, games_ahead=3) == 0 and return_ramp.trim(None) == 0


def test_returning_player_is_projected_lower():
    mate = [row(i, d, 2, "Always There", "AAA", "BBB") for i, d in enumerate(TEAM[:15])]
    back = [row(i, d, 1, "Just Back", "AAA", "BBB") for i, d in enumerate(TEAM[:5])]
    others = [row(i, d, 3, "Other Side", "BBB", "AAA", home=0) for i, d in enumerate(TEAM[:15])]
    sched = make_schedule((TEAM[15], "AAA", "BBB"))
    engine = ContextEngine(make_games(mate + back + others), sched, {"arenas": {}, "neutral_sites": {}},
                           date.fromisoformat(TEAM[15]), {})
    from src.adapters.base import Player
    factor = engine.evaluate(Player("1", "Just Back", "AAA")).factor("return")
    assert factor.effect == pytest.approx(-0.18) and "first game back" in factor.note
    assert engine.evaluate(Player("2", "Always There", "AAA")).factor("return").effect == 0


# --- Incremental sync ---

def boxscore(game_id):
    def side(team, person):
        return {"teamTricode": team, "players": [{"personId": person, "name": f"P{person}",
                "statistics": {"minutes": "PT30M00.00S", "points": 10, "fieldGoalsMade": 4,
                               "freeThrowsMade": 2}}]}
    return {"gameId": game_id, "gameStatus": 3, "gameEt": "2026-12-27T19:00:00",
            "homeTeam": side("DEN", 1), "awayTeam": side("UTA", 2)}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A saved file with game 1, and a schedule where games 1-3 are final."""
    paths = sync_daily.Paths(games=tmp_path / "games.csv", schedule=tmp_path / "sched.json",
                             shots=tmp_path / "shots.csv", shooting=tmp_path / "shooting.csv",
                             log=tmp_path / "log.csv", status=tmp_path / "status.json",
                             lock=tmp_path / "sync.lock")
    games = [{"gameId": f"002260000{i}", "date": f"2026-12-2{i}", "home": "DEN",
              "away": "UTA", "city": "Denver", "neutral": False, "final": i < 4}
             for i in range(1, 5)]
    asked = []

    def schedule(out_file):
        out_file.write_text(json.dumps({"season": "2026-27", "games": games}))
        return games

    def box(game_id, **kwargs):
        asked.append(game_id)
        return Result(ok=True, data=boxscore(game_id))

    def plays(game_id, **kwargs):
        shot = {"actionType": "2pt", "actionNumber": 5, "personId": 1, "shotResult": "Made",
                "playerNameI": "P. One", "teamTricode": "DEN"}
        return Result(ok=True, data=[shot, {"actionType": "game", "subType": "end"}])

    monkeypatch.setattr(sync_daily, "fetch_schedule", schedule)
    monkeypatch.setattr(fetch_game_logs, "get_boxscore", box)
    monkeypatch.setattr(sync_daily, "get_play_by_play", plays)
    fetch_game_logs.fetch_games(games[:1], paths.games, sleep=lambda s: None)
    asked.clear()
    return paths, asked


def run(paths):
    return sync_daily.sync(paths, patient=False, sleep=lambda s: None, refresh_live=False)


def test_sync_downloads_only_new_games_and_is_safe_to_repeat(world):
    paths, asked = world
    first = run(paths)
    assert first["ok"] and first["new_games"] == 2
    assert asked == ["0022600002", "0022600003"]  # not game 1 again, not the unplayed one
    assert first["new_shot_games"] == 3 and first["data_through"] == "2026-12-27"
    assert pd.read_csv(paths.games).gameId.nunique() == 3
    second = run(paths)
    assert second["new_games"] == 0 and len(asked) == 2
    assert sync_daily.freshness(paths)["last_sync"]
    assert not paths.lock.exists()


def test_sync_with_the_feed_down_changes_nothing(world, monkeypatch):
    paths, _ = world
    before = paths.games.read_bytes()

    def fail(out_file):
        raise fetch_game_logs.FetchStopped("Couldn't download the schedule (Timeout).")

    monkeypatch.setattr(sync_daily, "fetch_schedule", fail)
    result = run(paths)
    assert result["new_games"] == 0 and paths.games.read_bytes() == before
    assert any("schedule" in m for m in result["messages"])


def test_only_one_sync_at_a_time(world):
    paths, asked = world
    paths.lock.write_text("")
    assert "already running" in run(paths)["messages"][0] and not asked


def test_a_small_shot_file_never_replaces_the_hot_cold_summary(world):
    paths, _ = world
    paths.shooting.write_text("keep me")
    messages = []
    fetch_game_logs.fetch_games([{"gameId": "0022600002", "final": True}], paths.games,
                                sleep=lambda s: None)
    assert not sync_daily._rebuild_shooting(paths, messages)
    assert paths.shooting.read_text() == "keep me" and "Kept the saved" in messages[0]


# --- Server endpoints ---

def test_sync_endpoints_refuse_web_pages(monkeypatch):
    started = []
    monkeypatch.setattr(sync_daily, "start_background",
                        lambda on_done=None: started.append(1) or {"running": True})
    client = TestClient(server.app, base_url="http://127.0.0.1:8765")
    assert client.post("/sync", headers={"Origin": "https://evil.example"}).status_code == 403
    ours = {"Origin": "chrome-extension://" + "abcdefghijklmnop" * 2}
    assert client.post("/sync", headers=ours).json()["running"] and started == [1]
    assert "data_through" in client.get("/sync", headers=ours).json()


def test_workflow_and_panel_offer_sync():
    root = FIXTURES.parents[1]
    workflow = (root / ".github" / "workflows" / "daily_sync.yml").read_text()
    assert "cron:" in workflow and "python -m src.sync_daily" in workflow
    panel = (root / "extension" / "sidepanel.js").read_text()
    assert "Sync Latest Data" in panel and "Data fresh through" in panel
    assert "pypdf==" in (root / "requirements.txt").read_text()
