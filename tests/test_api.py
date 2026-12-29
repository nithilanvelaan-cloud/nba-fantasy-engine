"""The local server and the extension's files. No test here may touch the internet."""

import copy
import json
import logging
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient

from api import leagues, server
from api.report import badges, build_report
from src.adapters import sleeper_adapter
from src.adapters.base import Result
from src.adapters.demo_adapter import load_demo_league

ROOT = Path(__file__).resolve().parents[1]
EXTENSION = ROOT / "extension"
ORIGIN = "chrome-extension://" + "abcdefghijklmnop" * 2
ESPN_URL = "https://fantasy.espn.com/basketball/team?leagueId=4321&teamId=3&seasonId=2027"
S2, SWID = "SECRET-S2-VALUE%2Fxyz", "%7BSECRET-SWID-1234%7D"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        raise requests.ConnectionError("tests are offline")

    monkeypatch.setattr(requests, "get", blocked)
    server._cache.clear()


@pytest.fixture
def client():
    return TestClient(server.app, base_url="http://127.0.0.1:8765")


def real_league():
    """The demo league dressed up as a real one."""
    league = copy.deepcopy(load_demo_league())
    league.platform, league.is_demo, league.league_name = "espn", False, "My Real League"
    return league


@pytest.fixture
def loads(monkeypatch):
    """Replace the live ESPN read, and record what it was given."""
    calls = []

    def fake(found, team_id, s2, swid):
        calls.append((found, team_id, s2, swid))
        return Result(ok=True, data=real_league())

    monkeypatch.setattr(leagues, "load", fake)
    return calls


def ask(client, **body):
    return client.post("/plan", json=body, headers={"Origin": ORIGIN})


# --- Who may call ---

def test_preflight_allows_an_extension(client):
    reply = client.options("/plan", headers={
        "Origin": ORIGIN, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type"})
    assert reply.status_code == 200
    assert reply.headers["access-control-allow-origin"] == ORIGIN
    assert "POST" in reply.headers["access-control-allow-methods"]


@pytest.mark.parametrize("origin", ["https://evil.example", "null",
                                    "chrome-extension://short"])
def test_web_pages_are_refused(client, loads, origin):
    reply = client.post("/plan", json={"url": ESPN_URL}, headers={"Origin": origin})
    assert reply.status_code == 403 and not loads


def test_other_host_names_are_refused(loads):
    other = TestClient(server.app, base_url="http://evil.example")
    assert other.post("/plan", json={}).status_code == 400


def test_server_listens_on_this_computer_only(monkeypatch):
    seen = {}
    monkeypatch.setattr(server.uvicorn, "run", lambda app, **options: seen.update(options))
    server.main()
    assert seen == {"host": "127.0.0.1", "port": 8765}


def test_only_health_and_plan_exist(client):
    assert client.get("/health").json()["app"] == "nba-co-manager"
    assert client.get("/plan").status_code == 405  # cookies can't go in an address


# --- Reading the tab's address ---

@pytest.mark.parametrize("url,expected", [
    (ESPN_URL, ("espn", "4321", "3")),
    ("https://fantasy.espn.com/basketball/league?leagueId=9", ("espn", "9", None)),
    ("https://sleeper.com/leagues/123456789/team", ("sleeper", "123456789", None)),
    ("https://basketball.fantasysports.yahoo.com/nba/555/4", ("yahoo", "555", None)),
    ("https://fantasy.espn.com/football/team?leagueId=1", None),
    ("https://sleeper.com.evil.example/leagues/1", None),
    ("https://fantasy.espn.com/basketball/team?leagueId=abc", None),
    ("https://example.com", None),
    ("not a url", None),
    (None, None),
])
def test_detect(url, expected):
    found = leagues.detect(url)
    assert (found and (found["platform"], found["league_id"], found["team_id"])) == expected


# --- Private ESPN ---

def test_cookies_are_used_but_never_logged_saved_or_echoed(client, monkeypatch, caplog,
                                                            capsys, tmp_path):
    seen = {}

    def fake_espn(league_id, team_id, **options):
        seen.update(options, league_id=league_id, team_id=team_id)
        return Result(ok=True, data=real_league())

    monkeypatch.setattr(leagues, "load_espn_league", fake_espn)
    before = {p: p.stat().st_mtime_ns for p in (ROOT / "data").rglob("*") if p.is_file()}
    with caplog.at_level(logging.DEBUG):
        reply = ask(client, url=ESPN_URL, espn_s2=S2, swid=SWID)
    printed = capsys.readouterr()
    assert reply.status_code == 200
    assert seen["espn_s2"] == S2 and seen["swid"] == "{SECRET-SWID-1234}"  # decoded
    assert seen["use_env_cookies"] is False and seen["fallback_team_id"] == "3"
    assert seen["team_id"] is None  # the SWID gets first say
    everything = reply.text + caplog.text + printed.out + printed.err + repr(server._cache)
    assert "SECRET" not in everything
    after = {p: p.stat().st_mtime_ns for p in (ROOT / "data").rglob("*") if p.is_file()}
    assert before == after


def test_bad_request_does_not_repeat_the_cookies(client):
    reply = ask(client, espn_s2=S2, swid={"nested": "SECRET"}, refresh="maybe")
    assert reply.status_code == 422 and "SECRET" not in reply.text


def test_crash_gives_plain_json_without_secrets(client, monkeypatch, capsys):
    def boom(*args):
        raise RuntimeError(f"cookie was {S2}")

    monkeypatch.setattr(leagues, "load", boom)
    reply = ask(client, url=ESPN_URL, espn_s2=S2)
    assert reply.status_code == 500 and reply.json()["status"] == "error"
    assert "SECRET" not in reply.text + capsys.readouterr().out


class FakeTeam:
    def __init__(self, team_id, owner):
        self.team_id, self.team_name, self.owners = team_id, f"Team {team_id}", [{"id": owner}]


def test_espn_team_matching_order():
    from src.adapters.espn_adapter import _find_my_team

    league = type("L", (), {"teams": [FakeTeam(1, "{ME}"), FakeTeam(3, "{OTHER}")]})()
    assert _find_my_team(league, None, "{me}").team_id == 1
    assert _find_my_team(league, "3", "{me}").team_id == 3  # your pick wins
    assert _find_my_team(league, None, "{nobody}") is None


# --- Failures and fallbacks ---

@pytest.mark.parametrize("url", [ESPN_URL, "https://sleeper.com/leagues/77",
                                 "https://basketball.fantasysports.yahoo.com/nba/5/1"])
def test_real_league_error_never_shows_demo_data(client, monkeypatch, url):
    monkeypatch.setattr(leagues, "load",
                        lambda *a: Result(ok=False, message="The site took too long to respond."))
    data = ask(client, url=url).json()
    assert data["status"] == "error" and "too long" in data["message"]
    assert not {"demo", "actions", "streamers", "badges", "league"} & set(data)


@pytest.mark.parametrize("status,s2,swid,expected", [
    (401, S2, SWID, "espn_s2 found: yes, SWID found: yes, ESPN HTTP status: 401"),
    (401, None, SWID, "espn_s2 found: no, SWID found: yes, ESPN HTTP status: 401"),
])
def test_private_league_diagnostic_holds_no_secrets(client, monkeypatch, status, s2, swid,
                                                    expected):
    monkeypatch.setattr(leagues, "load_espn_league", lambda *a, **k: Result(
        ok=False, message="ESPN says this league is private.", data={"http_status": status}))
    reply = ask(client, url=ESPN_URL, espn_s2=s2, swid=swid)
    assert reply.json()["diagnostic"] == expected and "SECRET" not in reply.text
    assert "Demo" not in reply.text


def test_season_and_cookie_format_reach_espn(client, monkeypatch):
    seen = {}

    def fake(league_id, team_id, **options):
        seen.update(options)
        return Result(ok=True, data=real_league())

    monkeypatch.setattr(leagues, "load_espn_league", fake)
    ask(client, url=ESPN_URL.replace("2027", "2026"), espn_s2=S2, swid="SECRET-SWID-1234")
    assert seen["year"] == 2026
    assert seen["espn_s2"] == S2  # still URL-encoded
    assert seen["swid"] == "{SECRET-SWID-1234}"  # braces put back


def test_panel_only_shows_demo_when_asked():
    panel = (EXTENSION / "sidepanel.js").read_text()
    assert "Preview Demo Mode" in panel and '"Retry"' in panel
    cookies = panel[panel.index("async function espnCookies"):panel.index("async function sendBadges")]
    assert "decodeURIComponent(swid)" in cookies and cookies.count("decodeURIComponent") == 1


def test_outage_shows_your_saved_answer_first(client, monkeypatch, loads):
    assert ask(client, url=ESPN_URL).json()["demo"] is False
    monkeypatch.setattr(leagues, "load", lambda *a: Result(ok=False, message="ESPN is down."))
    data = ask(client, url=ESPN_URL, refresh=True).json()
    assert data["league"]["name"] == "My Real League" and "ago" in data["banner"]


def test_cache_refresh_and_separate_sign_ins(client, loads):
    assert ask(client, url=ESPN_URL, espn_s2="a").json()["cached"] is False
    assert ask(client, url=ESPN_URL, espn_s2="a").json()["cached"] is True
    assert len(loads) == 1
    ask(client, url=ESPN_URL, espn_s2="a", refresh=True)
    ask(client, url=ESPN_URL, espn_s2="b")  # someone else never gets a's answer
    assert len(loads) == 3


def test_cache_expires(client, loads, monkeypatch):
    ask(client, url=ESPN_URL)
    now = server.time.monotonic()
    monkeypatch.setattr(server.time, "monotonic", lambda: now + server.CACHE_SECONDS + 1)
    ask(client, url=ESPN_URL)
    assert len(loads) == 2


@pytest.mark.parametrize("scoring", ["points", "h2h_categories"])
def test_off_tab_demo(client, scoring):
    data = ask(client, url=None, demo_scoring=scoring).json()
    assert data["demo"] and data["detected"] is None
    assert data["league"]["scoring"] == scoring and data["actions"]


def test_sleeper_asks_which_team_then_loads(client, monkeypatch, tmp_path):
    replies = {
        "league/77": {"sport": "nba", "name": "Hoops", "settings": {},
                      "roster_positions": ["PG", "BN"], "scoring_settings": {"pts": 1}},
        "league/77/rosters": [{"roster_id": 1, "owner_id": "u1", "players": []},
                              {"roster_id": 2, "owner_id": "u2", "players": []}],
        "league/77/users": [{"user_id": "u2", "display_name": "Sam"}],
    }
    monkeypatch.setattr(sleeper_adapter, "_get",
                        lambda path, *a, **k: Result(ok=True, data=replies.get(path, [])))
    monkeypatch.setattr(sleeper_adapter, "_player_map",
                        lambda *a: Result(ok=True, data={"9": {}}))
    url = "https://sleeper.com/leagues/77"
    first = ask(client, url=url).json()
    assert first["status"] == "choose_team"
    assert first["teams"] == [{"id": "1", "name": "Team 1"}, {"id": "2", "name": "Sam"}]
    second = ask(client, url=url, team_id="2").json()
    assert second["status"] == "ok" and second["league"]["team"] == "Sam"


# --- Guardrails from Phase 5 ---

def test_guardrails_reach_the_json(monkeypatch):
    from src.advisor import matchup_optimizer as m
    from api import report

    plan = m.ActionPlan(
        [m.Action(1, "stream", "Move A to IR + Free Add B", ["Warning: last add."], 3.0, ["B"],
                  low_confidence=True, label="ir_free_add", warnings=["Warning: last add."])],
        ["note"], punted=["FT%"])
    monkeypatch.setattr(report, "build_action_plan", lambda *a: plan)
    data = build_report(load_demo_league("h2h_categories"))
    action = data["actions"][0]
    assert action["label"] == "ir_free_add" and action["low_confidence"]
    assert action["warnings"] == ["Warning: last add."] and data["punted"] == ["FT%"]
    json.dumps(data, allow_nan=False)
    panel = (EXTENSION / "sidepanel.js").read_text()
    for text in ("Hold (real breakout)", "Low confidence", "Move to IR + Free Add",
                 "punted or out of reach", "warnings.map"):
        assert text in panel


def test_badges_only_on_real_leagues_and_unambiguous_names():
    from src.advisor.matchup_optimizer import build_action_plan
    from src.advisor.scoring_translator import Board

    league = real_league()
    board = Board(league)
    plan = build_action_plan(league, board)
    found = badges(board, plan)
    assert found and all(b["labels"] and b["match"] for b in found)
    spellings = [m for b in found for m in b["match"]]
    assert len(spellings) == len(set(spellings))
    league.is_demo = True
    assert badges(board, plan) == []


# --- Extension files (Node isn't needed) ---

def test_manifest_and_files():
    manifest = json.loads((EXTENSION / "manifest.json").read_text())
    assert manifest["manifest_version"] == 3
    assert set(manifest["permissions"]) == {"sidePanel", "activeTab", "cookies", "storage"}
    hosts = manifest["host_permissions"]
    assert "http://127.0.0.1:8765/*" in hosts and "<all_urls>" not in hosts
    # "*://" matters: cookies not marked Secure are hidden from an https-only permission.
    assert "*://*.espn.com/*" in hosts
    assert "https://lm-api-reads.fantasy.espn.com/*" in hosts
    scripts = manifest["content_scripts"][0]["js"]
    for name in scripts + [manifest["background"]["service_worker"],
                           manifest["side_panel"]["default_path"], "sidepanel.js"]:
        assert (EXTENSION / name).is_file(), name


def test_extension_safety_rules():
    text = {p.name: p.read_text() for p in EXTENSION.glob("*.js")}
    assert "fetch(" not in text["content.js"] + text["background.js"]
    assert "127.0.0.1" not in text["content.js"]
    assert "innerHTML" not in "".join(text.values())
    assert "data-nba-advisor-badge" in text["content.js"]
    assert "MutationObserver" in text["content.js"]
    for risky in (".click()", ".submit()", "console.log"):
        assert risky not in "".join(text.values())
