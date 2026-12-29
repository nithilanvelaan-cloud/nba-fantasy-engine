"""Phase 8A: verified league settings, rest-of-season and playoff value, See More UI.
Everything here is made up and offline."""

from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from api.report import build_report
from src.adapters import espn_adapter
from src.adapters.demo_adapter import load_demo_league
from src.adapters.sleeper_adapter import STAT_NAMES
from src.advisor import horizon, long_term
from src.advisor import streaming_optimizer as streaming
from src.advisor import trade_optimizer as trading
from src.advisor.league_summary import formula, summarize
from src.factors.game_data import load_schedule
from tests.test_advisor import TODAY, board, league, player, schedule

ROOT = Path(__file__).resolve().parents[1]


def test_every_custom_espn_weight_is_read():
    ids = {"13": 2, "14": -1, "15": 1, "16": -1, "4": 1.5, "5": 1, "17": 1, "3": 2,
           "2": 4, "1": 4, "11": -2, "37": 3, "38": 5}
    items = [{"statId": int(i), "points": w} for i, w in ids.items()]
    items.append({"statId": 0, "points": 0, "pointsOverrides": {"0": 1.0}})
    settings = SimpleNamespace(scoring_type="H2H_POINTS",
                               _raw_scoring_settings={"scoringItems": items})
    scoring = espn_adapter._scoring(settings)
    assert scoring.point_weights == {
        "FGM": 2, "FGA": -1, "FTM": 1, "FTA": -1, "OREB": 1.5, "DREB": 1, "3PM": 1, "AST": 2,
        "STL": 4, "BLK": 4, "TOV": -2, "DD": 3, "TD": 5, "PTS": 1}
    text = formula(league([player(1, 10)], weights=scoring.point_weights))
    assert "OREB×1.5" in text and "− TOV×2" in text and "DD×3" in text and "TD×5" in text


def test_espn_projection_and_return_date_are_kept():
    raw = SimpleNamespace(
        playerId=1, name="Hurt Star", proTeam="MEM", eligibleSlots=["PG"],
        injuryStatus="OUT", expected_return_date=date(2027, 2, 1),
        stats={"2027_projected": {"avg": {"PTS": 25.0, "TO": 3.0}}})
    p = espn_adapter._player(raw, 2027, "IR")
    assert p.projected_stats == {"PTS": 25.0, "TOV": 3.0} and p.stats == {}
    assert p.return_date == "2027-02-01"


def test_sleeper_miss_stats_use_our_names():
    assert {STAT_NAMES[k] for k in ("fgmi", "ftmi", "tpmi", "oreb", "dd")} == {
        "FGMI", "FTMI", "3PMI", "OREB", "DD"}


def test_settings_summary_shows_size_slots_limit_and_baseline():
    lg = load_demo_league()
    lg.weekly_add_limit = 7
    out = summarize(lg, board(lg))
    assert out["team_count"] == 6 and out["weekly_add_limit"] == 7
    assert out["ir_slots"] == 1 and out["bench_spots"] == 2
    assert out["replacement"]["rostered_spots"] == 60 and "PTS×1" in out["formula"]


# --- League size changes the drop floor ---

def sized_league(teams: int):
    """Same shape of league, with more or fewer teams drawing from one player pool."""
    values = [40 - i for i in range(32)]  # 40, 39, ... 9
    lg = league([player(1, values[0], "UTIL"), player(2, values[1], "UTIL"),
                 player(3, values[2]), player(4, values[3])],
                slots=("UTIL", "UTIL", "BE", "BE"))
    rest = [player(10 + i, v) for i, v in enumerate(values[4:])]
    for n in range(2, teams + 1):
        take, rest = rest[:4], rest[4:]
        lg.all_teams = [t for t in lg.all_teams if t.team_id != str(n)]
        lg.all_teams.append(type(lg.my_team)(str(n), f"Team {n}", take))
    lg.waiver_pool = rest
    return lg


def test_bigger_leagues_have_lower_replacement_and_drop_floor():
    small, big = board(sized_league(3)), board(sized_league(6))
    assert big.rostered_spots == 2 * small.rostered_spots
    assert big.core_line < small.core_line
    assert big.ros_replacement < small.ros_replacement


def hurt_star_league():
    """Ja-style: few games at poor numbers this season, a big preseason projection."""
    star = player(1, 9, gp=6, status="OUT")
    star.projected_stats = dict(star.stats, PTS=34)
    mine = [player(2, 20, "UTIL"), player(3, 19, "UTIL"), star, player(4, 6)]
    theirs = [player(5, 22, "UTIL"), player(6, 21, "UTIL"), player(7, 18), player(8, 17)]
    hot = player(9, 14, team="CCC")
    lg = league(mine, theirs, [hot, player(20, 5)], slots=("UTIL", "UTIL", "BE", "BE"))
    return lg, star


def test_a_top_rest_of_season_player_is_never_dropped_for_one_busy_week():
    lg, star = hurt_star_league()
    sched = schedule(*[(f"2026-12-{d}", "CCC", "BBB") for d in (28, 29, 30, 31)])
    b = board(lg, sched)
    assert b.of(star).raw_value < b.strong          # this season alone looks droppable
    assert b.talent(star) > b.of(star).value        # the projection says otherwise
    assert "rest-of-season" in b.protected(star)
    ideas, _ = streaming.find_streamers(b)
    assert ideas and ideas[0].drop == "Player 4"
    assert all(i.drop != star.name for i in ideas + long_term.find_long_term(b))


def test_without_the_long_view_the_same_star_would_be_dropped():
    """Guards the test above: take the projection away and the star is just a 9."""
    lg, star = hurt_star_league()
    star.projected_stats = {}
    assert board(lg).protected(star) == ""


# --- Playoff schedule ---

def test_playoffs_are_fantasy_weeks_19_to_22_with_the_all_star_week_merged():
    real = load_schedule().data
    weeks = horizon.fantasy_weeks(real)
    assert weeks[1][0] == date(2026, 10, 19)
    assert any((end - start).days == 13 for start, end in weeks.values())  # All-Star
    assert horizon.playoff_window(real) == (date(2027, 3, 1), date(2027, 3, 28))


def season(extra: dict[tuple[str, str], int]) -> pd.DataFrame:
    """Every pairing plays each Monday; `extra` adds games in the playoff weeks."""
    opening = date(2026, 10, 19)
    pairs = [("AAA", "BBB"), *extra]
    games = [((opening + timedelta(7 * w)).isoformat(), *pair)
             for w in range(23) for pair in pairs if w != 17]  # no games the week of Feb 15: All-Star break
    start, _ = horizon.playoff_window(schedule(*games))
    for pair, count in extra.items():
        games += [((start + timedelta(1 + d)).isoformat(), *pair) for d in range(count)]
    return schedule(*games)


def test_playoff_games_and_light_nights_raise_long_term_value():
    lg = league([player(1, 20, "UTIL", "DDD"), player(2, 20, "UTIL", "AAA")],
                [player(5, 30)], [player(3, 8), player(4, 7)])
    b = board(lg, season({("DDD", "EEE"): 3}))
    busy, quiet = (b.outlook(p) for p in lg.my_team.roster)
    assert busy.playoff_games == quiet.playoff_games + 3
    assert busy.playoff_light == busy.playoff_games  # a couple of games a night is light
    assert busy.ros_value > quiet.ros_value and busy.playoff_value > quiet.playoff_value


def test_below_replacement_players_get_no_schedule_credit():
    s = horizon.SeasonOutlook(season({("DDD", "EEE"): 3}), TODAY)
    assert s.outlook("DDD", 5, 10).ros_value == s.outlook("AAA", 5, 10).ros_value == -5


def test_playoff_schedule_flags_both_directions():
    lg = league([player(1, 30, "UTIL", "AAA"), player(9, 8)],
                [player(5, 30, "UTIL", "DDD"), player(6, 7, team="DDD")],
                [player(3, 6), player(4, 5)])
    b = board(lg, season({("DDD", "EEE"): 4}))
    found = {f.name: f.label for f in trading.find_schedule_flags(b)}
    assert found["Player 5"] == trading.PLAYOFF_BUY
    assert found["Player 1"] == trading.PLAYOFF_SELL


# --- What the side panel receives ---

def test_side_panel_payload_carries_both_horizons_and_settings():
    data = build_report(load_demo_league())
    for key in ("settings", "long_term", "schedule_flags", "outlook", "streamers"):
        assert key in data
    assert data["settings"]["playoff_weeks"] == {"weeks": "19-22", "start": "2027-03-01",
                                                 "end": "2027-03-28"}
    labels = {streaming.SHORT_TERM, streaming.LONG_TERM, streaming.PLAYOFF_STASH}
    assert data["streamers"] and len(data["streamers"]) <= 10
    for idea in data["streamers"]:
        assert idea["label"] in labels and {"this_week", "ros_value", "playoff_games"} <= set(idea)
    assert len(data["outlook"]) == len(load_demo_league().my_team.roster)


def test_side_panel_has_the_five_tabs_and_see_more():
    panel = (ROOT / "extension" / "sidepanel.js").read_text()
    for text in ("Action Plan", "Long-Term (ROS & Playoffs)", "All Waivers/Streamers",
                 "Trades & Buy/Sell", "League Settings & Sync", "See more",
                 "League Settings & Freshness"):
        assert text in panel
    assert "innerHTML" not in panel
