"""Offline tests for the context factors, using small made-up games.

These run with the Phase 8C signals off: they cover the estimates still used
whenever an 8C signal has nothing to say. test_phase8c.py covers the rest."""

from datetime import date

import pandas as pd
import pytest

from src.adapters.base import Player, Result
from src.adapters.demo_adapter import load_demo_league
from src.factors import backtest_factors, form, matchup, phase8c, rotation
from src.factors.context_engine import (CAPS, SITUATIONAL, SITUATIONAL_CAP, WEIGHTS, ContextEngine,
                                        weighted)
from src.factors.game_data import (BASE_COLUMNS, GAME_COLUMNS, SAMPLE_FILE, SCHEDULE_COLUMNS, empty_games,
                                   load_arenas, load_games, load_positions, load_schedule,
                                   minutes_to_float,
                                   rows_from_boxscore)
from src.fetch_game_logs import PAUSE_SECONDS, FetchStopped, fetch_games, refresh_games

ARENAS = load_arenas().data
TODAY = date(2026, 12, 20)


def row(game, day, person, name, team, opp, minutes=30.0, fga=10, pts=15, home=1):
    values = {"gameId": f"00226{game:05d}", "date": day, "personId": person, "name": name,
              "team": team, "opp": opp, "home": home, "minutes": minutes, "pts": pts,
              "fga": fga, "fta": 2, "tov": 1, "oreb": 1, "reb": 4, "ast": 3, "stl": 1,
              "blk": 0, "fg3m": 1}
    return values


def season(hero_minutes, star_plays=lambda i: True):
    """Ten AAA games against BBB, one row per player."""
    rows = []
    for i, minutes in enumerate(hero_minutes):
        day = f"2026-12-{i + 1:02d}"
        rows.append(row(i, day, 1, "Hero Guy", "AAA", "BBB", minutes=minutes))
        if star_plays(i):
            rows.append(row(i, day, 2, "Star Man", "AAA", "BBB", fga=25))
        rows.append(row(i, day, 3, "Role Player", "AAA", "BBB", fga=8))
        rows.append(row(i, day, 4, "Other Guy", "BBB", "AAA", home=0))
    return pd.DataFrame(rows, columns=GAME_COLUMNS)


def schedule(*games):
    """Each game is (date, home, away)."""
    rows = [{"gameId": f"00226{i:05d}", "date": d, "home": h, "away": a, "city": "",
             "neutral": False, "final": False} for i, (d, h, a) in enumerate(games)]
    return pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)


def engine(games=None, sched=None, today=TODAY, positions=None, infer=True):
    return ContextEngine(games if games is not None else empty_games(),
                         sched if sched is not None else schedule(), ARENAS, today,
                         positions or {}, infer, signals8c=phase8c.ALL_OFF)


def star(status="OUT"):
    return Player("s", "Star Man", "AAA", ["PG"], status)


def situational(context):
    penalties = sum(min(0, f.effect) for f in context.factors if f.name in SITUATIONAL)
    cap = context.factor("cap")
    return penalties + (cap.effect if cap else 0)


def hero(team="AAA", status="ACTIVE", name="Hero Guy"):
    return Player("h", name, team, ["SG"], status)


def test_minutes_surge_raises_the_projection():
    context = engine(season([20] * 5 + [34] * 5)).evaluate(hero())
    # Last 7 without the high and low = 31.2, blended 70/30 with the 27 season average.
    assert context.minutes_delta == pytest.approx(2.94)
    assert 0 < context.factor("role").effect <= 0.15


def test_too_few_games_is_neutral():
    factor = engine(season([30] * 3)).evaluate(hero()).factor("role")
    assert (factor.effect, factor.available) == (0, False)


def test_one_freak_game_does_not_move_the_minutes_trend():
    context = engine(season([30] * 9 + [4])).evaluate(hero())
    assert context.expected_minutes == pytest.approx(0.7 * 30 + 0.3 * 27.4)
    assert context.role_type == "steady"
    assert context.minutes_floor == pytest.approx(30)


def test_swinging_minutes_are_marked_volatile():
    context = engine(season([12, 34] * 5)).evaluate(hero())
    assert context.role_type == "volatile" and context.minutes_stability < 0.65


def test_injured_star_boosts_teammates_even_if_no_league_lists_them():
    games = season([30] * 10, star_plays=lambda i: i < 9)  # sat out the last game
    factor = engine(games).evaluate(hero()).factor("injuries")
    assert factor.effect > 0 and "missed last game" in factor.note
    reported = engine(games).evaluate(hero(), [star()]).factor("injuries")
    assert reported.effect > factor.effect  # a real report counts for more than a guess
    assert engine(games).evaluate(hero(), [], [star("ACTIVE")]).factor("injuries").effect == 0
    assert engine(games, infer=False).evaluate(hero()).factor("injuries").effect == 0


def test_long_absence_is_not_counted_twice():
    games = season([30] * 10, star_plays=lambda i: i < 4)
    assert engine(games).evaluate(hero(), [star()]).factor("injuries").effect == 0


def test_with_and_without_games_are_measured_and_capped():
    games = season([30] * 12, star_plays=lambda i: i % 3 != 2)
    games.loc[(games["name"] == "Hero Guy") & games["gameId"].isin(
        [f"00226{i:05d}" for i in (2, 5, 8, 11)]), "pts"] = 60
    factor = engine(games).evaluate(hero(), [star()]).factor("injuries")
    assert "measured with/without" in factor.note
    assert 0 < factor.effect <= CAPS["injuries"]


def test_same_position_teammate_matters_more():
    mate = rotation.Mate("s", "Star", "G", 34, 30, frozenset())
    assert rotation.role_boost(mate, "G") > rotation.role_boost(mate, "C")


def test_soft_opponent_helps():
    rows = []
    for i in range(10):
        day = f"2026-12-{i + 1:02d}"
        rows += [row(i, day, 1, "A", "AAA", "SOFT", pts=130),
                 row(i, day, 2, "S", "SOFT", "AAA", pts=100),
                 row(50 + i, day, 3, "B", "BBB", "HARD", pts=90),
                 row(50 + i, day, 4, "H", "HARD", "BBB", pts=100)]
    built = engine(pd.DataFrame(rows, columns=GAME_COLUMNS))
    assert built._opponent("SOFT").effect > 0 > built._opponent("HARD").effect


def test_faster_opponent_raises_expected_pace():
    rows = []
    for i in range(10):
        day = f"2026-12-{i + 1:02d}"
        rows += [row(i, day, 1, "A", "AAA", "FAST", fga=20), row(i, day, 2, "F", "FAST", "AAA", fga=20),
                 row(50 + i, day, 1, "A", "AAA", "SLOW", fga=8),
                 row(50 + i, day, 3, "S", "SLOW", "AAA", fga=8)]
    built = engine(pd.DataFrame(rows, columns=GAME_COLUMNS))
    assert built._pace("AAA", "FAST").effect > 0 > built._pace("AAA", "SLOW").effect


def test_position_defense_finds_the_soft_spot():
    rows = []
    for i in range(10):
        day = f"2026-12-{i + 1:02d}"
        for game, opp, guard_pts in ((i, "BBB", 30), (20 + i, "CCC", 10)):
            rows += [row(game, day, 100 + game, "Guard", "AAA", opp, pts=guard_pts),
                     row(game, day, 200 + game, "Big", "AAA", opp, pts=40 - guard_pts),
                     row(game, day, 300 + game, "X", opp, "AAA")]
    built = engine(pd.DataFrame(rows, columns=GAME_COLUMNS), positions={"guard": "G", "big": "C"})
    assert built._position("BBB", "G").effect > 0 > built._position("BBB", "C").effect
    assert not built._position("BBB", None).available


def test_blowout_risk_only_hits_starters_in_lopsided_games():
    strong, weak = matchup.TeamRating(105, 100, 15, 30), matchup.TeamRating(115, 100, -10, 30)
    penalty, _ = matchup.blowout_risk(strong, weak, 34, False)
    assert -0.025 <= penalty < 0
    assert matchup.blowout_risk(strong, weak, 34, True)[0] < penalty
    assert matchup.blowout_risk(strong, weak, 18, False)[0] == 0
    assert matchup.blowout_risk(strong, strong, 34, False)[0] == 0


@pytest.mark.parametrize("arena, penalty", [("DEN", -0.015), ("UTA", -0.0075), ("BOS", 0.0)])
def test_visitors_pay_a_small_altitude_penalty(arena, penalty):
    sched = schedule(("2026-12-21", arena, "AAA"))
    assert engine(sched=sched).evaluate(hero()).factor("altitude").effect == pytest.approx(penalty)


def test_heavy_minutes_feel_altitude_more():
    sched = schedule(("2026-12-21", "DEN", "AAA"))
    def effect(minutes):
        return engine(season([minutes] * 10), sched).evaluate(hero()).factor("altitude").effect
    assert effect(36) < effect(22) < 0


def test_home_team_has_no_altitude_penalty():
    sched = schedule(("2026-12-20", "DEN", "AAA"), ("2026-12-21", "DEN", "BBB"))
    context = engine(sched=sched, today=date(2026, 12, 21)).evaluate(hero("DEN"))
    assert context.factor("altitude").effect == 0


def test_road_back_to_back_at_altitude_is_modest():
    sched = schedule(("2026-12-20", "LAL", "AAA"), ("2026-12-21", "DEN", "AAA"))
    context = engine(sched=sched, today=date(2026, 12, 21)).evaluate(hero())
    assert context.factor("fatigue").effect == -0.025
    assert context.factor("altitude").effect == pytest.approx(-0.0275)
    assert -SITUATIONAL_CAP <= situational(context) < -0.05


def test_home_back_to_back_costs_less():
    sched = schedule(("2026-12-20", "AAA", "BBB"), ("2026-12-21", "AAA", "BBB"))
    context = engine(sched=sched, today=date(2026, 12, 21)).evaluate(hero())
    assert context.factor("fatigue").effect == -0.015


def test_situational_penalties_stop_at_the_cap():
    rows = []
    for i in range(10):  # strong BBB hammers weak opponents; Hero plays poorly on the road
        day = f"2026-12-{i + 1:02d}"
        rows += [row(i, day, 1, "Hero Guy", "AAA", "DEN", minutes=38, home=i % 2,
                     pts=30 if i % 2 else 2),
                 row(i, day, 9, "Big", "DEN", "AAA", pts=80)]
    sched = schedule(("2026-12-20", "LAL", "AAA"), ("2026-12-21", "DEN", "AAA"))
    context = engine(pd.DataFrame(rows, columns=GAME_COLUMNS), sched,
                     date(2026, 12, 21)).evaluate(hero())
    assert context.factor("cap").effect > 0
    assert situational(context) == pytest.approx(-SITUATIONAL_CAP)


def test_four_in_six_and_rest_edge():
    heavy = schedule(*[(f"2026-12-{d}", "AAA", "BBB") for d in (20, 22, 23, 25)])
    assert engine(sched=heavy)._fatigue("AAA", "BBB", date(2026, 12, 25), False).effect == -0.02
    rested = schedule(("2026-12-18", "AAA", "CCC"), ("2026-12-20", "BBB", "CCC"),
                      ("2026-12-21", "AAA", "BBB"))
    assert engine(sched=rested)._fatigue("AAA", "BBB", date(2026, 12, 21), False).effect == 0.01


@pytest.mark.parametrize("minutes, points, words", [
    ([30] * 10, 75, "Unsustainable hot"), ([30] * 10, 25, "Unlucky cold"),
    ([20] * 5 + [34] * 5, 50, "Real role breakout.")])
def test_shot_quality_hook_separates_luck_from_role(minutes, points, words):
    shooting = {"points": points, "xpts": 50, "games": 5}
    context = engine(season(minutes)).evaluate(hero(), shooting=shooting)
    assert words in context.shooting_note
    assert context.luck_delta == pytest.approx((points - 50) / 5)


@pytest.mark.parametrize("bad", [None, {}, {"points": 1}, {"points": "x", "xpts": 1, "games": 1},
                                 {"points": 1, "xpts": 1, "games": 0}])
def test_missing_shot_data_is_ignored(bad):
    assert form.shooting_read(bad, None) == (None, "")


def test_positions_load_and_fail_safely(tmp_path):
    assert load_positions(tmp_path / "none").message
    saved = tmp_path / "players.json"
    saved.write_text('{"1": {"full_name": "Hero Guy", "position": "PG", "active": true, '
                     '"team": "AAA"}, "2": {"full_name": "Hero Guy", "position": "C"}, "3": 5}')
    assert load_positions(saved).data == {"hero guy": "G"}


def test_backtest_weights_match_the_engine_and_stay_positive():
    records = [{"date": "2026-12-01", "baseline": 20.0, "actual": 20.0 + i % 5,
                "factors": [engine(season([20] * 5 + [34] * 5)).evaluate(hero()).factor("role")],
                "guess": None} for i in range(50)]
    fitted = backtest_factors.fit(records, 1.0)
    assert all(fitted[name] > 0 for name in WEIGHTS)
    factor = records[0]["factors"][0]
    assert factor.effect == weighted("role", factor.signals, WEIGHTS)


def test_off_day_blank_team_and_unknown_player_do_not_crash():
    context = engine().evaluate(Player("x", "Brand New Rookie"))
    assert context.multiplier == 1.0
    assert context.next_game is None
    assert not context.factor("role").available


def test_bad_data_is_caught():
    broken = schedule(("not-a-date", "AAA", "BBB"))
    assert engine(sched=broken).evaluate(hero()).multiplier == 1.0


def test_out_player_is_marked():
    assert engine().evaluate(hero(status="O")).playing is False


def test_missing_files_give_messages(tmp_path):
    nothing = tmp_path / "none"
    games = load_games(nothing, nothing)
    assert not games.ok and games.message and games.data.empty
    assert load_games(nothing, SAMPLE_FILE).from_cache
    assert load_schedule(nothing).message and load_arenas(nothing).message


def test_all_30_arenas_and_demo_league_work_offline():
    assert len(ARENAS["arenas"]) == 30
    built = ContextEngine(load_games(SAMPLE_FILE, SAMPLE_FILE).data, load_schedule().data,
                          ARENAS, date(2026, 12, 28), {})
    league = load_demo_league()
    contexts = built.evaluate_league(league)
    assert len(contexts) >= len(league.waiver_pool)
    assert all(0.75 <= c.multiplier <= 1.25 for c in contexts.values())
    assert not any(c.factor("error") for c in contexts.values())


def boxscore(game_id):
    player = {"personId": 1, "name": "Hero Guy", "statistics": {"minutes": "PT30M30.00S", "points": 9}}
    return {"gameId": game_id, "gameStatus": 3, "gameEt": "2026-12-01T19:00:00-05:00",
            "homeTeam": {"teamTricode": "AAA", "players": [player]},
            "awayTeam": {"teamTricode": "BBB", "players": []}}


def test_only_this_season_is_accepted():
    assert minutes_to_float("PT30M30.00S") == 30.5
    assert rows_from_boxscore(boxscore("0022600001"))[0]["pts"] == 9
    assert rows_from_boxscore(boxscore("0022500001")) == []
    assert rows_from_boxscore(None) == []


def test_fetcher_never_requests_last_season(tmp_path, monkeypatch):
    asked = []

    def fake(game_id, **_):
        asked.append(game_id)
        return Result(ok=True, data=boxscore(game_id))

    monkeypatch.setattr("src.fetch_game_logs.get_boxscore", fake)
    games = [{"gameId": "0022500001", "final": True}, {"gameId": "0022600001", "final": True},
             {"gameId": "0022600002", "final": False}]
    out = tmp_path / "games.csv"
    assert fetch_games(games, out, sleep=lambda _: None) == 1
    assert asked == ["0022600001"]
    assert fetch_games(games, out, sleep=lambda _: None) == 0  # restarting skips saved games


def test_refresh_resumes_and_only_then_replaces_the_file(tmp_path, monkeypatch):
    games_file = tmp_path / "games.csv"
    ids = ["0022600001", "0022600002"]
    old = [{"gameId": g, "date": "2026-12-01", "personId": 1, "name": "Hero Guy", "team": "AAA",
            "opp": "BBB"} for g in ids]
    pd.DataFrame(old, columns=BASE_COLUMNS).to_csv(games_file, index=False)
    before, up, asked, pauses = games_file.read_text(), {ids[0]}, [], []

    def fake(game_id, **_):
        asked.append(game_id)
        game = boxscore(game_id)
        game["homeTeam"]["players"][0]["statistics"] |= {"fieldGoalsMade": 4, "freeThrowsMade": 1}
        return Result(ok=game_id in up, data=game)

    monkeypatch.setattr("src.fetch_game_logs.get_boxscore", fake)
    with pytest.raises(FetchStopped):  # second game blocked: nothing replaced
        refresh_games(games_file, sleep=pauses.append)
    assert games_file.read_text() == before and pauses[0] == PAUSE_SECONDS
    asked.clear()
    up.add(ids[1])
    assert refresh_games(games_file, sleep=pauses.append) == 2
    assert asked == [ids[1]]  # picked up where it stopped
    assert list(pd.read_csv(games_file)["fgm"]) == [4, 4]
    assert not (tmp_path / "games.refresh.csv").exists()
