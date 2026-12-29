"""Advisor tests. Everything here is made up and offline."""

from datetime import date

import pandas as pd
import pytest

from src.adapters.base import LeagueContext, Matchup, Player, ScoringSettings, Team
from src.adapters.demo_adapter import NINE_CATEGORIES, POINT_WEIGHTS, load_demo_league
from src.advisor import matchup_optimizer as planner
from src.advisor import player_stats, streaming_optimizer as streaming
from src.advisor import trade_optimizer as trading
from src.advisor.scoring_translator import Board
from src.factors.context_engine import ContextEngine
from src.factors.game_data import (GAME_COLUMNS, SAMPLE_FILE, SCHEDULE_COLUMNS, empty_games,
                                   load_games)

TODAY = date(2026, 12, 28)  # a Monday
ESPN = {"PTS": 1, "FGM": 2, "FGA": -1, "FTM": 1, "FTA": -1}


def player(pid, pts, slot="BE", team="AAA", positions=("PG", "SG", "SF", "PF", "C"), gp=20,
           status="ACTIVE", **extra):
    stats = {"PTS": pts, "REB": 5, "AST": 3, "STL": 1, "BLK": 1, "TOV": 2, "3PM": 1,
             "FGM": pts * 0.4, "FGA": pts * 0.8, "FTM": pts * 0.15, "FTA": pts * 0.2,
             "GP": gp, **extra}
    return Player(str(pid), f"Player {pid}", team, list(positions), status, slot, stats)


def league(mine, theirs=(), free=(), slots=("UTIL", "UTIL", "BE"), kind="points",
           weights=None, categories=None, adds=3):
    me, them = Team("1", "Me", list(mine)), Team("2", "Them", list(theirs))
    scoring = ScoringSettings(kind, weights or ({"PTS": 1} if kind == "points" else {}),
                              list(categories or []), {"TOV"})
    return LeagueContext("demo", "t", "Test", "2026-27", scoring, list(slots), "faab", me,
                         [me, them], list(free), faab_remaining=50.0,
                         adds_remaining_this_week=adds)


def schedule(*games):
    rows = [{"gameId": f"00226{i:05d}", "date": d, "home": h, "away": a, "city": "",
             "neutral": False, "final": False} for i, (d, h, a) in enumerate(games)]
    return pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)


def board(lg, sched=None, shooting=None, games=None):
    games = empty_games() if games is None else games
    engine = ContextEngine(games, schedule() if sched is None else sched,
                           {"arenas": {}, "neutral_sites": {}}, TODAY, {})
    return Board(lg, games, engine, shooting=shooting or {})


def test_espn_default_points_count_makes_and_misses():
    lg = league([player(1, 20, FGM=8, FGA=15, FTM=3, FTA=4)], weights=ESPN)
    assert board(lg).of(lg.my_team.roster[0]).raw_value == 20 + 16 - 15 + 3 - 4


@pytest.mark.parametrize("categories", [NINE_CATEGORIES,
                                        [c for c in NINE_CATEGORIES if c != "TOV"]])
def test_category_leagues_use_volume_and_lower_is_better(categories):
    low = player(1, 10, FGM=1, FGA=2, TOV=1)       # 50% on 2 shots
    high = player(2, 10, FGM=8, FGA=16, TOV=4)     # 50% on 16 shots
    bad = player(3, 10, FGM=3, FGA=9, TOV=2)
    b = board(league([low, high, bad], kind="h2h_categories", categories=categories))
    z = {p.player_id: b.scorer.z_scores(b.of(p).stats.shrunk) for p in (low, high, bad)}
    assert z["2"]["FG%"] > z["1"]["FG%"] > z["3"]["FG%"]
    assert ("TOV" in z["1"]) == ("TOV" in categories)
    if "TOV" in categories:
        assert z["1"]["TOV"] > 0 > z["2"]["TOV"]


def test_roto_reports_weak_categories_without_a_matchup():
    lg = league([player(1, 5, REB=1, AST=1)], [player(2, 30, REB=12, AST=9)],
                kind="roto", categories=["PTS", "REB", "AST"])
    titles = [a.title for a in planner.category_actions(board(lg))]
    assert titles and "REB" in titles[0]


def test_unsupported_rules_are_reported_not_silently_zeroed():
    b = board(league([player(1, 10)], weights={"PTS": 1, "TECH": -3}))
    assert b.scorer.unsupported == ["TECH"]
    assert any("TECH" in n for n in b.notices)


def test_small_samples_are_pulled_toward_average_and_flagged():
    star, regulars = player(1, 40, gp=2), [player(i, 10) for i in range(2, 6)]
    b = board(league([star, *regulars]))
    assert b.of(star).low_confidence and b.of(star).raw_value == 40
    assert b.of(star).value == pytest.approx(10 + 30 * 2 / 7)
    assert not b.of(regulars[0]).low_confidence


def test_game_logs_fill_blank_stats_with_and_without_makes():
    rows = [dict(zip(GAME_COLUMNS, [f"00226{i:05d}", "2026-12-01", 7, "Sleeper Guy", "AAA",
                                    "BBB", 1, 30, 20, 15, 4, 2, 1, 5, 3, 1, 0, 2, 8, 2]))
            for i in range(6)]
    blank = Player("9", "Sleeper Guy", "AAA", ["PG"], lineup_slot="BE")
    real = player_stats.raw_stats(blank, player_stats.log_averages(pd.DataFrame(rows)))
    assert (real.games, real.raw["FGM"], real.raw["FTM"], real.estimated) == (6, 8, 2, False)
    old = pd.DataFrame(rows).drop(columns=["fgm", "ftm"])
    guess = player_stats.raw_stats(blank, player_stats.log_averages(old))
    assert guess.estimated and 0 < guess.raw["FGM"] <= 15


def test_old_game_files_still_load(tmp_path):
    path = tmp_path / "old.csv"
    load_games(SAMPLE_FILE, SAMPLE_FILE).data.drop(columns=["fgm", "ftm"]).to_csv(path, index=False)
    loaded = load_games(path, path)
    assert loaded.ok and loaded.data["fgm"].isna().all()


@pytest.mark.parametrize("protected", [
    player(9, 1, gp=2),                     # too few games
    player(9, 1, slot="IR"),                # on IR
    player(9, 35, status="OUT"),            # strong producer who is hurt
])
def test_protected_players_are_never_dropped(protected):
    roster = [player(1, 20, "UTIL"), player(2, 12, "UTIL"), protected]
    lg = league(roster, [player(5, 20), player(6, 20)], [player(3, 25, team="CCC")])
    b = board(lg, schedule(("2026-12-29", "CCC", "AAA")))
    assert protected not in streaming.drop_options(b)
    ideas, _ = streaming.find_streamers(b)
    assert all(idea.drop != protected.name for idea in ideas)


def test_streaming_finds_back_to_backs_and_respects_adds():
    sched = schedule(("2026-12-29", "CCC", "BBB"), ("2026-12-30", "BBB", "CCC"))
    lg = league([player(1, 8, "UTIL"), player(2, 9, "UTIL"), player(4, 7)],
                [player(5, 20), player(6, 20)], [player(3, 15, team="CCC")])
    ideas, message = streaming.find_streamers(board(lg, sched))
    assert not message and ideas[0].drop == "Player 4"
    assert "Back-to-back" in ideas[0].tags and ideas[0].used_games == 2
    lg.adds_remaining_this_week = 0
    assert streaming.find_streamers(board(lg, sched)) == ([], "You have no adds left this week.")


def test_off_day_week_says_so():
    lg = league([player(1, 8)], free=[player(3, 15)])
    assert "No NBA games" in streaming.find_streamers(board(lg))[1]


def two_for_one(star_pts, a_pts, b_pts, my_bench=18):
    mine = [player(1, a_pts, "UTIL"), player(2, b_pts, "UTIL"), player(3, 30, "UTIL"),
            player(4, my_bench)]
    theirs = [player(5, star_pts, "UTIL"), player(6, 8, "UTIL"), player(7, 6, "UTIL"),
              player(8, 30)]
    lg = league(mine, theirs, [player(f, 10) for f in (20, 21, 22)],
                slots=("UTIL", "UTIL", "UTIL", "BE"))
    return lg, board(lg)


def test_two_mediocre_players_do_not_buy_a_star():
    lg, b = two_for_one(star_pts=35, a_pts=16, b_pts=16)
    mine, theirs = lg.all_teams
    assert trading.evaluate_trade(b, theirs, mine.roster[:2], theirs.roster[:1]) is None


def test_two_for_one_counts_the_open_spot_and_the_forced_drop():
    lg, b = two_for_one(star_pts=32, a_pts=21, b_pts=22)
    mine, theirs = lg.all_teams
    trade = trading.evaluate_trade(b, theirs, mine.roster[:2], theirs.roster[:1])
    assert trade and trade.fill and not trade.drop
    # I get 32 plus a 10-point free agent for 43, and my 18-point bench player steps in.
    assert trade.their_gain > 0 and trade.my_gain > 0


def test_two_for_one_charges_the_receiving_side_for_its_drop():
    lg, _ = two_for_one(star_pts=32, a_pts=21, b_pts=22)
    mine, theirs = lg.all_teams
    theirs.roster[1:3] = [player(6, 20, "UTIL"), player(7, 20, "UTIL")]
    # Their weakest is now worth 20, so cutting it makes the deal a bad one for them.
    assert trading.evaluate_trade(board(lg), theirs, mine.roster[:2], theirs.roster[:1]) is None


def test_low_confidence_players_are_never_traded():
    lg = load_demo_league("h2h_categories")
    b = Board(lg, as_of=TODAY)
    shaky = {v.player.name for v in b.values.values() if v.low_confidence}
    assert {"Anthony Edwards", "Kawhi Leonard", "Paolo Banchero"} <= shaky
    for trade in trading.find_trades(b, limit=20):
        assert not shaky & set(trade.give + trade.receive + [trade.drop])
    for person in shaky:
        owner = b.values[next(k for k, v in b.values.items() if v.player.name == person)]
        assert b.protected(owner.player)


def test_sell_high_needs_luck_without_a_bigger_role():
    lucky, cold = player(1, 20), player(2, 20)
    shooting = {"1": {"points": 80, "xpts": 60, "games": 8},
                "2": {"points": 40, "xpts": 60, "games": 8}}
    flags = trading.find_flags(board(league([lucky], [cold]), shooting=shooting))
    assert {(f.player_id, f.label) for f in flags} == {("1", "sell_high"), ("2", "buy_low")}


@pytest.mark.parametrize("kind", ["points", "h2h_categories"])
def test_demo_plan_is_ranked_and_complete(kind):
    plan = planner.build_action_plan(load_demo_league(kind), as_of=TODAY)
    ranks = [a.priority for a in plan.actions]
    assert ranks and ranks == sorted(ranks)
    assert not any("Couldn't work out" in n for n in plan.notices)


def test_broken_or_empty_league_never_raises():
    empty = league([], slots=())
    assert planner.build_action_plan(empty, games=empty_games(), as_of=TODAY).notices
    broken = load_demo_league()
    broken.my_team = None
    assert planner.build_action_plan(broken, as_of=TODAY).notices


# --- Phase 5 hardening: six ways advice could ruin a team ---------------------------

def hot(trend=None):
    out = {"points": 80, "xpts": 60, "games": 8}
    return out if trend is None else {**out, "xpts_trend": trend}


def season_logs(name, minutes):
    """One player's game logs, plus a teammate so team totals make sense."""
    rows = []
    for i, played in enumerate(minutes):
        for person, who, mins in ((1, name, played), (2, "Filler Mate", 30)):
            rows.append(dict(zip(GAME_COLUMNS, [
                f"00226{i:05d}", f"2026-11-{i + 1:02d}", person, who, "AAA", "BBB", 1, mins,
                mins * 0.6, mins * 0.45, 3, 2, 1, 5, 3, 1, 0, 1, mins * 0.2, 2])))
        rows.append(dict(zip(GAME_COLUMNS, [
            f"00226{i:05d}", f"2026-11-{i + 1:02d}", 3, "Other Side", "BBB", "AAA", 0, 30,
            15, 12, 3, 2, 1, 5, 3, 1, 0, 1, 6, 2])))
    return pd.DataFrame(rows, columns=GAME_COLUMNS)


@pytest.mark.parametrize("minutes,trend,label", [
    ([30] * 12, 0.5, "sell_high"),              # hot, flat role
    ([20] * 6 + [34] * 6, 1.5, "breakout"),     # minutes and xPTS rose together
    ([20] * 6 + [34] * 6, -1.0, "sell_high"),   # more minutes, worse shot quality
])
def test_scenario1_sell_high_versus_real_breakout(minutes, trend, label):
    lg = league([player(1, 20)], [player(2, 20)])
    b = board(lg, shooting={"1": hot(trend)}, games=season_logs("Player 1", minutes))
    assert [f.label for f in trading.find_flags(b)] == [label]
    if label == "breakout":
        assert all("Player 1" not in t.give for t in trading.find_trades(b))


def busy_week():
    return schedule(("2026-12-29", "CCC", "BBB"), ("2026-12-30", "BBB", "CCC"),
                    ("2027-01-01", "CCC", "BBB"))


@pytest.mark.parametrize("keeper,shooting", [
    (player(4, 22), None),                                   # strong ROS starter
    (player(4, 7, "UTIL", status="QUESTIONABLE"), None),     # day-to-day starter
    (player(4, 7), {"4": {"points": 30, "xpts": 60, "games": 8}}),  # cold buy-low
])
def test_scenario2_never_drops_a_player_worth_keeping(keeper, shooting):
    lg = league([player(1, 25, "UTIL"), player(2, 25, "UTIL"), keeper],
                [player(5, 20), player(6, 20)], [player(3, 9, team="CCC")])
    b = board(lg, busy_week(), shooting)
    assert b.protected(keeper)
    assert all(i.drop != keeper.name for i in streaming.find_streamers(b)[0])


def test_scenario2_will_not_give_up_season_value_for_extra_games():
    lg = league([player(1, 25, "UTIL"), player(2, 25, "UTIL"), player(4, 17)],
                [player(5, 20), player(6, 20)], [player(3, 8, team="CCC")])
    assert streaming.find_streamers(board(lg, busy_week()))[0] == []


NINE_LINE = ["PTS", "REB", "AST", "FT%"]


def punt_league(mine_matchup=None, theirs_matchup=None, **kw):
    """My team is great at rebounds and hopeless at free throws."""
    def big(pid, **extra):
        return player(pid, 15, "UTIL", REB=12, FTM=1, FTA=4, **extra)

    def guard(pid):
        return player(pid, 15, REB=4, FTM=4, FTA=4.5)

    teams = [Team(str(n), f"T{n}", [guard(n * 10), guard(n * 10 + 1)]) for n in (2, 3)]
    mine = Team("1", "Me", [big(1), big(2)])
    lg = LeagueContext("demo", "p", "Punt", "2026-27",
                       ScoringSettings("h2h_categories", {}, NINE_LINE, {"TOV"}),
                       ["UTIL", "UTIL", "BE"], "faab", mine, [mine, *teams],
                       [player(90, 9, team="CCC"),
                        player(91, 15, REB=1), player(92, 15, REB=1)], adds_remaining_this_week=3)
    return lg


def test_scenario3_punted_category_is_ignored_by_trades_and_streaming():
    lg = punt_league()
    b = board(lg)
    assert b.punted(lg.my_team) == {"FT%"}
    assert trading.need_weights(b, lg.my_team)["FT%"] == 0
    assert streaming.category_weights(b)["FT%"] == 0
    assert trading.breaks_strength(b, lg.waiver_pool[1:])       # gives away rebounding
    assert not trading.breaks_strength(b, lg.my_team.roster)


def test_scenario3_hopeless_weekly_deficit_gets_no_weight():
    lg = punt_league()
    lg.current_matchup = Matchup(3, "2", my_categories={"AST": 20, "PTS": 95},
                                 opponent_categories={"AST": 60, "PTS": 100})
    weights = streaming.category_weights(board(lg))
    assert weights["AST"] == 0 and weights["PTS"] > 1


def ratio_league(their_reb):
    """A narrow FG% lead. their_reb decides whether rebounds are still in play."""
    chucker = player(3, 30, team="CCC", FGM=7, FGA=24, TOV=6, REB=14)
    lg = league([player(1, 10, "UTIL"), player(2, 10, "UTIL"), player(4, 1)],
                [player(5, 10), player(6, 10)], [chucker], kind="h2h_categories",
                categories=["FG%", "PTS", "REB"])
    lg.current_matchup = Matchup(3, "2",
                                 my_categories={"FG%": 0.50, "PTS": 200, "REB": 80},
                                 opponent_categories={"FG%": 0.49, "PTS": 120,
                                                      "REB": their_reb})
    return lg, chucker


def test_scenario4_protects_a_narrow_ratio_lead():
    lg, chucker = ratio_league(their_reb=40)  # counting stats already decided
    b = board(lg, busy_week())
    assert streaming.threatens(b, chucker, ["FG%"]) == ["FG%"]
    assert streaming.find_streamers(b)[0] == []
    lg, _ = ratio_league(their_reb=82)        # rebounds still close: warn instead
    ideas, _ = streaming.find_streamers(board(lg, busy_week()))
    assert ideas and any("flip" in w for w in ideas[0].warnings)


def test_scenario5_uses_the_open_ir_slot_before_any_drop():
    hurt = player(4, 22, "UTIL", status="OUT")
    lg = league([player(1, 8, "UTIL"), player(2, 9), hurt], [player(5, 20), player(6, 20)],
                [player(3, 15, team="CCC")], slots=("UTIL", "UTIL", "BE", "IR"))
    b = board(lg, busy_week())
    ideas, _ = streaming.find_streamers(b)
    assert ideas and ideas[0].ir_move == hurt.name and ideas[0].drop == ""
    plan = planner.build_action_plan(lg, board=b)
    assert any(a.title.startswith(f"Move {hurt.name} to IR + Free Add") for a in plan.actions)
    assert not any(a.title == f"Move {hurt.name} to IR" for a in plan.actions)


def test_scenario6_only_games_with_a_lineup_slot_count():
    lg = league([player(1, 30, "UTIL", team="CCC"), player(2, 30, "UTIL", team="CCC"),
                 player(4, 5)], [player(5, 20), player(6, 20)], [player(3, 12, team="CCC")])
    assert streaming.find_streamers(board(lg, busy_week()))[0] == []  # always jammed


def test_scenario6_last_add_needs_a_bigger_gain_and_warns():
    one_game = schedule(("2026-12-29", "CCC", "BBB"))
    def make(pts, adds):
        return league([player(1, 9, "UTIL"), player(2, 9, "UTIL"), player(4, 7)],
                      [player(5, 20), player(6, 20)], [player(3, pts, team="CCC")], adds=adds)

    assert streaming.find_streamers(board(make(12, 3), one_game))[0]
    ideas, message = streaming.find_streamers(board(make(12, 1), one_game))
    assert ideas == [] and "one add left" in message
    big, _ = streaming.find_streamers(board(make(30, 1), one_game))
    assert big and any("last add" in w for w in big[0].warnings)


# --- Phase 7 regressions ---

@pytest.mark.parametrize("kind", ["points", "h2h_categories"])
def test_no_rostered_player_is_ever_a_waiver_add(kind):
    from dataclasses import replace

    from src.adapters.demo_adapter import load_demo_league
    from src.advisor.matchup_optimizer import build_action_plan

    base = load_demo_league(kind)
    # A faulty site response: every rostered player is also listed as free.
    leaked = [replace(p, lineup_slot=None, player_id=f"fa-{p.player_id}")
              for t in base.all_teams for p in t.roster]
    league = replace(base, waiver_pool=leaked + base.waiver_pool)
    taken = {p.name for t in league.all_teams for p in t.roster}
    assert not taken & {p.name for p in league.waiver_pool}
    plan = build_action_plan(league)
    assert plan.streamers and not taken & {s.name for s in plan.streamers}
    adds = [a for a in plan.actions if a.kind == "stream"]
    assert adds and not any(taken & set(a.players) for a in adds)


@pytest.mark.parametrize("slot", ["PG", "G", "UTIL"])
def test_empty_active_slot_is_urgent(slot):
    from src.adapters.demo_adapter import load_demo_league
    from src.advisor.matchup_optimizer import URGENT, build_action_plan

    league = load_demo_league("points")
    starter = next(p for p in league.my_team.roster if p.lineup_slot == slot)
    starter.lineup_slot = "BE"  # the slot is now empty and a healthy player sits
    starter.injury_status = "ACTIVE"
    plan = build_action_plan(league)
    first = plan.actions[0]
    assert first.priority == URGENT and first.title.startswith(f"Fill your empty {slot} slot")
    chosen = next(p for p in league.my_team.roster if p.name == first.players[0])
    assert chosen.lineup_slot == "BE" and chosen.injury_status != "OUT"
    # No other advice may tell you to start the same player a second time.
    assert not any(a.title.startswith(f"Start {chosen.name}") for a in plan.actions)


def test_empty_slot_with_no_healthy_bench_is_not_flagged():
    from src.adapters.demo_adapter import load_demo_league
    from src.advisor.matchup_optimizer import build_action_plan

    league = load_demo_league("points")
    next(p for p in league.my_team.roster if p.lineup_slot == "PG").lineup_slot = "BE"
    for player in league.my_team.roster:
        if player.lineup_slot == "BE":
            player.injury_status = "OUT"
    assert not any("empty" in a.title for a in build_action_plan(league).actions)
