"""Phase 8C: minutes model, injury redistribution, blowout, quantiles and the gate."""

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import quantiles
from src.adapters.base import Matchup, Player
from src.advisor import matchup_optimizer as planner
from src.factors import backtest_factors as backtest
from src.factors import phase8c
from src.factors.context_engine import WEIGHTS, ContextEngine
from src.factors.game_data import GAME_COLUMNS
from src.factors.rotation import Mate
from tests.test_advisor import board, league, player, schedule
from tests.test_factors import row, schedule as factor_schedule

METRICS = json.loads((Path(__file__).resolve().parents[1] / "models"
                      / "context_metrics.json").read_text())
GATE = METRICS["phase_8c"]


def logs(minutes, per_minute=1.0):
    return pd.DataFrame({"minutes": minutes, "production": [m * per_minute for m in minutes],
                         "ast": [1] * len(minutes)})


# --- Minutes x points per minute ---

def test_recent_games_weigh_more():
    assert phase8c.ewma([10] * 5 + [30], 5) > np.mean([10] * 4 + [30])
    assert phase8c.ewma([20, 20, 20], 10) == pytest.approx(20)


def test_minutes_model_follows_a_rotation_change():
    up = phase8c.minutes_model(logs([18] * 8 + [32] * 3), 0.5, 1.0)
    down = phase8c.minutes_model(logs([32] * 8 + [18] * 3), 0.5, 1.0)
    assert up > 0.1 and down < -0.1
    assert abs(up) <= phase8c.MODEL_CAP
    assert phase8c.minutes_model(logs([30] * 4), 0.5, 1.0) is None  # too few games
    assert phase8c.minutes_model(None, 0.5, 1.0) is None


# --- Redistribution ---

def mate(key, group, minutes=30.0):
    return Mate(key, key.title(), group, minutes, 20.0, frozenset())


def test_vacated_minutes_go_to_the_same_position_and_ball_handlers():
    mates = [mate("star", "G", 34), mate("guard", "G"), mate("forward", "F"),
             mate("point", "F"), mate("big", "C")]
    handlers = {"star", "point"}

    def share(key, group):
        return phase8c.redistribution(mates, {"star": 1.0}, key, group, handlers, 30)[0]

    assert share("guard", "G") > share("point", "F") > share("forward", "F") > 0
    total = sum(share(m.key, m.group) for m in mates[1:]) * 30
    assert total == pytest.approx(34)  # exactly the vacated minutes, no more


def test_a_bench_absence_moves_nothing():
    mates = [mate("sub", "G", 14), mate("guard", "G")]
    assert phase8c.redistribution(mates, {"sub": 1.0}, "guard", "G", set(), 30) == (0.0, [])
    assert phase8c.redistribution_effect(9.0, 1.0) == phase8c.REDISTRIBUTION_CAP


def test_the_engine_uses_redistribution_for_an_absent_starter():
    rows = []
    for i in range(12):
        day = f"2026-12-{i + 1:02d}"
        rows += [row(i, day, 1, "Same Spot", "AAA", "BBB", minutes=28),
                 row(i, day, 2, "Star Man", "AAA", "BBB", minutes=36, fga=25),
                 row(i, day, 3, "Other Spot", "AAA", "BBB", minutes=28),
                 row(i, day, 4, "Other Side", "BBB", "AAA", home=0)]
    games = pd.DataFrame(rows, columns=GAME_COLUMNS)
    engine = ContextEngine(games, factor_schedule(("2026-12-20", "AAA", "BBB")),
                           {"arenas": {}, "neutral_sites": {}}, date(2026, 12, 20),
                           {"same spot": "G", "star man": "G", "other spot": "C"})
    out = [Player("s", "Star Man", "AAA", ["PG"], "OUT")]
    boosts = {n: engine.evaluate(Player(n, n, "AAA"), out).factor("injuries")
              for n in ("Same Spot", "Other Spot")}
    assert boosts["Same Spot"].effect > boosts["Other Spot"].effect > 0
    assert "Missing starter(s): Star Man" in boosts["Same Spot"].note


# --- Blowout ---

def test_blowout_trims_starters_and_feeds_high_usage_reserves():
    assert phase8c.blowout(20, 34, 25, 0.002) < 0 < phase8c.blowout(-20, 18, 25, 0.002)
    assert phase8c.blowout(5, 34, 25, 0.002) == 0  # close game
    assert phase8c.blowout(20, 18, 12, 0.002) == 0  # low-usage reserve
    assert abs(phase8c.blowout(99, 34, 25, 0.01)) == phase8c.BLOWOUT_CAP


# --- Floor / median / ceiling ---

@pytest.mark.skipif(sys.version_info < (3, 12) and quantiles.load() is None,
                    reason="the saved model needs the newer scikit-learn of Python 3.12+")
def test_quantiles_are_ordered_and_missing_models_are_harmless(tmp_path):
    history = logs([28, 30, 26, 32, 29, 31, 27, 30, 33, 28])
    low, middle, high = quantiles.ratios(history, 1.0)
    assert 0 < low < middle < high
    assert quantiles.ratios(history.head(3), 1.0) is None and quantiles.ratios(None, 1.0) is None
    assert quantiles.load(tmp_path / "none.joblib") is None


def matchup_league(mine, theirs):
    lg = league([player(1, 20, "UTIL", "AAA"), player(2, 19, team="CCC")],
                [player(5, 20)], [player(3, 5)], slots=("UTIL", "BE"))
    lg.current_matchup = Matchup(1, "2", mine, theirs)
    return lg


@pytest.mark.parametrize("mine,theirs,expected", [
    (600, 400, "floor"), (400, 600, "ceiling"), (500, 490, ""), (0, 0, "")])
def test_posture_follows_the_score(mine, theirs, expected):
    assert board(matchup_league(mine, theirs)).posture() == expected


def test_start_sit_prefers_floor_or_ceiling_by_matchup(monkeypatch):
    ranges = {"Player 1": (0.9, 1.0, 1.1), "Player 2": (0.3, 1.0, 2.0)}
    sched = schedule(("2026-12-28", "AAA", "CCC"))
    swaps = {}
    for label, scores in (("ahead", (600, 400)), ("behind", (400, 600))):
        b = board(matchup_league(*scores), sched)
        monkeypatch.setattr(b, "range_ratios", lambda p: ranges.get(p.name))
        swaps[label] = [a.title for a in planner.start_sit_actions(b)]
    assert swaps["ahead"] == []  # keep the steady starter
    assert swaps["behind"] == ["Start Player 2 over Player 1"]


# --- The gate ---

def test_only_signals_that_passed_are_switched_on():
    assert phase8c.ENABLED == GATE["passed"]
    for step in GATE["steps"][1:]:
        current = GATE["steps"][0]
        better = step["mae"] <= current["mae"] \
            and step["validation_mae"] <= current["validation_mae"]
        assert step["enabled"] == better


def test_the_shipped_model_beats_the_old_one_and_uses_the_tested_weights():
    assert GATE["before"]["mae"] == pytest.approx(7.344, abs=0.001)
    assert GATE["after"]["mae"] <= GATE["before"]["mae"]
    assert METRICS["weights"]["shipped_fit_on_all_games"] == WEIGHTS
    assert GATE["quantiles"]["passed"] and quantiles.MODEL_FILE.exists()


def test_gate_keeps_a_signal_off_when_it_does_not_help():
    records = [{"date": f"2026-11-{1 + i % 28:02d}", "baseline": 20.0, "actual": 20.0,
                "factors": [], "guess": None, "gap": 30.0, "minutes": 34.0, "usage": 25.0}
               for i in range(200)]
    records.sort(key=lambda r: r["date"])
    plain, _ = backtest.gate_score(records)
    trimmed, _ = backtest.gate_score([backtest.with_blowout(r, 0.002) for r in records])
    assert trimmed["mae"] > plain["mae"]
