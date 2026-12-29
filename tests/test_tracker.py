"""The accuracy log: what gets recorded, and how it is graded."""

from datetime import date, timedelta
from types import SimpleNamespace

import pandas as pd

from src import tracker

CALL = date(2026, 12, 14)  # a Monday


def game_log(before: int, after: int, start: date = CALL) -> pd.DataFrame:
    """10 games before the call scoring `before`, 6 after it scoring `after`."""
    days = [(start - timedelta(n), before) for n in range(1, 11)]
    days += [(start + timedelta(n), after) for n in range(1, 7)]
    return pd.DataFrame([{"personId": 7, "name": "Test Guard", "date": d.isoformat(),
                          "pts": pts, "reb": 0, "ast": 0, "stl": 0, "blk": 0, "tov": 0}
                         for d, pts in days])


def plan(*flags, streamers=()):
    return SimpleNamespace(flags=[SimpleNamespace(label=k, name=n) for k, n in flags],
                           streamers=[SimpleNamespace(name=n) for n in streamers])


REAL = SimpleNamespace(is_demo=False, platform="sleeper")


def logged(tmp_path, kind, before, after):
    path = tmp_path / "log.csv"
    games = game_log(before, after)
    known = games[games["date"] < CALL.isoformat()]
    item = plan(streamers=["Test Guard"]) if kind == "streamer" else plan((kind, "Test Guard"))
    assert tracker.log_calls(item, REAL, known, CALL, path).data == 1
    return tracker.read_log(path).data, games


def test_grading_each_kind_of_call(tmp_path):
    for i, (kind, before, after, expected) in enumerate([
            ("sell_high", 20, 12, "Hit"), ("sell_high", 20, 25, "Miss"),
            ("buy_low", 10, 18, "Hit"), ("buy_low", 10, 8, "Miss"),
            ("breakout", 20, 19, "Hit"), ("breakout", 20, 10, "Miss"),
            ("streamer", 10, 14, "Hit"), ("streamer", 10, 3, "Miss")]):
        log, games = logged(tmp_path / str(i), kind, before, after)
        assert tracker.grade(log, games)["status"].iloc[0] == expected, (kind, before, after)


def test_stays_pending_until_enough_later_games(tmp_path):
    log, games = logged(tmp_path, "sell_high", 20, 5)
    early = games[games["date"] <= (CALL + timedelta(2)).isoformat()]
    graded = tracker.grade(log, early)
    assert graded["status"].iloc[0] == "Pending"
    assert tracker.record(graded)[0]["hit_rate"] is None


def test_no_demo_calls_and_no_repeats(tmp_path):
    path, games = tmp_path / "log.csv", game_log(10, 10)
    demo = SimpleNamespace(is_demo=True, platform="demo")
    assert tracker.log_calls(plan(("buy_low", "Test Guard")), demo, games, CALL, path).data == 0
    assert not path.exists()
    call = plan(("buy_low", "Test Guard"), ("buy_low", "Nobody Known"))
    assert tracker.log_calls(call, REAL, games, CALL, path).data == 1
    assert tracker.log_calls(call, REAL, games, CALL + timedelta(1), path).data == 0


def test_damaged_log_is_never_overwritten(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text("not,a,real\nlog,file,here\n")
    assert not tracker.read_log(path).ok
    result = tracker.log_calls(plan(("buy_low", "Test Guard")), REAL, game_log(1, 1), CALL, path)
    assert not result.ok
    assert path.read_text().startswith("not,a,real")
