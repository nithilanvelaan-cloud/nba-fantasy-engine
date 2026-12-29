"""Phase 2: shot features, training, live NBA safety net and clip links. No internet."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import fetch_training_data as fetcher
from src import live_nba, xpts
from src.adapters.base import Result
from src.features import FEATURE_NAMES, build_features, clock_seconds, shots_from_actions
from src.train import load_shots, split_by_game, train

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_shots.csv"
NO_WAIT = {"sleep": lambda seconds: None}


@pytest.fixture(scope="module")
def shots():
    return load_shots(SAMPLE)


@pytest.fixture(scope="module")
def trained(shots, tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    return folder, train(shots, folder)


def test_only_field_goals_become_shots():
    actions = [{"actionType": "freethrow"}, {"actionType": "rebound"}, "junk", None,
               {"actionType": "3pt", "actionNumber": 8}]
    found = shots_from_actions(actions, "0022500001")
    assert list(found["actionNumber"]) == [8]
    assert shots_from_actions(None).empty


def test_features_survive_missing_and_odd_values():
    messy = pd.DataFrame([{"xLegacy": "oops", "actionType": None, "clock": "??"}])
    row = build_features(messy)
    assert list(row.columns) == FEATURE_NAMES
    assert np.isnan(row["x"][0]) and np.isnan(row["seconds_left"][0])
    assert row["is_three"][0] == 0


def test_features_read_shot_style_and_clock():
    shot = pd.DataFrame([{"actionType": "3pt", "subType": "Jump Shot",
                          "descriptor": "driving step back", "clock": "PT01M05.50S"}])
    row = build_features(shot).iloc[0]
    assert row["sub_jump shot"] == 1 and row["desc_step back"] == 1 and row["desc_driving"] == 1
    assert row["desc_pullup"] == 0
    assert clock_seconds("PT01M05.50S") == 65.5


def test_features_never_see_the_result(shots):
    flipped = shots.assign(shotResult=shots["shotResult"].map({"Made": "Missed", "Missed": "Made"}))
    pd.testing.assert_frame_equal(build_features(shots), build_features(flipped))


def test_split_keeps_games_whole(shots):
    train_set, test_set = split_by_game(shots)
    assert not set(train_set["gameId"]) & set(test_set["gameId"])
    assert len(train_set) and len(test_set)


def test_training_saves_model_and_scores(trained, shots):
    folder, metrics = trained
    assert (folder / "metrics.json").exists()
    assert {"model", "baseline_league_average", "baseline_2pt_vs_3pt"} <= set(metrics["test"])
    model = xpts.load_model(folder / "xpts_model.joblib")
    assert model.ok
    assert metrics["saved_model_shots"] == len(shots)  # final model learns from everything
    scored = xpts.score_shots(shots, model.data)
    assert scored["xfg"].between(0, 1).all()
    assert scored["clip_url"].notna().all()
    assert len(xpts.score_shots(shots.iloc[:0], model.data)) == 0


def test_missing_or_broken_model_gives_message(tmp_path):
    broken = tmp_path / "bad.joblib"
    broken.write_text("not a model")
    for path in (tmp_path / "nope.joblib", broken):
        result = xpts.load_model(path)
        assert not result.ok and "src.train" in result.message


def test_flags_hot_and_cold_with_the_right_clips():
    def row(player, number, result, xfg):
        return {"personId": player, "playerNameI": f"P{player}", "teamTricode": "BOS",
                "actionType": "3pt", "shotResult": result, "xfg": xfg, "xpts": xfg * 3,
                "points": 3 if result == "Made" else 0, "shotDistance": 25.0,
                "clip_url": f"url{number}"}
    scored = pd.DataFrame(
        [row(1, i, "Made", 0.2 + i / 100) for i in range(6)]
        + [row(2, 10 + i, "Missed", 0.3 + i / 100) for i in range(6)]
        + [row(3, 20, "Made", 0.1)])  # one lucky shot is not a streak
    flags = {f["person_id"]: f for f in xpts.flag_players(scored)}
    assert set(flags) == {1, 2}
    assert flags[1]["label"] == "hot" and flags[1]["clips"][0]["url"] == "url0"  # hardest make
    assert flags[2]["label"] == "cold" and flags[2]["clips"][0]["url"] == "url15"  # easiest miss
    assert xpts.flag_players(scored.iloc[:0]) == []


def test_clip_url_format_and_bad_input():
    assert live_nba.clip_url("0022600458", 8) == (
        "https://www.nba.com/stats/events/?GameEventID=8&GameID=0022600458&Season=2026-27&flag=1")
    assert live_nba.season_of("0022500001") == "2025-26"
    for game_id, number in [("abc", 1), (None, 1), ("0022600458", None),
                            ("0022600458", float("nan")), ("0022600458", -1)]:
        assert live_nba.clip_url(game_id, number) is None


class _Feed:
    """Stands in for an nba_api endpoint."""
    payload = None

    def __init__(self, **kwargs):
        pass

    def get_dict(self):
        if self.payload is None:
            raise ConnectionError("feed is down")
        return self.payload


def test_feed_down_uses_saved_copy_then_message(monkeypatch, tmp_path):
    monkeypatch.setattr(live_nba, "PlayByPlay", _Feed)
    result = live_nba.get_play_by_play("0022600458", cache_dir=tmp_path, **NO_WAIT)
    assert not result.ok and result.message

    monkeypatch.setattr(_Feed, "payload", {"game": {"actions": [{"actionType": "2pt"}]}})
    assert live_nba.get_play_by_play("0022600458", cache_dir=tmp_path, **NO_WAIT).ok

    monkeypatch.setattr(_Feed, "payload", {"surprise": "new format"})
    saved = live_nba.get_play_by_play("0022600458", cache_dir=tmp_path, **NO_WAIT)
    assert saved.ok and saved.from_cache and "saved data" in saved.message


def test_off_day_and_bad_game_id(monkeypatch):
    monkeypatch.setattr(live_nba, "ScoreBoard", _Feed)
    monkeypatch.setattr(_Feed, "payload", {"scoreboard": {"games": []}})
    result = live_nba.get_scoreboard(cache_dir=None, **NO_WAIT)
    assert result.ok and result.data == [] and "no NBA games" in result.message
    assert not live_nba.get_boxscore("../../etc", cache_dir=None).ok


def test_live_code_never_uses_stats_nba():
    source = (Path(live_nba.__file__)).read_text()
    assert "nba_api.stats" not in source and "from nba_api.live" in source


def test_fetcher_tells_a_block_from_the_end_of_the_schedule(monkeypatch, tmp_path):
    game = [{"actionType": "2pt", "actionNumber": 1, "shotResult": "Made"},
            {"actionType": "game", "subType": "end"}]
    state = {"blocked": True}

    def fake(game_id, **kwargs):
        ok = not state["blocked"] and int(game_id[-5:]) <= 3  # only 3 games exist
        ok = ok or (game_id == fetcher.KNOWN_GAME and not state["blocked"])
        return Result(ok=ok, data=game if ok else None)

    def unblock_after_a_minute(seconds):
        if seconds >= 60:
            state["blocked"] = False

    monkeypatch.setattr(fetcher, "get_play_by_play", fake)
    out = tmp_path / "shots.csv"
    assert fetcher.fetch_season(2025, out, sleep=unblock_after_a_minute) == 3
    assert fetcher.fetch_season(2025, out, sleep=unblock_after_a_minute) == 0  # no repeats

    state["blocked"] = True
    with pytest.raises(fetcher.FeedBlocked):
        fetcher.fetch_season(2026, out, sleep=lambda seconds: None)
