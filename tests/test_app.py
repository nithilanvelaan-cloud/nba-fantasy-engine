"""The web app, run headless. No test here may touch the internet."""

from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from src import tracker
from src.adapters.base import Result
from src.ui import connect, shots

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def blocked(*args, **kwargs):
        raise requests.ConnectionError("tests are offline")

    monkeypatch.setattr(requests, "get", blocked)
    monkeypatch.setattr(connect, "load_env", lambda: None)  # ignore the real .env
    monkeypatch.delenv("OWNER_MODE", raising=False)
    monkeypatch.setattr(tracker, "LOG_FILE", tmp_path / "log.csv")


def run() -> AppTest:
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    return app


def text(app: AppTest) -> str:
    kinds = (app.markdown, app.info, app.warning, app.error, app.caption)
    return "\n".join(str(e.value) for kind in kinds for e in kind)


def test_first_load_shows_demo_advice():
    app = run()
    assert [t.label for t in app.tabs] == ["Action Plan", "Long-Term", "Streamers", "Trades",
                                           "Shot Charts", "Model & Accuracy"]
    assert "Demo Mode" in text(app)
    assert any("Urgent" in m.value or "High Impact" in m.value for m in app.markdown)
    assert not app.error


def test_accuracy_numbers_come_from_the_metrics_files():
    values = [m.value for m in run().metric]
    for expected in ("0.638", "0.673", "7.344", "7.282", "7.428"):
        assert expected in values


def test_switching_to_nine_cat():
    app = run()
    app.radio(key="source").set_value(connect.DEMO_CAT).run()
    assert not app.exception and not app.error
    assert "Categories ahead" in [m.label for m in app.metric]


def test_mistyped_espn_id_shows_a_message_and_keeps_demo():
    app = run()
    app.radio(key="source").set_value(connect.MINE).run()
    app.selectbox(key="platform").set_value("ESPN").run()
    app.text_input(key="espn_id").input("abc")
    next(b for b in app.button if b.label == "Load league").click().run()
    assert not app.exception
    assert "ESPN league ID is a number" in text(app).replace("\\", "")
    assert "Demo Mode" in text(app)


@pytest.mark.parametrize("owner", [False, True])
def test_typed_espn_cookies_reach_only_the_loader(monkeypatch, owner):
    from src.adapters import espn_adapter

    seen = {}

    def fake(number, team_id=None, **options):
        seen.update(options, number=number)
        return Result(ok=False, message="stop here")

    monkeypatch.setattr(espn_adapter, "load_espn_league", fake)
    if owner:
        monkeypatch.setenv("OWNER_MODE", "1")
    app = run()
    app.radio(key="source").set_value(connect.MINE).run()
    app.selectbox(key="platform").set_value("ESPN").run()
    app.text_input(key="espn_id").input("123")
    app.text_input(key="espn_s2").input("secret-s2")
    app.text_input(key="espn_swid").input("{secret-swid}")
    next(b for b in app.button if b.label == "Load league").click().run()
    assert not app.exception
    assert seen == {"number": "123", "espn_s2": "secret-s2", "swid": "{secret-swid}",
                    "use_env_cookies": owner}
    assert "secret" not in text(app)


def test_yahoo_is_off_on_a_shared_copy():
    app = run()
    app.radio(key="source").set_value(connect.MINE).run()
    app.selectbox(key="platform").set_value("Yahoo").run()
    assert "turned off on this shared copy" in text(app)


def test_dead_nba_feed_falls_back_to_a_saved_game(monkeypatch):
    down = Result(ok=False, message="The NBA live feed isn't responding.")
    monkeypatch.setattr(shots, "get_scoreboard", lambda **_: down)
    app = run()
    app.radio(key="shot_source").set_value(shots.LIVE).run()
    assert not app.exception and not app.error
    assert "Showing a saved game instead." in text(app)


def test_missing_data_files_do_not_crash(monkeypatch):
    import src.factors.game_data as game_data

    monkeypatch.setattr(shots, "load_replay", lambda: shots.pd.DataFrame())
    monkeypatch.setattr(game_data, "load_games",
                        lambda *a, **k: Result(ok=False, data=game_data.empty_games(),
                                               message="No game data found."))
    import streamlit as st
    st.cache_data.clear()
    app = run()
    assert "No saved shot data" in text(app)
    st.cache_data.clear()


def test_missing_metrics_files(tmp_path):
    def page(folder):
        from pathlib import Path
        from src.ui.accuracy import context_section, shot_model_section
        shot_model_section(Path(folder))
        context_section(Path(folder))

    app = AppTest.from_function(page, args=(str(tmp_path),)).run()
    assert not app.exception
    assert len(app.warning) == 2


def test_ir_and_low_confidence_badges_and_dollar_signs():
    def page():
        from src.advisor.matchup_optimizer import Action
        from src.ui.cards import action_card

        class NoPlayers:
            values = {}

        action_card(NoPlayers(), Action(1, "stream", "Add someone", ["Bid $6 of $63."],
                                        low_confidence=True, label="ir_free_add"))

    app = AppTest.from_function(page).run()
    shown = text(app)
    assert not app.exception
    assert "Low confidence" in shown and "Move to IR + Free Add" in shown
    assert "\\$6 of \\$63" in shown


def test_app_uses_no_deprecated_width_setting():
    root = Path(APP).parent
    for path in [root / "app.py", *(root / "src" / "ui").glob("*.py")]:
        assert "use_container_width" not in path.read_text()
