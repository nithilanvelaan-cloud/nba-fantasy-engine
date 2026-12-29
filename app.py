"""NBA Fantasy AI Co-Manager: the phone and laptop web app.

    OWNER_MODE=1 .venv/bin/streamlit run app.py --server.address localhost

READ-ONLY: this app gives advice. It can never change a fantasy team.
"""

from __future__ import annotations

import streamlit as st

from src import live_updates, sync_daily, tracker
from src.advisor.matchup_optimizer import build_action_plan
from src.advisor.scoring_translator import Board
from src.factors.game_data import load_games
from src.ui import accuracy, cards, connect, shots
from src.ui.common import md, safe

# Phone polish. Fixed text only: never put league or user text in here.
STYLE = """<style>
.block-container {padding-top: 3rem;}
h1 {font-size: 1.8rem !important;}
/* Wrap the tabs so all six are visible on a narrow screen. */
[data-testid="stTabs"] [role="tablist"] {flex-wrap: wrap;}
</style>"""
TABS = ["Action Plan", "Long-Term", "Streamers", "Trades", "Shot Charts", "Model & Accuracy"]


@st.cache_data(ttl=600, show_spinner=False)
def games_table():
    loaded = load_games()
    return loaded.data, loaded.message


@st.cache_data(ttl=600, show_spinner=False)
def live_table():
    """The official injury report and news, shared by every visitor for 10 minutes."""
    return live_updates.load_updates()


def sync_panel() -> None:
    fresh = sync_daily.freshness()
    sample = " (built-in sample)" if fresh["sample"] else ""
    st.caption(f"Data fresh through: **{fresh['data_through'] or 'unknown'}**{sample}")
    if not connect.owner_mode():  # visitors to a shared copy can't start downloads
        return
    if st.button("Sync Latest Data", icon=":material/sync:"):
        with st.spinner("Downloading new games, injuries and news..."):
            result = sync_daily.sync(patient=False)
        st.cache_data.clear()
        st.session_state.pop("plan_key", None)
        st.session_state.sync_report = (
            [f"Added {result['new_games']} new game(s)."] + result["messages"])
        st.rerun()
    if "sync_report" in st.session_state:
        st.info(md(" ".join(st.session_state.pop("sync_report"))))


def analyze(league):
    """(board, plan), worked out once per loaded league per visitor."""
    games, message = games_table()
    # A demo league is rebuilt on every click, so compare what it is, not the object.
    key = (league.platform, league.league_id, league.scoring.kind,
           None if league.is_demo else id(league), str(games["date"].max()))
    if st.session_state.get("plan_key") != key:
        step = st.empty()  # disappears once the answer is ready
        with step.status("Calculating & optimizing...", expanded=True):
            st.write("Valuing every player with your league's scoring")
            try:
                board = Board(league, games=games,
                              updates=None if league.is_demo else live_table())
            except Exception:
                board = None
            st.write("Ranking pickups, trades and start/sit moves")
            plan = build_action_plan(league, board)
            if board is not None and message:
                plan.notices.append(message)
        step.empty()
        st.session_state.update(plan_key=key, board=board, plan=plan, logged=False)
    return st.session_state.board, st.session_state.plan


def log_once(board, plan) -> None:
    """Record real-league calls on the owner's own copy, so none are cherry-picked."""
    if st.session_state.get("logged") or board.league.is_demo or not connect.owner_mode():
        return
    st.session_state.logged = True
    result = tracker.log_calls(plan, board.league, games_table()[0], board.as_of)
    if not result.ok:
        st.warning(md(result.message))


def main() -> None:
    st.set_page_config(page_title="NBA Co-Manager", page_icon="🏀", layout="centered")
    st.html(STYLE)
    st.title("NBA Fantasy Co-Manager")
    st.caption("Read-only advice. It never changes your team.")

    safe("data freshness", sync_panel)

    league = connect.choose_league()
    if league.is_demo:
        st.info("Demo Mode: a made-up league with a saved snapshot of NBA stats and injuries.",
                icon=":material/science:")
    board, plan = analyze(league)
    st.markdown(f"**{md(league.league_name)}** · {md(league.my_team.name)}")

    notes = [n for n in plan.notices if not n.startswith(("Demo Mode:", "Ignoring "))]
    if notes:
        with st.expander(f"Data notes ({len(notes)})"):
            st.markdown("\n".join(f"- {md(n)}" for n in notes))

    if board is None:
        st.error("Couldn't analyze this league. Switch to a Demo league above.")
    else:
        safe("the accuracy log", lambda: log_once(board, plan))
        safe("league settings", lambda: cards.league_settings(board))

    plan_tab, long_tab, stream_tab, trade_tab, shot_tab, accuracy_view = st.tabs(TABS)
    if board is not None:
        with plan_tab:
            safe("the action plan", lambda: cards.action_plan_tab(board, plan))
        with long_tab:
            safe("the long-term view", lambda: cards.long_term_tab(board, plan))
        with stream_tab:
            safe("streamers", lambda: cards.streamers_tab(board, plan))
        with trade_tab:
            safe("trades", lambda: cards.trades_tab(board, plan))
    with shot_tab:
        safe("shot charts", shots.shots_tab)
    with accuracy_view:
        safe("model and accuracy", lambda: accuracy.accuracy_tab(games_table()[0]))


main()
