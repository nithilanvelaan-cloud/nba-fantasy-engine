"""Pick a league: Demo (instant, offline) or your own, read-only.

SHARED-WEBSITE RULE: the sign-ins saved on the computer running the app (ESPN in
.env, and Yahoo) stay off unless OWNER_MODE=1 is set there, so visitors to a
deployed copy can never borrow the owner's. Visitors may type their own ESPN
cookies: those live only in their session's memory and are never saved or logged.
"""

from __future__ import annotations

import os

import streamlit as st

from src.adapters.base import LeagueContext, Result, load_env, run_safely
from src.adapters.demo_adapter import load_demo_league
from src.ui.common import md

DEMO_POINTS, DEMO_CAT, MINE = "Demo: Points", "Demo: 9-Cat", "My league"
PLATFORMS = ("Sleeper", "ESPN", "Yahoo")


def owner_mode() -> bool:
    load_env()
    return os.environ.get("OWNER_MODE") == "1"


def _finish(result: Result) -> None:
    """Keep a loaded league, or explain why it didn't load."""
    if result.ok and isinstance(result.data, LeagueContext):
        st.session_state.league = result.data
        st.session_state.pop("espn_teams", None)
    else:
        st.error(md(result.message or "That didn't work. Demo Mode is still available."))


def _load(platform: str, action) -> Result:
    with st.spinner(f"Reading your {platform} league (read-only)..."):
        outer = run_safely(platform, action)
    return outer.data if outer.ok else outer


def _sleeper() -> None:
    from src.adapters.sleeper_adapter import list_leagues, load_sleeper_league

    with st.form("sleeper_find"):
        username = st.text_input("Sleeper username", key="sleeper_name")
        find = st.form_submit_button("Find my leagues", width="stretch")
    if find:
        st.session_state.pop("sleeper_leagues", None)
        found = _load("Sleeper", lambda: list_leagues(username))
        if found.ok:
            st.session_state.sleeper_leagues = (username, found.data["leagues"])
        else:
            st.error(md(found.message))
    if "sleeper_leagues" in st.session_state:
        name, leagues = st.session_state.sleeper_leagues
        choice = st.selectbox("Your leagues", leagues, format_func=lambda x: x["name"])
        if st.button("Load this league", width="stretch", type="primary"):
            _finish(_load("Sleeper", lambda: load_sleeper_league(name, choice["league_id"])))


def _espn(private: bool) -> None:
    from src.adapters.espn_adapter import load_espn_league

    st.caption("Public leagues need only the league ID. Private leagues also need your "
               "two ESPN cookies.")

    def run(number, team_id=None):
        result = _load("ESPN", lambda: load_espn_league(
            number, team_id, espn_s2=espn_s2, swid=swid, use_env_cookies=private))
        if not result.ok and isinstance(result.data, dict) and result.data.get("teams"):
            st.session_state.espn_teams = (number, result.data["teams"])
            st.info(md(result.message))
        else:
            _finish(result)

    with st.form("espn_find"):
        number = st.text_input("ESPN league ID", key="espn_id",
                               help="The number after leagueId= in your league's web address.")
        espn_s2 = st.text_input("espn_s2 (private leagues only)", type="password",
                                key="espn_s2", autocomplete="off")
        swid = st.text_input("SWID (private leagues only)", type="password",
                             key="espn_swid", autocomplete="off")
        st.caption("How to find these: sign in at fantasy.espn.com, then open your "
                   "browser's developer tools.  \n"
                   "Under Application (or Storage) → Cookies, copy the espn\\_s2 and "
                   "SWID values.")
        st.caption("They act like your ESPN password, so only enter them on a copy of "
                   "this app you trust. Kept for this visit only, never saved.")
        if private:
            st.caption("Owner mode: leave both blank to use the ones in your .env file.")
        if st.form_submit_button("Load league", width="stretch"):
            st.session_state.pop("espn_teams", None)
            run(number)
    if "espn_teams" in st.session_state:
        number, teams = st.session_state.espn_teams
        choice = st.selectbox("Which team is yours?", teams, format_func=lambda t: str(t[1]))
        if st.button("Use this team", width="stretch", type="primary"):
            run(number, choice[0])


def _yahoo(private: bool) -> None:
    if not private:
        st.info("Yahoo sign-in is turned off on this shared copy, to keep accounts private. "
                "Run the app on your own computer to connect Yahoo.")
        return
    from src.adapters.yahoo_adapter import (load_yahoo_league, yahoo_finish_login,
                                            yahoo_login_url)

    with st.expander("First time? Sign in to Yahoo (read-only)"):
        url = yahoo_login_url()
        if url.ok:
            st.link_button("1. Approve read access on Yahoo", url.data, width="stretch")
            with st.form("yahoo_code"):
                code = st.text_input("2. Paste the code Yahoo shows", type="password")
                if st.form_submit_button("Finish sign-in", width="stretch"):
                    done = _load("Yahoo", lambda: yahoo_finish_login(code))
                    (st.success if done.ok else st.error)(md(done.message))
        else:
            st.info(md(url.message))
    with st.form("yahoo_load"):
        number = st.text_input("Yahoo league ID", key="yahoo_id")
        load = st.form_submit_button("Load league", width="stretch")
    if load:
        _finish(_load("Yahoo", lambda: load_yahoo_league(number)))


def choose_league() -> LeagueContext:
    """Draw the picker and return the league to analyze. Always returns one."""
    choice = st.radio("League", (DEMO_POINTS, DEMO_CAT, MINE), horizontal=True, key="source")
    if choice == MINE:
        league = st.session_state.get("league")
        with st.expander("Connect a league (read-only)", expanded=league is None):
            platform = st.selectbox("Platform", PLATFORMS, key="platform")
            private = owner_mode()
            if platform == "Sleeper":
                _sleeper()
            elif platform == "ESPN":
                _espn(private)
            else:
                _yahoo(private)
        league = st.session_state.get("league")
        if league is not None:
            return league
        st.info("No league connected yet, so you're seeing the Demo Points league below.")
    return load_demo_league("h2h_categories" if choice == DEMO_CAT else "points")
