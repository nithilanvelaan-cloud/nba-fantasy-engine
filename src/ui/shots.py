"""Half-court shot chart, hot and cold shooters, and links to the real video."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.factors.game_data import DATA_DIR
from src.features import shots_from_actions
from src.live_nba import get_play_by_play, get_scoreboard
from src.ui.common import md
from src.xpts import flag_players, load_model, score_shots

REPLAY_FILES = (DATA_DIR / "replay_shots.csv", DATA_DIR / "sample_shots.csv")
REPLAY, LIVE = "Saved recent games", "Today's live games"
MADE_COLOR, MISSED_COLOR, LINE = "#257de0", "#f47230", "rgba(128,128,128,0.6)"


def load_replay(files: tuple[Path, ...] = REPLAY_FILES) -> pd.DataFrame:
    """The first readable saved file, or an empty table."""
    for path in files:
        try:
            shots = pd.read_csv(path, dtype={"gameId": str})
            if len(shots) and {"gameId", "xLegacy", "yLegacy", "shotResult"} <= set(shots):
                return shots
        except (OSError, ValueError):
            continue
    return pd.DataFrame()


def game_label(shots: pd.DataFrame) -> str:
    teams = " vs ".join(sorted(shots["teamTricode"].dropna().unique()))
    day = f" · {shots['date'].iloc[0]}" if "date" in shots else ""
    return f"{teams or 'Game'}{day}"


def court_figure(shots: pd.DataFrame) -> go.Figure:
    """NBA coordinates: tenths of a foot, with the hoop at (0, 0)."""
    fig = go.Figure()

    def line(x, y):
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip", showlegend=False,
                                 line={"color": LINE, "width": 1.5}))

    line([-250, 250, 250, -250, -250], [-52, -52, 418, 418, -52])     # half court
    line([-80, -80, 80, 80], [-52, 138, 138, -52])                    # paint
    turn = np.linspace(0, 2 * np.pi, 60)
    line(60 * np.cos(turn), 138 + 60 * np.sin(turn))                  # free-throw circle
    line(7.5 * np.cos(turn), 7.5 * np.sin(turn))                      # rim
    corner = np.arccos(220 / 237.5)
    arc = np.linspace(corner, np.pi - corner, 80)
    line(np.r_[220, 237.5 * np.cos(arc), -220], np.r_[-52, 237.5 * np.sin(arc), -52])

    for result, name, color, symbol in (("Made", "Made", MADE_COLOR, "circle"),
                                        ("Missed", "Missed", MISSED_COLOR, "x")):
        rows = shots[shots["shotResult"] == result]
        fig.add_trace(go.Scatter(
            x=rows["xLegacy"], y=rows["yLegacy"], mode="markers", name=name,
            marker={"color": color, "symbol": symbol, "size": 9},
            customdata=rows[["playerNameI", "shotDistance", "xfg"]].values,
            hovertemplate="%{customdata[0]}<br>%{customdata[1]:.0f} ft, "
                          "%{customdata[2]:.0%} chance<extra>" + name + "</extra>"))
    fig.update_layout(
        height=380, margin={"l": 0, "r": 0, "t": 30, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "x": 0, "y": 1.08}, dragmode=False,
        xaxis={"range": [-260, 260], "visible": False, "fixedrange": True,
               "constrain": "domain"},
        yaxis={"range": [-62, 430], "visible": False, "fixedrange": True,
               "scaleanchor": "x", "constrain": "domain"})
    return fig


def _live_shots() -> pd.DataFrame | None:
    """Shots from a game today, or None (with a message) to fall back to replay."""
    board = get_scoreboard(attempts=2, timeout=6.0)
    if board.message:
        st.info(md(board.message))
    started = [g for g in board.data or [] if isinstance(g, dict) and g.get("gameStatus", 0) > 1]
    if not board.ok or not started:
        if board.ok and board.data:
            st.info("Today's games haven't started yet.")
        return None
    game = st.selectbox("Game", started, format_func=lambda g: (
        f"{g['awayTeam']['teamTricode']} at {g['homeTeam']['teamTricode']} "
        f"({str(g.get('gameStatusText', '')).strip()})"))
    plays = get_play_by_play(game["gameId"], attempts=2, timeout=6.0)
    if plays.message:
        st.info(md(plays.message))
    shots = shots_from_actions(plays.data, game["gameId"]) if plays.ok else pd.DataFrame()
    return shots.dropna(subset=["xLegacy", "yLegacy"]) if len(shots) else None


def shots_tab() -> None:
    source = st.radio("Games", (REPLAY, LIVE), horizontal=True, key="shot_source")
    shots = _live_shots() if source == LIVE else None
    if shots is None:
        if source == LIVE:
            st.info("Showing a saved game instead.")
        saved = load_replay()
        if saved.empty:
            st.warning("No saved shot data was found.")
            return
        games = {game_id: rows for game_id, rows in saved.groupby("gameId", sort=True)}
        chosen = st.selectbox("Saved game", list(games),
                              format_func=lambda g: game_label(games[g]))
        shots = games[chosen]

    model = load_model()
    if not model.ok:
        st.warning(md(model.message))
        return
    scored = score_shots(shots, model.data)

    st.markdown("**Hot and cold in this game** (field goals only)")
    flags = flag_players(scored)
    if not flags:
        st.caption("Nobody was far from their shot quality.")
    for flag in flags[:6]:
        hot = flag["label"] == "hot"
        with st.container(border=True):
            st.badge("Hot" if hot else "Cold", color="orange" if hot else "blue",
                     icon=":material/local_fire_department:" if hot else ":material/ac_unit:")
            st.markdown(f"**{md(flag['name'])}** ({md(flag['team'])}): {flag['points']} points "
                        f"on shots worth {flag['xpts']} ({flag['luck_delta']:+.1f})")
            st.markdown("\n".join(f"- [{md(c['text'])}]({c['url']})" for c in flag["clips"]))
    st.caption("One game is a tiny sample. Trade calls use each player's last 10 games.")

    players = sorted(scored["playerNameI"].dropna().unique())
    player = st.selectbox("Player", ["All players"] + players)
    if player != "All players":
        scored = scored[scored["playerNameI"] == player]
    st.plotly_chart(court_figure(scored), width="stretch", config={"displayModeBar": False})
    with st.expander("Every shot, with video"):
        table = scored[["playerNameI", "teamTricode", "period", "shotDistance", "actionType",
                        "shotResult", "xfg", "clip_url"]].assign(xfg=scored["xfg"] * 100)
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "playerNameI": "Player", "teamTricode": "Team", "period": "Qtr",
            "shotDistance": st.column_config.NumberColumn("Feet", format="%.0f"),
            "actionType": "Type", "shotResult": "Result",
            "xfg": st.column_config.NumberColumn("Chance", format="%.0f%%"),
            "clip_url": st.column_config.LinkColumn("Video", display_text="Watch")})
