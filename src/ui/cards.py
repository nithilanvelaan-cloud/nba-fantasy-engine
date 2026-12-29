"""The Action Plan, Streamers and Trades tabs."""

from __future__ import annotations

import streamlit as st

from src.advisor.league_summary import summarize
from src.advisor.matchup_optimizer import PRIORITY_NAMES, Action, ActionPlan
from src.advisor.scoring_translator import Board
from src.ui.common import md

# label -> (text, color, icon). Always words plus an icon, never color alone.
BADGES = {
    "sell_high": ("Sell-High", "orange", ":material/local_fire_department:"),
    "buy_low": ("Buy-Low", "blue", ":material/ac_unit:"),
    "breakout": ("Hold (real breakout)", "green", ":material/trending_up:"),
    "ir_free_add": ("Move to IR + Free Add", "violet", ":material/healing:"),
}
PRIORITY_COLORS = {1: "red", 2: "orange", 3: "gray"}
KIND_NAMES = {"start_sit": "Start/Sit", "ir": "IR move", "injury": "Injury",
              "stream": "Pickup", "trade": "Trade", "flag": "Watch", "category": "Matchup",
              "long_term": "Long view"}
SHOWN = 5  # how many cards before "See more"


def badge(label: str) -> None:
    if label in BADGES:
        text, color, icon = BADGES[label]
        st.badge(text, color=color, icon=icon)


def low_confidence_badge() -> None:
    st.badge("Low confidence", color="gray", icon=":material/help:")


def factor_breakdown(board: Board, names: list[str]) -> None:
    """Shot quality, minutes, injuries, opponent, fatigue and altitude, per player."""
    by_name = {v.player.name: v for v in board.values.values()}
    found = [by_name[n] for n in names if n in by_name]
    if not found:
        return
    with st.expander("Factor breakdown"):
        for value in found:
            context = value.context
            game = f" · next: {'vs' if context.at_home else 'at'} {context.opponent}" \
                if context.opponent else ""
            st.markdown(f"**{md(value.player.name)}**{md(game)}")
            span = board.range_line(value.player)
            lines = [f"- {md(line)}" for line in (span, context.official, context.news) if line]
            lines += [f"- {md(f.note)} ({f.effect:+.0%})" for f in context.factors
                      if f.available and f.note]
            if context.shooting_note:
                lines.append(f"- {md(context.shooting_note)}")
            st.markdown("\n".join(lines) or "- No context data for this player.")


def action_card(board: Board, action: Action) -> None:
    with st.container(border=True):
        with st.container(horizontal=True):
            st.badge(f"#{action.priority} {PRIORITY_NAMES[action.priority]}",
                     color=PRIORITY_COLORS[action.priority])
            st.badge(KIND_NAMES.get(action.kind, action.kind), color="gray")
            badge(action.label)
            if action.horizon:
                st.badge(action.horizon, color="violet")
            if action.low_confidence:
                low_confidence_badge()
        st.markdown(f"**{md(action.title)}**")
        reasons = [r for r in action.reasons if r not in action.warnings]
        st.markdown("\n".join(f"- {md(r)}" for r in reasons))
        for warning in action.warnings:
            st.warning(md(warning.removeprefix("Warning: ")), icon=":material/warning:")
        factor_breakdown(board, action.players)


def matchup_summary(board: Board) -> None:
    league = board.league
    row = st.container(horizontal=True)  # stays side by side on a phone
    columns = [row, row, row]
    adds = league.adds_remaining_this_week
    columns[0].metric("Adds left", "?" if adds is None else adds)
    if league.faab_remaining is not None:
        columns[1].metric("FAAB left", f"${league.faab_remaining:.0f}")
    else:
        columns[1].metric("Waivers", league.waiver_type.title())
    m = league.current_matchup
    if m is not None and m.my_score is not None and m.opponent_score is not None:
        columns[2].metric("This week", f"{m.my_score:.0f} - {m.opponent_score:.0f}")
    elif board.matchup_state():
        state = board.matchup_state().values()
        columns[2].metric("Categories ahead",
                          f"{sum(s.ahead for s in state)} of {len(state)}")


def action_plan_tab(board: Board, plan: ActionPlan) -> None:
    matchup_summary(board)
    if plan.punted:
        st.warning(md(f"Ignoring {', '.join(plan.punted)}: punted or out of reach."),
                   icon=":material/warning:")
    if not plan.actions:
        st.info("Nothing urgent right now. Your lineup looks set.")
    for action in plan.actions[:SHOWN]:
        action_card(board, action)
    if len(plan.actions) > SHOWN and st.toggle(f"See more ({len(plan.actions) - SHOWN})",
                                               key="more_actions"):
        for action in plan.actions[SHOWN:]:
            action_card(board, action)


def league_settings(board: Board) -> None:
    """What the advisor thinks your league's rules are, so you can check them."""
    s = summarize(board.league, board)
    title = f"League Settings & Freshness: {s['scoring_type']}, {s['team_count']} teams"
    with st.expander(title):
        lines = [f"**Scoring:** {md(s['formula'])}",
                 f"**Teams:** {s['team_count']}",
                 f"**Roster slots:** {md(s['roster_slots'])} ({s['active_spots']} starting, "
                 f"{s['bench_spots']} bench, {s['ir_slots']} IR)",
                 f"**Weekly add limit:** {md(s['weekly_add_limit'])}",
                 f"**Waivers:** {md(s['waiver_type'])}"]
        r = s["replacement"]
        if r:
            lines.append(f"**Replacement level:** {r['value']} {md(r['unit'])} (this league "
                         f"rosters {r['rostered_spots']} players)")
            if r["drop_floor"] is not None:
                lines.append(f"**Never-drop line:** above {r['drop_floor']}, the top "
                             f"{r['drop_floor_rank']} players by season value")
        p = s["playoff_weeks"]
        if p:
            lines.append(f"**Fantasy playoffs:** weeks {p['weeks']}, {p['start']} to {p['end']}")
        if s["unsupported"]:
            lines.append(f"**Not scored yet:** {md(', '.join(s['unsupported']))}")
        st.markdown("\n".join(f"- {line}" for line in lines))


def long_term_tab(board: Board, plan: ActionPlan) -> None:
    st.caption("Looks past this week: the rest of the season, and fantasy weeks 19-22.")
    st.subheader("Long-term upgrades and playoff stashes")
    if not plan.long_term:
        st.info("No free agent is clearly a better long-term hold than what you have.")
    for idea in plan.long_term:
        with st.container(border=True):
            st.badge(idea.label, color="violet")
            st.markdown(f"**Add {md(idea.name)}" + (f", drop {md(idea.drop)}" if idea.drop else "")
                        + "**")
            st.caption(f"This week {idea.this_week:.1f} · Rest of season {idea.ros_value:.0f} · "
                       f"Playoff games {idea.playoff_games} ({idea.playoff_light} light)")
            st.markdown("\n".join(f"- {md(r)}" for r in idea.reasons))
            factor_breakdown(board, [idea.name])
    st.subheader("Your roster: this week vs. the long run")
    st.table([{"Player": r["name"] + (" 🔒" if r["protected"] else ""),
               "This week": f"{r['this_week']:.1f}", "Rest of season": f"{r['ros_value']:.0f}",
               "Playoff games": f"{r['playoff_games']} ({r['playoff_light']} light)"}
              for r in plan.outlook])
    st.caption("🔒 = never suggested as a drop.")
    schedule_flags(plan)


def schedule_flags(plan: ActionPlan) -> None:
    st.subheader("Playoff schedule watch")
    if not plan.schedule_flags:
        st.info("No playoff schedule stands out.")
    for flag in plan.schedule_flags:
        with st.container(border=True):
            st.badge(flag.label, color="violet")
            st.markdown(f"**{md(flag.name)}**: {md(flag.reason)}")


def streamers_tab(board: Board, plan: ActionPlan) -> None:
    st.caption("Waiver pickups ranked by what they add to your lineup for the rest of "
               "this fantasy week: back-to-backs, light nights and one-day plugs.")
    if not plan.streamers:
        st.info(md(plan.streamer_note or "No streaming ideas right now."))
    for i, idea in enumerate(plan.streamers):
        if i == SHOWN and not st.toggle(f"See more ({len(plan.streamers) - SHOWN})",
                                        key="more_streamers"):
            break
        with st.container(border=True):
            with st.container(horizontal=True):
                st.badge(idea.label, color="violet")
                for tag in idea.tags:
                    st.badge(tag, color="blue")
                if idea.ir_move:
                    badge("ir_free_add")
                if idea.low_confidence:
                    low_confidence_badge()
            if idea.ir_move:
                title = f"Move {idea.ir_move} to IR + Free Add {idea.name} (no drop needed)"
            else:
                title = f"Add {idea.name}" + (f", drop {idea.drop}" if idea.drop else "")
            st.markdown(f"**{md(title)}**")
            st.caption(f"This week {idea.this_week:.1f} · Rest of season {idea.ros_value:.0f} · "
                       f"Playoff games {idea.playoff_games} ({idea.playoff_light} light)")
            st.markdown("\n".join(f"- {md(r)}" for r in idea.reasons + [idea.bid + "."]))
            for warning in idea.warnings:
                st.warning(md(warning.removeprefix("Warning: ")), icon=":material/warning:")
            factor_breakdown(board, [idea.name])


def trades_tab(board: Board, plan: ActionPlan) -> None:
    st.subheader("Trade ideas")
    if not plan.trades:
        st.info("No fair trade helps both sides right now, so none is suggested.")
    for trade in plan.trades:
        with st.container(border=True):
            if trade.label:
                st.badge(trade.label, color="violet")
            st.markdown(f"**Offer {md(trade.partner)}:** {md(' + '.join(trade.give))} "
                        f"for {md(' + '.join(trade.receive))}")
            st.caption(f"Your lineup {trade.my_gain:+.1f} once shooting evens out; theirs "
                       f"{trade.their_gain:+.1f} on season averages (per game).")
            lines = list(trade.reasons)
            if trade.fill:
                lines.append(f"Your open roster spot is filled by {trade.fill}.")
            if trade.drop:
                lines.append(f"You would need to drop {trade.drop}.")
            st.markdown("\n".join(f"- {md(line)}" for line in lines))
            factor_breakdown(board, trade.give + trade.receive)

    st.subheader("Hot and cold shooters")
    if not plan.flags:
        st.info("No player is far enough from their shot quality to flag.")
    for flag in plan.flags:
        with st.container(border=True):
            badge(flag.label)
            st.markdown(f"**{md(flag.name)}**: {md(flag.reason)}")
    schedule_flags(plan)
