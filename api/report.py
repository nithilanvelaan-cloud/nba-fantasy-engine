"""Turn a league into the JSON the side panel draws, keeping every Phase 5 guardrail."""

from __future__ import annotations

import math
from collections import Counter
from datetime import date
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src import live_updates, sync_daily
from src.adapters.base import LeagueContext
from src.advisor.league_summary import summarize
from src.advisor.matchup_optimizer import PRIORITY_NAMES, build_action_plan
from src.advisor.scoring_translator import Board
from src.factors.game_data import DATA_DIR, load_games
from src.player_matcher import match_player, normalize_name
from src.xpts import load_model, score_shots

SHOT_FILES = (DATA_DIR / "training_shots.csv", DATA_DIR / "replay_shots.csv",
              DATA_DIR / "sample_shots.csv")
CLIP_GAMES, CLIPS = 5, 3
FLAG_BADGES = {"sell_high": "🔥 Sell High", "buy_low": "❄️ Buy Low",
               "breakout": "📈 Hold (real breakout)"}
LOW_CONFIDENCE = "❔ Low confidence"
IR_FREE_ADD = "🩹 Move to IR + Free Add"


def clean(value):
    """Make anything safe for JSON: no NaN, dates or numpy types."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean(v) for v in value]
    if isinstance(value, date):
        return value.isoformat()
    if hasattr(value, "item"):  # numpy number
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@lru_cache(maxsize=1)
def _shots() -> pd.DataFrame:
    """Saved shots from every file we have. Empty if there are none."""
    tables = []
    for path in SHOT_FILES[:2]:
        try:
            tables.append(pd.read_csv(path, dtype={"gameId": str}))
        except (OSError, ValueError):
            continue
    if not tables:
        try:
            tables.append(pd.read_csv(SHOT_FILES[2], dtype={"gameId": str}))
        except (OSError, ValueError):
            return pd.DataFrame()
    return pd.concat(tables).drop_duplicates(["gameId", "actionNumber"])


def clips_for(flags: list, games: pd.DataFrame) -> dict[str, list[dict]]:
    """NBA.com video links for flagged players: hot makes or cold misses."""
    shots, model = _shots(), load_model()
    if not flags or shots.empty or not model.ok:
        return {}
    ids: dict[str, int | None] = {}
    for person, name in games.drop_duplicates("personId")[["personId", "name"]].values:
        key = normalize_name(name)
        ids[key] = None if key in ids else int(person)  # two namesakes: trust neither
    out = {}
    for flag in flags:
        key = normalize_name(flag.name)
        if key not in ids:
            key = match_player(flag.name, ids).name
        mine = shots[shots["personId"] == ids.get(key)]
        if mine.empty:
            continue
        mine = mine[mine["gameId"].isin(sorted(mine["gameId"].unique())[-CLIP_GAMES:])]
        scored = score_shots(mine, model.data)
        hot = flag.luck > 0
        picks = scored[scored["shotResult"] == ("Made" if hot else "Missed")]
        picks = picks.sort_values("xfg", ascending=hot).head(CLIPS)
        out[flag.name] = [{"text": f"{'Made' if hot else 'Missed'} {p.shotDistance:.0f} ft "
                                   f"{p.actionType} ({p.xfg:.0%} chance)", "url": p.clip_url}
                          for p in picks.itertuples() if p.clip_url]
    return out


def _details(board: Board, names: set[str]) -> dict:
    """Factor breakdown per player: shot quality, minutes, injuries, opponent, fatigue."""
    out = {}
    for value in board.values.values():
        name = value.player.name
        if name not in names:
            continue
        context = value.context
        lines = [line for line in (context.official, context.news) if line]
        lines += [f"{f.note} ({f.effect:+.0%})" for f in context.factors
                  if f.available and f.note]
        if context.shooting_note:
            lines.append(context.shooting_note)
        span = board.range_line(value.player)
        if span:
            lines.insert(0, span)
        next_game = f"{'vs' if context.at_home else 'at'} {context.opponent}" \
            if context.opponent else ""
        out[name] = {"next_game": next_game, "lines": lines,
                     "low_confidence": value.low_confidence}
    return out


def _page_names(league: LeagueContext, name: str, shorts: Counter, fulls: Counter) -> list[str]:
    """Spellings the badge may match. Empty when two players could be confused."""
    full = normalize_name(name)
    if not full or fulls[full] > 1:
        return []
    first, _, last = full.partition(" ")
    short = f"{first[0]} {last}" if last else ""
    return [full, short] if short and shorts[short] == 1 else [full]


def badges(board: Board, plan) -> list[dict]:
    league = board.league
    if league.is_demo:  # demo advice must never appear on a real league page
        return []
    labels: dict[str, list[str]] = {}

    def add(name, label):
        if label not in labels.setdefault(name, []):
            labels[name].append(label)

    for flag in plan.flags:
        add(flag.name, FLAG_BADGES[flag.label])
    for idea in plan.streamers:
        add(idea.name, "🎯 B2B Stream" if "Back-to-back" in idea.tags else "🎯 Stream")
        if idea.ir_move:
            add(idea.name, IR_FREE_ADD)
            add(idea.ir_move, "🩹 Move to IR")
        if idea.low_confidence:
            add(idea.name, LOW_CONFIDENCE)
    for idea in plan.long_term[:3]:
        add(idea.name, "📈 ROS Upgrade" if idea.label.startswith("Long") else "🏆 Playoff Stash")
    for flag in plan.schedule_flags:
        add(flag.name, "🏆 Playoff Buy" if flag.label.endswith("Buy") else "📅 Sell (Playoffs)")
    for action in plan.actions:
        if action.kind == "ir":
            add(action.players[0], "🩹 Move to IR")
    for player in league.my_team.roster:
        if board.of(player).low_confidence:
            add(player.name, LOW_CONFIDENCE)

    everyone = {p.player_id: p.name for t in league.all_teams for p in t.roster}
    everyone.update({p.player_id: p.name for p in league.waiver_pool})
    fulls = Counter(normalize_name(n) for n in everyone.values())
    shorts = Counter(f"{n[0]} {n.partition(' ')[2]}" for n in fulls if " " in n)
    out = [{"name": name, "labels": found, "match": _page_names(league, name, shorts, fulls)}
           for name, found in labels.items()]
    return [b for b in out if b["match"]]


def build_report(league: LeagueContext) -> dict:
    loaded = load_games()
    # The demo is a saved snapshot that works offline, so it gets no live updates.
    updates = None if league.is_demo else live_updates.load_updates()
    try:
        board = Board(league, games=loaded.data, updates=updates)
    except Exception:
        board = None
    plan = build_action_plan(league, board)
    notices = list(plan.notices) + ([loaded.message] if loaded.message else [])

    actions = [{**vars(a), "priority_name": PRIORITY_NAMES[a.priority]} for a in plan.actions]
    streamers = [vars(s) for s in plan.streamers]
    trades = [vars(t) for t in plan.trades]
    flags = [vars(f) for f in plan.flags]
    long_ideas = [vars(i) for i in plan.long_term]
    schedule_flags = [vars(f) for f in plan.schedule_flags]
    try:
        settings = summarize(league, board)
    except Exception as error:
        settings = None
        notices.append(f"Couldn't summarize your league settings ({type(error).__name__}).")
    details, page_badges, clips, matchup = {}, [], {}, {}
    if board is not None:
        names = {n for a in plan.actions for n in a.players}
        names |= {s.name for s in plan.streamers} | {f.name for f in plan.flags}
        names |= {n for t in plan.trades for n in t.give + t.receive}
        names |= {i.name for i in plan.long_term} | {f.name for f in plan.schedule_flags}
        for what, run in (("factor breakdowns", lambda: details.update(_details(board, names))),
                          ("page badges", lambda: page_badges.extend(badges(board, plan))),
                          ("video clips", lambda: clips.update(clips_for(plan.flags, loaded.data)))):
            try:
                run()
            except Exception as error:
                notices.append(f"Couldn't prepare {what} ({type(error).__name__}).")

    m = league.current_matchup
    if m is not None and m.my_score is not None and m.opponent_score is not None:
        matchup = {"label": "This week", "value": f"{m.my_score:.0f} - {m.opponent_score:.0f}"}
    return clean({
        "league": {"name": league.league_name, "team": league.my_team.name,
                   "platform": league.platform, "scoring": league.scoring.kind,
                   "adds_left": league.adds_remaining_this_week,
                   "faab_left": league.faab_remaining, "waiver_type": league.waiver_type,
                   "matchup": matchup},
        "actions": actions, "streamers": streamers, "trades": trades, "flags": flags,
        "punted": plan.punted, "streamer_note": plan.streamer_note,
        "players": details, "clips": clips, "badges": page_badges,
        "settings": settings, "long_term": long_ideas, "schedule_flags": schedule_flags,
        "outlook": plan.outlook,
        "freshness": sync_daily.freshness() | {
            "injury_report": updates.report_label if updates else ""},
        "notices": list(dict.fromkeys(notices)),
    })
