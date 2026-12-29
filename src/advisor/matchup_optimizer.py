"""Start/sit advice, IR moves, and one ranked Priority Action Plan.

    python -m src.advisor.matchup_optimizer                # demo, Points
    python -m src.advisor.matchup_optimizer --categories   # demo, 9-Cat

Advice only. Nothing here can change a fantasy team.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

from src.adapters.base import BENCH_SLOTS, SLOT_POSITIONS, LeagueContext
from src.advisor import long_term
from src.advisor import streaming_optimizer as streaming
from src.advisor import trade_optimizer as trading
from src.advisor.scoring_translator import Board

URGENT, HIGH, MAYBE = 1, 2, 3
PRIORITY_NAMES = {URGENT: "Urgent", HIGH: "High Impact", MAYBE: "Opportunistic"}
START_GAIN = {True: 2.0, False: 0.5}
STREAMERS_SHOWN = 10


@dataclass
class Action:
    priority: int
    kind: str  # "start_sit", "ir", "injury", "stream", "trade", "flag", "category"
    title: str
    reasons: list[str] = field(default_factory=list)
    impact: float = 0.0
    players: list[str] = field(default_factory=list)
    # Structured so screens can show badges without reading the text above.
    low_confidence: bool = False
    label: str = ""  # "sell_high", "buy_low", "breakout" or "ir_free_add"
    warnings: list[str] = field(default_factory=list)  # also included in reasons
    horizon: str = ""  # e.g. "Short-Term Stream (This Week)" or "Long-Term ROS Upgrade"


@dataclass
class ActionPlan:
    actions: list[Action]
    notices: list[str]
    flags: list = field(default_factory=list)
    trades: list = field(default_factory=list)
    streamers: list = field(default_factory=list)
    punted: list[str] = field(default_factory=list)  # punted or out of reach
    streamer_note: str = ""  # why there are no streamers
    long_term: list = field(default_factory=list)       # ROS upgrades and playoff stashes
    schedule_flags: list = field(default_factory=list)  # playoff schedule buys and sells
    outlook: list = field(default_factory=list)         # my roster, both horizons


def injury_actions(board: Board) -> list[Action]:
    league, found = board.league, []
    open_ir = league.roster_slots.count("IR") \
        - sum(p.lineup_slot == "IR" for p in league.my_team.roster)
    for player in league.my_team.roster:
        v = board.of(player)
        if v.context.playing or player.lineup_slot == "IR":
            continue
        if open_ir > 0 and player.injury_status == "OUT":
            open_ir -= 1
            found.append(Action(URGENT, "ir", f"Move {player.name} to IR",
                                ["Ruled out, and you have an open IR slot.",
                                 "This frees a roster spot without dropping anyone."],
                                players=[player.name]))
        elif player.lineup_slot != "BE":
            found.append(Action(URGENT, "injury", f"Bench {player.name}",
                                [v.context.official
                                 or f"Listed {player.injury_status} but still starting."],
                                players=[player.name]))
    return found


def empty_slot_actions(board: Board) -> tuple[list[Action], set[str]]:
    """Open starting slots a healthy bench player could fill, and who fills them."""
    team = board.league.my_team
    empty = [s for s in board.league.roster_slots if s in SLOT_POSITIONS and s not in BENCH_SLOTS]
    for player in team.roster:
        if player.lineup_slot in empty:
            empty.remove(player.lineup_slot)
    bench = [p for p in team.roster if p.lineup_slot == "BE" and board.of(p).context.playing]
    if not empty or not bench:
        return [], set()

    days = streaming.week_days(board.as_of)
    games = streaming.roster_games(board, bench, days, streaming.category_weights(board))
    day = next((d for d in days if any(d in g for g in games.values())), None)
    # Someone who plays that day comes first, then the better player.
    bench.sort(key=lambda p: (day in games[p.player_id], board.of(p).value), reverse=True)

    starters = [p for p in team.starters]
    found, filled = [], set()
    for slot in list(empty):
        pick = next((p for p in bench if p.player_id not in filled and p.can_play(slot)), None)
        how = f"Your {slot} slot is empty and {{}} is eligible for it."
        if pick is None:  # maybe moving a current starter opens the way
            pick = next((p for p in bench if p.player_id not in filled and
                         streaming.fillable(board, starters + [p]) > len(starters)), None)
            how = f"Your {slot} slot is empty. Move a starter into it so {{}} can play."
        if pick is None:
            continue
        filled.add(pick.player_id)
        starters.append(pick)
        why = [how.format(pick.name)]
        if day is not None:
            why.append(f"They play on {day:%A}." if day in games[pick.player_id]
                       else f"They have no game on {day:%A}, but the slot scores nothing empty.")
        found.append(Action(URGENT, "start_sit", f"Fill your empty {slot} slot: start {pick.name}",
                            why, players=[pick.name],
                            low_confidence=board.of(pick).low_confidence))
    return found, filled


def start_sit_actions(board: Board, filled: set[str] = frozenset()) -> list[Action]:
    """Compare your lineup with the best one for the next day with games."""
    roster = [p for p in board.league.my_team.roster if p.lineup_slot != "IR"]
    days = streaming.week_days(board.as_of)
    games = streaming.roster_games(board, roster, days, streaming.category_weights(board))
    day = next((d for d in days if any(d in games[p.player_id] for p in roster)), None)
    if day is None:
        return []

    posture = board.posture()

    def worth(p):
        value = games[p.player_id].get(day, 0.0)
        ranges = board.range_ratios(p) if posture and value else None
        if ranges:  # compare floors (or ceilings) instead of typical nights
            floor, median, ceiling = ranges
            value *= (floor if posture == "floor" else ceiling) / max(median, 0.1)
        return value

    best = {p.player_id for p in board.lineup([p for p in roster if day in games[p.player_id]],
                                              worth).values()}
    current = [p for p in roster if p.lineup_slot != "BE" or p.player_id in filled]
    starting = {p.player_id for p in current}
    ins = sorted((p for p in roster if p.player_id in best - starting), key=worth, reverse=True)
    outs = sorted((p for p in current if p.player_id not in best), key=worth)
    found = []
    for player, out in zip(ins, outs):
        gain = worth(player) - worth(out)
        if gain < START_GAIN[board.scorer.points]:
            continue
        why = [f"{day:%A}: {player.name} projects {gain:+.1f} better."]
        if posture == "floor":
            why.append("You're well ahead this week, so this favors the safer floor.")
        elif posture == "ceiling":
            why.append("You're well behind this week, so this favors the higher ceiling.")
        if not board.of(out).context.playing:
            why.append(board.of(out).context.official and f"{out.name}: {board.of(out).context.official}"
                       or f"{out.name} is listed {out.injury_status}.")
        elif day not in games[out.player_id]:
            why.append(f"{out.name} has no game.")
        else:
            why.append(f"{out.name} has a weaker matchup or role.")
            why += [f"{out.name}: {f.note}" for f in board.of(out).context.factors
                    if f.name in ("fatigue", "altitude") and f.effect < 0]
        found.append(Action(URGENT if day == board.as_of else HIGH, "start_sit",
                            f"Start {player.name} over {out.name}", why, round(gain, 1),
                            players=[player.name, out.name],
                            low_confidence=any(board.of(p).low_confidence for p in (player, out))))
    return found


def category_actions(board: Board) -> list[Action]:
    """This week's close categories, or (Roto) where your roster ranks low."""
    if board.scorer.points:
        return []
    league = board.league
    if league.scoring.kind == "roto":
        rank, teams = board.category_ranks(league.my_team), len(league.all_teams)
        punted = board.punted(league.my_team)
        weak = [c for c in sorted(rank, key=rank.get, reverse=True)
                if rank[c] > (teams + 1) / 2 and c not in punted][:3]
        return [Action(HIGH, "category", f"Improve {', '.join(weak)}",
                       [f"{c}: your roster ranks {rank[c]} of {teams}." for c in weak]
                       + ["Estimated from rosters, not the official standings."])] if weak else []
    close = streaming.close_behind(board)
    if not close:
        return []
    return [Action(HIGH, "category", f"Chase {', '.join(close)} this week",
                   ["You're behind, but close enough to flip them."])]


def build_action_plan(league: LeagueContext, board: Board | None = None,
                      **board_options) -> ActionPlan:
    """Never raises: a part that fails is reported and the rest still shows."""
    try:
        board = board or Board(league, **board_options)
    except Exception as error:
        return ActionPlan([], league.notices + [
            f"Couldn't analyze this league ({type(error).__name__}). Try Demo Mode."])
    plan = ActionPlan([], list(dict.fromkeys(league.notices + board.notices)))
    try:
        punted = sorted(board.punted(league.my_team)
                        | {c for c, s in board.matchup_state().items() if s.hopeless})
        plan.punted = punted
        if punted:
            plan.notices.append(f"Ignoring {', '.join(punted)}: punted or out of reach.")
    except Exception as error:
        plan.notices.append(f"Couldn't check for punted categories ({type(error).__name__}).")

    def part(name, run, default):
        try:
            return run()
        except Exception as error:
            plan.notices.append(f"Couldn't work out {name} ({type(error).__name__}).")
            return default

    plan.actions += part("injury moves", lambda: injury_actions(board), [])
    fills, filled = part("empty slots", lambda: empty_slot_actions(board), ([], set()))
    swaps = part("start/sit", lambda: start_sit_actions(board, filled), [])
    covered = {a.players[1] for a in swaps}  # "start X over Y" already benches Y
    plan.actions = [a for a in plan.actions
                    if not (a.kind == "injury" and a.players[0] in covered)] + swaps
    plan.actions = fills + plan.actions
    plan.actions += part("category advice", lambda: category_actions(board), [])

    plan.streamers, message = part(
        "streamers", lambda: streaming.find_streamers(board, STREAMERS_SHOWN), ([], ""))
    if message:
        plan.streamer_note = message
        plan.notices.append(message)
    for i, s in enumerate(plan.streamers[:3]):
        title = f"Stream {s.name}" + (f" for {s.drop}" if s.drop else "")
        level = HIGH if i == 0 and not s.low_confidence else MAYBE
        steps = []
        if s.ir_move:
            title = f"Move {s.ir_move} to IR + Free Add {s.name} (no drop needed)"
            level = URGENT if i == 0 and not s.low_confidence else level
            steps = [f"{s.ir_move} is Out and your IR slot is open."]
            plan.actions = [a for a in plan.actions
                            if not (a.kind == "ir" and a.players == [s.ir_move])]
        for swap_action in swaps:
            if s.drop and s.drop == swap_action.players[0]:
                note = f"If you add {s.name} and drop {s.drop}, start {s.name} instead."
                if note not in swap_action.reasons and i == 0:
                    swap_action.reasons.append(note)
        plan.actions.append(Action(level, "stream", title,
                                   steps + s.reasons + s.warnings + [s.bid + "."], s.gain,
                                   players=[s.name], low_confidence=s.low_confidence,
                                   label="ir_free_add" if s.ir_move else "",
                                   warnings=list(s.warnings), horizon=s.label))

    plan.long_term = part("long-term upgrades", lambda: long_term.find_long_term(board), [])
    plan.outlook = part("your roster's outlook", lambda: long_term.roster_outlook(board), [])
    plan.schedule_flags = part("playoff schedule flags",
                               lambda: trading.find_schedule_flags(board), [])
    streamed = {s.name for s in plan.streamers[:3]}
    for idea in [i for i in plan.long_term if i.name not in streamed][:2]:
        title = f"{idea.label}: add {idea.name}" + (f", drop {idea.drop}" if idea.drop else "")
        plan.actions.append(Action(MAYBE, "long_term", title, list(idea.reasons),
                                   idea.ros_gain, players=[idea.name], horizon=idea.label))

    plan.flags = part("shooting flags", lambda: trading.find_flags(board), [])
    plan.trades = part("trades", lambda: trading.find_trades(board, plan.flags), [])
    for i, t in enumerate(plan.trades[:3]):
        why = list(t.reasons)
        why.append(f"Your lineup {t.my_gain:+.1f} once shooting evens out; theirs "
                   f"{t.their_gain:+.1f} on season averages (per game).")
        if t.fill:
            why.append(f"Your open roster spot is filled by {t.fill}.")
        if t.drop:
            why.append(f"You would need to drop {t.drop}.")
        plan.actions.append(Action(HIGH if i == 0 else MAYBE, "trade",
                                   f"Offer {t.partner}: {' + '.join(t.give)} for "
                                   f"{' + '.join(t.receive)}", why, t.my_gain,
                                   players=t.give + t.receive, horizon=t.label))
    if not plan.trades:
        plan.notices.append("No fair trade helps both sides right now, so none is suggested.")
    in_trades = {n for t in plan.trades[:3] for n in t.give + t.receive}
    for flag in [f for f in plan.flags if f.name not in in_trades][:3]:
        word = {"sell_high": "Sell high on", "buy_low": "Buy low on",
                "breakout": "Hold (real breakout):"}[flag.label]
        plan.actions.append(Action(MAYBE, "flag", f"{word} {flag.name}", [flag.reason],
                                   players=[flag.name], label=flag.label))

    plan.actions.sort(key=lambda a: a.priority)  # stable: keeps the order above
    return plan


def main() -> None:
    from src.adapters.demo_adapter import load_demo_league

    parser = argparse.ArgumentParser(description="Show the demo league's action plan.")
    parser.add_argument("--categories", action="store_true", help="use 9-Cat scoring")
    args = parser.parse_args()
    plan = build_action_plan(load_demo_league("h2h_categories" if args.categories else "points"))
    for note in plan.notices:
        print(f"NOTE: {note}")
    for action in plan.actions:
        print(f"\n#{action.priority} {PRIORITY_NAMES[action.priority]}: {action.title}")
        for reason in action.reasons:
            print(f"   - {reason}")


if __name__ == "__main__":
    main()
