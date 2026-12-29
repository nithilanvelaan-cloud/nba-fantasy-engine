"""Moves that pay off after this week: ROS upgrades, playoff stashes, and how
your own roster looks for both.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.advisor import streaming_optimizer as streaming
from src.advisor.scoring_translator import Board


@dataclass
class Idea:
    player_id: str
    name: str
    drop: str          # "" means you have an open roster spot
    label: str         # streaming.LONG_TERM or streaming.PLAYOFF_STASH
    per_game: float
    this_week: float
    ros_value: float
    ros_gain: float
    games_left: int
    playoff_games: int
    playoff_light: int
    reasons: list[str] = field(default_factory=list)


def this_week(board: Board, players: list) -> dict[str, float]:
    """{player_id: projected value of their remaining games this fantasy week}."""
    days = streaming.week_days(board.as_of)
    games = streaming.roster_games(board, players, days, streaming.category_weights(board))
    return {pid: round(sum(found.values()), 1) for pid, found in games.items()}


def find_long_term(board: Board, limit: int = 10) -> list[Idea]:
    """Free agents worth holding past this week. Protected players are never drops."""
    roster = board.league.my_team.roster
    open_spot = streaming.has_open_spot(board)
    drops = [] if open_spot else streaming.drop_options(board)[:3]
    if not open_spot and not drops:
        return []
    free = [p for p in board.league.waiver_pool
            if (board.of(p).stats.shrunk and not board.of(p).low_confidence)
            or p.projected_stats]
    free = sorted(free, key=lambda p: board.outlook(p).ros_value, reverse=True)[:40]
    week = this_week(board, free)
    typical = board.season.averages()
    needed = streaming.fillable(board, [p for p in roster if p.lineup_slot != "IR"])

    found = []
    for player in free:
        o = board.outlook(player)
        if o.per_game <= board.ros_replacement - abs(board.ros_replacement) * 0.1:
            continue
        for drop in drops or [None]:
            after = [p for p in roster if p.lineup_slot != "IR"
                     and (drop is None or p.player_id != drop.player_id)] + [player]
            if streaming.fillable(board, after) < needed:
                continue
            if drop is not None and streaming.costs_too_much(board, drop, player):
                continue
            mine = board.outlook(drop) if drop else None
            gain = o.ros_value - (mine.ros_value if mine else 0.0)
            better_playoffs = o.playoff_value > (mine.playoff_value if mine else 0.0) \
                and o.playoff_games + o.playoff_light > \
                typical.playoff_games + typical.playoff_light
            if streaming.is_ros_upgrade(board, player, drop):
                label = streaming.LONG_TERM
            elif better_playoffs and gain > 0:
                label = streaming.PLAYOFF_STASH
            else:
                continue
            reasons = [f"{o.games_left} games left this season, {o.playoff_games} of them in "
                       f"the fantasy playoffs ({o.playoff_light} on light nights)."]
            if drop:
                reasons.append(f"{drop.name} has {mine.playoff_games} playoff games and "
                               f"ranks lower for the rest of the season.")
            if board.cold_bounce(player):
                reasons.append("Shooting has been unlucky, so buy before it bounces back.")
            if not board.of(player).context.playing:
                reasons.append(f"Currently listed {player.injury_status}: a stash.")
            found.append(Idea(player.player_id, player.name, drop.name if drop else "", label,
                              round(o.per_game, 2), week.get(player.player_id, 0.0),
                              o.ros_value, round(gain, 1), o.games_left, o.playoff_games,
                              o.playoff_light, reasons))
            break  # the weakest legal drop is enough
    found.sort(key=lambda i: (i.label != streaming.LONG_TERM, -i.ros_gain))
    return found[:limit]


def roster_outlook(board: Board) -> list[dict]:
    """Every player on your team, scored for BOTH horizons. Best long-term first."""
    roster = board.league.my_team.roster
    week = this_week(board, roster)
    rows = []
    for player in roster:
        o = board.outlook(player)
        rows.append({"name": player.name, "this_week": week.get(player.player_id, 0.0),
                     "per_game": round(o.per_game, 2), "ros_value": o.ros_value,
                     "games_left": o.games_left, "playoff_games": o.playoff_games,
                     "playoff_light": o.playoff_light,
                     "protected": board.protected(player)})
    return sorted(rows, key=lambda r: r["ros_value"], reverse=True)
