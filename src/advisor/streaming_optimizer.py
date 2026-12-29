"""Which free agents add the most for the rest of this fantasy week (Mon-Sun)?

Each day we build your best lineup with and without the pickup, so a game only
counts if there is a slot for it. That naturally favors light nights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from statistics import median

from src.adapters.base import Player, normalize_injury
from src.advisor.scoring_translator import PERCENT, Board

LIGHT_SLATE = 6       # NBA games or fewer = a light night
CANDIDATES = 60       # best free agents to study closely
CLOSE_WEIGHT = 1.5    # extra weight on categories you're losing narrowly
MIN_GAIN = {True: 1.0, False: 0.3}
LAST_ADD_GAIN = {True: 15.0, False: 3.0}  # the last add has to be clearly worth it
RISK_DISCOUNT = 0.7   # pickups that could flip a narrow ratio or turnover lead
FRAGILE = ("FG%", "FT%", "TOV")
ROS_SHARE, ROS_CATEGORY_GAP = 0.15, 1.5  # how much season value a swap may give up
MIN_ROS_GAIN = {True: 25.0, False: 5.0}  # season-long edge that counts as an upgrade
SHORT_TERM = "Short-Term Stream (This Week)"
LONG_TERM = "Long-Term ROS Upgrade"
PLAYOFF_STASH = "Playoff Stash / Buy-Low"


@dataclass
class Streamer:
    player_id: str
    name: str
    drop: str               # "" means you have an open roster spot
    gain: float             # extra lineup value for the rest of the week
    games: list[date] = field(default_factory=list)
    used_games: int = 0     # games that would actually make your lineup
    tags: list[str] = field(default_factory=list)
    bid: str = ""
    low_confidence: bool = False
    reasons: list[str] = field(default_factory=list)
    ir_move: str = ""       # player to move to IR, so nobody gets dropped
    warnings: list[str] = field(default_factory=list)
    # The long view. label is one of SHORT_TERM, LONG_TERM or PLAYOFF_STASH.
    label: str = SHORT_TERM
    this_week: float = 0.0      # projected value of their remaining games this week
    ros_value: float = 0.0
    playoff_games: int = 0
    playoff_light: int = 0


def season_gap(board: Board, drop: Player) -> float:
    """How much per-game season value a swap may give up."""
    return ROS_SHARE * abs(board.talent(drop)) if board.scorer.points else ROS_CATEGORY_GAP


def costs_too_much(board: Board, drop: Player, add: Player) -> bool:
    """True if this swap trades away long-term value for a busy week."""
    if board.talent(drop) - board.talent(add) > season_gap(board, drop):
        return True
    mine, theirs = board.outlook(drop), board.outlook(add)
    # Rest of season, with the playoff schedule counted: a small dip is fine.
    return mine.ros_value - theirs.ros_value \
        > season_gap(board, drop) * max(theirs.weighted_games, 1.0)


def is_ros_upgrade(board: Board, add: Player, drop: Player | None) -> bool:
    if board.of(add).low_confidence and not add.projected_stats:
        return False
    theirs = board.outlook(add)
    if theirs.per_game <= board.ros_replacement:
        return False
    before = board.outlook(drop).ros_value if drop else 0.0
    if drop and theirs.per_game < board.talent(drop):
        return False  # the schedule alone doesn't make a worse player an upgrade
    return theirs.ros_value - before >= MIN_ROS_GAIN[board.scorer.points]


def week_days(today: date) -> list[date]:
    return [today + timedelta(n) for n in range(7 - today.weekday())]


def category_weights(board: Board) -> dict[str, float]:
    """Ignore punted or hopeless categories; lean toward narrow deficits."""
    if board.scorer.points:
        return {}
    weights = {c: 0.0 for c in board.punted(board.league.my_team)}
    for name, state in board.matchup_state().items():
        if state.hopeless:
            weights[name] = 0.0
        elif not state.ahead and state.close and name not in weights:
            weights[name] = CLOSE_WEIGHT
    return weights


def close_behind(board: Board) -> list[str]:
    return [c for c, w in category_weights(board).items() if w > 1.0]


def leads_at_risk(board: Board) -> tuple[list[str], bool]:
    """(narrow FG% / FT% / turnover leads, are the counting stats already settled?)"""
    state = board.matchup_state()
    fragile = [c for c, s in state.items() if c in FRAGILE and s.ahead and s.close]
    counting = [s for c, s in state.items() if c not in FRAGILE]
    return fragile, bool(counting) and not any(s.close for s in counting)


def threatens(board: Board, player: Player, fragile: list[str]) -> list[str]:
    """Which narrow leads this pickup could flip."""
    stats = board.of(player).stats.shrunk
    rostered = [board.of(p).stats.shrunk for t in board.league.all_teams for p in t.roster
                if board.of(p).stats.shrunk]
    m, out = board.league.current_matchup, []
    for name in fragile:
        if name in PERCENT:  # lots of attempts at a worse rate than you're shooting
            makes, tries = PERCENT[name]
            volume = stats.get(tries, 0.0)
            if volume >= median(r.get(tries, 0.0) for r in rostered) \
                    and stats.get(makes, 0.0) < float(m.my_categories[name]) * volume:
                out.append(name)
        elif stats.get(name, 0.0) >= median(r.get(name, 0.0) for r in rostered):
            out.append(name)
    return out


def ir_candidate(board: Board) -> Player | None:
    """An Out player who can move to an open IR slot, freeing a roster spot."""
    team = board.league.my_team
    used = sum(p.lineup_slot == "IR" for p in team.roster)
    if has_open_spot(board) or board.league.roster_slots.count("IR") <= used:
        return None
    out = [p for p in team.roster
           if p.lineup_slot != "IR" and normalize_injury(p.injury_status) == "OUT"]
    return max(out, key=lambda p: board.of(p).value, default=None)


def roster_games(board: Board, players: list[Player], days: list[date],
                 weights: dict) -> dict[str, dict[date, float]]:
    """{player_id: {day: that game's value}} for games not yet played."""
    schedule = board.engine.schedule
    wanted = {d.isoformat() for d in days}
    ahead = schedule[schedule["date"].isin(wanted) & ~schedule["final"].astype(bool)]
    by_team: dict[str, list] = {}
    for _, game in ahead.iterrows():
        for team in (game["home"], game["away"]):
            by_team.setdefault(team, []).append(game)
    out = {}
    for player in players:
        v = board.of(player)
        out[player.player_id] = {}
        if not v.stats.shrunk:
            continue
        for game in by_team.get(player.nba_team, []):
            context = board.engine.evaluate(player, game=game,
                                            shooting=board.shooting.get(player.player_id))
            if not context.playing:  # ruled out, at least for this game
                continue
            worth = board.project(v.stats, context, weights) - board.floor
            out[player.player_id][date.fromisoformat(game["date"])] = max(worth, 0.0)
    return out


def week_value(board: Board, roster: list[Player], games: dict, days: list[date]):
    """(total lineup value, {player_id: games that made the lineup})."""
    total, used = 0.0, {}
    for day in days:
        playing = [p for p in roster if day in games.get(p.player_id, {})]
        for player in board.lineup(playing, lambda p: games[p.player_id][day]).values():
            total += games[player.player_id][day]
            used[player.player_id] = used.get(player.player_id, 0) + 1
    return total, used


def fillable(board: Board, roster: list[Player]) -> int:
    """How many starting slots this roster can legally fill."""
    return len(board.lineup(roster, lambda p: 1.0))


def drop_options(board: Board) -> list[Player]:
    """Safe drops, weakest first. Protected players never appear."""
    mine = [p for p in board.league.my_team.roster if not board.protected(p)]
    return sorted(mine, key=lambda p: (board.outlook(p).ros_value, board.talent(p)))


def has_open_spot(board: Board) -> bool:
    spots = sum(s != "IR" for s in board.league.roster_slots)
    return sum(p.lineup_slot != "IR" for p in board.league.my_team.roster) < spots


def _tags(board: Board, dates: list[date]) -> list[str]:
    tags = []
    if any((b - a).days == 1 for a, b in zip(dates, dates[1:])):
        tags.append("Back-to-back")
    if any((dates[i + 2] - dates[i]).days <= 3 for i in range(len(dates) - 2)):
        tags.append("3 games in 4 days")
    days = board.engine.schedule["date"]
    if any((days == d.isoformat()).sum() <= LIGHT_SLATE for d in dates):
        tags.append("Light night")
    if len(dates) == 1:
        tags.append("1-day pickup")
    return tags


def _bid(board: Board, gain: float, best: float) -> str:
    share = gain / best if best > 0 else 0.0
    if board.league.waiver_type == "faab":
        percent = 10 if share >= 0.8 else 6 if share >= 0.5 else 2
        left = board.league.faab_remaining
        money = "" if left is None else f" (about ${max(1, round(left * percent / 100))} of ${left:.0f})"
        return f"Bid {percent}% of your remaining FAAB{money}"
    if board.league.waiver_type == "rolling":
        return "Worth using waiver priority" if share >= 0.8 else "Only if it costs no priority"
    return "Free agent: add any time"


def find_streamers(board: Board, limit: int = 5) -> tuple[list[Streamer], str]:
    """(ideas, message). The message explains an empty list."""
    adds = board.league.adds_remaining_this_week
    if adds is not None and adds <= 0:
        return [], "You have no adds left this week."
    days = week_days(board.as_of)
    weights = category_weights(board)
    roster = [p for p in board.league.my_team.roster if p.lineup_slot != "IR"]
    free = [p for p in board.league.waiver_pool
            if normalize_injury(p.injury_status) not in ("OUT", "DOUBTFUL")
            and board.of(p).stats.shrunk]
    free = sorted(free, key=lambda p: board.of(p).value, reverse=True)[:CANDIDATES]
    games = roster_games(board, roster + free, days, weights)
    if not any(games[p.player_id] for p in free):
        return [], "No NBA games left this fantasy week."

    ir = ir_candidate(board)
    if ir:
        roster = [p for p in roster if p.player_id != ir.player_id]
    if ir or has_open_spot(board):
        drops: list[Player | None] = [None]
    else:
        drops = list(drop_options(board)[:3])
        if not drops:
            return [], "Every player on your roster is protected, so there's no safe drop."
    before, _ = week_value(board, roster, games, days)
    needed = fillable(board, roster)

    last_add = adds is not None and adds <= 1
    minimum = (LAST_ADD_GAIN if last_add else MIN_GAIN)[board.scorer.points]
    fragile, settled = leads_at_risk(board)
    found = []
    for player in free:
        risk = threatens(board, player, fragile)
        if risk and settled:  # nothing left to win, only leads to lose
            continue
        best = None
        for drop in drops:  # weakest first
            if drop is not None and costs_too_much(board, drop, player):
                continue
            after = [p for p in roster if drop is None or p.player_id != drop.player_id]
            after.append(player)
            if fillable(board, after) < needed:  # would leave a position empty
                continue
            total, used = week_value(board, after, games, days)
            if best is None or total - before > best[0]:
                best = (total - before, drop, used.get(player.player_id, 0))
        if best is None:
            continue
        gain, drop, used_games = best
        if risk:
            gain *= RISK_DISCOUNT
        if gain < minimum:
            continue
        v = board.of(player)
        dates = sorted(games[player.player_id])
        unit = "fantasy points" if board.scorer.points else "category score points"
        reasons = [f"{len(dates)} game(s) left: {', '.join(f'{d:%a}' for d in dates)}; "
                   f"{used_games} would make your lineup.",
                   f"Adds about {gain:+.1f} {unit} this week"
                   + (" after the drop." if drop else ", with no drop needed.")]
        helps = [c for c in close_behind(board)
                 if board.scorer.z_scores(v.stats.shrunk).get(c, 0) > 0.5]
        if helps:
            reasons.append(f"Helps in close categories: {', '.join(helps)}.")
        if v.low_confidence:
            reasons.append(f"Low confidence: only {v.stats.games or 0} game(s) this season.")
        warnings = []
        if risk:
            warnings.append(f"Warning: could flip your narrow lead in {', '.join(risk)}.")
        if last_add:
            warnings.append("Warning: this spends your last add of the week, so you couldn't "
                            "react to a later injury.")
        outlook = board.outlook(player)
        upgrade = is_ros_upgrade(board, player, drop)
        if outlook.playoff_games:
            reasons.append(f"Playoffs (weeks 19-22): {outlook.playoff_games} games, "
                           f"{outlook.playoff_light} on light nights.")
        if upgrade:
            reasons.append("Also a better hold for the rest of the season, not just this week.")
        found.append(Streamer(player.player_id, player.name, drop.name if drop else "",
                              round(gain, 1), dates, used_games, _tags(board, dates),
                              low_confidence=v.low_confidence, reasons=reasons,
                              ir_move=ir.name if ir else "", warnings=warnings,
                              label=LONG_TERM if upgrade else SHORT_TERM,
                              this_week=round(sum(games[player.player_id].values()), 1),
                              ros_value=outlook.ros_value,
                              playoff_games=outlook.playoff_games,
                              playoff_light=outlook.playoff_light))
    found.sort(key=lambda s: (not s.low_confidence, s.gain), reverse=True)
    found = found[:limit]
    for idea in found:
        idea.bid = _bid(board, idea.gain, found[0].gain)
    if found:
        return found, ""
    if last_add:
        return found, "You have one add left, and no pickup is big enough to spend it on."
    return found, "No pickup beats what you already have this week."
