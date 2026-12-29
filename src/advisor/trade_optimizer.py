"""Sell-high / buy-low flags and trades that both sides have a reason to accept.

Your side judges players on EXPECTED value: part of any hot or cold shooting is
taken back out. The other side judges on season averages, which is what they see.
A deal is shown only if your lineup gains on your view and theirs gains on theirs.
In category leagues each side also weighs its own weak categories more.

Low-confidence players are never part of a trade, on either side, and are never
the player dropped to make room. Players ruled Out are left out too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

from src.adapters.base import Player, Team
from src.advisor.scoring_translator import LUCK, REGRESSION, ROLE_JUMP, Board

BENCH_WEIGHT = 0.2     # a bench player matters, but much less than a starter
NEED_HIGH, NEED_LOW = 1.5, 0.5  # category weight for a team's weak / strong categories
FAIR_GAP = 0.15        # package values may differ by this share of the best player
MIN_GAIN = {True: 0.5, False: 0.15}  # points leagues / category leagues
PLAYOFF_EDGE = 2       # extra (or missing) playoff games that are worth mentioning
PLAYOFF_BUY = "Playoff Schedule Buy"
PLAYOFF_SELL = "Sell Before Bad Playoff Schedule"


@dataclass
class Flag:
    player_id: str
    name: str
    team_id: str
    label: str   # "sell_high", "buy_low" or "breakout" (hold)
    luck: float
    reason: str


@dataclass
class Trade:
    partner_id: str
    partner: str
    give: list[str]           # player names
    receive: list[str]
    my_gain: float
    their_gain: float
    fill: str = ""            # who takes the roster spot you open up
    drop: str = ""            # who you'd cut to make room
    reasons: list[str] = field(default_factory=list)
    score: float = 0.0
    label: str = ""           # PLAYOFF_BUY, PLAYOFF_SELL or ""
    playoff_edge: float = 0.0  # playoff games per player: received minus given


@dataclass
class ScheduleFlag:
    player_id: str
    name: str
    team_id: str
    label: str          # PLAYOFF_BUY or PLAYOFF_SELL
    playoff_games: int
    playoff_light: int
    reason: str


def find_schedule_flags(board: Board, limit: int = 4) -> list[ScheduleFlag]:
    """Opponents' players with a great playoff schedule, and mine with a bad one.
    Only players good enough to matter are listed."""
    average = board.season.averages()
    typical = average.playoff_games
    if not typical:
        return []
    mine = board.league.my_team.team_id
    found = {PLAYOFF_BUY: [], PLAYOFF_SELL: []}
    for team in board.league.all_teams:
        for player in team.roster:
            v = board.of(player)
            if v.low_confidence or board.talent(player) <= board.ros_replacement:
                continue
            o = board.outlook(player)
            if team.team_id != mine and o.playoff_games - typical >= PLAYOFF_EDGE - 1 \
                    and o.playoff_games + o.playoff_light \
                    >= typical + average.playoff_light + PLAYOFF_EDGE:
                label = PLAYOFF_BUY
            elif team.team_id == mine and typical - o.playoff_games >= PLAYOFF_EDGE - 1:
                label = PLAYOFF_SELL
            else:
                continue
            found[label].append((board.talent(player), ScheduleFlag(
                player.player_id, player.name, team.team_id, label, o.playoff_games,
                o.playoff_light,
                f"{o.playoff_games} playoff games in weeks 19-22 ({o.playoff_light} on light "
                f"nights); the typical NBA team has {typical:g}.")))
    return [flag for rows in found.values()
            for _, flag in sorted(rows, key=lambda x: x[0], reverse=True)[:limit]]


def playoff_edge(board: Board, give: list[Player], receive: list[Player]) -> float:
    def per_player(players):
        return sum(board.outlook(p).playoff_games for p in players) / len(players)
    return round(per_player(receive) - per_player(give), 1)


def find_flags(board: Board) -> list[Flag]:
    """Heaters on my team, buy-low targets on everyone else's."""
    flags = []
    mine = board.league.my_team.team_id
    for team in board.league.all_teams:
        for player in team.roster:
            v = board.of(player)
            luck = v.context.luck_delta
            if v.low_confidence or luck is None or not v.context.playing:
                continue
            boost = v.context.factor("injuries")
            boosted = boost is not None and boost.effect > 0
            if team.team_id == mine and luck >= LUCK:
                hot = f"Scoring {luck:+.1f} points a game above shot quality"
                if board.breakout(player):
                    label, why = "breakout", (f"Real breakout, hold: {hot.lower()}, but "
                                              "minutes or touches rose too.")
                elif board.rising(player):
                    label, why = "sell_high", (f"{hot}. The role grew, but shot quality "
                                               "didn't rise with it.")
                elif v.context.minutes_delta is None:
                    label, why = "sell_high", f"{hot}. Too few games to confirm any role change."
                else:
                    label, why = "sell_high", f"{hot} with no bigger role behind it."
                flags.append(Flag(player.player_id, player.name, team.team_id, label, luck, why))
            elif team.team_id != mine and (
                    (luck <= -LUCK and (v.context.minutes_delta or 0) > -ROLE_JUMP)
                    or (luck < 0 and (board.rising(player) or boosted))):
                why = "more minutes or touches" if board.rising(player) else \
                    "an injured teammate" if boosted else "a steady role"
                flags.append(Flag(player.player_id, player.name, team.team_id, "buy_low", luck,
                                  f"Scoring {luck:+.1f} a game against shot quality, with {why}."))
    return sorted(flags, key=lambda f: abs(f.luck), reverse=True)


def tradeable(board: Board, team: Team) -> list[Player]:
    return [p for p in team.roster if p.lineup_slot != "IR"
            and not (v := board.of(p)).low_confidence and v.context.playing and v.stats.shrunk]


def need_weights(board: Board, team: Team) -> dict[str, float]:
    """Category leagues: weigh a team's weakest third up and strongest third down."""
    if board.scorer.points:
        return {}
    count, punted, weights = len(board.league.all_teams), board.punted(team), {}
    for c, rank in board.category_ranks(team).items():
        if c in punted:  # never chase what's already given up
            weights[c] = 0.0
        elif rank > count * 2 / 3:
            weights[c] = NEED_HIGH
        elif rank <= count / 3:
            weights[c] = NEED_LOW
    return weights


def breaks_strength(board: Board, roster: list[Player]) -> bool:
    """Would my new roster turn a top-third category into a bottom-half one?"""
    if board.scorer.points:
        return False
    team, count = board.league.my_team, len(board.league.all_teams)
    before, after = board.category_ranks(team), board.category_ranks(team, roster)
    return any(before[c] <= count / 3 and after[c] > count / 2 for c in before)


class View:
    """What players are worth to one side of a trade."""

    def __init__(self, board: Board, team: Team, expected: bool):
        self.board, self.expected = board, expected
        self.weights = need_weights(board, team)
        free = sorted((self.value(p) for p in board.league.waiver_pool
                       if (v := board.of(p)).context.playing and not v.low_confidence
                       and v.stats.shrunk), reverse=True)[:3]
        self.replacement = sum(free) / len(free) if free else 0.0

    def value(self, player: Player) -> float:
        v = self.board.of(player)
        stats, luck = v.stats.shrunk, v.context.luck_delta
        if self.expected and luck and "PTS" in stats and not self.board.breakout(player):
            stats = {**stats, "PTS": stats["PTS"] - REGRESSION * luck}
        return self.board.scorer.value(stats, self.weights)


def strength(view: View, roster: list[Player]) -> float:
    """Best lineup above replacement, plus a little for the bench."""
    def worth(player):
        if not view.board.of(player).context.playing:
            return 0.0
        return max(view.value(player) - view.replacement, 0.0)

    healthy = [p for p in roster if p.lineup_slot != "IR"]
    starters = {p.player_id for p in view.board.lineup(healthy, worth).values()}
    return sum(worth(p) * (1.0 if p.player_id in starters else BENCH_WEIGHT) for p in healthy)


def worst_drop(board: Board, roster: list[Player], keep: set[str]) -> Player | None:
    """The weakest player who may be dropped."""
    options = [p for p in roster if p.player_id not in keep and not board.protected(p)]
    return min(options, key=lambda p: board.of(p).value, default=None)


def views(board: Board, partner: Team) -> tuple[View, View]:
    return (View(board, board.league.my_team, expected=True),
            View(board, partner, expected=False))


def evaluate_trade(board: Board, partner: Team, give: list[Player], receive: list[Player],
                   sides: tuple[View, View] | None = None) -> Trade | None:
    """None unless the trade is fair and improves both lineups.

    Uneven trades: the side getting fewer players fills the open spot with a
    replacement-level free agent; the side getting more must drop its worst.
    """
    if any(board.of(p).low_confidence for p in give + receive):
        return None
    mine_view, their_view = sides or views(board, partner)
    gains, nets, fill, drop = [], [], "", ""
    for view, team, out, incoming, is_me in (
            (mine_view, board.league.my_team, give, receive, True),
            (their_view, partner, receive, give, False)):
        out_ids = {p.player_id for p in out}
        after = [p for p in team.roster if p.player_id not in out_ids] + incoming
        # The fairness check uses plain season values, the same for both sides.
        package_in = sum(board.of(p).value for p in incoming)
        package_out = sum(board.of(p).value for p in out)
        if len(incoming) < len(out):    # open spot: add a free agent
            package_in += board.replacement * (len(out) - len(incoming))
            if is_me:
                fill = "a replacement-level free agent"
        elif len(incoming) > len(out):  # too many players: drop the worst
            cut = worst_drop(board, after, {p.player_id for p in incoming})
            if cut is None:
                return None
            after = [p for p in after if p.player_id != cut.player_id]
            package_out += board.of(cut).value
            if is_me:
                drop = cut.name
        # A replacement-level filler adds 0 above replacement to the lineup itself.
        if is_me and breaks_strength(board, after):
            return None
        gains.append(strength(view, after) - strength(view, team.roster))
        nets.append(package_in - package_out)

    my_gain, their_gain = gains
    best = max(board.of(p).value for p in give + receive) - min(board.floor, 0.0)
    floor = MIN_GAIN[board.scorer.points]
    if my_gain < floor or their_gain < floor:
        return None
    if any(abs(net) > FAIR_GAP * max(best, 1.0) for net in nets):
        return None
    return Trade(partner.team_id, partner.name, [p.name for p in give],
                 [p.name for p in receive], round(my_gain, 2), round(their_gain, 2),
                 fill, drop, score=min(my_gain, their_gain) + 0.5 * my_gain)


def find_trades(board: Board, flags: list[Flag] | None = None, limit: int = 5) -> list[Trade]:
    flags = find_flags(board) if flags is None else flags
    sell = {f.player_id for f in flags if f.label == "sell_high"}
    buy = {f.player_id for f in flags if f.label == "buy_low"}
    mine = [p for p in tradeable(board, board.league.my_team) if not board.breakout(p)]
    found = []
    for partner in board.league.all_teams:
        if partner.team_id == board.league.my_team.team_id:
            continue
        theirs = tradeable(board, partner)
        sides = views(board, partner)
        shapes = [([a], [b]) for a in mine for b in theirs]
        shapes += [(list(two), [one]) for two in combinations(mine, 2) for one in theirs
                   if board.of(one).value > max(board.of(p).value for p in two)]
        shapes += [([one], list(two)) for one in mine for two in combinations(theirs, 2)
                   if board.of(one).value > max(board.of(p).value for p in two)]
        for give, receive in shapes:
            trade = evaluate_trade(board, partner, give, receive, sides)
            if trade is None:
                continue
            for flag in flags:
                if flag.player_id in {p.player_id for p in give + receive}:
                    trade.reasons.append(f"{flag.name}: {flag.reason}")
            trade.score *= 1 + 0.25 * (sum(p.player_id in sell for p in give)
                                       + sum(p.player_id in buy for p in receive))
            trade.playoff_edge = edge = playoff_edge(board, give, receive)
            typical = board.season.averages().playoff_games
            if edge >= PLAYOFF_EDGE - 1:
                trade.label = PLAYOFF_BUY
            if edge > 0 and typical and any(
                    typical - board.outlook(p).playoff_games >= PLAYOFF_EDGE - 1 for p in give):
                trade.label = PLAYOFF_SELL
            if trade.label:
                trade.reasons.append(
                    f"{trade.label}: " + ", ".join(
                        f"{p.name} {board.outlook(p).playoff_games}" for p in receive)
                    + " playoff games against " + ", ".join(
                        f"{p.name} {board.outlook(p).playoff_games}" for p in give) + ".")
            trade.score *= 1 + 0.08 * max(-2.0, min(2.0, edge))  # a tie-breaker, not a driver
            found.append(trade)

    # Show different ideas: each of my players and each target appears once.
    picked, used = [], set()
    for trade in sorted(found, key=lambda t: t.score, reverse=True):
        names = set(trade.give + trade.receive)
        if not names & used:
            picked.append(trade)
            used |= names
        if len(picked) == limit:
            break
    return picked
