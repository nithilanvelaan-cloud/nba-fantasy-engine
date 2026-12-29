"""Turn player stats into what they're worth in THIS league.

Points league      -> fantasy points per game from the league's own weights.
Categories / Roto  -> z-scores: how far above or below a typical player, per category.

"value" is the season-long figure (for trades and drops). "projected" also applies
the next game's context factors (for start/sit and streaming).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from statistics import mean, median, pstdev

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src import quantiles
from src.adapters.base import BENCH_SLOTS, LeagueContext, Player, Team, normalize_injury
from src.advisor import horizon, player_stats
from src.factors.context_engine import ContextEngine, PlayerContext
from src.factors.game_data import load_games

# category -> (makes, attempts). Judged by volume, not by the bare percentage.
PERCENT = {"FG%": ("FGM", "FGA"), "FT%": ("FTM", "FTA"), "3P%": ("3PM", "3PA")}
RATIOS = {"AST/TO": ("AST", "TOV"), "A/TO": ("AST", "TOV")}
MISSES = {"FGMI": ("FGA", "FGM"), "FTMI": ("FTA", "FTM"), "3PMI": ("3PA", "3PM")}

LUCK = 2.0          # field-goal points per game above/below xPTS
ROLE_JUMP = 2.0     # extra minutes or usage that count as a bigger role
REGRESSION = 0.5    # share of shooting luck we expect to disappear
PUNT_Z = -0.5       # a roster this far below average (per player) has punted it
MAX_PUNTS = 3       # real punt builds give up one to three categories
LEAD_MARGIN = 0.10      # points leagues: this far ahead (or behind) changes strategy
LEAD_SHARE = 2 / 3      # categories: winning (or losing) this share does too
CORE_SHARE = 0.75   # top three quarters of the league's roster spots are never drops
PROJECTION_GAMES = 20   # after this many games, this season speaks for itself
PROJECTION_WEIGHT = 8   # the preseason projection counts like this many games
CLOSE_GAP, HOPELESS_GAP = 0.15, 0.35          # counting stats: share of opponent
PCT_CLOSE_GAP, PCT_HOPELESS_GAP = 0.03, 0.06  # percentages: plain difference


@dataclass
class CategoryState:
    """One category in this week's matchup."""
    ahead: bool
    close: bool
    hopeless: bool  # behind by too much to catch


@dataclass
class PlayerValue:
    player: Player
    stats: player_stats.PlayerStats
    context: PlayerContext
    value: float       # per game, small samples pulled toward average
    raw_value: float   # per game, exactly as played
    projected: float   # next game, with context factors. 0 if Out

    @property
    def low_confidence(self) -> bool:
        return self.stats.low_confidence


def with_misses(stats: dict) -> dict:
    out = dict(stats)
    for name, (tries, makes) in MISSES.items():
        if tries in out and makes in out:
            out[name] = max(0.0, out[tries] - out[makes])
    return out


class Scorer:
    """Values a stat line under one league's rules."""

    def __init__(self, league: LeagueContext, pool: list[dict]):
        scoring = league.scoring
        self.points = scoring.kind == "points"
        self.weights = dict(scoring.point_weights)
        self.lower = set(scoring.lower_is_better) | {"TOV"}
        self.unsupported: list[str] = []
        self.baselines: dict[str, tuple[float, float, float]] = {}  # (league %, mean, spread)
        known = set().union(*(with_misses(s) for s in pool)) if pool else set()
        if self.points:
            self.unsupported = sorted(k for k in self.weights if k not in known)
            return
        for name in scoring.categories:
            needed = PERCENT.get(name) or RATIOS.get(name) or (name,)
            if not set(needed) <= known:
                self.unsupported.append(name)
                continue
            rate = 0.0
            if name in PERCENT:
                made, tried = (sum(s.get(k, 0.0) for s in pool) for k in PERCENT[name])
                rate = made / tried if tried else 0.0
            numbers = [self._number(name, s, rate) for s in pool]
            self.baselines[name] = (rate, mean(numbers), pstdev(numbers))

    @staticmethod
    def _number(name: str, stats: dict, rate: float) -> float:
        if name in PERCENT:  # makes above what a typical shooter gets on those attempts
            makes, tries = PERCENT[name]
            return stats.get(makes, 0.0) - rate * stats.get(tries, 0.0)
        if name in RATIOS:
            top, bottom = RATIOS[name]
            return stats.get(top, 0.0) / max(stats.get(bottom, 0.0), 0.5)
        return stats.get(name, 0.0)

    def z_scores(self, stats: dict) -> dict[str, float]:
        out = {}
        for name, (rate, average, spread) in self.baselines.items():
            z = (self._number(name, stats, rate) - average) / spread if spread else 0.0
            out[name] = -z if name in self.lower else z
        return out

    def value(self, stats: dict, category_weights: dict | None = None) -> float:
        if not stats:
            return 0.0
        if self.points:
            full = with_misses(stats)
            return float(sum(w * full.get(k, 0.0) for k, w in self.weights.items()))
        weights = category_weights or {}
        return float(sum(z * weights.get(c, 1.0) for c, z in self.z_scores(stats).items()))


class Board:
    """Every player in one league, valued. The optimizers all read from this."""

    def __init__(self, league: LeagueContext, games: pd.DataFrame | None = None,
                 engine: ContextEngine | None = None, as_of: date | None = None,
                 shooting: dict | None = None, updates=None):
        self.league = league
        self.notices: list[str] = []
        if games is None:
            loaded = load_games()
            games = loaded.data
            if loaded.message:
                self.notices.append(loaded.message)
        self.engine = engine or ContextEngine(games=games, as_of=as_of, updates=updates)
        self.updates = self.engine.updates
        if self.updates:
            self.notices += self.updates.messages
        self.as_of = self.engine.as_of
        self.notices += self.engine.notices + [self.engine.freshness_notice()]
        if shooting is None:
            shooting = player_stats.load_shooting(league, games)
        if not shooting:
            self.notices.append("No shooting-luck data, so Sell-High and Buy-Low are off. "
                                "Run `python -m src.advisor.player_stats`.")
        self.shooting = shooting

        stats = player_stats.league_stats(league, games)
        contexts = self.engine.evaluate_league(league, shooting)
        players = {p.player_id: p for t in league.all_teams for p in t.roster}
        players.update({p.player_id: p for p in league.waiver_pool})
        pool = [s.shrunk for s in stats.values() if s.shrunk and not s.low_confidence]
        self.scorer = Scorer(league, pool or [s.shrunk for s in stats.values() if s.shrunk])
        if self.scorer.unsupported:
            self.notices.append("We can't score these league rules yet, so they're left out: "
                                + ", ".join(self.scorer.unsupported) + ".")
        if any(s.estimated for s in stats.values()):
            self.notices.append("Some made shots are estimated (the game file has no makes).")

        self._ranges: dict = {}
        self.values: dict[str, PlayerValue] = {}
        for pid, player in players.items():
            s, context = stats[pid], contexts[pid]
            self.values[pid] = PlayerValue(
                player, s, context, value=self.scorer.value(s.shrunk),
                raw_value=self.scorer.value(s.raw),
                projected=self.project(s, context) if context.playing else 0.0)
        self.season = horizon.SeasonOutlook(self.engine.schedule, self.as_of)
        self._set_levels()
        self.notices = list(dict.fromkeys(n for n in self.notices if n))

    def project(self, stats: player_stats.PlayerStats, context: PlayerContext,
                category_weights: dict | None = None) -> float:
        """One game's value: counting stats scaled by that game's context."""
        scaled = {k: v * context.multiplier for k, v in stats.shrunk.items()}
        return self.scorer.value(scaled, category_weights)

    def posture(self) -> str:
        """This week's situation: "floor" (protect a comfortable lead), "ceiling"
        (chase from well behind) or "" (play it straight)."""
        m = self.league.current_matchup
        if m is None:
            return ""
        if self.scorer.points:
            mine, theirs = m.my_score, m.opponent_score
            if mine is None or theirs is None or max(mine, theirs) <= 0:
                return ""
            margin = (mine - theirs) / max(mine, theirs)
            return "floor" if margin >= LEAD_MARGIN else \
                "ceiling" if margin <= -LEAD_MARGIN else ""
        state = self.matchup_state()
        if not state:
            return ""
        share = sum(s.ahead for s in state.values()) / len(state)
        return "floor" if share >= LEAD_SHARE else "ceiling" if share <= 1 - LEAD_SHARE else ""

    def range_ratios(self, player: Player) -> tuple[float, float, float] | None:
        """(floor, median, ceiling) next game, as multiples of the projection."""
        if player.player_id not in self._ranges:
            context = self.of(player).context
            self._ranges[player.player_id] = quantiles.ratios(
                self.engine.logs(player.name), context.multiplier)
        return self._ranges[player.player_id]

    def range_line(self, player: Player) -> str:
        """Floor / median / ceiling in words: points in a points league."""
        value = self.of(player)
        ranges = self.range_ratios(player) if value.context.playing else None
        if not ranges:
            return ""
        if self.scorer.points and value.projected > 0:
            floor, median_, ceiling = (value.projected * r for r in ranges)
            return (f"Next game range: floor {floor:.0f}, median {median_:.0f}, "
                    f"ceiling {ceiling:.0f} fantasy points.")
        floor, _, ceiling = ranges
        return f"Next game range: {floor:.0%} to {ceiling:.0%} of a typical projection."

    def _set_levels(self) -> None:
        free = sorted((v.value for p in self.league.waiver_pool
                       if (v := self.values[p.player_id]).context.playing
                       and not v.low_confidence and v.stats.shrunk), reverse=True)
        # Replacement level: what you can pick up for free (average of the best three).
        self.replacement = mean(free[:3]) if free else 0.0
        # "Strong" production: at least a typical rostered player.
        rostered = [v.raw_value for t in self.league.all_teams for p in t.roster
                    if (v := self.values[p.player_id]).stats.raw]
        self.strong = median(rostered) if rostered else float("inf")
        mine = [p for p in self.league.my_team.roster if p.lineup_slot != "IR"
                and self.of(p).stats.shrunk]
        self.core = {p.player_id for p in self.lineup(
            mine, lambda p: max(self.of(p).value, 0.0)).values()}
        self._set_depth()
        everyone = [v.value for v in self.values.values() if v.stats.shrunk]
        # A game from a player below this adds nothing worth counting.
        self.floor = 0.0 if self.scorer.points or not everyone \
            else float(np.percentile(everyone, 10))

    def _set_depth(self) -> None:
        """Calibrate replacement level and the drop floor to THIS league's size:
        a 14-team league with deep benches has far less on waivers than an 8-team one."""
        ranked = sorted((self.talent(v.player) for v in self.values.values()
                         if (v.stats.shrunk and not v.low_confidence)
                         or v.player.projected_stats), reverse=True)
        spots = self.league.rostered_spots
        self.rostered_spots = spots
        # The player ranked right at the last roster spot in the league.
        edge = ranked[max(0, spots - 3):spots + 3] if len(ranked) >= spots > 0 else []
        self.depth_level = mean(edge) if edge else None
        self.ros_replacement = (self.replacement + self.depth_level) / 2 \
            if edge else self.replacement
        cut = round(spots * CORE_SHARE)
        self.core_cut = cut
        self.core_line = ranked[cut] if 0 < cut < len(ranked) else None

    def talent(self, player: Player) -> float:
        """Per-game season value, leaning on the preseason projection while the
        sample is small (so a star who has been hurt isn't valued like a scrub)."""
        v = self.of(player)
        value = v.value if v.stats.shrunk else 0.0
        games = v.stats.games or 0
        if player.projected_stats and games < PROJECTION_GAMES:
            projected = self.scorer.value(player.projected_stats)
            weight = games / (games + PROJECTION_WEIGHT) if v.stats.shrunk else 0.0
            value = weight * value + (1 - weight) * projected
        return float(value)

    def outlook(self, player: Player) -> horizon.Outlook:
        """Rest-of-season and fantasy-playoff value."""
        back = player.return_date if normalize_injury(player.injury_status) == "OUT" else ""
        return self.season.outlook(player.nba_team, self.talent(player),
                                   self.ros_replacement, not_before=back)

    def ros_core(self, player: Player) -> bool:
        """Too good over the rest of the season for a league this size to give up."""
        return self.core_line is not None and self.talent(player) > self.core_line

    def of(self, player: Player) -> PlayerValue:
        return self.values[player.player_id]

    def protected(self, player: Player) -> str:
        """Why this player must never be suggested as a drop, or "" if droppable."""
        v = self.of(player)
        if player.lineup_slot == "IR":
            return "on IR"
        if v.low_confidence:
            return "low confidence: too few games to judge"
        if max(v.raw_value, v.value) >= self.strong:
            return "strong per-game production"
        if self.ros_core(player):
            return "high rest-of-season value for a league this size"
        starter = player.lineup_slot not in (None, *BENCH_SLOTS) or player.player_id in self.core
        if starter and normalize_injury(player.injury_status) == "QUESTIONABLE":
            return "a starter with a short-term injury"
        if self.cold_bounce(player):
            return "cold shooting that is likely to bounce back"
        return ""

    # --- Role and shooting luck ---

    def rising(self, player: Player) -> bool:
        c = self.of(player).context
        return (c.minutes_delta or 0) >= ROLE_JUMP or (c.usage_delta or 0) >= ROLE_JUMP

    def breakout(self, player: Player) -> bool:
        """Hot shooting backed by a bigger role AND shot quality that isn't falling."""
        luck = self.of(player).context.luck_delta
        trend = (self.shooting.get(player.player_id) or {}).get("xpts_trend")
        return (luck is not None and luck >= LUCK and self.rising(player)
                and (trend is None or trend > 0))

    def cold_bounce(self, player: Player) -> bool:
        c = self.of(player).context
        return (c.luck_delta is not None and c.luck_delta <= -LUCK
                and (c.minutes_delta or 0) > -ROLE_JUMP)

    # --- Categories ---

    def category_totals(self, roster: list[Player]) -> dict[str, float]:
        lines = [self.scorer.z_scores(self.of(p).stats.shrunk) for p in roster
                 if self.of(p).stats.shrunk]
        return {c: sum(z[c] for z in lines) for c in self.scorer.baselines}

    def category_ranks(self, team: Team, roster: list[Player] | None = None) -> dict[str, int]:
        """1 = best in the league. roster: ask "what if" about a changed roster."""
        others = [self.category_totals(t.roster) for t in self.league.all_teams
                  if t.team_id != team.team_id]
        mine = self.category_totals(team.roster if roster is None else roster)
        return {c: 1 + sum(o[c] > mine[c] for o in others) for c in mine}

    def punted(self, team: Team) -> set[str]:
        """Categories this roster has effectively given up on for the season."""
        players = sum(bool(self.of(p).stats.shrunk) for p in team.roster)
        if self.scorer.points or not players:
            return set()
        totals, ranks = self.category_totals(team.roster), self.category_ranks(team)
        teams = len(self.league.all_teams)
        # A punt is a choice made to win elsewhere. Weak at everything is just weak.
        if not any(rank <= (teams + 1) / 2 for rank in ranks.values()):
            return set()
        given_up = [c for c in totals
                    if totals[c] / players <= PUNT_Z and ranks[c] > teams * 2 / 3]
        return set(sorted(given_up, key=totals.get)[:MAX_PUNTS])

    def matchup_state(self) -> dict[str, CategoryState]:
        """This week's H2H categories. Empty for points, Roto or no matchup."""
        m = self.league.current_matchup
        if self.scorer.points or self.league.scoring.kind == "roto" or m is None:
            return {}
        out = {}
        for name in self.scorer.baselines:
            try:
                mine = float(m.my_categories[name])
                theirs = float(m.opponent_categories[name])
            except (KeyError, TypeError, ValueError):
                continue
            ahead = mine < theirs if name in self.scorer.lower else mine > theirs
            if name in PERCENT:
                gap, close, lost = abs(mine - theirs), PCT_CLOSE_GAP, PCT_HOPELESS_GAP
            else:
                gap = abs(mine - theirs) / max(abs(theirs), 1e-9)
                close, lost = CLOSE_GAP, HOPELESS_GAP
            out[name] = CategoryState(ahead, gap <= close, not ahead and gap > lost)
        return out

    def lineup(self, players: list[Player], worth) -> dict[int, Player]:
        """Best legal lineup: {starting slot number: player}. worth(player) >= 0."""
        slots = [s for s in self.league.roster_slots if s not in BENCH_SLOTS]
        if not slots or not players:
            return {}
        table = np.full((len(players), len(slots)), -1e6)
        for i, player in enumerate(players):
            for j, slot in enumerate(slots):
                if player.can_play(slot):
                    table[i, j] = worth(player) + 1e-6  # fill a slot even at zero
        # Extra zero columns let a player sit instead of taking an illegal slot.
        table = np.hstack([table, np.zeros((len(players), len(players)))])
        rows, columns = linear_sum_assignment(table, maximize=True)
        return {int(j): players[i] for i, j in zip(rows, columns) if j < len(slots)}
