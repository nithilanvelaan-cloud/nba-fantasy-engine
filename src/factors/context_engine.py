"""Why might a player score more or less than usual in their next game?

    python -m src.factors.context_engine   # show the factors for the demo team

Each factor is a small percentage (+0.04 means 4% better than usual) with a
plain-English reason. They add up to one multiplier for the player's average.
A factor with missing data counts as 0 and says so. Nothing here raises.

Two kinds of factor:
  * Basketball drivers (role, injuries, opponent, position, pace, venue): their
    WEIGHTS were tuned by src/factors/backtest_factors.py on 2026-27 games.
  * Situational tie-breakers (fatigue, altitude, travel, blowout): small fixed
    values. Two months is too little to tune them, and together with a road
    venue they can never cost more than SITUATIONAL_CAP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd

from src.adapters.base import LeagueContext, Player, normalize_injury, normalize_team
from src.factors import form as role_form
from src.factors import matchup, phase8c, return_ramp
from src.factors.game_data import (load_arenas, load_games, load_positions, load_schedule,
                                   position_group)
from src.factors.rotation import missing, rotation, teammate_boost
from src.player_matcher import match_player, normalize_name

# --- Tunable weights: how much of each raw signal to believe. ---
# DEFAULT_WEIGHTS are the starting guesses; WEIGHTS are what the backtest chose.
DEFAULT_WEIGHTS = {"minutes": 0.50, "usage": 0.35, "injuries": 1.0, "opponent": 0.50,
                   "position": 0.50, "pace": 1.0, "venue": 1.0}
# Fitted on games through 2026-12-27 (see models/context_metrics.json).
# "minutes" only applies to players the Phase 8C minutes model can't judge yet.
WEIGHTS = {"minutes": 0.50, "usage": 0.09, "injuries": 1.36, "opponent": 0.62,
           "position": 0.36, "pace": 1.07, "venue": 0.43}
# Most any one basketball factor can move a projection.
CAPS = {"role": 0.15, "injuries": 0.12, "opponent": 0.06, "position": 0.05, "pace": 0.04,
        "venue": 0.03}
# --- Fatigue, rest, travel ---
ROAD_B2B, HOME_B2B, FOUR_IN_SIX, THREE_IN_FOUR, REST_EDGE = 0.025, 0.015, 0.02, 0.015, 0.01
TIME_ZONE_PENALTY = 0.01
# --- Altitude (visitors only) ---
ALTITUDE = ((7000, 0.02), (5000, 0.015), (4000, 0.0075))  # (feet, penalty)
ALTITUDE_STACK = 0.0125  # extra on a road back-to-back or third game in four nights
BASELINE_MPG = 30.0      # heavier minutes feel thin air more, lighter minutes less
MPG_SCALE = (0.6, 1.2)
# --- Overall limits ---
SITUATIONAL = ("fatigue", "altitude", "travel", "blowout", "venue")
SITUATIONAL_CAP = 0.07
SPLIT_SHRINK, SPLIT_MIN_GAMES = 20, 5
OUT_STATUSES = {"OUT", "DOUBTFUL"}

MULTIPLIER_RANGE = (0.75, 1.25)
STALE_AFTER_DAYS = 3


@dataclass
class Factor:
    name: str  # "role", "injuries", "opponent", "fatigue", "altitude", "travel", "venue"
    effect: float
    note: str
    available: bool = True  # False means we had no data, so effect is 0
    signals: dict = field(default_factory=dict)  # raw inputs, before weights


@dataclass
class PlayerContext:
    player_id: str
    name: str
    factors: list[Factor] = field(default_factory=list)
    multiplier: float = 1.0
    playing: bool = True  # False if the player is Out or Doubtful
    next_game: date | None = None
    opponent: str = ""
    at_home: bool | None = None
    # Raw role numbers, for the trade and streaming tools later.
    minutes_delta: float | None = None
    usage_delta: float | None = None
    fga_delta: float | None = None
    expected_minutes: float | None = None
    minutes_stability: float | None = None  # 1.0 = same minutes every night
    minutes_floor: float | None = None
    role_type: str = ""  # "steady", "normal" or "volatile"
    # Phase 2 shot model: points above xPTS per game, and what it means.
    luck_delta: float | None = None
    shooting_note: str = ""
    # Phase 8B: the official injury report entry for this game, and the latest news.
    official: str = ""
    news: str = ""
    games_since_return: int | None = None

    def factor(self, name: str) -> Factor | None:
        return next((f for f in self.factors if f.name == name), None)


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _missing(name: str, why: str) -> Factor:
    return Factor(name, 0.0, why, available=False)


def weighted(name: str, signals: dict, weights: dict) -> float:
    """Turn raw signals into an effect. The backtest uses this too."""
    return float(_clamp(sum(weights[k] * v for k, v in signals.items()), CAPS[name]))


def _tuned(name: str, note: str, **signals: float) -> Factor:
    return Factor(name, weighted(name, signals, WEIGHTS), note, signals=signals)


def situational_cap(effects: dict[str, float]) -> float:
    """How much to give back so the combined situational penalty stops at the cap."""
    penalty = sum(min(0.0, effects.get(name, 0.0)) for name in SITUATIONAL)
    return max(0.0, -SITUATIONAL_CAP - penalty)


class ContextEngine:
    """Load the data once, then ask about as many players as you like.

    as_of is "today": games on or after it are never used as past results.
    infer_absences guesses that an unlisted player who missed the last game is
    still out.
    """

    def __init__(self, games: pd.DataFrame | None = None, schedule: pd.DataFrame | None = None,
                 arenas: dict | None = None, as_of: date | None = None,
                 positions: dict | None = None, infer_absences: bool = True,
                 updates=None, signals8c: dict | None = None):
        """updates: live_updates.Updates (official injuries and news), or None.
        signals8c: which Phase 8C signals are on. None = those that passed the test."""
        self.signals8c = dict(phase8c.ENABLED if signals8c is None else signals8c)
        self.updates = updates
        self.as_of = as_of or date.today()
        self.infer_absences = infer_absences
        self.notices: list[str] = []
        if games is None:
            games = self._take(load_games())
        if schedule is None:
            schedule = self._take(load_schedule())
        if arenas is None:
            arenas = self._take(load_arenas())
        if positions is None:
            positions = self._take(load_positions())
        self.schedule = schedule
        self.positions = positions
        self.arenas = arenas.get("arenas", {})
        self.neutral_sites = arenas.get("neutral_sites", {})
        self._team_cache: dict = {}
        self._rotations: dict = {}
        self._prepare(games[games["date"] < self.as_of.isoformat()].copy())

    def _take(self, result):
        if result.message:
            self.notices.append(result.message)
        return result.data

    def _prepare(self, games: pd.DataFrame) -> None:
        """Work out team totals and matchup ratings once."""
        games["poss_used"] = games["fga"] + 0.44 * games["fta"] + games["tov"]
        keys = ["gameId", "team"]
        team = games.groupby(keys, as_index=False).agg(
            opp=("opp", "first"), date=("date", "first"), minutes=("minutes", "sum"),
            pts=("pts", "sum"), used=("poss_used", "sum"), oreb=("oreb", "sum"))
        team["poss"] = team["used"] - team["oreb"]
        both = team[["gameId", "team", "pts", "poss"]].rename(
            columns={"team": "opp", "pts": "allowed", "poss": "opp_poss"})
        team = team.merge(both, on=["gameId", "opp"])
        team["game_poss"] = (team["poss"] + team["opp_poss"]) / 2
        self.team_games = team
        self.ratings = matchup.team_ratings(team)
        self.game_ids = {name: rows.sort_values(["date", "gameId"])["gameId"].tolist()
                         for name, rows in team.groupby("team")}

        merged = games.merge(team[keys + ["minutes", "used"]], on=keys, suffixes=("", "_team"))
        merged = merged.sort_values(["date", "gameId"])
        merged["usage_top"] = merged["poss_used"] * merged["minutes_team"] / 5
        merged["usage_bottom"] = merged["minutes"] * merged["used"]
        merged["production"] = (merged["pts"] + 1.2 * merged["reb"] + 1.5 * merged["ast"]
                                + 3 * merged["stl"] + 3 * merged["blk"] - merged["tov"])
        names = {n: normalize_name(n) for n in merged["name"].unique()}
        merged["group"] = merged["name"].map({n: self.positions.get(k) for n, k in names.items()})
        self.dvp = matchup.position_defense(merged)

        self.players = {}  # normalized name -> that player's games, oldest first
        self.rosters: dict[str, list[str]] = {}  # team -> players last seen there
        for _, rows in merged.groupby("personId", sort=False):
            key = normalize_name(rows["name"].iloc[-1])
            # Two players with the same name: keep neither rather than guess.
            self.players[key] = None if key in self.players else rows
            self.rosters.setdefault(rows["team"].iloc[-1], []).append(key)

    def logs(self, name: str) -> pd.DataFrame | None:
        key = normalize_name(name)
        if key not in self.players:
            key = match_player(name, self.players).name
        return self.players.get(key)

    def rotation(self, team: str) -> list:
        if team not in self._rotations:
            self._rotations[team] = rotation(team, self.game_ids.get(team, []), self.rosters,
                                             self.players, self.positions)
        return self._rotations[team]

    def group(self, player: Player) -> str | None:
        """G, F or C: from the saved player list, else from the league."""
        known = self.positions.get(normalize_name(player.name))
        return known or next((g for g in map(position_group, player.positions) if g), None)

    # --- The factors ---

    def _role(self, context: PlayerContext, form: role_form.Form | None) -> Factor:
        if form is None:
            return _missing("role", "Not enough games yet to spot a role change.")
        context.minutes_delta = form.minutes_delta
        context.usage_delta = form.usage_delta
        context.fga_delta = form.fga_delta
        context.expected_minutes = form.expected_minutes
        context.minutes_stability = form.stability
        context.minutes_floor = form.floor_minutes
        context.role_type = form.role_type
        return _tuned(
            "role", f"Expected {form.expected_minutes:.0f} min ({form.minutes_delta:+.1f} vs. "
                    f"season), {form.fga_delta:+.1f} shots, {form.usage_delta:+.1f} usage. "
                    f"{form.role_type.capitalize()} minutes.",
            minutes=form.minutes_signal, usage=form.usage_signal)

    def _injuries(self, rows, team: str, me: str, group: str | None,
                  reported_out: set, listed: set, infer: bool | None = None,
                  minutes: float | None = None) -> Factor:
        infer = self.infer_absences if infer is None else infer
        if self.signals8c.get("redistribution") and rows is not None and not self.team_games.empty:
            shared = self._redistribution(rows, team, me, group, reported_out, listed, infer,
                                          minutes)
            if shared is not None:
                return shared
        if rows is None or self.team_games.empty:
            return _missing("injuries", "No game history, so teammate injuries weren't weighed.")
        if rows["minutes"].mean() < 12:
            return Factor("injuries", 0.0, "Plays too little to expect extra touches.")
        mates = [m for m in self.rotation(team) if m.key != me]
        out = missing(mates, self.game_ids.get(team, []), reported_out, listed, infer)
        boost, reasons = teammate_boost(rows, team, group, mates, out)
        if not reasons:
            return Factor("injuries", 0.0, "No newly missing key teammate.",
                          signals={"injuries": 0.0})
        return _tuned("injuries", f"Missing: {'; '.join(reasons)}.", injuries=boost)

    def _redistribution(self, rows, team, me, group, reported_out, listed, infer,
                        minutes) -> Factor | None:
        """None when no high-minute starter is newly out (use the usual estimate)."""
        mates = self.rotation(team)
        out = missing([m for m in mates if m.key != me], self.game_ids.get(team, []),
                      reported_out, listed, infer)
        if not out:
            return None
        handlers = {m.key for m in mates if phase8c.ball_handler(self.players.get(m.key))}
        mine = minutes or float(rows["minutes"].mean())
        share, names = phase8c.redistribution(mates, out, me, group, handlers, mine)
        if not names:
            return None
        effect = phase8c.redistribution_effect(share, **phase8c.PARAMS["redistribution"])
        guessed = {m.name for m in mates if out.get(m.key, 1.0) < 1}
        listed_names = ", ".join(f"{n} (missed last game)" if n in guessed else n for n in names)
        return Factor("injuries", effect, f"Missing starter(s): {listed_names}. Their minutes "
                                          "go mostly to the same position.")

    def _opponent(self, opponent: str) -> Factor:
        rating = self.ratings.get(opponent)
        if rating is None:
            return _missing("opponent", "No data on the next opponent yet.")
        average, _ = matchup.averages(self.ratings)
        return _tuned("opponent", f"{opponent} allows {rating.defense:.1f} points per 100 "
                                  f"possessions (average {average:.1f}).",
                      opponent=matchup.shrink(rating.defense / average - 1, rating.games))

    def _position(self, opponent: str, group: str | None) -> Factor:
        ratio = self.dvp.get((opponent, group))
        if ratio is None:
            return _missing("position", "No position defense data for this matchup.")
        return _tuned("position", f"{matchup.GROUP_NAMES[group].capitalize()} do {ratio:+.0%} "
                                  f"against {opponent} compared with other positions.",
                      position=ratio)

    def _pace(self, team: str, opponent: str) -> Factor:
        mine, theirs = self.ratings.get(team), self.ratings.get(opponent)
        if mine is None or theirs is None:
            return _missing("pace", "No pace data for this game yet.")
        _, average = matchup.averages(self.ratings)
        expected = average + matchup.shrink(mine.pace - average, mine.games) \
            + matchup.shrink(theirs.pace - average, theirs.games)
        return _tuned("pace", f"Expected pace {expected:.1f} vs. {mine.pace:.1f} in their "
                              "usual game.", pace=expected / mine.pace - 1)

    def _team_schedule(self, team: str) -> pd.DataFrame:
        if team not in self._team_cache:
            s = self.schedule
            self._team_cache[team] = s[(s["home"] == team) | (s["away"] == team)] \
                .sort_values("date")
        return self._team_cache[team]

    def _load(self, team: str, day: date) -> tuple[bool, int, int]:
        """(played yesterday, games in 4 nights, games in 6 nights), counting day."""
        dates = set(self._team_schedule(team)["date"])

        def games_in(days: int) -> int:
            return sum((day - timedelta(n)).isoformat() in dates for n in range(days))

        return games_in(2) == 2, games_in(4), games_in(6)

    def _rest_days(self, team: str, day: date) -> int | None:
        dates = [d for d in self._team_schedule(team)["date"] if d < day.isoformat()]
        return (day - date.fromisoformat(dates[-1])).days - 1 if dates else None

    def _fatigue(self, team: str, opponent: str, day: date, visiting: bool) -> Factor:
        back_to_back, in_four, in_six = self._load(team, day)
        loads = []
        if back_to_back:
            loads.append((ROAD_B2B, "Second night of a road back-to-back.") if visiting
                         else (HOME_B2B, "Second night of a back-to-back, at home."))
        if in_six >= 4:
            loads.append((FOUR_IN_SIX, "Fourth game in six nights."))
        if in_four >= 3:
            loads.append((THREE_IN_FOUR, "Third game in four nights."))
        if loads:  # they overlap, so only the biggest penalty counts
            return Factor("fatigue", -max(p for p, _ in loads), " ".join(n for _, n in loads))
        mine, theirs = self._rest_days(team, day), self._rest_days(opponent, day)
        if theirs == 0 and mine is not None and mine > 0:
            return Factor("fatigue", REST_EDGE, "Rested, while the opponent played yesterday.")
        return Factor("fatigue", 0.0, "Normal rest.")

    def _site(self, game) -> dict | None:
        """Elevation and time zone of the building a game is played in."""
        if game["neutral"]:
            return self.neutral_sites.get(game["city"])
        return self.arenas.get(game["home"])

    def _travel(self, team: str, game, minutes: float | None) -> list[Factor]:
        """Altitude and time-zone factors."""
        site = self._site(game)
        if site is None:
            return [_missing("altitude", "Unknown arena."), _missing("travel", "Unknown arena.")]
        visiting = game["neutral"] or game["home"] != team
        day = date.fromisoformat(game["date"])
        earlier = self._team_schedule(team)
        earlier = earlier[earlier["date"] < game["date"]]
        last = None if earlier.empty else earlier.iloc[-1]
        gap = None if last is None else (day - date.fromisoformat(last["date"])).days

        altitude, note = 0.0, "No altitude effect."
        penalty = next((p for feet, p in ALTITUDE if site["elevation_ft"] >= feet), 0.0)
        if visiting and penalty:
            scale = 1.0 if minutes is None else \
                max(MPG_SCALE[0], min(MPG_SCALE[1], minutes / BASELINE_MPG))
            altitude = -penalty * scale
            note = f"Visiting altitude ({site['elevation_ft']:,} ft)"
            note += "." if minutes is None else f", scaled for {minutes:.0f} min a game."
            back_to_back, in_four, _ = self._load(team, day)
            if back_to_back or in_four >= 3:
                altitude -= ALTITUDE_STACK
                note += f" Tired legs add {ALTITUDE_STACK:.2%}."

        travel = Factor("travel", 0.0, "No big time-zone change.")
        previous = None if last is None else self._site(last)
        if previous is not None and gap <= 2:
            shift = abs(site["utc_offset"] - previous["utc_offset"])
            if shift >= 2:
                travel = Factor("travel", -TIME_ZONE_PENALTY,
                                f"Crossed {shift} time zones since the last game.")
        return [Factor("altitude", altitude, note), travel]

    def _minutes_model(self, context: PlayerContext, rows) -> None:
        """Recent-weighted minutes x points per minute takes over from the old
        minutes-trend signal."""
        if not self.signals8c.get("minutes_model"):
            return
        params = phase8c.PARAMS["minutes_model"]
        effect = phase8c.minutes_model(rows, **params)
        if effect is None:
            return
        role = context.factor("role")
        if role is not None and role.signals:
            trend = (f"Trend: {context.minutes_delta:+.1f} min, {context.fga_delta:+.1f} shots, "
                     f"{context.usage_delta:+.1f} usage vs. season. "
                     f"{context.role_type.capitalize()} minutes.")
            context.factors[context.factors.index(role)] = _tuned(
                "role", trend, **{**role.signals, "minutes": 0.0})
        projected = phase8c.projected_minutes(rows["minutes"].to_numpy(), params["short_share"])
        context.factors.append(Factor("minutes_model", effect,
                                      f"Projected {projected:.0f} minutes (recent games count "
                                      "more)."))

    def _blowout(self, team: str, opponent: str, day: date, minutes: float | None,
                 rows=None) -> Factor:
        if self.signals8c.get("blowout"):
            mine, theirs = self.ratings.get(team), self.ratings.get(opponent)
            if mine and theirs and rows is not None:
                gap = matchup.shrink(mine.net, mine.games) - matchup.shrink(theirs.net,
                                                                            theirs.games)
                effect = phase8c.blowout(gap, minutes or 0.0, role_form.usage(rows),
                                         **phase8c.PARAMS["blowout"])
                return Factor("blowout", effect, f"Lopsided matchup ({abs(gap):.0f} net-rating "
                                                 "gap).")
        penalty, gap = matchup.blowout_risk(self.ratings.get(team), self.ratings.get(opponent),
                                            minutes or 0.0, self._load(team, day)[0])
        if not penalty:
            return Factor("blowout", 0.0, "No real blowout risk.")
        return Factor("blowout", penalty, f"Lopsided matchup ({gap:.0f} net-rating gap): "
                                          "starters may sit late.")

    def _venue(self, team: str, game, rows) -> Factor:
        if game["neutral"]:
            return Factor("venue", 0.0, "Neutral-site game.")
        home = game["home"] == team
        where = "home" if home else "road"
        if rows is not None:
            side = rows["home"].to_numpy() == int(home)
            production = rows["production"].to_numpy()
            count, average = int(side.sum()), production.mean() if len(production) else 0.0
            if count >= SPLIT_MIN_GAMES and len(rows) > count and average > 0:
                split = float(production[side].mean() / average - 1)
                return _tuned("venue", f"Plays {split:+.0%} vs. their average in {where} games "
                                       f"({count} games).",
                              venue=split * count / (count + SPLIT_SHRINK))
        arena = self.arenas.get(game["home"])
        if arena is None:
            return _missing("venue", "Unknown arena.")
        effect = arena["home_factor"] if home else -arena["home_factor"]
        return _tuned("venue", f"Typical {where}-game effect.", venue=effect)

    def _return(self, context: PlayerContext, team: str, rows, game) -> Factor:
        none = Factor("return", 0.0, "")
        if rows is None or float(rows["minutes"].mean()) < return_ramp.MIN_MINUTES:
            return none
        own = rows[rows["team"] == team]
        if own.empty:
            return none
        dates = self.team_games.loc[self.team_games["team"] == team, "date"]
        since = return_ramp.games_since_return(sorted(own["date"]), sorted(dates), game["date"])
        context.games_since_return = since
        upcoming = self._team_schedule(team)
        ahead = int(((upcoming["date"] >= self.as_of.isoformat())
                     & (upcoming["date"] < game["date"])
                     & ~upcoming["final"].astype(bool)).sum())
        trim = return_ramp.trim(since, ahead)
        if not trim:
            return none
        which = ("first", "second", "third")[min(2, since + ahead)]
        return Factor("return", -trim, f"Likely on a minutes limit: {which} game back after "
                                       "a multi-week absence.")

    def _official(self, context: PlayerContext, name: str, when: str) -> None:
        """The official report overrides the league site, for the game it names."""
        context.news = self.updates.news_for(name)
        entry = self.updates.entry(name, when)
        if entry is None:
            return
        context.official = (f"Official injury report ({self.updates.report_label}): "
                            f"{entry['status'].title()}"
                            + (f", {entry['reason']}" if entry["reason"] else "") + ".")
        if entry["status"] in OUT_STATUSES:
            context.playing = False
        elif entry["status"] in ("AVAILABLE", "PROBABLE"):
            context.playing = True

    # --- Putting it together ---

    def evaluate(self, player: Player, out_players: list[Player] = (),
                 active_players: list[Player] = (), shooting: dict | None = None,
                 game=None) -> PlayerContext:
        """All factors for one player's next game.

        out_players / active_players: what the league says about other players.
        shooting: optional recent {"points", "xpts", "games"} from the shot model.
        game: a schedule row, to ask about a particular game instead of the next.
        """
        context = PlayerContext(player.player_id, player.name)
        context.playing = normalize_injury(player.injury_status) not in OUT_STATUSES
        try:
            self._fill(context, player, list(out_players), list(active_players), shooting, game)
        except Exception:  # last safety net: bad data must never crash the app
            context.factors = [_missing("error", "Couldn't work out factors for this player.")]
        back = situational_cap({f.name: f.effect for f in context.factors})
        if back > 0:
            context.factors.append(Factor(
                "cap", back, f"Situational penalties are limited to {SITUATIONAL_CAP:.0%}."))
        total = 1.0 + sum(f.effect for f in context.factors)
        context.multiplier = max(MULTIPLIER_RANGE[0], min(MULTIPLIER_RANGE[1], total))
        return context

    def _fill(self, context, player, out_players, active_players, shooting, game) -> None:
        rows = self.logs(player.name)
        team = normalize_team(player.nba_team)
        if not team and rows is not None:
            team = rows["team"].iloc[-1]
        me, group = normalize_name(player.name), self.group(player)
        form = role_form.recent_form(rows)
        minutes = None if rows is None else (
            form.expected_minutes if form else float(rows["minutes"].mean()))
        context.factors.append(self._role(context, form))
        self._minutes_model(context, rows)
        context.luck_delta, context.shooting_note = role_form.shooting_read(shooting, form)
        reported = {normalize_name(p.name) for p in out_players}
        listed = reported | {normalize_name(p.name) for p in active_players}

        if game is None:
            upcoming = self._team_schedule(team)
            upcoming = upcoming[(upcoming["date"] >= self.as_of.isoformat())
                                & ~upcoming["final"].astype(bool)]
            game = None if upcoming.empty else upcoming.iloc[0]
        infer = None
        if self.updates is not None and game is not None:
            when = game["date"]
            reported |= self.updates.out_on(team, when)
            listed |= reported
            if (team, when) in self.updates.submitted:
                infer = False  # their report is in, so no need to guess who's out
            self._official(context, player.name, when)
        elif self.updates is not None:
            context.news = self.updates.news_for(player.name)
        context.factors.append(
            self._injuries(rows, team, me, group, reported - {me}, listed, infer, minutes))

        if game is None:
            context.factors.append(_missing("schedule", "No upcoming game found."))
            return
        day = date.fromisoformat(game["date"])
        context.next_game = day
        context.at_home = bool(game["home"] == team)
        context.opponent = opponent = game["away"] if context.at_home else game["home"]
        visiting = bool(game["neutral"]) or not context.at_home
        context.factors.append(self._opponent(opponent))
        context.factors.append(self._position(opponent, group))
        context.factors.append(self._pace(team, opponent))
        context.factors.append(self._blowout(team, opponent, day, minutes, rows))
        context.factors.append(self._fatigue(team, opponent, day, visiting))
        context.factors.extend(self._travel(team, game, minutes))
        context.factors.append(self._venue(team, game, rows))
        context.factors.append(self._return(context, team, rows, game))

    def evaluate_league(self, league: LeagueContext,
                        shooting: dict[str, dict] | None = None) -> dict[str, PlayerContext]:
        """Every rostered and waiver player, keyed by player_id.

        shooting (optional) is {player_id: {"points", "xpts", "games"}}.
        """
        players = [p for t in league.all_teams for p in t.roster] + league.waiver_pool
        out = [p for p in players if normalize_injury(p.injury_status) in OUT_STATUSES]
        healthy = [p for p in players if normalize_injury(p.injury_status) not in OUT_STATUSES]
        return {p.player_id: self.evaluate(p, out, healthy, (shooting or {}).get(p.player_id))
                for p in players}
    def freshness_notice(self) -> str:
        """A warning if the saved games are old, else an empty string."""
        if self.team_games.empty:
            return ""
        newest = date.fromisoformat(self.team_games["date"].max())
        if (self.as_of - newest).days <= STALE_AFTER_DAYS:
            return ""
        return (f"Game data only goes up to {newest}. "
                "Run `python -m src.fetch_game_logs` to update it.")


def main() -> None:
    from src.adapters.demo_adapter import load_demo_league

    league = load_demo_league()
    engine = ContextEngine()
    for note in engine.notices + [engine.freshness_notice()]:
        if note:
            print(f"NOTE: {note}")
    contexts = engine.evaluate_league(league)
    for player in league.my_team.roster:
        c = contexts[player.player_id]
        when = f"{c.next_game} {'vs' if c.at_home else 'at'} {c.opponent}" if c.next_game else "-"
        print(f"\n{c.name}: x{c.multiplier:.3f} ({when}){'' if c.playing else '  OUT'}")
        if c.shooting_note:
            print(f"   {c.shooting_note}")
        for f in c.factors:
            if f.effect or not f.available:
                print(f"   {f.effect:+.1%} {f.name}: {f.note}")


if __name__ == "__main__":
    main()
