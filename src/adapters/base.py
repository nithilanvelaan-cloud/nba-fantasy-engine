"""The shared league blueprint and the safety net for internet requests.

Every platform (Demo, Sleeper, ESPN, Yahoo) fills in the same LeagueContext, so
the rest of the app never needs to know where a league came from.

READ-ONLY RULE: safe_get() is the only web helper here, and it can only GET (read).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import requests
from dotenv import load_dotenv

from src.player_matcher import normalize_name

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
POSITIONS = ("PG", "SG", "SF", "PF", "C")

SCORING_KINDS = ("points", "h2h_categories", "roto")
WAIVER_TYPES = ("faab", "rolling", "fa")
BENCH_SLOTS = ("BE", "IR")

# Which player positions may fill each lineup slot.
SLOT_POSITIONS = {
    "PG": {"PG"}, "SG": {"SG"}, "SF": {"SF"}, "PF": {"PF"}, "C": {"C"},
    "G": {"PG", "SG"},
    "F": {"SF", "PF"},
    # ESPN has a few extra combo slots.
    "SG/SF": {"SG", "SF"}, "G/F": {"PG", "SG", "SF", "PF"},
    "PF/C": {"PF", "C"}, "F/C": {"SF", "PF", "C"},
    "UTIL": {"PG", "SG", "SF", "PF", "C"},
    "BE": {"PG", "SG", "SF", "PF", "C"},
    "IR": {"PG", "SG", "SF", "PF", "C"},
}


# Each site abbreviates a few NBA teams differently. These map to NBA.com's spelling.
TEAM_ALIASES = {"PHL": "PHI", "PHO": "PHX", "GS": "GSW", "NY": "NYK", "SA": "SAS",
                "NO": "NOP", "UTH": "UTA", "WSH": "WAS", "BRK": "BKN", "CHO": "CHA", "FA": ""}
INJURY_ALIASES = {
    "": "ACTIVE", "ACTIVE": "ACTIVE", "NORMAL": "ACTIVE", "HEALTHY": "ACTIVE", "P": "ACTIVE",
    "DTD": "QUESTIONABLE", "GTD": "QUESTIONABLE", "Q": "QUESTIONABLE",
    "DAY_TO_DAY": "QUESTIONABLE", "QUESTIONABLE": "QUESTIONABLE",
    "D": "DOUBTFUL", "DOUBTFUL": "DOUBTFUL",
    "O": "OUT", "OUT": "OUT", "INJ": "OUT", "IR": "OUT", "IL": "OUT", "IL+": "OUT",
    "SUSPENSION": "OUT", "SUSP": "OUT", "NA": "OUT",
}


def normalize_team(abbr: Any) -> str:
    text = str(abbr or "").strip().upper()
    return TEAM_ALIASES.get(text, text)


def normalize_injury(status: Any) -> str:
    """One spelling for injuries. An unfamiliar status is passed through, not hidden."""
    text = str(status or "").strip().upper() if isinstance(status, str) else ""
    return INJURY_ALIASES.get(text, text)


def load_env() -> None:
    """Read the private .env file, if there is one."""
    try:
        load_dotenv(ROOT / ".env")
    except (OSError, UnicodeError):
        pass


# ---------------------------------------------------------------------------
# League blueprint
# ---------------------------------------------------------------------------

@dataclass
class Player:
    player_id: str
    name: str
    nba_team: str = ""
    positions: list[str] = field(default_factory=list)
    injury_status: str = "ACTIVE"  # e.g. ACTIVE, QUESTIONABLE, OUT
    lineup_slot: str | None = None  # None means the player is unrostered
    stats: dict[str, Any] = field(default_factory=dict)  # per-game averages
    # The platform's own season projection (ESPN only). Keeps an injured star from
    # looking worthless just because they have barely played yet.
    projected_stats: dict[str, Any] = field(default_factory=dict)
    return_date: str = ""  # "YYYY-MM-DD" if the platform expects them back then

    def has_stat(self, key: str) -> bool:
        """True only for a real, usable number (not missing, text, or NaN)."""
        try:
            return math.isfinite(float(self.stats.get(key)))
        except (TypeError, ValueError):
            return False

    def stat(self, key: str, default: float = 0.0) -> float:
        """Read a stat without crashing. Use has_stat() to tell 0 from missing."""
        return float(self.stats[key]) if self.has_stat(key) else default

    def can_play(self, slot: str) -> bool:
        return bool(SLOT_POSITIONS.get(slot, set()) & set(self.positions))


@dataclass
class Team:
    team_id: str
    name: str
    roster: list[Player] = field(default_factory=list)

    @property
    def starters(self) -> list[Player]:
        return [p for p in self.roster if p.lineup_slot and p.lineup_slot not in BENCH_SLOTS]


@dataclass
class ScoringSettings:
    kind: str  # one of SCORING_KINDS
    point_weights: dict[str, float] = field(default_factory=dict)  # points leagues
    categories: list[str] = field(default_factory=list)  # category leagues
    lower_is_better: set[str] = field(default_factory=set)  # e.g. {"TOV"}


@dataclass
class Matchup:
    week: int
    opponent_team_id: str
    # Points leagues use the scores; category leagues use the category totals.
    my_score: float | None = None
    opponent_score: float | None = None
    my_categories: dict[str, float] = field(default_factory=dict)
    opponent_categories: dict[str, float] = field(default_factory=dict)


@dataclass
class Transaction:
    """One recent league move, e.g. an add, drop, or trade."""
    kind: str
    team_id: str = ""
    added: list[str] = field(default_factory=list)  # player names
    dropped: list[str] = field(default_factory=list)


@dataclass
class LeagueContext:
    platform: str
    league_id: str
    league_name: str
    season: str
    scoring: ScoringSettings
    roster_slots: list[str]  # one entry per slot, so two bench spots = "BE", "BE"
    waiver_type: str  # one of WAIVER_TYPES
    my_team: Team
    all_teams: list[Team]  # includes my_team
    waiver_pool: list[Player]
    current_matchup: Matchup | None = None  # None during a bye or the off-season
    faab_remaining: float | None = None
    waiver_priority: int | None = None
    # None means "no weekly limit" or "the platform did not tell us".
    adds_remaining_this_week: int | None = None
    weekly_add_limit: int | None = None
    is_demo: bool = False
    notices: list[str] = field(default_factory=list)  # messages to show the user
    transactions: list[Transaction] = field(default_factory=list)
    trending_adds: list[str] = field(default_factory=list)  # player_ids, hottest first

    def __post_init__(self) -> None:
        """Every platform and saved copy passes through here: anyone on ANY team,
        matched by ID or by name, is removed from the waiver pool."""
        rostered = [p for t in [self.my_team, *self.all_teams] for p in t.roster]
        ids = {p.player_id for p in rostered}
        names = {normalize_name(p.name) for p in rostered} - {""}
        self.waiver_pool = [p for p in self.waiver_pool
                            if p.player_id not in ids and normalize_name(p.name) not in names]

    @property
    def team_count(self) -> int:
        return len(self.all_teams)

    @property
    def rostered_spots(self) -> int:
        """How many players the whole league can hold, not counting IR."""
        return self.team_count * sum(s != "IR" for s in self.roster_slots)

    def problems(self) -> list[str]:
        """List anything missing or inconsistent. An empty list means healthy."""
        found = []
        if self.scoring.kind not in SCORING_KINDS:
            found.append(f"Unknown scoring type: {self.scoring.kind}")
        elif self.scoring.kind == "points" and not self.scoring.point_weights:
            found.append("Points league has no point values.")
        elif self.scoring.kind != "points" and not self.scoring.categories:
            found.append("Category league has no categories.")
        if not self.roster_slots:
            found.append("No roster slots were found.")
        if self.waiver_type not in WAIVER_TYPES:
            found.append(f"Unknown waiver type: {self.waiver_type}")
        team_ids = {t.team_id for t in self.all_teams}
        if self.my_team.team_id not in team_ids:
            found.append("Your team is not in the league's team list.")
        if self.current_matchup and self.current_matchup.opponent_team_id not in team_ids:
            found.append("This week's opponent is not in the league's team list.")
        return found


# ---------------------------------------------------------------------------
# Safety net
# ---------------------------------------------------------------------------

@dataclass
class Result:
    """Either data that worked, or a plain-English message saying what went wrong.

    When saved data is used, ok is True AND message explains the data may be old.
    """
    ok: bool
    data: Any = None
    message: str = ""
    from_cache: bool = False


def run_safely(label: str, action: Callable[[], Any]) -> Result:
    """Run any function and turn an unexpected error into a friendly Result.

    Phase 3 wraps the ESPN and Yahoo libraries with this, since they make their
    own web calls. Only the error's type is shown, as its text could hold secrets.
    """
    try:
        return Result(ok=True, data=action())
    except Exception as error:  # deliberately broad: this is the last safety net
        return Result(ok=False, message=f"{label} ran into a problem ({type(error).__name__}). "
                                        "Try again, or use Demo Mode.")


def safe_get(
    url: str,
    label: str,
    params: dict[str, Any] | None = None,
    cache_file: Path | str | None = None,
    timeout: float = 8.0,
    attempts: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> Result:
    """Read JSON from a website. Always returns a Result and never raises.

    label is the friendly name used in messages, e.g. "Sleeper".
    cache_file must be unique to this exact request (one file per league), so one
    league's saved data can never be shown for another.
    """
    attempts = max(1, attempts)
    message = f"{label} could not be reached."

    for attempt in range(attempts):
        wait = float(2 ** attempt)  # wait longer each time: 1s, 2s, 4s...
        try:
            response = requests.get(url, params=params, timeout=timeout)
            status = response.status_code
            if status == 200:
                data = response.json()
                _save_cache(cache_file, data)
                return Result(ok=True, data=data)
            if status == 429:
                message = f"{label} is getting too many requests right now."
                wait = _retry_after(response, wait)
            elif status >= 500:
                message = f"{label} is having server trouble right now."
            # The remaining errors won't fix themselves, so don't retry them or
            # hide them behind old data. The user needs to correct something.
            elif status == 404:
                return Result(ok=False, message=f"{label} couldn't find that. "
                                                "Double-check the league ID or username.")
            elif status in (401, 403):
                return Result(ok=False, message=f"{label} wouldn't allow access. The league may "
                                                "be private, or your login details may have expired.")
            else:
                return Result(ok=False, message=f"{label} didn't accept the request (code {status}).")
        except requests.Timeout:
            message = f"{label} took too long to respond."
        except requests.ConnectionError:
            message = f"Couldn't connect to {label}. Check your internet connection."
        except ValueError:  # the reply was not valid JSON
            message = f"{label} sent back data we couldn't read."
        except requests.RequestException:
            message = f"{label} could not be reached."

        if attempt < attempts - 1:
            sleep(wait)

    cached = _load_cache(cache_file)
    if cached is not None:
        return Result(ok=True, data=cached, from_cache=True,
                      message=f"{message} Showing saved data, which may be out of date.")
    return Result(ok=False, message=f"{message} Try again soon, or use Demo Mode.")


def _retry_after(response: requests.Response, default: float) -> float:
    """Respect the site's requested wait, capped so the app never seems frozen."""
    try:
        seconds = float(response.headers.get("Retry-After", default))
    except (TypeError, ValueError):
        return default
    return min(max(seconds, 0.0), 10.0) if math.isfinite(seconds) else default


def _save_cache(cache_file: Path | str | None, data: Any) -> None:
    if cache_file is None:
        return
    try:
        path = Path(cache_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file first so a crash can't leave a half-written cache.
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(json.dumps(data), encoding="utf-8")
        temp.replace(path)
    except (OSError, TypeError, ValueError):
        pass  # The cache is a bonus. Failing to save must not break a good request.


def _load_cache(cache_file: Path | str | None) -> Any:
    if cache_file is None:
        return None
    try:
        return json.loads(Path(cache_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Saved leagues (the fallback when ESPN or Yahoo is unreachable)
# ---------------------------------------------------------------------------

def save_league(league: LeagueContext, path: Path | str) -> None:
    data = asdict(league)
    data["scoring"]["lower_is_better"] = sorted(league.scoring.lower_is_better)
    _save_cache(path, data)


def load_saved_league(path: Path | str) -> LeagueContext | None:
    """Rebuild a saved league, or None if there isn't a usable one."""
    data = _load_cache(path)
    try:
        def player(p):
            return Player(**p)

        def team(t):
            return Team(t["team_id"], t["name"], [player(p) for p in t["roster"]])

        data["scoring"]["lower_is_better"] = set(data["scoring"]["lower_is_better"])
        data["scoring"] = ScoringSettings(**data["scoring"])
        data["my_team"] = team(data["my_team"])
        data["all_teams"] = [team(t) for t in data["all_teams"]]
        data["waiver_pool"] = [player(p) for p in data["waiver_pool"]]
        data["transactions"] = [Transaction(**t) for t in data["transactions"]]
        if data["current_matchup"]:
            data["current_matchup"] = Matchup(**data["current_matchup"])
        return LeagueContext(**data)
    except (KeyError, TypeError, ValueError):
        return None


def use_saved_league(path: Path | str, problem: str) -> Result:
    """After a temporary failure, show the last good copy and say that it is old."""
    league = load_saved_league(path)
    if league is None:
        return Result(ok=False, message=f"{problem} Try again soon, or use Demo Mode.")
    message = f"{problem} Showing saved data, which may be out of date."
    league.notices.append(message)
    return Result(ok=True, data=league, from_cache=True, message=message)
