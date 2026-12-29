"""A player's recent role: minutes, stability, usage and shooting luck."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

RECENT_GAMES = 7
MIN_GAMES_FOR_TREND = 8   # with fewer, "recent" is nearly the whole season
RECENT_BLEND = 0.7        # expected minutes = 70% recent (trimmed) + 30% season
STABILITY_GAMES = 10
STEADY_STABILITY = 0.80   # at or above: a dependable role
VOLATILE_STABILITY = 0.65  # below: minutes swing a lot
HOT_LUCK_PER_GAME = 2.0   # field-goal points above or below xPTS


@dataclass
class Form:
    season_minutes: float
    expected_minutes: float
    stability: float      # 1.0 = same minutes every night
    floor_minutes: float  # a bad-night figure: 1 game in 5 is lower
    minutes_delta: float  # expected minus season
    usage_delta: float
    fga_delta: float
    minutes_signal: float  # expected / season - 1
    usage_signal: float

    @property
    def role_type(self) -> str:
        if self.stability >= STEADY_STABILITY:
            return "steady"
        return "volatile" if self.stability < VOLATILE_STABILITY else "normal"


def trimmed_mean(values: np.ndarray) -> float:
    """Average without the highest and lowest, so one blowout or OT game can't mislead."""
    if len(values) >= 5:
        values = np.sort(values)[1:-1]
    return float(np.mean(values))


def usage(rows: pd.DataFrame) -> float:
    """Share of team possessions the player finished while on the floor, in percent."""
    bottom = rows["usage_bottom"].to_numpy().sum()
    return float(100 * rows["usage_top"].to_numpy().sum() / bottom) if bottom > 0 else 0.0


def recent_form(rows: pd.DataFrame | None) -> Form | None:
    """None if there aren't enough games to judge."""
    if rows is None or len(rows) < MIN_GAMES_FOR_TREND:
        return None
    minutes = rows["minutes"].to_numpy()
    season = float(minutes.mean())
    season_usage = usage(rows)
    if season <= 0:
        return None
    recent = rows.tail(RECENT_GAMES)
    expected = (RECENT_BLEND * trimmed_mean(minutes[-RECENT_GAMES:])
                + (1 - RECENT_BLEND) * season)
    recent_usage = usage(recent)
    last = minutes[-STABILITY_GAMES:]
    # Typical distance from the middle game, which ignores one freak night.
    spread = float(np.median(np.abs(last - np.median(last))))
    middle = float(np.median(last))
    stability = max(0.0, 1 - 1.5 * spread / middle) if middle > 0 else 0.0
    fga = rows["fga"].to_numpy()
    return Form(
        season_minutes=season, expected_minutes=expected, stability=min(1.0, stability),
        floor_minutes=float(np.percentile(last, 20)), minutes_delta=expected - season,
        usage_delta=recent_usage - season_usage,
        fga_delta=float(fga[-RECENT_GAMES:].mean() - fga.mean()),
        minutes_signal=expected / season - 1,
        usage_signal=recent_usage / season_usage - 1 if season_usage > 0 else 0.0)


def shooting_read(shooting: dict | None, form: Form | None) -> tuple[float | None, str]:
    """Compare recent actual points with our shot model's expected points (xPTS).

    shooting = {"points": 48, "xpts": 36.5, "games": 5}, all from field goals.
    Returns (points above xPTS per game, label). Missing or bad input -> (None, "").
    """
    try:
        games = float(shooting["games"])
        luck = (float(shooting["points"]) - float(shooting["xpts"])) / games
    except (TypeError, KeyError, ValueError, ZeroDivisionError):
        return None, ""
    if not np.isfinite(luck) or games <= 0:
        return None, ""
    bigger_role = form is not None and (form.minutes_delta >= 2 or form.usage_delta >= 2)
    if bigger_role:
        label = ("Real role breakout, but the shooting is also running hot."
                 if luck >= HOT_LUCK_PER_GAME else "Real role breakout.")
    elif luck >= HOT_LUCK_PER_GAME:
        label = "Unsustainable hot shooting: no bigger role behind it."
    elif luck <= -HOT_LUCK_PER_GAME:
        label = "Unlucky cold shooting: likely to bounce back."
    else:
        label = "Shooting about as expected."
    return luck, label
