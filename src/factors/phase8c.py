"""Phase 8C signals. Each one is used live ONLY if it passed the walk-forward
test (models/context_metrics.json -> "phase_8c"). The backtest and the live
engine both call these functions, so what was tested is what runs.

    minutes model    projected minutes (recent games weigh more) x points per minute
    redistribution   an absent starter's minutes go mostly to the same position
                     and, for a ball handler, to the other ball handlers
    blowout          in lopsided games starters sit a bit and key reserves play more
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EWMA_SHORT, EWMA_LONG = 5, 10
MODEL_MIN_GAMES = 5
MODEL_CAP = 0.25

HIGH_MINUTES = 24.0        # "a high-minute starter"
HANDLER_AST_PER36 = 5.0    # assists that mark a primary ball handler
SAME_GROUP, HANDLER_SHARE, OTHER_SHARE = 1.0, 0.8, 0.2
REDISTRIBUTION_CAP = 0.15

BLOWOUT_GAP = 8.0
STARTER_MINUTES, BENCH_MINUTES, HIGH_USAGE = 28.0, 24.0, 20.0
BLOWOUT_CAP = 0.06


def ewma(values: np.ndarray, span: int) -> float:
    """Weighted average where each older game counts a bit less."""
    recent = np.asarray(values, dtype=float)[-span:]
    weights = (1 - 2 / (span + 1)) ** np.arange(len(recent) - 1, -1, -1)
    return float(np.dot(recent, weights) / weights.sum())


def projected_minutes(minutes: np.ndarray, short_share: float = 0.5) -> float:
    return short_share * ewma(minutes, EWMA_SHORT) \
        + (1 - short_share) * ewma(minutes, EWMA_LONG)


def minutes_model(rows: pd.DataFrame | None, short_share: float, strength: float) -> float | None:
    """How far "minutes x per-minute rate" sits from the plain season average.
    None if there aren't enough games."""
    if rows is None or len(rows) < MODEL_MIN_GAMES:
        return None
    minutes, production = rows["minutes"].to_numpy(), rows["production"].to_numpy()
    average = production.mean()
    if average <= 0 or minutes.sum() <= 0:
        return None
    rate = production.sum() / minutes.sum()
    effect = strength * (projected_minutes(minutes, short_share) * rate / average - 1)
    return float(max(-MODEL_CAP, min(MODEL_CAP, effect)))


def ball_handler(rows: pd.DataFrame | None) -> bool:
    if rows is None or rows["minutes"].sum() <= 0:
        return False
    return 36 * rows["ast"].sum() / rows["minutes"].sum() >= HANDLER_AST_PER36


def redistribution(mates: list, out: dict[str, float], me: str, my_group: str | None,
                   handlers: set[str], my_minutes: float) -> tuple[float, list[str]]:
    """(extra minutes as a share of my usual, names of the absent starters).

    mates: rotation.Mate for every regular, including me. out: {key: certainty}.
    """
    active = [m for m in mates if m.key not in out]
    if me not in {m.key for m in active}:
        return 0.0, []
    extra, names = 0.0, []
    for gone in mates:
        if gone.key not in out or gone.minutes < HIGH_MINUTES:
            continue
        shares = {}
        for mate in active:
            same = bool(gone.group and mate.group == gone.group)
            handler = gone.key in handlers and mate.key in handlers
            share = (SAME_GROUP if same else 0.0) + (HANDLER_SHARE if handler else 0.0)
            shares[mate.key] = share or OTHER_SHARE
        extra += gone.minutes * out[gone.key] * shares[me] / sum(shares.values())
        names.append(gone.name)
    return extra / max(my_minutes, 10.0), names


def redistribution_effect(share: float, strength: float) -> float:
    return float(max(0.0, min(REDISTRIBUTION_CAP, strength * share)))


def blowout(gap: float, minutes: float, usage: float, per_point: float) -> float:
    """gap: difference in net rating between the two teams (either direction)."""
    size = abs(gap) - BLOWOUT_GAP
    if size <= 0:
        return 0.0
    amount = min(BLOWOUT_CAP, per_point * size)
    if minutes >= STARTER_MINUTES:
        return -amount
    if minutes < BENCH_MINUTES and usage >= HIGH_USAGE:
        return amount
    return 0.0


# --- What passed the gate. A test keeps this matching models/context_metrics.json. ---
ENABLED = {"minutes_model": True, "redistribution": True, "blowout": False}
ALL_OFF = dict.fromkeys(ENABLED, False)
PARAMS = {"minutes_model": {"short_share": 0.5, "strength": 0.25},
          "redistribution": {"strength": 0.3},
          "blowout": {"per_point": 0.001}}
