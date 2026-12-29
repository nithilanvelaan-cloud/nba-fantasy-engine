"""Turn play-by-play shots into the numbers the shot model reads.

Training and the live app BOTH use this file, so the model always sees shots
described the same way. Nothing here may reveal whether the shot went in.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

import numpy as np
import pandas as pd

# The columns we keep for every shot.
SHOT_COLUMNS = [
    "gameId", "actionNumber", "personId", "playerNameI", "teamTricode",
    "period", "clock", "xLegacy", "yLegacy", "shotDistance",
    "actionType", "subType", "descriptor", "shotResult",
]

SUB_TYPES = ["jump shot", "layup", "dunk", "hook"]
# Words the NBA uses to describe HOW a shot was taken ("driving floating", ...).
DESCRIPTOR_WORDS = [
    "driving", "pullup", "step back", "floating", "fadeaway", "turnaround",
    "cutting", "running", "putback", "tip", "alley-oop", "reverse",
    "finger roll", "bank",
]

FEATURE_NAMES = (
    ["x", "y", "distance", "angle", "is_three", "period", "seconds_left"]
    + [f"sub_{s}" for s in SUB_TYPES]
    + [f"desc_{d}" for d in DESCRIPTOR_WORDS]
)


def shots_from_actions(actions: Iterable[Any], game_id: str = "") -> pd.DataFrame:
    """Keep only the field-goal attempts from a list of play-by-play actions."""
    rows = []
    for action in actions or []:
        if not isinstance(action, dict) or action.get("actionType") not in ("2pt", "3pt"):
            continue  # free throws, rebounds, fouls and so on are not shots
        row = {column: action.get(column) for column in SHOT_COLUMNS}
        row["gameId"] = str(game_id)
        rows.append(row)
    return pd.DataFrame(rows, columns=SHOT_COLUMNS)


def clock_seconds(clock: Any) -> float:
    """'PT11M36.00S' -> 696.0 seconds left in the quarter. Unknown -> NaN."""
    found = re.fullmatch(r"PT(\d+)M([\d.]+)S", str(clock))
    if not found:
        return np.nan
    try:
        return int(found[1]) * 60 + float(found[2])
    except ValueError:
        return np.nan


def _column(shots: pd.DataFrame, name: str) -> pd.Series:
    return shots[name] if name in shots else pd.Series(np.nan, index=shots.index, dtype=object)


def _number(shots: pd.DataFrame, name: str) -> pd.Series:
    values = pd.to_numeric(_column(shots, name), errors="coerce").astype(float)
    return values.replace([np.inf, -np.inf], np.nan)


def _text(shots: pd.DataFrame, name: str) -> pd.Series:
    return _column(shots, name).map(lambda v: v.strip().lower() if isinstance(v, str) else "")


def build_features(shots: pd.DataFrame) -> pd.DataFrame:
    """One row of model inputs per shot.

    A missing number stays NaN ("unknown"), which tree models handle. That is
    safer than pretending an unknown shot was taken from 0 feet.
    """
    out = pd.DataFrame(index=shots.index)
    out["x"] = _number(shots, "xLegacy")  # tenths of a foot, left/right of the hoop
    out["y"] = _number(shots, "yLegacy")  # tenths of a foot, out from the hoop
    out["distance"] = _number(shots, "shotDistance")  # feet
    out["angle"] = np.degrees(np.arctan2(out["x"].abs(), out["y"]))  # 0 = straight on
    out["is_three"] = (_text(shots, "actionType") == "3pt").astype(float)
    out["period"] = _number(shots, "period")
    out["seconds_left"] = _column(shots, "clock").map(clock_seconds).astype(float)

    sub_type = _text(shots, "subType")
    for name in SUB_TYPES:
        out[f"sub_{name}"] = (sub_type == name).astype(float)
    descriptor = _text(shots, "descriptor")
    for word in DESCRIPTOR_WORDS:
        out[f"desc_{word}"] = descriptor.str.contains(rf"\b{re.escape(word)}\b", regex=True).astype(float)
    return out[FEATURE_NAMES]
