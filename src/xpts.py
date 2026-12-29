"""Use the trained model: score shots, and flag who is running hot or cold.

xFG%       = the chance an average NBA shooter makes that shot.
xPTS       = xFG% x what the shot is worth (2 or 3).
Luck delta = actual points - xPTS. Positive = hot, negative = cold.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.adapters.base import Result
from src.features import FEATURE_NAMES, build_features
from src.live_nba import clip_url

MODEL_FILE = Path(__file__).resolve().parent.parent / "models" / "xpts_model.joblib"


def load_model(path: Path = MODEL_FILE) -> Result:
    """Load OUR saved model. Only load files you made: joblib files can run code."""
    try:
        bundle = joblib.load(path)
        if bundle["features"] != FEATURE_NAMES:
            return Result(ok=False, message="The shot model is out of date. Run: python -m src.train")
        return Result(ok=True, data=bundle["model"])
    except Exception as error:  # missing, damaged, or made by another library version
        return Result(ok=False, message=f"The shot model couldn't be loaded ({type(error).__name__}). "
                                        "Run: python -m src.train")


def score_shots(shots: pd.DataFrame, model) -> pd.DataFrame:
    """Add xfg, xpts, points and a video link to each shot."""
    out = shots.copy()
    value = (out["actionType"] == "3pt").map({True: 3, False: 2})
    out["xfg"] = model.predict_proba(build_features(out))[:, 1] if len(out) else []
    out["xpts"] = out["xfg"] * value
    out["points"] = (out["shotResult"] == "Made") * value
    out["clip_url"] = [clip_url(g, a) for g, a in zip(out["gameId"], out["actionNumber"])]
    return out


def flag_players(scored: pd.DataFrame, min_shots: int = 6, threshold: float = 4.0) -> list[dict]:
    """Players scoring far above (hot) or below (cold) their shot quality.

    Field goals only (no free throws). Each comes with up to 3 clips: the hardest
    shots a hot player made, or the easiest shots a cold player missed.
    """
    flags = []
    if scored.empty:
        return flags
    for person_id, shots in scored.groupby("personId"):
        delta = float(shots["points"].sum() - shots["xpts"].sum())
        if len(shots) < min_shots or abs(delta) < threshold:
            continue
        hot = delta > 0
        picks = shots[shots["shotResult"] == ("Made" if hot else "Missed")]
        picks = picks.sort_values("xfg", ascending=hot).head(3)
        flags.append({
            "person_id": int(person_id),
            "name": str(shots["playerNameI"].iloc[0]),
            "team": str(shots["teamTricode"].iloc[0]),
            "label": "hot" if hot else "cold",
            "shots": int(len(shots)),
            "points": int(shots["points"].sum()),
            "xpts": round(float(shots["xpts"].sum()), 1),
            "luck_delta": round(delta, 1),
            "clips": [{"text": f"{'Made' if hot else 'Missed'} {p.shotDistance:.0f} ft "
                               f"{p.actionType} ({p.xfg:.0%} chance)", "url": p.clip_url}
                      for p in picks.itertuples() if p.clip_url],
        })
    return sorted(flags, key=lambda f: abs(f["luck_delta"]), reverse=True)
