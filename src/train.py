"""LOCAL-ONLY script: train the shot quality model and grade it honestly.

    python -m src.train            # full data -> models/
    python -m src.train --sample   # quick test on data/sample_shots.csv

Grading rule: the model is tested on 2026-27 games it never saw, and compared
with simple guesses. Lower Brier score and log loss are better. After grading,
the saved model is refit on ALL shots, so it has also learned this season. The
scores therefore describe the same recipe trained without the test games.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss
from xgboost import XGBClassifier

from src.features import FEATURE_NAMES, build_features

ROOT = Path(__file__).resolve().parent.parent


def load_shots(path: Path) -> pd.DataFrame:
    shots = pd.read_csv(path, dtype={"gameId": str})
    shots = shots[shots["shotResult"].isin(["Made", "Missed"])]
    return shots.drop_duplicates(["gameId", "actionNumber"]).reset_index(drop=True)


def split_by_game(shots: pd.DataFrame, test_share: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the LAST games. Whole games only, so no game is in both halves."""
    games = sorted(shots["gameId"].unique())
    held_out = set(games[-max(1, int(len(games) * test_share)):])
    is_test = shots["gameId"].isin(held_out)
    return shots[~is_test], shots[is_test]


def candidates() -> dict:
    return {
        "xgboost": XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=5,
                                 min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
                                 eval_metric="logloss", random_state=7),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
            early_stopping=False, random_state=7),
    }


def grade(made: np.ndarray, chance: np.ndarray) -> dict:
    return {"brier": round(float(brier_score_loss(made, chance)), 5),
            "log_loss": round(float(log_loss(made, chance, labels=[0, 1])), 5)}


def train(shots: pd.DataFrame, model_dir: Path) -> dict:
    """Pick the better model, grade it on unseen games, and save model + scores."""
    season = shots["gameId"].str[3:5]
    if season.nunique() > 1:  # honest forward test: learn the past, predict this season
        train_set, test_set = shots[season < season.max()], shots[season == season.max()]
        test_description = "2026-27 games (model trained on 2025-26 only)"
    else:
        train_set, test_set = split_by_game(shots)
        test_description = "last 20% of games"

    made = lambda df: (df["shotResult"] == "Made").astype(int).to_numpy()

    # Choose between the two models using training games only, never the test games.
    fit_set, choose_set = split_by_game(train_set)
    choices = {}
    for name, model in candidates().items():
        model.fit(build_features(fit_set), made(fit_set))
        chance = model.predict_proba(build_features(choose_set))[:, 1]
        choices[name] = grade(made(choose_set), chance)
    best = min(choices, key=lambda n: choices[n]["log_loss"])

    model = candidates()[best].fit(build_features(train_set), made(train_set))
    chance = model.predict_proba(build_features(test_set))[:, 1]

    # Baselines: what you could guess with no machine learning at all.
    overall = made(train_set).mean()
    by_type = pd.Series(made(train_set)).groupby(train_set["actionType"].to_numpy()).mean()
    type_guess = test_set["actionType"].map(by_type).fillna(overall).to_numpy()

    metrics = {
        "trained_on": date.today().isoformat(),
        "model": best,
        "model_selection": choices,
        "test_games": test_description,
        "train_shots": int(len(train_set)),
        "test_shots": int(len(test_set)),
        "test": {
            "model": grade(made(test_set), chance),
            "baseline_league_average": grade(made(test_set), np.full(len(test_set), overall)),
            "baseline_2pt_vs_3pt": grade(made(test_set), type_guess),
        },
        "test_average_predicted_fg": round(float(chance.mean()), 4),
        "test_actual_fg": round(float(made(test_set).mean()), 4),
    }
    # Grading is done, so now learn from every shot we have.
    final = candidates()[best].fit(build_features(shots), made(shots))
    metrics["saved_model_shots"] = int(len(shots))

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": FEATURE_NAMES}, model_dir / "xpts_model.joblib",
                compress=3)
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the shot quality model.")
    parser.add_argument("--sample", action="store_true", help="quick test run on the sample file")
    args = parser.parse_args()

    if args.sample:  # a throwaway folder, so a test never replaces the real model
        data_file, model_dir = ROOT / "data" / "sample_shots.csv", Path(tempfile.mkdtemp())
    else:
        data_file, model_dir = ROOT / "data" / "training_shots.csv", ROOT / "models"
    if not data_file.exists():
        print(f"No data at {data_file}. Run: python -m src.fetch_training_data")
        return
    print(json.dumps(train(load_shots(data_file), model_dir), indent=2))
    print(f"Saved to {model_dir}")


if __name__ == "__main__":
    main()
