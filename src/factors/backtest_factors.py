"""LOCAL-ONLY: test the context factors on this season's games and tune weights.

    python -m src.factors.backtest_factors
    python -m src.factors.backtest_factors --through 2026-12-27   # fixed data cut

It also runs the Phase 8C gate: each new signal must lower (or keep) the error on
both the validation slice and the held-out games before the app may use it, and
it trains the floor / median / ceiling models (models/quantile_model.joblib).

Walk-forward and leak-free: each game is predicted using only earlier games.
Weights are tuned on the earlier 60% of player-games and scored on the later
40%, which the tuning never saw. Writes models/context_metrics.json.
It does NOT edit context_engine.py: copy the printed weights into WEIGHTS.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import lsq_linear
from sklearn.ensemble import GradientBoostingRegressor

from src import quantiles

from src.adapters.base import Player
from src.factors import form as role_form
from src.factors import phase8c
from src.factors import matchup
from src.factors.context_engine import (DEFAULT_WEIGHTS, MULTIPLIER_RANGE, WEIGHTS,
                                        ContextEngine, Factor, situational_cap, weighted)
from src.factors.game_data import load_arenas, load_games, load_positions, load_schedule
from src.player_matcher import normalize_name

METRICS_FILE = Path(__file__).resolve().parents[2] / "models" / "context_metrics.json"
QUANTILE_PARAMS = {"n_estimators": 150, "max_depth": 2, "learning_rate": 0.05,
                   "min_samples_leaf": 50, "random_state": 0}
MIN_PRIOR_GAMES = 5
TUNE_SHARE = 0.6
STRENGTHS = (0.1, 0.3, 1.0, 3.0, 10.0)  # how hard to pull weights toward the defaults
NAMES = list(DEFAULT_WEIGHTS)
# Limits on each weight. The floor keeps every basketball driver switched on in its
# expected direction; two months of games is too little to rule one out.
FLOOR_SHARE = 0.25  # of the default weight
UPPER = {"minutes": 1.2, "usage": 1.0, "injuries": 1.5, "opponent": 1.5, "position": 1.5,
         "pace": 1.5, "venue": 1.5}

NOTES = [
    "Fatigue, altitude, travel and blowout values are fixed basketball priors, not tuned: "
    "two months has too few such games to fit them reliably.",
    "The backtest treats who sat out as known before tip-off, so the injury factor looks "
    "somewhat better than live. holdout.calibrated_no_injury_report shows it without that.",
    "Single-game fantasy scoring is very noisy, so even good factors lower the error only a little.",
    "Only games the player appeared in are scored, so late scratches are not tested.",
    "Each weight has a floor of 25% of its default, so no basketball driver is switched off "
    "even where the data (notably usage change) would set it to zero.",
    "The xPTS shooting-luck input is a label only and is not part of this backtest.",
]


def inputs_8c(engine, row, context, out, active, mates, game) -> dict:
    """What the Phase 8C signals need, all known before tip-off."""
    logs = engine.logs(row.name)
    team, other = engine.ratings.get(row.team), engine.ratings.get(row.opp)
    gap = 0.0
    if team and other:
        gap = matchup.shrink(team.net, team.games) - matchup.shrink(other.net, other.games)
    minutes = context.expected_minutes or (0.0 if logs is None else float(logs["minutes"].mean()))
    # The position-aware injury estimate, from the very same code the app runs.
    me, group = context.name.lower(), engine.group(Player(str(row.personId), row.name, row.team))
    reported = {p.name.lower() for p in out}
    listed = reported | {p.name.lower() for p in active}
    engine.signals8c = {**phase8c.ALL_OFF, "redistribution": True}
    shared = engine._injuries(logs, row.team, normalize_name(row.name), group,
                              {m.key for m in mates if m.name in {p.name for p in out}},
                              {m.key for m in mates}, False, minutes)
    engine.infer_absences = True
    shared_guess = engine._injuries(logs, row.team, normalize_name(row.name), group, set(),
                                    set(), True, minutes)
    engine.infer_absences = False
    engine.signals8c = dict(phase8c.ALL_OFF)
    return {"logs": logs, "shared": shared, "shared_guess": shared_guess, "gap": gap,
            "minutes": minutes, "usage": 0.0 if logs is None else role_form.usage(logs)}


# --- Phase 8C variants: each returns a changed copy of one record ---

def _swap(record: dict, name: str, factor: Factor | None) -> dict:
    factors = [f for f in record["factors"] if f.name != name]
    return {**record, "factors": factors + ([factor] if factor else [])}


def with_minutes(record: dict, short_share: float, strength: float) -> dict:
    """Minutes x per-minute rate takes over from the old minutes signal."""
    effect = phase8c.minutes_model(record["logs"], short_share, strength)
    if effect is None:
        return record
    factors = [Factor(f.name, f.effect, f.note, signals={**f.signals, "minutes": 0.0})
               if f.name == "role" and f.signals else f for f in record["factors"]]
    return {**record, "factors": factors + [Factor("minutes_model", effect, "")]}


def with_redistribution(record: dict) -> dict:
    swapped = _swap(record, "injuries", record["shared"])
    return {**swapped, "guess": record["shared_guess"]}


def with_blowout(record: dict, per_point: float) -> dict:
    effect = phase8c.blowout(record["gap"], record["minutes"], record["usage"], per_point)
    return _swap(record, "blowout", Factor("blowout", effect, "") if effect else None)


def collect() -> list[dict]:
    """One record per player-game: what was known before it, and what happened."""
    games, schedule = load_games().data, load_schedule().data
    arenas, positions = load_arenas().data, load_positions().data
    by_id = {row["gameId"]: row for _, row in schedule.iterrows()}
    history: dict[int, list[float]] = {}
    records = []
    for day, today in games.groupby("date"):  # oldest first
        engine = ContextEngine(games, schedule, arenas, date.fromisoformat(day), positions,
                               infer_absences=False, signals8c=phase8c.ALL_OFF)
        played = {key: set(rows["name"]) for key, rows in today.groupby(["gameId", "team"])}
        for row in today.itertuples():
            past = history.get(row.personId, [])
            actual = (row.pts + 1.2 * row.reb + 1.5 * row.ast + 3 * row.stl + 3 * row.blk
                      - row.tov)
            game = by_id.get(row.gameId)
            if len(past) >= MIN_PRIOR_GAMES and game is not None:
                mates = engine.rotation(row.team)
                dressed = played[(row.gameId, row.team)]
                out = [Player(m.key, m.name, row.team) for m in mates if m.name not in dressed]
                active = [Player(m.key, m.name, row.team) for m in mates if m.name in dressed]
                player = Player(str(row.personId), row.name, row.team)
                context = engine.evaluate(player, out, active, game=game)
                # The same injury factor, guessing absences with no injury report.
                engine.infer_absences = True
                guess = engine._injuries(engine.logs(row.name), row.team,
                                         context.name.lower(), engine.group(player), set(), set())
                engine.infer_absences = False
                factors = [f for f in context.factors if f.name != "cap"]
                records.append({"date": day, "baseline": float(np.mean(past)),
                                "actual": float(actual), "factors": factors, "guess": guess,
                                **inputs_8c(engine, row, context, out, active, mates, game)})
            history.setdefault(row.personId, []).append(actual)
    return records


def predict(record: dict, weights: dict, injury_report: bool = True) -> float:
    effects = {}
    for factor in record["factors"]:
        if factor.name == "injuries" and not injury_report:
            factor = record["guess"]
        effects[factor.name] = (weighted(factor.name, factor.signals, weights)
                                if factor.signals else factor.effect)
    total = 1 + sum(effects.values()) + situational_cap(effects)
    return record["baseline"] * max(MULTIPLIER_RANGE[0], min(MULTIPLIER_RANGE[1], total))


def fit(records: list[dict], strength: float) -> dict:
    """Ridge regression that starts from, and is pulled toward, the default weights."""
    matrix = np.zeros((len(records), len(NAMES)))
    target = np.zeros(len(records))
    for i, record in enumerate(records):
        fixed = {}
        for factor in record["factors"]:
            for name, value in factor.signals.items():
                matrix[i, NAMES.index(name)] = record["baseline"] * value
            if not factor.signals:
                fixed[factor.name] = factor.effect
        base = 1 + sum(fixed.values()) + situational_cap(fixed)
        target[i] = record["actual"] - record["baseline"] * base
    pull = np.sqrt(strength * np.mean((matrix ** 2).sum(axis=0)))
    start = np.array([DEFAULT_WEIGHTS[n] for n in NAMES])
    solved = lsq_linear(np.vstack([matrix, pull * np.eye(len(NAMES))]),
                        np.concatenate([target, pull * start]),
                        bounds=(FLOOR_SHARE * start, [UPPER[n] for n in NAMES]))
    return {n: round(float(w), 2) for n, w in zip(NAMES, solved.x)}


def score(records: list[dict], predictions: list[float]) -> dict:
    error = np.array(predictions) - np.array([r["actual"] for r in records])
    return {"mae": round(float(np.abs(error).mean()), 4),
            "rmse": round(float(np.sqrt((error ** 2).mean())), 4)}


def split(records: list[dict], share: float) -> tuple[list, list]:
    """Earlier and later records, never cutting a single night in two."""
    cut = records[int(len(records) * share)]["date"]
    return [r for r in records if r["date"] < cut], [r for r in records if r["date"] >= cut]


def evaluate(records: list[dict]) -> dict:
    tune, test = split(records, TUNE_SHARE)
    # Pick the pull strength using only the tuning games.
    early, late = split(tune, 0.7)
    strength = min(STRENGTHS, key=lambda s: score(
        late, [predict(r, w) for w in [fit(early, s)] for r in late])["mae"])
    tuned = fit(tune, strength)
    holdout = {
        "season_average": score(test, [r["baseline"] for r in test]),
        "default_weights": score(test, [predict(r, DEFAULT_WEIGHTS) for r in test]),
        "calibrated_weights": score(test, [predict(r, tuned) for r in test]),
        "calibrated_no_injury_report": score(test, [predict(r, tuned, False) for r in test]),
    }
    return {
        "scoring": "PTS + 1.2 REB + 1.5 AST + 3 STL + 3 BLK - TOV",
        "player_games": {"tuning": len(tune), "holdout": len(test)},
        "holdout_starts": test[0]["date"],
        "games_through": records[-1]["date"],
        "holdout": holdout,
        "ridge_strength": strength,
        "weights": {"default": DEFAULT_WEIGHTS, "tuned_on_tuning_games": tuned,
                    "shipped_fit_on_all_games": fit(records, strength)},
        "notes": NOTES,
    }


# --- The Phase 8C gate ---

SIGNAL_NAMES = {"minutes_model": "Projected minutes x points per minute",
                "redistribution": "Position-aware teammate injury redistribution",
                "blowout": "Net-rating blowout trim and bench bump"}


def variant(record: dict, enabled: dict) -> dict:
    """One record with the chosen 8C signals switched on."""
    if enabled.get("minutes_model"):
        record = with_minutes(record, **phase8c.PARAMS["minutes_model"])
    if enabled.get("redistribution"):
        record = with_redistribution(record)
    if enabled.get("blowout"):
        record = with_blowout(record, **phase8c.PARAMS["blowout"])
    return record


def gate_score(records: list[dict]) -> tuple[dict, dict]:
    """(holdout and validation errors, weights fitted on the tuning games)."""
    tune, test = split(records, TUNE_SHARE)
    early, late = split(tune, 0.7)
    strength = min(STRENGTHS, key=lambda s: score(
        late, [predict(r, w) for w in [fit(early, s)] for r in late])["mae"])
    checked = fit(early, strength)
    weights = fit(tune, strength)
    result = score(test, [predict(r, weights) for r in test])
    result["validation_mae"] = score(late, [predict(r, checked) for r in late])["mae"]
    return result, weights


def pinball(actual: np.ndarray, guess: np.ndarray, level: float) -> float:
    miss = actual - guess
    return float(np.maximum(level * miss, (level - 1) * miss).mean())


def quantile_table(records: list[dict], weights: dict):
    rows, actual, naive = [], [], []
    for r in records:
        if r["logs"] is None or len(r["logs"]) < quantiles.MIN_GAMES:
            continue
        rows.append(quantiles.features(r["logs"], predict(r, weights) / max(r["baseline"], 1e-9)))
        actual.append(r["actual"])
        naive.append(np.quantile(r["logs"]["production"].to_numpy(float), quantiles.LEVELS))
    return np.array(rows), np.array(actual), np.array(naive)


def train_quantiles(x: np.ndarray, y: np.ndarray) -> dict:
    return {level: GradientBoostingRegressor(loss="quantile", alpha=level,
                                             **QUANTILE_PARAMS).fit(x, y)
            for level in quantiles.LEVELS}


def quantile_report(records: list[dict], weights: dict) -> dict:
    tune, test = split(records, TUNE_SHARE)
    x, y, _ = quantile_table(tune, weights)
    held_x, held_y, naive = quantile_table(test, weights)
    guess = quantiles.predict(train_quantiles(x, y), held_x)
    out = {"player_games": {"training": len(y), "holdout": len(held_y)}, "levels": {}}
    for i, (level, label) in enumerate(zip(quantiles.LEVELS, ("floor", "median", "ceiling"))):
        out["levels"][label] = {
            "percentile": int(level * 100),
            "pinball": round(pinball(held_y, guess[:, i], level), 4),
            "pinball_player_history": round(pinball(held_y, naive[:, i], level), 4),
            "share_at_or_below": round(float((held_y <= guess[:, i]).mean()), 3)}
    out["passed"] = all(v["pinball"] <= v["pinball_player_history"]
                        for v in out["levels"].values())
    return out


def evaluate_8c(records: list[dict]) -> tuple[dict, list[dict]]:
    """(the gate report, records with the passing signals switched on)."""
    phase4 = [{**r, "factors": [f for f in r["factors"] if f.name != "return"]}
              for r in records]
    before, _ = gate_score(phase4)
    current, _ = gate_score(records)  # includes the 8B first-game-back trim
    steps = [{"name": "First-game-back dampener (8B)", **current, "enabled": True,
              "why": "Required by 8B; also lowers the error."}]
    passed = {}
    for key, label in SIGNAL_NAMES.items():
        result, _ = gate_score([variant(r, {key: True}) for r in records])
        ok = result["mae"] <= current["mae"] \
            and result["validation_mae"] <= current["validation_mae"]
        passed[key] = ok
        why = "Lowers the error on validation and held-out games." if ok else \
            "Left off: it made the error worse on validation or held-out games."
        steps.append({"name": label, "key": key, **result, "enabled": ok, "why": why})
    shipped = [variant(r, passed) for r in records]
    after, weights = gate_score(shipped)
    report = {"before": before, "after": after, "steps": steps, "passed": passed,
              "quantiles": quantile_report(shipped, weights)}
    return report, shipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest and gate the projection factors.")
    parser.add_argument("--through", help="only use games up to this date (YYYY-MM-DD)")
    args = parser.parse_args()
    everything = collect()
    records = [r for r in everything if not args.through or r["date"] <= args.through]
    if len(records) < 500:
        raise SystemExit("Not enough games. Run `python -m src.sync_daily` first.")
    gate, shipped = evaluate_8c(records)
    report = evaluate(shipped)
    report["phase_8c"] = gate
    if len(everything) > len(records):  # does it still hold with the newest games?
        newer, _ = evaluate_8c(everything)
        gate["latest_data_check"] = {"games_through": everything[-1]["date"],
                                     "before_mae": newer["before"]["mae"],
                                     "after_mae": newer["after"]["mae"]}
    try:  # keep the one-off score of the engine this replaced
        old = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        if "previous_engine" in old:
            report["previous_engine"] = old["previous_engine"]
    except (OSError, ValueError):
        pass
    METRICS_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if gate["quantiles"]["passed"]:  # the app's copy learns from every game
        x, y, _ = quantile_table(shipped, report["weights"]["shipped_fit_on_all_games"])
        joblib.dump({"features": quantiles.FEATURES, "models": train_quantiles(x, y)},
                    quantiles.MODEL_FILE)
    else:
        quantiles.MODEL_FILE.unlink(missing_ok=True)
    print(json.dumps(report, indent=2))
    if gate["passed"] != phase8c.ENABLED:
        print(f"\nUpdate ENABLED in src/factors/phase8c.py to {gate['passed']}")
    if report["weights"]["shipped_fit_on_all_games"] != WEIGHTS:
        print("\nUpdate WEIGHTS in src/factors/context_engine.py to the shipped values.")


if __name__ == "__main__":
    main()
