"""The "Model & Accuracy" tab. Every number is read from the saved files."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src import tracker
from src.ui.common import md

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def _read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def shot_model_section(models_dir: Path) -> None:
    st.subheader("Shot quality model")
    data = _read(models_dir / "metrics.json")
    try:
        test = data["test"]
        model = test["model"]
        simple = test["baseline_2pt_vs_3pt"]
        average = test["baseline_league_average"]
        row = st.container(horizontal=True)
        columns = [row, row]
        columns[0].metric("Our log loss", f"{model['log_loss']:.3f}")
        columns[1].metric("2pt-vs-3pt guess", f"{simple['log_loss']:.3f}")
        st.table([{"Method": name, "Log loss": f"{row['log_loss']:.3f}",
                   "Brier score": f"{row['brier']:.3f}"}
                  for name, row in (("Our model", model), ("2pt vs. 3pt average", simple),
                                    ("One league average", average))])
        st.caption(md(
            f"Lower is better. Tested on {data['test_shots']:,} shots: {data['test_games']}. "
            f"Average predicted FG {data['test_average_predicted_fg']:.1%} vs. actual "
            f"{data['test_actual_fg']:.1%}."))
        st.markdown(md(
            f"Caveats: it sees shot location and type, not defenders, so it is a modest edge "
            f"over a simple guess. The model the app uses was then retrained on all "
            f"{data['saved_model_shots']:,} shots, so these scores describe the tested version."))
    except (TypeError, KeyError, ValueError):
        st.warning("Shot model results aren't available. Run: python -m src.train")


def context_section(models_dir: Path) -> None:
    st.subheader("Game projections (walk-forward test)")
    data = _read(models_dir / "context_metrics.json")
    try:
        holdout = data["holdout"]
        row = st.container(horizontal=True)
        columns = [row, row]
        columns[0].metric("Our error (MAE)", f"{holdout['calibrated_weights']['mae']:.3f}")
        columns[1].metric("Season average only", f"{holdout['season_average']['mae']:.3f}")
        names = {"season_average": "Season average only",
                 "default_weights": "Factors, starting weights",
                 "calibrated_weights": "Factors, tuned weights",
                 "calibrated_no_injury_report": "Tuned, without injury report"}
        st.table([{"Method": label, "MAE": f"{holdout[key]['mae']:.3f}",
                   "RMSE": f"{holdout[key]['rmse']:.3f}"}
                  for key, label in names.items() if key in holdout])
        st.caption(md(
            f"Average miss in fantasy points per player per game ({data['scoring']}). Lower is "
            f"better. {data['player_games']['holdout']:,} player-games from "
            f"{data['holdout_starts']} to {data['games_through']}."))
        notes = list(data.get("notes", [])) + [
            "The weights the app uses were refit on all games, including the test games, "
            "so live results may differ from the table."]
        st.markdown("**Caveats**\n" + "\n".join(f"- {md(n)}" for n in notes))
    except (TypeError, KeyError, ValueError):
        st.warning("Projection test results aren't available. Run: "
                   "python -m src.factors.backtest_factors")


def upgrades_section(models_dir: Path) -> None:
    """Phase 8C: before and after, and which new signals passed the test."""
    data = _read(models_dir / "context_metrics.json")
    try:
        gate = data["phase_8c"]
        before, after = gate["before"], gate["after"]
        st.subheader("Latest upgrades: before and after")
        row = st.container(horizontal=True)
        columns = [row, row]
        columns[0].metric("Error before (MAE)", f"{before['mae']:.3f}")
        columns[1].metric("Error now (MAE)", f"{after['mae']:.3f}",
                          f"{after['mae'] - before['mae']:+.3f}", delta_color="inverse")
        st.table([{"Signal": step["name"], "MAE alone": f"{step['mae']:.3f}",
                   "In use": "Yes" if step["enabled"] else "No", "Why": step["why"]}
                  for step in gate["steps"]])
        levels = gate["quantiles"]["levels"]
        st.markdown("**Floor / median / ceiling** (how often a real game landed at or below)")
        st.table([{"Level": name.title(), "Target": f"{v['percentile']}%",
                   "Actual": f"{v['share_at_or_below']:.0%}",
                   "Pinball loss": f"{v['pinball']:.3f}",
                   "Player's own history": f"{v['pinball_player_history']:.3f}"}
                  for name, v in levels.items()])
        note = ("Each signal is tested one at a time on top of the previous model; "
                "lower is better.")
        newer = gate.get("latest_data_check")
        if newer:
            note += (f" With games through {newer['games_through']}: "
                     f"{newer['before_mae']:.3f} before, {newer['after_mae']:.3f} after.")
        st.caption(md(note))
    except (TypeError, KeyError, ValueError):
        st.info("No upgrade results yet. Run: python -m src.factors.backtest_factors")


def tracker_section(games, log_path: Path) -> None:
    st.subheader("Live call tracker")
    saved = tracker.read_log(log_path)
    if not saved.ok:
        st.warning(md(saved.message))
        return
    if saved.data.empty:
        st.info("No calls logged yet. Calls are recorded when the owner connects a real "
                "league. Demo calls are never counted.")
    else:
        graded = tracker.grade(saved.data, games)
        st.table([{"Call": r["kind"], "Hits": r["hits"], "Misses": r["misses"],
                   "Pending": r["pending"],
                   "Hit rate": "-" if r["hit_rate"] is None else f"{r['hit_rate']:.0%}"}
                  for r in tracker.record(graded)])
        view = graded.sort_values("call_date", ascending=False)
        view = view.assign(kind=view["kind"].map(tracker.KINDS).fillna(view["kind"]))
        st.dataframe(view[["call_date", "kind", "player", "status", "detail"]],
                     hide_index=True, width="stretch",
                     column_config={"call_date": "Called", "kind": "Call", "player": "Player",
                                    "status": "Result", "detail": "Detail"})
    with st.expander("How calls are graded"):
        st.markdown("\n".join(f"- {md(rule)}" for rule in tracker.RULES))


def accuracy_tab(games, models_dir: Path = MODELS_DIR,
                 log_path: Path = tracker.LOG_FILE) -> None:
    shot_model_section(models_dir)
    context_section(models_dir)
    upgrades_section(models_dir)
    tracker_section(games, log_path)
