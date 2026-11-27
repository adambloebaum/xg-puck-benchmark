from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from xg_benchmark.config import ProjectConfig
from xg_benchmark.modeling import (
    ALL_FEATURES,
    aggregate_player_metrics,
    calibration_table,
    load_winner_estimator,
    shap_summary,
)


sns.set_theme(style="whitegrid")

SURFACE_SHOT_TYPES = ["WRIST", "SNAP", "SLAP", "TIP", "BACK", "DEFL", "WRAP"]


def _base_rink_axes(ax: plt.Axes) -> plt.Axes:
    ax.set_facecolor("#f6fbff")
    ax.set_xlim(0, 100)
    ax.set_ylim(-42.5, 42.5)
    ax.axvline(25, color="#0f5ea8", lw=1.4, alpha=0.7)
    ax.axvline(0, color="#c6302c", lw=1.0, alpha=0.4)
    ax.axvline(89, color="#c6302c", lw=2.0, alpha=0.8)
    ax.add_patch(plt.Rectangle((89, -3), 2.5, 6, fill=False, ec="#d9483b", lw=2))
    for y in (-22, 22):
        circle = plt.Circle((69, y), 15.0, fill=False, ec="#d9483b", lw=1.0, alpha=0.5)
        ax.add_patch(circle)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Offensive-zone rink", fontsize=14, fontweight="bold")
    return ax


def _surface_grid_for_shot_type(step: float, shot_type: str, medians: dict[str, float]) -> pd.DataFrame:
    xs = np.arange(0.0, 96.0 + step, step)
    ys = np.arange(-42.5, 42.5 + step, step)
    grid = pd.DataFrame([(x, y) for x in xs for y in ys], columns=["x", "y"])
    grid["distance"] = np.sqrt((89.0 - grid["x"]) ** 2 + grid["y"].pow(2))
    grid["angle"] = np.degrees(np.arctan2(grid["y"].abs(), 89.0 - grid["x"]))
    grid["is_behind_net"] = (grid["x"] > 89.0).astype(int)

    # Neutral / typical 5v5 non-rebound context
    grid["period"] = 2
    grid["game_seconds"] = medians.get("game_seconds", 1800.0)
    grid["period_seconds_remaining"] = medians.get("period_seconds_remaining", 600.0)
    grid["score_diff"] = 0.0
    grid["is_home"] = 1
    grid["is_rebound"] = 0
    grid["is_rush"] = 0
    grid["off_wing"] = 0
    grid["shot_angle_plus_rebound"] = 0.0
    grid["shot_angle_rebound_royal_road"] = 0.0
    grid["shot_angle_rebound_speed"] = 0.0

    # Spatially neutral previous-event baseline (avoids artificial ring around a fixed last_event_x)
    grid["distance_from_last_event"] = medians.get("distance_from_last_event", 45.0)
    grid["time_since_last_event"] = medians.get("time_since_last_event", 10.0)
    grid["speed_from_last_event"] = medians.get("speed_from_last_event", 5.0)
    grid["last_event_same_team"] = 1
    grid["last_event_x"] = (grid["x"] - 10.0).clip(lower=0.0)
    grid["last_event_y"] = grid["y"] * 0.5
    grid["dx_from_last_event"] = grid["x"] - grid["last_event_x"]
    grid["dy_from_last_event"] = (grid["y"] - grid["last_event_y"]).abs()
    grid["cross_ice_last_event"] = 0
    grid["last_event_shot_angle"] = 0.0
    grid["last_event_shot_distance"] = 0.0

    # Fatigue & personnel (typical 5v5)
    grid["shooter_time_on_ice"] = medians.get("shooter_time_on_ice", 28.0)
    grid["time_since_faceoff"] = medians.get("time_since_faceoff", 22.0)
    grid["shooter_time_on_ice_since_faceoff"] = medians.get("shooter_time_on_ice_since_faceoff", 18.0)
    grid["time_since_change"] = 0.0
    grid["average_rest_difference"] = 0.0
    grid["off_skaters"] = 5
    grid["def_skaters"] = 5
    grid["shooting_team_forwards"] = 3
    grid["defending_team_forwards"] = 3
    grid["shooting_team_avg_toi"] = medians.get("shooting_team_avg_toi", 28.0)
    grid["defending_team_avg_toi"] = medians.get("defending_team_avg_toi", 30.0)
    grid["shooting_team_max_toi"] = medians.get("shooting_team_max_toi", 42.0)
    grid["defending_team_max_toi"] = medians.get("defending_team_max_toi", 46.0)
    grid["defending_team_min_toi"] = medians.get("defending_team_min_toi", 16.0)
    grid["defending_team_def_avg_toi"] = medians.get("defending_team_def_avg_toi", 31.0)
    grid["shooting_team_fwd_avg_toi"] = medians.get("shooting_team_fwd_avg_toi", 28.0)

    # Categoricals
    grid["shot_type"] = shot_type
    grid["strength_state"] = "EV"
    grid["last_event_category"] = "FAC"
    grid["player_position"] = "C"
    grid["shooter_left_right"] = "L"
    return grid[ALL_FEATURES]


def build_surface_frame(config: ProjectConfig, scored: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build per-shot-type and weighted 'All' spatial danger surfaces."""
    _, estimator = load_winner_estimator(config)
    medians: dict[str, float] = {}
    weights: dict[str, float] = {st: 1.0 / len(SURFACE_SHOT_TYPES) for st in SURFACE_SHOT_TYPES}

    if scored is not None and not scored.empty:
        for col in [
            "game_seconds",
            "period_seconds_remaining",
            "distance_from_last_event",
            "time_since_last_event",
            "speed_from_last_event",
            "shooter_time_on_ice",
            "time_since_faceoff",
            "shooter_time_on_ice_since_faceoff",
            "shooting_team_avg_toi",
            "defending_team_avg_toi",
            "shooting_team_max_toi",
            "defending_team_max_toi",
            "defending_team_min_toi",
            "defending_team_def_avg_toi",
            "shooting_team_fwd_avg_toi",
        ]:
            if col in scored.columns:
                medians[col] = float(scored[col].median())
        counts = scored["shot_type"].value_counts()
        total = float(sum(counts.get(st, 0) for st in SURFACE_SHOT_TYPES))
        if total > 0:
            weights = {st: float(counts.get(st, 0)) / total for st in SURFACE_SHOT_TYPES}

    per_type_frames: list[pd.DataFrame] = []
    all_xg: np.ndarray | None = None
    base_coords: pd.DataFrame | None = None

    for st in SURFACE_SHOT_TYPES:
        grid = _surface_grid_for_shot_type(config.modeling.surface_grid_step, st, medians)
        preds = estimator.predict_proba(grid)[:, 1]
        slim = pd.DataFrame({"shot_type": st, "x": grid["x"].to_numpy(), "y": grid["y"].to_numpy(), "predicted_xg": preds})
        per_type_frames.append(slim)
        if base_coords is None:
            base_coords = slim[["x", "y"]].copy()
            all_xg = np.zeros(len(slim), dtype=np.float64)
        all_xg += weights[st] * preds

    assert base_coords is not None and all_xg is not None
    all_frame = base_coords.copy()
    all_frame.insert(0, "shot_type", "ALL")
    all_frame["predicted_xg"] = all_xg
    return pd.concat([all_frame, *per_type_frames], ignore_index=True)


def _stability_series(frame: pd.DataFrame, id_col: str, name_col: str, metric_col: str, min_vol_col: str, min_vol: int) -> dict[str, object]:
    sub = frame[frame[min_vol_col] >= min_vol].sort_values([id_col, "season_start"]).copy()
    sub["next_season"] = sub.groupby(id_col)["season_start"].shift(-1)
    sub["next_value"] = sub.groupby(id_col)[metric_col].shift(-1)
    # Require consecutive seasons (season + 1)
    paired = sub[sub["next_season"] == sub["season_start"] + 1].dropna(subset=["next_value"])
    corr = float(paired[metric_col].corr(paired["next_value"])) if len(paired) >= 3 else 0.0
    points = [
        {
            "name": str(row[name_col]),
            "season": int(row["season_start"]),
            "x": round(float(row[metric_col]), 3),
            "y": round(float(row["next_value"]), 3),
        }
        for _, row in paired.iterrows()
    ]
    return {"r": round(corr, 4), "n_pairs": len(points), "min_volume": min_vol, "points": points}


def build_diagnostics_payload(config: ProjectConfig, scored: pd.DataFrame) -> dict[str, object]:
    """Compute held-out calibration, SHAP importance, and YoY player stability for the app."""
    test_slice = scored[scored["season_start"] == config.splits.test]
    eval_slice = test_slice if not test_slice.empty else scored

    cal_model = calibration_table(eval_slice, bins=12, pred_col="predicted_xg")
    cal_payload: dict[str, object] = {
        "season": int(config.splits.test) if not test_slice.empty else "all",
        "n_shots": int(len(eval_slice)),
        "model": cal_model.round(5).to_dict("records"),
    }
    if "benchmark_xg" in eval_slice.columns and eval_slice["benchmark_xg"].notna().any():
        cal_mp = calibration_table(eval_slice, bins=12, pred_col="benchmark_xg")
        cal_payload["moneypuck"] = cal_mp.round(5).to_dict("records")

    shap_df = shap_summary(config, eval_slice)
    shap_records = (
        shap_df.head(15).assign(importance=lambda d: d["importance"].round(5)).to_dict("records")
        if not shap_df.empty
        else []
    )

    skaters, goalies = aggregate_player_metrics(scored)
    skater_id_col = "player_id" if "player_id" in skaters.columns else "player_name"
    goalie_id_col = "goalie_id" if "goalie_id" in goalies.columns else "goalie_name"

    return {
        "calibration": cal_payload,
        "shap": shap_records,
        "stability": {
            "skaters": _stability_series(skaters, skater_id_col, "player_name", "shooting_talent_per_100", "shots", 100),
            "goalies": _stability_series(goalies, goalie_id_col, "goalie_name", "gsax_per_100", "shots_faced", 500),
        },
    }


def render_report_figures(config: ProjectConfig, scored: pd.DataFrame) -> None:
    figures_dir = config.paths.figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_parquet(config.paths.artifacts_dir / "benchmark_metrics.parquet")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(metrics, x="model", y="test_log_loss", hue="winner", palette=["#90b8d8", "#0f5ea8"], ax=ax)
    ax.set_title("Model Comparison by Test Log-Loss (2024–25)")
    ax.set_ylabel("Test log-loss")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=200)
    plt.close(fig)

    test_slice = scored[scored["season_start"] == config.splits.test]
    eval_slice = test_slice if not test_slice.empty else scored
    cal_model = calibration_table(eval_slice, bins=12, pred_col="predicted_xg")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 0.35], [0, 0.35], linestyle="--", color="#5a5a5a", label="Perfect")
    ax.plot(cal_model["prob_pred"], cal_model["prob_true"], color="#0f5ea8", lw=2.5, marker="o", label="Winning model")
    if "benchmark_xg" in eval_slice.columns and eval_slice["benchmark_xg"].notna().any():
        cal_mp = calibration_table(eval_slice, bins=12, pred_col="benchmark_xg")
        ax.plot(cal_mp["prob_pred"], cal_mp["prob_true"], color="#d97706", lw=2.0, marker="s", alpha=0.85, label="MoneyPuck")
    ax.set_title("Held-Out Calibration Curve (2024–25)")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed goal rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "calibration_curve.png", dpi=200)
    plt.close(fig)

    surface = build_surface_frame(config, scored)
    all_surf = surface[surface["shot_type"] == "ALL"]
    pivot = all_surf.pivot_table(index="y", columns="x", values="predicted_xg")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(pivot.sort_index(ascending=False), cmap="mako", ax=ax, cbar_kws={"label": "Predicted xG"})
    ax.set_title("Winning Model Spatial Surface (All Shot Types)")
    ax.set_xlabel("X coordinate")
    ax.set_ylabel("Y coordinate")
    fig.tight_layout()
    fig.savefig(figures_dir / "spatial_surface_heatmap.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    _base_rink_axes(ax)
    sample = scored.sample(min(3000, len(scored)), random_state=config.modeling.random_seed)
    scatter = ax.scatter(sample["x"], sample["y"], c=sample["predicted_xg"], cmap="icefire", s=12, alpha=0.5)
    fig.colorbar(scatter, ax=ax, label="Predicted xG")
    fig.tight_layout()
    fig.savefig(figures_dir / "shot_origin_map.png", dpi=200)
    plt.close(fig)

    shap_values = shap_summary(config, eval_slice)
    if not shap_values.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        top = shap_values.head(15).sort_values("importance")
        ax.barh(top["feature"], top["importance"], color="#0f5ea8")
        ax.set_title("Tree Model SHAP Feature Importance (Grouped)")
        ax.set_xlabel("Mean absolute SHAP value")
        fig.tight_layout()
        fig.savefig(figures_dir / "shap_summary.png", dpi=200)
        plt.close(fig)

    skaters, goalies = aggregate_player_metrics(scored)
    skater_id_col = "player_id" if "player_id" in skaters.columns else "player_name"
    goalie_id_col = "goalie_id" if "goalie_id" in goalies.columns else "goalie_name"
    for name, frame, id_col, x_col, min_vol_col, min_vol in [
        ("skater_stability.png", skaters, skater_id_col, "shooting_talent_per_100", "shots", 100),
        ("goalie_stability.png", goalies, goalie_id_col, "gsax_per_100", "shots_faced", 500),
    ]:
        sub = frame[frame[min_vol_col] >= min_vol].sort_values([id_col, "season_start"]).copy()
        sub["next_season"] = sub.groupby(id_col)["season_start"].shift(-1)
        sub["next_value"] = sub.groupby(id_col)[x_col].shift(-1)
        paired = sub[sub["next_season"] == sub["season_start"] + 1].dropna(subset=["next_value"])
        if paired.empty:
            continue
        r = paired[x_col].corr(paired["next_value"])
        fig, ax = plt.subplots(figsize=(6, 6))
        sns.regplot(paired, x=x_col, y="next_value", scatter_kws={"alpha": 0.45, "s": 20}, line_kws={"color": "#c6302c"}, ax=ax)
        ax.set_title(f"{name.replace('_', ' ').replace('.png', '').title()} (r = {r:.2f}, n = {len(paired)})")
        ax.set_xlabel("Season t")
        ax.set_ylabel("Season t + 1")
        fig.tight_layout()
        fig.savefig(figures_dir / name, dpi=200)
        plt.close(fig)


def save_app_payload(config: ProjectConfig, scored: pd.DataFrame) -> None:
    app_dir = config.paths.artifacts_dir / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(app_dir / "shots.parquet", index=False)
    build_surface_frame(config, scored).to_parquet(app_dir / "surfaces.parquet", index=False)
    skaters, goalies = aggregate_player_metrics(scored)
    skaters.to_parquet(app_dir / "skaters.parquet", index=False)
    goalies.to_parquet(app_dir / "goalies.parquet", index=False)
    pd.read_parquet(config.paths.artifacts_dir / "benchmark_metrics.parquet").to_json(app_dir / "metrics.json", orient="records", indent=2)
    diagnostics = build_diagnostics_payload(config, scored)
    (app_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
