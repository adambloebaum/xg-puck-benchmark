from __future__ import annotations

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


def _base_rink_axes(ax: plt.Axes) -> plt.Axes:
    ax.set_facecolor("#f6fbff")
    ax.set_xlim(0, 89)
    ax.set_ylim(-42.5, 42.5)
    ax.axvline(25, color="#c6302c", lw=1.0, alpha=0.7)
    ax.axvline(0, color="#0f5ea8", lw=1.0, alpha=0.4)
    ax.axvline(89, color="#c6302c", lw=2.0, alpha=0.8)
    ax.add_patch(plt.Rectangle((86, -3), 3, 6, fill=False, ec="#d9483b", lw=2))
    for y in (-22, 22):
        circle = plt.Circle((69, y), 7.5, fill=False, ec="#d9483b", lw=1.2, alpha=0.7)
        ax.add_patch(circle)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Offensive-zone rink", fontsize=14, fontweight="bold")
    return ax


def _surface_grid(step: float) -> pd.DataFrame:
    xs = np.arange(0, 89 + step, step)
    ys = np.arange(-42.5, 42.5 + step, step)
    grid = pd.DataFrame([(x, y) for x in xs for y in ys], columns=["x", "y"])
    grid["distance"] = np.sqrt((89 - grid["x"]) ** 2 + grid["y"].pow(2))
    grid["angle"] = np.degrees(np.arctan2(grid["y"].abs(), 89 - grid["x"]).replace([np.inf, -np.inf], 0))
    # Game context defaults (neutral/average scenario)
    grid["period"] = 2
    grid["score_diff"] = 0
    grid["is_home"] = 1
    # Shot context
    grid["is_rebound"] = 0
    grid["is_rush"] = 0
    grid["off_wing"] = 0
    # Rebound quality
    grid["shot_angle_plus_rebound"] = 0.0
    grid["shot_angle_rebound_royal_road"] = 0
    grid["shot_angle_rebound_speed"] = 0.0
    # Pre-shot event (use median-ish defaults)
    grid["distance_from_last_event"] = 20.0
    grid["time_since_last_event"] = 5.0
    grid["speed_from_last_event"] = 5.0
    grid["last_event_x"] = 40.0
    grid["last_event_y"] = 0.0
    grid["last_event_shot_angle"] = 0.0
    grid["last_event_shot_distance"] = 0.0
    # Fatigue (median-ish)
    grid["shooter_time_on_ice"] = 30
    grid["time_since_faceoff"] = 20
    grid["shooter_time_on_ice_since_faceoff"] = 20
    grid["time_since_change"] = 0
    grid["average_rest_difference"] = 0.0
    # Personnel (5v5 default)
    grid["off_skaters"] = 5
    grid["def_skaters"] = 5
    grid["shooting_team_forwards"] = 3
    grid["defending_team_forwards"] = 3
    grid["shooting_team_avg_toi"] = 25.0
    grid["defending_team_avg_toi"] = 25.0
    # Categoricals
    grid["shot_type"] = "WRIST"
    grid["strength_state"] = "EV"
    grid["team"] = "TOR"
    grid["opponent"] = "MTL"
    grid["last_event_category"] = "Unknown"
    grid["last_event_team"] = "Unknown"
    grid["player_position"] = "F"
    grid["shooter_left_right"] = "L"
    return grid[ALL_FEATURES]


def build_surface_frame(config: ProjectConfig) -> pd.DataFrame:
    _, estimator = load_winner_estimator(config)
    grid = _surface_grid(config.modeling.surface_grid_step)
    grid["predicted_xg"] = estimator.predict_proba(grid)[:, 1]
    return grid


def render_report_figures(config: ProjectConfig, scored: pd.DataFrame) -> None:
    figures_dir = config.paths.figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_parquet(config.paths.artifacts_dir / "benchmark_metrics.parquet")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(metrics, x="model", y="test_log_loss", hue="winner", palette=["#90b8d8", "#0f5ea8"], ax=ax)
    ax.set_title("Model Comparison by Test Log-Loss")
    ax.set_ylabel("Test log-loss")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=200)
    plt.close(fig)

    calibration = calibration_table(scored)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#5a5a5a")
    ax.plot(calibration["prob_pred"], calibration["prob_true"], color="#0f5ea8", lw=3)
    ax.set_title("Calibration Curve")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed goal rate")
    fig.tight_layout()
    fig.savefig(figures_dir / "calibration_curve.png", dpi=200)
    plt.close(fig)

    surface = build_surface_frame(config)
    pivot = surface.pivot_table(index="y", columns="x", values="predicted_xg")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(pivot.sort_index(ascending=False), cmap="mako", ax=ax, cbar_kws={"label": "Predicted xG"})
    ax.set_title("Winning Model Spatial Surface")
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

    shap_values = shap_summary(config, scored)
    if not shap_values.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        top = shap_values.head(15).sort_values("importance")
        ax.barh(top["feature"], top["importance"], color="#0f5ea8")
        ax.set_title("Tree Model SHAP Importance")
        ax.set_xlabel("Mean absolute SHAP value")
        fig.tight_layout()
        fig.savefig(figures_dir / "shap_summary.png", dpi=200)
        plt.close(fig)

    skaters, goalies = aggregate_player_metrics(scored)
    for name, frame, x_col in [
        ("skater_stability.png", skaters[skaters["shots"] >= 100], "shooting_talent_per_100"),
        ("goalie_stability.png", goalies[goalies["shots_faced"] >= 500], "gsax_per_100"),
    ]:
        paired = frame.sort_values(["season_start", frame.columns[1]])
        paired["next_value"] = paired.groupby(frame.columns[1])[x_col].shift(-1)
        paired = paired.dropna(subset=["next_value"])
        fig, ax = plt.subplots(figsize=(6, 6))
        sns.regplot(paired, x=x_col, y="next_value", scatter_kws={"alpha": 0.5, "s": 20}, line_kws={"color": "#c6302c"}, ax=ax)
        ax.set_title(name.replace("_", " ").replace(".png", "").title())
        fig.tight_layout()
        fig.savefig(figures_dir / name, dpi=200)
        plt.close(fig)


def save_app_payload(config: ProjectConfig, scored: pd.DataFrame) -> None:
    app_dir = config.paths.artifacts_dir / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(app_dir / "shots.parquet", index=False)
    build_surface_frame(config).to_parquet(app_dir / "surfaces.parquet", index=False)
    skaters, goalies = aggregate_player_metrics(scored)
    skaters.to_parquet(app_dir / "skaters.parquet", index=False)
    goalies.to_parquet(app_dir / "goalies.parquet", index=False)
    pd.read_parquet(config.paths.artifacts_dir / "benchmark_metrics.parquet").to_json(app_dir / "metrics.json", orient="records", indent=2)
