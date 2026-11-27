from pathlib import Path
import json

import pandas as pd

from xg_benchmark.app import build_dash_app
from xg_benchmark.config import load_config
from xg_benchmark.modeling import ModelArtifact, aggregate_player_metrics, save_model_artifacts, split_by_season


def _make_config(tmp_path: Path):
    config_path = tmp_path / "configs" / "default.toml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        """
[project]
name = "test"
catalog_url = "https://example.com"

[paths]
raw_dir = "data/raw"
processed_dir = "data/processed"
artifacts_dir = "artifacts"
figures_dir = "figures"

[data]
season_starts = [2018, 2019, 2020]
include_current_season_for_app = false
regular_season_values = ["r"]
empty_net_false_values = ["0"]

[splits]
train_start = 2018
train_end = 2018
validation = 2019
test = 2020

[modeling]
random_seed = 1
surface_grid_step = 2.0

[app]
host = "127.0.0.1"
port = 8050
debug = false
"""
    )
    return load_config(config_path)


def test_split_by_season_and_aggregations(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    frame = pd.DataFrame(
        [
            {"season_start": 2018, "player_id": "1", "player_name": "A", "team": "TOR", "opponent": "MTL", "goalie_id": "10", "goalie_name": "G1", "is_goal": 1, "predicted_xg": 0.2},
            {"season_start": 2019, "player_id": "1", "player_name": "A", "team": "TOR", "opponent": "BOS", "goalie_id": "10", "goalie_name": "G1", "is_goal": 0, "predicted_xg": 0.1},
            {"season_start": 2020, "player_id": "2", "player_name": "B", "team": "EDM", "opponent": "CGY", "goalie_id": "20", "goalie_name": "G2", "is_goal": 1, "predicted_xg": 0.4},
            {"season_start": 2020, "player_id": "2", "player_name": "B", "team": "EDM", "opponent": "CGY", "goalie_id": "-1", "goalie_name": "Unknown", "is_goal": 0, "predicted_xg": 0.05},
        ]
    )
    splits = split_by_season(frame, config)
    assert len(splits.train) == 1
    assert len(splits.validation) == 1
    assert len(splits.test) == 2

    skaters, goalies = aggregate_player_metrics(frame)
    assert {"shooting_talent", "shooting_talent_per_100", "team"} <= set(skaters.columns)
    assert {"gsax", "gsax_per_100", "team"} <= set(goalies.columns)
    # Unknown goalie should be excluded; goalie team comes from opponent column
    assert "Unknown" not in set(goalies["goalie_name"])
    assert goalies.loc[goalies["goalie_name"] == "G2", "team"].iloc[0] == "CGY"


def test_save_model_artifacts_merge_preserves_existing_models(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    base_artifacts = {
        "logistic_regression": ModelArtifact(
            name="logistic_regression",
            estimator={"dummy": "lr"},
            validation_metrics={"log_loss": 0.221, "roc_auc": 0.745, "brier_score": 0.060},
            test_metrics={"log_loss": 0.220, "roc_auc": 0.746, "brier_score": 0.059},
        ),
        "xgboost": ModelArtifact(
            name="xgboost",
            estimator={"dummy": "xgb_base"},
            validation_metrics={"log_loss": 0.218, "roc_auc": 0.758, "brier_score": 0.058},
            test_metrics={"log_loss": 0.215, "roc_auc": 0.763, "brier_score": 0.057},
        ),
        "moneypuck_benchmark": ModelArtifact(
            name="moneypuck_benchmark",
            estimator=None,
            validation_metrics={"log_loss": 0.211, "roc_auc": 0.782, "brier_score": 0.056},
            test_metrics={"log_loss": 0.2146, "roc_auc": 0.767, "brier_score": 0.0574},
        ),
    }
    winner1 = save_model_artifacts(config, base_artifacts, "xgboost", merge=False)
    assert winner1 == "xgboost"

    tuned_artifacts = {
        "xgboost": ModelArtifact(
            name="xgboost",
            estimator={"dummy": "xgb_tuned"},
            validation_metrics={"log_loss": 0.216, "roc_auc": 0.762, "brier_score": 0.058},
            test_metrics={"log_loss": 0.213, "roc_auc": 0.766, "brier_score": 0.057},
        ),
        "gbdt_ensemble": ModelArtifact(
            name="gbdt_ensemble",
            estimator={"dummy": "blend"},
            validation_metrics={"log_loss": 0.215, "roc_auc": 0.764, "brier_score": 0.057},
            test_metrics={"log_loss": 0.212, "roc_auc": 0.768, "brier_score": 0.056},
        ),
    }
    winner2 = save_model_artifacts(config, tuned_artifacts, "gbdt_ensemble", merge=True)
    assert winner2 == "gbdt_ensemble"

    saved = pd.read_parquet(config.paths.artifacts_dir / "benchmark_metrics.parquet")
    assert set(saved["model"]) == {"logistic_regression", "xgboost", "gbdt_ensemble", "moneypuck_benchmark"}
    assert saved.loc[saved["winner"], "model"].iloc[0] == "gbdt_ensemble"


def test_dash_app_routes_and_filtering(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    app_dir = config.paths.artifacts_dir / "app"
    app_dir.mkdir(parents=True, exist_ok=True)

    shots = pd.DataFrame(
        [
            {"season_start": 2020, "x": 75.0, "y": 5.0, "predicted_xg": 0.18, "player_name": "Connor McDavid", "goalie_name": "Juuse Saros", "shot_type": "WRIST", "strength_state": "EV", "is_goal": 1, "team": "EDM", "opponent": "NSH"},
            {"season_start": 2020, "x": 45.0, "y": -15.0, "predicted_xg": 0.04, "player_name": "Auston Matthews", "goalie_name": "Jeremy Swayman", "shot_type": "SLAP", "strength_state": "PP", "is_goal": 0, "team": "TOR", "opponent": "BOS"},
        ]
    )
    surfaces = pd.DataFrame(
        [
            {"shot_type": "ALL", "x": 50.0, "y": -10.0, "predicted_xg": 0.05},
            {"shot_type": "ALL", "x": 75.0, "y": 10.0, "predicted_xg": 0.20},
            {"shot_type": "WRIST", "x": 50.0, "y": -10.0, "predicted_xg": 0.06},
            {"shot_type": "WRIST", "x": 75.0, "y": 10.0, "predicted_xg": 0.22},
        ]
    )
    skaters = pd.DataFrame(
        [{"season_start": 2020, "player_name": "Connor McDavid", "team": "EDM", "shots": 200, "goals": 40, "expected_goals": 30.0, "shooting_talent": 10.0, "shooting_talent_per_100": 5.0}]
    )
    goalies = pd.DataFrame(
        [{"season_start": 2020, "goalie_name": "Juuse Saros", "team": "NSH", "shots_faced": 1200, "goals_against": 70, "expected_goals_against": 90.0, "gsax": 20.0, "gsax_per_100": 1.67}]
    )
    metrics = [
        {"model": "xgboost", "winner": True, "validation_log_loss": 0.217, "validation_roc_auc": 0.76, "validation_brier_score": 0.058, "test_log_loss": 0.214, "test_roc_auc": 0.765, "test_brier_score": 0.057},
        {"model": "moneypuck_benchmark", "winner": False, "validation_log_loss": 0.211, "validation_roc_auc": 0.78, "validation_brier_score": 0.056, "test_log_loss": 0.2146, "test_roc_auc": 0.767, "test_brier_score": 0.0574},
    ]
    shots.to_parquet(app_dir / "shots.parquet", index=False)
    surfaces.to_parquet(app_dir / "surfaces.parquet", index=False)
    skaters.to_parquet(app_dir / "skaters.parquet", index=False)
    goalies.to_parquet(app_dir / "goalies.parquet", index=False)
    (app_dir / "metrics.json").write_text(json.dumps(metrics))

    app = build_dash_app(config)
    client = app.server.test_client()

    r_all = client.get("/api/rink-data")
    assert r_all.status_code == 200
    payload_all = r_all.get_json()
    assert payload_all["summary"]["total_count"] == 2
    assert len(payload_all["surfaces"]) == 2

    r_filt = client.post("/api/rink-data-filtered", json={"seasons": [2020], "team": "EDM", "shot_type": "Wrist"})
    assert r_filt.status_code == 200
    payload_filt = r_filt.get_json()
    assert payload_filt["summary"]["total_count"] == 1
    assert payload_filt["shots"][0]["player_name"] == "Connor McDavid"
    assert payload_filt["surfaces"][0]["predicted_xg"] == 0.06

    r_player = client.post("/api/rink-data-filtered", json={"player": "Auston Matthews"})
    assert r_player.status_code == 200
    assert r_player.get_json()["summary"]["total_count"] == 1
