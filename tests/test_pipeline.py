from pathlib import Path

import pandas as pd

from xg_benchmark.config import load_config
from xg_benchmark.modeling import aggregate_player_metrics, split_by_season


def test_split_by_season_and_aggregations(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "default.toml"
    config_path.parent.mkdir()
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
    config = load_config(config_path)
    frame = pd.DataFrame(
        [
            {"season_start": 2018, "player_name": "A", "goalie_name": "G1", "is_goal": 1, "predicted_xg": 0.2},
            {"season_start": 2019, "player_name": "A", "goalie_name": "G1", "is_goal": 0, "predicted_xg": 0.1},
            {"season_start": 2020, "player_name": "B", "goalie_name": "G2", "is_goal": 1, "predicted_xg": 0.4},
        ]
    )
    splits = split_by_season(frame, config)
    assert len(splits.train) == 1
    assert len(splits.validation) == 1
    assert len(splits.test) == 1

    skaters, goalies = aggregate_player_metrics(frame)
    assert {"shooting_talent", "shooting_talent_per_100"} <= set(skaters.columns)
    assert {"gsax", "gsax_per_100"} <= set(goalies.columns)
