from pathlib import Path

import pandas as pd

from xg_benchmark.config import load_config
from xg_benchmark.data import prepare_shots


def test_prepare_shots_standardizes_coordinates_and_filters(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    csv_path = raw_dir / "shots_20182019.csv"
    pd.DataFrame(
        [
            {
                "season": 20182019,
                "seasonType": "R",
                "isGoal": 1,
                "emptyNet": 0,
                "xCoordAdjusted": -50,
                "yCoordAdjusted": 12,
                "shotType": "Wrist",
                "strengthState": "5v5",
            },
            {
                "season": 20182019,
                "seasonType": "P",
                "isGoal": 0,
                "emptyNet": 0,
                "xCoordAdjusted": 20,
                "yCoordAdjusted": 4,
                "shotType": "Snap",
                "strengthState": "5v5",
            },
        ]
    ).to_csv(csv_path, index=False)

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
season_starts = [2018]
include_current_season_for_app = false
regular_season_values = ["r"]
empty_net_false_values = ["0"]

[splits]
train_start = 2018
train_end = 2018
validation = 2018
test = 2018

[modeling]
random_seed = 1
surface_grid_step = 2.0

[app]
host = "127.0.0.1"
port = 8050
debug = false
"""
    )

    prepared = prepare_shots(load_config(config_path))
    assert len(prepared.shots) == 1
    row = prepared.shots.iloc[0]
    assert row["x"] == 50
    assert row["y"] == -12
    assert row["distance"] > 0
    assert row["season_start"] == 2018
