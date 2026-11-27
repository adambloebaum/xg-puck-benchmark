from pathlib import Path

import numpy as np
import pandas as pd

from xg_benchmark.config import load_config
from xg_benchmark.data import prepare_shots


def _write_test_config(tmp_path: Path, *, seasons: list[int], include_current: bool = False, test_season: int = 2018) -> Path:
    config_path = tmp_path / "configs" / "default.toml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        f"""
[project]
name = "test"
catalog_url = "https://example.com"

[paths]
raw_dir = "data/raw"
processed_dir = "data/processed"
artifacts_dir = "artifacts"
figures_dir = "figures"

[data]
season_starts = {seasons}
include_current_season_for_app = {"true" if include_current else "false"}
regular_season_values = ["r"]
empty_net_false_values = ["0"]

[splits]
train_start = {seasons[0]}
train_end = {seasons[0]}
validation = {seasons[0]}
test = {test_season}

[modeling]
random_seed = 1
surface_grid_step = 2.0

[app]
host = "127.0.0.1"
port = 8050
debug = false
"""
    )
    return config_path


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

    config_path = _write_test_config(tmp_path, seasons=[2018])
    prepared = prepare_shots(load_config(config_path))
    assert len(prepared.shots) == 1
    row = prepared.shots.iloc[0]
    assert row["x"] == 50
    assert row["y"] == -12
    assert row["distance"] > 0
    assert row["season_start"] == 2018


def test_prepare_shots_moneypuck_schema_flips_y_computes_score_diff_and_behind_net(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            # Negative arenaAdjustedXCord should flip arenaAdjustedYCord to -18
            {
                "isPlayoffGame": 0,
                "shotOnEmptyNet": 0,
                "arenaAdjustedXCord": -70.0,
                "arenaAdjustedXCordABS": 70.0,
                "arenaAdjustedYCord": 18.0,
                "xCordAdjusted": 70.0,
                "yCordAdjusted": -18.0,
                "goal": 1,
                "isHomeTeam": 0,
                "homeTeamGoals": 3,
                "awayTeamGoals": 1,
                "teamCode": "TOR",
                "homeTeamCode": "BOS",
                "awayTeamCode": "TOR",
                "team": "AWAY",
                "lastEventTeam": "AWAY",
                "lastEventCategory": "SHOT",
                "lastEventxCord_adjusted": 65.0,
                "lastEventyCord_adjusted": 10.0,
                "shotType": "WRIST",
                "period": 2,
                "time": 1500,
                "homeSkatersOnIce": 4,
                "awaySkatersOnIce": 5,
                "homePenalty1TimeLeft": 85,
                "awayPenalty1TimeLeft": 0,
                "shooterPlayerId": 8847,
                "shooterName": "Auston Matthews",
                "goalieIdForShot": 9001,
                "goalieNameForShot": "Jeremy Swayman",
            },
            # Behind the net shot (x = 94 > 89) should have angle > 90 and is_behind_net == 1
            {
                "isPlayoffGame": 0,
                "shotOnEmptyNet": 0,
                "arenaAdjustedXCord": 94.0,
                "arenaAdjustedXCordABS": 94.0,
                "arenaAdjustedYCord": 5.0,
                "xCordAdjusted": 94.0,
                "yCordAdjusted": 5.0,
                "goal": 0,
                "isHomeTeam": 1,
                "homeTeamGoals": 3,
                "awayTeamGoals": 1,
                "teamCode": "BOS",
                "homeTeamCode": "BOS",
                "awayTeamCode": "TOR",
                "team": "HOME",
                "lastEventTeam": "TV T",
                "lastEventCategory": "GARBAGE",
                "lastEventxCord_adjusted": 80.0,
                "lastEventyCord_adjusted": 5.0,
                "shotType": "WRAP",
                "period": 3,
                "time": 3500,
                "homeSkatersOnIce": 5,
                "awaySkatersOnIce": 5,
                "homePenalty1TimeLeft": 0,
                "awayPenalty1TimeLeft": 0,
                "shooterPlayerId": 1234,
                "shooterName": "David Pastrnak",
                "goalieIdForShot": 9002,
                "goalieNameForShot": "Joseph Woll",
            },
            # Empty net shot should be filtered out
            {
                "isPlayoffGame": 0,
                "shotOnEmptyNet": 1,
                "arenaAdjustedXCord": 50.0,
                "arenaAdjustedXCordABS": 50.0,
                "arenaAdjustedYCord": 0.0,
                "xCordAdjusted": 50.0,
                "yCordAdjusted": 0.0,
                "goal": 1,
                "isHomeTeam": 1,
                "homeTeamGoals": 3,
                "awayTeamGoals": 1,
                "teamCode": "BOS",
                "homeTeamCode": "BOS",
                "awayTeamCode": "TOR",
                "team": "HOME",
                "lastEventTeam": "HOME",
                "lastEventCategory": "TAKE",
                "lastEventxCord_adjusted": 40.0,
                "lastEventyCord_adjusted": 0.0,
                "shotType": "WRIST",
                "period": 3,
                "time": 3550,
                "homeSkatersOnIce": 5,
                "awaySkatersOnIce": 6,
                "homePenalty1TimeLeft": 0,
                "awayPenalty1TimeLeft": 0,
                "shooterPlayerId": 1234,
                "shooterName": "David Pastrnak",
                "goalieIdForShot": 0,
                "goalieNameForShot": "",
            },
        ]
    ).to_csv(raw_dir / "shots_2024.csv", index=False)

    # Extra 2025 file should be excluded when include_current_season_for_app = false
    pd.DataFrame(
        [{"isPlayoffGame": 0, "shotOnEmptyNet": 0, "arenaAdjustedXCord": 60.0, "arenaAdjustedYCord": 0.0, "goal": 0}]
    ).to_csv(raw_dir / "shots_2025.csv", index=False)

    config_path = _write_test_config(tmp_path, seasons=[2024, 2025], include_current=False, test_season=2024)
    prepared = prepare_shots(load_config(config_path))
    assert len(prepared.shots) == 2
    assert prepared.metadata["seasons"] == [2024]

    r0 = prepared.shots.iloc[0]
    assert r0["x"] == 70.0
    assert r0["y"] == -18.0
    assert r0["score_diff"] == -2.0  # Away team trailing 1-3
    assert r0["strength_state"] == "PP"
    assert "def_penalty_time_left" not in prepared.shots.columns
    assert "off_penalty_time_left" not in prepared.shots.columns
    assert r0["last_event_same_team"] == 1
    assert r0["cross_ice_last_event"] == 1  # y=-18 vs last_event_y=+10
    assert r0["period_seconds_remaining"] == 900.0
    assert r0["is_behind_net"] == 0

    r1 = prepared.shots.iloc[1]
    assert r1["score_diff"] == 2.0  # Home team leading 3-1
    assert r1["is_behind_net"] == 1
    assert np.isclose(r1["angle"], 135.0)
    assert r1["last_event_category"] == "Unknown"
    assert r1["last_event_same_team"] == 0
