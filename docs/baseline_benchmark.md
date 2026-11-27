# Baseline Benchmark Results

**Date**: 2026-11-27
**Data**: 723,634 regular-season, non-empty-net shots (2018–19 through 2024–25 seasons), MoneyPuck source, 6.71% goal rate
**Split**: Train 2018–2022 (498,376) | Validation 2023 (114,003) | Test 2024 (111,255)

## Feature Set (Clean, Leak-Free — 48 features)

**43 numeric features**:
- Core spatial (5): `x`, `y` (arena-adjusted and sign-standardized by `arenaAdjustedXCord < 0`), `distance`, `angle` (true 0–180 deg including behind-the-net), `is_behind_net`
- Game context (5): `period`, `game_seconds`, `period_seconds_remaining`, `score_diff` (pre-shot shooting-team differential from `homeTeamGoals`/`awayTeamGoals`), `is_home`
- Shot context (3): `is_rebound`, `is_rush`, `off_wing`
- Rebound quality (3): `shot_angle_plus_rebound`, `shot_angle_rebound_royal_road`, `shot_angle_rebound_speed`
- Pre-shot event (11): `distance_from_last_event`, `time_since_last_event`, `speed_from_last_event`, `last_event_same_team`, `last_event_x`, `last_event_y`, `dx_from_last_event`, `dy_from_last_event`, `cross_ice_last_event`, `last_event_shot_angle`, `last_event_shot_distance`
- Fatigue / timing (5): `shooter_time_on_ice`, `time_since_faceoff`, `shooter_time_on_ice_since_faceoff`, `time_since_change`, `average_rest_difference`
- On-ice personnel & defender fatigue (11): `off_skaters`, `def_skaters`, `shooting_team_forwards`, `defending_team_forwards`, `shooting_team_avg_toi`, `defending_team_avg_toi`, `shooting_team_max_toi`, `defending_team_max_toi`, `defending_team_min_toi`, `defending_team_def_avg_toi`, `shooting_team_fwd_avg_toi`

**5 categorical features**: `shot_type`, `strength_state`, `last_event_category` (cleaned), `player_position`, `shooter_left_right`

`team` and `opponent` are deliberately excluded from xG features so shooting and goaltending talent is not absorbed into team priors. `homePenalty1TimeLeft` / `awayPenalty1TimeLeft` are also excluded after an audit confirmed a post-goal target leak (a power-play goal immediately zeroes out the minor penalty on the same row: 50.6% of PP goals had `0` time left vs. 13.9% of non-goals).

## Baseline Results (Moderate Grids + Early Stopping)

| Model | Val LogLoss | Val AUC | Test LogLoss | Test AUC | Device | Time |
|-------|------------|---------|-------------|---------|--------|------|
| **MoneyPuck (external)** | **0.2110** | **0.7820** | 0.2146 | **0.7673** | — | — |
| **GBDT Ensemble (XGB + LGBM)** | 0.2180 | 0.7580 | **0.2139** | 0.7662 | GPU | — |
| LightGBM (baseline, 16 cands) | 0.2181 | 0.7576 | 0.2141 | 0.7655 | GPU | 110.2s |
| XGBoost (baseline, 16 cands) | 0.2182 | 0.7578 | 0.2139 | 0.7663 | GPU | 29.8s |
| Neural Net (PyTorch, 8 cands) | 0.2206 | 0.7512 | 0.2188 | 0.7538 | GPU | 47.2s |
| GAM (spatial tensor smooth) | 0.2216 | 0.7468 | 0.2209 | 0.7446 | CPU | 399.4s |
| Logistic Regression (4 cands) | 0.2223 | 0.7470 | 0.2208 | 0.7461 | CPU | 15.5s |

*Note: Random Forest was benchmarked in the earlier pass (test log-loss 0.2196, 919s) and dropped from the pipeline due to poor runtime-to-accuracy tradeoff.*

## Key Observations

- Fixing the `y`-coordinate flip bug, restoring true pre-shot `score_diff`, removing `team`/`opponent` priors, adding defender fatigue and cross-ice event deltas, and using validation early stopping pushed even the baseline XGBoost/LightGBM pass to **0.2139** test log-loss (0.0007 below MoneyPuck's 0.2146) and **0.7663** test AUC (+0.0036 over the previous baseline).
- The PyTorch neural net also improved meaningfully on test (0.2197 -> 0.2188 log-loss, 0.7503 -> 0.7538 AUC), while remaining well behind the GBDT models.
- MoneyPuck still leads on 2023–24 validation and marginally on 2024–25 AUC (0.7673 vs. 0.7662), while losing on 2024–25 test log-loss due to top-decile overconfidence (see `docs/tuned_benchmark.md` and `figures/calibration_curve.png`).
