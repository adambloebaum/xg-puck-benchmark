# Baseline Benchmark Results

**Date**: 2026-04-04
**Data**: 825,907 shots (2018-2025 seasons), MoneyPuck source
**Split**: Train 2018-2022 (498,376) | Validation 2023 (114,003) | Test 2024 (111,255)

## Feature Set (Baseline)

**21 numeric features**: x, y, distance, angle, period, score_diff, is_rebound, is_rush, distance_from_last_event, time_since_last_event, speed_from_last_event, shot_angle_plus_rebound, shot_angle_rebound_royal_road, off_wing, shooter_time_on_ice, time_since_faceoff, off_skaters, def_skaters, shooting_team_avg_toi, defending_team_avg_toi, is_home

**7 categorical features**: shot_type, strength_state, team, opponent, last_event_category, last_event_team, player_position

## Results

| Model | Val LogLoss | Val AUC | Val Brier | Test LogLoss | Test AUC | Test Brier | Device | Time |
|-------|------------|---------|-----------|-------------|---------|-----------|--------|------|
| **MoneyPuck (external)** | **0.2110** | **0.7820** | **0.0569** | **0.2146** | **0.7673** | **0.0574** | — | — |
| XGBoost (winner) | 0.2185 | 0.7563 | 0.0590 | 0.2148 | 0.7627 | 0.0577 | GPU | 48s |
| LightGBM | 0.2187 | 0.7558 | 0.0590 | 0.2150 | 0.7617 | 0.0577 | GPU | 48s |
| Neural Net (PyTorch) | 0.2206 | 0.7505 | 0.0593 | 0.2197 | 0.7503 | 0.0588 | GPU | 64s |
| Logistic Regression | 0.2216 | 0.7471 | 0.0597 | 0.2207 | 0.7454 | 0.0592 | CPU | 15s |
| GAM | 0.2217 | 0.7465 | 0.0597 | 0.2210 | 0.7444 | 0.0593 | CPU | 128s |
| Random Forest | 0.2223 | 0.7398 | 0.0595 | 0.2196 | 0.7457 | 0.0586 | CPU | 919s |

## Key Observations

- MoneyPuck beats all our models on validation (0.2110 vs 0.2185 logloss), likely due to proprietary features (tracking data, game state models)
- On the test set, XGBoost is very close to MoneyPuck (0.2148 vs 0.2146 logloss)
- Gradient boosting (XGBoost, LightGBM) clearly outperforms other model families
- Random Forest is extremely slow (919s) with marginal performance — dropped from pipeline
- Neural net performs respectably but doesn't beat gradient boosting on tabular data (as expected)

## Hyperparameter Grids (Baseline)

**XGBoost**: max_depth [4,5,6], learning_rate [0.03,0.05], n_estimators [350,500] (12 candidates)
- Best: max_depth=6, learning_rate=0.05, n_estimators=500

**LightGBM**: max_depth [5,6,7], learning_rate [0.03,0.05], num_leaves [31,63] (12 candidates)
- Best: max_depth=7, learning_rate=0.05, num_leaves=63

## Bug Fixed: Data Leak

The original data preparation mapped MoneyPuck's `event` column (SHOT/MISS/GOAL) to `shot_type`, creating a perfect target leak. Fixed by mapping `shotType` (WRIST/SNAP/SLAP/TIP/BACK/DEFL/WRAP) instead. Also fixed `team` mapping from HOME/AWAY to actual team codes (TBL, NYR, etc.).
