# Tuned Benchmark Results

**Date**: 2026-04-04
**Data**: 825,907 shots (2018-2025 seasons), MoneyPuck source
**Split**: Train 2018-2022 (498,376) | Validation 2023 (114,003) | Test 2024 (111,255)

## Feature Set (Expanded — 39 features)

### Numeric (31)
- **Core spatial**: x, y, distance, angle
- **Game context**: period, score_diff, is_home
- **Shot context**: is_rebound, is_rush, off_wing
- **Rebound quality**: shot_angle_plus_rebound, shot_angle_rebound_royal_road, shot_angle_rebound_speed
- **Pre-shot event**: distance_from_last_event, time_since_last_event, speed_from_last_event, last_event_x, last_event_y, last_event_shot_angle, last_event_shot_distance
- **Fatigue/timing**: shooter_time_on_ice, time_since_faceoff, shooter_time_on_ice_since_faceoff, time_since_change, average_rest_difference
- **Personnel**: off_skaters, def_skaters, shooting_team_forwards, defending_team_forwards, shooting_team_avg_toi, defending_team_avg_toi

### Categorical (8)
- shot_type, strength_state, team, opponent, last_event_category, last_event_team, player_position, shooter_left_right

## Tuning Results (XGBoost + LightGBM only, GPU)

| Model | Val LogLoss | Val AUC | Val Brier | Test LogLoss | Test AUC | Test Brier |
|-------|------------|---------|-----------|-------------|---------|-----------|
| **MoneyPuck (external)** | **0.2110** | **0.7820** | **0.0569** | 0.2146 | 0.7673 | 0.0574 |
| **XGBoost (tuned, winner)** | 0.2183 | 0.7573 | 0.0589 | **0.2145** | 0.7640 | 0.0576 |
| LightGBM (tuned) | 0.2183 | 0.7565 | 0.0589 | 0.2148 | 0.7623 | 0.0577 |

## Improvement over Baseline

| Metric | Baseline XGB | Tuned XGB | Delta |
|--------|-------------|-----------|-------|
| Val LogLoss | 0.2185 | 0.2183 | −0.0003 |
| Val AUC | 0.7563 | 0.7573 | +0.0010 |
| Test LogLoss | 0.2148 | 0.2145 | −0.0004 |
| Test AUC | 0.7627 | 0.7640 | +0.0013 |

## vs MoneyPuck on Test Set

- XGBoost test logloss: **0.2145** vs MoneyPuck **0.2146** — our model edges MoneyPuck
- XGBoost test AUC: 0.7640 vs MoneyPuck 0.7673 — MoneyPuck still ahead on discrimination
- MoneyPuck still dominates on validation, likely due to proprietary tracking data features

## Best Hyperparameters

### XGBoost (winner)
- 72 candidates searched on GPU (CUDA)
- Best candidate: max_depth=7, learning_rate=0.02, n_estimators=800, subsample=0.9, colsample_bytree=0.7
- Training time: 393.6s (72 candidates)

### LightGBM
- 72 candidates searched on GPU (OpenCL)
- Best candidate: max_depth=8, learning_rate=0.03, num_leaves=127, n_estimators=800, min_child_samples=10
- Training time: 694.7s (72 candidates)

## Key Changes from Baseline

1. **Fixed data leak**: `event` column (SHOT/MISS/GOAL) was mapped as `shot_type` — now uses actual `shotType` (WRIST/SNAP/SLAP/etc.)
2. **Fixed team codes**: `team` was HOME/AWAY — now uses actual team abbreviations (TBL, NYR, etc.)
3. **Removed post-shot outcomes**: `shot_was_on_goal` (1.0 for all goals), `shotGeneratedRebound`, `shotGoalieFroze` — all post-shot leaks
4. **Expanded features**: 13 → 39 features (added pre-shot event context, rebound quality, fatigue, handedness, personnel detail)
5. **Expanded grid search**: 12 → 72 candidates per model
6. **GPU training**: XGBoost on CUDA, LightGBM on OpenCL
