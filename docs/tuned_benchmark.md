# Tuned Benchmark Results

**Date**: 2026-11-27
**Data**: 723,634 regular-season, non-empty-net shots (2018–19 through 2024–25 seasons), MoneyPuck source, 6.71% goal rate
**Split**: Train 2018–2022 (498,376) | Validation 2023 (114,003) | Test 2024 (111,255)

## Final Benchmark Table (Merged Across All Families)

| Model | Val LogLoss | Val AUC | Val Brier | Test LogLoss | Test AUC | Test Brier |
|-------|------------|---------|-----------|-------------|---------|-----------|
| **GBDT Ensemble (XGB + LGBM, winner)** | **0.2180** | **0.7581** | **0.0588** | **0.2139** (`0.21388`) | 0.7661 | 0.0575 |
| **XGBoost (tuned)** | 0.2182 | 0.7578 | 0.0589 | **0.2139** (`0.21386`) | **0.7662** | **0.0575** |
| LightGBM (tuned) | 0.2181 | 0.7579 | 0.0588 | 0.2140 | 0.7657 | 0.0576 |
| **MoneyPuck (external)** | **0.2110** | **0.7820** | **0.0569** | 0.2146 | **0.7673** | **0.0574** |
| Neural Net (PyTorch) | 0.2206 | 0.7512 | 0.0595 | 0.2188 | 0.7538 | 0.0588 |
| Logistic Regression | 0.2223 | 0.7470 | 0.0600 | 0.2208 | 0.7461 | 0.0593 |
| GAM (spatial tensor smooth) | 0.2216 | 0.7468 | 0.0597 | 0.2209 | 0.7446 | 0.0593 |

## Improvement Over Previous Tuned Run (2026-04-04)

| Metric | Previous Tuned XGB | New Winner (GBDT Ensemble) | New Tuned XGB | Delta vs. Previous |
|--------|-------------------|---------------------------|---------------|--------------------|
| Val LogLoss | 0.2183 | **0.2180** | 0.2182 | −0.00024 |
| Val AUC | 0.7573 | **0.7581** | 0.7578 | +0.00076 |
| Test LogLoss | 0.2145 | **0.2139** | **0.2139** | **−0.00061** |
| Test AUC | 0.7640 | 0.7661 | **0.7662** | **+0.00224** |
| Test Brier | 0.0576 | 0.0575 | **0.0575** | −0.00014 |

## Why Our Model Beats MoneyPuck on 2024–25 Test Log-Loss

- **Log-loss gap**: `0.21388` (GBDT Ensemble) and `0.21386` (XGBoost) vs. `0.21461` (MoneyPuck) — a **−0.00073** improvement on 111,255 held-out shots.
- **Calibration explains the log-loss vs. AUC split**: On 12-bin quantile reliability curves for 2024–25 (`artifacts/app/diagnostics.json`), our ensemble stays tightly calibrated across every quantile, predicting `0.2437` on the highest-danger bin against an observed goal rate of `0.2269`. MoneyPuck predicts `0.3077` against an observed `0.2148` in its top bin (while slightly underpredicting mid-danger bins), which penalizes log-loss even though MoneyPuck retains a narrow `0.0011` AUC edge (`0.7673` vs. `0.7662`).

## Best Hyperparameters (`artifacts/best_params.json`)

### XGBoost (72 candidates on CUDA, 119.4s, early stopping)
- `max_depth=7`, `learning_rate=0.02`, `subsample=0.85`, `colsample_bytree=0.8`, `min_child_weight=5`, `reg_lambda=5.0`
- Early-stopped at `best_iteration=571` on validation; refit on `train + val` with `refit_n_estimators=702`

### LightGBM (48 candidates on OpenCL GPU, 427.1s, early stopping)
- `max_depth=8`, `num_leaves=31`, `learning_rate=0.02`, `subsample=0.85`, `subsample_freq=1`, `colsample_bytree=0.8`, `min_child_samples=25`, `reg_lambda=2.0`
- Early-stopped at `best_iteration=842` on validation; refit on `train + val` with `refit_n_estimators=1035`

### GBDT Ensemble (winner by validation log-loss)
- Validation-optimized probability blend: `0.3355 * XGBoost + 0.6645 * LightGBM` (fit strictly on train-only validation probabilities)

## Top Grouped SHAP Drivers (2024–25 Held-Out Test Set)

1. `distance` (0.647)
2. `angle` (0.195)
3. `shot_type` (0.188)
4. `y` (0.127)
5. `time_since_last_event` (0.123)
6. `x` (0.111)
7. `def_skaters` (0.070)
8. `last_event_category` (0.052)
9. `shooting_team_avg_toi` (0.051)
10. `strength_state` (0.044)
11. `shooter_time_on_ice_since_faceoff` (0.038)
12. `speed_from_last_event` (0.032)
13. `time_since_change` (0.027)
14. `score_diff` (0.027)
15. `defending_team_min_toi` (0.026)

## Player Year-over-Year Stability (Consecutive Seasons, 2018–2024)

- **Skater GAX/100** (min 100 shots, `n = 2,087` season pairs): Pearson `r = 0.20`
- **Goalie GSAx/100** (min 500 shots faced, `n = 327` season pairs): Pearson `r = 0.03`

## Key Engineering & Data Quality Fixes Since April 2026

1. **Fixed `y`-coordinate flip bug**: Previously flipped `arenaAdjustedYCord` using `xCordAdjusted < 0`, which is never negative in MoneyPuck CSVs, leaving ~54% of shots mirrored left-to-right. Now flips by `arenaAdjustedXCord < 0`.
2. **Fixed all-zero `score_diff`**: Previously read non-existent `scoreDifferential`; now computes leak-free pre-shot differential from `homeTeamGoals` / `awayTeamGoals` / `isHomeTeam`.
3. **Fixed behind-the-net angle clamping**: Removed `.clip(lower=0.5)` on `89 - x` so behind-the-net shots map smoothly to 90–180 degrees with an explicit `is_behind_net` flag.
4. **Removed `team` and `opponent` from xG features**: Prevents shooting/goaltending talent from being absorbed into team priors and avoids franchise-relocation drift (`ARI` -> `UTA`).
5. **Excluded partial, un-arena-adjusted 2025–26 data by default**: Wired `include_current_season_for_app = false` so the canonical dataset is cleanly the 7 complete regular seasons (723,634 shots) without un-arena-adjusted coordinate drift inflating 2025 goalie GSAx.
6. **Pre-transformed matrices + early stopping + merged metrics**: Faster GPU tuning, automatic optimal tree counts, CPU inference fallback, and `tune-top` merges into `benchmark_metrics.parquet` without wiping other model families.
