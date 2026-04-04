# AGENTS.md

## Project

NHL expected-goals benchmark plus a rink-first spatial explorer built from MoneyPuck shot data.

The repo is meant to deliver:

1. A defensible benchmark across multiple xG model families on a clean temporal split.
2. A user-facing spatial app with rink geometry, shot-origin maps, learned danger surfaces, and benchmark context.

## Locked Decisions

| Decision | Rationale | Alternatives Rejected |
|----------|-----------|----------------------|
| Use Python for the full stack | Keeps prep, modeling, reporting, and app code in one environment | R-only, Python/R hybrid |
| Benchmark window is 2018-2019 through 2024-2025 | Modern era, cleaner feature consistency, enough sample size | Full 2007+ history, recent-only cutoff after 2018 without 2024-2025 |
| Exclude 2025-2026 from formal benchmarking | It is in progress and would weaken clean temporal evaluation | Including partial current season in train/validation/test |
| Deliver both benchmark repo and app | Matches the course goal plus the spatial visualization requirement | Report-only deliverable |
| App is spatial-first | The rink and heatmap experience is the main differentiator | Metrics-first dashboard |
| Use Dash for v1 | Fastest path from Python artifacts to an interactive interface | Separate frontend stack |
| Keep `xgboost` and `shap` optional in code | Core pipeline can still run if those packages are missing on some machines | Hard-failing the repo when extras are absent |

## Current State

### Repo code that exists

- [pyproject.toml](/home/adam/xg-puck-benchmark/pyproject.toml)
- [configs/default.toml](/home/adam/xg-puck-benchmark/configs/default.toml)
- [src/xg_benchmark/cli.py](/home/adam/xg-puck-benchmark/src/xg_benchmark/cli.py)
- [src/xg_benchmark/data.py](/home/adam/xg-puck-benchmark/src/xg_benchmark/data.py)
- [src/xg_benchmark/modeling.py](/home/adam/xg-puck-benchmark/src/xg_benchmark/modeling.py)
- [src/xg_benchmark/reporting.py](/home/adam/xg-puck-benchmark/src/xg_benchmark/reporting.py)
- [src/xg_benchmark/app.py](/home/adam/xg-puck-benchmark/src/xg_benchmark/app.py)
- [src/xg_benchmark/assets/app.css](/home/adam/xg-puck-benchmark/src/xg_benchmark/assets/app.css)
- [docs/baseline_benchmark.md](/home/adam/xg-puck-benchmark/docs/baseline_benchmark.md)
- [docs/tuned_benchmark.md](/home/adam/xg-puck-benchmark/docs/tuned_benchmark.md)
- [README.md](/home/adam/xg-puck-benchmark/README.md)

### Raw and prepared data present

- [data/raw/shots_2018-2024.csv](/home/adam/xg-puck-benchmark/data/raw/shots_2018-2024.csv)
- [data/raw/shots_2025.csv](/home/adam/xg-puck-benchmark/data/raw/shots_2025.csv)
- [data/processed/shots.parquet](/home/adam/xg-puck-benchmark/data/processed/shots.parquet)
- [data/processed/shots_metadata.json](/home/adam/xg-puck-benchmark/data/processed/shots_metadata.json)

Both raw files are MoneyPuck-style shot files. The prepared parquet is the canonical cleaned dataset used for training and app generation.

### Verified environment state

- Local `uv` environment exists at `.venv`
- `.venv` imports `xgboost 3.2.0`
- `.venv` imports `shap 0.51.0`
- `pytest` passed on this machine during setup
- `python -m xg_benchmark --help` works

## Benchmark Results To Trust

Use the docs in `docs/` as the canonical benchmark summary unless the code or artifacts are rerun and updated.

### Baseline benchmark

From [baseline_benchmark.md](/home/adam/xg-puck-benchmark/docs/baseline_benchmark.md):

- Data: `825,907` shots from 2018-2019 through 2024-2025
- Split: train `498,376`, validation `114,003`, test `111,255`
- Best baseline trainable model: `XGBoost`
- MoneyPuck validation log-loss: `0.2110`
- Baseline XGBoost test log-loss: `0.2148`
- MoneyPuck test log-loss: `0.2146`

### Tuned benchmark

From [tuned_benchmark.md](/home/adam/xg-puck-benchmark/docs/tuned_benchmark.md):

- Expanded feature set: `39` features
- Best trainable model: tuned `XGBoost`
- Tuned XGBoost validation log-loss: `0.2183`
- Tuned XGBoost test log-loss: `0.2145`
- Tuned XGBoost test ROC-AUC: `0.7640`
- MoneyPuck test log-loss: `0.2146`
- MoneyPuck test ROC-AUC: `0.7673`

Interpretation:

- MoneyPuck remains the strongest external benchmark on validation and on test AUC.
- Tuned XGBoost narrowly beats MoneyPuck on test log-loss.
- Gradient boosting is the strongest trainable family in the repo.
- Random forest was too slow for the return and is no longer a preferred benchmark path.

## Important Pipeline Fixes Already Captured In Docs

These are not open hypotheses. They are documented fixes and should be preserved:

1. `shot_type` must come from MoneyPuck `shotType`, not `event`.
2. `team` and opponent fields must use real team abbreviations, not `HOME`/`AWAY`.
3. Post-shot leakage fields were removed from the tuned benchmark path.
4. The tuned benchmark expanded the feature set from the earlier narrower baseline path.

## App State To Preserve

- The app is spatial-first and built in Dash.
- The benchmark table highlights the winning trainable model in green.
- The MoneyPuck benchmark row is highlighted in yellow to match the legend.
- Filter dropdowns were restyled to sit above the rink and use clearer labels.
- Shot type display formatting includes `Deflect` instead of `Defl`.
- Skater summary labels use `GAX` and `GAX/100`.

## Data / Modeling Workflow

### 1. Preparation

- Load raw MoneyPuck CSVs from `data/raw/`
- Normalize variant column names into canonical internal names
- Filter to regular-season, non-empty-net shots
- Standardize shot coordinates to a single offensive direction
- Preserve or compute:
  - `x`
  - `y`
  - `distance`
  - `angle`
  - `is_goal`
  - rebound/rush/faceoff indicators
  - shot type
  - strength state
  - shooter / goalie / team / opponent
  - optional MoneyPuck benchmark xG

### 2. Benchmark split

- Train: 2018-2019 through 2022-2023
- Validation: 2023-2024
- Test: 2024-2025

### 3. Preferred models

- Logistic regression
- GAM
- XGBoost
- LightGBM
- Shallow neural network
- MoneyPuck `xGoal` as the external benchmark when present

The older random-forest path exists historically in the docs, but it is not a preferred route going forward because of runtime cost and limited gain.

### 4. Post-training outputs

- Save model artifacts and benchmark metrics to `artifacts/`
- Score all shots with the winning trainable model
- Build season-level skater and goalie metrics
- Export app payload tables and static figures
- Launch Dash app against generated artifacts

## Recommended Commands

```bash
UV_CACHE_DIR=.uv-cache uv venv .venv
source .venv/bin/activate
UV_CACHE_DIR=.uv-cache uv pip install --python .venv/bin/python -e . --no-build-isolation
UV_CACHE_DIR=.uv-cache uv pip install --python .venv/bin/python xgboost shap
PYTHONPATH=src .venv/bin/python -m pytest
PYTHONPATH=src .venv/bin/python -m xg_benchmark train-benchmark --config configs/default.toml
PYTHONPATH=src .venv/bin/python -m xg_benchmark build-app-data --config configs/default.toml
PYTHONPATH=src .venv/bin/python -m xg_benchmark render-report-figures --config configs/default.toml
PYTHONPATH=src .venv/bin/python -m xg_benchmark app --config configs/default.toml
```

If you need to regenerate the canonical dataset first:

```bash
PYTHONPATH=src .venv/bin/python -m xg_benchmark data-prepare --config configs/default.toml
```

## Likely Risks

- Full benchmark runs can still use substantial memory, especially in tuning mode.
- GPU-backed training behavior may differ by machine and driver setup.
- If benchmark numbers materially drift from the docs, first check for feature leakage, split drift, or package-version differences before assuming a real model improvement.
- `joblib` parallel behavior may differ across machines and permissions environments.

## Open Questions

- Whether to add an app-only 2025-2026 current-season scoring view after the formal benchmark is stable.
- Whether to extend the app beyond the current spatial panel plus tables:
  - player-specific shot maps
  - goalie against maps
  - side-by-side model surface comparison in the rink view

## Git / Handoff Notes

- This repo may have in-progress local changes unrelated to the immediate task.
- Do not revert user work unless explicitly asked.
- Trust the docs in `docs/` for the benchmark summary before relying on stale handoff notes.

The important thing the next session should trust is:

1. The real data prep step has already succeeded.
2. The docs contain completed baseline and tuned benchmark summaries.
3. Tuned XGBoost is the current best trainable model.
4. The app UI now treats MoneyPuck as the yellow external benchmark row and uses clearer filter/display labels.
