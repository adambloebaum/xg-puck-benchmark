# AGENTS.md

## Project

NHL expected-goals benchmark plus a rink-first spatial explorer built from MoneyPuck shot data.

The repo is meant to deliver:

1. A defensible benchmark across multiple xG model families on a clean temporal split.
2. A user-facing spatial app with rink geometry, shot-origin maps, and learned danger surfaces.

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

- [pyproject.toml](/home/adam/projects/xg-puck-benchmark/pyproject.toml)
- [configs/default.toml](/home/adam/projects/xg-puck-benchmark/configs/default.toml)
- [src/xg_benchmark/cli.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/cli.py)
- [src/xg_benchmark/data.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/data.py)
- [src/xg_benchmark/modeling.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/modeling.py)
- [src/xg_benchmark/reporting.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/reporting.py)
- [src/xg_benchmark/app.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/app.py)
- [src/xg_benchmark/assets/app.css](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/assets/app.css)
- [tests/test_data.py](/home/adam/projects/xg-puck-benchmark/tests/test_data.py)
- [tests/test_pipeline.py](/home/adam/projects/xg-puck-benchmark/tests/test_pipeline.py)
- [README.md](/home/adam/projects/xg-puck-benchmark/README.md)

### Raw data present

- [data/raw/shots_2018-2024.csv](/home/adam/projects/xg-puck-benchmark/data/raw/shots_2018-2024.csv)
- [data/raw/shots_2025.csv](/home/adam/projects/xg-puck-benchmark/data/raw/shots_2025.csv)

Both raw files have the expected MoneyPuck-style schema with 124 columns, including season, playoff flag, goal flag, empty-net fields, adjusted coordinates, shot context, shooter/goalie names, and `xGoal`.

### Completed work

- Local `uv` environment created at `.venv`
- Core package scaffold implemented
- Baseline tests pass on this machine
- Real data preparation completed successfully
- Canonical prepared dataset written to:
  - [data/processed/shots.parquet](/home/adam/projects/xg-puck-benchmark/data/processed/shots.parquet)
  - [data/processed/shots_metadata.json](/home/adam/projects/xg-puck-benchmark/data/processed/shots_metadata.json)

Prepared dataset summary:

- Rows: `786,244`
- Seasons: `2018, 2019, 2020, 2021, 2022, 2023, 2024`
- Goal rate: `0.0701232696`

### Verified environment state

- `.venv` imports `xgboost 3.2.0`
- `.venv` imports `shap 0.51.0`
- `pytest` passed before the real-data run
- `python -m xg_benchmark --help` works

### What was attempted and interrupted

- A full `train-benchmark` run was started on the real prepared dataset.
- The process stayed active and used substantial CPU and memory on this machine.
- The run was intentionally aborted by the user before completion to move to a more powerful machine.
- No files were written under [artifacts/](/home/adam/projects/xg-puck-benchmark/artifacts), so assume benchmark training has **not** completed.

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

### 3. Models

- Logistic regression
- GAM
- Random forest
- XGBoost
- Shallow neural network

Metrics:

- Log-loss
- ROC-AUC
- Brier score

Also compare to MoneyPuck `xGoal` as an external benchmark if present.

### 4. Post-training outputs

- Save model artifacts and benchmark metrics to `artifacts/`
- Score all shots with the winning trainable model
- Build season-level skater and goalie metrics
- Export app payload tables and static figures
- Launch Dash app against generated artifacts

## Exact Next Steps On The New Machine

1. Copy or clone the repo with the existing prepared outputs and raw CSVs.
2. Recreate `.venv` and install dependencies.
3. Verify `xgboost` and `shap` import in that environment.
4. Run `pytest`.
5. Skip `data-prepare` unless you want to regenerate `data/processed/shots.parquet`; it already exists and is valid.
6. Run the full benchmark training from the prepared dataset.
7. If the training run is memory-heavy again, isolate which model is causing pressure before changing the whole pipeline.
8. After training succeeds, run app-data generation, figure generation, and the Dash app.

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

If you want to regenerate the canonical dataset first:

```bash
PYTHONPATH=src .venv/bin/python -m xg_benchmark data-prepare --config configs/default.toml
```

## Likely Risks

- The current training pipeline can use a lot of memory on the full dataset, especially across multiple model families.
- The first full training attempt on this machine was stopped because the hardware was not a good fit for it.
- If training fails again, the most likely next fix is reducing densification pressure or narrowing the feature path for the heaviest models rather than changing the overall project design.
- `joblib` fell back to serial mode on this machine due to permissions; behavior may differ elsewhere.

## Open Questions

- Whether to add an app-only 2025-2026 current-season scoring view after the formal benchmark is stable.
- Whether to extend the app beyond the current spatial panel plus tables:
  - player-specific shot maps
  - goalie against maps
  - side-by-side model surface comparison in the rink view

## Git / Handoff State

- `git status --short` currently shows untracked `data/`
- `git stash list` was empty when this file was updated
- Commit or copy the whole working tree before switching machines

The important thing the next session should trust is:

1. The real data prep step has already succeeded.
2. `xgboost` and `shap` are available in the current `.venv`.
3. The full benchmark training has **not** finished yet.
4. No benchmark artifacts exist yet.
