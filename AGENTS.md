# AGENTS.md

## Project

NHL expected-goals benchmark plus a rink-first spatial explorer built from MoneyPuck shot data.

This repo is intended to do two things at once:

1. Produce a defensible course-project benchmark across multiple xG model families.
2. Expose the spatial components of the models in a user-facing interface with rink geometry, shot-origin maps, and learned danger surfaces.

## Locked Decisions

| Decision | Rationale | Alternatives Rejected |
|----------|-----------|----------------------|
| Use Python for the full pipeline | Keeps the data prep, modeling, reporting, and app stack in one language | R-only workflow, Python/R hybrid |
| Use the modern completed era: 2018-2019 through 2024-2025 | More consistent feature definitions and less era drift than going back to 2007 | Full historical window, in-progress 2025-2026 in benchmark set |
| Exclude 2025-2026 from formal training/evaluation | The season is in progress and would weaken clean temporal comparison | Using current partial season in headline metrics |
| Deliver both a benchmark repo and a client-facing app | Matches the project goal and the user’s request for strong spatial visuals | Report-only deliverable |
| Make the app spatial-first | The rink, goal, shot source, and heatmaps are the differentiating user-facing value | Metrics-first dashboard |
| Use Dash for the first app version | Fastest path from model artifacts to interactive spatial views in the same Python stack | React frontend, notebook-only visuals |
| Treat `xgboost` and `shap` as optional extras in code | Core pipeline can still run without them while the environment is unstable | Hard-failing the whole repo if those packages are missing |

## Current Repo State

### Data available

- Raw dataset present at [data/raw/shots_2018-2025.csv](/home/adam/projects/xg-puck-benchmark/data/raw/shots_2018-2025.csv)
- Windows metadata sidecar present and can be ignored:
  - [data/raw/shots_2018-2025.csv:Zone.Identifier](/home/adam/projects/xg-puck-benchmark/data/raw/shots_2018-2025.csv:Zone.Identifier)

### Implemented

- Packaging and local environment layout:
  - [pyproject.toml](/home/adam/projects/xg-puck-benchmark/pyproject.toml)
  - [configs/default.toml](/home/adam/projects/xg-puck-benchmark/configs/default.toml)
- CLI entrypoints:
  - [src/xg_benchmark/cli.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/cli.py)
- Data scraping and preparation:
  - [src/xg_benchmark/data.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/data.py)
- Benchmark training, scoring, and aggregates:
  - [src/xg_benchmark/modeling.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/modeling.py)
- Report figure generation and app payload export:
  - [src/xg_benchmark/reporting.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/reporting.py)
- Dash spatial explorer:
  - [src/xg_benchmark/app.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/app.py)
  - [src/xg_benchmark/assets/app.css](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/assets/app.css)
- Baseline tests:
  - [tests/test_data.py](/home/adam/projects/xg-puck-benchmark/tests/test_data.py)
  - [tests/test_pipeline.py](/home/adam/projects/xg-puck-benchmark/tests/test_pipeline.py)
- Setup docs:
  - [README.md](/home/adam/projects/xg-puck-benchmark/README.md)

### Verified on this machine

- `.venv` exists and the core stack is installed.
- `pytest` passes for the current baseline test suite.
- `python -m xg_benchmark --help` works.
- The raw 2018-2025 shot file has the required MoneyPuck-style columns, including:
  - season
  - playoff flag
  - goal flag
  - empty-net flags
  - adjusted coordinates
  - shot type
  - rebound/rush context
  - shooter and goalie names
  - MoneyPuck `xGoal` benchmark column

### Verified not done on this machine

- `xgboost` is **not** importable from the current `.venv`.
- `shap` is **not** importable from the current `.venv`.
- The full end-to-end training run against the real dataset has **not** been executed yet.
- The app has **not** been launched against real artifacts yet because the processed/scored outputs do not exist.

## Planned Workflow

### 1. Canonical dataset preparation

- Load the combined raw CSV from `data/raw/`.
- Normalize MoneyPuck column names into canonical internal names.
- Filter to regular-season, non-empty-net shots.
- Standardize shot coordinates to a single offensive direction.
- Compute or preserve:
  - `x`
  - `y`
  - `distance`
  - `angle`
  - `is_goal`
  - rebound/rush/faceoff indicators
  - shot type
  - strength state
  - shooter, goalie, team, opponent
  - optional MoneyPuck benchmark xG
- Save canonical shots to `data/processed/shots.parquet`.

### 2. Benchmark modeling

- Temporal split:
  - Train: 2018-2019 through 2022-2023
  - Validation: 2023-2024
  - Test: 2024-2025
- Train these models on the same feature family:
  - logistic regression
  - GAM
  - random forest
  - XGBoost
  - shallow neural net
- Compare on:
  - log-loss
  - ROC-AUC
  - Brier score
- Compare against MoneyPuck `xGoal` as an external benchmark column if present.
- Save trained artifacts and benchmark metrics to `artifacts/`.

### 3. Scoring and downstream metrics

- Load the winning trainable model.
- Score all canonical shots with predicted xG.
- Compute skater season metrics:
  - shots
  - goals
  - expected goals
  - shooting talent = goals - xG
  - shooting talent per 100 shots
- Compute goalie season metrics:
  - shots faced
  - goals against
  - expected goals against
  - GSAx = xGA - GA
  - GSAx per 100 shots faced
- Save scored shots and aggregate tables for both the app and report pipeline.

### 4. Spatial visuals and app

- Generate rink-surface predictions from the winning model over a spatial grid.
- Export:
  - scored shot table
  - surface grid parquet
  - skater aggregate parquet
  - goalie aggregate parquet
  - benchmark metrics JSON
- Serve a Dash app with:
  - season filter
  - team filter
  - shot-type filter
  - full-rink heatmap overlay
  - shot-origin scatter
  - benchmark table
  - skater and goalie metric tables

### 5. Report outputs

- Export static figures for:
  - model comparison
  - calibration curve
  - winning-model spatial surface
  - shot-origin rink map
  - SHAP importance if `shap` is installed and a tree model wins
  - skater stability
  - goalie stability

## Exact Next Steps On The New Machine

1. Clone or copy the repo and confirm [data/raw/shots_2018-2025.csv](/home/adam/projects/xg-puck-benchmark/data/raw/shots_2018-2025.csv) is present.
2. Create a fresh `uv` environment and install all dependencies, including `xgboost` and `shap`.
3. Run the preparation step against the real CSV and inspect the row count and season coverage.
4. Run the benchmark training end to end and confirm model artifacts are written.
5. Build app data and static figures.
6. Launch the Dash app and verify the rink heatmap and shot map render with real data.
7. If wanted, add an app-only 2025-2026 scoring path after the formal benchmark is stable.

## Commands To Run First

```bash
UV_CACHE_DIR=.uv-cache uv venv .venv
source .venv/bin/activate
UV_CACHE_DIR=.uv-cache uv pip install --python .venv/bin/python -e . --no-build-isolation
UV_CACHE_DIR=.uv-cache uv pip install --python .venv/bin/python xgboost shap
PYTHONPATH=src .venv/bin/python -m pytest
PYTHONPATH=src .venv/bin/python -m xg_benchmark data-prepare --config configs/default.toml
PYTHONPATH=src .venv/bin/python -m xg_benchmark train-benchmark --config configs/default.toml
PYTHONPATH=src .venv/bin/python -m xg_benchmark build-app-data --config configs/default.toml
PYTHONPATH=src .venv/bin/python -m xg_benchmark render-report-figures --config configs/default.toml
PYTHONPATH=src .venv/bin/python -m xg_benchmark app --config configs/default.toml
```

## Expected Risks / Likely Fixes

- The combined raw file may expose additional MoneyPuck naming variations not yet covered by the alias mapping in [src/xg_benchmark/data.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/data.py).
- The current regular-season and empty-net filters are written to be tolerant, but should be validated on the real prepared output.
- The current SHAP path only runs if a tree-based winner is available and the `shap` package is installed.
- The app currently consumes precomputed artifacts; it is not intended to train models live.
- `joblib` reported serial fallback on this machine due to permissions. A new machine may behave differently.

## Open Questions

- Whether to include an app-only current-season 2025-2026 tab after the main benchmark is complete.
- Whether to enrich the app beyond tables on the side panels:
  - player-specific shot maps
  - goalie-specific against maps
  - model comparison toggle on the rink itself

## Git State At Handoff

Uncommitted changes are present in this repo. Before moving machines, commit or copy the full working tree so none of the scaffolded files are lost.

At the time this handoff was written, `git status --short` showed uncommitted work in:

- [README.md](/home/adam/projects/xg-puck-benchmark/README.md)
- [configs/default.toml](/home/adam/projects/xg-puck-benchmark/configs/default.toml)
- [pyproject.toml](/home/adam/projects/xg-puck-benchmark/pyproject.toml)
- [src/xg_benchmark/cli.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/cli.py)
- [src/xg_benchmark/data.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/data.py)
- [src/xg_benchmark/modeling.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/modeling.py)
- [src/xg_benchmark/reporting.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/reporting.py)
- [src/xg_benchmark/app.py](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/app.py)
- [src/xg_benchmark/assets/app.css](/home/adam/projects/xg-puck-benchmark/src/xg_benchmark/assets/app.css)
- [tests/test_data.py](/home/adam/projects/xg-puck-benchmark/tests/test_data.py)
- [tests/test_pipeline.py](/home/adam/projects/xg-puck-benchmark/tests/test_pipeline.py)
- [AGENTS.md](/home/adam/projects/xg-puck-benchmark/AGENTS.md)
- [data/raw/shots_2018-2025.csv](/home/adam/projects/xg-puck-benchmark/data/raw/shots_2018-2025.csv)

No stashes were present when this file was created.
