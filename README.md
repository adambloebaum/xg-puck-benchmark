# xg-puck-benchmark

Modern-era NHL expected-goals benchmark plus a rink-first spatial explorer built from MoneyPuck shot data.

## What this repo does

- Builds a canonical shot dataset from MoneyPuck CSVs or manually dropped files.
- Benchmarks multiple xG model families on a strict temporal split.
- Generates report-ready figures and app-ready parquet/json artifacts.
- Serves a Dash app centered on rink maps, shot-origin exploration, and learned danger surfaces.

## Current benchmark summary

The benchmark notes in [docs/baseline_benchmark.md](/home/adam/xg-puck-benchmark/docs/baseline_benchmark.md) and [docs/tuned_benchmark.md](/home/adam/xg-puck-benchmark/docs/tuned_benchmark.md) reflect the current known results.

- Data: 825,907 MoneyPuck shots across 2018-2019 through 2024-2025.
- Split: train 2018-2019 through 2022-2023, validation 2023-2024, test 2024-2025.
- Best trainable model: tuned XGBoost.
- Tuned XGBoost test log-loss: `0.2145`.
- MoneyPuck benchmark test log-loss: `0.2146`.
- MoneyPuck still leads on validation and on test ROC-AUC, but tuned XGBoost slightly edges it on test log-loss.

## Key findings from docs

- Gradient boosting is the strongest trainable family in this repo.
- Random forest was slow and underperforming enough to be removed from the active pipeline.
- The benchmark work fixed a major leak where MoneyPuck `event` had been mapped as `shot_type`; the pipeline now uses the real `shotType` values.
- Team fields were corrected from `HOME`/`AWAY` placeholders to real team abbreviations.
- Post-shot leakage fields were removed from the tuned benchmark path.

## App notes

- The benchmark table highlights the best trainable model in green and the external MoneyPuck benchmark in yellow.
- Shot type labels in the app use display formatting such as `Deflect` instead of `Defl`.
- The skater summary table presents `GAX` and `GAX/100` labels in the UI.

## Quick start

Create and activate the repo-local `uv` environment:

```bash
UV_CACHE_DIR=.uv-cache uv venv .venv
source .venv/bin/activate
UV_CACHE_DIR=.uv-cache uv pip install --python .venv/bin/python -e . --no-build-isolation
UV_CACHE_DIR=.uv-cache uv pip install --python .venv/bin/python xgboost shap
```

If you already have season CSVs, place them in `data/raw/`. Otherwise, use the downloader:

```bash
source .venv/bin/activate
PYTHONPATH=src .venv/bin/python -m xg_benchmark data-download --config configs/default.toml
PYTHONPATH=src .venv/bin/python -m xg_benchmark data-prepare --config configs/default.toml
PYTHONPATH=src .venv/bin/python -m xg_benchmark train-benchmark --config configs/default.toml
PYTHONPATH=src .venv/bin/python -m xg_benchmark build-app-data --config configs/default.toml
PYTHONPATH=src .venv/bin/python -m xg_benchmark render-report-figures --config configs/default.toml
PYTHONPATH=src .venv/bin/python -m xg_benchmark app --config configs/default.toml
```

## Project layout

- `configs/default.toml`: default seasons, paths, and model settings.
- `src/xg_benchmark/`: package code for data prep, training, reporting, and the app.
- `src/xg_benchmark/assets/`: Dash app CSS and static assets.
- `data/raw/`: raw MoneyPuck season CSVs.
- `data/processed/`: canonical parquet datasets and scored outputs.
- `artifacts/`: trained models, metrics tables, app payloads, and exported summaries.
- `docs/`: benchmark writeups and result snapshots.

## Data workflow

The repo supports both of these paths:

1. `data-download`: scrape the MoneyPuck catalog and download the configured seasons.
2. Manual drop-in: place season CSVs in `data/raw/` and skip directly to `data-prepare`.

The formal benchmark window is the completed 2018-2019 through 2024-2025 seasons. The in-progress 2025-2026 season is intentionally excluded from formal model selection and evaluation.

## Tests

```bash
source .venv/bin/activate
PYTHONPATH=src .venv/bin/python -m pytest
```
