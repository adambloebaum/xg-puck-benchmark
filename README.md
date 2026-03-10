# xg-puck-benchmark

Modern-era NHL expected goals benchmark plus a rink-first spatial explorer.

## What this repo does

- Builds a canonical shot dataset from MoneyPuck CSVs or manually dropped files.
- Trains and evaluates five xG model families on a strict temporal split.
- Generates report-ready figures and app-ready parquet/json artifacts.
- Serves a Dash app centered on rink maps, heatmaps, and shot-origin exploration.

## Quick start

Create and activate the repo-local `uv` environment:

```bash
UV_CACHE_DIR=.uv-cache uv venv .venv
source .venv/bin/activate
UV_CACHE_DIR=.uv-cache uv pip install --python .venv/bin/python -e .
```

If you already have season CSVs, drop them into `data/raw/`. Otherwise, use the downloader:

```bash
source .venv/bin/activate
python -m xg_benchmark data-download --config configs/default.toml
python -m xg_benchmark data-prepare --config configs/default.toml
python -m xg_benchmark train-benchmark --config configs/default.toml
python -m xg_benchmark build-app-data --config configs/default.toml
python -m xg_benchmark render-report-figures --config configs/default.toml
python -m xg_benchmark app --config configs/default.toml
```

## Project layout

- `configs/default.toml`: default seasons, paths, and model settings.
- `src/xg_benchmark/`: package code for data prep, training, reporting, and the app.
- `data/raw/`: raw MoneyPuck season CSVs.
- `data/processed/`: canonical parquet datasets and scored outputs.
- `artifacts/`: trained models, metrics tables, and app payloads.
- `figures/`: exported static figures for the report.

## Data workflow

The repo supports both of these paths:

1. `data-download`: scrape the MoneyPuck data catalog, discover shot CSVs, and download the seasons configured in `configs/default.toml`.
2. Manual drop-in: place season CSVs in `data/raw/` and skip directly to `data-prepare`.

The default benchmark window is the completed 2018-2019 through 2024-2025 seasons. The in-progress 2025-2026 season is intentionally excluded from formal model selection and evaluation.

## Tests

```bash
source .venv/bin/activate
python -m pytest
```
