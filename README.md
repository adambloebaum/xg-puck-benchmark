# xg-puck-benchmark

An NHL expected-goals (xG) benchmark and rink-first spatial explorer, built from MoneyPuck's public shot data. Six models trained on 825,907 shots across seven seasons. A tuned XGBoost beats MoneyPuck's own published xG on test log-loss using only public features.

> **📄 Full technical writeup: [docs/writeup.md](docs/writeup.md)** — methodology, full results, three questions the benchmark answers, and lessons learned.

<p align="center">
  <img src="docs/images/app_hero.png" alt="Rink-first xG explorer" width="820"/>
</p>

## Headline result

| Model | Val Log-Loss | Test Log-Loss | Test AUC |
|---|---|---|---|
| **XGBoost (tuned, this repo)** | 0.2183 | **0.2145** | 0.7640 |
| MoneyPuck (external benchmark) | 0.2110 | 0.2146 | 0.7673 |

On the 2024–25 held-out test set, a tuned XGBoost trained on public features edges MoneyPuck's proprietary model on log-loss (0.2145 vs. 0.2146). MoneyPuck still leads on validation and on AUC, almost certainly because they have access to tracking data and private game-state features that aren't in the public CSVs.

## What this repo is

An end-to-end xG pipeline packaged as a Python module.

- Data. Downloads and cleans MoneyPuck shot CSVs from 2018–19 through 2024–25. Standardizes coordinates, derives features, and produces a canonical 825K-row Parquet file.
- Modeling. Trains six model families (logistic regression, GAM, random forest, XGBoost, LightGBM, PyTorch neural net) on identical features with a strict temporal train/validation/test split. XGBoost and LightGBM run on GPU.
- App. A Dash web application with a 3D rink view (Three.js), a 2D heatmap, shot scatter overlay, benchmark table, and player leaderboards (shooting talent and Goals Saved Above Expected).
- **Writeup. A technical breakdown of methodology and findings lives in [docs/writeup.md](docs/writeup.md).**

## Key findings

- Gradient boosting is the right pick for this problem. XGBoost and LightGBM finish ahead of the neural network, the GAM, logistic regression, and random forest on every metric tested.
- A tuned public-data model matches MoneyPuck on test log-loss. Expanding the feature set from 13 to 39 variables (pre-shot event context, rebound quality, fatigue, on-ice personnel) does most of the work. Hyperparameter tuning on top of that is worth a small additional gain.
- Explicit spatial smoothing doesn't help. A GAM with a tensor-product smooth on (x, y) loses to tree-based models that just take raw coordinates. Recursive axis-aligned splits recover spatial structure well enough.

## Live look

<p align="center">
  <img src="docs/images/rink_3d.png" alt="3D arena view" width="400"/>
  <img src="docs/images/benchmark_table.png" alt="Benchmark table" width="400"/>
</p>

## Run it locally

Requires Python 3.12. [uv](https://github.com/astral-sh/uv) handles the environment.

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e . --no-build-isolation
uv pip install xgboost lightgbm shap
```

The CLI exposes seven subcommands, one per pipeline stage:

```bash
# 1. Pull MoneyPuck CSVs (or drop them into data/raw/ manually)
python -m xg_benchmark data-download --config configs/default.toml

# 2. Clean and build the canonical Parquet dataset
python -m xg_benchmark data-prepare --config configs/default.toml

# 3. Train all six model families on a temporal split
python -m xg_benchmark train-benchmark --config configs/default.toml

# 4. Tune the top two (XGBoost + LightGBM) on GPU
python -m xg_benchmark tune-top --config configs/default.toml

# 5. Score all shots and aggregate player metrics
python -m xg_benchmark build-app-data --config configs/default.toml

# 6. Render static report figures
python -m xg_benchmark render-report-figures --config configs/default.toml

# 7. Launch the Dash app at http://127.0.0.1:8050
python -m xg_benchmark app --config configs/default.toml
```

## How it works

### Data

- Source: [MoneyPuck.com](https://moneypuck.com/data.htm) shot-level CSVs, public.
- Scope: regular-season, non-empty-net shots, 2018–19 through 2024–25.
- Size: 825,907 shots, ~7.0% goal rate.
- Split: train on 2018–2022 (498K shots), validate on 2023–24 (114K), test on 2024–25 (111K).

### Features

39 variables grouped into core spatial (x, y, distance, angle), game context (period, score differential, home/away), shot context (rebound, rush, off-wing), rebound quality, pre-shot event context, fatigue and timing, on-ice personnel, and eight categoricals (shot type, strength state, teams, last-event metadata, handedness).

### Models

Each family is tuned against the validation set for log-loss, then retrained on train+validation and evaluated once on test.

| Model | Notes |
|---|---|
| Logistic Regression | L2-regularized baseline. |
| GAM | `pyGAM` with a tensor-product smooth `te(x, y)`, splines on distance and angle, factor terms on categoricals. |
| Random Forest | 300 trees, tuned depth and leaf size. Dropped from the tuned pipeline; too slow for the performance. |
| XGBoost | CUDA GPU, 72-candidate tuned grid. Winner. |
| LightGBM | OpenCL GPU, 72-candidate tuned grid. |
| Neural Network | Custom PyTorch MLP (256 → 128 → 64) with BatchNorm, GELU, AdamW, ReduceLROnPlateau, early stopping. |

### App

The Dash app (`src/xg_benchmark/app.py`) presents a 3D rink via embedded Three.js, a 2D heatmap via Plotly, a benchmark table highlighting the winning model and the MoneyPuck reference, and per-season leaderboards for skaters and goalies. A power-law color scale (gamma = 0.4) stretches the xG palette so spatial danger patterns stay legible despite the 7% base rate.

## Project layout

```
xg-puck-benchmark/
├── configs/default.toml        # seasons, splits, paths, model grids
├── src/xg_benchmark/
│   ├── cli.py                  # CLI entry (7 subcommands)
│   ├── config.py               # typed TOML config
│   ├── data.py                 # download, normalize, feature extraction
│   ├── modeling.py             # 6 model families + training/tuning
│   ├── reporting.py            # report figures + app data export
│   ├── app.py                  # Dash web app
│   └── assets/                 # CSS and Three.js rink
├── tests/                      # pytest unit tests
├── docs/
│   ├── writeup.md              # technical writeup
│   ├── baseline_benchmark.md   # baseline results snapshot
│   └── tuned_benchmark.md      # tuned results snapshot
├── data/                       # raw CSVs and processed Parquet (gitignored)
└── artifacts/                  # trained models + app payloads (gitignored)
```

## Tests

```bash
python -m pytest
```

Tests cover coordinate standardization, season-aware temporal splitting, and player-level aggregation.

## Tech stack

Python 3.12, pandas, NumPy, scikit-learn, XGBoost, LightGBM, pyGAM, PyTorch, SHAP, Plotly, Dash, Three.js, PyArrow, uv.

## License

MIT.
