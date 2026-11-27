# xg-puck-benchmark

An NHL expected-goals (xG) benchmark and rink-first spatial explorer built from MoneyPuck's public shot data. Trained across 723,634 regular-season shots from seven complete seasons (2018-19 through 2024-25), a tuned XGBoost and LightGBM ensemble beats MoneyPuck's published xG on held-out 2024-25 test log-loss using only public, team-agnostic features.

> Full technical writeup: [docs/writeup.md](docs/writeup.md) (methodology, full results, calibration analysis, and lessons learned).

<p align="center">
  <img src="docs/images/app_hero.png" alt="Rink-first xG explorer" width="840"/>
</p>

## Headline result

| Model | Val Log-Loss | Test Log-Loss | Test AUC | Test Brier |
|---|---|---|---|---|
| **GBDT Ensemble (XGB + LGBM, winner)** | **0.2180** | **0.2139** | 0.7661 | 0.0575 |
| XGBoost (tuned, this repo) | 0.2182 | **0.2139** | 0.7662 | 0.0575 |
| LightGBM (tuned, this repo) | 0.2181 | 0.2140 | 0.7657 | 0.0576 |
| MoneyPuck (external benchmark) | 0.2110 | 0.2146 | **0.7673** | **0.0574** |

On the 2024-25 held-out test set (111,255 shots), the tuned GBDT ensemble finishes 0.0007 log-loss below MoneyPuck's proprietary model (0.2139 vs. 0.2146) without using team or opponent identity features. MoneyPuck still leads on validation and holds a narrow 0.0011 edge in test AUC, while losing on test log-loss primarily because its top-danger predictions are overconfident relative to observed 2024-25 conversion rates.

## What this repo is

An end-to-end xG pipeline packaged as a Python module:

- Data preparation (`src/xg_benchmark/data.py`). Downloads and cleans MoneyPuck shot CSVs for 2018-19 through 2024-25, flips arena-adjusted coordinates consistently onto one offensive end, computes leak-free pre-shot context (48 features), and writes a canonical 723,634-row Parquet file.
- Modeling and tuning (`src/xg_benchmark/modeling.py`). Trains and compares logistic regression, a spatial GAM, a PyTorch neural network, XGBoost, LightGBM, and a validation-weighted GBDT ensemble on a strict temporal split with early stopping and GPU acceleration (with automatic CPU fallback).
- Interactive explorer (`src/xg_benchmark/app.py`). A Dash web app featuring a GPU-instanced Three.js 3D arena, a 2D Plotly heatmap with shot-type-specific danger surfaces, live filter syncing across views, tabbed model diagnostics (calibration, grouped SHAP, year-over-year stability), and click-to-filter skater and goalie leaderboards.
- Technical writeup ([docs/writeup.md](docs/writeup.md)). Full methodology, feature audits, calibration breakdown, and takeaways.

## Key findings

- Gradient boosting wins across the board. XGBoost, LightGBM, and their blend finish ahead of the PyTorch neural net, logistic regression, and the spatial GAM on every split and metric.
- Calibration matters as much as ranking. Held-out reliability curves show why public-feature GBDTs beat MoneyPuck on 2024-25 test log-loss despite trailing slightly on AUC: MoneyPuck predicts 0.308 on its highest-danger quantile bin where actual conversion is 0.215, while the ensemble predicts 0.244 against an actual 0.227.
- Explicit spatial smoothing does not beat raw coordinates in trees. A GAM with a tensor-product smooth on `(x, y)` still trails gradient-boosted trees by roughly 0.007 log-loss and 0.022 AUC on test.
- Finishing talent is noisy, and goaltending is even noisier. Across consecutive seasons from 2018-19 through 2024-25, skater GAX/100 (min 100 shots, n = 2,087 pairs) correlates at r = 0.20 year over year, while goalie GSAx/100 (min 500 shots faced, n = 327 pairs) correlates at r = 0.03.

## Live look

<p align="center">
  <img src="docs/images/rink_3d.png" alt="3D arena view" width="415"/>
  <img src="docs/images/benchmark_table.png" alt="Benchmark table" width="415"/>
</p>
<p align="center">
  <img src="docs/images/diagnostics.png" alt="Held-out calibration diagnostics" width="840"/>
</p>

## Run it locally

Requires Python 3.12+. [uv](https://github.com/astral-sh/uv) handles the environment. All modeling dependencies (including XGBoost, LightGBM, PyTorch, and SHAP) are declared in `pyproject.toml`.

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e . --no-build-isolation
```

The CLI exposes seven subcommands, one per pipeline stage:

```bash
# 1. Pull MoneyPuck CSVs (or drop them into data/raw/ manually)
python -m xg_benchmark data-download --config configs/default.toml

# 2. Clean and build the canonical Parquet dataset (723,634 shots)
python -m xg_benchmark data-prepare --config configs/default.toml

# 3. Train all benchmark model families on the temporal split
python -m xg_benchmark train-benchmark --config configs/default.toml

# 4. Run expanded GPU tuning on XGBoost + LightGBM + blend (merges into benchmark metrics)
python -m xg_benchmark tune-top --config configs/default.toml

# 5. Score all shots, build shot-type surfaces, player leaderboards, and diagnostics
python -m xg_benchmark build-app-data --config configs/default.toml

# 6. Render static report figures into figures/
python -m xg_benchmark render-report-figures --config configs/default.toml

# 7. Launch the Dash app at http://127.0.0.1:8050
python -m xg_benchmark app --config configs/default.toml
```

## How it works

### Data

- Source: [MoneyPuck.com](https://moneypuck.com/data.htm) public shot-level CSVs.
- Scope: regular-season, non-empty-net shots from 2018-19 through 2024-25 (seven complete seasons).
- Size: 723,634 shots, 6.71% goal rate.
- Split: train on 2018-2022 (498,376 shots), validate on 2023-24 (114,003), test on 2024-25 (111,255).

### Features

48 leak-free features grouped into core spatial geometry (`x`, `y`, distance, true 0-180 degree angle, behind-the-net indicator), game context (period, game clock, period time remaining, pre-shot score differential, home/away), shot context (rebound, rush, off-wing), rebound quality, pre-shot event deltas (distance, time, speed, same-team flag, `dx`/`dy`, cross-ice pass flag), shooter and team fatigue (including defender min/max/average time on ice), on-ice manpower, and five cleaned categoricals (shot type, strength state, last-event category, player position, shooter handedness).

Team and opponent codes are excluded from xG features so individual finishing and goaltending skill is not absorbed into team priors.

### Models

Each model family is tuned against 2023-24 validation log-loss (with validation early stopping for gradient boosting), then retrained on train+validation and evaluated once on the held-out 2024-25 test set.

| Model | Notes |
|---|---|
| GBDT Ensemble (winner) | Validation-weighted probability blend (0.34 XGBoost + 0.66 LightGBM). |
| XGBoost | CUDA GPU (CPU fallback), 72-candidate grid with early stopping. |
| LightGBM | OpenCL GPU (CPU fallback), 48-candidate grid with early stopping. |
| Neural Network | PyTorch MLP (384 -> 192 -> 96) with BatchNorm, GELU, dropout, AdamW, early stopping. |
| Logistic Regression | L2-regularized linear baseline. |
| GAM | `pyGAM` LogisticGAM with tensor-product smooth `te(x, y)`, distance/angle splines, and factor terms. |

### App

The Dash app (`src/xg_benchmark/app.py`) renders a Three.js 3D arena using GPU-instanced pucks (`THREE.InstancedMesh`) and an aspect-correct bilinear danger heatmap, alongside a toggleable 2D Plotly heatmap with true-scale gamma-0.4 colorbar ticks. Season, team, and shot-type filters sync live across the 3D arena, 2D heatmap, shot-type danger surfaces, and player leaderboards. Clicking any skater or goalie row filters the rink directly to that player's shots or shots faced.

## Project layout

```
xg-puck-benchmark/
├── configs/default.toml        # seasons, splits, paths, app config
├── src/xg_benchmark/
│   ├── cli.py                  # CLI entry (7 subcommands)
│   ├── config.py               # typed TOML config
│   ├── data.py                 # download, cleaning, leak-free feature extraction
│   ├── modeling.py             # model families, early-stopping tuning, blend, SHAP
│   ├── reporting.py            # static figures, shot-type surfaces, diagnostics export
│   ├── app.py                  # Dash web app + Flask filter API
│   └── assets/                 # dark-theme CSS and instanced Three.js rink
├── tests/                      # pytest unit and route tests
├── docs/
│   ├── writeup.md              # full technical writeup
│   ├── baseline_benchmark.md   # baseline results snapshot
│   ├── tuned_benchmark.md      # tuned results snapshot
│   └── images/                 # app screenshots
├── data/                       # raw CSVs and processed Parquet (gitignored)
└── artifacts/                  # trained models + app payloads (gitignored)
```

## Tests

```bash
python -m pytest
```

Tests cover coordinate sign-standardization, pre-shot score differential, behind-the-net geometry, season filtering, merged benchmark metric persistence, player/goalie aggregation, and Dash API routes.

## Tech stack

Python 3.12, pandas, NumPy, SciPy, scikit-learn, XGBoost, LightGBM, pyGAM, PyTorch, SHAP, Plotly, Dash, Three.js, PyArrow, uv.

## License

MIT.
