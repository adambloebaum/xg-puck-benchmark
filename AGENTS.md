# AGENTS.md

Instructions for coding agents working on this repo. Keep this file current when behavior or structure changes.

## Project

NHL expected-goals benchmark plus a rink-first Dash explorer, built from MoneyPuck's public shot data. Two primary deliverables:

1. A defensible benchmark across six xG model families on a strict temporal split.
2. A user-facing spatial app with rink geometry, shot-origin maps, learned danger surfaces, and model benchmark context.

The public-facing technical writeup is `docs/writeup.md`. The public landing is `README.md`. Portfolio viewers are expected to read those two files first.

## Locked decisions

| Decision | Rationale |
|----------|-----------|
| Python for the full stack | Keeps prep, modeling, reporting, and app code in one environment. |
| Benchmark window is 2018–19 through 2024–25 | Modern tracking era, consistent feature availability, large enough sample. |
| Exclude 2025–26 from formal benchmarking | Season is in progress; would weaken clean temporal evaluation. |
| Both benchmark and app are first-class deliverables | Benchmark gives the result, app is how the result gets explored. |
| App is spatial-first | The rink and heatmap view is the main differentiator; metrics tables are secondary. |
| Dash for the app | Fastest path from Python artifacts to an interactive interface. |
| XGBoost, LightGBM, PyTorch, SHAP are hard deps | Used by the winning models and the tree-importance analysis. |

## Current state

### Source files

- `pyproject.toml`
- `configs/default.toml`
- `src/xg_benchmark/cli.py`
- `src/xg_benchmark/config.py`
- `src/xg_benchmark/data.py`
- `src/xg_benchmark/modeling.py`
- `src/xg_benchmark/reporting.py`
- `src/xg_benchmark/app.py`
- `src/xg_benchmark/assets/app.css`
- `src/xg_benchmark/assets/rink3d.html`
- `tests/test_data.py`
- `tests/test_pipeline.py`

### Docs

- `README.md` — public landing, portfolio-oriented.
- `docs/writeup.md` — full technical writeup, portfolio-oriented.
- `docs/baseline_benchmark.md` — baseline benchmark results snapshot.
- `docs/tuned_benchmark.md` — tuned benchmark results snapshot.
- `docs/images/` — screenshots referenced by the README and writeup.

### Raw and prepared data

- `data/raw/shots_2018-2024.csv`
- `data/raw/shots_2025.csv`
- `data/processed/shots.parquet`
- `data/processed/shots_metadata.json`

Both raw files are MoneyPuck-style shot CSVs. The processed Parquet is the canonical cleaned dataset used for all training, scoring, and app generation.

### Verified environment

- Local `uv` environment at `.venv`.
- GPU-enabled XGBoost (`device="cuda"`) and LightGBM (`device="gpu"`) in the tuned path.
- PyTorch with CUDA used for the neural network.
- `pytest` passes locally.
- `python -m xg_benchmark --help` works.

## Benchmark results to trust

Use `docs/baseline_benchmark.md` and `docs/tuned_benchmark.md` as the canonical numbers unless the training code is rerun and those files are updated.

Headline numbers:

- Dataset: 825,907 shots (2018–19 through 2024–25).
- Split: 498,376 train / 114,003 val / 111,255 test.
- MoneyPuck test log-loss: 0.2146, test AUC 0.7673.
- Tuned XGBoost test log-loss: **0.2145**, test AUC 0.7640. Wins on log-loss, trails on AUC.
- Gradient boosting (XGBoost, LightGBM) is the strongest trainable family. Random forest was dropped from the tuned path for runtime reasons.

## Model families (current)

1. Logistic regression — L2-regularized, sklearn.
2. GAM — custom `SpatialGamModel` wrapping pyGAM's `LogisticGAM` with a tensor-product smooth `te(x, y)`, splines on distance and angle, factor terms on categoricals. 13-feature subset.
3. Random forest — baseline only, dropped from tuned pipeline.
4. XGBoost — CUDA GPU, 72-candidate tuned grid. Winner.
5. LightGBM — OpenCL GPU, 72-candidate tuned grid.
6. Neural network — PyTorch `TorchClassifier` with hidden sizes (256, 128, 64), BatchNorm, GELU, dropout, AdamW, ReduceLROnPlateau, early stopping. Trained on GPU.

## Data prep invariants

These are settled. Don't re-litigate without explicit instruction.

- `shot_type` maps to MoneyPuck's `shotType` (shooting mechanic), not `event`.
- Team codes are real NHL abbreviations (`teamCode`), not `HOME`/`AWAY` placeholders.
- Post-shot outcome fields are excluded from the feature set.
- Coordinates are standardized so the offensive end is always positive-x (0–89 ft).
- Empty-net shots and playoff games are filtered out.

## App state to preserve

- Spatial-first layout (rink above tables).
- Benchmark table highlights the winning trainable model row in green.
- MoneyPuck benchmark row is highlighted yellow.
- Shot type labels are display-cased (`Wrist`, not `WRIST`; `Deflect`, not `Defl`).
- Skater leaderboard uses `GAX` / `GAX/100`; goalie leaderboard uses `GSAx` / `GSAx/100`.
- Rink color scale uses gamma = 0.4 to stretch low-xG regions toward warmer colors.
- 3D Three.js rink view is default; 2D Plotly heatmap is a toggle.

## Data / modeling workflow

1. **Preparation.** Load raw MoneyPuck CSVs, normalize variant column names, filter to regular-season and non-empty-net, standardize coordinates, derive 39 features, write Parquet.
2. **Split.** Train 2018–2022, validate 2023–24, test 2024–25.
3. **Benchmark.** Train all six families with moderate hyperparameter grids. Pick winner per family on validation log-loss.
4. **Tune.** Retrain the top two families (XGBoost, LightGBM) with 72-candidate grids on GPU.
5. **Score.** Run the winning model over every shot. Aggregate skater and goalie metrics.
6. **Export.** Artifacts to `artifacts/`, static figures to `figures/`, app payload to `artifacts/app/`.
7. **Serve.** Dash app reads the app payload.

## CLI

```bash
python -m xg_benchmark data-download --config configs/default.toml
python -m xg_benchmark data-prepare --config configs/default.toml
python -m xg_benchmark train-benchmark --config configs/default.toml
python -m xg_benchmark tune-top --config configs/default.toml
python -m xg_benchmark build-app-data --config configs/default.toml
python -m xg_benchmark render-report-figures --config configs/default.toml
python -m xg_benchmark app --config configs/default.toml
```

Also exposed as the `xg-benchmark` console script after `pip install -e .`.

## Recommended local setup

```bash
UV_CACHE_DIR=.uv-cache uv venv .venv
source .venv/bin/activate
UV_CACHE_DIR=.uv-cache uv pip install --python .venv/bin/python -e . --no-build-isolation
python -m pytest
```

## Risks to be aware of

- Full benchmark runs can use substantial memory, especially the GAM and random forest. The tuning pass needs a GPU.
- GPU-backed training behavior may differ by machine and driver setup. If XGBoost or LightGBM raise device errors, fall back to CPU device rather than skipping tuning.
- If benchmark numbers drift materially from the docs, check for feature leakage, split drift, or package-version differences before assuming a real model improvement.
- `joblib` parallel behavior varies by machine. Scikit-learn fits can behave differently in restricted permission environments.

## Open questions

- Whether to add an app-only 2025–26 current-season scoring view once the formal benchmark window is stable.
- Whether to extend the app with player-specific shot maps, goalie-against maps, or side-by-side model surface comparison.
- Whether tracking-data integration (when feasible) should ship as a separate `xg_benchmark_tracking` package or as a feature-flag on the existing pipeline.

## Handoff notes

- The repo may have local in-progress changes unrelated to a given task. Don't revert user work unless asked.
- Trust the files under `docs/` for the current benchmark summary before relying on stale notes.
- Portfolio-facing prose (README, `docs/writeup.md`) should stay in a plain, human voice. If you touch those files, avoid AI-style phrasing (em dashes, bolded inline list headers, "landscape / testament / underscores," rule-of-three stacks).
