# AGENTS.md

Instructions for coding agents working on this repo. Keep this file current when behavior or structure changes.

## Project

NHL expected-goals benchmark plus a rink-first Dash explorer, built from MoneyPuck's public shot data. Two primary deliverables:

1. A defensible, leak-free benchmark across six xG model families on a strict temporal split.
2. A user-facing spatial app with 3D/2D rink geometry, shot-origin maps, shot-type-specific danger surfaces, held-out diagnostics, and interactive player leaderboards.

The public-facing technical writeup is `docs/writeup.md`. The public landing is `README.md`. Portfolio viewers are expected to read those two files first.

## Locked decisions

| Decision | Rationale |
|----------|-----------|
| Python for the full stack | Keeps prep, modeling, reporting, and app code in one environment. |
| Benchmark window is 2018–19 through 2024–25 | Modern tracking era, consistent arena-adjusted coordinates, seven complete regular seasons. |
| Exclude 2025–26 from formal benchmarking (and default app view) | Partial snapshot lacks MoneyPuck arena adjustments (`arenaAdjustedXCordABS == xCordAdjusted`), causing +12.4% xG over-prediction and distorted goalie GSAx. Controlled by `include_current_season_for_app = false`. |
| Both benchmark and app are first-class deliverables | Benchmark gives the result, app is how the result gets explored. |
| App is spatial-first | The rink and heatmap view is the main differentiator; diagnostics and leaderboards sit below. |
| Dash for the app | Fastest path from Python artifacts to an interactive interface. |
| XGBoost, LightGBM, PyTorch, SHAP are hard deps | Used by the winning models and grouped TreeSHAP analysis. |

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
- `docs/images/` — screenshots referenced by the README and writeup (`app_hero.png`, `rink_3d.png`, `benchmark_table.png`, `diagnostics.png`).

### Raw and prepared data

- `data/raw/shots_2018.csv` through `data/raw/shots_2025.csv`
- `data/processed/shots.parquet` (723,634 rows, 2018–2024 regular seasons)
- `data/processed/shots_metadata.json`
- `data/processed/shots_scored.parquet`

### Verified environment

- Local `uv` environment at `.venv`.
- GPU-enabled XGBoost (`device="cuda"`) and LightGBM (`device="gpu"`) with automatic CPU fallback (`_detect_xgb_device` / `_detect_lgbm_device`).
- PyTorch with CUDA used for the neural network (CPU fallback supported).
- `pytest` passes locally (5 tests covering data prep, leak exclusions, metric merging, player aggregation, and Dash routes).
- `python -m xg_benchmark --help` works.

## Benchmark results to trust

Use `docs/baseline_benchmark.md` and `docs/tuned_benchmark.md` (and `artifacts/benchmark_metrics.json`) as the canonical numbers unless the training code is rerun and those files are updated.

Headline numbers (48 clean, team-agnostic features):

- Dataset: 723,634 shots (2018–19 through 2024–25, 6.71% goal rate).
- Split: 498,376 train (2018–22) / 114,003 val (2023–24) / 111,255 test (2024–25).
- MoneyPuck test log-loss: 0.2146, test AUC 0.7673, test Brier 0.0574.
- **GBDT Ensemble (0.34 XGB + 0.66 LGBM, winner by val log-loss)**: val log-loss **0.2180**, test log-loss **0.2139** (`0.21388`), test AUC 0.7661, test Brier 0.0575.
- **Tuned XGBoost**: val log-loss 0.2182, test log-loss **0.2139** (`0.21386`), test AUC **0.7662**, test Brier 0.0575.
- **Tuned LightGBM**: val log-loss 0.2181, test log-loss 0.2140, test AUC 0.7657, test Brier 0.0576.
- Gradient boosting (XGBoost, LightGBM, and their blend) is the strongest trainable family by a wide margin. Random forest was retired from the pipeline for runtime reasons.

## Model families (current)

1. Logistic regression — L2-regularized, sklearn.
2. GAM — custom `SpatialGamModel` wrapping pyGAM's `LogisticGAM` with `te(x, y)`, splines on distance/angle/score_diff/timing, factor terms on categoricals (14-feature subset).
3. XGBoost — CUDA GPU (CPU fallback), early stopping, 72-candidate tuned grid, CPU inference after fit.
4. LightGBM — OpenCL GPU (CPU fallback), early stopping, 48-candidate tuned grid.
5. GBDT Ensemble (`BlendClassifier`) — validation-weighted blend of XGBoost + LightGBM. Winner.
6. Neural network — PyTorch `TorchClassifier` with BatchNorm, GELU, dropout, AdamW, ReduceLROnPlateau, early stopping.

## Data prep invariants

These are settled. Don't re-litigate without explicit instruction.

- `shot_type` maps to MoneyPuck's `shotType` (shooting mechanic), not `event`.
- Team codes are real NHL abbreviations (`teamCode`), not `HOME`/`AWAY` placeholders.
- `team` and `opponent` are kept in the Parquet for app filtering, but excluded from xG model features so shooter/goalie talent is not absorbed into team priors.
- Post-shot outcome fields are excluded (`shotWasOnGoal`, `shotGeneratedRebound`, `shotGoalieFroze`, and **`homePenalty1TimeLeft`/`awayPenalty1TimeLeft`** which zero out immediately on PP goals).
- Coordinates are arena-adjusted and sign-standardized by flipping `arenaAdjustedYCord` whenever `arenaAdjustedXCord < 0` (NOT `xCordAdjusted < 0`, which is already >= 0).
- `score_diff` is computed from pre-shot `homeTeamGoals` / `awayTeamGoals` and `isHomeTeam`.
- Behind-the-net shots (`x > 89`) keep exact `arctan2(|y|, 89 - x)` angles (90–180 deg) plus `is_behind_net`.
- Empty-net shots and playoff games are filtered out.
- Player and goalie aggregations group by stable `player_id` / `goalie_id` and exclude `"Unknown"` goalies.

## App state to preserve

- Spatial-first layout (3D/2D rink above benchmark table, diagnostics tabs, and leaderboards).
- 3D Three.js rink (`assets/rink3d.html`) uses GPU-instanced meshes (`THREE.InstancedMesh`), aspect-correct bilinear heatmap, dedicated hover ring, and live `postMessage` filter bridge to `/api/rink-data-filtered`.
- 2D Plotly heatmap switches surfaces by selected shot type and displays true-scale xG ticks on the gamma = 0.4 colorbar.
- Benchmark table tags the winning trainable model with `👑` and MoneyPuck with `💰`, formatted to 4 decimal places.
- Diagnostics panel provides Calibration (2024–25 held-out), grouped SHAP Drivers, and consecutive-season YoY Stability tabs from `artifacts/app/diagnostics.json`.
- Skater (`GAX` / `GAX/100`) and Goalie (`GSAx` / `GSAx/100`) leaderboards react to Season/Team filters, support minimum-shot thresholds and native sorting, and click-to-filter the 3D/2D rink.
- Dash 4 `dcc.Dropdown` components are dark-themed via `--Dash-*` root CSS variables and `.dash-dropdown-*` overrides in `assets/app.css`.

## Data / modeling workflow

1. **Preparation.** Load raw MoneyPuck CSVs (respecting `include_current_season_for_app`), filter regular-season non-empty-net, standardize coordinates, derive 48 leak-free features, write Parquet + metadata.
2. **Split.** Train 2018–2022, validate 2023–24, test 2024–25.
3. **Benchmark.** Train all families with pre-transformed matrices and early stopping; pick winner on validation log-loss.
4. **Tune.** Retrain XGBoost (72 cands) and LightGBM (48 cands) + validation-weighted blend on GPU; merge rows into `benchmark_metrics.parquet`/`.json` via `save_model_artifacts(..., merge=True)`.
5. **Score.** Run the winning model over every shot; aggregate skater/goalie metrics by ID; build per-shot-type danger surfaces and `diagnostics.json`.
6. **Export.** Artifacts to `artifacts/`, static figures to `figures/`, app payload to `artifacts/app/`.
7. **Serve.** Dash app reads `artifacts/app/`.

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

- Full benchmark runs can use substantial memory, especially `pyGAM` (CPU, ~400s). The tuning pass is fastest on GPU but automatically falls back to CPU if CUDA/OpenCL is unavailable.
- If benchmark numbers drift materially from the docs, check for feature leakage (especially post-goal state columns like penalty clocks or post-shot outcomes) before assuming a real model improvement.
- When scoring any new/in-progress season from MoneyPuck, verify whether `arenaAdjustedXCordABS` differs from `xCordAdjusted`; un-adjusted coordinates shift mean shot distance ~1.8 ft closer and inflate predicted xG.

## Handoff notes

- The repo may have local in-progress changes unrelated to a given task. Don't revert user work unless asked.
- Trust `docs/tuned_benchmark.md` and `artifacts/benchmark_metrics.json` for current numbers.
- Portfolio-facing prose (`README.md`, `docs/writeup.md`) should stay in a plain, human voice. Avoid AI-style phrasing (em dashes, bolded inline list headers, "landscape / testament / underscores," rule-of-three stacks).
