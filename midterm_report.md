# ISyE 7406 -- Data Mining & Statistical Learning

# Midterm Report: Building and Comparing Expected Goals (xG) Models in the NHL

**Author:** Adam Bloebaum (xxx), abloebaum3@gatech.edu

**Date:** March 29, 2026

**Course:** ISyE 7406 -- Data Mining & Statistical Learning, Georgia Institute of Technology

---

## 1. Introduction

Expected goals (xG) is among the most important advanced metrics in ice hockey. It estimates the probability that a given shot attempt will result in a goal, based on contextual information about the shot. Teams, broadcasters, and analysts all use xG models, yet there is no single standard---different implementations vary in features, modeling choices, and predictive performance. This creates an opportunity to systematically benchmark several statistical learning methods on identical data and feature sets, and to determine which approaches best capture what makes a shot dangerous.

This project builds xG models from scratch using publicly available NHL shot-level data spanning seven seasons (2018--2024). The task is framed as binary classification: goal versus no goal. Five modeling families are compared---logistic regression, generalized additive models (GAMs), random forests, gradient-boosted trees (XGBoost), and a shallow neural network---evaluated on log-loss, AUC-ROC, and calibration. Beyond overall model comparison, the project investigates two deeper questions:

1. **Spatial modeling:** Does explicitly modeling shot location with smooth spatial basis functions (as in GAMs) improve performance compared to letting tree-based models learn coordinate splits on their own?
2. **Downstream stability:** Can the best model produce stable player-level metrics---shooting talent for skaters and goals saved above expected (GSAx) for goaltenders---that persist across seasons?

In addition, a web-based spatial explorer built with Plotly Dash allows interactive investigation of the learned goal-probability surfaces, shot origins, and player outcomes.

**Midterm status.** At this stage, the full data pipeline, feature engineering, model architectures, and interactive application have been implemented and tested. Data has been downloaded, cleaned, and consolidated into a canonical dataset of 786,244 shots. The modeling code with hyperparameter search is complete. Remaining work focuses on executing the full training benchmark on a compute server, optimizing model performance, and polishing the web application frontend. Preliminary results are not yet available because training was interrupted by memory constraints on the development machine and is being moved to a more capable server.

---

## 2. Data Source

### 2.1 Source and Scope

The primary dataset comes from MoneyPuck.com ([https://moneypuck.com/data.htm](https://moneypuck.com/data.htm)), a publicly available repository of NHL shot-level data. The raw data is distributed as CSV files organized by season and is freely downloadable without authentication.

The project focuses on **regular-season, non-empty-net shots** from the **2018--19 through 2024--25** seasons. This seven-season window was chosen to balance sample size with data consistency---the modern NHL tracking era provides richer and more reliable spatial data than earlier seasons. The 2025--26 (current) season is excluded from formal benchmarking to avoid evaluating on an incomplete campaign.

### 2.2 Dataset Summary

After downloading, normalizing, filtering, and consolidating the raw CSVs, the canonical dataset contains:

| Statistic | Value |
|---|---|
| Total shots | 786,244 |
| Seasons | 7 (2018--2024 start years) |
| Overall goal rate | 7.01% |
| Raw file size | ~494 MB (CSV) |
| Processed file size | ~12 MB (Parquet) |

The low base rate of 7% makes this a moderately imbalanced binary classification problem---most shots do not result in goals. This is an important consideration for model evaluation: a naive classifier that always predicts "no goal" would achieve 93% accuracy but would be useless for analytics.

### 2.3 Feature Set

Each shot is described by 13 features drawn from two groups:

**Numeric features (9):**

| Feature | Description |
|---|---|
| `x` | Horizontal rink coordinate (0--89 ft from center ice, standardized to offensive direction) |
| `y` | Lateral rink coordinate (width, +/-42.5 ft from center line) |
| `distance` | Euclidean distance from the goal line |
| `angle` | Angle to the net (0--180 degrees) |
| `period` | Game period (1, 2, 3, or overtime) |
| `score_diff` | Score differential at time of shot |
| `is_rebound` | Binary indicator: shot followed a save |
| `is_rush` | Binary indicator: shot on a rush attempt |
| `is_faceoff_play` | Binary indicator: shot off a faceoff |

**Categorical features (4):**

| Feature | Description |
|---|---|
| `shot_type` | Wrist, slap, snap, backhand, tip, deflection, wrap-around |
| `strength_state` | Manpower situation (5v5, 5v4, 4v5, etc.) |
| `team` | Shooting team |
| `opponent` | Defending team |

Additionally, the MoneyPuck dataset includes a pre-computed `xGoal` column from MoneyPuck's own model, which serves as an external benchmark for comparison.

### 2.4 Data Preparation

The data preparation pipeline performs several steps to ensure consistency across seasons:

1. **Column normalization.** MoneyPuck's column naming has changed across seasons. An alias dictionary maps over 40 variant names (e.g., `xCordAdjusted`, `xCoordAdjusted`, `xCoord`) to canonical names.
2. **Filtering.** Only regular-season games are retained. Empty-net shots are excluded because they represent a fundamentally different scoring context.
3. **Coordinate standardization.** All shot coordinates are reflected so that the offensive end is always in the positive-x direction (0--89 ft). This ensures that the model sees a consistent half-rink view regardless of which end of the ice the shot was taken from.
4. **Derived features.** Distance from the net and angle to the net are computed from the standardized (x, y) coordinates when not already present in the raw data.
5. **Type coercion.** Boolean flags (`is_rebound`, `is_rush`, `is_faceoff_play`) are standardized from a variety of string encodings ("1", "true", "yes") to integer 0/1. Missing categorical values are filled with "Unknown."
6. **Output format.** The cleaned data is stored as a single Parquet file for efficient downstream access.

---

## 3. Proposed Methodology

### 3.1 Temporal Train/Validation/Test Split

Because NHL data has natural temporal structure (player rosters, rule changes, and playing styles evolve across seasons), a temporal split is used rather than random cross-validation:

| Split | Seasons | Approximate Size |
|---|---|---|
| Train | 2018--2022 (5 seasons) | ~550,000 shots |
| Validation | 2023 | ~114,000 shots |
| Test | 2024 | ~122,000 shots |

The validation set is used for hyperparameter selection (minimizing log-loss). After the best hyperparameters are identified for each model family, the winning configuration is retrained on the combined train + validation data and evaluated once on the held-out test set. This protocol avoids information leakage from future seasons into training and provides a realistic estimate of how well the model generalizes to new data.

### 3.2 Model Families

Five modeling approaches are compared on the same feature set and evaluation framework:

**1. Logistic Regression (baseline).** A regularized linear model with L2 penalty. This establishes a floor for performance and provides an interpretable baseline. Numeric features are standardized; categorical features are one-hot encoded. Hyperparameter search over regularization strength C in {0.5, 1.0, 2.0}.

**2. Generalized Additive Model (GAM).** A custom `SpatialGamModel` class wraps the `pyGAM` library's `LogisticGAM`. The key design choice is a *tensor product smooth* `te(x, y)` on the two spatial coordinates, which captures the joint nonlinear surface of goal probability across the rink without requiring the model to rely solely on marginal effects. Thin-plate splines are used for distance and angle; factor terms handle categorical features. This directly addresses Research Question 2---whether explicit spatial smoothness improves prediction over raw coordinate inputs.

**3. Random Forest.** An ensemble of 300 decision trees that can capture complex feature interactions without explicit specification. Hyperparameter search over max depth {12, 16} and minimum samples per leaf {3, 5}.

**4. Gradient-Boosted Trees (XGBoost).** The current state of the art for tabular classification. Uses 350 boosting rounds with subsampling (90%) and column subsampling (90%) for regularization. Hyperparameter search over max depth {4, 5} and learning rate {0.03, 0.05}.

**5. Shallow Neural Network.** A two-layer feedforward network (`MLPClassifier`) to assess whether additional flexibility improves performance beyond the tree-based models. Hyperparameter search over hidden layer sizes {(96, 48), (128, 64)} and L2 regularization strength {1e-4, 1e-3}. Early stopping is used to prevent overfitting.

### 3.3 Preprocessing

For the scikit-learn-based models (logistic regression, random forest, neural network, XGBoost), a `ColumnTransformer` pipeline handles preprocessing:
- **Numeric features:** median imputation followed by standard scaling.
- **Categorical features:** mode imputation followed by one-hot encoding (with unknown-category handling).

The GAM uses ordinal encoding for categorical features, as required by the `pyGAM` API.

### 3.4 Evaluation Metrics

Models are compared on three metrics:

| Metric | Purpose |
|---|---|
| **Log-loss** (primary) | Measures the quality of predicted probabilities. The primary selection criterion for hyperparameters. |
| **AUC-ROC** | Measures discrimination: how well the model separates goals from non-goals, regardless of calibration. |
| **Brier score** | A combined measure of calibration and discrimination. |

Additionally, **calibration curves** (reliability diagrams) will be generated to visually assess whether a model that predicts, say, a 10% chance of scoring is correct roughly 10% of the time. **SHAP feature attribution** will be applied to the tree-based models (random forest and XGBoost) to identify which shot characteristics contribute most to goal probability.

### 3.5 External Benchmark

MoneyPuck provides its own pre-computed xG values in the raw data. These are evaluated on the same validation and test sets as the trained models, providing a reference point from an established public model. This allows us to assess whether our models are competitive with existing industry implementations.

### 3.6 Downstream Metrics

Using the winning model, two player-level metrics are computed:

- **Shooting talent** (skaters): Goals minus expected goals (G - xG). A per-100-shot rate is also computed. Positive values indicate a player who finishes above expectation.
- **Goals Saved Above Expected (GSAx)** (goalies): Expected goals against minus actual goals against (xGA - GA). Positive values indicate a goalie who stops more than expected.

Season-to-season stability of these metrics will be evaluated to determine whether the xG model captures a persistent skill signal.

---

## 4. Analysis and Preliminary Results

### 4.1 Pipeline Implementation Status

The complete end-to-end pipeline has been implemented as a Python package (`xg_benchmark`) with six CLI commands:

| Command | Status | Description |
|---|---|---|
| `data-download` | Complete | Scrapes MoneyPuck catalog, discovers and downloads shot CSVs |
| `data-prepare` | Complete | Cleans, normalizes, filters, and outputs canonical Parquet |
| `train-benchmark` | Code complete, awaiting execution | Trains all 5 model families with hyperparameter search |
| `build-app-data` | Code complete, awaiting execution | Scores all shots, aggregates player metrics |
| `render-report-figures` | Code complete, awaiting execution | Generates static PNG figures for the report |
| `app` | Code complete, awaiting execution | Launches interactive Dash web application |

The data download and preparation stages have been fully executed. The processed dataset of 786,244 shots is available as a Parquet file. All modeling, reporting, and visualization code has been written and unit-tested.

### 4.2 Data Observations

From the prepared dataset, several observations are worth noting:

- **Class imbalance.** Only 7.01% of shots result in goals. This strongly motivates the use of log-loss (rather than accuracy) as the primary metric, since it is sensitive to the quality of predicted probabilities across the full range.
- **Seven seasons of data** (2018--2024) provide approximately 112,000 shots per season, giving the temporal split ample sample sizes for robust evaluation.
- **Feature availability.** All 13 features are present for the vast majority of shots. The MoneyPuck `xGoal` benchmark column is available, enabling direct comparison with an established public model.

### 4.3 Training Status

Full model training has not yet been completed. Initial runs on the development machine were interrupted due to memory pressure---training five model families with hyperparameter grids across 550,000+ training examples requires substantial compute, particularly for the GAM (which fits smooth spatial surfaces) and the random forest (300 trees). The training pipeline is being migrated to a more capable compute server to complete the benchmark.

### 4.4 Interactive Application

The Dash web application has been fully designed and coded. It features:

- **Rink heatmap:** A learned xG danger surface plotted directly on a half-rink view, showing where shots are most dangerous.
- **Shot scatter overlay:** Individual shot origins colored by predicted xG, with hover details showing shooter, goalie, shot type, and model prediction.
- **Interactive filters:** Season, team, and shot type dropdowns to slice the data.
- **Benchmark table:** Side-by-side model metrics (log-loss, AUC-ROC, Brier score) for all five models plus the MoneyPuck baseline.
- **Player leaderboards:** Top skaters by shooting talent and top goalies by GSAx.

The application uses a dark hockey-themed design with a responsive layout.

---

## 5. Conclusions and Remaining Work

### 5.1 Progress Summary

The project is on track. The data pipeline, feature engineering, all five model architectures, the hyperparameter search framework, the evaluation harness, and the interactive web application have been fully implemented. The canonical dataset of 786,244 shots is prepared and ready for model training.

### 5.2 Remaining Work

The following tasks remain for the final report:

1. **Execute full model training.** Run the `train-benchmark` command on a compute server to train all five model families with their hyperparameter grids and obtain validation/test metrics.
2. **Optimize model performance.** Based on initial results, explore additional feature engineering (e.g., interaction terms, time-on-ice proxies), expanded hyperparameter grids, or architectural improvements to push model quality.
3. **Generate report figures.** Produce model comparison bar charts, calibration curves, rink heatmap surfaces, SHAP importance plots, and player stability analyses.
4. **Polish the web application.** Improve the frontend with rink outline overlays, more detailed player drill-downs, and performance optimizations for large datasets.
5. **Analyze downstream metrics.** Compute shooting talent and GSAx for all player-seasons, and evaluate season-to-season stability via autocorrelation.
6. **Address Research Question 2.** Directly compare the GAM's spatial smooth terms against the tree-based models' raw-coordinate handling to determine whether explicit spatial structure improves prediction.

### 5.3 Anticipated Challenges

- **GAM training time.** The tensor product smooth on (x, y) in the GAM is computationally expensive on 550,000+ rows. Subsampling or approximation strategies may be needed.
- **Calibration.** With a 7% base rate, even small miscalibrations can significantly affect log-loss. Post-hoc calibration (e.g., Platt scaling or isotonic regression) may be necessary for some models.
- **Downstream stability.** Shooting talent is known to be noisy in hockey analytics. The final report will need to carefully distinguish persistent skill from random variation.

---

## 6. Appendix

### A. Software and Tools

| Tool | Version / Description |
|---|---|
| Python | 3.12 |
| pandas | Data manipulation and aggregation |
| NumPy | Numerical computation |
| scikit-learn | Logistic regression, random forest, neural network, preprocessing, metrics |
| XGBoost | Gradient-boosted trees |
| pyGAM | Generalized additive models with smooth terms |
| SHAP | Feature attribution for tree-based models |
| Plotly / Dash | Interactive web application and rink visualizations |
| matplotlib / seaborn | Static report figures |
| PyArrow | Parquet file I/O |
| BeautifulSoup / requests | Web scraping for data download |
| pytest | Unit testing |
| uv | Python environment and dependency management |

All code is organized as a Python package (`xg_benchmark`) under `src/xg_benchmark/` with a CLI entry point supporting six subcommands. The full source is version-controlled in a Git repository.

### B. Repository Structure

```
xg-puck-benchmark/
  configs/default.toml          Configuration (seasons, splits, paths, model settings)
  data/raw/                     Raw MoneyPuck CSV files (~494 MB)
  data/processed/               Canonical shots.parquet (786,244 rows)
  src/xg_benchmark/
      cli.py                    CLI entry point (6 subcommands)
      config.py                 TOML config loading and dataclasses
      data.py                   Data download, normalization, filtering, preparation
      modeling.py               5 model families, training, hyperparameter search, scoring
      reporting.py              Figure generation and app data export
      app.py                    Dash web application
      assets/app.css            Dark hockey-themed styling
  tests/
      test_data.py              Tests for data preparation and coordinate handling
      test_pipeline.py          Tests for temporal splits and player aggregation
  artifacts/                    (Output) Model files, metrics, app payloads
  figures/                      (Output) Report figures
```

### C. Configuration

The project is configured via a single TOML file (`configs/default.toml`). Key settings:

- **Seasons:** 2018--2024 (start years)
- **Temporal split:** Train 2018--2022, Validation 2023, Test 2024
- **Random seed:** 7406 (for reproducibility)
- **Surface grid step:** 2.0 ft (resolution for heatmap generation)

---

## 7. Bibliography

1. MoneyPuck.com. "NHL Shot Data." [https://moneypuck.com/data.htm](https://moneypuck.com/data.htm). Accessed March 2026.
2. Hastie, T., Tibshirani, R., and Friedman, J. *The Elements of Statistical Learning*, 2nd ed. Springer, 2009.
3. Servedio, D. and Timmins, C. "Expected Goals in Hockey." *Hockey-Graphs.com*, 2015.
4. Lundberg, S. M. and Lee, S.-I. "A Unified Approach to Interpreting Model Predictions." *Advances in Neural Information Processing Systems*, 2017.
5. Chen, T. and Guestrin, C. "XGBoost: A Scalable Tree Boosting System." *Proceedings of the 22nd ACM SIGKDD*, 2016.
6. Wood, S. N. *Generalized Additive Models: An Introduction with R*, 2nd ed. CRC Press, 2017.
7. Pedregosa, F. et al. "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research*, 12:2825--2830, 2011.
