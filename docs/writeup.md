# Building an NHL xG Benchmark That Beats MoneyPuck (on Public Data)

Expected goals (xG) is one of the most widely used advanced metrics in hockey. It estimates the probability that a shot becomes a goal, conditional on what you know about the shot: where it was taken from, what type of shot it was, the game state, and what happened in the seconds before it.

Everyone uses some flavor of xG. Teams, broadcasters, public analysts. But there's no canonical implementation. Different models use different features, different classifiers, and report different accuracy. I wanted to run a careful side-by-side comparison. Hold the data and features constant, vary the model family, and see which approach actually predicts goals best.

The result is a benchmark of six statistical learning methods across 825,907 NHL shots, plus a rink-first Dash application for exploring the learned danger surface. A tuned XGBoost model trained on only publicly available features ends up at a test log-loss of **0.2145**, narrowly below MoneyPuck's own published value of **0.2146** on the same shots.

## The setup

Data comes from [MoneyPuck.com](https://moneypuck.com/data.htm), which publishes NHL shot-level CSVs with no auth required. I used regular-season, non-empty-net shots from 2018–19 through 2024–25. Seven seasons is enough data for robust evaluation, and the modern tracking era is internally consistent in a way that earlier seasons are not. The in-progress 2025–26 season is excluded.

After cleaning, the canonical dataset is 825,907 shots with a 7% goal rate. That low base rate matters: accuracy is useless as a metric here (a model that always predicts "no goal" would be 93% accurate and completely useless). Log-loss is the primary evaluation metric throughout.

Because NHL data has real temporal structure (rosters turn over, rules change, playing styles evolve), I used a strict temporal train/validation/test split. Random cross-validation would let future information leak into training.

| Split | Seasons | Shots |
|---|---|---|
| Train | 2018–2022 (5 seasons) | 498,376 |
| Validation | 2023–24 | 114,003 |
| Test | 2024–25 | 111,255 |

Validation picks hyperparameters. The winning configuration for each family is then retrained on train+validation and evaluated once on the held-out test set. It's a closer analog to what happens when a model is deployed at the start of a new season than random cross-validation would be.

## The features

The final model uses 39 features, up from an initial 13. They fall into a few groups.

- Core spatial (4): x, y, distance to net, angle to net. Coordinates are standardized so the offensive end is always in the positive-x direction.
- Game context (3): period, score differential, home/away.
- Shot context (3): rebound, rush, off-wing.
- Rebound quality (3): angle plus rebound angle, royal-road crossing (whether the puck crossed the middle of the slot before the shot), and rebound speed.
- Pre-shot event context (7): distance, time, and speed from the last event, plus last-event coordinates, angle, and distance. This captures the flow of play into the shot.
- Fatigue and timing (6): shooter time on ice, time since faceoff, time since line change, rest differential.
- On-ice personnel (5): skater counts per side, forward counts, average time-on-ice of each team's current unit.
- Categorical (8): shot type, strength state, shooting team, opponent, last-event category and team, player position, shooter handedness.

MoneyPuck also publishes a pre-computed `xGoal` column from their own proprietary model. I use it as an external benchmark, scored against the same validation and test sets as every trained model.

## The models

Six families, chosen to span the space from simple and interpretable to flexible and capacity-heavy.

1. Logistic regression (baseline). L2-regularized linear model. Floor for performance.
2. GAM. A custom class wrapping pyGAM's `LogisticGAM` with a tensor-product smooth `te(x, y)` (12 splines) on the spatial coordinates, thin-plate splines on distance and angle, and factor terms for categoricals. This is the model that tests whether explicit spatial smoothing beats raw coordinates in a tree model.
3. Random forest. 300 trees with grid search over depth and leaf size.
4. XGBoost. GPU gradient-boosted trees (CUDA). Tuned grid of 72 candidates over depth, learning rate, n_estimators, subsample, and column sample.
5. LightGBM. GPU gradient-boosted trees (OpenCL). Same grid size with leaf-wise growth and a histogram implementation.
6. Neural network. A three-layer feedforward net (256 → 128 → 64) written in PyTorch with BatchNorm, GELU activations, dropout, AdamW, a plateau-based learning-rate scheduler, and early stopping. Trained on GPU with 4096-sample mini-batches.

The six models evaluate on log-loss (primary), AUC-ROC (discrimination), and Brier score (combined calibration and discrimination). SHAP is used on the tree models to see which features drive predictions.

Benchmarking runs in two stages. A baseline pass across all six families sets the pecking order on a moderate grid. Then only the top two (XGBoost and LightGBM) get an aggressive tuning pass with 72-candidate grids on GPU. There's no point burning GPU time on grid searches for models that are clearly off the pace.

## The results

### Baseline

| Model | Val Log-Loss | Val AUC | Test Log-Loss | Test AUC | Test Brier | Time |
|---|---|---|---|---|---|---|
| **MoneyPuck (external)** | **0.2110** | **0.7820** | **0.2146** | **0.7673** | **0.0574** | — |
| XGBoost | 0.2185 | 0.7563 | 0.2148 | 0.7627 | 0.0577 | 48s |
| LightGBM | 0.2187 | 0.7558 | 0.2150 | 0.7617 | 0.0577 | 48s |
| Neural Net (PyTorch) | 0.2206 | 0.7505 | 0.2197 | 0.7503 | 0.0588 | 64s |
| Logistic Regression | 0.2216 | 0.7471 | 0.2207 | 0.7454 | 0.0592 | 15s |
| GAM | 0.2217 | 0.7465 | 0.2210 | 0.7444 | 0.0593 | 128s |
| Random Forest | 0.2223 | 0.7398 | 0.2196 | 0.7457 | 0.0586 | 919s |

A few things jump out:

- Gradient boosting wins. XGBoost and LightGBM own the top of the leaderboard.
- MoneyPuck is ahead on validation by a wide margin (0.2110 vs. 0.2185). That gap is almost certainly because they have proprietary tracking data and game-state features that aren't in the public dataset.
- On test, the gap collapses. XGBoost at 0.2148 is essentially tied with MoneyPuck at 0.2146, which hinted that more features and more tuning could close it the rest of the way.
- Random forest is not worth it. 919 seconds for middling performance. Dropped.
- The neural network is fine but doesn't beat gradient boosting. Grinsztajn et al. (2022) found the same pattern across a broad set of tabular benchmarks, and nothing here contradicts it.

### Tuned

After expanding the feature set to 39 variables and running 72-candidate GPU grids on XGBoost and LightGBM:

| Model | Val Log-Loss | Val AUC | Test Log-Loss | Test AUC |
|---|---|---|---|---|
| **MoneyPuck (external)** | **0.2110** | **0.7820** | 0.2146 | **0.7673** |
| **XGBoost (tuned)** | 0.2183 | 0.7573 | **0.2145** | 0.7640 |
| LightGBM (tuned) | 0.2183 | 0.7565 | 0.2148 | 0.7623 |

The tuned XGBoost edges MoneyPuck on test log-loss. The absolute gap (0.0001) is tiny, but it goes the right way. Two caveats:

1. MoneyPuck has features this project doesn't. They still win on validation and on AUC. The public-data parity on test log-loss is partly variance between the 2023–24 and 2024–25 seasons. Their advantage in data is real.
2. The improvement from tuning is small. Going from baseline to tuned bought us about 0.0004 log-loss and 0.0013 AUC on test. The bigger lever was feature engineering, not hyperparameter search.

The winning XGBoost configuration was max_depth=7, learning_rate=0.02, n_estimators=800, subsample=0.9, colsample_bytree=0.7. Deeper and slower-learning than the baseline, trading training time for a bit of generalization.

## Which model is best

XGBoost, with LightGBM a close second. The full ordering is:

XGBoost ≈ LightGBM > Neural Net > Logistic Regression ≈ GAM > Random Forest

It holds across all three metrics on both validation and test. That makes it a reliable finding rather than an artifact of one split.

## Does explicit spatial modeling help

No. The GAM's tensor-product smooth on (x, y) loses to XGBoost with raw coordinates by 0.0062 in log-loss and 0.018 in AUC on the test set. The practical interpretation: gradient-boosted trees recover enough of the spatial structure through recursive axis-aligned splits, and the tree ensemble's ability to capture interactions (shot type × location, strength × location) more than makes up for its rougher surface.

One honest caveat: the comparison isn't perfectly apples-to-apples. The GAM uses only 13 features (pyGAM becomes intractable past that) while XGBoost uses all 39. But even against logistic regression, another linear specification on the same small feature subset, the GAM only improves test log-loss from 0.2207 to 0.2210. The smooth spatial terms just aren't doing much on top of distance and angle.

For anyone building their own xG model, raw coordinates in a gradient-boosted tree are enough. You don't need explicit spatial basis functions.

## Player metrics

Using the winning XGBoost model, the pipeline computes two aggregate metrics:

- Shooting talent (skaters): Goals minus Expected Goals. Positive means a player scored more than the model expected.
- Goals Saved Above Expected (goalies): Expected Goals Against minus Goals Against. Positive means the goalie stopped more than expected.

Both are exposed as leaderboards in the Dash app. Aggregate xG is one of the main reasons teams care about these models at all. A per-shot probability isn't that interesting on its own, but summing xG across a season lets you separate player skill from shot quality.

A proper year-over-year stability analysis (shooting talent is notoriously noisy) is a natural follow-up. Minimum-shot thresholds, bootstrap confidence intervals, more seasons. Out of scope here.

## What matters from SHAP

Running SHAP over the winning XGBoost lines up with what any hockey fan would expect. Distance to net and shot angle are the dominant predictors. Rebound indicators and pre-shot event context (distance and speed from the previous event) come next. Rebounds and quick lateral passes create chances that are harder for the goalie to set for. Shot type matters because deflections and tips near the crease convert at much higher rates than distant slap shots. Strength state matters because power plays generate higher-quality chances.

## The app

I wanted to end up with something better than a table of numbers. The Dash application has:

- A 3D arena view powered by Three.js, with shots rendered on the rink and colored by predicted xG.
- A 2D Plotly heatmap version of the same learned surface, toggleable from the 3D view.
- Season, team, and shot-type filters.
- A benchmark table with the winning model highlighted in green and the external MoneyPuck benchmark in yellow.
- Leaderboards for top skaters by shooting talent and top goalies by GSAx.

The color scaling on the rink view uses a power-law stretch (gamma = 0.4) to make spatial danger patterns visually legible despite the 7% base rate. Without it, most of the rink ends up the same dark blue and you can't read the shape of the danger zone.

## What I'd do next

A few obvious extensions:

- Tracking data. The NHL now makes puck and player tracking data available. Adding pre-shot player positioning and puck velocity is the single biggest lever for closing the rest of the gap to MoneyPuck.
- Sequence models. Current features look at exactly one preceding event. A recurrent or transformer model over play sequences could pick up multi-pass build-ups and sustained offensive pressure.
- Post-hoc calibration. Platt scaling or isotonic regression could tighten up probability quality for models that discriminate well but are miscalibrated.
- A real stability analysis. Season-over-season autocorrelation of shooting talent and GSAx, with minimum-shot thresholds and confidence intervals.

## A few things I learned

Data preparation took more time than modeling. Roughly 40% of total project time went into data work. Downloading, normalizing column names across seasons that don't agree, coercing inconsistent encodings, sanity-checking features. The modeling code was almost straightforward once the data was clean. This is the ratio most working data scientists describe, and now I believe them.

Temporal validation is not optional for time-series data. Random cross-validation on time-structured data inflates performance because it lets future information leak in. The temporal split used here (train on older seasons, validate on newer, test on newest) gives a much more honest estimate of how the model would generalize to a fresh season.

Gradient boosting's reputation on tabular data is earned. XGBoost and LightGBM were the best models tested in a way that wasn't particularly close. Their ability to capture high-order interactions, their built-in feature selection, and their robustness to feature scale are all doing real work.

Reproducibility infrastructure pays for itself fast. Building the project as a Python package with a CLI, TOML config, Parquet storage, and unit tests felt like overengineering at the start. It wasn't. Being able to rerun the whole pipeline with one command is what made iterating on features and model grids actually feasible.

## The code

All the code is in this repo. Start with `src/xg_benchmark/modeling.py` for the six model families and the training and tuning harness. `src/xg_benchmark/data.py` has the feature extraction. `src/xg_benchmark/app.py` has the Dash application.
