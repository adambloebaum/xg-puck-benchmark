# Building an NHL xG Benchmark That Beats MoneyPuck on Public Data

Expected goals (xG) is one of the most widely used advanced metrics in hockey. It estimates the probability that a shot becomes a goal given what you know right before the puck leaves the stick: where the shot came from, what type of shot it was, the manpower and score state, and what happened in the seconds leading up to it.

Everyone uses some version of xG, from front offices to broadcasts to public analysts. There is no single canonical implementation. Different models use different features, different classifiers, and different evaluation windows. I wanted to run a careful side-by-side comparison. Hold the data and features constant, vary the model family, and see which approach actually predicts goals best on a clean out-of-time split.

The result is a benchmark across six statistical learning approaches on 723,634 NHL regular-season shots, paired with a rink-first Dash application for exploring the learned danger surfaces, diagnostics, and player leaderboards. A validation-weighted XGBoost and LightGBM ensemble trained on 48 public, team-agnostic features reaches a held-out 2024-25 test log-loss of **0.2139** (0.21388), beating MoneyPuck's published value of **0.2146** (0.21461) on the exact same shots.

## The setup

Data comes from [MoneyPuck.com](https://moneypuck.com/data.htm), which publishes NHL shot-level CSVs publicly. I used regular-season, non-empty-net shots from 2018-19 through 2024-25. Seven complete seasons provide enough volume for stable evaluation, and the modern tracking era is internally consistent in a way earlier years are not.

The in-progress 2025-26 snapshot is excluded by default (`include_current_season_for_app = false`). That turned out to matter in a concrete way: when I scored the partial 2025-26 CSV from April 2026 against models trained on 2018-2023, predicted xG ran 12.4% high (0.0767 predicted vs. 0.0683 actual) and flooded the goalie leaderboard with 2025-26 seasons. Digging into the raw columns explained why: MoneyPuck had not yet applied its per-arena rink-bias adjustment to the incomplete 2025-26 file (`arenaAdjustedXCordABS` was identical to raw `xCordAdjusted`, averaging 1.8 feet closer to the net than arena-adjusted 2024-25 shots). Keeping incomplete, un-adjusted seasons out of both the benchmark and default app leaderboards prevents that silent distribution shift.

After cleaning, the canonical dataset contains 723,634 shots with a 6.71% goal rate. At that low base rate, classification accuracy is useless (predicting "no goal" every time gives 93.3% accuracy). Log-loss is the primary evaluation metric throughout, alongside ROC-AUC and Brier score.

Because hockey evolves year to year as rosters turn over and styles shift, I used a strict temporal split. Random cross-validation would leak future information into training.

| Split | Seasons | Shots |
|---|---|---|
| Train | 2018-2022 (5 seasons) | 498,376 |
| Validation | 2023-24 | 114,003 |
| Test | 2024-25 | 111,255 |

Validation selects hyperparameters, early-stopping tree counts, and ensemble weights. The winning configuration for each family is then retrained on train+validation (scaling GBDT tree counts proportionally to the larger sample) and evaluated once on the held-out 2024-25 test set.

## The features and data hygiene

The current pipeline uses 48 leak-free features (43 numeric, 5 categorical):

- Core spatial (5): arena-adjusted `x` and `y` standardized so every shot attacks the +x net at (89, 0), Euclidean distance to net, true 0 to 180 degree angle (without clamping behind-the-net shots), and an explicit `is_behind_net` flag.
- Game context (5): period, cumulative game seconds, period seconds remaining, pre-shot score differential from the shooting team's perspective, and home/away.
- Shot context (3): rebound indicator, rush indicator, off-wing indicator.
- Rebound quality (3): shot angle plus rebound angle, royal-road rebound crossing, and rebound speed.
- Pre-shot event context (11): distance, time, and speed since the last event, whether the shooting team caused the last event, last-event coordinates, `dx` and `dy` from the last event, a general cross-ice flag (`y * last_event_y < 0` on any play, not just rebounds), and last-event shot angle/distance.
- Fatigue and timing (5): shooter time on ice, time since faceoff, shooter time on ice since faceoff, time difference since line change, and average rest difference.
- On-ice personnel and defender fatigue (11): offensive and defensive skater counts, forward counts on each side, team average time on ice, max/min time on ice, defending defensemen average time on ice, and shooting forwards average time on ice.
- Categoricals (5): shot type (shooting mechanic, not event outcome), strength state, cleaned last-event category, shooter position, and shooter handedness.

Three deliberate exclusions and bug fixes made a bigger difference than any hyperparameter tweak:

1. Fixing the `y`-coordinate flip. An earlier version tried to flip `arenaAdjustedYCord` whenever `xCordAdjusted < 0`. In MoneyPuck CSVs, `xCordAdjusted` is already non-negative, while `arenaAdjustedXCord` is the signed column (`< 0` on roughly 54% of shots). Fixing the sign check to use `arenaAdjustedXCord < 0` immediately aligned left/right shot locations with shooter handedness and lifted `y` into the top four SHAP features.
2. Restoring true pre-shot `score_diff`. The raw CSVs have no `scoreDifferential` column; they store `homeTeamGoals` and `awayTeamGoals` (verified pre-goal on scoring rows). Computing the shooting-team differential directly turned a dead zero column into a top-15 SHAP feature.
3. Keeping `team`, `opponent`, and penalty-clock columns out. Including team/opponent IDs lets the xG model absorb roster shooting and goaltending talent into team priors, shrinking skater GAX and goalie GSAx and risking drift when franchises relocate (`ARI` to `UTA`). Meanwhile, an ablation audit caught a subtle post-shot leak in MoneyPuck's `homePenalty1TimeLeft` and `awayPenalty1TimeLeft` columns: when a team scores on the power play, the minor penalty ends immediately and MoneyPuck zeroes out the remaining penalty time on that same row (50.6% of power-play goals show `0` time left vs. 13.9% of non-goals). Excluding those columns keeps the benchmark strictly pre-shot.

MoneyPuck also publishes a pre-computed `xGoal` column from its own model, scored against the exact same validation and test sets as an external reference.

## The models

1. Logistic regression. L2-regularized linear baseline.
2. Spatial GAM. A custom `SpatialGamModel` wrapping pyGAM's `LogisticGAM` with a tensor-product smooth `te(x, y)` (12 splines), univariate splines on distance, angle, score differential, and timing, and factor terms on shot type and strength state (14-feature subset to keep pyGAM tractable).
3. Neural network. A PyTorch MLP (`384 -> 192 -> 96` in the winning validation config) with BatchNorm, GELU, dropout, AdamW, ReduceLROnPlateau, and early stopping on GPU.
4. XGBoost. CUDA histogram gradient-boosted trees with validation early stopping (72-candidate tuned grid).
5. LightGBM. OpenCL GPU leaf-wise gradient-boosted trees with validation early stopping (48-candidate tuned grid).
6. GBDT ensemble. A 1D validation-optimized probability blend (`0.34 XGBoost + 0.66 LightGBM`) fit strictly on train-only validation predictions before refitting the base learners on train+validation.

Random forest was evaluated in the initial benchmark pass (test log-loss 0.2196, 919 seconds) and retired from the pipeline because of its runtime-to-accuracy tradeoff.

## The results

All models below were evaluated on the exact same 2023-24 validation set (114,003 shots) and 2024-25 held-out test set (111,255 shots).

| Model | Val Log-Loss | Val AUC | Val Brier | Test Log-Loss | Test AUC | Test Brier |
|---|---|---|---|---|---|---|
| **GBDT Ensemble (winner)** | **0.2180** | **0.7581** | **0.0588** | **0.2139** | 0.7661 | 0.0575 |
| **XGBoost (tuned)** | 0.2182 | 0.7578 | 0.0589 | **0.2139** | **0.7662** | **0.0575** |
| LightGBM (tuned) | 0.2181 | 0.7579 | 0.0588 | 0.2140 | 0.7657 | 0.0576 |
| MoneyPuck (external) | 0.2110 | 0.7820 | 0.0569 | 0.2146 | 0.7673 | 0.0574 |
| Neural Net (PyTorch) | 0.2206 | 0.7512 | 0.0595 | 0.2188 | 0.7538 | 0.0588 |
| Logistic Regression | 0.2223 | 0.7470 | 0.0600 | 0.2208 | 0.7461 | 0.0593 |
| GAM | 0.2216 | 0.7468 | 0.0597 | 0.2209 | 0.7446 | 0.0593 |

Three things stand out:

- Gradient boosting clearly wins. XGBoost, LightGBM, and their blend sit roughly 0.005 log-loss and 0.012 AUC ahead of the PyTorch neural net, and 0.007 log-loss ahead of logistic regression and the GAM.
- Public features beat MoneyPuck on 2024-25 test log-loss by 0.00073 (0.21388 vs. 0.21461), with tuned XGBoost alone at 0.21386 and 0.7662 AUC. Compared to the earlier April 2026 run (0.2145 log-loss, 0.7640 AUC), the data fixes, defender fatigue features, and early-stopped tuning bought 0.0006 in test log-loss and 0.0022 in test AUC even after removing `team` and `opponent`.
- MoneyPuck still leads heavily on 2023-24 validation (0.2110 vs. 0.2180) and slightly on 2024-25 AUC (0.7673 vs. 0.7662). That gap is consistent with MoneyPuck incorporating additional game-state or private features (or having been fit on overlapping 2023-24 data before its 2024-25 out-of-sample drift).

### Why log-loss and AUC tell two different stories

<p align="center">
  <img src="images/diagnostics.png" alt="Held-out 2024-25 calibration curve" width="800"/>
</p>

Plotting the 12-bin quantile reliability curve on the held-out 2024-25 test set shows exactly why our ensemble wins log-loss while trailing by 0.0011 on AUC:

- In the highest-danger quantile bin (top 1/12th of shots), our ensemble predicts a mean xG of **0.2437** against an actual conversion rate of **0.2269** (+0.017 error).
- On the same test set, MoneyPuck predicts **0.3077** in its top bin against an actual conversion rate of **0.2148** (+0.093 overconfidence), while slightly underpredicting mid-danger bins (for example, 0.071 predicted vs. 0.093 observed).

AUC only cares about rank order, so systematic calibration drift in the upper tail barely touches it. Log-loss penalizes confident wrong predictions heavily, which is why a tighter calibration curve matters when you sum xG into season totals for skaters and goalies.

## Does explicit spatial modeling help

No. The GAM's tensor-product smooth on `(x, y)` still loses to gradient-boosted trees by 0.0070 log-loss and 0.0216 AUC on the test set. Even against logistic regression, the GAM finishes essentially tied on test (0.2209 vs. 0.2208) and slightly ahead on validation (0.2216 vs. 0.2223). Recursive tree splits over raw coordinates, distance, angle, and interaction terms (shot type by location, strength by location, handedness by side of ice) capture the spatial surface far better than additive smooths.

## What matters from SHAP

Running grouped TreeSHAP over the winning GBDT ensemble on 2024-25 test shots (aggregating one-hot columns back to their original features) gives a clean ranking:

1. `distance` (0.647)
2. `angle` (0.195)
3. `shot_type` (0.188)
4. `y` (0.127)
5. `time_since_last_event` (0.123)
6. `x` (0.111)
7. `def_skaters` (0.070)
8. `last_event_category` (0.052)
9. `shooting_team_avg_toi` (0.051)
10. `strength_state` (0.044)
11. `shooter_time_on_ice_since_faceoff` (0.038)
12. `speed_from_last_event` (0.032)
13. `time_since_change` (0.027)
14. `score_diff` (0.027)
15. `defending_team_min_toi` (0.026)

Geometry and shot mechanic dominate, followed by pre-shot tempo (`time_since_last_event`, `speed_from_last_event`, `last_event_category`), manpower, shift fatigue, and score state.

## Player metrics and year-over-year stability

Using the winning ensemble (which never sees team or player identity), the pipeline aggregates two player-level metrics keyed by stable NHL player/goalie IDs:

- Skater finishing talent (GAX): Goals minus Expected Goals, plus GAX per 100 shots. Top single seasons in the 2018-2024 window include Jared McCann (2022 SEA, +19.3), Auston Matthews (2023 TOR, +19.3), Leon Draisaitl (2018 and 2024 EDM, +18.7 and +17.6), and Sam Reinhart (2023 FLA, +18.1).
- Goalie performance (GSAx): Expected Goals Against minus Goals Against, plus GSAx per 100 shots faced. Top single seasons include Juuse Saros (2022 NSH, +59.7), Linus Ullmark (2022 BOS, +39.7), Ilya Sorokin (2022 NYI, +38.1), Connor Hellebuyck (2024 WPG, +36.4), and Igor Shesterkin (2021 NYR, +35.0).

Testing consecutive-season autocorrelation across 2018-19 through 2024-25 confirms how much single-season variance sits underneath those leaderboards:

- Skater GAX/100 (minimum 100 shots, n = 2,087 consecutive season pairs): **r = 0.20**. Real repeatable finishing skill exists, especially among elite shooters, but most of any single season's over- or under-performance is noise.
- Goalie GSAx/100 (minimum 500 shots faced, n = 327 consecutive season pairs): **r = 0.03**. Goaltending results above expected are notoriously volatile from one regular season to the next.

## The app

The Dash explorer (`src/xg_benchmark/app.py`) turns these artifacts into an interactive tool:

- A 3D Three.js arena (`assets/rink3d.html`) rendered with GPU-instanced meshes (`THREE.InstancedMesh`) for both shots and highlighted goals, overlaid on an aspect-correct bilinear xG surface.
- A toggleable 2D Plotly heatmap using a gamma = 0.4 power-law stretch with true-xG colorbar tick labels.
- Live filter syncing across Season, Team, and Shot Type. Changing Shot Type swaps both the plotted shots and the underlying model danger surface (for example, comparing Slap shots from the point against Tips in the slot).
- A tabbed Model Diagnostics panel showing held-out calibration, grouped SHAP drivers, and interactive skater/goalie year-over-year stability scatters.
- Sortable, volume-filtered Skater and Goalie leaderboards where clicking any row filters the 3D and 2D rinks to that player's shots or shots faced.

## What I'd do next

- Player and puck tracking data. Pre-shot defender proximity, goalie depth/lateral movement, and passing lane geometry remain the biggest missing signals in public shot CSVs.
- Play-sequence models. Current pre-shot features summarize only the immediately preceding event; a sequence encoder over the full offensive possession could capture multi-pass build-ups and sustained zone pressure.
- Empirical Bayes shrinkage on player leaderboards. Applying hierarchical shrinkage proportional to shot volume (calibrated to the observed r = 0.20 skater and r = 0.03 goalie repeatabilities) would produce much better out-of-sample talent projections than raw GAX and GSAx.

## A few things I learned

Data auditing beats hyperparameter tuning every time. Fixing the `y`-coordinate flip, catching the all-zero `score_diff`, spotting the post-goal penalty-clock leak, and noticing that the partial 2025-26 file lacked arena adjustments all moved the needle far more than expanding a tree grid from 16 to 72 candidates.

Always distrust a sudden metric jump until you prove there is no target leak. When adding penalty time remaining dropped validation log-loss from 0.218 to 0.199, a five-minute check showed that power-play goals immediately zero out the minor penalty clock on the same row. Having an automated leave-one-group-out sanity check saved the whole benchmark.

Reproducibility infrastructure pays for itself quickly. Having a typed config, unit tests, a merged metrics store, and one-command pipeline reruns made it straightforward to audit features, retrain all six families, and regenerate every figure and app payload cleanly.
