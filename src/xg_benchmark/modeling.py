from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
from pygam import LogisticGAM, f, s, te
from sklearn.base import BaseEstimator
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover
    LGBMClassifier = None

try:
    import torch
    import torch.nn as tnn
    HAS_TORCH = torch.cuda.is_available()
except ImportError:  # pragma: no cover
    torch = None
    tnn = None
    HAS_TORCH = False

from xg_benchmark.config import ProjectConfig


NUMERIC_FEATURES = [
    # Core spatial
    "x", "y", "distance", "angle",
    # Game context
    "period", "score_diff", "is_home",
    # Shot context
    "is_rebound", "is_rush", "off_wing",
    # Rebound quality
    "shot_angle_plus_rebound", "shot_angle_rebound_royal_road", "shot_angle_rebound_speed",
    # Pre-shot event context
    "distance_from_last_event", "time_since_last_event", "speed_from_last_event",
    "last_event_x", "last_event_y", "last_event_shot_angle", "last_event_shot_distance",
    # Fatigue / timing
    "shooter_time_on_ice", "time_since_faceoff", "shooter_time_on_ice_since_faceoff",
    "time_since_change", "average_rest_difference",
    # On-ice personnel
    "off_skaters", "def_skaters",
    "shooting_team_forwards", "defending_team_forwards",
    "shooting_team_avg_toi", "defending_team_avg_toi",
]
CATEGORICAL_FEATURES = [
    "shot_type", "strength_state", "team", "opponent",
    "last_event_category", "last_event_team",
    "player_position", "shooter_left_right",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass(slots=True)
class SplitFrames:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


@dataclass(slots=True)
class ModelArtifact:
    name: str
    estimator: object
    validation_metrics: dict[str, float]
    test_metrics: dict[str, float] | None = None


class SpatialGamModel:
    """GAM with explicit spatial tensor-product smooth on (x, y).

    Uses a curated subset of features to keep pygam tractable.
    Feature indices (after ordinal encoding of categoricals):
      0: x, 1: y, 2: distance, 3: angle,
      4: shot_type, 5: strength_state,
      6: period, 7: score_diff, 8: is_rebound, 9: is_rush,
      10: distance_from_last_event, 11: time_since_last_event,
      12: off_wing
    """

    GAM_FEATURES_NUMERIC = [
        "x", "y", "distance", "angle",
        "period", "score_diff", "is_rebound", "is_rush",
        "distance_from_last_event", "time_since_last_event",
        "off_wing",
    ]
    GAM_FEATURES_CAT = ["shot_type", "strength_state"]

    def __init__(self) -> None:
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.model = LogisticGAM(
            te(0, 1, n_splines=12)      # x, y spatial
            + s(2, n_splines=10)         # distance
            + s(3, n_splines=10)         # angle
            + f(4)                       # shot_type
            + f(5)                       # strength_state
            + s(6, n_splines=5)          # period
            + s(7, n_splines=5)          # score_diff
            + f(8)                       # is_rebound
            + f(9)                       # is_rush
            + s(10, n_splines=8)         # distance_from_last_event
            + s(11, n_splines=8)         # time_since_last_event
            + f(12)                      # off_wing
        )

    @property
    def feature_order(self) -> list[str]:
        return self.GAM_FEATURES_NUMERIC + self.GAM_FEATURES_CAT

    def _transform(self, frame: pd.DataFrame, fit: bool = False) -> np.ndarray:
        # Build array in the exact order the GAM formula expects
        numeric_data = frame[self.GAM_FEATURES_NUMERIC].copy()
        cat_data = frame[self.GAM_FEATURES_CAT].copy()
        if fit:
            cat_encoded = pd.DataFrame(
                self.encoder.fit_transform(cat_data),
                columns=self.GAM_FEATURES_CAT,
                index=frame.index,
            )
        else:
            cat_encoded = pd.DataFrame(
                self.encoder.transform(cat_data),
                columns=self.GAM_FEATURES_CAT,
                index=frame.index,
            )
        # Order: numeric first (indices 0-10), then cat (indices 11-12)
        # But formula expects: x(0), y(1), distance(2), angle(3), shot_type(4), strength(5),
        #   period(6), score_diff(7), is_rebound(8), is_rush(9), dist_last(10), time_last(11), off_wing(12)
        combined = pd.concat([
            numeric_data[["x", "y", "distance", "angle"]],
            cat_encoded,
            numeric_data[["period", "score_diff", "is_rebound", "is_rush",
                          "distance_from_last_event", "time_since_last_event", "off_wing"]],
        ], axis=1)
        return combined.to_numpy(dtype=float)

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "SpatialGamModel":
        self.model.fit(self._transform(x, fit=True), y.to_numpy())
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        p = self.model.predict_proba(self._transform(x))
        return np.column_stack([1 - p, p])


class TorchClassifier(BaseEstimator):
    """Sklearn-compatible wrapper around a PyTorch MLP trained on GPU."""

    def __init__(
        self,
        hidden_sizes: tuple[int, ...] = (256, 128, 64),
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 4096,
        max_epochs: int = 120,
        patience: int = 10,
        dropout: float = 0.3,
        random_state: int = 42,
    ) -> None:
        self.hidden_sizes = hidden_sizes
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.dropout = dropout
        self.random_state = random_state
        self.model_: tnn.Module | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _build_net(self, n_features: int) -> tnn.Module:
        layers: list[tnn.Module] = []
        in_dim = n_features
        for h in self.hidden_sizes:
            layers.extend([
                tnn.Linear(in_dim, h),
                tnn.BatchNorm1d(h),
                tnn.GELU(),
                tnn.Dropout(self.dropout),
            ])
            in_dim = h
        layers.append(tnn.Linear(in_dim, 1))
        return tnn.Sequential(*layers)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchClassifier":
        torch.manual_seed(self.random_state)
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if isinstance(y, pd.Series):
            y = y.to_numpy()

        # Handle sparse matrices from sklearn preprocessing
        if hasattr(X, "toarray"):
            X = X.toarray()

        X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
        y_t = torch.tensor(y, dtype=torch.float32, device=self.device)

        # Use 10% as validation for early stopping
        n = len(X_t)
        perm = torch.randperm(n, device=self.device)
        val_size = max(1, n // 10)
        val_idx, train_idx = perm[:val_size], perm[val_size:]
        X_tr, y_tr = X_t[train_idx], y_t[train_idx]
        X_va, y_va = X_t[val_idx], y_t[val_idx]

        self.model_ = self._build_net(X.shape[1]).to(self.device)
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=4, factor=0.5)
        criterion = tnn.BCEWithLogitsLoss()

        best_loss = float("inf")
        wait = 0
        best_state = None

        for epoch in range(self.max_epochs):
            self.model_.train()
            perm_tr = torch.randperm(len(X_tr), device=self.device)
            epoch_loss = 0.0
            n_batches = 0
            for i in range(0, len(X_tr), self.batch_size):
                idx = perm_tr[i : i + self.batch_size]
                logits = self.model_(X_tr[idx]).squeeze(-1)
                loss = criterion(logits, y_tr[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            self.model_.eval()
            with torch.no_grad():
                val_logits = self.model_(X_va).squeeze(-1)
                val_loss = criterion(val_logits, y_va).item()
            scheduler.step(val_loss)

            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if hasattr(X, "toarray"):
            X = X.toarray()
        self.model_.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
            logits = self.model_(X_t).squeeze(-1)
            probs = torch.sigmoid(logits).cpu().numpy()
        return np.column_stack([1 - probs, probs])


def split_by_season(frame: pd.DataFrame, config: ProjectConfig) -> SplitFrames:
    splits = config.splits
    train = frame[frame["season_start"].between(splits.train_start, splits.train_end)].copy()
    validation = frame[frame["season_start"] == splits.validation].copy()
    test = frame[frame["season_start"] == splits.test].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("One or more temporal splits are empty. Check the configured season windows.")
    return SplitFrames(train=train, validation=validation, test=test)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_estimators(seed: int) -> dict[str, object]:
    estimators: dict[str, object] = {
        "logistic_regression": Pipeline(
            [("preprocess", build_preprocessor()), ("model", LogisticRegression(max_iter=2000, random_state=seed))]
        ),
        "gam": SpatialGamModel(),
    }

    # GPU neural net via PyTorch
    if HAS_TORCH:
        estimators["neural_net"] = Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    TorchClassifier(
                        hidden_sizes=(256, 128, 64),
                        lr=1e-3,
                        weight_decay=1e-4,
                        batch_size=4096,
                        max_epochs=120,
                        patience=10,
                        dropout=0.3,
                        random_state=seed,
                    ),
                ),
            ]
        )

    # GPU-accelerated XGBoost
    if XGBClassifier is not None:
        estimators["xgboost"] = Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    XGBClassifier(
                        objective="binary:logistic",
                        eval_metric="logloss",
                        n_estimators=350,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        reg_lambda=1.0,
                        random_state=seed,
                        device="cuda",
                    ),
                ),
            ]
        )

    # GPU-accelerated LightGBM
    if LGBMClassifier is not None:
        estimators["lightgbm"] = Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    LGBMClassifier(
                        objective="binary",
                        n_estimators=400,
                        max_depth=6,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        reg_lambda=1.0,
                        num_leaves=63,
                        min_child_samples=20,
                        device="gpu",
                        random_state=seed,
                        verbose=-1,
                    ),
                ),
            ]
        )

    return estimators


def _candidate_grids(name: str) -> list[dict[str, object]]:
    if name == "logistic_regression":
        return list(ParameterGrid({"model__C": [0.5, 1.0, 2.0], "model__penalty": ["l2"]}))
    if name == "random_forest":
        return list(ParameterGrid({"model__max_depth": [12, 16, 20], "model__min_samples_leaf": [3, 5]}))
    if name == "neural_net":
        if HAS_TORCH:
            return list(ParameterGrid({
                "model__hidden_sizes": [(256, 128, 64), (384, 192, 96)],
                "model__lr": [5e-4, 1e-3],
                "model__dropout": [0.25, 0.35],
            }))
        return list(ParameterGrid({"model__alpha": [1e-4, 1e-3], "model__hidden_layer_sizes": [(96, 48), (128, 64)]}))
    if name == "xgboost":
        return list(ParameterGrid({
            "model__max_depth": [5, 6, 7],
            "model__learning_rate": [0.02, 0.03, 0.05],
            "model__n_estimators": [500, 800],
            "model__subsample": [0.8, 0.9],
            "model__colsample_bytree": [0.7, 0.9],
        }))
    if name == "lightgbm":
        return list(ParameterGrid({
            "model__max_depth": [6, 7, 8],
            "model__learning_rate": [0.02, 0.03, 0.05],
            "model__num_leaves": [63, 127],
            "model__n_estimators": [500, 800],
            "model__min_child_samples": [10, 20],
        }))
    return [{}]


def _set_params(estimator: object, params: dict[str, object]) -> object:
    if hasattr(estimator, "set_params"):
        estimator.set_params(**params)
    return estimator


def score_predictions(y_true: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    probs = predicted[:, 1]
    return {
        "log_loss": float(log_loss(y_true, probs, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "brier_score": float(brier_score_loss(y_true, probs)),
    }


def _fit_and_score(estimator: object, train: pd.DataFrame, target: pd.Series, validation: pd.DataFrame, y_val: pd.Series) -> dict[str, float]:
    estimator.fit(train[ALL_FEATURES], target)
    predicted = estimator.predict_proba(validation[ALL_FEATURES])
    return score_predictions(y_val, predicted)


def train_benchmark(config: ProjectConfig, shots: pd.DataFrame) -> tuple[dict[str, ModelArtifact], str]:
    import time as _time

    splits = split_by_season(shots, config)
    estimators = build_estimators(config.modeling.random_seed)
    artifacts: dict[str, ModelArtifact] = {}

    x_train = splits.train[ALL_FEATURES]
    y_train = splits.train["is_goal"]
    x_val = splits.validation[ALL_FEATURES]
    y_val = splits.validation["is_goal"]
    x_test = splits.test[ALL_FEATURES]
    y_test = splits.test["is_goal"]

    # Train GPU models first so GPU utilization is visible early
    gpu_models = {"xgboost", "lightgbm", "neural_net"}
    ordered_names = sorted(estimators, key=lambda n: (0 if n in gpu_models else 1, n))

    print(f"\n{'='*60}")
    print(f"Training {len(estimators)} models | train={len(splits.train):,} val={len(splits.validation):,} test={len(splits.test):,}")
    print(f"{'='*60}", flush=True)

    for name in ordered_names:
        estimator = estimators[name]
        device_tag = "GPU" if name in gpu_models else "CPU"
        grid = _candidate_grids(name)
        print(f"\n[{device_tag}] {name} — {len(grid)} candidates ...", flush=True)
        t0 = _time.time()
        best_metrics: dict[str, float] | None = None
        best_estimator = None
        for i, params in enumerate(grid):
            candidate = pickle.loads(pickle.dumps(estimator))
            candidate = _set_params(candidate, params)
            metrics = _fit_and_score(candidate, splits.train, y_train, splits.validation, y_val)
            tag = ""
            if best_metrics is None or metrics["log_loss"] < best_metrics["log_loss"]:
                best_metrics = metrics
                best_estimator = candidate
                tag = " ★"
            print(f"  [{i+1}/{len(grid)}] logloss={metrics['log_loss']:.5f} auc={metrics['roc_auc']:.4f}{tag}", flush=True)
        assert best_estimator is not None and best_metrics is not None
        combined = pd.concat([splits.train, splits.validation], ignore_index=True)
        best_estimator.fit(combined[ALL_FEATURES], combined["is_goal"])
        test_metrics = score_predictions(y_test, best_estimator.predict_proba(x_test))
        elapsed = _time.time() - t0
        print(f"  ✓ best val logloss={best_metrics['log_loss']:.5f} | test logloss={test_metrics['log_loss']:.5f} | {elapsed:.1f}s", flush=True)
        artifacts[name] = ModelArtifact(
            name=name,
            estimator=best_estimator,
            validation_metrics=best_metrics,
            test_metrics=test_metrics,
        )

    if "benchmark_xg" in shots.columns:
        validation_benchmark = splits.validation["benchmark_xg"].fillna(splits.validation["is_goal"].mean()).clip(1e-6, 1 - 1e-6)
        test_benchmark = splits.test["benchmark_xg"].fillna(splits.test["is_goal"].mean()).clip(1e-6, 1 - 1e-6)
        artifacts["moneypuck_benchmark"] = ModelArtifact(
            name="moneypuck_benchmark",
            estimator=None,
            validation_metrics=score_predictions(y_val, np.column_stack([1 - validation_benchmark, validation_benchmark])),
            test_metrics=score_predictions(y_test, np.column_stack([1 - test_benchmark, test_benchmark])),
        )

    trainable = {name: artifact for name, artifact in artifacts.items() if artifact.estimator is not None}
    winner = min(trainable.items(), key=lambda item: item[1].validation_metrics["log_loss"])[0]
    return artifacts, winner


def tune_top_models(config: ProjectConfig, shots: pd.DataFrame) -> tuple[dict[str, ModelArtifact], str]:
    """Aggressive tuning of only XGBoost + LightGBM on GPU with expanded grids."""
    import time as _time

    splits = split_by_season(shots, config)
    seed = config.modeling.random_seed
    artifacts: dict[str, ModelArtifact] = {}

    y_train = splits.train["is_goal"]
    y_val = splits.validation["is_goal"]
    x_test = splits.test[ALL_FEATURES]
    y_test = splits.test["is_goal"]

    tuning_models: dict[str, object] = {}
    if XGBClassifier is not None:
        tuning_models["xgboost"] = Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", XGBClassifier(
                objective="binary:logistic", eval_metric="logloss",
                n_estimators=500, max_depth=6, learning_rate=0.03,
                subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                random_state=seed, device="cuda",
            )),
        ])
    if LGBMClassifier is not None:
        tuning_models["lightgbm"] = Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", LGBMClassifier(
                objective="binary", n_estimators=500, max_depth=7,
                learning_rate=0.03, subsample=0.9, colsample_bytree=0.9,
                reg_lambda=1.0, num_leaves=63, min_child_samples=20,
                device="gpu", random_state=seed, verbose=-1,
            )),
        ])

    print(f"\n{'='*60}")
    print(f"TUNING top models | train={len(splits.train):,} val={len(splits.validation):,} test={len(splits.test):,}")
    print(f"{'='*60}", flush=True)

    for name, estimator in tuning_models.items():
        grid = _candidate_grids(name)
        print(f"\n[GPU] {name} — {len(grid)} candidates ...", flush=True)
        t0 = _time.time()
        best_metrics: dict[str, float] | None = None
        best_estimator = None
        for i, params in enumerate(grid):
            candidate = pickle.loads(pickle.dumps(estimator))
            candidate = _set_params(candidate, params)
            metrics = _fit_and_score(candidate, splits.train, y_train, splits.validation, y_val)
            tag = ""
            if best_metrics is None or metrics["log_loss"] < best_metrics["log_loss"]:
                best_metrics = metrics
                best_estimator = candidate
                tag = " ★"
            print(f"  [{i+1}/{len(grid)}] logloss={metrics['log_loss']:.5f} auc={metrics['roc_auc']:.4f}{tag}", flush=True)
        assert best_estimator is not None and best_metrics is not None
        combined = pd.concat([splits.train, splits.validation], ignore_index=True)
        best_estimator.fit(combined[ALL_FEATURES], combined["is_goal"])
        test_metrics = score_predictions(y_test, best_estimator.predict_proba(x_test))
        elapsed = _time.time() - t0
        print(f"  ✓ best val logloss={best_metrics['log_loss']:.5f} | test logloss={test_metrics['log_loss']:.5f} | {elapsed:.1f}s", flush=True)
        artifacts[name] = ModelArtifact(
            name=name, estimator=best_estimator,
            validation_metrics=best_metrics, test_metrics=test_metrics,
        )

    # Include MoneyPuck benchmark for comparison
    if "benchmark_xg" in shots.columns:
        validation_benchmark = splits.validation["benchmark_xg"].fillna(splits.validation["is_goal"].mean()).clip(1e-6, 1 - 1e-6)
        test_benchmark = splits.test["benchmark_xg"].fillna(splits.test["is_goal"].mean()).clip(1e-6, 1 - 1e-6)
        artifacts["moneypuck_benchmark"] = ModelArtifact(
            name="moneypuck_benchmark", estimator=None,
            validation_metrics=score_predictions(y_val, np.column_stack([1 - validation_benchmark, validation_benchmark])),
            test_metrics=score_predictions(y_test, np.column_stack([1 - test_benchmark, test_benchmark])),
        )

    trainable = {n: a for n, a in artifacts.items() if a.estimator is not None}
    winner = min(trainable.items(), key=lambda item: item[1].validation_metrics["log_loss"])[0]
    return artifacts, winner


def save_model_artifacts(config: ProjectConfig, artifacts: dict[str, ModelArtifact], winner: str) -> None:
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows = []
    for name, artifact in artifacts.items():
        if artifact.estimator is not None:
            with (config.paths.artifacts_dir / f"{name}.pkl").open("wb") as handle:
                pickle.dump(artifact.estimator, handle)
        row = {"model": name, "winner": name == winner}
        row.update({f"validation_{k}": v for k, v in artifact.validation_metrics.items()})
        row.update({f"test_{k}": v for k, v in (artifact.test_metrics or {}).items()})
        metrics_rows.append(row)
    metrics = pd.DataFrame(metrics_rows).sort_values(["winner", "validation_log_loss"], ascending=[False, True])
    metrics.to_parquet(config.paths.artifacts_dir / "benchmark_metrics.parquet", index=False)
    (config.paths.artifacts_dir / "benchmark_metrics.json").write_text(metrics.to_json(orient="records", indent=2))
    (config.paths.artifacts_dir / "winner.json").write_text(json.dumps({"winner": winner}, indent=2))


def load_winner_estimator(config: ProjectConfig) -> tuple[str, object]:
    payload = json.loads((config.paths.artifacts_dir / "winner.json").read_text())
    winner = payload["winner"]
    with (config.paths.artifacts_dir / f"{winner}.pkl").open("rb") as handle:
        estimator = pickle.load(handle)
    return winner, estimator


def score_shots(config: ProjectConfig, shots: pd.DataFrame) -> pd.DataFrame:
    winner, estimator = load_winner_estimator(config)
    scored = shots.copy()
    probabilities = estimator.predict_proba(scored[ALL_FEATURES])[:, 1]
    scored["predicted_xg"] = probabilities
    scored["winning_model"] = winner
    return scored


def aggregate_player_metrics(scored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    skaters = (
        scored.groupby(["season_start", "player_name"], as_index=False)
        .agg(
            shots=("is_goal", "size"),
            goals=("is_goal", "sum"),
            expected_goals=("predicted_xg", "sum"),
        )
    )
    skaters["shooting_talent"] = skaters["goals"] - skaters["expected_goals"]
    skaters["shooting_talent_per_100"] = np.where(skaters["shots"] > 0, 100 * skaters["shooting_talent"] / skaters["shots"], 0)

    goalies = (
        scored.groupby(["season_start", "goalie_name"], as_index=False)
        .agg(
            shots_faced=("is_goal", "size"),
            goals_against=("is_goal", "sum"),
            expected_goals_against=("predicted_xg", "sum"),
        )
    )
    goalies["gsax"] = goalies["expected_goals_against"] - goalies["goals_against"]
    goalies["gsax_per_100"] = np.where(goalies["shots_faced"] > 0, 100 * goalies["gsax"] / goalies["shots_faced"], 0)
    return skaters, goalies


def calibration_table(scored: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    prob_true, prob_pred = calibration_curve(scored["is_goal"], scored["predicted_xg"], n_bins=bins, strategy="quantile")
    return pd.DataFrame({"prob_pred": prob_pred, "prob_true": prob_true})


def shap_summary(config: ProjectConfig, scored: pd.DataFrame) -> pd.DataFrame:
    winner, estimator = load_winner_estimator(config)
    if winner not in {"random_forest", "xgboost", "lightgbm"}:
        return pd.DataFrame(columns=["feature", "importance"])
    try:
        import shap
    except ImportError:  # pragma: no cover
        return pd.DataFrame(columns=["feature", "importance"])
    preprocess = estimator.named_steps["preprocess"]
    model = estimator.named_steps["model"]
    sample = scored.sample(min(1000, len(scored)), random_state=config.modeling.random_seed)
    transformed = preprocess.transform(sample[ALL_FEATURES])
    explainer = shap.Explainer(model)
    values = explainer(transformed)
    magnitudes = np.abs(values.values).mean(axis=0)
    names = preprocess.get_feature_names_out()
    return pd.DataFrame({"feature": names, "importance": magnitudes}).sort_values("importance", ascending=False)
