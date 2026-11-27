from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import pickle
import time
import warnings

warnings.filterwarnings("ignore", message="X does not have valid feature names")

import numpy as np
import pandas as pd
from pygam import LogisticGAM, f, s, te
from scipy.optimize import minimize_scalar
from sklearn.base import BaseEstimator
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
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
    from lightgbm import LGBMClassifier, early_stopping as lgb_early_stopping
except ImportError:  # pragma: no cover
    LGBMClassifier = None
    lgb_early_stopping = None

try:
    import torch
    import torch.nn as tnn
    HAS_TORCH = True
    HAS_CUDA = torch.cuda.is_available()
except ImportError:  # pragma: no cover
    torch = None
    tnn = None
    HAS_TORCH = False
    HAS_CUDA = False

from xg_benchmark.config import ProjectConfig


# Canonical, leak-free feature set (team/opponent deliberately excluded so
# player shooting/goaltending talent is not absorbed into team priors).
NUMERIC_FEATURES = [
    # Core spatial
    "x",
    "y",
    "distance",
    "angle",
    "is_behind_net",
    # Game context
    "period",
    "game_seconds",
    "period_seconds_remaining",
    "score_diff",
    "is_home",
    # Shot context
    "is_rebound",
    "is_rush",
    "off_wing",
    # Rebound quality
    "shot_angle_plus_rebound",
    "shot_angle_rebound_royal_road",
    "shot_angle_rebound_speed",
    # Pre-shot event context
    "distance_from_last_event",
    "time_since_last_event",
    "speed_from_last_event",
    "last_event_same_team",
    "last_event_x",
    "last_event_y",
    "dx_from_last_event",
    "dy_from_last_event",
    "cross_ice_last_event",
    "last_event_shot_angle",
    "last_event_shot_distance",
    # Fatigue / timing
    "shooter_time_on_ice",
    "time_since_faceoff",
    "shooter_time_on_ice_since_faceoff",
    "time_since_change",
    "average_rest_difference",
    # On-ice personnel & defender fatigue
    "off_skaters",
    "def_skaters",
    "shooting_team_forwards",
    "defending_team_forwards",
    "shooting_team_avg_toi",
    "defending_team_avg_toi",
    "shooting_team_max_toi",
    "defending_team_max_toi",
    "defending_team_min_toi",
    "defending_team_def_avg_toi",
    "shooting_team_fwd_avg_toi",
]

CATEGORICAL_FEATURES = [
    "shot_type",
    "strength_state",
    "last_event_category",
    "player_position",
    "shooter_left_right",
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
    best_params: dict[str, object] | None = None


def _detect_xgb_device() -> str:
    if XGBClassifier is None:
        return "cpu"
    if not HAS_CUDA:
        return "cpu"
    try:
        probe = XGBClassifier(n_estimators=1, max_depth=2, device="cuda", eval_metric="logloss")
        probe.fit(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32), np.array([0, 1]))
        return "cuda"
    except Exception:
        return "cpu"


def _detect_lgbm_device() -> str:
    if LGBMClassifier is None:
        return "cpu"
    try:
        probe = LGBMClassifier(n_estimators=2, num_leaves=4, min_child_samples=1, device="gpu", verbose=-1)
        probe.fit(np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]], dtype=np.float32), np.array([0, 1, 0, 1]))
        return "gpu"
    except Exception:
        return "cpu"


def _set_xgb_cpu_inference(estimator: object) -> None:
    """Switch a fitted XGBoost booster to CPU inference to avoid GPU/CPU mismatch warnings."""
    model = estimator.named_steps["model"] if isinstance(estimator, Pipeline) else estimator
    if XGBClassifier is not None and isinstance(model, XGBClassifier):
        try:
            model.set_params(device="cpu")
            model.get_booster().set_param({"device": "cpu"})
        except Exception:
            pass


class SpatialGamModel:
    """GAM with explicit spatial tensor-product smooth on (x, y).

    Uses a curated subset of features to keep pyGAM tractable.
    Feature indices after encoding:
      0: x, 1: y, 2: distance, 3: angle,
      4: shot_type, 5: strength_state,
      6: period, 7: score_diff, 8: is_rebound, 9: is_rush,
      10: distance_from_last_event, 11: time_since_last_event,
      12: off_wing, 13: is_behind_net
    """

    GAM_FEATURES_NUMERIC = [
        "x",
        "y",
        "distance",
        "angle",
        "period",
        "score_diff",
        "is_rebound",
        "is_rush",
        "distance_from_last_event",
        "time_since_last_event",
        "off_wing",
        "is_behind_net",
    ]
    GAM_FEATURES_CAT = ["shot_type", "strength_state"]

    def __init__(self) -> None:
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.model = LogisticGAM(
            te(0, 1, n_splines=12)
            + s(2, n_splines=10)
            + s(3, n_splines=10)
            + f(4)
            + f(5)
            + s(6, n_splines=5)
            + s(7, n_splines=7)
            + f(8)
            + f(9)
            + s(10, n_splines=8)
            + s(11, n_splines=8)
            + f(12)
            + f(13)
        )

    @property
    def feature_order(self) -> list[str]:
        return self.GAM_FEATURES_NUMERIC + self.GAM_FEATURES_CAT

    def _transform(self, frame: pd.DataFrame, fit: bool = False) -> np.ndarray:
        numeric_data = frame[self.GAM_FEATURES_NUMERIC].copy().fillna(0.0)
        cat_data = frame[self.GAM_FEATURES_CAT].copy().fillna("Unknown").astype(str)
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
            ).clip(lower=0)
        combined = pd.concat(
            [
                numeric_data[["x", "y", "distance", "angle"]],
                cat_encoded,
                numeric_data[
                    [
                        "period",
                        "score_diff",
                        "is_rebound",
                        "is_rush",
                        "distance_from_last_event",
                        "time_since_last_event",
                        "off_wing",
                        "is_behind_net",
                    ]
                ],
            ],
            axis=1,
        )
        return combined.to_numpy(dtype=float)

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "SpatialGamModel":
        self.model.fit(self._transform(x, fit=True), y.to_numpy())
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        p = np.clip(self.model.predict_proba(self._transform(x)), 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p, p])


class TorchClassifier(BaseEstimator):
    """Sklearn-compatible wrapper around a PyTorch MLP trained on GPU (or CPU fallback)."""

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
        self.device = torch.device("cuda" if HAS_CUDA else "cpu") if torch is not None else None

    def _build_net(self, n_features: int) -> tnn.Module:
        layers: list[tnn.Module] = []
        in_dim = n_features
        for h in self.hidden_sizes:
            layers.extend(
                [
                    tnn.Linear(in_dim, h),
                    tnn.BatchNorm1d(h),
                    tnn.GELU(),
                    tnn.Dropout(self.dropout),
                ]
            )
            in_dim = h
        layers.append(tnn.Linear(in_dim, 1))
        return tnn.Sequential(*layers)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchClassifier":
        torch.manual_seed(self.random_state)
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if isinstance(y, pd.Series):
            y = y.to_numpy()
        if hasattr(X, "toarray"):
            X = X.toarray()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        X_t = torch.tensor(X, dtype=torch.float32, device=device)
        y_t = torch.tensor(y, dtype=torch.float32, device=device)

        n = len(X_t)
        perm = torch.randperm(n, device=device)
        val_size = max(1, n // 10)
        val_idx, train_idx = perm[:val_size], perm[val_size:]
        X_tr, y_tr = X_t[train_idx], y_t[train_idx]
        X_va, y_va = X_t[val_idx], y_t[val_idx]

        self.model_ = self._build_net(X.shape[1]).to(device)
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=4, factor=0.5)
        criterion = tnn.BCEWithLogitsLoss()

        best_loss = float("inf")
        wait = 0
        best_state = None

        for _ in range(self.max_epochs):
            self.model_.train()
            perm_tr = torch.randperm(len(X_tr), device=device)
            for i in range(0, len(X_tr), self.batch_size):
                idx = perm_tr[i : i + self.batch_size]
                if len(idx) < 2:
                    continue
                logits = self.model_(X_tr[idx]).squeeze(-1)
                loss = criterion(logits, y_tr[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            self.model_.eval()
            with torch.no_grad():
                val_logits = self.model_(X_va).squeeze(-1)
                val_loss = criterion(val_logits, y_va).item()
            scheduler.step(val_loss)

            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.to("cpu")
        self.device = torch.device("cpu")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if hasattr(X, "toarray"):
            X = X.toarray()
        assert self.model_ is not None
        self.model_.eval()
        device = next(self.model_.parameters()).device
        probs_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(X), 16384):
                X_t = torch.tensor(X[i : i + 16384], dtype=torch.float32, device=device)
                logits = self.model_(X_t).squeeze(-1)
                probs_chunks.append(torch.sigmoid(logits).cpu().numpy())
        probs = np.concatenate(probs_chunks) if probs_chunks else np.array([], dtype=float)
        return np.column_stack([1.0 - probs, probs])


class BlendClassifier(BaseEstimator):
    """Weighted probability blend of fitted estimators (e.g. XGBoost + LightGBM)."""

    def __init__(self, estimators: list[tuple[str, object]], weights: list[float]) -> None:
        self.estimators = estimators
        total = float(sum(weights))
        self.weights = [float(w) / total for w in weights]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        blended = np.zeros(len(X), dtype=np.float64)
        for (_, est), w in zip(self.estimators, self.weights):
            blended += w * est.predict_proba(X)[:, 1]
        blended = np.clip(blended, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - blended, blended])


def split_by_season(frame: pd.DataFrame, config: ProjectConfig) -> SplitFrames:
    splits = config.splits
    train = frame[frame["season_start"].between(splits.train_start, splits.train_end)].copy()
    validation = frame[frame["season_start"] == splits.validation].copy()
    test = frame[frame["season_start"] == splits.test].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("One or more temporal splits are empty. Check the configured season windows.")
    return SplitFrames(train=train, validation=validation, test=test)


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def score_predictions(y_true: pd.Series | np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    probs = np.clip(predicted[:, 1], 1e-6, 1.0 - 1e-6)
    return {
        "log_loss": float(log_loss(y_true, probs, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "brier_score": float(brier_score_loss(y_true, probs)),
    }


def _fit_gbdt_grid(
    name: str,
    splits: SplitFrames,
    grid: list[dict[str, object]],
    seed: int,
) -> tuple[ModelArtifact, np.ndarray]:
    """Fit a GBDT family with pre-fitted preprocessing and validation early stopping.

    Returns both the final ModelArtifact (retrained on train+val) and the validation
    probabilities from the train-only best model (for leak-free ensemble weighting).
    """
    t0 = time.time()
    pre_tr = build_preprocessor(scale_numeric=False)
    X_tr = pre_tr.fit_transform(splits.train[ALL_FEATURES]).astype(np.float32)
    X_va = pre_tr.transform(splits.validation[ALL_FEATURES]).astype(np.float32)
    y_tr = splits.train["is_goal"].to_numpy()
    y_va = splits.validation["is_goal"].to_numpy()

    device = _detect_xgb_device() if name == "xgboost" else _detect_lgbm_device()
    print(f"\n[{device.upper()}] {name} — {len(grid)} candidates (early stopping) ...", flush=True)

    best_metrics: dict[str, float] | None = None
    best_params: dict[str, object] | None = None
    best_iter = 500
    best_val_probs: np.ndarray | None = None

    for i, params in enumerate(grid):
        if name == "xgboost":
            assert XGBClassifier is not None
            model = XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                n_estimators=2500,
                early_stopping_rounds=60,
                tree_method="hist",
                device=device,
                random_state=seed,
                **params,
            )
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            iter_used = int(getattr(model, "best_iteration", model.n_estimators - 1)) + 1
            val_pred = model.predict_proba(X_va)
        else:
            assert LGBMClassifier is not None
            model = LGBMClassifier(
                objective="binary",
                n_estimators=2500,
                device=device,
                n_jobs=-1 if device == "cpu" else 4,
                random_state=seed,
                verbose=-1,
                **params,
            )
            callbacks = [lgb_early_stopping(60, verbose=False)] if lgb_early_stopping is not None else None
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=callbacks)
            iter_used = int(getattr(model, "best_iteration_", model.n_estimators)) or model.n_estimators
            val_pred = model.predict_proba(X_va)

        metrics = score_predictions(y_va, val_pred)
        tag = ""
        if best_metrics is None or metrics["log_loss"] < best_metrics["log_loss"]:
            best_metrics = metrics
            best_params = dict(params)
            best_iter = iter_used
            best_val_probs = val_pred[:, 1]
            tag = " ★"
        print(
            f"  [{i+1}/{len(grid)}] iter={iter_used:4d} logloss={metrics['log_loss']:.5f} auc={metrics['roc_auc']:.4f}{tag}",
            flush=True,
        )

    assert best_metrics is not None and best_params is not None and best_val_probs is not None

    # Refit on train + validation with tree count scaled proportionally to sample size
    combined = pd.concat([splits.train, splits.validation], ignore_index=True)
    refit_estimators = max(50, int(round(best_iter * len(combined) / len(splits.train))))
    pre_full = build_preprocessor(scale_numeric=False)
    X_full = pre_full.fit_transform(combined[ALL_FEATURES]).astype(np.float32)
    y_full = combined["is_goal"].to_numpy()
    X_test = pre_full.transform(splits.test[ALL_FEATURES]).astype(np.float32)
    y_test = splits.test["is_goal"].to_numpy()

    if name == "xgboost":
        assert XGBClassifier is not None
        final_model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=refit_estimators,
            tree_method="hist",
            device=device,
            random_state=seed,
            **best_params,
        )
        final_model.fit(X_full, y_full, verbose=False)
        _set_xgb_cpu_inference(final_model)
    else:
        assert LGBMClassifier is not None
        final_model = LGBMClassifier(
            objective="binary",
            n_estimators=refit_estimators,
            device=device,
            n_jobs=-1 if device == "cpu" else 4,
            random_state=seed,
            verbose=-1,
            **best_params,
        )
        final_model.fit(X_full, y_full)

    final_pipeline = Pipeline([("preprocess", pre_full), ("model", final_model)])
    test_metrics = score_predictions(y_test, final_model.predict_proba(X_test))
    elapsed = time.time() - t0
    best_params_record = {**best_params, "best_iteration": best_iter, "refit_n_estimators": refit_estimators}
    print(
        f"  ✓ best val logloss={best_metrics['log_loss']:.5f} | test logloss={test_metrics['log_loss']:.5f} "
        f"| test auc={test_metrics['roc_auc']:.4f} | refit_trees={refit_estimators} | {elapsed:.1f}s",
        flush=True,
    )
    artifact = ModelArtifact(
        name=name,
        estimator=final_pipeline,
        validation_metrics=best_metrics,
        test_metrics=test_metrics,
        best_params=best_params_record,
    )
    return artifact, best_val_probs


def _fit_blend_artifact(
    xgb_artifact: ModelArtifact,
    xgb_val_probs: np.ndarray,
    lgbm_artifact: ModelArtifact,
    lgbm_val_probs: np.ndarray,
    splits: SplitFrames,
) -> ModelArtifact:
    """Optimize a 1D blend weight on validation log-loss (zero test leakage)."""
    y_val = splits.validation["is_goal"].to_numpy()
    y_test = splits.test["is_goal"].to_numpy()

    def _val_loss(w: float) -> float:
        p = np.clip(w * xgb_val_probs + (1.0 - w) * lgbm_val_probs, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_val, p, labels=[0, 1]))

    res = minimize_scalar(_val_loss, bounds=(0.0, 1.0), method="bounded")
    w_xgb = float(res.x)
    w_lgbm = 1.0 - w_xgb

    val_p = np.clip(w_xgb * xgb_val_probs + w_lgbm * lgbm_val_probs, 1e-6, 1.0 - 1e-6)
    val_metrics = score_predictions(y_val, np.column_stack([1.0 - val_p, val_p]))

    blend = BlendClassifier(
        estimators=[("xgboost", xgb_artifact.estimator), ("lightgbm", lgbm_artifact.estimator)],
        weights=[w_xgb, w_lgbm],
    )
    test_metrics = score_predictions(y_test, blend.predict_proba(splits.test[ALL_FEATURES]))
    print(
        f"\n[BLEND] gbdt_ensemble (xgb={w_xgb:.2f}, lgbm={w_lgbm:.2f}) | "
        f"val logloss={val_metrics['log_loss']:.5f} | test logloss={test_metrics['log_loss']:.5f} "
        f"| test auc={test_metrics['roc_auc']:.4f}",
        flush=True,
    )
    return ModelArtifact(
        name="gbdt_ensemble",
        estimator=blend,
        validation_metrics=val_metrics,
        test_metrics=test_metrics,
        best_params={"weight_xgboost": round(w_xgb, 4), "weight_lightgbm": round(w_lgbm, 4)},
    )


def _moneypuck_benchmark_artifact(splits: SplitFrames) -> ModelArtifact | None:
    if "benchmark_xg" not in splits.validation.columns:
        return None
    y_val = splits.validation["is_goal"]
    y_test = splits.test["is_goal"]
    val_mp = splits.validation["benchmark_xg"].fillna(y_val.mean()).clip(1e-6, 1.0 - 1e-6)
    test_mp = splits.test["benchmark_xg"].fillna(y_test.mean()).clip(1e-6, 1.0 - 1e-6)
    return ModelArtifact(
        name="moneypuck_benchmark",
        estimator=None,
        validation_metrics=score_predictions(y_val, np.column_stack([1.0 - val_mp, val_mp])),
        test_metrics=score_predictions(y_test, np.column_stack([1.0 - test_mp, test_mp])),
    )


def _baseline_gbdt_grids(name: str) -> list[dict[str, object]]:
    if name == "xgboost":
        return list(
            ParameterGrid(
                {
                    "max_depth": [5, 6],
                    "learning_rate": [0.03, 0.05],
                    "subsample": [0.85],
                    "colsample_bytree": [0.7, 0.85],
                    "min_child_weight": [5, 20],
                    "reg_lambda": [2.0],
                }
            )
        )
    return list(
        ParameterGrid(
            {
                "max_depth": [6, 8],
                "num_leaves": [31, 63],
                "learning_rate": [0.03, 0.05],
                "subsample": [0.85],
                "colsample_bytree": [0.7, 0.85],
                "min_child_samples": [25],
                "reg_lambda": [2.0],
            }
        )
    )


def _tuned_gbdt_grids(name: str) -> list[dict[str, object]]:
    if name == "xgboost":
        return list(
            ParameterGrid(
                {
                    "max_depth": [5, 6, 7],
                    "learning_rate": [0.02, 0.04],
                    "subsample": [0.85],
                    "colsample_bytree": [0.6, 0.8],
                    "min_child_weight": [5, 20, 50],
                    "reg_lambda": [1.0, 5.0],
                }
            )
        )
    return list(
        ParameterGrid(
            {
                "max_depth": [6, 8],
                "num_leaves": [31, 63, 127],
                "learning_rate": [0.02, 0.04],
                "subsample": [0.85],
                "subsample_freq": [1],
                "colsample_bytree": [0.6, 0.8],
                "min_child_samples": [25, 60],
                "reg_lambda": [2.0],
            }
        )
    )


def train_benchmark(config: ProjectConfig, shots: pd.DataFrame) -> tuple[dict[str, ModelArtifact], str]:
    splits = split_by_season(shots, config)
    seed = config.modeling.random_seed
    artifacts: dict[str, ModelArtifact] = {}

    y_train = splits.train["is_goal"]
    y_val = splits.validation["is_goal"]
    y_test = splits.test["is_goal"]
    combined = pd.concat([splits.train, splits.validation], ignore_index=True)

    print(f"\n{'='*60}")
    print(f"Benchmark training | features={len(ALL_FEATURES)} | train={len(splits.train):,} val={len(splits.validation):,} test={len(splits.test):,}")
    print(f"{'='*60}", flush=True)

    # 1. GBDT families (fast pre-transformed + early stopping)
    gbdt_val_probs: dict[str, np.ndarray] = {}
    if XGBClassifier is not None:
        art, vp = _fit_gbdt_grid("xgboost", splits, _baseline_gbdt_grids("xgboost"), seed)
        artifacts["xgboost"] = art
        gbdt_val_probs["xgboost"] = vp
    if LGBMClassifier is not None:
        art, vp = _fit_gbdt_grid("lightgbm", splits, _baseline_gbdt_grids("lightgbm"), seed)
        artifacts["lightgbm"] = art
        gbdt_val_probs["lightgbm"] = vp
    if "xgboost" in artifacts and "lightgbm" in artifacts:
        artifacts["gbdt_ensemble"] = _fit_blend_artifact(
            artifacts["xgboost"],
            gbdt_val_probs["xgboost"],
            artifacts["lightgbm"],
            gbdt_val_probs["lightgbm"],
            splits,
        )

    # 2. Pre-transformed dense scaled matrices for Neural Net & Logistic Regression
    pre_scaled_tr = build_preprocessor(scale_numeric=True)
    X_tr_sc = pre_scaled_tr.fit_transform(splits.train[ALL_FEATURES]).astype(np.float32)
    X_va_sc = pre_scaled_tr.transform(splits.validation[ALL_FEATURES]).astype(np.float32)

    pre_scaled_full = build_preprocessor(scale_numeric=True)
    X_full_sc = pre_scaled_full.fit_transform(combined[ALL_FEATURES]).astype(np.float32)
    X_test_sc = pre_scaled_full.transform(splits.test[ALL_FEATURES]).astype(np.float32)

    # Neural Network
    t0 = time.time()
    nn_grid = (
        list(
            ParameterGrid(
                {
                    "hidden_sizes": [(256, 128, 64), (384, 192, 96)],
                    "lr": [5e-4, 1e-3],
                    "dropout": [0.25, 0.35],
                }
            )
        )
        if HAS_TORCH
        else list(ParameterGrid({"alpha": [1e-4, 1e-3], "hidden_layer_sizes": [(96, 48), (128, 64)]}))
    )
    nn_tag = "GPU" if HAS_CUDA else "CPU"
    print(f"\n[{nn_tag}] neural_net — {len(nn_grid)} candidates ...", flush=True)
    best_nn_metrics: dict[str, float] | None = None
    best_nn_params: dict[str, object] | None = None
    for i, params in enumerate(nn_grid):
        model = (
            TorchClassifier(batch_size=4096, max_epochs=120, patience=10, weight_decay=1e-4, random_state=seed, **params)
            if HAS_TORCH
            else MLPClassifier(max_iter=60, early_stopping=True, random_state=seed, **params)
        )
        model.fit(X_tr_sc, y_train.to_numpy())
        metrics = score_predictions(y_val, model.predict_proba(X_va_sc))
        tag = ""
        if best_nn_metrics is None or metrics["log_loss"] < best_nn_metrics["log_loss"]:
            best_nn_metrics = metrics
            best_nn_params = dict(params)
            tag = " ★"
        print(f"  [{i+1}/{len(nn_grid)}] logloss={metrics['log_loss']:.5f} auc={metrics['roc_auc']:.4f}{tag}", flush=True)
    assert best_nn_metrics is not None and best_nn_params is not None
    final_nn = (
        TorchClassifier(batch_size=4096, max_epochs=120, patience=10, weight_decay=1e-4, random_state=seed, **best_nn_params)
        if HAS_TORCH
        else MLPClassifier(max_iter=60, early_stopping=True, random_state=seed, **best_nn_params)
    )
    final_nn.fit(X_full_sc, combined["is_goal"].to_numpy())
    nn_test_metrics = score_predictions(y_test, final_nn.predict_proba(X_test_sc))
    print(
        f"  ✓ best val logloss={best_nn_metrics['log_loss']:.5f} | test logloss={nn_test_metrics['log_loss']:.5f} | {time.time()-t0:.1f}s",
        flush=True,
    )
    artifacts["neural_net"] = ModelArtifact(
        name="neural_net",
        estimator=Pipeline([("preprocess", pre_scaled_full), ("model", final_nn)]),
        validation_metrics=best_nn_metrics,
        test_metrics=nn_test_metrics,
        best_params=best_nn_params,
    )

    # Logistic Regression
    t0 = time.time()
    lr_grid = list(ParameterGrid({"C": [0.25, 0.5, 1.0, 2.0]}))
    print(f"\n[CPU] logistic_regression — {len(lr_grid)} candidates ...", flush=True)
    best_lr_metrics: dict[str, float] | None = None
    best_lr_params: dict[str, object] | None = None
    for i, params in enumerate(lr_grid):
        model = LogisticRegression(max_iter=1000, random_state=seed, **params)
        model.fit(X_tr_sc, y_train.to_numpy())
        metrics = score_predictions(y_val, model.predict_proba(X_va_sc))
        tag = ""
        if best_lr_metrics is None or metrics["log_loss"] < best_lr_metrics["log_loss"]:
            best_lr_metrics = metrics
            best_lr_params = dict(params)
            tag = " ★"
        print(f"  [{i+1}/{len(lr_grid)}] logloss={metrics['log_loss']:.5f} auc={metrics['roc_auc']:.4f}{tag}", flush=True)
    assert best_lr_metrics is not None and best_lr_params is not None
    final_lr = LogisticRegression(max_iter=1000, random_state=seed, **best_lr_params)
    final_lr.fit(X_full_sc, combined["is_goal"].to_numpy())
    lr_test_metrics = score_predictions(y_test, final_lr.predict_proba(X_test_sc))
    print(
        f"  ✓ best val logloss={best_lr_metrics['log_loss']:.5f} | test logloss={lr_test_metrics['log_loss']:.5f} | {time.time()-t0:.1f}s",
        flush=True,
    )
    artifacts["logistic_regression"] = ModelArtifact(
        name="logistic_regression",
        estimator=Pipeline([("preprocess", pre_scaled_full), ("model", final_lr)]),
        validation_metrics=best_lr_metrics,
        test_metrics=lr_test_metrics,
        best_params=best_lr_params,
    )

    # Spatial GAM
    t0 = time.time()
    print("\n[CPU] gam — 1 candidate ...", flush=True)
    gam_val_model = SpatialGamModel().fit(splits.train[ALL_FEATURES], y_train)
    gam_val_metrics = score_predictions(y_val, gam_val_model.predict_proba(splits.validation[ALL_FEATURES]))
    gam_final = SpatialGamModel().fit(combined[ALL_FEATURES], combined["is_goal"])
    gam_test_metrics = score_predictions(y_test, gam_final.predict_proba(splits.test[ALL_FEATURES]))
    print(
        f"  ✓ val logloss={gam_val_metrics['log_loss']:.5f} | test logloss={gam_test_metrics['log_loss']:.5f} | {time.time()-t0:.1f}s",
        flush=True,
    )
    artifacts["gam"] = ModelArtifact(
        name="gam",
        estimator=gam_final,
        validation_metrics=gam_val_metrics,
        test_metrics=gam_test_metrics,
    )

    mp = _moneypuck_benchmark_artifact(splits)
    if mp is not None:
        artifacts["moneypuck_benchmark"] = mp

    trainable = {name: art for name, art in artifacts.items() if art.estimator is not None}
    winner = min(trainable.items(), key=lambda item: item[1].validation_metrics["log_loss"])[0]
    return artifacts, winner


def tune_top_models(config: ProjectConfig, shots: pd.DataFrame) -> tuple[dict[str, ModelArtifact], str]:
    """Aggressive tuning of XGBoost + LightGBM with early stopping, plus their ensemble."""
    splits = split_by_season(shots, config)
    seed = config.modeling.random_seed
    artifacts: dict[str, ModelArtifact] = {}
    gbdt_val_probs: dict[str, np.ndarray] = {}

    print(f"\n{'='*60}")
    print(f"TUNING top models | features={len(ALL_FEATURES)} | train={len(splits.train):,} val={len(splits.validation):,} test={len(splits.test):,}")
    print(f"{'='*60}", flush=True)

    if XGBClassifier is not None:
        art, vp = _fit_gbdt_grid("xgboost", splits, _tuned_gbdt_grids("xgboost"), seed)
        artifacts["xgboost"] = art
        gbdt_val_probs["xgboost"] = vp
    if LGBMClassifier is not None:
        art, vp = _fit_gbdt_grid("lightgbm", splits, _tuned_gbdt_grids("lightgbm"), seed)
        artifacts["lightgbm"] = art
        gbdt_val_probs["lightgbm"] = vp
    if "xgboost" in artifacts and "lightgbm" in artifacts:
        artifacts["gbdt_ensemble"] = _fit_blend_artifact(
            artifacts["xgboost"],
            gbdt_val_probs["xgboost"],
            artifacts["lightgbm"],
            gbdt_val_probs["lightgbm"],
            splits,
        )

    mp = _moneypuck_benchmark_artifact(splits)
    if mp is not None:
        artifacts["moneypuck_benchmark"] = mp

    trainable = {n: a for n, a in artifacts.items() if a.estimator is not None}
    winner = min(trainable.items(), key=lambda item: item[1].validation_metrics["log_loss"])[0]
    return artifacts, winner


def save_model_artifacts(
    config: ProjectConfig,
    artifacts: dict[str, ModelArtifact],
    winner: str,
    *,
    merge: bool = False,
) -> str:
    """Persist fitted estimators and benchmark metrics.

    When ``merge=True`` (used by ``tune-top``), existing benchmark rows for models not in
    ``artifacts`` are preserved and the overall winner is recomputed across all trainable rows.
    """
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    new_rows = []
    params_path = config.paths.artifacts_dir / "best_params.json"
    existing_params: dict[str, object] = {}
    if merge and params_path.exists():
        try:
            existing_params = json.loads(params_path.read_text())
        except Exception:
            existing_params = {}

    for name, artifact in artifacts.items():
        if artifact.estimator is not None:
            with (config.paths.artifacts_dir / f"{name}.pkl").open("wb") as handle:
                pickle.dump(artifact.estimator, handle)
        if artifact.best_params:
            existing_params[name] = artifact.best_params
        row: dict[str, object] = {"model": name, "winner": False}
        row.update({f"validation_{k}": v for k, v in artifact.validation_metrics.items()})
        row.update({f"test_{k}": v for k, v in (artifact.test_metrics or {}).items()})
        new_rows.append(row)

    new_df = pd.DataFrame(new_rows)
    metrics_parquet = config.paths.artifacts_dir / "benchmark_metrics.parquet"
    if merge and metrics_parquet.exists():
        old_df = pd.read_parquet(metrics_parquet)
        preserved = old_df[~old_df["model"].isin(new_df["model"])]
        metrics = pd.concat([preserved, new_df], ignore_index=True)
    else:
        metrics = new_df

    # Determine winner strictly among trainable models (exclude external benchmarks)
    trainable_mask = ~metrics["model"].str.contains("benchmark", case=False, na=False)
    if trainable_mask.any():
        best_idx = metrics.loc[trainable_mask, "validation_log_loss"].idxmin()
        overall_winner = str(metrics.loc[best_idx, "model"])
    else:
        overall_winner = winner
    metrics["winner"] = metrics["model"] == overall_winner

    metrics = metrics.sort_values(["winner", "validation_log_loss"], ascending=[False, True]).reset_index(drop=True)
    metrics.to_parquet(metrics_parquet, index=False)
    (config.paths.artifacts_dir / "benchmark_metrics.json").write_text(metrics.to_json(orient="records", indent=2))
    (config.paths.artifacts_dir / "winner.json").write_text(json.dumps({"winner": overall_winner}, indent=2))
    if existing_params:
        params_path.write_text(json.dumps(existing_params, indent=2))
    return overall_winner


def load_winner_estimator(config: ProjectConfig) -> tuple[str, object]:
    payload = json.loads((config.paths.artifacts_dir / "winner.json").read_text())
    winner = payload["winner"]
    with (config.paths.artifacts_dir / f"{winner}.pkl").open("rb") as handle:
        estimator = pickle.load(handle)
    _set_xgb_cpu_inference(estimator)
    if isinstance(estimator, BlendClassifier):
        for _, sub in estimator.estimators:
            _set_xgb_cpu_inference(sub)
    return winner, estimator


def score_shots(config: ProjectConfig, shots: pd.DataFrame) -> pd.DataFrame:
    winner, estimator = load_winner_estimator(config)
    scored = shots.copy()
    probabilities = estimator.predict_proba(scored[ALL_FEATURES])[:, 1]
    scored["predicted_xg"] = probabilities
    scored["winning_model"] = winner
    return scored


def _mode_value(series: pd.Series) -> str:
    counts = series.dropna().astype(str).value_counts()
    return str(counts.index[0]) if not counts.empty else "Unknown"


def aggregate_player_metrics(scored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    skater_key = ["season_start", "player_id"] if "player_id" in scored.columns else ["season_start", "player_name"]
    skater_agg: dict[str, tuple[str, object]] = {
        "shots": ("is_goal", "size"),
        "goals": ("is_goal", "sum"),
        "expected_goals": ("predicted_xg", "sum"),
    }
    if "player_id" in scored.columns:
        skater_agg["player_name"] = ("player_name", _mode_value)
    if "team" in scored.columns:
        skater_agg["team"] = ("team", _mode_value)

    skaters = scored.groupby(skater_key, as_index=False).agg(**skater_agg)
    skaters = skaters[skaters["player_name"].astype(str) != "Unknown"].reset_index(drop=True)
    skaters["shooting_talent"] = skaters["goals"] - skaters["expected_goals"]
    skaters["shooting_talent_per_100"] = np.where(skaters["shots"] > 0, 100.0 * skaters["shooting_talent"] / skaters["shots"], 0.0)
    skater_cols = [c for c in ["season_start", "player_id", "player_name", "team", "shots", "goals", "expected_goals", "shooting_talent", "shooting_talent_per_100"] if c in skaters.columns]
    skaters = skaters[skater_cols]

    goalie_key = ["season_start", "goalie_id"] if "goalie_id" in scored.columns else ["season_start", "goalie_name"]
    goalie_agg: dict[str, tuple[str, object]] = {
        "shots_faced": ("is_goal", "size"),
        "goals_against": ("is_goal", "sum"),
        "expected_goals_against": ("predicted_xg", "sum"),
    }
    if "goalie_id" in scored.columns:
        goalie_agg["goalie_name"] = ("goalie_name", _mode_value)
    if "opponent" in scored.columns:
        # In shot rows, `opponent` is the defending (goalie's) team.
        goalie_agg["team"] = ("opponent", _mode_value)

    goalies = scored.groupby(goalie_key, as_index=False).agg(**goalie_agg)
    goalies = goalies[goalies["goalie_name"].astype(str) != "Unknown"].reset_index(drop=True)
    goalies["gsax"] = goalies["expected_goals_against"] - goalies["goals_against"]
    goalies["gsax_per_100"] = np.where(goalies["shots_faced"] > 0, 100.0 * goalies["gsax"] / goalies["shots_faced"], 0.0)
    goalie_cols = [c for c in ["season_start", "goalie_id", "goalie_name", "team", "shots_faced", "goals_against", "expected_goals_against", "gsax", "gsax_per_100"] if c in goalies.columns]
    goalies = goalies[goalie_cols]
    return skaters, goalies


def calibration_table(scored: pd.DataFrame, bins: int = 12, pred_col: str = "predicted_xg") -> pd.DataFrame:
    valid = scored.dropna(subset=["is_goal", pred_col])
    prob_true, prob_pred = calibration_curve(valid["is_goal"], valid[pred_col].clip(0.0, 1.0), n_bins=bins, strategy="quantile")
    return pd.DataFrame({"prob_pred": prob_pred, "prob_true": prob_true})


def _base_feature_name(transformed_name: str) -> str:
    """Map ColumnTransformer feature names (e.g. cat__shot_type_WRIST) back to original feature."""
    if transformed_name.startswith("num__"):
        return transformed_name[5:]
    if transformed_name.startswith("cat__"):
        rest = transformed_name[5:]
        for cat in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
            if rest.startswith(cat + "_"):
                return cat
        return rest
    return transformed_name


def _single_tree_shap(pipeline: Pipeline, sample: pd.DataFrame) -> pd.Series:
    import shap

    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    transformed = preprocess.transform(sample[ALL_FEATURES]).astype(np.float32)
    explainer = shap.TreeExplainer(model)
    raw_vals = explainer.shap_values(transformed)
    if isinstance(raw_vals, list):
        raw_vals = raw_vals[-1]
    if raw_vals.ndim == 3:
        raw_vals = raw_vals[:, :, -1]
    names = [_base_feature_name(str(n)) for n in preprocess.get_feature_names_out()]
    df = pd.DataFrame(raw_vals, columns=names)
    # Sum signed SHAP contributions per original feature (exact for one-hot groups), then mean(|SHAP|)
    grouped = df.T.groupby(level=0).sum().T
    return grouped.abs().mean(axis=0)


def shap_summary(config: ProjectConfig, scored: pd.DataFrame) -> pd.DataFrame:
    winner, estimator = load_winner_estimator(config)
    try:
        import shap  # noqa: F401
    except ImportError:  # pragma: no cover
        return pd.DataFrame(columns=["feature", "importance"])

    sample = scored.sample(min(2000, len(scored)), random_state=config.modeling.random_seed)
    if isinstance(estimator, BlendClassifier):
        combined: pd.Series | None = None
        for (_, sub_est), w in zip(estimator.estimators, estimator.weights):
            if isinstance(sub_est, Pipeline):
                s_vals = _single_tree_shap(sub_est, sample) * w
                combined = s_vals if combined is None else combined.add(s_vals, fill_value=0.0)
        if combined is None:
            return pd.DataFrame(columns=["feature", "importance"])
        return combined.rename("importance").reset_index().rename(columns={"index": "feature"}).sort_values("importance", ascending=False).reset_index(drop=True)

    if winner not in {"random_forest", "xgboost", "lightgbm"} or not isinstance(estimator, Pipeline):
        return pd.DataFrame(columns=["feature", "importance"])

    s_vals = _single_tree_shap(estimator, sample)
    return s_vals.rename("importance").reset_index().rename(columns={"index": "feature"}).sort_values("importance", ascending=False).reset_index(drop=True)
