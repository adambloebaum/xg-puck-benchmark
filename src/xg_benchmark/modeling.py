from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
from pygam import LogisticGAM, f, s, te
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

from xg_benchmark.config import ProjectConfig


NUMERIC_FEATURES = ["x", "y", "distance", "angle", "period", "score_diff", "is_rebound", "is_rush", "is_faceoff_play"]
CATEGORICAL_FEATURES = ["shot_type", "strength_state", "team", "opponent"]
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
    def __init__(self) -> None:
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.model = LogisticGAM(
            te(0, 1, n_splines=12)
            + s(2, n_splines=10)
            + s(3, n_splines=10)
            + f(4)
            + f(5)
            + f(6)
            + f(7)
            + s(8, n_splines=5)
            + s(9, n_splines=5)
            + f(10)
            + f(11)
            + f(12)
        )

    @property
    def feature_order(self) -> list[str]:
        return [
            "x",
            "y",
            "distance",
            "angle",
            "shot_type",
            "strength_state",
            "team",
            "opponent",
            "period",
            "score_diff",
            "is_rebound",
            "is_rush",
            "is_faceoff_play",
        ]

    def _transform(self, frame: pd.DataFrame, fit: bool = False) -> np.ndarray:
        data = frame[self.feature_order].copy()
        categorical = ["shot_type", "strength_state", "team", "opponent"]
        if fit:
            data[categorical] = self.encoder.fit_transform(data[categorical])
        else:
            data[categorical] = self.encoder.transform(data[categorical])
        return data.to_numpy(dtype=float)

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "SpatialGamModel":
        self.model.fit(self._transform(x, fit=True), y.to_numpy())
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        p = self.model.predict_proba(self._transform(x))
        return np.column_stack([1 - p, p])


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
        "random_forest": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=16,
                        min_samples_leaf=5,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "neural_net": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(96, 48),
                        alpha=1e-4,
                        learning_rate_init=1e-3,
                        max_iter=300,
                        early_stopping=True,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "gam": SpatialGamModel(),
    }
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
                    ),
                ),
            ]
        )
    return estimators


def _candidate_grids(name: str) -> list[dict[str, object]]:
    if name == "logistic_regression":
        return list(ParameterGrid({"model__C": [0.5, 1.0, 2.0], "model__penalty": ["l2"]}))
    if name == "random_forest":
        return list(ParameterGrid({"model__max_depth": [12, 16], "model__min_samples_leaf": [3, 5]}))
    if name == "neural_net":
        return list(ParameterGrid({"model__alpha": [1e-4, 1e-3], "model__hidden_layer_sizes": [(96, 48), (128, 64)]}))
    if name == "xgboost":
        return list(ParameterGrid({"model__max_depth": [4, 5], "model__learning_rate": [0.03, 0.05]}))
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
    splits = split_by_season(shots, config)
    estimators = build_estimators(config.modeling.random_seed)
    artifacts: dict[str, ModelArtifact] = {}

    x_train = splits.train[ALL_FEATURES]
    y_train = splits.train["is_goal"]
    x_val = splits.validation[ALL_FEATURES]
    y_val = splits.validation["is_goal"]
    x_test = splits.test[ALL_FEATURES]
    y_test = splits.test["is_goal"]

    for name, estimator in estimators.items():
        best_metrics: dict[str, float] | None = None
        best_estimator = None
        for params in _candidate_grids(name):
            candidate = pickle.loads(pickle.dumps(estimator))
            candidate = _set_params(candidate, params)
            metrics = _fit_and_score(candidate, splits.train, y_train, splits.validation, y_val)
            if best_metrics is None or metrics["log_loss"] < best_metrics["log_loss"]:
                best_metrics = metrics
                best_estimator = candidate
        assert best_estimator is not None and best_metrics is not None
        combined = pd.concat([splits.train, splits.validation], ignore_index=True)
        best_estimator.fit(combined[ALL_FEATURES], combined["is_goal"])
        test_metrics = score_predictions(y_test, best_estimator.predict_proba(x_test))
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
    if winner not in {"random_forest", "xgboost"}:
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
