
from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, Unpack

from ._linear import linear_sums
from ._regression import fit_elastic_terms, predict_elastic_net
from ._validation import (
    binary_targets,
    elastic_net_settings,
    feature_matrix,
    logistic_settings,
    regression_kind,
    table_reference,
    validate_columns,
    validate_logistic_model,
)
from ._xgboost import fit_booster, predict_xgboost, xgboost_settings
from .metrics import _RegressionSample

if TYPE_CHECKING:
    import numpy as np


def _sigmoid(scores: np.ndarray) -> np.ndarray:
    import numpy as np

    z = np.clip(scores, -35.0, 35.0)
    # Near zero, adding one to exp(-z) can erase a decision. The centered
    # linear approximation has error at most |z|³/48, below 10⁻²³ here.
    with np.errstate(under="ignore"):
        return np.where(np.abs(z) <= 2**-24, 0.5 + 0.25 * z, 1.0 / (1.0 + np.exp(-z)))


def fit_logistic_regression(
    *,
    feature_rows: list[dict[str, float]],
    targets: list[int],
    feature_columns: list[str],
    target_column: str,
    learning_rate: float,
    iterations: int,
    table_path: str | Path,
) -> dict[str, Any]:
    import numpy as np

    columns = validate_columns(feature_columns, target_column)
    reference = table_reference(table_path)
    matrix = feature_matrix(feature_rows, columns)
    labels = np.asarray(binary_targets(targets, len(matrix), training=True), dtype=np.float64)
    rate, steps = logistic_settings(learning_rate, iterations, training_rows=len(matrix))
    weights = np.zeros(len(columns))
    intercept = 0.0
    scale = rate / len(matrix)
    signs = 1.0 - 2.0 * labels

    for _ in range(steps):
        # For class 1, use -sigmoid(-z) to avoid subtracting one after rounding.
        errors = signs * _sigmoid(signs * linear_sums(matrix, weights, intercept))
        gradient = linear_sums(matrix.T, errors, gradient=True)
        intercept_gradient = math.fsum(errors)
        if intercept_gradient == 0 and not gradient.any():
            # All remaining full-batch steps would repeat this exact state.
            break
        with np.errstate(over="ignore", invalid="ignore"):
            weights -= scale * gradient
            intercept -= scale * intercept_gradient
        if not np.isfinite(weights).all() or not math.isfinite(intercept):
            raise ValueError("Logistic updates must be finite. Check the learning rate and feature scales.")

    predicted = _sigmoid(linear_sums(matrix, weights, intercept)) >= 0.5
    return {
        "kind": "logistic_regression",
        "table_path": reference,
        "target_column": target_column,
        "feature_columns": columns,
        "learning_rate": rate,
        "iterations": steps,
        "intercept": intercept,
        "weights": dict(zip(columns, weights.tolist(), strict=True)),
        "training_metrics": {"accuracy": float(np.mean(predicted == labels))},
    }


def _predict_probabilities(feature_rows: list[dict[str, float]], model: dict[str, Any]) -> np.ndarray:
    import numpy as np

    columns, weights, intercept = validate_logistic_model(model)
    return _sigmoid(linear_sums(feature_matrix(feature_rows, columns), np.asarray(weights), intercept))


def predict_probability(*, row: dict[str, float], model: dict[str, Any]) -> float:
    return float(_predict_probabilities([row], model)[0])


class RegressionSettings(TypedDict, total=False):
    alpha: float
    l1_ratio: float
    max_iter: int
    random_state: int
    learning_rate: float
    n_estimators: int
    max_depth: int
    subsample: float
    colsample_bytree: float


def regression_setting_names(kind: str) -> frozenset[str]:
    """Return the settings accepted and recorded by this estimator."""

    if kind == "elastic_net_regression":
        return frozenset({"alpha", "l1_ratio", "max_iter", "random_state"})
    if kind == "xgboost_regression":
        return frozenset({"learning_rate", "n_estimators", "max_depth", "subsample", "colsample_bytree", "random_state"})
    raise ValueError("Use elastic_net_regression or xgboost_regression.")


def fit_regression_model(
    *,
    kind: str,
    feature_rows: list[dict[str, float]],
    targets: list[float],
    feature_columns: list[str],
    target_column: str,
    table_path: str | Path,
    **settings: Unpack[RegressionSettings],
) -> dict[str, Any]:
    invalid = settings.keys() - regression_setting_names(kind)
    if invalid:
        name = min(invalid)
        flag = "--" + name.replace("_", "-")
        raise ValueError(f"{kind} does not accept {name} ({flag}). Remove this setting or change the estimator.")
    fit = fit_elastic_net_regression if kind == "elastic_net_regression" else fit_xgboost_regression
    return fit(
        feature_rows=feature_rows,
        targets=targets,
        feature_columns=feature_columns,
        target_column=target_column,
        table_path=table_path,
        **settings,
    )


def fit_elastic_net_regression(
    *,
    feature_rows: list[dict[str, float]],
    targets: list[float],
    feature_columns: list[str],
    target_column: str,
    table_path: str | Path,
    alpha: float = 1.0,
    l1_ratio: float = 0.5,
    max_iter: int = 1000,
    random_state: int = 23,
) -> dict[str, Any]:
    reference = table_reference(table_path)
    columns = validate_columns(feature_columns, target_column)
    alpha, l1_ratio, max_iter, random_state = elastic_net_settings(alpha, l1_ratio, max_iter, random_state)
    terms, predictions = fit_elastic_terms(
        feature_matrix(feature_rows, columns), targets, columns,
        alpha=alpha, l1_ratio=l1_ratio, max_iter=max_iter, random_state=random_state,
    )
    return {
        "kind": "elastic_net_regression",
        "table_path": reference,
        "target_column": target_column,
        "feature_columns": columns,
        "alpha": alpha,
        "l1_ratio": l1_ratio,
        "max_iter": max_iter,
        "random_state": random_state,
        **terms,
        "training_metrics": _regression_training_metrics(targets=targets, predictions=predictions),
    }


def fit_xgboost_regression(
    *,
    feature_rows: list[dict[str, float]],
    targets: list[float],
    feature_columns: list[str],
    target_column: str,
    table_path: str | Path,
    learning_rate: float = 0.1,
    n_estimators: int = 200,
    max_depth: int = 6,
    subsample: float = 1.0,
    colsample_bytree: float = 1.0,
    random_state: int = 23,
) -> dict[str, Any]:
    reference = table_reference(table_path)
    columns = validate_columns(feature_columns, target_column)
    settings = xgboost_settings({
        "learning_rate": learning_rate,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "random_state": random_state,
    })
    booster, predictions = fit_booster(feature_rows, targets, columns, settings)
    return {
        "kind": "xgboost_regression",
        "table_path": reference,
        "target_column": target_column,
        "feature_columns": columns,
        **settings,
        "booster": booster,
        "training_metrics": _regression_training_metrics(targets=targets, predictions=predictions),
    }


def predict_regression(*, row: dict[str, float], model: dict[str, Any]) -> float:
    if regression_kind(model) == "elastic_net_regression":
        return predict_elastic_net([row], model)[0]
    return predict_xgboost([row], model)[0]


def _regression_training_metrics(
    *, targets: list[float], predictions: list[float]
) -> dict[str, float | int | str | None]:
    return {**_RegressionSample(targets, predictions).scores(), "train_count": len(targets)}
