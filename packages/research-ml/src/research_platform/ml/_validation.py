from __future__ import annotations

import math
import operator
import sys
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


def integer(value: Any, name: str) -> int:
    if isinstance(value, Integral) and not isinstance(value, bool):
        try:
            return operator.index(value)
        except TypeError:
            pass
    raise ValueError(f"{name} must be an integer.")


def finite_float(value: Any, name: str) -> float:
    """Require a real number that survives conversion to float64."""
    if type(value) is float and math.isfinite(value):
        return value
    message = f"{name} must be a finite number exactly representable as float64."
    if type(value) is not int:
        if not isinstance(value, Real) or isinstance(value, bool):
            raise ValueError(message)
        if isinstance(value, Integral):
            value = integer(value, name)
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(number) or number != value:
        raise ValueError(message)
    return number


def table_reference(path: str | Path) -> str:
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError("table_path must be a nonempty path.")
    return str(Path(path))


def validate_columns(feature_columns: list[str], target_column: str) -> list[str]:
    if not isinstance(target_column, str) or not target_column.strip():
        raise ValueError("target_column must be a nonempty column name.")
    if not isinstance(feature_columns, (list, tuple)) or not feature_columns:
        raise ValueError("feature_columns must be a nonempty ordered list.")
    if any(not isinstance(name, str) or not name.strip() for name in feature_columns):
        raise ValueError("Each feature column must have a nonempty name.")
    if len(set(feature_columns)) != len(feature_columns) or target_column in feature_columns:
        raise ValueError("Feature columns must be unique and exclude the target column.")
    return list(feature_columns)


def feature_matrix(feature_rows: list[dict[str, float]], columns: list[str]) -> np.ndarray:
    import numpy as np

    if not isinstance(feature_rows, (list, tuple)) or not feature_rows:
        raise ValueError("Supply at least one feature row in order.")
    matrix = np.empty((len(feature_rows), len(columns)), dtype=np.float64)
    for index, row in enumerate(feature_rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"Feature row {index} must be a mapping.")
        try:
            matrix[index] = [finite_float(row.get(name), name) for name in columns]
        except ValueError as exc:
            missing = [name for name in columns if name not in row]
            if missing:
                raise ValueError(f"Feature row {index} is missing columns {missing}.") from exc
            raise ValueError(f"Feature row {index}: {exc}") from exc
    return matrix


def binary_targets(targets: list[int], count: int, *, training: bool) -> list[int]:
    if not isinstance(targets, (list, tuple)) or len(targets) != count:
        raise ValueError("Supply one ordered target per feature row.")
    labels = []
    for index, target in enumerate(targets):
        label = finite_float(target, "Target")
        if label not in (0, 1):
            raise ValueError(f"Target at row {index} must be 0 or 1.")
        labels.append(int(label))
    if training and len(set(labels)) != 2:
        raise ValueError("Logistic regression training requires both classes 0 and 1.")
    return labels


def logistic_settings(learning_rate: float, iterations: int, *, training_rows: int = 2) -> tuple[float, int]:
    """Use the smallest binary training set when checking a saved model without its rows."""

    rate = finite_float(learning_rate, "learning_rate")
    if rate <= 0:
        raise ValueError("learning_rate must be positive.")
    count = integer(training_rows, "training_rows")
    if not 2 <= count <= sys.maxsize:
        raise ValueError("training_rows must be a valid sequence length of at least two.")
    if rate / count == 0:
        raise ValueError("learning_rate is too small for this batch size.")
    steps = integer(iterations, "iterations")
    if steps <= 0:
        raise ValueError("iterations must be a positive integer.")
    return rate, steps


def validate_logistic_model(model: dict[str, Any]) -> tuple[list[str], list[float], float]:
    kind = model.get("kind") if isinstance(model, Mapping) else None
    if not isinstance(kind, str) or kind != "logistic_regression":
        raise ValueError("Expected a fitted logistic_regression model.")
    table_reference(model.get("table_path"))
    columns = validate_columns(model.get("feature_columns"), model.get("target_column"))
    logistic_settings(model.get("learning_rate"), model.get("iterations"))
    metrics = model.get("training_metrics")
    if not isinstance(metrics, Mapping) or not 0 <= finite_float(metrics.get("accuracy"), "accuracy") <= 1:
        raise ValueError("Expected training_metrics with accuracy between 0 and 1.")
    weights = model.get("weights")
    if not isinstance(weights, Mapping) or weights.keys() != set(columns):
        raise ValueError("Model weights must match the feature columns exactly.")
    coefficients = [finite_float(weights[name], f"Weight for {name}") for name in columns]
    return columns, coefficients, finite_float(model.get("intercept"), "intercept")


def regression_kind(model: dict[str, Any]) -> str:
    kind = model.get("kind") if isinstance(model, Mapping) else None
    if not isinstance(kind, str) or kind not in {"elastic_net_regression", "xgboost_regression"}:
        raise ValueError("Expected an elastic_net_regression or xgboost_regression model.")
    return kind


def regression_seed(random_state: int) -> int:
    seed = integer(random_state, "random_state")
    if not 0 <= seed < 2**32:
        raise ValueError("random_state must be between 0 and 2**32 - 1.")
    return seed


def elastic_net_settings(
    alpha: float, l1_ratio: float, max_iter: int, random_state: int
) -> tuple[float, float, int, int]:
    penalty = finite_float(alpha, "alpha")
    ratio = finite_float(l1_ratio, "l1_ratio")
    steps = integer(max_iter, "max_iter")
    if penalty <= 0:
        raise ValueError("ElasticNet requires positive alpha. For no penalty, use an explicit OLS estimator.")
    if not 0 <= ratio <= 1:
        raise ValueError("l1_ratio must be between 0 and 1 inclusive.")
    if steps < 1:
        raise ValueError("max_iter must be positive.")
    return penalty, ratio, steps, regression_seed(random_state)


def validate_regression_metrics(metrics: dict[str, Any], *, allow_legacy: bool) -> None:
    if not isinstance(metrics, Mapping) or "r2" not in metrics:
        raise ValueError("Expected regression training_metrics including r2.")
    count = integer(metrics.get("train_count"), "train_count")
    if count < 1 or finite_float(metrics.get("mse"), "mse") < 0:
        raise ValueError("Expected positive train_count and nonnegative training MSE.")
    r2 = metrics["r2"]
    legacy = allow_legacy and "mae" not in metrics and "r2_reason" not in metrics
    if legacy or r2 is not None:
        if count < 2:
            raise ValueError("Defined training R² requires at least two rows.")
        if finite_float(r2, "r2") > 1:
            raise ValueError("Training R² must be at most 1.")
    if legacy:
        return
    if finite_float(metrics.get("mae"), "mae") < 0 or "r2_reason" not in metrics:
        raise ValueError("Expected nonnegative training MAE and an r2_reason field.")
    reason = metrics["r2_reason"]
    if r2 is None:
        expected = "insufficient_rows" if count == 1 else "constant_target"
        if not isinstance(reason, str) or reason != expected:
            raise ValueError("Undefined training R² requires a consistent reason.")
    elif reason is not None:
        raise ValueError("Defined training R² requires a null r2_reason.")
