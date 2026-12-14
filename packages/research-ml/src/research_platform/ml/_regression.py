from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ._linear import linear_sums
from ._validation import (
    elastic_net_settings,
    feature_matrix,
    finite_float,
    regression_kind,
    table_reference,
    validate_columns,
    validate_regression_metrics,
)
from .metrics import _check_vector

if TYPE_CHECKING:
    import numpy as np


_COORDINATES = {"coordinate_system", "feature_offsets", "target_offset", "shifted_intercept"}


def regression_targets(targets: list[float], count: int) -> np.ndarray:
    import numpy as np

    _check_vector(targets, "targets")
    if len(targets) != count:
        raise ValueError("Supply one target per feature row.")
    return np.asarray([finite_float(value, "Target") for value in targets])


def _raw_intercept(offsets: list[float], weights: list[float], target: float, shifted: float) -> Fraction:
    # Retain every product and both intercept terms for rows subject to cancellation.
    value = Fraction(target) + Fraction(shifted)
    for offset, weight in zip(offsets, weights, strict=True):
        if offset and weight:
            value -= Fraction(offset) * Fraction(weight)
    try:
        rounded = float(value)
    except OverflowError as exc:
        raise ValueError("Cannot represent the raw intercept. Please rescale the data.") from exc
    if value and rounded == 0:
        raise ValueError("Cannot represent the raw intercept. Please rescale the data.")
    return value


def fit_elastic_terms(
    matrix: np.ndarray,
    targets: list[float],
    columns: list[str],
    *,
    alpha: float,
    l1_ratio: float,
    max_iter: int,
    random_state: int,
) -> tuple[dict[str, Any], list[float]]:
    import numpy as np

    y = regression_targets(targets, len(matrix))

    # Translate one-sided ranges toward zero without changing units or the penalty.
    offsets = np.clip(0.0, matrix.min(axis=0), matrix.max(axis=0))
    target = float(np.clip(0.0, y.min(), y.max()))
    y -= target
    if not y.any():
        weights = np.zeros(len(columns))
        shifted = 0.0
    else:
        try:
            from sklearn.exceptions import ConvergenceWarning
            from sklearn.linear_model import ElasticNet
        except ModuleNotFoundError as exc:
            raise RuntimeError("ElasticNet regression requires scikit-learn to be installed.") from exc

        estimator = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=max_iter, random_state=random_state)
        failure = "ElasticNet did not converge reliably. Please rescale the data or increase max_iter."
        try:
            with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise", divide="raise"):
                warnings.simplefilter("error", ConvergenceWarning)
                warnings.simplefilter("error", RuntimeWarning)
                estimator.fit(matrix - offsets, y)
        except (ConvergenceWarning, RuntimeWarning, FloatingPointError, OverflowError) as exc:
            raise ValueError(failure) from exc
        weights = estimator.coef_
        shifted = float(estimator.intercept_)
        if (
            not np.isfinite(weights).all()
            or not math.isfinite(shifted)
            or not math.isfinite(estimator.dual_gap_)
            or not 0 <= estimator.n_iter_ <= max_iter
            or (estimator.n_iter_ == 0 and weights.any())
        ):
            raise ValueError(failure)

    coefficients = weights.tolist()
    origins = offsets.tolist()
    intercept = _raw_intercept(origins, coefficients, target, shifted)
    terms = {
        "coordinate_system": "translated_v1",
        "feature_offsets": dict(zip(columns, origins, strict=True)),
        "target_offset": target,
        "shifted_intercept": shifted,
        "intercept": float(intercept),
        "coefficients": dict(zip(columns, coefficients, strict=True)),
    }
    return terms, linear_sums(matrix, weights, intercept, target_offset=target).tolist()


def _parameters(values: dict[str, float], columns: list[str], name: str) -> list[float]:
    if not isinstance(values, Mapping) or values.keys() != set(columns):
        raise ValueError(f"{name} must match the fitted feature columns exactly.")
    return [finite_float(values[column], f"{name} for {column}") for column in columns]


def predict_elastic_net(feature_rows: list[dict[str, float]], model: dict[str, Any]) -> list[float]:
    import numpy as np

    if regression_kind(model) != "elastic_net_regression":
        raise ValueError("Expected a fitted elastic_net_regression model.")
    table_reference(model.get("table_path"))
    columns = validate_columns(model.get("feature_columns"), model.get("target_column"))
    elastic_net_settings(model.get("alpha"), model.get("l1_ratio"), model.get("max_iter"), model.get("random_state"))
    weights = _parameters(model.get("coefficients"), columns, "coefficients")
    intercept = finite_float(model.get("intercept"), "intercept")
    translated = not _COORDINATES.isdisjoint(model)
    validate_regression_metrics(model.get("training_metrics"), allow_legacy=not translated)
    matrix = feature_matrix(feature_rows, columns)
    coefficients = np.asarray(weights)
    if not translated:
        return linear_sums(matrix, coefficients, intercept).tolist()

    system = model.get("coordinate_system")
    if not isinstance(system, str) or system != "translated_v1":
        raise ValueError("Expected the translated_v1 coordinate system.")
    offsets = _parameters(model.get("feature_offsets"), columns, "feature_offsets")
    target = finite_float(model.get("target_offset"), "target_offset")
    shifted = finite_float(model.get("shifted_intercept"), "shifted_intercept")
    exact = _raw_intercept(offsets, weights, target, shifted)
    if intercept != float(exact):
        raise ValueError("Raw intercept is inconsistent with the fitted coordinates.")
    return linear_sums(matrix, coefficients, exact, target_offset=target).tolist()
