from __future__ import annotations

import base64
import importlib
import json
from typing import TYPE_CHECKING, Any

from ._regression import regression_targets
from ._validation import (
    feature_matrix,
    finite_float,
    integer,
    regression_kind,
    regression_seed,
    table_reference,
    validate_columns,
    validate_regression_metrics,
)
from .metrics import _check_vector

if TYPE_CHECKING:
    import numpy as np


_OBJECTIVE = "reg:squarederror"
_BACKEND_ERRORS = (ValueError, TypeError, RuntimeError, ArithmeticError, OSError)


def _require_xgboost() -> Any:
    try:
        return importlib.import_module("xgboost")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "XGBoost regression requires the optional xgboost dependency. Install research-ml[xgboost] or xgboost."
        ) from exc


def xgboost_settings(options: dict[str, Any]) -> dict[str, int | float]:
    import numpy as np

    rounds = integer(options.get("n_estimators"), "n_estimators")
    depth = integer(options.get("max_depth"), "max_depth")
    if rounds < 1 or depth < 0:
        raise ValueError("XGBoost requires positive n_estimators and nonnegative max_depth.")
    settings: dict[str, int | float] = {
        "n_estimators": rounds, "max_depth": depth, "random_state": regression_seed(options.get("random_state"))
    }
    for name in ("learning_rate", "subsample", "colsample_bytree"):
        value = finite_float(options.get(name), name)
        if not 0 < value <= 1 or np.float32(value) == 0:
            raise ValueError(f"XGBoost {name} must be positive in float32 and at most 1.")
        settings[name] = value
    return settings


def _as_float32(values: np.ndarray, *, training_columns: list[str] | None = None) -> np.ndarray:
    import numpy as np

    with np.errstate(over="ignore", under="ignore"):
        result = values.astype(np.float32)
    if not np.isfinite(result).all() or np.any((values != 0) & (result == 0)):
        raise ValueError("XGBoost inputs must fit the float32 range. Please rescale the data.")
    if training_columns is not None:
        varies = values.min(axis=0) != values.max(axis=0)
        collapsed = np.flatnonzero(varies & (result.min(axis=0) == result.max(axis=0)))
        if collapsed.size:
            name = training_columns[collapsed[0]]
            raise ValueError(
                f"XGBoost float32 conversion removes all variation in {name!r}. "
                "Please center or rescale using training data only."
            )
    return result


def _matrix(feature_rows: list[dict[str, float]], columns: list[str], *, training: bool) -> np.ndarray:
    if any(char in name for name in columns for char in "[]<\x00"):
        raise ValueError("XGBoost feature names cannot contain '[', ']', '<' or NUL. Rename the affected columns.")
    return _as_float32(feature_matrix(feature_rows, columns), training_columns=columns if training else None)


def _score(
    backend: Any, raw: bytes | bytearray, matrix: np.ndarray, columns: list[str], rounds: int, *, require_names: bool
) -> list[float]:
    try:
        booster = backend.Booster()
        booster.load_model(bytearray(raw))
        names = booster.feature_names
        width = integer(booster.num_features(), "XGBoost feature count")
        count = integer(booster.num_boosted_rounds(), "XGBoost round count")
        objective = json.loads(booster.save_config())["learner"]["objective"]["name"]
    except (*_BACKEND_ERRORS, KeyError, AttributeError) as exc:
        raise ValueError("Cannot load or inspect the XGBoost booster. Check the saved model and version.") from exc
    if width != len(columns) or ((require_names or names is not None) and names != columns):
        raise ValueError("XGBoost booster features must match the declared columns in order.")
    if objective != _OBJECTIVE or count != rounds:
        raise ValueError("XGBoost booster must use reg:squarederror and match n_estimators.")
    try:
        output = booster.predict(backend.DMatrix(matrix, feature_names=columns))
    except _BACKEND_ERRORS as exc:
        raise ValueError("XGBoost prediction failed. Check the model and feature data.") from exc
    _check_vector(output, "XGBoost predictions")
    if len(output) != len(matrix):
        raise ValueError("XGBoost must return one prediction per row.")
    return [finite_float(value, "XGBoost prediction") for value in output]


def fit_booster(
    feature_rows: list[dict[str, float]], targets: list[float], columns: list[str], settings: dict[str, Any]
) -> tuple[str, list[float]]:
    matrix = _matrix(feature_rows, columns, training=True)
    y = _as_float32(regression_targets(targets, len(matrix)), training_columns=["target"])
    backend = _require_xgboost()
    try:
        estimator = backend.XGBRegressor(objective=_OBJECTIVE, **settings)
        estimator.fit(matrix, y)
        booster = estimator.get_booster()
        if booster.feature_names is None:
            booster.feature_names = columns
        raw = booster.save_raw(raw_format="ubj")
    except _BACKEND_ERRORS as exc:
        raise ValueError("Cannot fit or save the XGBoost model. Check the data and estimator settings.") from exc
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        raise ValueError("XGBoost did not save a nonempty booster.")
    predictions = _score(backend, raw, matrix, columns, settings["n_estimators"], require_names=True)
    return base64.b64encode(raw).decode("ascii"), predictions


def predict_xgboost(feature_rows: list[dict[str, float]], model: dict[str, Any]) -> list[float]:
    if regression_kind(model) != "xgboost_regression":
        raise ValueError("Expected a fitted xgboost_regression model.")
    table_reference(model.get("table_path"))
    columns = validate_columns(model.get("feature_columns"), model.get("target_column"))
    settings = xgboost_settings(model)
    validate_regression_metrics(model.get("training_metrics"), allow_legacy=True)
    encoded = model.get("booster")
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("Expected a nonempty base64 XGBoost booster.")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise ValueError("Invalid base64 XGBoost booster.") from exc
    if base64.b64encode(raw).decode("ascii") != encoded:
        raise ValueError("Expected canonical base64 for the XGBoost booster.")
    matrix = _matrix(feature_rows, columns, training=False)
    return _score(_require_xgboost(), raw, matrix, columns, settings["n_estimators"], require_names=False)
