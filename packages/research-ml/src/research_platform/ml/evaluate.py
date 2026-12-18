
from __future__ import annotations

from pathlib import Path
from typing import Any

from ._regression import predict_elastic_net, regression_targets
from ._validation import binary_targets, finite_float, integer, regression_kind, table_reference
from ._xgboost import predict_xgboost
from .metrics import _RegressionSample, _classification_summary, regression_scores
from .train import _predict_probabilities

_DEFAULT_SEED = 23
_DEFAULT_CONFIDENCE = 0.95


def evaluate_logistic_regression(
    *,
    feature_rows: list[dict[str, float]],
    targets: list[int],
    model: dict[str, Any],
    target_column: str,
    table_path: str | Path,
) -> dict[str, Any]:
    probabilities = _predict_probabilities(feature_rows, model)
    if not isinstance(target_column, str) or target_column != model["target_column"]:
        raise ValueError("Evaluation target_column must match the fitted target.")
    labels = binary_targets(targets, len(probabilities), training=False)
    summary, predicted = _classification_summary(labels, probabilities)
    predictions = [
        {"row_number": index, "probability": probability, "predicted": int(label), "actual": target}
        for index, (probability, label, target) in enumerate(
            zip(probabilities.tolist(), predicted.tolist(), labels, strict=True)
        )
    ]
    return {
        "kind": "logistic_regression_evaluation",
        "table_path": table_reference(table_path),
        "target_column": target_column,
        "feature_columns": list(model["feature_columns"]),
        **summary,
        "predictions": predictions,
    }


def evaluate_regression_model(
    *,
    feature_rows: list[dict[str, float]],
    targets: list[float],
    model: dict[str, Any],
    target_column: str,
    table_path: str | Path,
    bootstrap_iterations: int | None = 1000,
    bootstrap_seed: int = _DEFAULT_SEED,
    confidence_level: float = _DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    """Pass bootstrap_iterations=None for point estimates without row resampling."""
    if regression_kind(model) == "elastic_net_regression":
        return evaluate_elastic_net_regression(
            feature_rows=feature_rows,
            targets=targets,
            model=model,
            target_column=target_column,
            table_path=table_path,
            bootstrap_iterations=bootstrap_iterations,
            bootstrap_seed=bootstrap_seed,
            confidence_level=confidence_level,
        )
    return evaluate_xgboost_regression(
        feature_rows=feature_rows,
        targets=targets,
        model=model,
        target_column=target_column,
        table_path=table_path,
        bootstrap_iterations=bootstrap_iterations,
        bootstrap_seed=bootstrap_seed,
        confidence_level=confidence_level,
    )


def evaluate_elastic_net_regression(
    *,
    feature_rows: list[dict[str, float]],
    targets: list[float],
    model: dict[str, Any],
    target_column: str,
    table_path: str | Path,
    bootstrap_iterations: int | None = 1000,
    bootstrap_seed: int = _DEFAULT_SEED,
    confidence_level: float = _DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    predictions = predict_elastic_net(feature_rows, model)
    if not isinstance(target_column, str) or target_column != model["target_column"]:
        raise ValueError("Evaluation target_column must match the fitted target.")
    return _evaluate_regression_predictions(
        predictions=predictions,
        targets=targets,
        model=model,
        target_column=target_column,
        table_path=table_path,
        bootstrap_iterations=bootstrap_iterations,
        bootstrap_seed=bootstrap_seed,
        confidence_level=confidence_level,
    )


def evaluate_xgboost_regression(
    *,
    feature_rows: list[dict[str, float]],
    targets: list[float],
    model: dict[str, Any],
    target_column: str,
    table_path: str | Path,
    bootstrap_iterations: int | None = 1000,
    bootstrap_seed: int = _DEFAULT_SEED,
    confidence_level: float = _DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    if regression_kind(model) != "xgboost_regression":
        raise ValueError("Expected a fitted xgboost_regression model.")
    if not isinstance(target_column, str) or target_column != model.get("target_column"):
        raise ValueError("Evaluation target_column must match the fitted target.")
    if not isinstance(feature_rows, (list, tuple)) or not feature_rows:
        raise ValueError("Evaluation requires at least one row.")
    targets = regression_targets(targets, len(feature_rows)).tolist()
    return _evaluate_regression_predictions(
        predictions=predict_xgboost(feature_rows, model),
        targets=targets,
        model=model,
        target_column=target_column,
        table_path=table_path,
        bootstrap_iterations=bootstrap_iterations,
        bootstrap_seed=bootstrap_seed,
        confidence_level=confidence_level,
    )


def _evaluate_regression_predictions(
    *,
    predictions: list[float],
    targets: list[float],
    model: dict[str, Any],
    target_column: str,
    table_path: str | Path,
    bootstrap_iterations: int | None,
    bootstrap_seed: int,
    confidence_level: float,
) -> dict[str, Any]:
    if bootstrap_iterations is None:
        seed = integer(bootstrap_seed, "bootstrap_seed")
        level = finite_float(confidence_level, "confidence_level")
        if seed != _DEFAULT_SEED or level != _DEFAULT_CONFIDENCE:
            raise ValueError("Leave bootstrap_seed and confidence_level at their defaults when skipping resampling.")
        scores = regression_scores(actuals=targets, predictions=predictions)
        interval: dict[str, Any] = {"r2_ci_lower": None, "r2_ci_upper": None, "r2_ci_reason": "not_requested"}
    else:
        sample = _RegressionSample(targets, predictions, keep_rows=True)
        scores = sample.scores()
        result = sample.interval(iterations=bootstrap_iterations, confidence_level=confidence_level, seed=bootstrap_seed)
        interval = {
            "r2_ci_lower": result["lower"],
            "r2_ci_upper": result["upper"],
            "r2_ci_reason": result["reason"],
            "bootstrap_method": result["method"],
            "bootstrap_seed": result["seed"],
            "bootstrap_valid_draws": result["valid_draws"],
            "bootstrap_invalid_draws": result["invalid_draws"],
            "bootstrap_iterations": result["bootstrap_iterations"],
            "confidence_level": result["confidence_level"],
        }
    prediction_rows = [
        {
            "row_number": row_number,
            "predicted": predicted,
            "actual": actual,
            "residual": actual - predicted,
        }
        for row_number, (actual, predicted) in enumerate(zip(map(float, targets), predictions, strict=True))
    ]
    return {
        "kind": f"{model['kind']}_evaluation",
        "table_path": table_reference(table_path),
        "target_column": target_column,
        "feature_columns": list(model["feature_columns"]),
        "metrics": {**scores, "test_count": len(targets), **interval},
        "predictions": prediction_rows,
    }
