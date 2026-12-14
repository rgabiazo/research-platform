
from __future__ import annotations

from pathlib import Path
from typing import Any

from ._regression import predict_elastic_net, regression_targets
from ._validation import binary_targets, regression_kind, table_reference
from ._xgboost import predict_xgboost
from .metrics import _RegressionSample
from .train import _predict_probabilities


def evaluate_logistic_regression(
    *,
    feature_rows: list[dict[str, float]],
    targets: list[int],
    model: dict[str, Any],
    target_column: str,
    table_path: str | Path,
) -> dict[str, Any]:
    import numpy as np

    probabilities = _predict_probabilities(feature_rows, model)
    if not isinstance(target_column, str) or target_column != model["target_column"]:
        raise ValueError("Evaluation target_column must match the fitted target.")
    total = len(probabilities)
    labels = binary_targets(targets, total, training=False)
    actual = np.asarray(labels, dtype=bool)
    predicted = probabilities >= 0.5
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted & ~actual))
    tn = int(np.count_nonzero(~predicted & ~actual))
    fn = int(np.count_nonzero(~predicted & actual))
    clipped = np.clip(probabilities, 1e-9, 1 - 1e-9)
    log_loss = -np.log(np.where(actual, clipped, 1 - clipped)).mean()
    predictions = [
        {"row_number": index, "probability": probability, "predicted": int(label), "actual": target}
        for index, (probability, label, target) in enumerate(
            zip(probabilities.tolist(), predicted.tolist(), labels, strict=True)
        )
    ]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    accuracy = (tp + tn) / total
    return {
        "kind": "logistic_regression_evaluation",
        "table_path": table_reference(table_path),
        "target_column": target_column,
        "feature_columns": list(model["feature_columns"]),
        "metrics": {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "log_loss": float(log_loss),
            "test_count": total,
        },
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "predictions": predictions,
    }


def evaluate_regression_model(
    *,
    feature_rows: list[dict[str, float]],
    targets: list[float],
    model: dict[str, Any],
    target_column: str,
    table_path: str | Path,
    bootstrap_iterations: int = 1000,
    bootstrap_seed: int = 23,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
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
    bootstrap_iterations: int = 1000,
    bootstrap_seed: int = 23,
    confidence_level: float = 0.95,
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
    bootstrap_iterations: int = 1000,
    bootstrap_seed: int = 23,
    confidence_level: float = 0.95,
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
    bootstrap_iterations: int,
    bootstrap_seed: int,
    confidence_level: float,
) -> dict[str, Any]:
    sample = _RegressionSample(targets, predictions, keep_rows=True)
    scores = sample.scores()
    r2_interval = sample.interval(
        iterations=bootstrap_iterations,
        confidence_level=confidence_level,
        seed=bootstrap_seed,
    )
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
        "metrics": {
            **scores,
            "test_count": len(targets),
            "r2_ci_lower": r2_interval["lower"],
            "r2_ci_upper": r2_interval["upper"],
            "r2_ci_reason": r2_interval["reason"],
            "bootstrap_method": r2_interval["method"],
            "bootstrap_seed": r2_interval["seed"],
            "bootstrap_valid_draws": r2_interval["valid_draws"],
            "bootstrap_invalid_draws": r2_interval["invalid_draws"],
            "bootstrap_iterations": r2_interval["bootstrap_iterations"],
            "confidence_level": r2_interval["confidence_level"],
        },
        "predictions": prediction_rows,
    }
