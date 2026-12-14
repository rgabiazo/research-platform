"""Fit on training rows and score held-out rows of the same verified partition."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import zip_longest
from pathlib import Path
from typing import Any, Literal, TypedDict, TypeVar, Unpack

from research_platform.ml.evaluate import evaluate_logistic_regression, evaluate_regression_model
from research_platform.ml.train import (
    RegressionSettings,
    fit_logistic_regression,
    fit_regression_model,
    regression_setting_names,
)

from ._identity import SCHEMA_VERSION, _CANONICAL, model_sha256, table_sha256, valid_digest
from ._tabular import _json_from_bytes, _rows_from_bytes, numeric_value
from .prep import _check_plan, _predictors
from .splits import _validate_split


class TrainingSettings(RegressionSettings, total=False):
    iterations: int


class EvaluationSettings(TypedDict, total=False):
    bootstrap_iterations: int
    bootstrap_seed: int


_IDENTITY = ("split_sha256", "input_table_sha256", "plan_sha256", "model_sha256")


def _partition(
    rows: list[dict[str, str]], split: dict[str, Any], target: str, *, prepared: bool,
) -> tuple[Iterator[str], str]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("Supply the ordered rows used to create the split.")
    labels = _validate_split(split, rows=rows, target_column=target, prepared=prepared)
    digest = table_sha256(rows, prepared=True) if prepared else split["table_sha256"]
    return labels, digest


_Target = TypeVar("_Target", int, float)


def _binary_label(value: str, column: str, number: int) -> int:
    if value not in ("0", "1"):
        raise ValueError(f"Binary target {column!r} must be exactly 0 or 1 at row {number}.")
    return int(value)


def _continuous_target(value: str, column: str, number: int) -> float:
    return numeric_value(value, column=column, row_number=number)


def _numeric_rows(
    rows: list[dict[str, str]], labels: Iterator[str], columns: list[str], target: str,
    *, partition: str, parse: Callable[[str, str, int], _Target],
) -> tuple[list[dict[str, float]], list[_Target]]:
    """Check every cell used for prediction, retaining only the requested partition."""

    features = []
    targets = []
    for number, (row, label) in enumerate(zip(rows, labels, strict=True), 1):
        value = parse(row[target], target, number)
        predictors = {name: numeric_value(row[name], column=name, row_number=number) for name in columns}
        if label == partition:
            features.append(predictors)
            targets.append(value)
    return features, targets


def fit_partition_model(
    *,
    rows: list[dict[str, str]],
    split_manifest: dict[str, Any],
    target_column: str,
    table_path: str | Path,
    kind: str,
    feature_columns: list[str] | None = None,
    plan: dict[str, Any] | None = None,
    **settings: Unpack[TrainingSettings],
) -> dict[str, Any]:
    """Train on the split source or the exact output of an explicit preprocessing plan."""

    labels, digest = _partition(rows, split_manifest, target_column, prepared=plan is not None)
    fieldnames = list(rows[0])
    if plan is not None:
        _check_plan(plan, fieldnames, split_manifest)
        if digest != plan["prepared_table_sha256"]:
            raise ValueError("Prepared table differs from the preprocessing plan. Regenerate the features.")
        if feature_columns is not None and feature_columns != plan["feature_columns"]:
            raise ValueError("Training predictors and their order must match the preprocessing plan.")
        feature_columns = plan["feature_columns"]
    columns = _predictors(fieldnames, target_column, feature_columns)
    if kind == "logistic_regression":
        if settings.keys() - {"learning_rate", "iterations"}:
            raise ValueError("Logistic regression accepts only learning_rate and iterations.")
        features, classes = _numeric_rows(rows, labels, columns, target_column, partition="train", parse=_binary_label)
        model = fit_logistic_regression(
            feature_rows=features, targets=classes, feature_columns=columns, target_column=target_column,
            table_path=table_path, learning_rate=settings.get("learning_rate", 0.2),
            iterations=settings.get("iterations", 350),
        )
    else:
        features, targets = _numeric_rows(rows, labels, columns, target_column, partition="train", parse=_continuous_target)
        model = fit_regression_model(
            kind=kind, feature_rows=features, targets=targets, feature_columns=columns,
            target_column=target_column, table_path=table_path, **settings,
        )
    model.update(
        schema_version=SCHEMA_VERSION,
        split_sha256=split_manifest["split_sha256"],
        input_table_sha256=digest,
        plan_sha256=plan["plan_sha256"] if plan is not None else None,
    )
    model["model_sha256"] = model_sha256(model)
    return model


def _check_model(model: dict[str, Any], *, task: str, target_column: str) -> None:
    required = {"schema_version", "table_path", "target_column", "feature_columns", "kind", "training_metrics", *_IDENTITY}
    if not isinstance(model, dict) or not required.issubset(model):
        raise ValueError("Incomplete or unbound model. Retrain before evaluation.")
    if model["target_column"] != target_column:
        raise ValueError("Model target_column must match --target-column.")
    kind = model["kind"]
    if task == "classification" and kind == "logistic_regression":
        required.update({"learning_rate", "iterations", "intercept", "weights"})
        metric_fields = {"accuracy"}
    elif task == "regression" and kind in ("elastic_net_regression", "xgboost_regression"):
        required.update(regression_setting_names(kind))
        if kind == "elastic_net_regression":
            required.update({
                "intercept", "coefficients", "coordinate_system", "feature_offsets", "target_offset", "shifted_intercept"
            })
        else:
            required.add("booster")
        metric_fields = {"train_count", "mae", "mse", "r2", "r2_reason"}
    else:
        raise ValueError("Model kind does not match the requested evaluation task.")
    metrics = model["training_metrics"]
    if (
        model.keys() != required
        or type(model["schema_version"]) is not int or model["schema_version"] != SCHEMA_VERSION
        or not isinstance(model["table_path"], str) or not model["table_path"].strip()
        or not isinstance(metrics, dict) or metrics.keys() != metric_fields
        or not all(valid_digest(model[key]) for key in _IDENTITY if key != "plan_sha256" or model[key] is not None)
    ):
        raise ValueError("Invalid model fields or schema version. Retrain before evaluation.")
    try:
        digest = model_sha256(model)
    except (TypeError, RecursionError) as exc:
        raise ValueError("Invalid model contents. Retrain before evaluation.") from exc
    if digest != model["model_sha256"]:
        raise ValueError("Model contents differ from model_sha256. Retrain before evaluation.")


def evaluate_partition_model(
    *,
    rows: list[dict[str, str]],
    split_manifest: dict[str, Any],
    target_column: str,
    table_path: str | Path,
    task: Literal["classification", "regression"],
    model: dict[str, Any],
    **settings: Unpack[EvaluationSettings],
) -> dict[str, Any]:
    """Evaluate a bound model on the held-out rows in table order."""

    if settings.keys() - EvaluationSettings.__optional_keys__:
        raise ValueError("Only bootstrap_iterations and bootstrap_seed are supported for regression evaluation.")
    _check_model(model, task=task, target_column=target_column)
    labels, digest = _partition(rows, split_manifest, target_column, prepared=model["plan_sha256"] is not None)
    if model["input_table_sha256"] != digest or model["split_sha256"] != split_manifest["split_sha256"]:
        raise ValueError("Evaluation requires the exact table and split used for training.")
    if task == "regression" and model["training_metrics"]["train_count"] != len(split_manifest["train_rows"]):
        raise ValueError("Model train_count differs from the training split.")
    columns = _predictors(list(rows[0]), target_column, model["feature_columns"])
    if task == "classification":
        if settings:
            raise ValueError("Bootstrap settings apply only to regression.")
        features, classes = _numeric_rows(rows, labels, columns, target_column, partition="test", parse=_binary_label)
        report = evaluate_logistic_regression(
            feature_rows=features, targets=classes, model=model, target_column=target_column, table_path=table_path,
        )
    else:
        features, targets = _numeric_rows(rows, labels, columns, target_column, partition="test", parse=_continuous_target)
        report = evaluate_regression_model(
            feature_rows=features, targets=targets, model=model, target_column=target_column,
            table_path=table_path, **settings,
        )
    # ML numbers its input batch. We selected held-out rows in source-table order.
    for prediction, index in zip(report["predictions"], sorted(split_manifest["test_rows"]), strict=True):
        prediction["row_number"] = index
    report.update({key: model[key] for key in _IDENTITY})
    return report


def validate_tabular_model(
    *,
    model_bytes: bytes,
    rows: list[dict[str, str]],
    split_manifest: dict[str, Any],
    plan: dict[str, Any],
    target_column: str,
    feature_columns: list[str],
    table_path: str,
    kind: str,
    learning_rate: float,
    iterations: int,
) -> None:
    """Reproduce the local logistic fit before publishing staged model bytes."""

    model = _json_from_bytes(model_bytes, path="model.json")
    _check_model(model, task="classification", target_column=target_column)
    if kind != "logistic_regression" or model["table_path"] != table_path:
        raise ValueError("Model kind or table reference differs from the reviewed run.")
    expected = fit_partition_model(
        rows=rows, split_manifest=split_manifest, plan=plan, target_column=target_column,
        feature_columns=feature_columns, table_path=table_path, kind=kind,
        learning_rate=learning_rate, iterations=iterations,
    )
    if model["model_sha256"] != expected["model_sha256"]:
        raise ValueError("Model output differs from the reviewed training fit.")


def validate_tabular_evaluation(
    *,
    evaluation_bytes: bytes,
    model_bytes: bytes,
    split_bytes: bytes,
    features_bytes: bytes,
    table_path: str | Path,
    target_column: str,
    feature_columns: list[str],
) -> None:
    """Rescore the reviewed local logistic model and verify the entire staged report."""

    model = _json_from_bytes(model_bytes, path="model.json")
    if model.get("feature_columns") != feature_columns:
        raise ValueError("Model predictors differ from the reviewed evaluation predictors.")
    split = _json_from_bytes(split_bytes, path="split.json")
    _, rows = _rows_from_bytes(features_bytes, path=table_path)
    expected = evaluate_partition_model(
        rows=rows, split_manifest=split, model=model, target_column=target_column,
        table_path=table_path, task="classification",
    )
    del rows
    report = _json_from_bytes(evaluation_bytes, path="evaluation.json")
    # Compare JSON types as well as values without building two full serialized reports.
    chunks = zip_longest(_CANONICAL.iterencode(report), _CANONICAL.iterencode(expected))
    if any(actual != wanted for actual, wanted in chunks):
        raise ValueError("Evaluation report differs from the reviewed model's held-out predictions or metrics.")
