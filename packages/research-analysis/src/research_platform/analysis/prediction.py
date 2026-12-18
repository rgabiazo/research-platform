"""Fit on training rows and score held-out rows of the same verified partition."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from copy import deepcopy
from itertools import zip_longest
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypedDict, TypeVar, Unpack

from research_platform.ml.evaluate import evaluate_logistic_regression, evaluate_regression_model
from research_platform.ml.train import (
    RegressionSettings,
    fit_logistic_regression,
    fit_regression_model,
    logistic_settings,
    regression_setting_names,
)

from research_platform.ml.uncertainty import bootstrap_prediction_intervals

from ._identity import SCHEMA_VERSION, _CANONICAL, _document_sha256, model_sha256, table_sha256, valid_digest
from ._tabular import _json_from_bytes, _rows_from_bytes, numeric_value
from .prep import _check_plan, _fit_standardization, _predictors, _settings_match
from .splits import _create_split, _validate_split


class TrainingSettings(RegressionSettings, total=False):
    iterations: int


class EvaluationSettings(TypedDict, total=False):
    bootstrap_iterations: int
    bootstrap_seed: int


_IDENTITY = ("split_sha256", "input_table_sha256", "plan_sha256", "model_sha256")


def _partition(
    rows: list[dict[str, str]], split: dict[str, Any], target: str, *, prepared: bool,
) -> tuple[Iterator[str], str, list[str] | None]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("Supply the ordered rows used to create the split.")
    labels, strata = _validate_split(split, rows=rows, target_column=target, prepared=prepared)
    digest = table_sha256(rows, prepared=True) if prepared else split["table_sha256"]
    return labels, digest, strata


_Target = TypeVar("_Target", int, float)


class _BinaryLabels(NamedTuple):
    positive: str
    negative: str

    def encode(self, value: str, column: str, number: int) -> int:
        if value not in self:
            raise ValueError(f"Binary target {column!r} at row {number} is outside the two training classes.")
        return int(value == self.positive)


def _training_labels(
    rows: list[dict[str, str]], indices: list[int], target: str, positive_label: str | None,
    *, option: str = "--positive-label",
) -> _BinaryLabels:
    observed: set[str] = set()
    for index in indices:
        value = rows[index][target]
        if value in observed:
            continue
        if (
            not value or value != value.strip()
            or re.search(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]", value)
            or re.fullmatch(r"[+-]?(?:nan|inf|infinity)", value.casefold())
        ):
            raise ValueError(
                f"Invalid binary target at row {index + 1}. Use nonblank labels without padding, "
                "control characters or nonfinite number names."
            )
        observed.add(value)
        if len(observed) > 2:
            raise ValueError(f"Binary target has more than two training classes at row {index + 1}.")
    if len(observed) != 2:
        raise ValueError(
            f"Binary classification requires both classes in training. Found {len(observed)} class "
            f"across {len(indices)} training rows. Check the split design."
        )
    if positive_label is None:
        if observed != {"0", "1"}:
            raise ValueError(f"Supply {option} for binary classes other than the exact labels 0 and 1.")
        positive_label = "1"
    if not isinstance(positive_label, str) or positive_label not in observed:
        raise ValueError(f"{option} must match one training class exactly.")
    observed.remove(positive_label)
    return _BinaryLabels(positive_label, observed.pop())


def validate_tabular_inputs(
    *,
    source_bytes: bytes,
    objective: str,
    unit_column: str,
    table_path: str | Path,
    target_column: str,
    feature_columns: list[str],
    seed: int,
    test_fraction: float,
    model_settings: Mapping[str, Any] | None = None,
    check_copied_cell: Callable[[str, str, int], None] | None = None,
) -> str | None:
    """Check binary split and predictor inputs. Return the positive class for training only."""

    positive, _ = plan_tabular_inputs(
        source_bytes=source_bytes, objective=objective, unit_column=unit_column, table_path=table_path,
        target_column=target_column, feature_columns=feature_columns, seed=seed, test_fraction=test_fraction,
        model_settings=model_settings, check_copied_cell=check_copied_cell,
    )
    return positive


def _training_sha256(
    *, split_sha256: str, plan_sha256: str | None, input_table_sha256: str, table_path: str,
    target_column: str, feature_columns: list[str], positive_label: str, learning_rate: float, iterations: int,
) -> str:
    # A training plan binds the prepared path even though the model itself is portable.
    recipe = {
        "schema_version": SCHEMA_VERSION, "kind": "logistic_regression",
        "split_sha256": split_sha256, "plan_sha256": plan_sha256, "input_table_sha256": input_table_sha256,
        "prepared_table_path": table_path, "target_column": target_column, "feature_columns": feature_columns,
        "positive_label": positive_label, "learning_rate": learning_rate, "iterations": iterations,
    }
    return _document_sha256(recipe, domain=b"research-platform:tabular-training:v1\n", digest_key="training_sha256")


def _verify_training(expected: str, actual: str) -> None:
    if not valid_digest(expected) or expected != actual:
        raise ValueError("Training inputs or settings differ from the reviewed plan. Check the run and its outputs.")


def plan_tabular_inputs(
    *,
    source_bytes: bytes,
    objective: str,
    unit_column: str,
    table_path: str | Path,
    target_column: str,
    feature_columns: list[str],
    seed: int,
    test_fraction: float,
    model_settings: Mapping[str, Any] | None = None,
    check_copied_cell: Callable[[str, str, int], None] | None = None,
    prepared_table_path: str | None = None,
) -> tuple[str | None, str | None]:
    """Check one source snapshot and optionally bind its fitted preprocessing to a training run."""

    if prepared_table_path is not None and (
        not isinstance(prepared_table_path, str) or not prepared_table_path.strip() or model_settings is None
    ):
        raise ValueError("A training plan requires a prepared table path and model settings.")
    names, rows = _rows_from_bytes(source_bytes, path=table_path)
    if target_column not in names:
        raise ValueError(f"Selected target_column {target_column!r} is not present in the feature table.")
    columns = _predictors(names, target_column, feature_columns, unit_column)
    split, labels = _create_split(
        rows=rows, table_path=table_path, target_column=target_column, seed=seed, test_fraction=test_fraction,
        objective=objective, unit_column=unit_column,
    )
    predictors = set(columns)
    copied = [name for name in names if name not in predictors]
    for number, row in enumerate(rows, 1):
        if prepared_table_path is None:  # Otherwise the fitted plan checks every predictor during projection.
            for column in columns:
                numeric_value(row[column], column=column, row_number=number)
        if check_copied_cell is not None:
            for column in copied:
                check_copied_cell(row[column], column, number)
    if model_settings is None:
        return None, None

    if not isinstance(model_settings, Mapping):
        raise ValueError("model_settings must be a mapping of logistic training settings.")
    allowed = {"kind", "feature_columns", "positive_label", "learning_rate", "iterations"}
    unused = model_settings.keys() - allowed
    if unused:
        raise ValueError(f"Unsupported logistic settings: {', '.join(sorted(map(str, unused)))}.")
    if model_settings.get("kind", "logistic_regression") != "logistic_regression":
        raise ValueError("Binary training requires kind=logistic_regression.")
    if model_settings.get("feature_columns", columns) != columns:
        raise ValueError("Training feature_columns must match the selected predictors in order.")

    training_rows = split["train_rows"]
    rate, iterations = logistic_settings(
        model_settings.get("learning_rate", 0.2), model_settings.get("iterations", 350),
        training_rows=len(training_rows),
    )
    positive = model_settings.get("positive_label")
    if "positive_label" in model_settings and not isinstance(positive, str):
        raise ValueError("positive_label must be text. Quote numeric labels.")
    label = _training_labels(rows, training_rows, target_column, positive, option="positive_label").positive
    if prepared_table_path is None:
        return label, None
    plan = _fit_standardization(
        rows=rows, feature_columns=columns, target_column=target_column, split_manifest=split,
        labels=labels, table_path=table_path,
    )
    return label, _training_sha256(
        split_sha256=split["split_sha256"], plan_sha256=plan["plan_sha256"],
        input_table_sha256=plan["prepared_table_sha256"], table_path=prepared_table_path,
        target_column=target_column, feature_columns=columns, positive_label=label,
        learning_rate=rate, iterations=iterations,
    )


def _continuous_target(value: str, column: str, number: int) -> float:
    return numeric_value(value, column=column, row_number=number)


def _numeric_rows(
    rows: list[dict[str, str]], labels: Iterator[str], columns: list[str], target: str,
    *, partition: str, parse: Callable[[str, str, int], _Target], validate_other: bool = True,
) -> tuple[list[dict[str, float]], list[_Target]]:
    """Read the selected partition, leaving final test cells unparsed during cross-validation."""

    features = []
    targets = []
    for number, (row, label) in enumerate(zip(rows, labels, strict=True), 1):
        if not validate_other and label != partition:
            continue
        value = parse(row[target], target, number)
        predictors = {name: numeric_value(row[name], column=name, row_number=number) for name in columns}
        if label == partition:
            features.append(predictors)
            targets.append(value)
    return features, targets


def _logistic_options(settings: TrainingSettings) -> TrainingSettings:
    if settings.keys() - {"learning_rate", "iterations"}:
        raise ValueError("Logistic regression accepts only learning_rate and iterations.")
    return {"learning_rate": settings.get("learning_rate", 0.2), "iterations": settings.get("iterations", 350)}


def fit_partition_model(
    *,
    rows: list[dict[str, str]],
    split_manifest: dict[str, Any],
    target_column: str,
    table_path: str | Path,
    kind: str,
    feature_columns: list[str] | None = None,
    plan: dict[str, Any] | None = None,
    positive_label: str | None = None,
    expected_training_sha256: str | None = None,
    **settings: Unpack[TrainingSettings],
) -> dict[str, Any]:
    """Train on the split source or the exact output of an explicit preprocessing plan."""

    if expected_training_sha256 is not None and (kind != "logistic_regression" or plan is None):
        raise ValueError("The reviewed training plan requires prepared inputs and logistic regression.")
    labels, digest, _ = _partition(rows, split_manifest, target_column, prepared=plan is not None)
    fieldnames = list(rows[0])
    if plan is not None:
        _check_plan(plan, fieldnames, split_manifest)
        if digest != plan["prepared_table_sha256"]:
            raise ValueError("Prepared table differs from the preprocessing plan. Regenerate the features.")
        if feature_columns is not None and feature_columns != plan["feature_columns"]:
            raise ValueError("Training predictors and their order must match the preprocessing plan.")
        feature_columns = plan["feature_columns"]
    columns = _predictors(fieldnames, target_column, feature_columns, split_manifest["unit_column"])
    if kind == "logistic_regression":
        options = _logistic_options(settings)
        mapping = _training_labels(rows, split_manifest["train_rows"], target_column, positive_label)
        if expected_training_sha256 is not None:
            rate, iterations = logistic_settings(**options, training_rows=len(split_manifest["train_rows"]))
            _verify_training(expected_training_sha256, _training_sha256(
                split_sha256=split_manifest["split_sha256"], plan_sha256=plan["plan_sha256"],
                input_table_sha256=digest, table_path=str(table_path), target_column=target_column,
                feature_columns=columns, positive_label=mapping.positive, learning_rate=rate, iterations=iterations,
            ))
        features, classes = _numeric_rows(rows, labels, columns, target_column, partition="train", parse=mapping.encode)
        model = fit_logistic_regression(
            feature_rows=features, targets=classes, feature_columns=columns, target_column=target_column,
            table_path=table_path, **options,
        )
        model.update(positive_label=mapping.positive, negative_label=mapping.negative)
    else:
        if positive_label is not None:
            raise ValueError("positive_label applies only to binary classification.")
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
        required.update({"learning_rate", "iterations", "intercept", "weights", "positive_label", "negative_label"})
        if not all(isinstance(model.get(key), str) for key in ("positive_label", "negative_label")):
            raise ValueError("Missing or invalid binary class labels. Retrain before evaluation.")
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
    expected_training_sha256: str | None = None,
    **settings: Unpack[EvaluationSettings],
) -> dict[str, Any]:
    """Evaluate a bound model on the held-out rows in table order."""

    if "positive_label" in settings or "negative_label" in settings:
        raise ValueError("Evaluation uses the fitted class labels. Choose the positive label at training only.")
    if settings.keys() - EvaluationSettings.__optional_keys__:
        raise ValueError("Only bootstrap_iterations and bootstrap_seed are supported for regression evaluation.")
    _check_model(model, task=task, target_column=target_column)
    if expected_training_sha256 is not None:
        if task != "classification" or model["plan_sha256"] is None or model["table_path"] != str(table_path):
            raise ValueError("Use the reviewed training run's prepared table and logistic model.")
        _verify_training(expected_training_sha256, _training_sha256(
            split_sha256=model["split_sha256"], plan_sha256=model["plan_sha256"],
            input_table_sha256=model["input_table_sha256"], table_path=model["table_path"],
            target_column=target_column, feature_columns=model["feature_columns"],
            positive_label=model["positive_label"], learning_rate=model["learning_rate"], iterations=model["iterations"],
        ))
    labels, digest, strata = _partition(rows, split_manifest, target_column, prepared=model["plan_sha256"] is not None)
    if model["input_table_sha256"] != digest or model["split_sha256"] != split_manifest["split_sha256"]:
        raise ValueError("Evaluation requires the exact table and split used for training.")
    if task == "regression" and model["training_metrics"]["train_count"] != len(split_manifest["train_rows"]):
        raise ValueError("Model train_count differs from the training split.")
    columns = _predictors(list(rows[0]), target_column, model["feature_columns"], split_manifest["unit_column"])
    if task == "classification":
        if settings:
            raise ValueError("Bootstrap settings apply only to regression.")
        mapping = _training_labels(rows, split_manifest["train_rows"], target_column, model["positive_label"])
        if mapping.negative != model["negative_label"]:
            raise ValueError("Model class labels differ from the training classes. Retrain before evaluation.")
        features, classes = _numeric_rows(rows, labels, columns, target_column, partition="test", parse=mapping.encode)
        report = evaluate_logistic_regression(
            feature_rows=features, targets=classes, model=model, target_column=target_column, table_path=table_path,
        )
        report.update(positive_label=mapping.positive, negative_label=mapping.negative)
    else:
        features, targets = _numeric_rows(rows, labels, columns, target_column, partition="test", parse=_continuous_target)
        report = evaluate_regression_model(
            feature_rows=features, targets=targets, model=model, target_column=target_column,
            table_path=table_path, bootstrap_iterations=None,
        )
    # ML numbers its input batch. We selected held-out rows in source-table order.
    indices = split_manifest["test_rows"]
    predictions = report["predictions"]
    for prediction, index in zip(predictions, indices, strict=True):
        prediction["row_number"] = index
    test_strata = [strata[i] for i in indices] if strata is not None else None
    uncertainty = bootstrap_prediction_intervals(
        task=task,
        actuals=[p["actual"] for p in predictions],
        predictions=[p["predicted"] for p in predictions],
        units=[rows[i][split_manifest["unit_column"]] for i in indices],
        strata=test_strata,
        iterations=settings.get("bootstrap_iterations", 1000),
        seed=settings.get("bootstrap_seed", 23),
    )
    uncertainty["absent_strata"] = sorted(set(strata or ()) - set(test_strata or ()))
    uncertainty["scope"] = "conditional_on_represented_strata"
    report["uncertainty"] = uncertainty
    report.update({key: split_manifest[key] for key in ("objective", "unit_column", "split_strategy")})
    report["counts"] = deepcopy(split_manifest["counts"])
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
    positive_label: str | None = None,
) -> None:
    """Reproduce the local logistic fit before publishing staged model bytes."""

    model = _json_from_bytes(model_bytes, path="model.json")
    _check_model(model, task="classification", target_column=target_column)
    if kind != "logistic_regression" or model["table_path"] != table_path:
        raise ValueError("Model kind or table reference differs from the reviewed run.")
    expected = fit_partition_model(
        rows=rows, split_manifest=split_manifest, plan=plan, target_column=target_column,
        feature_columns=feature_columns, table_path=table_path, kind=kind,
        learning_rate=learning_rate, iterations=iterations, positive_label=positive_label,
    )
    if model["model_sha256"] != expected["model_sha256"]:
        raise ValueError("Model output differs from the reviewed training fit.")


def validate_tabular_evaluation(
    *,
    evaluation_bytes: bytes,
    split_settings: Mapping[str, Any],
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
    expected_settings = {
        "split_seed": split.get("seed"), "test_fraction": split.get("test_fraction"),
        "unit_column": split.get("unit_column"), "objective": split.get("objective"),
    }
    if (
        not isinstance(split_settings, Mapping) or split_settings.keys() != expected_settings.keys()
        or not _settings_match(split_settings, expected_settings)
    ):
        raise ValueError("Evaluation settings differ from the reviewed split.")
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
