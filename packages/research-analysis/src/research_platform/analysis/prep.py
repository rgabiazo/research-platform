from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ._identity import SCHEMA_VERSION, table_sha256, validate_header
from ._tabular import format_float, numeric_value
from .splits import _validate_split


def fit_standardization_plan(
    *,
    rows: list[dict[str, str]],
    feature_columns: list[str],
    target_column: str,
    split_manifest: dict[str, Any],
    table_path: str | Path,
) -> dict[str, Any]:
    _validate_split(split_manifest, rows=rows, target_column=target_column)
    return _fit_validated_plan(rows, feature_columns, split_manifest, table_path)


def _fit_validated_plan(
    rows: list[dict[str, str]],
    feature_columns: list[str],
    split_manifest: dict[str, Any],
    table_path: str | Path,
) -> dict[str, Any]:
    train_rows = [rows[index] for index in split_manifest["train_rows"]]

    statistics: dict[str, dict[str, float]] = {}
    for column in feature_columns:
        values = [numeric_value(row[column], column=column, row_number=index) for index, row in enumerate(train_rows, start=1)]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        std = math.sqrt(variance) or 1.0
        statistics[column] = {"mean": mean, "std": std}

    return {
        "kind": "standardize_numeric",
        "schema_version": SCHEMA_VERSION,
        "table_sha256": split_manifest["table_sha256"],
        "split_sha256": split_manifest["split_sha256"],
        "table_path": str(Path(table_path)),
        "target_column": split_manifest["target_column"],
        "feature_columns": feature_columns,
        "statistics": statistics,
    }


def _check_plan(plan: dict[str, Any], split: dict[str, Any]) -> None:
    if (
        plan.get("kind") != "standardize_numeric"
        or type(plan.get("schema_version")) is not int
        or any(plan.get(key) != split[key] for key in ("schema_version", "table_sha256", "split_sha256", "target_column"))
    ):
        raise ValueError("Preprocessing plan differs from the split. Refit the plan with this split.")


def _model_inputs(
    rows: list[dict[str, str]],
    split: dict[str, Any],
    target_column: str,
    *,
    plan: dict[str, Any] | None = None,
    model: dict[str, Any] | None = None,
) -> tuple[Iterator[str], dict[str, str]]:
    """Select prepared data only from an explicit plan or a trained model's recorded input."""

    prepared = plan is not None
    if model is not None:
        if not model.get("input_table_sha256") or not model.get("split_sha256"):
            raise ValueError("Model lacks input and split digests. Retrain before evaluation.")
        prepared = model["input_table_sha256"] != split.get("table_sha256")
    labels = _validate_split(split, rows=rows, target_column=target_column, prepared=prepared)
    if plan is not None:
        _check_plan(plan, split)
    identity = {
        "split_sha256": split["split_sha256"],
        "input_table_sha256": table_sha256(rows, prepared=True) if prepared else split["table_sha256"],
    }
    if model is not None and any(model[key] != value for key, value in identity.items()):
        raise ValueError("Evaluation requires the exact table and split used for training.")
    return labels, identity


def apply_standardization_plan(
    *,
    rows: list[dict[str, str]],
    fieldnames: list[str],
    plan: dict[str, Any],
    split_manifest: dict[str, Any] | None = None,
) -> tuple[list[str], list[dict[str, str]]]:
    output_rows: list[dict[str, str]] = []
    output_fields = list(fieldnames)
    validate_header(output_fields)
    if "split_set" in output_fields:
        raise ValueError("Use an input table without the generated split_set column.")
    labels = None
    if split_manifest is not None:
        if not isinstance(plan, dict) or "target_column" not in plan:
            raise ValueError("A preprocessing plan used with a split must declare its target_column.")
        labels = _validate_split(split_manifest, rows=rows, target_column=plan["target_column"])
        _check_plan(plan, split_manifest)
        output_fields.append("split_set")

    for row_number, row in enumerate(rows):
        if not isinstance(row, dict) or list(row) != fieldnames:
            raise ValueError(f"Input columns or order differ from the header at row {row_number + 1}.")
        if labels is None and not all(isinstance(value, str) for value in row.values()):
            raise ValueError(f"Input row {row_number + 1} must contain only text cells.")
        transformed = dict(row)
        for column in plan["feature_columns"]:
            stats = plan["statistics"][column]
            value = numeric_value(row[column], column=column, row_number=row_number + 1)
            transformed[column] = format_float((value - float(stats["mean"])) / float(stats["std"]))
        if labels is not None:
            transformed["split_set"] = next(labels)
        output_rows.append(transformed)

    return output_fields, output_rows
