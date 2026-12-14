from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ._identity import SCHEMA_VERSION, plan_sha256, table_sha256, valid_digest, validate_header
from ._tabular import _json_from_bytes, _rows_from_bytes, format_float, numeric_value, resolve_feature_columns
from .splits import _validate_split, create_split_manifest


def fit_standardization_plan(
    *,
    rows: list[dict[str, str]],
    feature_columns: list[str],
    target_column: str,
    split_manifest: dict[str, Any],
    table_path: str | Path,
) -> dict[str, Any]:
    labels = _validate_split(split_manifest, rows=rows, target_column=target_column)
    fieldnames = list(rows[0])
    columns = _predictors(fieldnames, target_column, feature_columns)
    statistics: dict[str, dict[str, float]] = {}
    for column in columns:
        values = [
            numeric_value(rows[index][column], column=column, row_number=index + 1)
            for index in split_manifest["train_rows"]
        ]
        try:
            mean = sum(values) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / len(values)
            std = math.sqrt(variance) or 1.0
        except OverflowError:
            raise ValueError(f"Training statistics for {column!r} exceed floating-point range.") from None
        if not math.isfinite(mean) or not math.isfinite(std):
            raise ValueError(f"Training statistics for {column!r} must be finite.")
        statistics[column] = {"mean": mean, "std": std}

    plan = {
        "kind": "standardize_numeric",
        "schema_version": SCHEMA_VERSION,
        "table_sha256": split_manifest["table_sha256"],
        "split_sha256": split_manifest["split_sha256"],
        "table_path": str(Path(table_path)),
        "target_column": target_column,
        "feature_columns": columns,
        "statistics": statistics,
    }
    projected = _project_rows(rows, fieldnames, statistics, labels)
    plan["prepared_table_sha256"] = table_sha256(projected, prepared=True)
    plan["plan_sha256"] = plan_sha256(plan)
    return plan


def _predictors(fieldnames: list[str], target: str, columns: Any) -> list[str]:
    if not isinstance(columns, list) or not columns:
        raise ValueError("Supply a nonempty ordered list of predictors with --feature-columns.")
    return resolve_feature_columns(fieldnames, target_column=target, feature_columns=columns)


def _check_plan(plan: dict[str, Any], fieldnames: list[str], split: dict[str, Any] | None) -> None:
    required = {
        "kind", "schema_version", "table_path", "target_column", "feature_columns", "statistics",
        "table_sha256", "split_sha256", "prepared_table_sha256", "plan_sha256",
    }
    if not isinstance(plan, dict) or set(plan) != required:
        raise ValueError("Missing or unexpected preprocessing plan fields. Refit the plan.")
    target = plan["target_column"]
    if (
        plan["kind"] != "standardize_numeric"
        or type(plan["schema_version"]) is not int
        or plan["schema_version"] != SCHEMA_VERSION
        or not isinstance(plan["table_path"], str)
        or not isinstance(target, str) or not target.strip() or target == "split_set"
        or not all(valid_digest(plan[key]) for key in required if key.endswith("_sha256"))
    ):
        raise ValueError("Invalid preprocessing plan metadata. Refit the plan.")
    if split is not None and any(plan[key] != split[key] for key in ("table_sha256", "split_sha256", "target_column")):
        raise ValueError("Preprocessing plan differs from the split. Refit the plan with this split.")
    columns = _predictors(fieldnames, target, plan["feature_columns"])
    statistics = plan["statistics"]
    if not isinstance(statistics, dict) or set(statistics) != set(columns):
        raise ValueError("Preprocessing statistics must match the planned predictors.")
    for column, stats in statistics.items():
        if (
            not isinstance(stats, dict) or set(stats) != {"mean", "std"}
            or any(type(v) is not float or not math.isfinite(v) for v in stats.values())
            or stats["std"] <= 0
        ):
            raise ValueError(f"Expected finite mean and positive standard deviation for {column!r}. Refit the plan.")
    if plan_sha256(plan) != plan["plan_sha256"]:
        raise ValueError("Preprocessing plan contents differ from plan_sha256. Refit the plan.")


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
        _check_plan(plan, list(rows[0]), split)
    identity = {
        "split_sha256": split["split_sha256"],
        "input_table_sha256": table_sha256(rows, prepared=True) if prepared else split["table_sha256"],
    }
    if plan is not None and identity["input_table_sha256"] != plan["prepared_table_sha256"]:
        raise ValueError("Prepared table differs from the preprocessing plan. Regenerate the features.")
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
    output_fields = list(fieldnames)
    validate_header(output_fields)
    if "split_set" in output_fields:
        raise ValueError("Use an input table without the generated split_set column.")
    labels = None
    if split_manifest is not None:
        if not isinstance(plan, dict) or "target_column" not in plan:
            raise ValueError("A preprocessing plan used with a split must declare its target_column.")
        labels = _validate_split(split_manifest, rows=rows, target_column=plan["target_column"])
        output_fields.append("split_set")
    _check_plan(plan, fieldnames, split_manifest)
    output_rows = list(_project_rows(rows, fieldnames, plan["statistics"], labels))
    if split_manifest is not None and table_sha256(output_rows, prepared=True) != plan["prepared_table_sha256"]:
        raise ValueError("Prepared values differ from the preprocessing plan. Refit the plan.")
    return output_fields, output_rows


def _project_rows(
    rows: list[dict[str, str]],
    fieldnames: list[str],
    statistics: dict[str, dict[str, float]],
    labels: Iterator[str] | None,
) -> Iterator[dict[str, str]]:
    for row_number, row in enumerate(rows):
        if not isinstance(row, dict) or list(row) != fieldnames:
            raise ValueError(f"Input columns or order differ from the header at row {row_number + 1}.")
        if labels is None and not all(isinstance(value, str) for value in row.values()):
            raise ValueError(f"Input row {row_number + 1} must contain only text cells.")
        transformed = dict(row)
        for column, stats in statistics.items():
            value = numeric_value(row[column], column=column, row_number=row_number + 1)
            scaled = (value - stats["mean"]) / stats["std"]
            if not math.isfinite(scaled):
                raise ValueError(f"Nonfinite standardized value for {column!r} at row {row_number + 1}.")
            transformed[column] = format_float(scaled)
        if labels is not None:
            transformed["split_set"] = next(labels)
        yield transformed


def validate_tabular_preparation(
    *,
    source_bytes: bytes,
    table_path: str,
    split_bytes: bytes,
    plan_bytes: bytes,
    features_bytes: bytes,
    target_column: str,
    feature_columns: list[str],
    seed: int,
    test_fraction: float,
) -> None:
    """Reproduce a local binary split and training fit from the reviewed input bytes."""

    fields, rows = _rows_from_bytes(source_bytes, path=table_path)
    split = _json_from_bytes(split_bytes, path="split.json")
    expected_split = create_split_manifest(
        rows=rows, table_path=table_path, target_column=target_column, seed=seed, test_fraction=test_fraction
    )
    if split != expected_split or split.get("table_path") != table_path:
        raise ValueError("Split output conflicts with the reviewed table, settings or assignments.")
    # The fit checks types and digests as well as coverage (True compares equal to 1).
    fitted = fit_standardization_plan(
        rows=rows, table_path=table_path, split_manifest=split, target_column=target_column,
        feature_columns=feature_columns,
    )
    plan = _json_from_bytes(plan_bytes, path="prep.json")
    _check_plan(plan, fields, split)
    if plan != fitted:
        raise ValueError("Preprocessing output conflicts with the reviewed predictors or training statistics.")
    del rows
    _, features = _rows_from_bytes(features_bytes, path="features.tsv")
    if table_sha256(features, prepared=True) != fitted["prepared_table_sha256"]:
        raise ValueError("Prepared feature output differs from the reviewed source and training fit.")
