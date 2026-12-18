from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from ._identity import SCHEMA_VERSION, plan_sha256, table_sha256, valid_digest, validate_header
from ._standardization import Standardizer, compile_column, fit_column
from ._tabular import _json_from_bytes, _rows_from_bytes, numeric_value, resolve_feature_columns
from .splits import _validate_split


def fit_standardization_plan(
    *,
    rows: list[dict[str, str]],
    feature_columns: list[str],
    target_column: str,
    split_manifest: dict[str, Any],
    table_path: str | Path,
) -> dict[str, Any]:
    labels, _ = _validate_split(split_manifest, rows=rows, target_column=target_column)
    return _fit_standardization(
        rows=rows, feature_columns=feature_columns, target_column=target_column,
        split_manifest=split_manifest, labels=labels, table_path=table_path,
    )


def _fit_standardization(
    *, rows: list[dict[str, str]], feature_columns: list[str], target_column: str,
    split_manifest: dict[str, Any], labels: Iterator[str], table_path: str | Path,
) -> dict[str, Any]:
    """Fit using the split and labels just created or verified on these rows."""

    fieldnames = list(rows[0])
    columns = _predictors(fieldnames, target_column, feature_columns, split_manifest["unit_column"])
    statistics = {}
    for column in columns:
        values = [
            numeric_value(rows[index][column], column=column, row_number=index + 1)
            for index in split_manifest["train_rows"]
        ]
        statistics[column] = fit_column(values, column)

    plan = {
        "kind": "standardize_numeric",
        "schema_version": SCHEMA_VERSION,
        "table_sha256": split_manifest["table_sha256"],
        "split_sha256": split_manifest["split_sha256"],
        "table_path": str(Path(table_path)),
        "target_column": target_column,
        "unit_column": split_manifest["unit_column"],
        "feature_columns": columns,
        "statistics": statistics,
    }
    transforms = [compile_column(name, stats) for name, stats in statistics.items()]
    projected = _project_rows(rows, fieldnames, transforms, labels)
    plan["prepared_table_sha256"] = table_sha256(projected, prepared=True)
    plan["plan_sha256"] = plan_sha256(plan)
    return plan


def _predictors(fieldnames: list[str], target: str, columns: Any, unit: str) -> list[str]:
    if not isinstance(columns, list) or not columns:
        raise ValueError("Supply a nonempty ordered list of predictors with --feature-columns.")
    if unit in columns:
        raise ValueError("Exclude the unit_column from predictors.")
    return resolve_feature_columns(fieldnames, target_column=target, feature_columns=columns)


def _check_plan(
    plan: dict[str, Any], fieldnames: list[str], split: dict[str, Any] | None
) -> list[Standardizer]:
    required = {
        "kind", "schema_version", "table_path", "target_column", "unit_column", "feature_columns", "statistics",
        "table_sha256", "split_sha256", "prepared_table_sha256", "plan_sha256",
    }
    if not isinstance(plan, dict) or set(plan) != required:
        raise ValueError("Missing or unexpected preprocessing plan fields. Refit the plan.")
    target, unit = plan["target_column"], plan["unit_column"]
    if (
        plan["kind"] != "standardize_numeric"
        or type(plan["schema_version"]) is not int
        or plan["schema_version"] != SCHEMA_VERSION
        or not isinstance(plan["table_path"], str)
        or not isinstance(target, str) or not target.strip() or target == "split_set"
        or not isinstance(unit, str) or not unit.strip() or unit in ("split_set", target)
        or not all(valid_digest(plan[key]) for key in required if key.endswith("_sha256"))
    ):
        raise ValueError("Invalid preprocessing plan metadata. Refit the plan.")
    shared = ("table_sha256", "split_sha256", "target_column", "unit_column")
    if split is not None and any(plan[key] != split[key] for key in shared):
        raise ValueError("Preprocessing plan differs from the split. Refit the plan with this split.")
    columns = _predictors(fieldnames, target, plan["feature_columns"], unit)
    statistics = plan["statistics"]
    if not isinstance(statistics, dict) or set(statistics) != set(columns):
        raise ValueError("Preprocessing statistics must match the planned predictors.")
    transforms = [compile_column(column, statistics[column]) for column in columns]
    if plan_sha256(plan) != plan["plan_sha256"]:
        raise ValueError("Preprocessing plan contents differ from plan_sha256. Refit the plan.")
    return transforms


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
        labels, _ = _validate_split(split_manifest, rows=rows, target_column=plan["target_column"])
        output_fields.append("split_set")
    transforms = _check_plan(plan, fieldnames, split_manifest)
    output_rows = list(_project_rows(rows, fieldnames, transforms, labels))
    if split_manifest is not None and table_sha256(output_rows, prepared=True) != plan["prepared_table_sha256"]:
        raise ValueError("Prepared values differ from the preprocessing plan. Refit the plan.")
    return output_fields, output_rows


def _project_rows(
    rows: list[dict[str, str]],
    fieldnames: list[str],
    transforms: list[Standardizer],
    labels: Iterator[str] | None,
) -> Iterator[dict[str, str]]:
    for row_number, row in enumerate(rows):
        if not isinstance(row, dict) or list(row) != fieldnames:
            raise ValueError(f"Input columns or order differ from the header at row {row_number + 1}.")
        if labels is None and not all(isinstance(value, str) for value in row.values()):
            raise ValueError(f"Input row {row_number + 1} must contain only text cells.")
        transformed = dict(row)
        for transform in transforms:
            column = transform.column
            value = numeric_value(row[column], column=column, row_number=row_number + 1)
            transformed[column] = repr(transform.score(value, row_number + 1))
        if labels is not None:
            transformed["split_set"] = next(labels)
        yield transformed


def _settings_match(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    # Python considers True, 1 and 1.0 equal. Reviewed settings must preserve their types.
    return all(
        key in actual and type(actual[key]) is type(value) and actual[key] == value for key, value in expected.items()
    )


def validate_tabular_preparation(
    *,
    source_bytes: bytes,
    objective: str,
    unit_column: str,
    table_path: str,
    split_bytes: bytes,
    plan_bytes: bytes,
    features_bytes: bytes,
    target_column: str,
    feature_columns: list[str],
    seed: int,
    test_fraction: float,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, str]]]:
    """Return the split, plan and prepared rows verified against reviewed input bytes."""

    fields, rows = _rows_from_bytes(source_bytes, path=table_path)
    split = _json_from_bytes(split_bytes, path="split.json")
    settings = dict(
        table_path=table_path, target_column=target_column, seed=seed, test_fraction=test_fraction,
        objective=objective, unit_column=unit_column, split_strategy="stratified_binary",
    )
    if not _settings_match(split, settings):
        raise ValueError("Split output conflicts with the reviewed table or settings.")
    # Fitting verifies the complete source digest and replays the recorded allocation.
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
    return split, plan, features
