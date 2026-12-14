from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Sequence

from .contracts import PatternDataset, PatternObservation, _non_empty_label, _real_number, _unique_labels


PATTERN_ID_COLUMN = "pattern_id"
CONDITION_ID_COLUMN = "condition_id"
CV_UNIT_COLUMN = "cv_unit"
REQUIRED_PATTERN_COLUMNS = (PATTERN_ID_COLUMN, CONDITION_ID_COLUMN, CV_UNIT_COLUMN)

RDM_INDEX_COLUMN = CONDITION_ID_COLUMN
DISTANCE_CONDITION_A_COLUMN = "condition_id_a"
DISTANCE_CONDITION_B_COLUMN = "condition_id_b"
DISTANCE_VALUE_COLUMN = "distance"
DISTANCE_METRIC_COLUMN = "metric"
DISTANCE_ENGINE_COLUMN = "engine_name"
DISTANCE_NORMALIZATION_COLUMN = "normalization_method"
DISTANCE_CV_UNIT_COUNT_COLUMN = "cv_unit_count"
LONG_DISTANCE_COLUMNS = (
    DISTANCE_CONDITION_A_COLUMN,
    DISTANCE_CONDITION_B_COLUMN,
    DISTANCE_VALUE_COLUMN,
    DISTANCE_METRIC_COLUMN,
    DISTANCE_ENGINE_COLUMN,
    DISTANCE_NORMALIZATION_COLUMN,
    DISTANCE_CV_UNIT_COUNT_COLUMN,
    "cv_labels",
)


def pattern_dataset_from_rows(
    rows: Iterable[Mapping[str, Any]],
    feature_columns: Sequence[str],
    context_columns: Sequence[str] | None = None,
) -> PatternDataset:
    features = _unique_labels(feature_columns, field_name="feature_columns")
    for column in REQUIRED_PATTERN_COLUMNS:
        if column in features:
            raise ValueError(f"feature_columns cannot include the identity column {column!r}.")
    context = () if context_columns is None else _unique_labels(
        context_columns, field_name="context_columns", allow_empty=True
    )

    observations: list[PatternObservation] = []
    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            raise ValueError(f"Pattern row {row_number} must be a mapping.")
        _require_columns(row, (*REQUIRED_PATTERN_COLUMNS, *features, *context), row_number=row_number)
        observations.append(
            PatternObservation(
                pattern_id=_non_empty_cell(row[PATTERN_ID_COLUMN], column=PATTERN_ID_COLUMN, row_number=row_number),
                condition_id=_non_empty_cell(
                    row[CONDITION_ID_COLUMN], column=CONDITION_ID_COLUMN, row_number=row_number
                ),
                cv_unit=_non_empty_cell(row[CV_UNIT_COLUMN], column=CV_UNIT_COLUMN, row_number=row_number),
                features=tuple(
                    _finite_feature_value(row[column], column=column, row_number=row_number) for column in features
                ),
                context={column: row[column] for column in context},
            )
        )

    if not observations:
        raise ValueError("At least one pattern row is required.")
    return PatternDataset(observations=observations, feature_names=features)


def _require_columns(row: Mapping[str, Any], columns: Sequence[str], *, row_number: int) -> None:
    missing = [column for column in columns if column not in row]
    if missing:
        missing_columns = ", ".join(missing)
        raise ValueError(f"Pattern row {row_number} is missing required columns: {missing_columns}.")


def _non_empty_cell(value: object, *, column: str, row_number: int) -> str:
    return _non_empty_label(value, field_name=f"Column {column!r} at row {row_number}")


def _finite_feature_value(value: object, *, column: str, row_number: int) -> float:
    return _real_number(value, message=f"Feature column {column!r} must be numeric and finite at row {row_number}.")


__all__ = [
    "CONDITION_ID_COLUMN",
    "CV_UNIT_COLUMN",
    "DISTANCE_CONDITION_A_COLUMN",
    "DISTANCE_CONDITION_B_COLUMN",
    "DISTANCE_CV_UNIT_COUNT_COLUMN",
    "DISTANCE_ENGINE_COLUMN",
    "DISTANCE_METRIC_COLUMN",
    "DISTANCE_NORMALIZATION_COLUMN",
    "DISTANCE_VALUE_COLUMN",
    "LONG_DISTANCE_COLUMNS",
    "PATTERN_ID_COLUMN",
    "RDM_INDEX_COLUMN",
    "REQUIRED_PATTERN_COLUMNS",
    "pattern_dataset_from_rows",
]
