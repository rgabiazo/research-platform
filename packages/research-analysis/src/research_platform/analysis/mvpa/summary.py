from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields
from fractions import Fraction
import math
from numbers import Integral, Real
import statistics
import sys
from typing import Any

from .contracts import DistanceEstimate, _finite_distance, _is_temporal
from .tables import DISTANCE_VALUE_COLUMN


SUMMARY_COUNT_COLUMN = "n"
SUMMARY_MEAN_DISTANCE_COLUMN = "mean_distance"
SUMMARY_STD_DISTANCE_COLUMN = "std_distance"
SUMMARY_SEM_DISTANCE_COLUMN = "sem_distance"
SUMMARY_MIN_DISTANCE_COLUMN = "min_distance"
SUMMARY_MAX_DISTANCE_COLUMN = "max_distance"
SUMMARY_DISTANCE_COLUMNS = (
    SUMMARY_COUNT_COLUMN,
    SUMMARY_MEAN_DISTANCE_COLUMN,
    SUMMARY_STD_DISTANCE_COLUMN,
    SUMMARY_SEM_DISTANCE_COLUMN,
    SUMMARY_MIN_DISTANCE_COLUMN,
    SUMMARY_MAX_DISTANCE_COLUMN,
)

_RESERVED_ESTIMATE_FIELDS = frozenset(field.name for field in fields(DistanceEstimate))
_STANDARD_ESTIMATE_FIELDS = _RESERVED_ESTIMATE_FIELDS - {"context"}
_RESERVED_CONTEXT_KEYS = _RESERVED_ESTIMATE_FIELDS | frozenset(SUMMARY_DISTANCE_COLUMNS)


def distance_summary_rows_from_estimates(
    estimates: Iterable[DistanceEstimate],
    group_by: Sequence[str] = (),
) -> list[dict[str, Any]]:
    groups = _SummaryGroups(group_by)

    for row_number, estimate in enumerate(estimates, start=1):
        _validate_estimate_context(estimate, row_number=row_number)
        group_key = _estimate_group_key(estimate, groups.group_by, row_number=row_number)
        groups.add(group_key, _validated_distance(estimate.distance, row_number=row_number))

    return groups.summary_rows()


def distance_summary_rows_from_long_rows(
    rows: Iterable[Mapping[str, Any]],
    group_by: Sequence[str] = (),
) -> list[dict[str, Any]]:
    groups = _SummaryGroups(group_by)

    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            raise ValueError(f"Distance row {row_number} must be a mapping.")
        if DISTANCE_VALUE_COLUMN not in row:
            raise ValueError(f"Distance row {row_number} is missing required field {DISTANCE_VALUE_COLUMN!r}.")
        if isinstance(row.get("group_key"), Mapping):
            conflict = _conflicting_group_field(row, row["group_key"])
            if conflict is not None:
                raise ValueError(f"Distance row {row_number} disagrees with group_key on {conflict!r}.")

        group_key = _row_group_key(row, groups.group_by, row_number=row_number)
        groups.add(group_key, _validated_distance(row[DISTANCE_VALUE_COLUMN], row_number=row_number))

    return groups.summary_rows()


class _SummaryGroups:
    def __init__(self, group_by: Sequence[str]) -> None:
        self.group_by = _validated_group_by(group_by)
        self._distances_by_group: dict[tuple[Any, ...], list[float]] = {}
        self._label_types: dict[str, type] = {}
        self.mixed_fields: set[str] = set()

    def add(self, group_key: tuple[Any, ...], distance: float) -> None:
        key = tuple(map(_group_label, group_key, self.group_by))
        # Do not let True equal 1 in memory or the text "1" equal 1 in TSV.
        for name, value in zip(self.group_by, key):
            if value is None:
                continue
            kind = Real if type(value) in (int, float) else type(value)
            if self._label_types.setdefault(name, kind) is not kind:
                self.mixed_fields.add(name)
        if not self.mixed_fields:
            self._distances_by_group.setdefault(key, []).append(distance)

    def summary_rows(self) -> list[dict[str, Any]]:
        if self.mixed_fields:
            names = ", ".join(sorted(self.mixed_fields))
            raise ValueError(f"Use one label type per group field. Mixed types in {names}.")
        if not self._distances_by_group:
            if self.group_by:
                return []
            return [_summary_row((), self.group_by, ())]

        return [
            _summary_row(group_key, self.group_by, distances)
            for group_key, distances in sorted(
                self._distances_by_group.items(),
                key=lambda item: tuple((value is not None, value) for value in item[0]),
            )
        ]


def _group_label(value: Any, name: str) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip():
        return str(value)
    if isinstance(value, Integral) and not _is_temporal(value):
        return int(value)
    if isinstance(value, Real):
        try:
            number = _finite_distance(value)
        except ValueError as exc:
            raise ValueError(f"Group field {name!r} requires a finite numeric label.") from exc
        if value == number:
            return int(number) if number.is_integer() else number
    raise ValueError(f"Group field {name!r} requires a nonblank string, finite number, boolean or None.")


def _conflicting_group_field(row: Mapping[str, Any], group_key: Mapping[str, Any]) -> str | None:
    for name, value in group_key.items():
        if isinstance(name, str) and name in row:
            try:
                nested = _group_label(value, name)
                flat = _group_label(row[name], name)
            except ValueError:
                return name
            if type(nested) is not type(flat) or nested != flat:
                return name
    return None


def _validated_group_by(group_by: Sequence[str]) -> tuple[str, ...]:
    if isinstance(group_by, (str, bytes)):
        raise ValueError("group_by must be a sequence of field names.")
    try:
        raw_fields = tuple(group_by)
    except TypeError as exc:
        raise ValueError("group_by must be a sequence of field names.") from exc

    fields_: list[str] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    for value in raw_fields:
        if not isinstance(value, str):
            raise ValueError("group_by field names must be strings.")
        field_name = value.strip()
        if not field_name:
            raise ValueError("group_by must not contain empty field names.")
        if field_name in SUMMARY_DISTANCE_COLUMNS:
            raise ValueError(f"Group field {field_name!r} is reserved for summary output.")
        if field_name in seen and field_name not in duplicates:
            duplicates.append(field_name)
        seen.add(field_name)
        fields_.append(field_name)

    if duplicates:
        raise ValueError(f"group_by field names must be unique: {', '.join(duplicates)}.")
    return tuple(fields_)


def _estimate_group_key(
    estimate: DistanceEstimate,
    group_by: Sequence[str],
    *,
    row_number: int,
) -> tuple[Any, ...]:
    values: list[Any] = []
    for field_name in group_by:
        if field_name in _STANDARD_ESTIMATE_FIELDS:
            values.append(getattr(estimate, field_name))
        elif field_name in estimate.context:
            values.append(estimate.context[field_name])
        else:
            raise ValueError(f"Distance estimate {row_number} is missing requested group field {field_name!r}.")
    return tuple(values)


def _row_group_key(
    row: Mapping[str, Any],
    group_by: Sequence[str],
    *,
    row_number: int,
) -> tuple[Any, ...]:
    values: list[Any] = []
    for field_name in group_by:
        if field_name not in row:
            raise ValueError(f"Distance row {row_number} is missing requested group field {field_name!r}.")
        values.append(row[field_name])
    return tuple(values)


def _validate_estimate_context(estimate: DistanceEstimate, *, row_number: int) -> None:
    for key in estimate.context:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"Distance estimate {row_number} context keys must be non-empty strings.")
        if key in _RESERVED_CONTEXT_KEYS:
            raise ValueError(
                f"Distance estimate {row_number} context key {key!r} collides with a reserved field name."
            )
    group_key = estimate.context.get("group_key")
    if isinstance(group_key, Mapping):
        conflict = _conflicting_group_field({**vars(estimate), **estimate.context}, group_key)
        if conflict is not None:
            raise ValueError(f"Distance estimate {row_number} disagrees with group_key on {conflict!r}.")


def _validated_distance(value: object, *, row_number: int) -> float:
    try:
        return _finite_distance(value)
    except ValueError as exc:
        raise ValueError(f"Invalid distance at row {row_number}. {exc}") from exc


def _summary_row(
    group_key: Sequence[Any],
    group_by: Sequence[str],
    distances: Sequence[float],
) -> dict[str, Any]:
    row = {field_name: value for field_name, value in zip(group_by, group_key)}
    row.update(_distance_summary(distances))
    return row


def _distance_summary(distances: Sequence[float]) -> dict[str, float | int | None]:
    n = len(distances)
    if n == 0:
        return {
            SUMMARY_COUNT_COLUMN: 0,
            SUMMARY_MEAN_DISTANCE_COLUMN: None,
            SUMMARY_STD_DISTANCE_COLUMN: None,
            SUMMARY_SEM_DISTANCE_COLUMN: None,
            SUMMARY_MIN_DISTANCE_COLUMN: None,
            SUMMARY_MAX_DISTANCE_COLUMN: None,
        }

    low, high = min(distances), max(distances)
    mean = low if low == high else statistics.mean(distances)
    if mean == 0 and low != high and sum(map(Fraction, distances)):
        raise ValueError("A nonzero mean rounded to zero. Rescale the distances.")
    std = sem = None if n == 1 else 0.0
    if low != high:
        try:
            std = statistics.stdev(distances)
        except OverflowError as exc:
            raise ValueError("Sample SD is out of range. Rescale the distances.") from exc
        sem = std / math.sqrt(n)
        if not sys.float_info.min <= sem < math.inf:
            raise ValueError("Sample SEM is outside the normal binary64 range. Rescale the distances.")
    return {
        SUMMARY_COUNT_COLUMN: n,
        SUMMARY_MEAN_DISTANCE_COLUMN: mean,
        SUMMARY_STD_DISTANCE_COLUMN: std,
        SUMMARY_SEM_DISTANCE_COLUMN: sem,
        SUMMARY_MIN_DISTANCE_COLUMN: low,
        SUMMARY_MAX_DISTANCE_COLUMN: high,
    }


__all__ = [
    "distance_summary_rows_from_estimates",
    "distance_summary_rows_from_long_rows",
]
