from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
import hashlib
import json
import math
from typing import Any

from .contracts import _count, _float_tuple, _non_empty_label, _ordered_tuple, _unique_labels


DEFAULT_MVPA_PATTERN_GROUP_BY = (
    "subject_id",
    "session_id",
    "task_id",
    "direction",
    "model",
    "pattern_source_name",
    "roi_source_name",
    "roi_label",
)
SUPPORTED_MVPA_ROW_PREPARATION_CV_UNITS = frozenset({"run", "session", "subject", "custom"})

_CV_LABEL_COLUMNS = {
    "run": "run_id",
    "session": "session_id",
    "subject": "subject_id",
    "custom": "cv_unit",
}
_NOISE_COLUMNS = (
    "noise_values",
    "noise_usable",
    "noise_feature_count",
    "noise_voxel_index_hash",
)
_EXPECTED_EXCLUSION_QC_CODES = frozenset({"threshold_failure"})


@dataclass(frozen=True)
class PreparedMvpaPatternRow:
    """One validated MVPA pattern row ready for later distance computation."""

    pattern_id: str
    condition_id: str
    cv_unit: str
    cv_label: str
    feature_values: Sequence[float]
    feature_count: int
    group_key: Mapping[str, str]
    source_row_index: int
    voxel_order: str | None = None
    voxel_index_hash: str | None = None
    mean_centering_applied: bool | None = None
    mean_centering_scope: str | None = None
    event_count: int | None = None
    noise_values: Sequence[float] = ()
    noise_usable: bool | None = None
    noise_feature_count: int | None = None
    noise_voxel_index_hash: str | None = None
    noise_status: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "feature_values", _ordered_tuple(self.feature_values, field_name="feature_values"))
        if not isinstance(self.group_key, Mapping):
            raise ValueError("group_key must be a mapping.")
        object.__setattr__(self, "group_key", dict(self.group_key))
        object.__setattr__(self, "noise_values", tuple(self.noise_values))

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class PreparedMvpaPatternGroup:
    """A deterministic group of prepared pattern rows sharing an analysis key."""

    group_id: str
    group_key: Mapping[str, str]
    group_by: Sequence[str]
    rows: Sequence[PreparedMvpaPatternRow]
    cv_unit: str
    cv_labels: Sequence[str]
    condition_ids: Sequence[str]
    feature_count: int
    voxel_order: str | None = None
    voxel_index_hash: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.group_key, Mapping):
            raise ValueError("group_key must be a mapping.")
        object.__setattr__(self, "group_key", dict(self.group_key))
        object.__setattr__(self, "group_by", _ordered_tuple(self.group_by, field_name="group_by"))
        object.__setattr__(self, "rows", _ordered_tuple(self.rows, field_name="rows"))
        object.__setattr__(self, "cv_labels", _ordered_tuple(self.cv_labels, field_name="cv_labels"))
        object.__setattr__(self, "condition_ids", _ordered_tuple(self.condition_ids, field_name="condition_ids"))

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class MvpaPatternRowPreparationQcRow:
    """One row- or group-level QC finding from MVPA pattern row preparation."""

    level: str
    status: str
    code: str
    message: str
    source_row_index: int | None = None
    group_id: str | None = None
    group_key: Mapping[str, str] = field(default_factory=dict)
    pattern_id: str | None = None
    condition_id: str | None = None
    cv_unit: str | None = None
    cv_label: str | None = None
    usable: bool | None = None
    context: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "group_key", dict(self.group_key))
        object.__setattr__(self, "context", dict(self.context))

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class MvpaPatternRowPreparationProvenanceRow:
    """One JSON-safe provenance key/value emitted by row preparation."""

    key: str
    value: Any

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class MvpaPatternRowPreparationResult:
    """JSON-safe in-memory result for generic MVPA pattern row preparation."""

    groups: Sequence[PreparedMvpaPatternGroup]
    qc_rows: Sequence[MvpaPatternRowPreparationQcRow]
    provenance: Sequence[MvpaPatternRowPreparationProvenanceRow]
    warnings: Sequence[str]
    errors: Sequence[str]
    executed: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "groups", tuple(self.groups))
        object.__setattr__(self, "qc_rows", tuple(self.qc_rows))
        object.__setattr__(self, "provenance", tuple(self.provenance))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "errors", tuple(self.errors))

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class _ValidatedNoise:
    values: tuple[float, ...]
    usable: bool | None
    feature_count: int | None
    voxel_index_hash: str | None


@dataclass(frozen=True)
class _ThresholdSweep:
    id: str
    min_events: int | None = None
    min_observations: int | None = None


def prepare_mvpa_pattern_row_groups(
    rows: Iterable[Mapping[str, Any]],
    *,
    group_by: Sequence[str] | None = None,
    cv_unit: str = "run",
    cv_label_column: str | None = None,
    condition_column: str = "condition_id",
    feature_values_column: str = "feature_values",
    threshold_sweeps: Sequence[Mapping[str, Any]] | None = None,
) -> MvpaPatternRowPreparationResult:
    """Validate extraction-like pattern rows and group them without computing distances.

    The input is deliberately mapping-based rather than dataframe-based. Prepared
    rows carry actual CV labels derived from ``run_id``, ``session_id``,
    ``subject_id``, or row ``cv_unit`` values, depending on the requested
    ``cv_unit`` mode. Callers with a backend-neutral canonical label may opt
    into another input column with ``cv_label_column``; omitting it preserves
    the historical column selected by ``cv_unit``.
    """

    resolved_cv_unit = _validated_cv_unit(cv_unit)
    resolved_cv_label_column = (
        _CV_LABEL_COLUMNS[resolved_cv_unit]
        if cv_label_column is None
        else _prepared_label(cv_label_column, field_name="cv_label_column")
    )
    condition_column = _prepared_label(condition_column, field_name="condition_column")
    feature_values_column = _prepared_label(feature_values_column, field_name="feature_values_column")
    thresholds = _validated_threshold_sweeps(threshold_sweeps)
    raw_rows = tuple(rows)
    present_columns = _present_columns(raw_rows)
    group_columns = _resolved_group_by(group_by, present_columns=present_columns)

    prepared_rows: list[PreparedMvpaPatternRow] = []
    qc_rows: list[MvpaPatternRowPreparationQcRow] = []

    for source_row_index, row in enumerate(raw_rows):
        if not isinstance(row, Mapping):
            qc_rows.append(
                _qc_row(
                    level="row",
                    status="failed",
                    code="row_not_mapping",
                    message=f"Source row {source_row_index} is not a mapping.",
                    source_row_index=source_row_index,
                    cv_unit=resolved_cv_unit,
                    usable=False,
                )
            )
            continue

        prepared_row, row_qc = _prepare_one_row(
            row,
            source_row_index=source_row_index,
            group_by=group_columns,
            cv_unit=resolved_cv_unit,
            cv_label_column=resolved_cv_label_column,
            condition_column=condition_column,
            feature_values_column=feature_values_column,
            threshold_sweeps=thresholds,
        )
        qc_rows.extend(row_qc)
        if prepared_row is not None:
            prepared_rows.append(prepared_row)

    groups, group_qc_rows = _prepared_groups(prepared_rows, group_by=group_columns, cv_unit=resolved_cv_unit)
    qc_rows.extend(group_qc_rows)

    warnings, errors = _messages_from_qc(qc_rows)
    provenance = _provenance_rows(
        input_row_count=len(raw_rows),
        prepared_row_count=sum(len(group.rows) for group in groups),
        candidate_prepared_row_count=len(prepared_rows),
        group_count=len(groups),
        qc_row_count=len(qc_rows),
        cv_unit=resolved_cv_unit,
        cv_label_column=resolved_cv_label_column,
        condition_column=condition_column,
        feature_values_column=feature_values_column,
        group_by=group_columns,
        threshold_sweeps=thresholds,
        threshold_failure_count=sum(1 for row in qc_rows if row.code == "threshold_failure"),
    )
    return MvpaPatternRowPreparationResult(
        groups=tuple(groups),
        qc_rows=tuple(qc_rows),
        provenance=provenance,
        warnings=warnings,
        errors=errors,
        executed=True,
    )


def _prepare_one_row(
    row: Mapping[str, Any],
    *,
    source_row_index: int,
    group_by: Sequence[str],
    cv_unit: str,
    cv_label_column: str,
    condition_column: str,
    feature_values_column: str,
    threshold_sweeps: Sequence[_ThresholdSweep],
) -> tuple[PreparedMvpaPatternRow | None, tuple[MvpaPatternRowPreparationQcRow, ...]]:
    pattern_id = _clean_label(row.get("pattern_id", f"mvpa-pattern-row-{source_row_index:06d}"))
    condition_id = _clean_label(row.get(condition_column))
    cv_label = _clean_label(row.get(cv_label_column))
    group_key = _group_key(row, group_by)
    usable = _optional_bool(row.get("usable", True))
    qc_rows: list[MvpaPatternRowPreparationQcRow] = []

    def finding(code: str, message: str, *, status: str = "failed") -> MvpaPatternRowPreparationQcRow:
        return _qc_row(
            level="row", status=status, code=code, message=f"Source row {source_row_index} {message}",
            source_row_index=source_row_index, group_key=group_key, pattern_id=pattern_id,
            condition_id=condition_id, cv_unit=cv_unit, cv_label=cv_label, usable=usable,
        )

    if usable is False:
        return None, (finding("row_unusable", "is marked usable=False.", status="excluded"),)
    if usable is None:
        return None, (finding("invalid_usable", "requires a boolean usable flag when provided."),)
    if pattern_id is None:
        return None, (finding("invalid_pattern_id", "requires a nonblank unpadded text pattern_id."),)
    if condition_id is None:
        qc_rows.append(finding("missing_condition_id", f"requires nonblank unpadded text in {condition_column!r}."))
    if cv_label is None:
        qc_rows.append(finding(
            "missing_cv_label",
            f"requires nonblank unpadded text in CV label column {cv_label_column!r} for cv_unit={cv_unit!r}.",
        ))
    for column in group_by:
        if column not in group_key:
            qc_rows.append(finding("missing_group_value", f"requires nonblank unpadded text in {column!r}."))
    for column in ("voxel_order", "voxel_index_hash", "mean_centering_scope"):
        if row.get(column) is not None and _clean_label(row[column]) is None:
            qc_rows.append(finding(f"invalid_{column}", f"requires nonblank unpadded text in {column!r}."))
    centered = _optional_bool(row.get("mean_centering_applied"))
    if row.get("mean_centering_applied") is not None and centered is None:
        qc_rows.append(finding("invalid_mean_centering_applied", "requires a boolean mean_centering_applied flag."))

    event_count, event_error = _optional_non_negative_int(row.get("event_count"), label="event_count")
    n_events, alias_error = _optional_non_negative_int(row.get("n_events"), label="n_events")
    count_error = event_error or alias_error
    if count_error is not None:
        qc_rows.append(finding("invalid_event_count", count_error))
    elif event_count is None:
        event_count = n_events
    elif n_events is not None and event_count != n_events:
        qc_rows.append(finding("invalid_event_count", "has conflicting event_count and n_events."))

    feature_values, feature_error = _finite_number_tuple(row.get(feature_values_column), label=feature_values_column)
    if feature_error is not None:
        qc_rows.append(finding("invalid_feature_values", feature_error))
    feature_count = len(feature_values) if feature_values is not None else None
    declared_feature_count, count_error = _optional_non_negative_int(row.get("feature_count"), label="feature_count")
    if count_error is not None:
        qc_rows.append(finding("invalid_feature_count", count_error))
    elif declared_feature_count is not None and feature_count is not None and declared_feature_count != feature_count:
        qc_rows.append(finding(
            "feature_count_mismatch",
            f"declares feature_count={declared_feature_count}, but {feature_values_column!r} has length {feature_count}.",
        ))

    if not qc_rows:
        qc_rows.extend(
            _event_threshold_qc_rows(
                row,
                threshold_sweeps=threshold_sweeps,
                observed_event_count=event_count,
                source_row_index=source_row_index,
                group_key=group_key,
                pattern_id=pattern_id,
                condition_id=condition_id,
                cv_unit=cv_unit,
                cv_label=cv_label,
            )
        )

    noise, noise_qc_rows = _validated_noise(
        row,
        source_row_index=source_row_index,
        group_key=group_key,
        pattern_id=pattern_id,
        condition_id=condition_id,
        cv_unit=cv_unit,
        cv_label=cv_label,
    )
    qc_rows.extend(noise_qc_rows)

    if any(qc.status == "failed" for qc in qc_rows):
        return None, tuple(qc_rows)

    if condition_id is None or cv_label is None or feature_values is None or feature_count is None:
        return None, tuple(qc_rows)

    return (
        PreparedMvpaPatternRow(
            pattern_id=pattern_id,
            condition_id=condition_id,
            cv_unit=cv_unit,
            cv_label=cv_label,
            feature_values=feature_values,
            feature_count=feature_count,
            group_key=group_key,
            source_row_index=source_row_index,
            voxel_order=row.get("voxel_order"),
            voxel_index_hash=row.get("voxel_index_hash"),
            mean_centering_applied=centered,
            mean_centering_scope=row.get("mean_centering_scope"),
            event_count=event_count,
            noise_values=noise.values,
            noise_usable=noise.usable,
            noise_feature_count=noise.feature_count,
            noise_voxel_index_hash=noise.voxel_index_hash,
            noise_status=_clean_label(row.get("noise_status")),
        ),
        tuple(qc_rows),
    )


def _prepared_groups(
    rows: Sequence[PreparedMvpaPatternRow],
    *,
    group_by: Sequence[str],
    cv_unit: str,
) -> tuple[list[PreparedMvpaPatternGroup], list[MvpaPatternRowPreparationQcRow]]:
    grouped: OrderedDict[tuple[tuple[str, str], ...], list[PreparedMvpaPatternRow]] = OrderedDict()
    for row in sorted(rows, key=lambda candidate: candidate.source_row_index):
        grouped.setdefault(_group_tuple(row.group_key, group_by), []).append(row)

    groups: list[PreparedMvpaPatternGroup] = []
    qc_rows: list[MvpaPatternRowPreparationQcRow] = []
    for group_tuple in sorted(grouped):
        group_rows = tuple(grouped[group_tuple])
        group_key = dict(group_tuple)
        group_id = _group_id(group_key, group_by)
        group = PreparedMvpaPatternGroup(
            group_id=group_id,
            group_key=group_key,
            group_by=group_by,
            rows=group_rows,
            cv_unit=cv_unit,
            cv_labels=_first_seen(row.cv_label for row in group_rows),
            condition_ids=_first_seen(row.condition_id for row in group_rows),
            feature_count=group_rows[0].feature_count,
            voxel_order=_only_present_value(row.voxel_order for row in group_rows),
            voxel_index_hash=_only_present_value(row.voxel_index_hash for row in group_rows),
        )
        failures = _group_consistency_qc(group)
        if failures:
            qc_rows.extend(failures)
        else:
            groups.append(group)
    return groups, qc_rows


def _group_consistency_qc(group: PreparedMvpaPatternGroup) -> tuple[MvpaPatternRowPreparationQcRow, ...]:
    """Check the entire analysis unit, including rows outside a requested pair."""
    failures: list[MvpaPatternRowPreparationQcRow] = []

    def fail(code: str, message: str) -> None:
        failures.append(_qc_row(
            level="group", status="failed", code=code, message=f"Group {group.group_id} {message}",
            group_id=group.group_id, group_key=group.group_key, cv_unit=group.cv_unit,
        ))

    rows = group.rows
    if not rows:
        fail("empty_prepared_group", "has no prepared rows for distance computation.")
        return tuple(failures)

    try:
        _prepared_labels(group.group_by, field_name="group_by", allow_empty=True)
        if set(group.group_by) != set(group.group_key):
            raise ValueError("group_by must match the group key columns.")
        _validated_cv_unit(group.cv_unit)
        _count(group.feature_count, field_name="feature_count", minimum=1)
        for row in rows:
            if not isinstance(row, PreparedMvpaPatternRow):
                raise ValueError("rows must contain PreparedMvpaPatternRow values.")
            _prepared_label(row.pattern_id, field_name="pattern_id")
            _prepared_label(row.condition_id, field_name="condition_id")
            _prepared_label(row.cv_label, field_name="cv_label")
            _count(row.source_row_index, field_name="source_row_index")
            _count(row.feature_count, field_name="feature_count", minimum=1)
            if row.event_count is not None:
                _count(row.event_count, field_name="event_count")
            _prepared_label(row.cv_unit, field_name="cv_unit")
            for column, value in row.group_key.items():
                _prepared_label(column, field_name="group_key")
                _prepared_label(value, field_name="group_key")
            if row.cv_unit != group.cv_unit or row.group_key != group.group_key:
                raise ValueError(f"row {row.source_row_index} disagrees with group_key or cv_unit.")
            if row.mean_centering_applied is not None and not isinstance(row.mean_centering_applied, bool):
                raise ValueError("mean_centering_applied must be boolean when provided.")
    except ValueError as exc:
        fail("invalid_prepared_group", f"has invalid metadata. {exc}")
        return tuple(failures)

    if len({row.pattern_id for row in rows}) != len(rows):
        fail("duplicate_pattern_id", "requires a unique pattern_id for each observation.")
    if len({row.source_row_index for row in rows}) != len(rows):
        fail("duplicate_source_row_index", "requires a unique source_row_index for each observation.")
    if any(row.feature_count != group.feature_count or len(row.feature_values) != group.feature_count for row in rows):
        fail("feature_width_mismatch", "has inconsistent feature widths.")

    try:
        _prepared_labels(group.cv_labels, field_name="cv_labels")
        if set(group.cv_labels) != {row.cv_label for row in rows}:
            raise ValueError("cv_labels must match the observed CV labels.")
    except ValueError as exc:
        fail("invalid_cv_labels", f"has invalid CV labels. {exc}")
    try:
        _prepared_labels(group.condition_ids, field_name="condition_ids")
        observed = {row.condition_id for row in rows}
        if observed.difference(group.condition_ids):
            raise ValueError("condition_ids is missing observed conditions.")
        missing = tuple(label for label in group.condition_ids if label not in observed)
        if missing:
            fail("missing_selected_condition", f"is missing prepared rows for conditions: {_joined(missing)}.")
    except ValueError as exc:
        fail("invalid_condition_order", f"has invalid condition_ids. {exc}")

    centered = {row.mean_centering_applied for row in rows if row.mean_centering_applied is not None}
    for name in ("voxel_order", "voxel_index_hash", "mean_centering_scope"):
        values = [getattr(row, name) for row in rows]
        values.append(getattr(group, name, None))
        present = [value for value in values if value is not None]
        if any(_clean_label(value) is None for value in present) or len(set(present)) > 1:
            fail(f"{name}_mismatch", f"has invalid or inconsistent {name} values.")
        elif name == "mean_centering_scope" and present:
            centered.add(present[0] != "none")
    if len(centered) > 1:
        fail("mean_centering_mismatch", "has conflicting mean-centering declarations.")
    return tuple(failures)


def _validated_noise(
    row: Mapping[str, Any],
    *,
    source_row_index: int,
    group_key: Mapping[str, str],
    pattern_id: str,
    condition_id: str | None,
    cv_unit: str,
    cv_label: str | None,
) -> tuple[_ValidatedNoise, tuple[MvpaPatternRowPreparationQcRow, ...]]:
    qc_rows: list[MvpaPatternRowPreparationQcRow] = []
    noise_fields_present = any(column in row for column in _NOISE_COLUMNS)
    raw_noise_values = row.get("noise_values")
    noise_values: tuple[float, ...] = ()
    noise_feature_count: int | None = None
    identity_noise_unused = (
        str(row.get("noise_status") or "").strip().lower() == "unused"
        and row.get("noise_usable") is False
        and raw_noise_values in (None, (), [])
    )

    if identity_noise_unused:
        pass
    elif "noise_values" in row and raw_noise_values is not None:
        values, error = _finite_number_tuple(raw_noise_values, label="noise_values")
        if error is None and values is not None:
            noise_values = values
        else:
            qc_rows.append(
                _qc_row(
                    level="noise",
                    status="warning",
                    code="invalid_noise_values",
                    message=f"Source row {source_row_index} {error}",
                    source_row_index=source_row_index,
                    group_key=group_key,
                    pattern_id=pattern_id,
                    condition_id=condition_id,
                    cv_unit=cv_unit,
                    cv_label=cv_label,
                    usable=True,
                )
            )
    elif noise_fields_present:
        qc_rows.append(
            _qc_row(
                level="noise",
                status="warning",
                code="missing_noise_values",
                message=f"Source row {source_row_index} has noise metadata but no usable noise_values.",
                source_row_index=source_row_index,
                group_key=group_key,
                pattern_id=pattern_id,
                condition_id=condition_id,
                cv_unit=cv_unit,
                cv_label=cv_label,
                usable=True,
            )
        )

    declared_noise_feature_count, count_error = _optional_non_negative_int(
        row.get("noise_feature_count"),
        label="noise_feature_count",
    )
    if count_error is not None:
        qc_rows.append(
            _qc_row(
                level="noise",
                status="warning",
                code="invalid_noise_feature_count",
                message=f"Source row {source_row_index} {count_error}",
                source_row_index=source_row_index,
                group_key=group_key,
                pattern_id=pattern_id,
                condition_id=condition_id,
                cv_unit=cv_unit,
                cv_label=cv_label,
                usable=True,
            )
        )
    elif declared_noise_feature_count is not None:
        noise_feature_count = declared_noise_feature_count
        if noise_values and declared_noise_feature_count != len(noise_values):
            qc_rows.append(
                _qc_row(
                    level="noise",
                    status="warning",
                    code="noise_feature_count_mismatch",
                    message=(
                        f"Source row {source_row_index} declares noise_feature_count="
                        f"{declared_noise_feature_count}, but noise_values has length {len(noise_values)}."
                    ),
                    source_row_index=source_row_index,
                    group_key=group_key,
                    pattern_id=pattern_id,
                    condition_id=condition_id,
                    cv_unit=cv_unit,
                    cv_label=cv_label,
                    usable=True,
                )
            )
    elif noise_values:
        noise_feature_count = len(noise_values)

    noise_usable = row.get("noise_usable")
    if noise_usable is not None and not isinstance(noise_usable, bool):
        qc_rows.append(
            _qc_row(
                level="noise",
                status="warning",
                code="invalid_noise_usable",
                message=f"Source row {source_row_index} noise_usable must be a boolean when provided.",
                source_row_index=source_row_index,
                group_key=group_key,
                pattern_id=pattern_id,
                condition_id=condition_id,
                cv_unit=cv_unit,
                cv_label=cv_label,
                usable=True,
            )
        )
        noise_usable = None

    return (
        _ValidatedNoise(
            values=noise_values,
            usable=noise_usable,
            feature_count=noise_feature_count,
            voxel_index_hash=_optional_label(row.get("noise_voxel_index_hash")),
        ),
        tuple(qc_rows),
    )


def _event_threshold_qc_rows(
    row: Mapping[str, Any],
    *,
    threshold_sweeps: Sequence[_ThresholdSweep],
    observed_event_count: int | None,
    source_row_index: int,
    group_key: Mapping[str, str],
    pattern_id: str,
    condition_id: str | None,
    cv_unit: str,
    cv_label: str | None,
    group_id: str | None = None,
) -> tuple[MvpaPatternRowPreparationQcRow, ...]:
    qc_rows: list[MvpaPatternRowPreparationQcRow] = []
    for sweep in threshold_sweeps:
        if sweep.min_events is None:
            continue
        failure_reason = None
        if observed_event_count is None:
            failure_reason = "event_count_metadata_missing"
        elif observed_event_count < sweep.min_events:
            failure_reason = "observed_events_below_required_minimum"
        if failure_reason is None:
            continue
        context = _threshold_context(
            row,
            threshold_id=sweep.id,
            threshold_type="min_events",
            required_value=sweep.min_events,
            observed_value=observed_event_count,
            failure_reason=failure_reason,
            condition_id=condition_id,
        )
        qc_rows.append(
            _qc_row(
                level="threshold",
                status="failed",
                code="threshold_failure",
                message=(
                    f"Source row {source_row_index} failed threshold {sweep.id!r} "
                    f"for min_events: observed {observed_event_count!r}, required {sweep.min_events}."
                ),
                source_row_index=source_row_index,
                group_key=group_key,
                group_id=group_id or _group_id(group_key, tuple(group_key)),
                pattern_id=pattern_id,
                condition_id=condition_id,
                cv_unit=cv_unit,
                cv_label=cv_label,
                usable=True,
                context=context,
            )
        )
    return tuple(qc_rows)


def _threshold_context(
    row: Mapping[str, Any],
    *,
    threshold_id: str,
    threshold_type: str,
    required_value: int,
    observed_value: int | None,
    failure_reason: str,
    condition_id: str | None,
) -> dict[str, Any]:
    context = {
        "threshold_id": threshold_id,
        "threshold_type": threshold_type,
        "required_value": required_value,
        "observed_value": observed_value,
        "failure_reason": failure_reason,
        "condition_id": condition_id,
    }
    for key in (
        "subject_id",
        "session_id",
        "run_id",
        "roi_label",
        "contrast_id",
        "group_id",
        "pattern_source_name",
        "roi_source_name",
    ):
        value = row.get(key)
        if value is not None:
            context[key] = _json_safe(value)
    return context


def _aliased_label(row: Mapping[str, Any], names: Sequence[str], *, field_name: str) -> str | None:
    values = {_prepared_label(row[name], field_name=field_name) for name in names if name in row}
    if len(values) > 1:
        raise ValueError(f"{field_name} has conflicting aliases: {_joined(names)}.")
    return next(iter(values), None)


def _threshold_minimum(row: Mapping[str, Any], name: str, *, label: str) -> int | None:
    counts: set[int] = set()
    for key in (name, f"{name}_per_condition"):
        if key in row:
            value, error = _optional_non_negative_int(row[key], label=key)
            if error or value is None:
                raise ValueError(f"{label} {key} must be a non-negative integer.")
            counts.add(value)
    if len(counts) > 1:
        raise ValueError(f"{label} has conflicting values for {name}.")
    return next(iter(counts), None)


def _validated_threshold_sweeps(value: Sequence[Mapping[str, Any]] | None) -> tuple[_ThresholdSweep, ...]:
    if value is None:
        return ()
    sweeps: list[_ThresholdSweep] = []
    seen: set[str] = set()
    for index, row in enumerate(_ordered_tuple(value, field_name="threshold_sweeps"), start=1):
        label = f"threshold_sweeps item {index}"
        if not isinstance(row, Mapping):
            raise ValueError(f"{label} must be a mapping.")
        unknown = set(row).difference({
            "id", "name", "min_events", "min_events_per_condition",
            "min_observations", "min_observations_per_condition",
        })
        if unknown:
            raise ValueError(f"{label} has unsupported fields: {_joined(sorted(map(str, unknown)))}.")
        threshold_id = _aliased_label(row, ("id", "name"), field_name=f"{label} id") or f"threshold-{index}"
        if threshold_id in seen:
            raise ValueError(f"Duplicate threshold ID {threshold_id!r}.")
        seen.add(threshold_id)
        events = _threshold_minimum(row, "min_events", label=label)
        observations = _threshold_minimum(row, "min_observations", label=label)
        if events is None and observations is None:
            raise ValueError(f"{label} must define min_events or min_observations.")
        sweeps.append(_ThresholdSweep(threshold_id, min_events=events, min_observations=observations))
    return tuple(sweeps)


def _prepared_label(value: object, *, field_name: str) -> str:
    label = _non_empty_label(value, field_name=field_name)
    if str(label) != label:
        raise ValueError(f"{field_name} must retain its value when converted to text.")
    return label


def _prepared_labels(values: Sequence[str], *, field_name: str, allow_empty: bool = False) -> tuple[str, ...]:
    labels = _unique_labels(values, field_name=field_name, allow_empty=allow_empty)
    if any(str(label) != label for label in labels):
        raise ValueError(f"{field_name} must retain their values when converted to text.")
    return labels


def _validated_cv_unit(value: object) -> str:
    cv_unit = _prepared_label(value, field_name="cv_unit")
    if cv_unit not in SUPPORTED_MVPA_ROW_PREPARATION_CV_UNITS:
        supported = ", ".join(sorted(SUPPORTED_MVPA_ROW_PREPARATION_CV_UNITS))
        raise ValueError(f"Unsupported cv_unit {cv_unit!r}. Use one of: {supported}.")
    return cv_unit


def _resolved_group_by(group_by: Sequence[str] | None, *, present_columns: set[str]) -> tuple[str, ...]:
    if group_by is None:
        return tuple(column for column in DEFAULT_MVPA_PATTERN_GROUP_BY if column in present_columns)
    return _prepared_labels(group_by, field_name="group_by", allow_empty=True)


def _present_columns(rows: Sequence[object]) -> set[str]:
    columns: set[str] = set()
    for row in rows:
        if isinstance(row, Mapping) and _optional_bool(row.get("usable", True)) is True:
            columns.update(column for column in row if isinstance(column, str))
    return columns


def _group_key(row: Mapping[str, Any], group_by: Sequence[str]) -> dict[str, str]:
    key: dict[str, str] = {}
    for column in group_by:
        value = _clean_label(row.get(column))
        if value is not None:
            key[column] = value
    return key


def _group_tuple(group_key: Mapping[str, str], group_by: Sequence[str]) -> tuple[tuple[str, str], ...]:
    return tuple((column, group_key[column]) for column in group_by)


def _group_id(group_key: Mapping[str, str], group_by: Sequence[str]) -> str:
    if not group_by:
        return "mvpa-pattern-group-all"
    payload = json.dumps(
        [(column, group_key[column]) for column in group_by],
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"mvpa-pattern-group-{digest}"


def _clean_label(value: object) -> str | None:
    if value is None:
        return None
    try:
        return _prepared_label(value, field_name="label")
    except ValueError:
        return None


def _optional_label(value: object) -> str | None:
    if value is None:
        return None
    label = str(value).strip()
    return label or None


def _optional_bool(value: object) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y"}:
            return True
        if text in {"0", "false", "no", "n"}:
            return False
    return None


def _finite_number_tuple(value: object, *, label: str) -> tuple[tuple[float, ...] | None, str | None]:
    try:
        return _float_tuple(value, field_name=label), None
    except ValueError as exc:
        return None, str(exc)


def _optional_non_negative_int(value: object, *, label: str) -> tuple[int | None, str | None]:
    if value is None:
        return None, None
    try:
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None, None
            if text.isdecimal():
                value = int(text)
        return _count(value, field_name=label), None
    except ValueError:
        return None, f"{label} must be a non-negative integer when provided."


def _qc_row(
    *,
    level: str,
    status: str,
    code: str,
    message: str,
    source_row_index: int | None = None,
    group_id: str | None = None,
    group_key: Mapping[str, str] | None = None,
    pattern_id: str | None = None,
    condition_id: str | None = None,
    cv_unit: str | None = None,
    cv_label: str | None = None,
    usable: bool | None = None,
    context: Mapping[str, Any] | None = None,
) -> MvpaPatternRowPreparationQcRow:
    return MvpaPatternRowPreparationQcRow(
        level=level,
        status=status,
        code=code,
        message=message,
        source_row_index=source_row_index,
        group_id=group_id,
        group_key=group_key or {},
        pattern_id=pattern_id,
        condition_id=condition_id,
        cv_unit=cv_unit,
        cv_label=cv_label,
        usable=usable,
        context=context or {},
    )


def _messages_from_qc(qc_rows: Sequence[MvpaPatternRowPreparationQcRow]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    warnings: list[str] = []
    errors: list[str] = []
    for qc_row in qc_rows:
        if qc_row.status == "failed" and qc_row.code not in _EXPECTED_EXCLUSION_QC_CODES:
            errors.append(qc_row.message)
        else:
            warnings.append(qc_row.message)
    return _unique(warnings), _unique(errors)


def _provenance_rows(
    *,
    input_row_count: int,
    prepared_row_count: int,
    candidate_prepared_row_count: int,
    group_count: int,
    qc_row_count: int,
    cv_unit: str,
    cv_label_column: str,
    condition_column: str,
    feature_values_column: str,
    group_by: Sequence[str],
    threshold_sweeps: Sequence[_ThresholdSweep],
    threshold_failure_count: int,
) -> tuple[MvpaPatternRowPreparationProvenanceRow, ...]:
    return (
        MvpaPatternRowPreparationProvenanceRow("source", "research_platform.analysis.mvpa.row_preparation"),
        MvpaPatternRowPreparationProvenanceRow("phase", "3B.1"),
        MvpaPatternRowPreparationProvenanceRow("input_row_count", input_row_count),
        MvpaPatternRowPreparationProvenanceRow("candidate_prepared_row_count", candidate_prepared_row_count),
        MvpaPatternRowPreparationProvenanceRow("prepared_row_count", prepared_row_count),
        MvpaPatternRowPreparationProvenanceRow("group_count", group_count),
        MvpaPatternRowPreparationProvenanceRow("qc_row_count", qc_row_count),
        MvpaPatternRowPreparationProvenanceRow("cv_unit", cv_unit),
        MvpaPatternRowPreparationProvenanceRow("cv_label_column", cv_label_column),
        MvpaPatternRowPreparationProvenanceRow("condition_column", condition_column),
        MvpaPatternRowPreparationProvenanceRow("feature_values_column", feature_values_column),
        MvpaPatternRowPreparationProvenanceRow("group_by", tuple(group_by)),
        MvpaPatternRowPreparationProvenanceRow(
            "threshold_sweeps",
            tuple(
                {
                    "id": sweep.id,
                    "min_events": sweep.min_events,
                    "min_observations": sweep.min_observations,
                }
                for sweep in threshold_sweeps
            ),
        ),
        MvpaPatternRowPreparationProvenanceRow("threshold_failure_count", threshold_failure_count),
        MvpaPatternRowPreparationProvenanceRow("distance_computation", False),
        MvpaPatternRowPreparationProvenanceRow("output_written", False),
    )


def _first_seen(values: Iterable[str]) -> tuple[str, ...]:
    ordered: OrderedDict[str, None] = OrderedDict()
    for value in values:
        ordered[value] = None
    return tuple(ordered)


def _only_present_value(values: Iterable[str | None]) -> str | None:
    present = tuple(_first_seen(value for value in values if value is not None))
    if len(present) == 1:
        return present[0]
    return None


def _joined(values: Iterable[object]) -> str:
    return ", ".join(str(value) for value in values)


def _unique(values: Sequence[str]) -> tuple[str, ...]:
    ordered: OrderedDict[str, None] = OrderedDict()
    for value in values:
        ordered[value] = None
    return tuple(ordered)


def _json_safe_dataclass(instance: object) -> dict[str, Any]:
    if not is_dataclass(instance):
        raise TypeError("_json_safe_dataclass requires a dataclass instance.")
    return {field.name: _json_safe(getattr(instance, field.name)) for field in fields(instance)}


def _json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return _json_safe_dataclass(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON-safe MVPA row preparation results cannot contain non-finite floats.")
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


__all__ = [
    "DEFAULT_MVPA_PATTERN_GROUP_BY",
    "MvpaPatternRowPreparationProvenanceRow",
    "MvpaPatternRowPreparationQcRow",
    "MvpaPatternRowPreparationResult",
    "PreparedMvpaPatternGroup",
    "PreparedMvpaPatternRow",
    "SUPPORTED_MVPA_ROW_PREPARATION_CV_UNITS",
    "prepare_mvpa_pattern_row_groups",
]
