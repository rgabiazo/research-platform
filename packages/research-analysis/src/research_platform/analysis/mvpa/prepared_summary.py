from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
import math
from typing import Any

from .contracts import _finite_distance
from .prepared_distances import PreparedMvpaDistanceQcRow, PreparedMvpaDistanceResult, PreparedMvpaDistanceRow
from .summary import _SummaryGroups, _conflicting_group_field


DEFAULT_PREPARED_MVPA_DISTANCE_SUMMARY_GROUP_BY = (
    "group_id",
    "condition_id_a",
    "condition_id_b",
    "metric",
    "engine_name",
    "normalization_method",
)
_PREPARED_DISTANCE_TOP_LEVEL_FIELDS = frozenset(f.name for f in fields(PreparedMvpaDistanceRow))
_MIXED_METADATA_FIELDS = ("metric", "engine_name", "normalization_method")


@dataclass(frozen=True)
class PreparedMvpaDistanceSummaryQcRow:
    """One JSON-safe QC row from prepared MVPA distance summarization."""

    level: str
    status: str
    code: str
    message: str
    source: str = "prepared_summary"
    source_row_index: int | None = None
    group_id: str | None = None
    group_key: Mapping[str, Any] = field(default_factory=dict)
    condition_id_a: str | None = None
    condition_id_b: str | None = None
    field_name: str | None = None
    context: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "level", _non_empty_label(self.level, field_name="level"))
        object.__setattr__(self, "status", _non_empty_label(self.status, field_name="status"))
        object.__setattr__(self, "code", _non_empty_label(self.code, field_name="code"))
        object.__setattr__(self, "message", _non_empty_label(self.message, field_name="message"))
        object.__setattr__(self, "source", _non_empty_label(self.source, field_name="source"))
        object.__setattr__(self, "group_key", dict(self.group_key))
        object.__setattr__(self, "context", dict(self.context))

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class PreparedMvpaDistanceSummaryProvenanceRow:
    """One JSON-safe provenance key/value for prepared MVPA distance summaries."""

    key: str
    value: Any

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", _non_empty_label(self.key, field_name="key"))

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class PreparedMvpaDistanceSummaryResult:
    """JSON-safe in-memory result for prepared MVPA distance summaries."""

    summary_rows: Sequence[Mapping[str, Any]]
    qc_rows: Sequence[PreparedMvpaDistanceSummaryQcRow]
    provenance: Sequence[PreparedMvpaDistanceSummaryProvenanceRow]
    warnings: Sequence[str]
    errors: Sequence[str]
    executed: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "summary_rows", tuple(dict(row) for row in self.summary_rows))
        object.__setattr__(self, "qc_rows", tuple(self.qc_rows))
        object.__setattr__(self, "provenance", tuple(self.provenance))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "errors", tuple(self.errors))

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


def summarize_prepared_mvpa_distances(
    source: Any,
    *,
    group_by: Sequence[str] | None = None,
) -> PreparedMvpaDistanceSummaryResult:
    """Summarize in-memory prepared MVPA distance rows without computing distances."""

    groups = _SummaryGroups(DEFAULT_PREPARED_MVPA_DISTANCE_SUMMARY_GROUP_BY if group_by is None else group_by)
    metadata: dict[str, set[str]] = {name: set() for name in _MIXED_METADATA_FIELDS if name not in groups.group_by}
    rows, qc_rows, executed = _source_rows(source)
    count = invalid = 0
    for index, row in enumerate(rows):
        count += 1
        failures = _add_distance(row, index, groups, metadata)
        if failures:
            invalid += 1
            qc_rows.extend(failures)

    if not count and not any(qc.status == "failed" for qc in qc_rows):
        qc_rows.append(PreparedMvpaDistanceSummaryQcRow(
            "input", "warning", "empty_input", "Prepared MVPA distance summary input contains no distance rows.",
        ))
    for name, values in metadata.items():
        if len(values) > 1:
            qc_rows.append(PreparedMvpaDistanceSummaryQcRow(
                "summary", "warning", "mixed_metadata_not_grouped",
                f"Prepared MVPA distance rows mix {name!r} values, but that field is not included in group_by.",
                field_name=name, context={"distinct_value_count": len(values)},
            ))

    try:
        summary_rows = groups.summary_rows() if executed else []
    except ValueError as exc:
        summary_rows = []
        code = "mixed_group_labels" if groups.mixed_fields else "summary_out_of_range"
        qc_rows.append(PreparedMvpaDistanceSummaryQcRow("summary", "failed", code, str(exc)))

    warnings, errors = _messages_from_qc(qc_rows)
    provenance = _provenance_rows(
        input_row_count=count,
        valid_distance_row_count=count - invalid,
        invalid_distance_row_count=invalid,
        summary_row_count=len(summary_rows),
        qc_row_count=len(qc_rows),
        group_by=groups.group_by,
        grouping_policy=_grouping_policy(group_by, groups.group_by),
    )
    return PreparedMvpaDistanceSummaryResult(
        summary_rows=summary_rows,
        qc_rows=qc_rows,
        provenance=provenance,
        warnings=warnings,
        errors=errors,
        executed=executed,
    )


def prepared_mvpa_distance_summary_rows(
    source: Any,
    *,
    group_by: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Return prepared MVPA distance summary rows, raising if QC failed."""

    result = summarize_prepared_mvpa_distances(source, group_by=group_by)
    failed_qc_rows = tuple(qc_row for qc_row in result.qc_rows if qc_row.status == "failed")
    if failed_qc_rows:
        codes = ", ".join(_unique(qc_row.code for qc_row in failed_qc_rows))
        raise ValueError(f"Prepared MVPA distance summary failed QC ({codes}). {failed_qc_rows[0].message}")
    return [dict(row) for row in result.summary_rows]


def _grouping_policy(group_by: Sequence[str] | None, resolved_group_by: Sequence[str]) -> str:
    if group_by is None:
        return "default_non_collapsing"
    if not resolved_group_by:
        return "global"
    return "explicit"


def _source_rows(source: Any) -> tuple[Iterable[Any], list[PreparedMvpaDistanceSummaryQcRow], bool]:
    if isinstance(source, PreparedMvpaDistanceResult):
        source = vars(source)
    qc_rows: list[PreparedMvpaDistanceSummaryQcRow] = []
    executed = True
    if isinstance(source, Mapping) and "distances" in source:
        qc_rows = _source_qc_rows(source)
        executed = source.get("executed", True) is True
        if not executed:
            qc_rows.append(PreparedMvpaDistanceSummaryQcRow(
                "input", "failed", "source_not_executed", "Prepared MVPA distance computation did not execute.",
            ))
        source = source["distances"]
    if isinstance(source, (PreparedMvpaDistanceRow, Mapping)):
        return (source,), qc_rows, executed
    if isinstance(source, (str, bytes)) or not isinstance(source, Iterable):
        qc_rows.append(PreparedMvpaDistanceSummaryQcRow(
            "input", "failed", "unsupported_row_shape",
            "Prepared MVPA distance summary source must be a result, row, mapping, or iterable rows.",
        ))
        return (), qc_rows, executed
    return source, qc_rows, executed


def _source_qc_rows(source: Mapping[str, Any]) -> list[PreparedMvpaDistanceSummaryQcRow]:
    rows: list[PreparedMvpaDistanceSummaryQcRow] = []
    records = source.get("qc_rows", ())
    if not isinstance(records, Iterable) or isinstance(records, (str, bytes, Mapping)):
        records = (records,)
    for record in records:
        if isinstance(record, PreparedMvpaDistanceQcRow):
            record = vars(record)
        if not isinstance(record, Mapping):
            record = {}
        details = record.get("context")
        context = dict(details) if isinstance(details, Mapping) else {}
        for name in ("pattern_id", "condition_id", "condition_pair_id", "cv_unit", "cv_label", "usable"):
            if record.get(name) is not None:
                context[name] = record[name]
        index = record.get("source_row_index")
        status = record.get("status")
        usable = context.get("usable")
        if (
            not isinstance(status, str)
            or status not in ("ok", "warning", "excluded", "failed")
            or (usable is not None and type(usable) is not bool)
            or (status == "ok" and usable is False)
            or (index is not None and (type(index) is not int or index < 0))
        ):
            rows.append(PreparedMvpaDistanceSummaryQcRow(
                "input", "failed", "invalid_source_qc", "Invalid prepared distance QC record.",
            ))
            continue
        rows.append(PreparedMvpaDistanceSummaryQcRow(
            level=_optional_label(record.get("level")) or "input",
            status=status,
            code=_optional_label(record.get("code")) or f"source_{status}",
            message=_optional_label(record.get("message")) or f"Prepared distance QC reported {status}.",
            source=_optional_label(record.get("source")) or "prepared_distances",
            source_row_index=index,
            group_id=_optional_label(record.get("group_id")),
            group_key=_qc_mapping(record.get("group_key")),
            condition_id_a=_optional_label(record.get("condition_id_a")),
            condition_id_b=_optional_label(record.get("condition_id_b")),
            field_name=_optional_label(record.get("field_name")),
            context=_qc_mapping(context),
        ))

    # A result can carry messages separately or repeat its QC messages.
    seen = {(row.status == "failed", row.message) for row in rows if row.status != "ok"}
    for field_name, status in (("errors", "failed"), ("warnings", "warning")):
        messages = source.get(field_name, ())
        if isinstance(messages, (str, bytes, Mapping)) or not isinstance(messages, Iterable):
            messages = (messages,)
        for message in messages:
            text = _optional_label(message) or f"Prepared distance source reported {field_name}."
            key = (status == "failed", text)
            if key not in seen:
                rows.append(PreparedMvpaDistanceSummaryQcRow(
                    "input", status, f"source_{status}", text, source="prepared_distances",
                ))
                seen.add(key)
    return rows


def _add_distance(
    row: Any,
    index: int,
    groups: _SummaryGroups,
    metadata: dict[str, set[str]],
) -> list[PreparedMvpaDistanceSummaryQcRow]:
    if isinstance(row, PreparedMvpaDistanceRow):
        row = vars(row)
    if not isinstance(row, Mapping):
        return [PreparedMvpaDistanceSummaryQcRow(
            "row", "failed", "unsupported_row_shape",
            f"Prepared MVPA distance row {index} must be a mapping or PreparedMvpaDistanceRow.",
            source_row_index=index,
        )]
    group_key = row.get("group_key", {})

    def failed(code: str, message: str, name: str | None = None) -> PreparedMvpaDistanceSummaryQcRow:
        return PreparedMvpaDistanceSummaryQcRow(
            "row", "failed", code, f"Prepared MVPA distance row {index} {message}",
            source_row_index=index, group_id=_optional_label(row.get("group_id")),
            group_key=_qc_mapping(group_key), condition_id_a=_optional_label(row.get("condition_id_a")),
            condition_id_b=_optional_label(row.get("condition_id_b")), field_name=name,
        )

    if not isinstance(group_key, Mapping):
        return [failed("invalid_group_key", "has a non-mapping group_key.", "group_key")]
    if row.get("distance") is None:
        return [failed("missing_distance", "is missing required field 'distance'.", "distance")]
    try:
        distance = _finite_distance(row["distance"])
    except ValueError as exc:
        return [failed("invalid_distance", f"has an invalid distance. {exc}", "distance")]

    conflict = _conflicting_group_field(row, group_key)
    if conflict is not None:
        return [failed("conflicting_group_field", f"disagrees with group_key on {conflict!r}.", conflict)]
    key = []
    missing = []
    for name in groups.group_by:
        required = name in DEFAULT_PREPARED_MVPA_DISTANCE_SUMMARY_GROUP_BY
        if name in row and name != "group_key" and (row[name] is not None or not required):
            key.append(row[name])
        elif name in group_key and name not in _PREPARED_DISTANCE_TOP_LEVEL_FIELDS:
            key.append(group_key[name])
        else:
            missing.append(failed("missing_group_field", f"is missing requested group field {name!r}.", name))
    if missing:
        return missing

    for name in _MIXED_METADATA_FIELDS:
        if name in row and (not isinstance(row[name], str) or not row[name].strip()):
            return [failed("invalid_metadata", f"requires a nonblank {name!r}.", name)]
    try:
        groups.add(tuple(key), distance)
    except ValueError as exc:
        return [failed("invalid_group_field", f"has an invalid group label. {exc}")]
    for name, values in metadata.items():
        if name in row:
            values.add(row[name])
    return []


def _provenance_rows(
    *,
    input_row_count: int,
    valid_distance_row_count: int,
    invalid_distance_row_count: int,
    summary_row_count: int,
    qc_row_count: int,
    group_by: Sequence[str],
    grouping_policy: str,
) -> tuple[PreparedMvpaDistanceSummaryProvenanceRow, ...]:
    return (
        PreparedMvpaDistanceSummaryProvenanceRow("source", "research_platform.analysis.mvpa.prepared_summary"),
        PreparedMvpaDistanceSummaryProvenanceRow("phase", "3D.1"),
        PreparedMvpaDistanceSummaryProvenanceRow("input_row_count", input_row_count),
        PreparedMvpaDistanceSummaryProvenanceRow("valid_distance_row_count", valid_distance_row_count),
        PreparedMvpaDistanceSummaryProvenanceRow("invalid_distance_row_count", invalid_distance_row_count),
        PreparedMvpaDistanceSummaryProvenanceRow("summary_row_count", summary_row_count),
        PreparedMvpaDistanceSummaryProvenanceRow("qc_row_count", qc_row_count),
        PreparedMvpaDistanceSummaryProvenanceRow("group_by", tuple(group_by)),
        PreparedMvpaDistanceSummaryProvenanceRow("grouping_policy", grouping_policy),
        PreparedMvpaDistanceSummaryProvenanceRow("sensitivity_policy", "not_run"),
        PreparedMvpaDistanceSummaryProvenanceRow("output_written", False),
    )


def _qc_mapping(value: Any) -> dict[str, Any]:
    """Keep failed labels inspectable even if they cannot be serialized as numbers."""
    result = {}
    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str):
                try:
                    result[key] = _json_safe(item)
                except ValueError:
                    result[key] = str(item)
    return result


def _messages_from_qc(
    qc_rows: Sequence[PreparedMvpaDistanceSummaryQcRow],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    warnings: list[str] = []
    errors: list[str] = []
    for qc_row in qc_rows:
        if qc_row.status == "failed":
            errors.append(qc_row.message)
        elif qc_row.status in ("warning", "excluded"):
            warnings.append(qc_row.message)
    return _unique(warnings), _unique(errors)


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _non_empty_label(value: object, *, field_name: str) -> str:
    label = str(value).strip()
    if not label:
        raise ValueError(f"{field_name} must be a non-empty value.")
    return label


def _optional_label(value: object) -> str | None:
    if value is None:
        return None
    label = str(value).strip()
    return label or None


def _json_safe_dataclass(instance: object) -> dict[str, Any]:
    if not is_dataclass(instance):
        raise TypeError("_json_safe_dataclass requires a dataclass instance.")
    return {field_.name: _json_safe(getattr(instance, field_.name)) for field_ in fields(instance)}


def _json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return _json_safe_dataclass(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON-safe prepared MVPA distance summaries cannot contain non-finite floats.")
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


__all__ = [
    "DEFAULT_PREPARED_MVPA_DISTANCE_SUMMARY_GROUP_BY",
    "PreparedMvpaDistanceSummaryProvenanceRow",
    "PreparedMvpaDistanceSummaryQcRow",
    "PreparedMvpaDistanceSummaryResult",
    "prepared_mvpa_distance_summary_rows",
    "summarize_prepared_mvpa_distances",
]
