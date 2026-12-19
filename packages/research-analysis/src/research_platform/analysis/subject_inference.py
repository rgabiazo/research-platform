"""Generic subject-level inference summaries for rectangular table rows."""

from __future__ import annotations

from bisect import bisect_left
from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from decimal import Context, Decimal, InvalidOperation, localcontext
from fractions import Fraction
import json
import math
from numbers import Integral, Real
import random
from statistics import NormalDist
from typing import Any

from ._family_membership import planned_group_keys
from ._numeric import INFERENCE_INPUT_POLICY, benjamini_hochberg, inference_ratio, integer_weights, ratio_text
from ._signflip import sign_flip_weights
from ._student import student_critical

DEFAULT_CONFIDENCE_LEVEL = 0.95
DEFAULT_EXACT_SIGN_FLIP_MAX_N = 20
DEFAULT_MONTE_CARLO_SIGN_FLIP_ITERATIONS = 10000
DEFAULT_BOOTSTRAP_ITERATIONS = 2000

_ALTERNATIVES = frozenset({"two_sided", "greater", "less"})
_STUDENT_METHOD = "student_t_two_sided"
_CI_ASSUMPTIONS = {
    _STUDENT_METHOD: "Independent participant means drawn from a normal population with unknown variance.",
    "normal_approximation": "Independent participant means with an approximately normal sample mean.",
    "bootstrap": "Independent participant means representative of the sampling population.",
}
_DUPLICATE_SUBJECT_POLICIES = frozenset({"fail", "mean"})


@dataclass(frozen=True)
class SubjectInferenceResultRow:
    """One JSON-safe generic subject-level inference summary row."""

    group_label: str | None = None
    effect_label: str | None = None
    measure: str | None = None
    group_key: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    n: int = 0
    mean: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    ci_method: str | None = None
    confidence_level: float | None = None
    sd: float | None = None
    se: float | None = None
    median: float | None = None
    null_value: float | None = None
    t: float | None = None
    df: int | None = None
    p_method: str | None = None
    p_method_detail: str | None = None
    p_value: float | None = None
    p_alternative: str | None = None
    q_method: str | None = None
    q_value: float | None = None
    effect_size: float | None = None
    effect_size_type: str | None = None
    percent_positive: float | None = None
    loo_min: float | None = None
    loo_max: float | None = None
    status: str = "ok"
    warnings: Sequence[str] = ()
    signflip_method: str | None = None
    signflip_seed: int | None = None
    signflip_draws: int | None = None
    signflip_exceedances: int | None = None
    null_value_ratio: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "group_label", _optional_label(self.group_label))
        object.__setattr__(self, "effect_label", _optional_label(self.effect_label))
        object.__setattr__(self, "measure", _optional_label(self.measure))
        object.__setattr__(self, "group_key", _json_safe_mapping(self.group_key))
        object.__setattr__(self, "metadata", _json_safe_mapping(self.metadata))
        object.__setattr__(self, "status", _non_empty_label(self.status, field_name="status"))
        object.__setattr__(self, "warnings", tuple(str(warning) for warning in self.warnings if str(warning)))

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)

    def to_tsv_row(self) -> dict[str, str]:
        return _tsv_safe_dataclass(self)


@dataclass(frozen=True)
class SubjectInferenceMultiplicityRow:
    """One JSON-safe multiple-comparison correction row."""

    family_id: str
    family_key: Mapping[str, Any] = field(default_factory=dict)
    group_label: str | None = None
    effect_label: str | None = None
    measure: str | None = None
    group_key: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    p_method: str | None = None
    p_value: float | None = None
    q_method: str = "benjamini_hochberg"
    q_value: float | None = None
    rank: int | None = None
    family_size: int | None = None
    status: str = "ok"
    warnings: Sequence[str] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "family_id", _non_empty_label(self.family_id, field_name="family_id"))
        object.__setattr__(self, "family_key", _json_safe_mapping(self.family_key))
        object.__setattr__(self, "group_label", _optional_label(self.group_label))
        object.__setattr__(self, "effect_label", _optional_label(self.effect_label))
        object.__setattr__(self, "measure", _optional_label(self.measure))
        object.__setattr__(self, "group_key", _json_safe_mapping(self.group_key))
        object.__setattr__(self, "metadata", _json_safe_mapping(self.metadata))
        object.__setattr__(self, "q_method", _non_empty_label(self.q_method, field_name="q_method"))
        object.__setattr__(self, "status", _non_empty_label(self.status, field_name="status"))
        object.__setattr__(self, "warnings", tuple(str(warning) for warning in self.warnings if str(warning)))

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)

    def to_tsv_row(self) -> dict[str, str]:
        return _tsv_safe_dataclass(self)


@dataclass(frozen=True)
class SubjectInferenceLosoRow:
    """One JSON-safe leave-one-subject-out sensitivity row."""

    left_out_subject: str
    group_label: str | None = None
    effect_label: str | None = None
    measure: str | None = None
    group_key: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    n: int = 0
    mean: float | None = None
    sd: float | None = None
    se: float | None = None
    median: float | None = None
    null_value: float | None = None
    status: str = "ok"
    warnings: Sequence[str] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "left_out_subject", _non_empty_label(self.left_out_subject, field_name="left_out_subject"))
        object.__setattr__(self, "group_label", _optional_label(self.group_label))
        object.__setattr__(self, "effect_label", _optional_label(self.effect_label))
        object.__setattr__(self, "measure", _optional_label(self.measure))
        object.__setattr__(self, "group_key", _json_safe_mapping(self.group_key))
        object.__setattr__(self, "metadata", _json_safe_mapping(self.metadata))
        object.__setattr__(self, "status", _non_empty_label(self.status, field_name="status"))
        object.__setattr__(self, "warnings", tuple(str(warning) for warning in self.warnings if str(warning)))

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)

    def to_tsv_row(self) -> dict[str, str]:
        return _tsv_safe_dataclass(self)


@dataclass(frozen=True)
class SubjectInferenceMissingnessRow:
    """One JSON-safe expected-subject missingness row."""

    subject_id: str
    group_label: str | None = None
    effect_label: str | None = None
    measure: str | None = None
    group_key: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    status: str = "missing"
    warnings: Sequence[str] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "subject_id", _non_empty_label(self.subject_id, field_name="subject_id"))
        object.__setattr__(self, "group_label", _optional_label(self.group_label))
        object.__setattr__(self, "effect_label", _optional_label(self.effect_label))
        object.__setattr__(self, "measure", _optional_label(self.measure))
        object.__setattr__(self, "group_key", _json_safe_mapping(self.group_key))
        object.__setattr__(self, "metadata", _json_safe_mapping(self.metadata))
        object.__setattr__(self, "status", _non_empty_label(self.status, field_name="status"))
        object.__setattr__(self, "warnings", tuple(str(warning) for warning in self.warnings if str(warning)))

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)

    def to_tsv_row(self) -> dict[str, str]:
        return _tsv_safe_dataclass(self)


@dataclass(frozen=True)
class SubjectInferenceQcRow:
    """One JSON-safe subject-level inference QC row."""

    level: str
    status: str
    code: str
    message: str
    source: str = "subject_inference"
    source_row_index: int | None = None
    subject_id: str | None = None
    field_name: str | None = None
    group_label: str | None = None
    effect_label: str | None = None
    measure: str | None = None
    group_key: Mapping[str, Any] = field(default_factory=dict)
    context: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "level", _non_empty_label(self.level, field_name="level"))
        object.__setattr__(self, "status", _non_empty_label(self.status, field_name="status"))
        object.__setattr__(self, "code", _non_empty_label(self.code, field_name="code"))
        object.__setattr__(self, "message", _non_empty_label(self.message, field_name="message"))
        object.__setattr__(self, "source", _non_empty_label(self.source, field_name="source"))
        object.__setattr__(self, "subject_id", _optional_label(self.subject_id))
        object.__setattr__(self, "field_name", _optional_label(self.field_name))
        object.__setattr__(self, "group_label", _optional_label(self.group_label))
        object.__setattr__(self, "effect_label", _optional_label(self.effect_label))
        object.__setattr__(self, "measure", _optional_label(self.measure))
        object.__setattr__(self, "group_key", _json_safe_mapping(self.group_key))
        object.__setattr__(self, "context", _json_safe_mapping(self.context))

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)

    def to_tsv_row(self) -> dict[str, str]:
        return _tsv_safe_dataclass(self)


@dataclass(frozen=True)
class SubjectInferenceProvenanceRow:
    """One JSON-safe subject-level inference provenance key/value row."""

    key: str
    value: Any
    source: str = "subject_inference"

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", _required_column_name(self.key, field_name="key"))
        object.__setattr__(self, "value", _json_safe(self.value))
        object.__setattr__(self, "source", _required_column_name(self.source, field_name="source"))

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)

    def to_tsv_row(self) -> dict[str, str]:
        return _tsv_safe_dataclass(self)


@dataclass(frozen=True)
class SubjectInferenceSummaryResult:
    """JSON-safe in-memory result for generic subject-level inference."""

    summary_rows: Sequence[SubjectInferenceResultRow]
    multiplicity_rows: Sequence[SubjectInferenceMultiplicityRow]
    loso_rows: Sequence[SubjectInferenceLosoRow]
    missingness_rows: Sequence[SubjectInferenceMissingnessRow]
    qc_rows: Sequence[SubjectInferenceQcRow]
    provenance_rows: Sequence[SubjectInferenceProvenanceRow]
    warnings: Sequence[str]
    errors: Sequence[str]
    executed: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "summary_rows", tuple(self.summary_rows))
        object.__setattr__(self, "multiplicity_rows", tuple(self.multiplicity_rows))
        object.__setattr__(self, "loso_rows", tuple(self.loso_rows))
        object.__setattr__(self, "missingness_rows", tuple(self.missingness_rows))
        object.__setattr__(self, "qc_rows", tuple(self.qc_rows))
        object.__setattr__(self, "provenance_rows", tuple(self.provenance_rows))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "errors", tuple(self.errors))

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class _InputRow:
    subject_id: str
    value: Fraction
    null_value: Fraction


@dataclass
class _GroupBucket:
    group_key: dict[str, Any]
    source_rows: list[Mapping[str, Any]] = field(default_factory=list)
    rows: list[_InputRow] = field(default_factory=list)


def summarize_subject_level_inference(
    rows: Iterable[Mapping[str, Any]],
    *,
    subject_column: str,
    value_column: str,
    group_columns: Sequence[str] = (),
    metadata_columns: Sequence[str] = (),
    group_label_column: str | None = None,
    effect_label_column: str | None = None,
    measure_column: str | None = None,
    measure: str | None = None,
    null_value: float | Decimal | Fraction | str = 0.0,
    null_value_column: str | None = None,
    expected_subjects: Iterable[Any] | None = None,
    missing_unit_policy: str = "report",
    planned_groups: Iterable[Mapping[str, Any]] | None = None,
    duplicate_subject_policy: str = "fail",
    min_n: int = 2,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    ci_method: str = _STUDENT_METHOD,
    bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    alternative: str = "two_sided",
    exact_max_n: int = DEFAULT_EXACT_SIGN_FLIP_MAX_N,
    sign_flip_iterations: int = DEFAULT_MONTE_CARLO_SIGN_FLIP_ITERATIONS,
    seed: int = 0,
    fdr_family_columns: Sequence[str] | None = None,
    provenance_rows: Iterable[Mapping[str, Any] | SubjectInferenceProvenanceRow] | None = None,
) -> SubjectInferenceSummaryResult:
    """Summarize one subject-level value per group against a finite null value.

    The implementation is intentionally generic: grouping, labels, metadata,
    measures, and multiplicity families are caller-configured table columns.

    Float observations and nulls use their shortest binary64 round-trip decimal
    strings before averaging. Pass Decimal, decimal text or Fraction to retain
    explicit precision, including Fraction.from_float for an exact binary float.
    A float already rounded by upstream arithmetic carries only its current value.
    """

    resolved_subject_column = _required_column_name(subject_column, field_name="subject_column")
    resolved_value_column = _required_column_name(value_column, field_name="value_column")
    if resolved_subject_column == resolved_value_column:
        raise ValueError("Use distinct fields for subject_column and value_column.")
    resolved_group_columns = _resolved_columns(group_columns, field_name="group_columns")
    resolved_metadata_columns = _resolved_columns(metadata_columns, field_name="metadata_columns")
    resolved_group_label_column = _optional_column_name(group_label_column, field_name="group_label_column")
    resolved_effect_label_column = _optional_column_name(effect_label_column, field_name="effect_label_column")
    resolved_measure_column = _optional_column_name(measure_column, field_name="measure_column")
    resolved_null_value_column = _optional_column_name(null_value_column, field_name="null_value_column")
    resolved_fdr_family_columns = (
        None if fdr_family_columns is None else _resolved_columns(fdr_family_columns, field_name="fdr_family_columns")
    )
    resolved_measure = resolved_value_column if measure is None else _required_column_name(measure, field_name="measure")
    group_defaults = (*resolved_group_columns, None, None)
    label_columns = {
        "group_label": resolved_group_label_column or group_defaults[0],
        "effect_label": resolved_effect_label_column or group_defaults[1],
        "measure": resolved_measure_column,
    }
    named_fields = {*resolved_group_columns, *resolved_metadata_columns}
    for column in resolved_fdr_family_columns or ():
        if column == "p_value" or (column not in named_fields and column not in label_columns):
            raise ValueError(f"fdr_family_columns requires group, label or metadata fields. Check {column!r}.")
        if column in named_fields and column in label_columns and label_columns[column] != column:
            raise ValueError(f"Ambiguous family field {column!r}. Use the same source for the label or rename the field.")

    identity_fields = {resolved_subject_column, *resolved_group_columns}
    identity_fields.update(column for column in label_columns.values() if column is not None)
    identity_fields.update(named_fields.intersection(resolved_fdr_family_columns or ()))
    required_fields = {*identity_fields, *resolved_metadata_columns, resolved_value_column}
    if resolved_null_value_column is not None:
        required_fields.add(resolved_null_value_column)
    identity_kinds: dict[str, str] = {}
    if type(missing_unit_policy) is not str or missing_unit_policy not in ("report", "strict"):
        raise ValueError("missing_unit_policy must be 'report' or 'strict'.")
    strict = missing_unit_policy == "strict"
    if strict and (
        not isinstance(expected_subjects, Iterable) or isinstance(expected_subjects, (Mapping, bytes, bytearray, str))
    ):
        raise ValueError("Strict missing_unit_policy requires a nonempty expected_subjects roster.")
    resolved_expected_subjects = _expected_subject_labels(
        expected_subjects, resolved_subject_column, identity_kinds, strict=strict,
    )
    if strict and not resolved_expected_subjects:
        raise ValueError("Strict missing_unit_policy requires a nonempty expected_subjects roster.")

    plan = None
    if planned_groups is not None:
        if resolved_fdr_family_columns is None or not set(resolved_fdr_family_columns) <= set(resolved_group_columns):
            raise ValueError("planned_groups requires fdr_family_columns drawn from group_columns.")

        def token(column: str, value: Any) -> str | None:
            label = _identifier(value, column, identity_kinds)
            return None if label is None else _stable_token(label)

        plan = planned_group_keys(planned_groups, resolved_group_columns, token)

    if not isinstance(duplicate_subject_policy, str) or duplicate_subject_policy not in _DUPLICATE_SUBJECT_POLICIES:
        raise ValueError("duplicate_subject_policy must be 'fail' or 'mean'.")
    if not isinstance(ci_method, str) or ci_method not in _CI_ASSUMPTIONS:
        raise ValueError("ci_method must be 'student_t_two_sided', 'normal_approximation', or 'bootstrap'.")
    if not isinstance(alternative, str) or alternative not in _ALTERNATIVES:
        raise ValueError("alternative must be 'two_sided', 'greater', or 'less'.")
    if type(min_n) is not int or min_n < 2:
        raise ValueError("min_n must be an integer of at least 2.")
    if type(confidence_level) not in (float, int) or not 0 < confidence_level < 1 or 1 - confidence_level == 1:
        raise ValueError("confidence_level must be a representable number strictly between 0 and 1.")
    if type(bootstrap_iterations) is not int or bootstrap_iterations < 2:
        raise ValueError("bootstrap_iterations must be an integer of at least 2.")
    if type(exact_max_n) is not int or not 0 <= exact_max_n <= 28:
        raise ValueError("exact_max_n must be an integer from 0 to 28.")
    if type(sign_flip_iterations) is not int or sign_flip_iterations < 1:
        raise ValueError("sign_flip_iterations must be a positive integer.")
    if type(seed) is not int:
        raise ValueError("seed must be an integer.")

    try:
        default_null_value = inference_ratio(null_value)
    except ValueError as exc:
        raise ValueError(f"Invalid null_value. {exc}") from exc
    if isinstance(rows, (str, bytes)) or isinstance(rows, Mapping):
        raise ValueError("rows must be an iterable of mapping rows, not a single row or string.")

    qc_rows: list[SubjectInferenceQcRow] = []
    buckets: OrderedDict[tuple[str, ...], _GroupBucket] = OrderedDict()
    input_row_count = 0
    valid_row_count = 0
    unassigned = False

    for source_row_index, row in enumerate(rows):
        input_row_count += 1
        if isinstance(row, Mapping):
            row = {key: row[key] for key in required_fields if key in row}
            for column in identity_fields:
                if column in row:
                    row[column] = _identifier(row[column], column, identity_kinds)
        input_row, row_group_key, row_qc_rows = _validated_input_row(
            row,
            source_row_index=source_row_index,
            subject_column=resolved_subject_column,
            value_column=resolved_value_column,
            group_columns=resolved_group_columns,
            null_value=default_null_value,
            null_value_column=resolved_null_value_column,
        )
        qc_rows.extend(row_qc_rows)
        if row_group_key is None:
            unassigned = True
            continue
        group_token = _group_token(row_group_key, resolved_group_columns)
        if group_token not in buckets:
            buckets[group_token] = _GroupBucket(group_key=row_group_key)
        buckets[group_token].source_rows.append(row if isinstance(row, Mapping) else {})
        if input_row is not None:
            valid_row_count += 1
            buckets[group_token].rows.append(input_row)

    summary_rows: list[SubjectInferenceResultRow] = []
    loso_rows: list[SubjectInferenceLosoRow] = []
    missingness_rows: list[SubjectInferenceMissingnessRow] = []

    for key, bucket in sorted(buckets.items()):
        group_qc_rows, group_summary_rows, group_loso_rows, group_missingness_rows = _summarize_group(
            bucket,
            subject_column=resolved_subject_column,
            metadata_columns=resolved_metadata_columns,
            group_label_column=label_columns["group_label"],
            effect_label_column=label_columns["effect_label"],
            measure_column=resolved_measure_column,
            default_measure=resolved_measure,
            expected_subjects=resolved_expected_subjects,
            strict=strict, unplanned=plan is not None and key not in plan,
            duplicate_subject_policy=duplicate_subject_policy,
            min_n=min_n,
            confidence_level=confidence_level,
            ci_method=ci_method,
            bootstrap_iterations=bootstrap_iterations,
            alternative=alternative,
            exact_max_n=exact_max_n,
            sign_flip_iterations=sign_flip_iterations,
            seed=seed,
        )
        qc_rows.extend(group_qc_rows)
        summary_rows.extend(group_summary_rows)
        loso_rows.extend(group_loso_rows)
        missingness_rows.extend(group_missingness_rows)

    if input_row_count == 0:
        qc_rows.append(
            _qc_row(
                level="input",
                status="failed" if strict else "warning",
                code="empty_input",
                message="Subject-level inference input contains no rows.",
            )
        )

    missing_groups = [] if plan is None else [
        dict(zip(resolved_group_columns, map(json.loads, key), strict=True))
        for key in sorted(plan - buckets.keys())
    ]
    summary_rows, multiplicity_rows = _apply_bh_fdr(
        summary_rows, family_columns=resolved_fdr_family_columns, unassigned=unassigned, qc_rows=qc_rows,
        missing_groups=missing_groups,
    )
    warnings, errors = _messages_from_qc(qc_rows)
    result_provenance_rows = _provenance_rows(
        input_row_count=input_row_count,
        valid_row_count=valid_row_count,
        invalid_row_count=input_row_count - valid_row_count,
        summary_row_count=len(summary_rows),
        multiplicity_row_count=len(multiplicity_rows),
        loso_row_count=len(loso_rows),
        missingness_row_count=len(missingness_rows),
        qc_row_count=len(qc_rows),
        subject_column=resolved_subject_column,
        value_column=resolved_value_column,
        group_columns=resolved_group_columns,
        metadata_columns=resolved_metadata_columns,
        null_value=default_null_value,
        null_value_column=resolved_null_value_column,
        expected_subject_count=len(resolved_expected_subjects) if resolved_expected_subjects is not None else None,
        duplicate_subject_policy=duplicate_subject_policy,
        min_n=min_n,
        confidence_level=confidence_level,
        ci_method=ci_method,
        bootstrap_iterations=bootstrap_iterations,
        alternative=alternative,
        exact_max_n=exact_max_n,
        sign_flip_iterations=sign_flip_iterations,
        seed=seed,
        fdr_family_columns=resolved_fdr_family_columns,
    )
    result_provenance_rows.extend([
        SubjectInferenceProvenanceRow("group_label_column", resolved_group_label_column),
        SubjectInferenceProvenanceRow("effect_label_column", resolved_effect_label_column),
        SubjectInferenceProvenanceRow("measure_column", resolved_measure_column),
        SubjectInferenceProvenanceRow("measure", resolved_measure if resolved_measure_column is None else None),
    ])
    if strict or plan is not None:
        result_provenance_rows.append(SubjectInferenceProvenanceRow("missing_unit_policy", missing_unit_policy))
    if plan is not None:
        result_provenance_rows.append(SubjectInferenceProvenanceRow("planned_group_count", len(plan)))
    keys = {row.key for row in result_provenance_rows} | {
        "missing_unit_policy", "planned_group_count", "planned_groups", "expected_subjects",
    }
    for extra in _coerced_provenance_rows(provenance_rows):
        if extra.key in keys:
            raise ValueError(f"Duplicate provenance key {extra.key!r}.")
        keys.add(extra.key)
        result_provenance_rows.append(extra)

    return SubjectInferenceSummaryResult(
        summary_rows=tuple(summary_rows),
        multiplicity_rows=tuple(multiplicity_rows),
        loso_rows=tuple(loso_rows),
        missingness_rows=tuple(missingness_rows),
        qc_rows=tuple(qc_rows),
        provenance_rows=tuple(result_provenance_rows),
        warnings=warnings,
        errors=errors,
        executed=True,
    )


def _validated_input_row(
    row: Any,
    *,
    source_row_index: int,
    subject_column: str,
    value_column: str,
    group_columns: Sequence[str],
    null_value: Fraction,
    null_value_column: str | None,
) -> tuple[_InputRow | None, dict[str, Any] | None, tuple[SubjectInferenceQcRow, ...]]:
    if not isinstance(row, Mapping):
        return None, None if group_columns else {}, (
            _qc_row(
                level="row",
                status="failed",
                code="unsupported_row_shape",
                message=f"Subject-level inference row {source_row_index} must be a mapping.",
                source_row_index=source_row_index,
            ),
        )

    row_qc_rows: list[SubjectInferenceQcRow] = []
    group_key: dict[str, Any] = {}
    for column in group_columns:
        if column not in row:
            row_qc_rows.append(
                _qc_row(
                    level="row",
                    status="failed",
                    code="missing_group_field",
                    message=f"Subject-level inference row {source_row_index} is missing requested group field {column!r}.",
                    source_row_index=source_row_index,
                    field_name=column,
                )
            )
            continue
        if row[column] is not None:
            group_key[column] = row[column]
        else:
            row_qc_rows.append(
                _qc_row(
                    level="row",
                    status="failed",
                    code="invalid_group_field",
                    message=f"Subject-level inference row {source_row_index} has an invalid group field {column!r}.",
                    source_row_index=source_row_index,
                    field_name=column,
                )
            )

    subject_id = _optional_label(row.get(subject_column))
    if subject_id is None:
        row_qc_rows.append(
            _qc_row(
                level="row",
                status="failed",
                code="missing_subject",
                message=f"Subject-level inference row {source_row_index} needs a valid subject in {subject_column!r}.",
                source_row_index=source_row_index,
                field_name=subject_column,
                group_key=group_key,
            )
        )

    if value_column not in row:
        value = None
        row_qc_rows.append(
            _qc_row(
                level="row",
                status="failed",
                code="missing_value",
                message=f"Subject-level inference row {source_row_index} is missing value field {value_column!r}.",
                source_row_index=source_row_index,
                subject_id=subject_id,
                field_name=value_column,
                group_key=group_key,
            )
        )
    else:
        try:
            value = inference_ratio(row[value_column])
        except ValueError:
            value = None
            row_qc_rows.append(
                _qc_row(
                    level="row",
                    status="failed",
                    code="invalid_value",
                    message=(
                        f"Subject-level inference row {source_row_index} has a non-numeric, bool, "
                        f"or non-finite value in {value_column!r}."
                    ),
                    source_row_index=source_row_index,
                    subject_id=subject_id,
                    field_name=value_column,
                    group_key=group_key,
                )
            )

    row_null_value = null_value
    if null_value_column is not None:
        if null_value_column not in row:
            row_qc_rows.append(
                _qc_row(
                    level="row",
                    status="failed",
                    code="missing_null_value",
                    message=f"Subject-level inference row {source_row_index} is missing null field {null_value_column!r}.",
                    source_row_index=source_row_index,
                    subject_id=subject_id,
                    field_name=null_value_column,
                    group_key=group_key,
                )
            )
        else:
            try:
                row_null_value = inference_ratio(row[null_value_column])
            except ValueError:
                row_qc_rows.append(
                    _qc_row(
                        level="row",
                        status="failed",
                        code="invalid_null_value",
                        message=(
                            f"Subject-level inference row {source_row_index} has a non-numeric, bool, "
                            f"or non-finite null value in {null_value_column!r}."
                        ),
                        source_row_index=source_row_index,
                        subject_id=subject_id,
                        field_name=null_value_column,
                        group_key=group_key,
                    )
                )

    if row_qc_rows:
        return None, group_key if len(group_key) == len(group_columns) else None, tuple(row_qc_rows)
    assert subject_id is not None
    assert value is not None
    return (
        _InputRow(
            subject_id=subject_id,
            value=value,
            null_value=row_null_value,
        ),
        group_key,
        (),
    )


def _summarize_group(
    bucket: _GroupBucket,
    *,
    subject_column: str,
    metadata_columns: Sequence[str],
    group_label_column: str | None,
    effect_label_column: str | None,
    measure_column: str | None,
    default_measure: str | None,
    expected_subjects: tuple[str, ...] | None,
    strict: bool,
    unplanned: bool,
    duplicate_subject_policy: str,
    min_n: int,
    confidence_level: float,
    ci_method: str,
    bootstrap_iterations: int,
    alternative: str,
    exact_max_n: int,
    sign_flip_iterations: int,
    seed: int,
) -> tuple[
    tuple[SubjectInferenceQcRow, ...],
    tuple[SubjectInferenceResultRow, ...],
    tuple[SubjectInferenceLosoRow, ...],
    tuple[SubjectInferenceMissingnessRow, ...],
]:
    qc_rows: list[SubjectInferenceQcRow] = []
    metadata, metadata_qc_rows = _constant_metadata(bucket, metadata_columns=metadata_columns)
    qc_rows.extend(metadata_qc_rows)
    group_label = _label_from_column(bucket, group_label_column)
    effect_label = _label_from_column(bucket, effect_label_column)
    measure = _label_from_column(bucket, measure_column, default_measure)
    identity = dict(group_label=group_label, effect_label=effect_label, measure=measure, group_key=bucket.group_key)
    missingness_rows = _missingness_rows(
        bucket, expected_subjects=expected_subjects, subject_column=subject_column,
        group_label=group_label, effect_label=effect_label, measure=measure, metadata=metadata,
    )
    if len(bucket.source_rows) != len(bucket.rows):
        qc_rows.append(_qc_row(
            level="group", status="failed", code="invalid_observation", **identity,
            message="A group contains invalid observations. Resolve the row errors before inference.",
            context={"assigned_rows": len(bucket.source_rows), "valid_rows": len(bucket.rows)},
        ))
    for column, label in ((group_label_column, group_label), (effect_label_column, effect_label), (measure_column, measure)):
        if column is not None and label is None:
            qc_rows.append(_qc_row(
                level="group", status="failed", code="invalid_label", field_name=column, **identity,
                message=f"Supply one nonempty, constant label in {column!r} within each group.",
            ))

    null_values = sorted({row.null_value for row in bucket.rows})
    group_null_value = null_values[0] if len(null_values) == 1 else None
    if len(null_values) > 1:
        qc_rows.append(_qc_row(
            level="group", status="failed", code="nonconstant_null_value", **identity,
            message="Subject-level inference null value column must be finite and constant within each group.",
            context={"null_values": [float(value) for value in null_values],
                     "null_value_ratios": [ratio_text(value) for value in null_values]},
        ))

    rows_by_subject: dict[str, list[Fraction]] = defaultdict(list)
    for row in bucket.rows:
        rows_by_subject[row.subject_id].append(row.value)
    if unplanned:
        qc_rows.append(_qc_row(
            level="group", status="failed", code="unplanned_group", **identity,
            message="The observed group is outside planned_groups.",
        ))
    if strict and rows_by_subject.keys() != set(expected_subjects or ()):
        qc_rows.append(_qc_row(
            level="group", status="failed", code="participant_roster_mismatch", **identity,
            message="The group's usable participants differ from expected_subjects.",
        ))
    n = len(rows_by_subject)
    if n < min_n:
        qc_rows.append(_qc_row(
            level="group", status="failed", code="minimum_n_not_met", **identity,
            message=f"Subject-level inference group has N={n}, below the configured minimum N={min_n}.",
            context={"n": n, "min_n": min_n},
        ))

    for subject_id, values in sorted(rows_by_subject.items()):
        if len(values) > 1:
            aggregate = duplicate_subject_policy == "mean"
            qc_rows.append(_qc_row(
                level="group", status="warning" if aggregate else "failed",
                code="duplicate_subject_aggregated" if aggregate else "duplicate_subject",
                message=(f"Subject {subject_id!r} duplicate rows were aggregated by mean." if aggregate
                         else f"Subject {subject_id!r} has duplicate rows within a group."),
                subject_id=subject_id, field_name=subject_column, context={"row_count": len(values)}, **identity,
            ))

    group_warning_codes = [row.code for row in qc_rows if row.level == "group"]
    if any(row.status == "failed" for row in qc_rows):
        failed = SubjectInferenceResultRow(
            **identity, metadata=metadata, n=n,
            null_value=float(group_null_value) if group_null_value is not None else None,
            null_value_ratio=ratio_text(group_null_value) if group_null_value is not None else None,
            status="failed", warnings=_unique(group_warning_codes),
        )
        return tuple(qc_rows), (failed,), (), missingness_rows

    assert group_null_value is not None
    summary_row, loso_rows, stats_warning_codes = _valid_summary_rows(
        bucket,
        rows_by_subject=rows_by_subject,
        null_value=group_null_value,
        group_label=group_label,
        effect_label=effect_label,
        measure=measure,
        metadata=metadata,
        confidence_level=confidence_level,
        ci_method=ci_method,
        bootstrap_iterations=bootstrap_iterations,
        alternative=alternative,
        exact_max_n=exact_max_n,
        sign_flip_iterations=sign_flip_iterations,
        seed=seed,
    )
    for code in stats_warning_codes:
        message = {
            "zero_variance": "Constant subject values cannot support an interval or standardized effect.",
            "collapsed_bootstrap_interval": "Bootstrap bounds coincide. Check the sample and number of draws.",
        }.get(code, "Some statistics are out of range. Check the scale and confidence level.")
        qc_rows.append(_qc_row(
            level="group", status="warning", code=code, message=message, **identity,
        ))
    group_warning_codes.extend(stats_warning_codes)
    if group_warning_codes:
        summary_row = replace(summary_row, status="warning", warnings=_unique(group_warning_codes))

    return tuple(qc_rows), (summary_row,), tuple(loso_rows), missingness_rows


def _subject_weights(
    observations: Sequence[list[Fraction]], null_value: Fraction,
) -> tuple[list[int], int, int]:
    """Represent participant means and the null on a shared integer scale."""
    values = [x for repeats in observations for x in repeats]
    values.append(null_value)
    weights, denominator = integer_weights(values)
    null_weight = weights.pop()
    if len(weights) == len(observations):
        return weights, denominator, null_weight

    # Avoid rounding a participant's average before testing or resampling it.
    scale = math.lcm(*{len(repeats) for repeats in observations})
    means = []
    start = 0
    for repeats in observations:
        end = start + len(repeats)
        means.append(sum(weights[start:end]) * (scale // len(repeats)))
        start = end
    return means, denominator * scale, null_weight * scale


def _valid_summary_rows(
    bucket: _GroupBucket,
    *,
    rows_by_subject: Mapping[str, list[Fraction]],
    null_value: Fraction,
    group_label: str | None,
    effect_label: str | None,
    measure: str | None,
    metadata: Mapping[str, Any],
    confidence_level: float,
    ci_method: str,
    bootstrap_iterations: int,
    alternative: str,
    exact_max_n: int,
    sign_flip_iterations: int,
    seed: int,
) -> tuple[SubjectInferenceResultRow, tuple[SubjectInferenceLosoRow, ...], tuple[str, ...]]:
    subjects = sorted(rows_by_subject)
    n = len(subjects)
    weights, denominator, null_weight = _subject_weights([rows_by_subject[s] for s in subjects], null_value)
    differences = [w - null_weight for w in weights]
    test = sign_flip_weights(
        differences, alternative=alternative, exact_max_n=exact_max_n,
        iterations=sign_flip_iterations, seed=seed,
    )
    total = sum(weights)
    squares = sum(w * w for w in weights)
    ordered = sorted(weights)
    mean_value = _ratio(total, n * denominator)
    median_value = _median(ordered, denominator)
    warning_codes: list[str] = []
    t_value = effect_size = ci_low = ci_high = None
    with localcontext(Context(prec=34)):
        sd, se = _dispersion(n, total, squares, denominator)
        sd_value, se_value = _finite_result(sd), _finite_result(se)
        if sd == 0:
            warning_codes.append("zero_variance")
        else:
            contrast = Decimal(total - n * null_weight) / (n * denominator)
            t_value = _finite_result(contrast / se)
            effect_size = _finite_result(contrast / sd)
            if ci_method == "bootstrap":
                ci_low, ci_high = _bootstrap_mean_ci(
                    weights, denominator, confidence_level=confidence_level,
                    iterations=bootstrap_iterations, seed=seed,
                )
            else:
                center = Decimal(total) / (n * denominator)
                critical = (student_critical(confidence_level, n - 1) if ci_method == _STUDENT_METHOD
                            else -NormalDist().inv_cdf((1 - confidence_level) / 2))
                margin = Decimal(critical) * se
                ci_low, ci_high = _finite_result(center - margin), _finite_result(center + margin)
                if mean_value in (ci_low, ci_high):
                    ci_low = ci_high = None
            if ci_low is None or ci_high is None:
                ci_low = ci_high = None
            if None in (t_value, effect_size, ci_low, sd_value, se_value, mean_value, median_value):
                warning_codes.append("unrepresentable_statistic")
            if ci_method == "bootstrap" and ci_low is not None and ci_low == ci_high:
                ci_low = ci_high = None
                warning_codes.append("collapsed_bootstrap_interval")

    loso_rows = _loso_rows(
        subjects, weights, denominator, ordered, total, squares,
        null_value=float(null_value),
        group_label=group_label,
        effect_label=effect_label,
        measure=measure,
        group_key=bucket.group_key,
        metadata=metadata,
    )
    loso_means = [row.mean for row in loso_rows if row.mean is not None]
    if any(row.status != "ok" for row in loso_rows):
        warning_codes.append("unrepresentable_loso_statistic")

    return (
        SubjectInferenceResultRow(
            group_label=group_label,
            effect_label=effect_label,
            measure=measure,
            group_key=bucket.group_key,
            metadata=metadata,
            n=n,
            mean=mean_value,
            ci_low=ci_low,
            ci_high=ci_high,
            ci_method=ci_method,
            confidence_level=confidence_level,
            sd=sd_value,
            se=se_value,
            median=median_value,
            null_value=float(null_value),
            null_value_ratio=ratio_text(null_value),
            t=t_value,
            df=n - 1,
            p_method="sign_flip",
            p_method_detail="exact" if n <= exact_max_n else "monte_carlo",
            p_value=test.p_value,
            signflip_method=test.method,
            signflip_draws=test.draws,
            signflip_exceedances=test.exceedances,
            signflip_seed=seed if n > exact_max_n else None,
            p_alternative=alternative,
            effect_size=effect_size,
            effect_size_type="dz" if effect_size is not None else None,
            percent_positive=100.0 * sum(difference > 0 for difference in differences) / n,
            loo_min=min(loso_means) if len(loso_means) == n else None,
            loo_max=max(loso_means) if len(loso_means) == n else None,
            status="ok",
            warnings=(),
        ),
        tuple(loso_rows),
        tuple(warning_codes),
    )


def _missingness_rows(
    bucket: _GroupBucket,
    *,
    subject_column: str,
    expected_subjects: tuple[str, ...] | None,
    group_label: str | None,
    effect_label: str | None,
    measure: str | None,
    metadata: Mapping[str, Any],
) -> tuple[SubjectInferenceMissingnessRow, ...]:
    if expected_subjects is None:
        return ()
    observed_subjects = {_optional_label(row.get(subject_column)) for row in bucket.source_rows} - {None}
    missing = [(s, "missing") for s in expected_subjects if s not in observed_subjects]
    unexpected = [(s, "unexpected") for s in sorted(observed_subjects.difference(expected_subjects))]
    return tuple(
        SubjectInferenceMissingnessRow(
            subject_id=subject_id, status=status,
            group_label=group_label,
            effect_label=effect_label,
            measure=measure,
            group_key=bucket.group_key,
            metadata=metadata,
        )
        for subject_id, status in missing + unexpected
    )


def _ratio(numerator: int, denominator: int) -> float | None:
    value = numerator / denominator
    return None if numerator and not value else value


def _finite_result(value: Decimal) -> float | None:
    result = float(value)
    return None if not math.isfinite(result) or (value and not result) else result


def _dispersion(n: int, total: int, squares: int, denominator: int) -> tuple[Decimal, Decimal]:
    # Subtract in integer arithmetic, before rounding or taking square roots.
    variance = Decimal(n * squares - total * total) / (n * (n - 1) * denominator**2)
    return variance.sqrt(), (variance / n).sqrt()


def _median(ordered: Sequence[int], denominator: int, omit: int | None = None) -> float | None:
    n = len(ordered) - (omit is not None)
    left, right = (n - 1) // 2, n // 2
    if omit is not None:
        # Tied copies are interchangeable. Skip the first matching rank.
        rank = bisect_left(ordered, omit)
        left += rank <= left
        right += rank <= right
    return _ratio(ordered[left] + ordered[right], 2 * denominator)


def _loso_rows(
    subjects: Sequence[str],
    weights: Sequence[int],
    denominator: int,
    ordered: Sequence[int],
    total: int,
    squares: int,
    *,
    null_value: float,
    group_label: str | None,
    effect_label: str | None,
    measure: str | None,
    group_key: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> tuple[SubjectInferenceLosoRow, ...]:
    rows: list[SubjectInferenceLosoRow] = []
    n = len(weights) - 1
    with localcontext(Context(prec=34)):
        for left_out, w in zip(subjects, weights, strict=True):
            mean = _ratio(total - w, n * denominator)
            median = _median(ordered, denominator, omit=w)
            sd = se = None
            if n > 1:
                spread, error = _dispersion(n, total - w, squares - w * w, denominator)
                sd, se = _finite_result(spread), _finite_result(error)
            unavailable = mean is None or median is None or (n > 1 and (sd is None or se is None))
            rows.append(SubjectInferenceLosoRow(
                left_out_subject=left_out,
                group_label=group_label,
                effect_label=effect_label,
                measure=measure,
                group_key=group_key,
                metadata=metadata,
                n=n,
                mean=mean,
                sd=sd,
                se=se,
                median=median,
                null_value=null_value,
                status="warning" if unavailable else "ok",
                warnings=("unrepresentable_statistic",) if unavailable else (),
            ))
    return tuple(rows)


def _constant_metadata(
    bucket: _GroupBucket,
    *,
    metadata_columns: Sequence[str],
) -> tuple[dict[str, Any], tuple[SubjectInferenceQcRow, ...]]:
    metadata: dict[str, Any] = {}
    qc_rows: list[SubjectInferenceQcRow] = []
    for column in metadata_columns:
        values: OrderedDict[str, Any] = OrderedDict()
        invalid_count = 0
        for row in bucket.source_rows:
            if column not in row:
                invalid_count += 1
                continue
            try:
                value = _json_safe(row[column])
            except ValueError:
                invalid_count += 1
                continue
            values[_stable_token(value)] = value
        if invalid_count:
            qc_rows.append(
                _qc_row(
                    level="metadata",
                    status="warning",
                    code="invalid_metadata",
                    message=f"Metadata column {column!r} contains missing or invalid values.",
                    field_name=column,
                    group_key=bucket.group_key,
                    context={"invalid_value_count": invalid_count},
                )
            )
        if len(values) == 1 and not invalid_count:
            metadata[column] = next(iter(values.values()))
        elif len(values) > 1:
            metadata[column] = None
            qc_rows.append(
                _qc_row(
                    level="metadata",
                    status="warning",
                    code="mixed_metadata",
                    message=f"Metadata column {column!r} is not constant within a subject-level inference group.",
                    field_name=column,
                    group_key=bucket.group_key,
                    context={"distinct_value_count": len(values)},
                )
            )
        else:
            metadata[column] = None
    return metadata, tuple(qc_rows)


def _apply_bh_fdr(
    summary_rows: Sequence[SubjectInferenceResultRow],
    *,
    family_columns: Sequence[str] | None,
    unassigned: bool,
    missing_groups: Sequence[Mapping[str, Any]],
    qc_rows: list[SubjectInferenceQcRow],
) -> tuple[list[SubjectInferenceResultRow], list[SubjectInferenceMultiplicityRow]]:
    if family_columns is None:
        return list(summary_rows), []

    families: OrderedDict[tuple[str, ...], list[tuple[int, SubjectInferenceResultRow]]] = OrderedDict()
    family_keys: dict[tuple[str, ...], dict[str, Any]] = {}
    for index, row in enumerate(summary_rows):
        family_key = {column: _row_lookup(row, column) for column in family_columns}
        for column, value in family_key.items():
            if value is None:
                unassigned = True
                qc_rows.append(_qc_row(
                    level="family", status="failed", code="invalid_family_field", group_key=row.group_key,
                    field_name=column, message=f"Family field {column!r} must be present and constant in each group.",
                ))
        family_token = tuple(_stable_token(family_key[column]) for column in family_columns)
        families.setdefault(family_token, []).append((index, row))
        family_keys[family_token] = family_key

    incomplete = set()
    for group in missing_groups:
        family_key = {column: group[column] for column in family_columns}
        incomplete.add(_group_token(family_key, family_columns))
        qc_rows.append(_qc_row(
            level="family", status="failed", code="missing_planned_group", group_key=group,
            message="A planned group is absent. Adjustments withheld for its family.",
            context={"family_key": family_key},
        ))

    if unassigned:
        qc_rows.append(_qc_row(
            level="family", status="failed", code="unassigned_family",
            message="Cannot assign every input to a group and family. All adjustments withheld.",
        ))
        return list(summary_rows), []

    adjusted_rows = list(summary_rows)
    multiplicity_rows: list[SubjectInferenceMultiplicityRow] = []
    for family_token, entries in families.items():
        if family_token in incomplete:
            continue
        if any(row.p_value is None or row.status == "failed" for _, row in entries):
            qc_rows.append(_qc_row(
                level="family", status="failed", code="incomplete_family",
                message="A family contains failed tests. Adjustments withheld for this family.",
                context={"family_key": family_keys[family_token], "family_size": len(entries)},
            ))
            continue
        sorted_entries = sorted(
            entries,
            key=lambda item: (item[1].p_value if item[1].p_value is not None else math.inf, _summary_sort_token(item[1]), item[0]),
        )
        q_values_by_index = benjamini_hochberg([row.p_value for _, row in sorted_entries if row.p_value is not None])
        family_size = len(sorted_entries)
        family_key = family_keys[family_token]
        family_id = "all" if not family_key else _stable_token(family_key)
        for rank, ((index, row), q_value) in enumerate(zip(sorted_entries, q_values_by_index, strict=True), start=1):
            adjusted_rows[index] = replace(row, q_method="benjamini_hochberg", q_value=q_value)
            multiplicity_rows.append(
                SubjectInferenceMultiplicityRow(
                    family_id=family_id,
                    family_key=family_key,
                    group_label=row.group_label,
                    effect_label=row.effect_label,
                    measure=row.measure,
                    group_key=row.group_key,
                    metadata=row.metadata,
                    p_method=row.p_method,
                    p_value=row.p_value,
                    q_method="benjamini_hochberg",
                    q_value=q_value,
                    rank=rank,
                    family_size=family_size,
                )
            )
    return adjusted_rows, multiplicity_rows


def _bootstrap_mean_ci(
    weights: Sequence[int],
    denominator: int,
    *,
    confidence_level: float,
    iterations: int,
    seed: int,
) -> tuple[float | None, float | None]:
    rng = random.Random(seed)
    n = len(weights)
    totals = sorted(sum(weights[rng.randrange(n)] for _ in range(n)) for _ in range(iterations))
    # Use the supplied level's shortest decimal so integral ranks stay exact.
    level = Fraction(str(confidence_level))
    lower = int((1 - level) * (iterations - 1) / 2)
    upper = iterations - 1 - lower
    return _ratio(totals[lower], n * denominator), _ratio(totals[upper], n * denominator)


def _provenance_rows(
    *,
    input_row_count: int,
    valid_row_count: int,
    invalid_row_count: int,
    summary_row_count: int,
    multiplicity_row_count: int,
    loso_row_count: int,
    missingness_row_count: int,
    qc_row_count: int,
    subject_column: str,
    value_column: str,
    group_columns: Sequence[str],
    metadata_columns: Sequence[str],
    null_value: Fraction,
    null_value_column: str | None,
    expected_subject_count: int | None,
    duplicate_subject_policy: str,
    min_n: int,
    confidence_level: float,
    ci_method: str,
    bootstrap_iterations: int,
    alternative: str,
    exact_max_n: int,
    sign_flip_iterations: int,
    seed: int,
    fdr_family_columns: Sequence[str] | None,
) -> list[SubjectInferenceProvenanceRow]:
    return [
        SubjectInferenceProvenanceRow("source", "research_platform.analysis.subject_inference"),
        SubjectInferenceProvenanceRow("input_row_count", input_row_count),
        SubjectInferenceProvenanceRow("valid_row_count", valid_row_count),
        SubjectInferenceProvenanceRow("invalid_row_count", invalid_row_count),
        SubjectInferenceProvenanceRow("summary_row_count", summary_row_count),
        SubjectInferenceProvenanceRow("multiplicity_row_count", multiplicity_row_count),
        SubjectInferenceProvenanceRow("loso_row_count", loso_row_count),
        SubjectInferenceProvenanceRow("missingness_row_count", missingness_row_count),
        SubjectInferenceProvenanceRow("qc_row_count", qc_row_count),
        SubjectInferenceProvenanceRow("subject_column", subject_column),
        SubjectInferenceProvenanceRow("value_column", value_column),
        SubjectInferenceProvenanceRow("group_columns", tuple(group_columns)),
        SubjectInferenceProvenanceRow("metadata_columns", tuple(metadata_columns)),
        SubjectInferenceProvenanceRow("null_value", float(null_value)),
        SubjectInferenceProvenanceRow("null_value_ratio", ratio_text(null_value)),
        SubjectInferenceProvenanceRow("null_value_column", null_value_column),
        SubjectInferenceProvenanceRow("expected_subject_count", expected_subject_count),
        SubjectInferenceProvenanceRow("duplicate_subject_policy", duplicate_subject_policy),
        SubjectInferenceProvenanceRow("min_n", min_n),
        SubjectInferenceProvenanceRow("confidence_level", confidence_level),
        SubjectInferenceProvenanceRow("ci_method", ci_method),
        SubjectInferenceProvenanceRow("ci_assumptions", _CI_ASSUMPTIONS[ci_method]),
        SubjectInferenceProvenanceRow("bootstrap_iterations", bootstrap_iterations),
        SubjectInferenceProvenanceRow("p_method", "sign_flip"),
        SubjectInferenceProvenanceRow("signflip_input_policy", INFERENCE_INPUT_POLICY),
        SubjectInferenceProvenanceRow("alternative", alternative),
        SubjectInferenceProvenanceRow("exact_max_n", exact_max_n),
        SubjectInferenceProvenanceRow("sign_flip_iterations", sign_flip_iterations),
        SubjectInferenceProvenanceRow("seed", seed),
        SubjectInferenceProvenanceRow("fdr_family_columns", None if fdr_family_columns is None else tuple(fdr_family_columns)),
        SubjectInferenceProvenanceRow("output_written", False),
    ]


def _coerced_provenance_rows(
    rows: Iterable[Mapping[str, Any] | SubjectInferenceProvenanceRow] | None,
) -> list[SubjectInferenceProvenanceRow]:
    if rows is None:
        return []
    if isinstance(rows, (Mapping, str, bytes)):
        raise ValueError("Supply provenance_rows as a sequence of provenance records.")
    coerced_rows: list[SubjectInferenceProvenanceRow] = []
    for index, row in enumerate(rows):
        if isinstance(row, SubjectInferenceProvenanceRow):
            coerced_rows.append(row)
        elif isinstance(row, Mapping) and {"key", "value"} <= set(row) <= {"key", "value", "source"}:
            coerced_rows.append(
                SubjectInferenceProvenanceRow(
                    key=row["key"],
                    value=row["value"],
                    source=row.get("source", "input"),
                )
            )
        else:
            raise ValueError(f"provenance_rows[{index}] requires key, value and optional source. Put details in value.")
    return coerced_rows


def _qc_row(
    *,
    level: str,
    status: str,
    code: str,
    message: str,
    source_row_index: int | None = None,
    subject_id: str | None = None,
    field_name: str | None = None,
    group_label: str | None = None,
    effect_label: str | None = None,
    measure: str | None = None,
    group_key: Mapping[str, Any] | None = None,
    context: Mapping[str, Any] | None = None,
) -> SubjectInferenceQcRow:
    return SubjectInferenceQcRow(
        level=level,
        status=status,
        code=code,
        message=message,
        source="subject_inference",
        source_row_index=source_row_index,
        subject_id=subject_id,
        field_name=field_name,
        group_label=group_label,
        effect_label=effect_label,
        measure=measure,
        group_key=group_key or {},
        context=context or {},
    )


def _messages_from_qc(qc_rows: Sequence[SubjectInferenceQcRow]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    warnings: list[str] = []
    errors: list[str] = []
    for qc_row in qc_rows:
        if qc_row.status == "failed":
            errors.append(qc_row.message)
        else:
            warnings.append(qc_row.message)
    return _unique(warnings), _unique(errors)


def _required_column_name(value: object, *, field_name: str) -> str:
    name = value.strip() if isinstance(value, str) else ""
    if not name or name != _without_tsv_control_chars(name):
        raise ValueError(f"{field_name} must be a non-empty field name.")
    return name


def _optional_column_name(value: object, *, field_name: str) -> str | None:
    if value is None:
        return None
    return _required_column_name(value, field_name=field_name)


def _resolved_columns(columns: Sequence[str], *, field_name: str) -> tuple[str, ...]:
    if isinstance(columns, (str, bytes)):
        raise ValueError(f"{field_name} must be a sequence of field names.")
    try:
        raw_columns = tuple(columns)
    except TypeError as exc:
        raise ValueError(f"{field_name} must be a sequence of field names.") from exc
    resolved: list[str] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    for column in raw_columns:
        name = _required_column_name(column, field_name=field_name)
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
        resolved.append(name)
    if duplicates:
        raise ValueError(f"{field_name} field names must be unique: {', '.join(duplicates)}.")
    return tuple(resolved)


def _expected_subject_labels(
    expected_subjects: Iterable[Any] | None, column: str, identity_kinds: dict[str, str], *, strict: bool,
) -> tuple[str, ...] | None:
    if expected_subjects is None:
        return None
    if isinstance(expected_subjects, (str, bytes)):
        raise ValueError("expected_subjects must be an iterable of subject labels, not a single string.")
    labels: OrderedDict[str, None] = OrderedDict()
    for value in expected_subjects:
        label = _optional_label(_identifier(value, column, identity_kinds))
        if label is None:
            raise ValueError("expected_subjects requires nonempty text or finite numeric labels.")
        if label in labels:
            if strict:
                raise ValueError("expected_subjects contains duplicate labels.")
            raise ValueError(f"expected_subjects contains duplicate label {label!r}.")
        labels[label] = None
    return tuple(labels)


def _identifier(value: object, column: str, kinds: dict[str, str]) -> str | int | float | None:
    """Normalize identities before bucketing, comparison or conversion to text."""
    if isinstance(value, str):
        if not value.strip() or value != _without_tsv_control_chars(value):
            return None
        kind = "text"
        label = value.strip()
    elif isinstance(value, Integral) and not isinstance(value, bool):
        kind = "number"
        label = int(value)
    elif isinstance(value, (Real, Decimal)) and not isinstance(value, bool):
        kind = "number"
        number = _coerce_finite_float(value)
        if number is None or number != value:
            return None
        label = int(number) if number.is_integer() else number
    else:
        return None
    if kinds.setdefault(column, kind) != kind:
        raise ValueError(f"Use only text or only numeric identifiers in {column!r}, including any expected roster.")
    return label


def _label_from_column(bucket: _GroupBucket, column: str | None, fallback: str | None = None) -> str | None:
    if column is None:
        return _optional_label(fallback)
    labels = {_optional_label(row.get(column)) for row in bucket.source_rows}
    return labels.pop() if len(labels) == 1 else None


def _group_token(group_key: Mapping[str, Any], group_columns: Sequence[str]) -> tuple[str, ...]:
    return tuple(_stable_token(group_key[column]) for column in group_columns)


def _row_lookup(row: SubjectInferenceResultRow, column: str) -> Any:
    if column in row.group_key:
        return row.group_key[column]
    if column in row.metadata:
        return row.metadata[column]
    if column == "group_label":
        return row.group_label
    if column == "effect_label":
        return row.effect_label
    if column == "measure":
        return row.measure
    return None


def _summary_sort_token(row: SubjectInferenceResultRow) -> str:
    return _stable_token(
        {
            "group_label": row.group_label,
            "effect_label": row.effect_label,
            "measure": row.measure,
            "group_key": row.group_key,
        }
    )


def _coerce_finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (str, Real, Decimal)):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(parsed):
        return None
    if parsed == 0:
        try:
            if (Decimal(value) if isinstance(value, str) else value) != 0:
                return None
        except InvalidOperation:
            return None
        return 0.0
    return parsed


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    ordered: OrderedDict[str, None] = OrderedDict()
    for value in values:
        ordered[value] = None
    return tuple(ordered)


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


def _json_safe_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): _json_safe(item) for key, item in value.items()}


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
            raise ValueError("JSON-safe subject-level inference outputs cannot contain non-finite floats.")
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _tsv_safe_dataclass(instance: object) -> dict[str, str]:
    if not is_dataclass(instance):
        raise TypeError("_tsv_safe_dataclass requires a dataclass instance.")
    return {field_.name: _tsv_safe(getattr(instance, field_.name)) for field_ in fields(instance)}


def _tsv_safe(value: Any) -> str:
    safe_value = _json_safe(value)
    if safe_value is None:
        return ""
    if isinstance(safe_value, bool):
        return "true" if safe_value else "false"
    if isinstance(safe_value, (int, float)):
        return repr(safe_value)
    if isinstance(safe_value, str):
        return _without_tsv_control_chars(safe_value)
    return _without_tsv_control_chars(json.dumps(safe_value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def _without_tsv_control_chars(value: str) -> str:
    return value.replace("\t", " ").replace("\r", " ").replace("\n", " ")


def _stable_token(value: Any) -> str:
    return json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


__all__ = [
    "DEFAULT_BOOTSTRAP_ITERATIONS",
    "DEFAULT_CONFIDENCE_LEVEL",
    "DEFAULT_EXACT_SIGN_FLIP_MAX_N",
    "DEFAULT_MONTE_CARLO_SIGN_FLIP_ITERATIONS",
    "SubjectInferenceLosoRow",
    "SubjectInferenceMissingnessRow",
    "SubjectInferenceMultiplicityRow",
    "SubjectInferenceProvenanceRow",
    "SubjectInferenceQcRow",
    "SubjectInferenceResultRow",
    "SubjectInferenceSummaryResult",
    "summarize_subject_level_inference",
]
