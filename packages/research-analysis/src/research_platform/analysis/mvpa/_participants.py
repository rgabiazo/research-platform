"""Participant identity and within-cell checks shared by MVPA exports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from typing import Any

from research_platform.utils.text import optional_text

from .._numeric import inference_ratio, ratio_text
from ._identifiers import cv_identities, entity_label, validated_cv_unit
from ._inference import checked_mean
from .contracts import _count, _real_number, _unique_labels
from .manual_crossnobis import ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1


ENTITIES = ("session_id", "task_id", "run_id")
ENTITY_PREFIXES = {"session_id": "ses-", "task_id": "task-", "run_id": "run-", "direction": "dir-"}
SOURCE_COLUMNS = ("direction", "model", "pattern_source_name", "roi_source_name")
ENDPOINTS = ("condition_id_a", "condition_id_b")
COUNT_MINIMUMS = {"feature_count": 1, "cv_unit_count": 2, "observation_count": 4}
COUNTS = tuple(COUNT_MINIMUMS)
_MANUAL_INCLUDED = ("cv_labels", "valid_runs", "sigma_pooling_source_runs", "run_pair_details")
_MANUAL_EXCLUDED = ("excluded_cv_labels", "excluded_runs", "invalid_runs")
_WIDTH_EVIDENCE = ("retained_feature_count", "original_feature_count", "dropped_feature_count",
                   "n_voxels_used", "n_voxels_raw")
_NESTED_SUPPORT = (*_MANUAL_INCLUDED, *_MANUAL_EXCLUDED, "n_valid_runs",
                   "pattern_ids", "excluded_pattern_ids", "observation_counts", *_WIDTH_EVIDENCE)
METHODS = ("metric", "engine_name", "normalization_method")
MEASUREMENT_CONTEXT = (*ENTITIES, *METHODS, "cv_unit", *SOURCE_COLUMNS, "roi_sources")
CONTEXT = (*MEASUREMENT_CONTEXT, "analysis_variant", "family_id", "phase_id", "contrast_id", "roi_label")
POOL_COLUMNS = ("pooled_across", "pooled_levels", "pooled_row_count", "pooled_roi_count", "pooled_mean_ratio")
_POOL_SETTINGS = (*POOL_COLUMNS, "roi_sources", "within_participant_aggregation", "aggregation_across")
_POOL_AXIS_HINT = "Use session_id, task_id, run_id, roi_label or another independent repeated dimension."
_SUPPORT_COLUMNS = (
    *COUNTS, *_NESTED_SUPPORT, *POOL_COLUMNS, "roi_count", "source_rows_count",
    "mean_roi_count_per_participant", "mean_valid_cv_units", "event_count_a", "event_count_b",
    "dropped_noise_feature_count", "dropped_nonfinite_feature_count", "dropped_feature_fraction",
    "dropped_noise_count", "nonfinite_feature_count", "min_events", "min_retained_features",
    "min_valid_voxels", "warn_dropped_feature_fraction",
    "participant_count", "pair_count", "condition_count", "n", "N", "context", "dot_product", "estimator",
    *(f"{column}_{stat}" for column in COUNTS for stat in ("min", "mean", "max")),
    *(f"mean_{column}" for column in COUNTS),
)
_IDENTITY_COLUMNS = (
    *CONTEXT, *ENDPOINTS, "participant_id", "subject_id", "condition_pair_id", "condition_id",
    "group_id", "group_key", "mvpa_set", "figure_id", "rdm_id", "pattern_id", "cv_label",
    "source_contrast_id", "condition_a", "condition_b", "roi_set_id", "roi_labels",
    "feature_space_id", "voxel_index_hash", "voxel_order", "roi_definition_id",
    "session", "task", "run", "dir", "source_distances_relpath",
)


def validate_distance_column(
    column: Any, label: str, errors: list[str], *, aggregate: Mapping[str, Any],
    group_by: Sequence[str], x: str | None = None,
) -> None:
    if (not isinstance(column, str) or not column or not all(c.isalnum() or c in "._-" for c in column)
            or column in _IDENTITY_COLUMNS or column in _SUPPORT_COLUMNS):
        errors.append(f"{label} must name a distance column, separate from identifiers and support fields.")
        return
    if aggregate.get("value", column) != column:
        errors.append(f"Aggregate value must match {label} ({column}).")
    across = optional_text(aggregate.get("across"))
    if column in (x, across, *group_by):
        errors.append(f"Keep {label} separate from grouping and repeated dimensions.")
    if _invalid_pool_axis(across, column):
        errors.append(f"Invalid across setting {across!r} for {label}. {_POOL_AXIS_HINT}")


def finite_number(value: Any) -> float | None:
    """Reject nonfinite values and nonzero input text that rounds to zero."""
    try:
        number = float(value)
        if number == 0 and isinstance(value, str) and Decimal(value) != 0:
            return None
    except (TypeError, ValueError, OverflowError, InvalidOperation):
        return None
    return number if math.isfinite(number) else None


def count(value: Any) -> int | None:
    """Parse nonnegative integer counts without rounding fractional text."""
    text = str(value).strip()
    if not re.fullmatch(r"[0-9]+(?:\.0+)?", text):
        return None
    try:
        return int(text.partition(".")[0])
    except ValueError:
        return None


def entity_value(column: str, value: Any) -> str:
    text = str(value).strip()
    prefix = ENTITY_PREFIXES.get(column)
    if not prefix or not text:
        return text
    label = entity_label(text, prefix)
    if not label:
        return ""
    return f"ses-{label}" if column == "session_id" else label


def configured_entities(config: Mapping[str, Any], errors: list[str] | None = None) -> dict[str, str]:
    nested = config.get("entities", {})
    if not isinstance(nested, Mapping):
        if errors is not None:
            errors.append("entities must be a mapping.")
        nested = {}
    result = {}
    for column, prefix in ENTITY_PREFIXES.items():
        values = {
            entity_value(column, source[key])
            for source in (config, nested)
            for key in (column, column.removesuffix("_id"), prefix.rstrip("-"))
            if optional_text(source.get(key))
        }
        if errors is not None and ("" in values or len(values) > 1):
            errors.append(f"Supply a single consistent {column} across all entity settings.")
        result[column] = next(iter(values)) if len(values) == 1 else ""
    return result


def validate_declarations(
    config: Mapping[str, Any], label: str, errors: list[str], *, entities_allowed: bool = False,
    aggregation_fields: tuple[str, ...] = (),
) -> None:
    entities = configured_entities(config, errors)
    if not entities_allowed and any(entities.values()):
        errors.append(f"{label} cannot assert entities. Set top-level output entities or use supported filters.")
    for field in _POOL_SETTINGS:
        if field in config and field not in aggregation_fields:
            errors.append(f"Remove {label}.{field}. Report pooling evidence on each RDM summary row.")


def validate_selection(
    config: Mapping[str, Any], label: str, errors: list[str], *, filters_allowed: bool = True,
    entities_allowed: bool = False, aggregation_fields: tuple[str, ...] = (),
) -> None:
    validate_declarations(config, label, errors, entities_allowed=entities_allowed, aggregation_fields=aggregation_fields)
    for key in ("input", "input_table", "outputs"):
        if isinstance(config.get(key), Mapping):
            validate_declarations(config[key], f"{label}.{key}", errors)
    if "enabled" in config and not isinstance(config["enabled"], bool):
        errors.append(f"{label}.enabled must be true or false, without quotes.")
    if config.get("metric", "crossnobis") != "crossnobis":
        errors.append(f"{label}.metric must be crossnobis.")
    if "filters" not in config:
        return
    if not filters_allowed:
        errors.append(f"{label} does not support filters here. Set filters on the inference table, figure or RDM.")
        return
    filters = config["filters"]
    if not isinstance(filters, Mapping):
        errors.append(f"{label}.filters must be a mapping of columns to values.")
        return
    for column, expected in filters.items():
        choices = expected if isinstance(expected, (list, tuple)) else [expected]
        if (not isinstance(column, str) or not column.strip() or not choices
                or any(type(item) not in (str, int, float) or not entity_value(column, item)
                       or (isinstance(item, float) and not math.isfinite(item)) for item in choices)):
            errors.append(f"{label}.filters requires a named column and nonempty, finite choices.")


def _unique_fields(fields: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("duplicate JSON field")
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant {value}")


def _evidence(row: Mapping[str, str], field: str, label: str, errors: list[str]) -> dict[str, Any]:
    if not row.get(field):
        return {}
    try:
        obj = json.loads(
            row[field], object_pairs_hook=_unique_fields, parse_constant=_invalid_constant, parse_float=Decimal,
        )
    except (ValueError, ArithmeticError, RecursionError):
        obj = None
    if not isinstance(obj, dict):
        errors.append(f"{label} {field} must be a JSON object with unique keys.")
        return {}
    return obj


def _check_group_key(
    row: Mapping[str, str], label: str, errors: list[str], *, prepared_distances: bool,
) -> None:
    # Runtime distance tables duplicate the declared group_key as flat columns.
    group = _evidence(row, "group_key", label, errors)
    if not prepared_distances and not optional_text(row.get("contrast_id")) and any(
        key in group or optional_text(row.get(key)) for key in (*ENDPOINTS, "condition_pair_id")
    ):
        errors.append(f"{label} retain contrast_id for the supplied condition pair.")
    aliases = {"session": "session_id", "task": "task_id", "run": "run_id", "dir": "direction"}
    for key, value in group.items():
        column = aliases.get(key, key)
        if column in ("subject_id", "participant_id"):
            expected = participant_id(row.get(column) or row.get("subject_id") or row.get("participant_id"))
            observed = participant_id(value)
        elif column != "roi_sources" and column in (*CONTEXT, *ENDPOINTS, "condition_pair_id"):
            expected = entity_value(column, row.get(column, ""))
            observed = entity_value(column, value)
        else:
            errors.append(f"{label} has unsupported group_key dimension {key!r}. Separate these groups before export.")
            continue
        if not isinstance(value, str) or not observed or observed != expected:
            errors.append(f"{label} group_key disagrees with {key}. Regenerate flattened distance rows.")


def check_condition_pairs(rows: Sequence[Mapping[str, Any]], errors: list[str]) -> None:
    pairs: dict[tuple[str, ...], frozenset[str]] = {}
    for row in rows:
        left = optional_text(row.get("condition_id_a"))
        right = optional_text(row.get("condition_id_b"))
        contrast = row.get("contrast_id") or row.get("condition_pair_id")
        if row.get("condition_pair_id") and row.get("contrast_id") and row["condition_pair_id"] != row["contrast_id"]:
            errors.append("condition_pair_id and contrast_id must agree.")
        if not left and not right:
            continue
        if not left or not right or left == right:
            errors.append("Provide two distinct condition endpoints for each supplied condition pair.")
            continue
        if contrast:
            key = tuple(row.get(name, "") for name in ("analysis_variant", "family_id", "phase_id")) + (contrast,)
            pair = frozenset((left, right))
            if pairs.setdefault(key, pair) != pair:
                errors.append("Use one unordered condition pair per variant, family, phase and contrast.")


def check_manual_method(
    context: Mapping[str, Any], engine: str | None, metric: str | None, normalization: str | None,
) -> bool:
    manual = ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1
    estimator = context.get("estimator", engine)
    if optional_text(engine) != manual and optional_text(estimator) != manual:
        return False
    if engine != manual or estimator != manual:
        raise ValueError(f"Supply engine_name={manual} and a matching estimator when declared.")
    if metric not in (None, "crossnobis") or normalization not in (None, "diagonal"):
        raise ValueError(f"{manual} requires crossnobis and diagonal normalization.")
    return True


def _feature_counts(
    context: Mapping[str, Any], *, manual: bool, retained: int | None,
) -> tuple[int | None, int | None]:
    """Reconcile a pair's mask with its original width."""

    def width(source: Mapping[str, Any], keys: tuple[str, ...], known: int | None = None) -> int | None:
        for key in keys:
            if key in source:
                size = _count(source[key], field_name=key, minimum=1)
                if known is not None and size != known:
                    raise ValueError(f"{key} disagrees with the supplied feature count.")
                known = size
        return known

    retained = width(context, ("feature_count", "retained_feature_count", "n_voxels_used"), retained)
    if manual and "run_pair_details" in context:
        details = context["run_pair_details"]
        if not isinstance(details, (tuple, list)):
            raise ValueError("run_pair_details must be a list of run pair records.")
        for detail in details:
            if not isinstance(detail, Mapping):
                raise ValueError("Each run_pair_details entry must be a mapping.")
            retained = width(detail, ("n_voxels_used",), retained)
    original = width(context, ("original_feature_count", "n_voxels_raw"))
    if "dropped_feature_count" in context:
        dropped = _count(context["dropped_feature_count"], field_name="dropped_feature_count")
        if original is not None and (dropped >= original or (retained is not None and retained + dropped != original)):
            raise ValueError("dropped_feature_count conflicts with the original or retained feature count.")
        if retained is not None:
            original = retained + dropped
        elif original is not None:
            retained = original - dropped
    if manual and (retained == 1 or original == 1):
        raise ValueError("Manual diagonal crossnobis requires at least two retained features.")
    if original is not None and retained is not None and retained > original:
        raise ValueError("The retained feature count exceeds the original feature count.")
    return original or retained, retained


def _membership(values: Any, key: str, *, unit: str | None = None, allow_empty: bool = False) -> set[str]:
    if not isinstance(values, (tuple, list)):
        raise ValueError(f"{key} must be a list of distinct labels.")
    labels = _unique_labels(values, field_name=key, allow_empty=allow_empty)
    return cv_identities(labels, unit, field_name=key) if unit else set(labels)


# Endpoints sort just below (-1), at (0) or just above (+1) a midpoint.
_Interval = tuple[tuple[int, int], tuple[int, int]]
_SUBNORMAL_DENOMINATOR_BITS = math.ulp(0.0).as_integer_ratio()[1].bit_length()


def _subnormal_units(value: float) -> int:
    # Binary64 denominators are powers of two, so this shift is exact.
    numerator, denominator = value.as_integer_ratio()
    return numerator << (_SUBNORMAL_DENOMINATOR_BITS - denominator.bit_length())


def _rounding_interval(value: float, scale: int = 1) -> _Interval:
    """Unrounded values compatible with one report, then multiplied by scale."""
    if value == 0:  # The manual estimator rejects underflow to zero.
        return (0, 0), (0, 0)
    # Doubling the coordinates below keeps even the smallest midpoint integral.
    x = _subnormal_units(value)
    away = _subnormal_units(math.ulp(value))
    toward = _subnormal_units(abs(value - math.nextafter(value, 0.0)))
    down, up = (toward, away) if x > 0 else (away, toward)
    odd = (x // away) % 2  # Midpoints round to the even significand.
    return ((2 * x - down) * scale, odd), ((2 * x + up) * scale, -odd)


def _intersection(left: _Interval, right: _Interval) -> _Interval:
    low, high = max(left[0], right[0]), min(left[1], right[1])
    if low > high:
        raise ValueError("Inconsistent run_pair_details. Check the dot products, retained width and distances.")
    return low, high


def _interval_sum(reports: list[_Interval]) -> _Interval:
    # A sum reaches its endpoint only if every term reaches its own.
    lows, highs = zip(*reports)
    low = sum(x for x, _ in lows), max(edge for _, edge in lows)
    high = sum(x for x, _ in highs), min(edge for _, edge in highs)
    return low, high


def _unknown_width(dot: _Interval) -> _Interval:
    # With width >= 2, twice the distance is 2/width times the dot.
    # This can approach zero but cannot change sign or turn nonzero into zero.
    low, high = dot
    return ((0, 1) if low > (0, 0) else low), ((0, -1) if high < (0, 0) else high)


def _run_pair_members(
    details: Sequence[Mapping[str, Any]], unit: str | None, retained: int | None, distance: float | None,
) -> set[str]:
    members: set[str] = set()
    seen: set[frozenset[str]] = set()
    width = retained or 2
    reports: list[_Interval] = []
    unscaled_dots: list[_Interval] = []
    distance_only: list[_Interval] = []
    for detail in details:
        labels = (detail.get("run_id_i"), detail.get("run_id_j"))
        pair = frozenset(_membership(labels, "run_pair_details", unit=unit))
        if pair in seen:
            raise ValueError("run_pair_details repeats an unordered pair of CV units.")
        seen.add(pair)
        members.update(pair)
        values = {
            key: _real_number(detail[key], message=f"run_pair_details requires finite {key}.")
            for key in ("dot_product", "distance") if key in detail
        }
        if distance is None and len(values) < 2:
            continue
        bounds = None
        if "dot_product" in values:
            bounds = _rounding_interval(values["dot_product"])
            if retained is None:
                unscaled_dots.append(bounds)
                bounds = _unknown_width(bounds)
        if "distance" in values:
            scaled = _rounding_interval(values["distance"], width)
            if retained is None and bounds is None:
                distance_only.append(scaled)
            bounds = scaled if bounds is None else _intersection(bounds, scaled)
        if bounds is not None:
            reports.append(bounds)
    if len(seen) != math.comb(len(members), 2):
        raise ValueError("run_pair_details must cover every unordered pair of contributing CV units.")
    if distance is not None and reports and len(reports) == len(details):
        total = _interval_sum(reports)
        if unscaled_dots:
            # Sum all dots before applying their shared unknown width.
            dot_total = _unknown_width(_interval_sum(unscaled_dots))
            total = _intersection(total, _interval_sum([dot_total, *distance_only]))
        _intersection(total, _rounding_interval(distance, width * len(reports)))
    return members


def _context_distance(value: Any) -> float:
    return _real_number(value, message="context.crossnobis must be finite numeric.")


def check_pair_support(
    context: Mapping[str, Any], *, units: int | None, observations: int | None,
    endpoints: tuple[str, str], manual: bool, crossnobis: bool = True, retained: int | None = None,
    distance: float | None = None,
) -> tuple[str | None, int | None]:
    """Check support evidence and return the known CV type and original feature count."""
    original, retained = _feature_counts(context, manual=manual, retained=retained)
    unit = "run" if manual else None
    if "cv_unit" in context:
        unit = validated_cv_unit(context["cv_unit"])
    included = _MANUAL_INCLUDED if manual else ("cv_labels",)
    excluded = _MANUAL_EXCLUDED if manual else ("excluded_cv_labels",)
    contributors = None
    if manual and "crossnobis" in context:
        supplied_value = _context_distance(context["crossnobis"])
        if distance is not None and distance != supplied_value:
            raise ValueError("context.crossnobis disagrees with the selected distance.")
    if manual and "n_valid_runs" in context:
        supplied = _count(context["n_valid_runs"], field_name="n_valid_runs")
        if units is not None and units != supplied:
            raise ValueError("n_valid_runs disagrees with cv_unit_count.")
        units = supplied
    for key in included:
        if key not in context:
            continue
        if key == "run_pair_details":
            names = _run_pair_members(context[key], unit, retained, distance)
        else:
            names = _membership(context[key], key, unit=unit, allow_empty=not crossnobis and units == 0)
        if units is not None and len(names) != units:
            raise ValueError(f"{key} disagrees with the CV unit count.")
        if contributors is not None and names != contributors:
            raise ValueError(f"{key} disagrees with the contributing CV units.")
        contributors = names
        units = len(names)
    for key in excluded:
        if key in context:
            omitted = _membership(context[key], key, unit=unit, allow_empty=True)
            if contributors and contributors & omitted:
                raise ValueError(f"{key} includes a contributing CV unit.")

    patterns = set()
    if "pattern_ids" in context:
        patterns = _membership(context["pattern_ids"], "pattern_ids")
        if observations is not None and len(patterns) != observations:
            raise ValueError("pattern_ids must list one distinct pattern per observation.")
        observations = len(patterns)
    if "excluded_pattern_ids" in context:
        omitted = _membership(context["excluded_pattern_ids"], "excluded_pattern_ids", allow_empty=True)
        if patterns & omitted:
            raise ValueError("pattern_ids and excluded_pattern_ids must be disjoint.")

    if crossnobis and units is not None and units < 2:
        raise ValueError("Crossnobis requires at least two CV units.")
    per_condition = (units or 2) if crossnobis else 1
    if "observation_counts" in context:
        cells = context["observation_counts"]
        if not isinstance(cells, Mapping) or len(cells) != 2 or not all(endpoints) or set(cells) != set(endpoints):
            raise ValueError("Supply condition_id_a and condition_id_b matching the two keys of observation_counts.")
        total = sum(_count(n, field_name="observation_counts", minimum=per_condition) for n in cells.values())
        if observations is not None and total != observations:
            raise ValueError("observation_counts must sum to observation_count.")
    if crossnobis and observations is not None and observations < 2 * per_condition:
        raise ValueError("observation_count must cover both conditions for each CV unit.")
    return unit, original


def _check_counts(
    row: dict[str, str], context: dict[str, Any], label: str, errors: list[str], *, distance: float | None = None,
) -> None:
    if row.get("cv_unit") and context.setdefault("cv_unit", row["cv_unit"]) != row["cv_unit"]:
        errors.append(f"{label} cv_unit disagrees with context. Regenerate the distance rows.")
    counts = {}
    for column, minimum in COUNT_MINIMUMS.items():
        if column not in row and column not in context:
            continue
        number = count(row.get(column, context.get(column)))
        if column in context and count(context[column]) != number:
            errors.append(f"{label} {column} disagrees with context. Regenerate the distance rows.")
        if number is None or number < minimum or finite_number(number) is None:
            errors.append(f"{label} {column} must be an integer of at least {minimum}.")
            continue
        counts[column] = number
        if column in row:
            row[column] = str(number)
        if column in context:
            context[column] = number
    try:
        manual = check_manual_method(context, row.get("engine_name"), row.get("metric"), row.get("normalization_method"))
        unit, _ = check_pair_support(
            context, units=counts.get("cv_unit_count"), observations=counts.get("observation_count"),
            endpoints=(row.get("condition_id_a", ""), row.get("condition_id_b", "")),
            manual=manual, retained=counts.get("feature_count"), distance=distance,
        )
        if unit:
            row["cv_unit"] = unit
    except ValueError as exc:
        errors.append(f"{label} {exc}")


def _merge_support(
    context: dict[str, Any], other: Mapping[str, Any], *, unit: str | None, manual: bool,
) -> None:
    """Compare repeated evidence, keeping all supplied exclusions for the joint check."""
    included = (*_MANUAL_INCLUDED, "pattern_ids") if manual else ("cv_labels", "pattern_ids")
    excluded = (*_MANUAL_EXCLUDED, "excluded_pattern_ids") if manual else ("excluded_cv_labels", "excluded_pattern_ids")
    fields = (*COUNTS, "observation_counts", *_WIDTH_EVIDENCE)
    if manual:
        fields += ("n_valid_runs", "estimator", "crossnobis")
    for key in (*fields, *included, *excluded):
        if key not in other:
            continue
        if key not in context:
            context[key] = other[key]
            continue
        left, right = context[key], other[key]
        if key in COUNTS:
            left, right = count(left), count(right)
        elif key == "crossnobis":
            left, right = _context_distance(left), _context_distance(right)
        elif key != "run_pair_details" and (key in included or key in excluded):
            identity = None if key.endswith("pattern_ids") else unit
            left = _membership(left, key, unit=identity, allow_empty=key in excluded)
            right = _membership(right, key, unit=identity, allow_empty=key in excluded)
            if key in excluded:
                context[key] = sorted(left | right)
                continue
        if left != right:
            raise ValueError(f"Subject and audit {key} disagree. Regenerate both tables.")


def attach_pair_support(row: dict[str, str], audit: Mapping[str, str], errors: list[str]) -> None:
    """Check both tables' evidence for one distance after matching the row and endpoints."""
    unit = row.get("cv_unit") or audit.get("cv_unit")
    if audit.get("cv_unit") and audit["cv_unit"] != unit:
        errors.append("Subject and audit cv_unit disagree. Regenerate both tables.")
        return
    if unit:
        row["cv_unit"] = unit
    context = _evidence(row, "context", "Subject", errors)
    other = {} if row.get("context") == audit.get("context") else _evidence(audit, "context", "Audit", errors)
    try:
        if other:
            manual = row.get("engine_name") == ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1
            _merge_support(context, other, unit=unit, manual=manual)
    except ValueError as exc:
        errors.append(str(exc))
        return
    _check_counts(row, context, "Subject and audit", errors, distance=finite_number(row.get("crossnobis")))


def _check_row(
    row: dict[str, str], label: str, errors: list[str], *, reported_summary: bool, prepared_distances: bool,
) -> None:
    if row.get("metric") and row["metric"] != "crossnobis":
        errors.append(f"{label} metric must be crossnobis.")
    if not reported_summary:
        for column in METHODS:
            if column in row and not optional_text(row[column]):
                errors.append(f"{label} {column} must be nonempty.")
    context = _evidence(row, "context", label, errors)
    for field in _NESTED_SUPPORT:
        if row.get(field):
            errors.append(f"{label} put {field} in the JSON context and remove the flat column.")
        if reported_summary and field in context:
            errors.append(f"{label} keep participant support ({field}) out of reported group summaries.")
    if reported_summary:
        context = {"cv_unit": context["cv_unit"]} if "cv_unit" in context else {}
    distance = finite_number(row.get("distance")) if prepared_distances else None
    _check_counts(row, context, label, errors, distance=distance)
    for column in (*SOURCE_COLUMNS, *ENDPOINTS):
        if column in row and row[column] != row[column].strip():
            errors.append(f"{label} requires trimmed {column} labels.")
    for column in ENTITY_PREFIXES:
        if row.get(column):
            row[column] = entity_value(column, row[column])
            if not row[column]:
                errors.append(f"{label} has an invalid {column}.")
    if row.get("run") and (not row.get("run_id") or entity_value("run_id", row["run"]) != row["run_id"]):
        errors.append(f"{label} must retain the run label in run_id.")


def _reported_aggregation(
    row: dict[str, str], source: Mapping[str, Any], label: str, errors: list[str],
) -> None:
    for key in ("within_participant_aggregation", "aggregation_across"):
        claims = [source[key]] if key in source else []
        if row.get(key):
            claims.append(row[key])
        values = set()
        for value in claims:
            if not isinstance(value, str) or not value or value != value.strip():
                errors.append(f"{label} requires nonempty, trimmed text for {key}.")
                break
            if key == "aggregation_across" and value != "unknown":
                if value not in ("participant", "participant_id", "subject", "subject_id"):
                    errors.append(f"{label} requires aggregation_across participant or unknown.")
                    break
                value = "participant"
            values.add(value)
        if len(values) > 1:
            errors.append(f"{label} {key} conflicts with its source.")
        row[key] = next(iter(values)) if len(values) == 1 else "unknown"


def _invalid_pool_axis(across: str | None, distance_column: str) -> bool:
    return across in (
        "session", "ses", "task", "run", "dir", "participant", "subject", "participant_id", "subject_id",
        "analysis_variant", "family_id", "cv_unit", *METHODS, *SOURCE_COLUMNS, *_SUPPORT_COLUMNS,
        distance_column, "distance", "crossnobis", "group_mean_crossnobis", "mean_crossnobis", "mean",
        "sd", "SD", "sem", "SEM", "ci_level", "ci_method", "ci_low", "ci_high",
        "roi_sources", "within_participant_aggregation", "aggregation_across",
    )


def _check_pooling(row: dict[str, str], label: str, errors: list[str], *, reported_summary: bool) -> None:
    across = row.get("pooled_across")
    method = optional_text(row.get("within_participant_aggregation"))
    if not reported_summary:
        repeated = any(row.get(key) and count(row[key]) != 1 for key in (
            "pooled_row_count", "pooled_roi_count", "source_rows_count", "roi_count",
        ))
        if (repeated or across or row.get("pooled_levels") or row.get("pooled_mean_ratio")
                or row.get("roi_labels") or row.get("roi_sources") or method not in (None, "none")):
            errors.append(f"{label} is already pooled. Supply original unpooled participant distances.")
        return
    if across and (across != across.strip() or _invalid_pool_axis(across, "crossnobis")):
        errors.append(f"{label} has invalid pooled_across {across!r}. {_POOL_AXIS_HINT}")
    if row.get("roi_sources") and across != "roi_label":
        errors.append(f"{label} roi_sources requires pooled_across roi_label.")
    if across and (method == "none" or (method == "mean_across_rois" and across != "roi_label")):
        errors.append(f"{label} pooled_across conflicts with within_participant_aggregation.")
    if row.get("pooled_levels") and not across:
        errors.append(f"{label} requires pooled_across when pooled_levels are provided.")
    expected = 1 if method == "none" else None
    if across:
        try:
            levels = json.loads(row.get("pooled_levels", ""))
        except (ValueError, RecursionError):
            levels = None
        if (not isinstance(levels, list) or not levels
                or any(not isinstance(item, str) or item != item.strip() for item in levels)):
            errors.append(f"{label} requires a JSON list of trimmed pooled_levels for {across}.")
            row["pooled_levels"] = "[]"
            return
        names = {entity_value(across, item) for item in levels}
        expected = len(names)
        if not all(names) or len(names) != len(levels) or (row.get(across) and names != {row[across]}):
            errors.append(f"{label} requires distinct pooled_levels consistent with {across}.")
        row["pooled_levels"] = json.dumps(sorted(names))
        if row.get("roi_sources"):
            sources = _evidence(row, "roi_sources", label, errors)
            if (sources.keys() != names or any(not isinstance(s, str) or s != s.strip() for s in sources.values())
                    or (row.get("roi_source_name") and any(s != row["roi_source_name"] for s in sources.values()))):
                errors.append(f"{label} roi_sources must match the pooled ROIs and any declared roi_source_name.")
            else:
                row["roi_sources"] = json.dumps(sources, sort_keys=True)
    for column in ("pooled_row_count", "pooled_roi_count"):
        if not row.get(column):
            continue
        size = count(row[column])
        if not size or (expected is not None and size != expected):
            errors.append(f"{label} {column} must be a positive integer consistent with the method, levels and counts.")
        else:
            row[column] = str(size)
        if column == "pooled_roi_count" and across and across != "roi_label":
            errors.append(f"{label} pooled_roi_count conflicts with pooled_across {across}.")
        expected = size


def check_rdm_context(rows: Sequence[Mapping[str, Any]], errors: list[str]) -> None:
    """A matrix may vary contrasts and pair support but must share one measurement context."""
    first: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        name = row["rdm_id"]
        reference = first.setdefault(name, row)
        for column in (*CONTEXT, "pooled_across", "pooled_levels", "within_participant_aggregation", "aggregation_across"):
            if column != "contrast_id" and row[column] != reference[column]:
                errors.append(f"RDM {name} mixes {column} across pairs. Filter or separate the matrices.")


def read_table(
    path: Path, errors: list[str], *, reported_source: Mapping[str, Any] | None = None, prepared_distances: bool = False,
) -> tuple[list[dict[str, str]], tuple[str, ...]]:
    reported_summary = reported_source is not None
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t", strict=True)
            columns = tuple(reader.fieldnames or ())
            if not columns or any(not name.strip() or '"' in name or "\x00" in name for name in columns):
                errors.append(f"{path.name} requires nonempty, correctly quoted column names.")
                return [], ()
            if len(columns) != len(set(columns)):
                errors.append(f"{path.name} has duplicate column names. Regenerate the table.")
                return [], columns
            rows = list(reader)
    except UnicodeDecodeError:
        errors.append(f"Cannot decode {path.name}. Save the TSV as UTF-8.")
        return [], ()
    except csv.Error:
        errors.append(f"Cannot parse {path.name}. Check TSV quoting and field sizes.")
        return [], ()
    except OSError:
        errors.append(f"Cannot read {path.name}. Check availability and read permissions.")
        return [], ()
    for number, row in enumerate(rows, start=2):
        if None in row or None in row.values():
            errors.append(f"{path.name} contains a row with the wrong number of fields.")
            return [], columns
        if any("\x00" in value for value in row.values()):
            errors.append(f"{path.name} row {number} contains a null character.")
            return [], columns
        label = f"{path.name} row {number}"
        if reported_source is not None:
            _reported_aggregation(row, reported_source, label, errors)
        _check_row(row, label, errors, reported_summary=reported_summary, prepared_distances=prepared_distances)
        _check_pooling(row, label, errors, reported_summary=reported_summary)
        _check_group_key(row, label, errors, prepared_distances=prepared_distances)
    if not reported_summary:
        check_condition_pairs(rows, errors)
    return rows, columns


def participant_id(value: Any) -> str:
    label = entity_label(optional_text(value) or "", "sub-")
    return f"sub-{label}" if label else ""


def check_identity(row: Mapping[str, Any], label: str, errors: list[str]) -> str:
    participant = participant_id(row.get("participant_id"))
    if not participant:
        errors.append(f"{label} requires a nonempty participant_id with at most one sub- prefix.")
    elif "subject_id" in row and participant_id(row["subject_id"]) != participant:
        errors.append(f"{label} subject_id and participant_id disagree. Regenerate using exact subject labels.")
    return participant


def filter_rows(rows: Sequence[Mapping[str, Any]], filters: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    """Select original rows for read-only use."""
    selected = rows
    for column, expected in filters.items():
        choices = expected if isinstance(expected, (list, tuple)) else [expected]
        if column in ("participant_id", "subject_id"):
            allowed = {participant_id(item) for item in choices}
            selected = [row for row in selected if column in row and participant_id(row[column]) in allowed]
        else:
            allowed = {entity_value(column, item) for item in choices}
            selected = [row for row in selected if column in row and str(row[column]) in allowed]
    return selected


def check_entities(
    rows: Sequence[Mapping[str, Any]], entities: Mapping[str, Any], label: str, errors: list[str],
    *, basename: str = "",
) -> None:
    for column, prefix in ENTITY_PREFIXES.items():
        labels = re.findall(rf"(?:^|_){prefix}([^_]+)", basename)
        configured = optional_text(entities.get(column) or entities.get(column.removesuffix("_id")))
        if configured:
            labels.append(configured)
        if not labels:
            continue
        observed: set[str] = set()
        for row in rows:
            if row.get("pooled_across") == column:
                try:
                    observed.update(json.loads(row.get("pooled_levels", "[]")))
                except (TypeError, ValueError, RecursionError):
                    errors.append(f"{label} has invalid pooled levels.")
            elif column in row:
                observed.add(entity_value(column, row[column]))
        if column == "direction" and observed == {""}:
            continue
        if observed and any(observed != {entity_value(column, value)} for value in labels):
            errors.append(f"{label} conflicts with {column}. Filter to the labeled data or correct the output label.")


def declared_levels(
    aggregate: Mapping[str, Any],
    filters: Mapping[str, Any],
    across: str | None,
    errors: list[str],
) -> set[str] | None:
    if not across:
        return None
    declarations = [aggregate[key] for key in ("levels", "roi_labels") if key in aggregate]
    if across in filters:
        selection = filters[across]
        declarations.append([selection] if isinstance(selection, str) else selection)
    levels = None
    for raw in declarations:
        if not isinstance(raw, Sequence) or isinstance(raw, str) or not raw:
            errors.append(f"Declare {across} levels as a nonempty list.")
            continue
        names = {entity_value(across, item) for item in raw if optional_text(item)}
        if not all(names) or len(names) != len(raw) or (levels is not None and levels != names):
            errors.append(f"Use distinct nonempty {across} levels matching the filters.")
        levels = names
    return levels


def participant_values(
    rows: Sequence[Mapping[str, Any]],
    *,
    label: str,
    errors: list[str],
    value: str | None = None,
    across: str | None = None,
    levels: set[str] | None = None,
    exact_values: bool = False,
) -> list[dict[str, Any]]:
    """Reduce one cell to one value per person, with equal weights for complete levels."""
    distance_column = value if value is not None else "crossnobis"
    if _invalid_pool_axis(across, distance_column):
        errors.append(f"{label} needs an independent repeated dimension for across.")
        return []
    context: dict[str, str] = {}
    if across == "roi_label":
        sources: dict[str, str] = {}
        for row in rows:
            roi, source = row["roi_label"], row.get("roi_source_name", "")
            if sources.setdefault(roi, source) != source:
                errors.append(f"{label} requires one consistent roi_source_name for each ROI.")
                return []
        if any(sources.values()):
            context["roi_sources"] = json.dumps(sources, sort_keys=True)
    for column in CONTEXT:
        if column in (across, "roi_sources") or (column == "roi_source_name" and across == "roi_label"):
            continue
        observed = {row.get(column, "") for row in rows}
        if len(observed) > 1:
            errors.append(f"{label} mixes {column} values. Filter or separate the cells.")
            return []
        if not rows or column not in rows[0]:
            continue
        if not optional_text(rows[0][column]) and column not in (*ENTITIES, *SOURCE_COLUMNS, "cv_unit"):
            errors.append(f"{label} requires a nonempty {column}.")
            return []
        context[column] = rows[0][column]
    by_person: dict[str, dict[str, float | Fraction]] = {}
    for row in rows:
        participant = check_identity(row, label, errors)
        level = optional_text(row.get(across)) if across else ""
        if level is None:
            errors.append(f"{label} needs a nonempty {across} for every participant.")
            return []
        values = by_person.setdefault(participant, {})
        if level in values:
            unit = f"participant and {across} level" if across else "participant"
            errors.append(f"{label} has duplicate rows. Keep one row per {unit}.")
            return []
        raw = row.get(distance_column)
        try:
            number = inference_ratio(raw) if exact_values else finite_number(raw)
        except ValueError:
            number = None
        if number is None:
            errors.append(f"{label} {distance_column} must be finite numeric. Check or rescale the distances.")
            return []
        # Publication already checked the combined subject and audit evidence.
        # Figures and RDMs choose their own value after filtering the shared TSV.
        if value and row.get("context") and row.get("engine_name") == ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1:
            evidence = _evidence(row, "context", label, errors)
            if "crossnobis" in evidence or "run_pair_details" in evidence:
                _check_counts(dict(row), evidence, label, errors, distance=float(number))
        values[level] = number

    if len(by_person) < 2:
        errors.append(f"{label} must have at least two participants.")
        return []
    expected = levels if levels is not None else set(next(iter(by_person.values())))
    if any(values.keys() != expected for values in by_person.values()):
        errors.append(f"{label} requires the same complete set of {across} levels for every participant.")
        return []
    output: list[dict[str, Any]] = []
    for participant, values in by_person.items():
        try:
            if across:
                mean = checked_mean(list(values.values()))
                ratio = ratio_text(mean)
            else:
                mean, ratio = values[""], ""
        except ValueError as exc:
            errors.append(f"{label} within-participant aggregation failed. {exc}")
            return []
        output.append({
            **context,
            "participant_id": participant,
            "crossnobis": mean,
            "pooled_mean_ratio": ratio,
            "pooled_across": across or "",
            "pooled_levels": json.dumps(sorted(values)) if across else "",
            "pooled_row_count": len(values),
            "pooled_roi_count": len(values) if across == "roi_label" else "",
        })
    return output
