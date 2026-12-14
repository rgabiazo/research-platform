"""Participant identity and within-cell checks shared by MVPA exports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re
from typing import Any

from research_platform.utils.text import optional_text

from ._inference import checked_mean
from .manual_crossnobis import ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1


ENTITIES = ("session_id", "task_id", "run_id")
ENTITY_PREFIXES = {"session_id": "ses-", "task_id": "task-", "run_id": "run-", "direction": "dir-"}
SOURCE_COLUMNS = ("direction", "model", "pattern_source_name", "roi_source_name")
ENDPOINTS = ("condition_id_a", "condition_id_b")
COUNT_MINIMUMS = {"feature_count": 1, "cv_unit_count": 2, "observation_count": 4}
COUNTS = tuple(COUNT_MINIMUMS)
METHODS = ("metric", "engine_name", "normalization_method")
MEASUREMENT_CONTEXT = (*ENTITIES, *METHODS, *SOURCE_COLUMNS, "roi_sources")
CONTEXT = (*MEASUREMENT_CONTEXT, "analysis_variant", "family_id", "phase_id", "contrast_id", "roi_label")
POOL_COLUMNS = ("pooled_across", "pooled_levels", "pooled_row_count", "pooled_roi_count", "pooled_mean_ratio")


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
    label = text.removeprefix(prefix)
    if not label or label.startswith(prefix) or any(char.isspace() for char in label):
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


def validate_selection(
    config: Mapping[str, Any], label: str, errors: list[str], *, filters_allowed: bool = True,
) -> None:
    configured_entities(config, errors)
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


def _check_group_key(row: Mapping[str, str], label: str, errors: list[str]) -> None:
    # Runtime distance tables duplicate the declared group_key as flat columns.
    group = _evidence(row, "group_key", label, errors)
    aliases = {"session": "session_id", "task": "task_id", "run": "run_id", "dir": "direction"}
    for key, value in group.items():
        column = aliases.get(key, key)
        if column in ("subject_id", "participant_id"):
            expected = participant_id(row.get(column) or row.get("subject_id") or row.get("participant_id"))
            observed = participant_id(value)
        elif column in (*CONTEXT, "mvpa_set"):
            expected = entity_value(column, row.get(column, ""))
            observed = entity_value(column, value)
        else:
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


def _check_counts(row: dict[str, str], label: str, errors: list[str], *, reported_summary: bool) -> None:
    counts = {column: count(row[column]) for column in COUNTS if column in row}
    context = _evidence(row, "context", label, errors) if not reported_summary else {}
    for column, number in counts.items():
        if column in context and count(context[column]) != number:
            errors.append(f"{label} {column} disagrees with context. Regenerate the distance rows.")
        minimum = COUNT_MINIMUMS[column]
        if number is None or number < minimum or finite_number(number) is None:
            errors.append(f"{label} {column} must be an integer of at least {minimum}.")
        else:
            row[column] = str(number)
    units, observations = counts.get("cv_unit_count"), counts.get("observation_count")
    if row.get("engine_name") == ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1:
        if "n_voxels_used" in context and count(context["n_voxels_used"]) != counts.get("feature_count"):
            errors.append(f"{label} n_voxels_used must match feature_count.")
        if "valid_runs" in context:
            runs = context["valid_runs"]
            if (not isinstance(runs, list) or len(runs) != units
                    or any(not isinstance(run, str) or not entity_value("run_id", run) for run in runs)
                    or len({entity_value("run_id", run) for run in runs}) != units):
                errors.append(f"{label} valid_runs must list one distinct run per CV unit.")
    if units is not None and observations is not None and observations < 2 * units:
        errors.append(f"{label} observation_count must cover both conditions for each CV unit.")


def _check_row(row: dict[str, str], label: str, errors: list[str], *, reported_summary: bool) -> None:
    if row.get("metric") and row["metric"] != "crossnobis":
        errors.append(f"{label} metric must be crossnobis.")
    if not reported_summary:
        for column in METHODS:
            if column in row and not optional_text(row[column]):
                errors.append(f"{label} {column} must be nonempty.")
        _check_group_key(row, label, errors)
    _check_counts(row, label, errors, reported_summary=reported_summary)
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
    _check_pooling(row, label, errors, reported_summary=reported_summary)


def _check_pooling(row: dict[str, str], label: str, errors: list[str], *, reported_summary: bool) -> None:
    across = row.get("pooled_across")
    method = optional_text(row.get("within_participant_aggregation"))
    if not reported_summary:
        repeated = any(row.get(key) and count(row[key]) != 1 for key in (
            "pooled_row_count", "pooled_roi_count", "source_rows_count", "roi_count",
        ))
        if (repeated or across or row.get("pooled_levels") or row.get("pooled_mean_ratio")
                or row.get("roi_labels") or method not in (None, "none")):
            errors.append(f"{label} is already pooled. Supply original unpooled participant distances.")
        return
    if across and (method == "none" or (method == "mean_across_rois" and across != "roi_label")):
        errors.append(f"{label} pooled_across conflicts with within_participant_aggregation.")
    if row.get("pooled_levels") and not across:
        errors.append(f"{label} requires pooled_across when pooled_levels are provided.")
    if across:
        try:
            levels = json.loads(row.get("pooled_levels", ""))
        except (ValueError, RecursionError):
            levels = None
        if not isinstance(levels, list) or not levels or any(not isinstance(item, str) for item in levels):
            errors.append(f"{label} requires a JSON list of pooled_levels for {across}.")
            row["pooled_levels"] = "[]"
            return
        names = {entity_value(across, item) for item in levels}
        for column in ("pooled_row_count", "pooled_roi_count"):
            if row.get(column) and (count(row[column]) != len(names) or (column == "pooled_roi_count" and across != "roi_label")):
                errors.append(f"{label} {column} disagrees with the pooled levels.")
        if not all(names) or len(names) != len(levels) or (row.get(across) and names != {row[across]}):
            errors.append(f"{label} requires distinct pooled_levels consistent with {across}.")
        row["pooled_levels"] = json.dumps(sorted(names))


def read_table(path: Path, errors: list[str], *, reported_summary: bool = False) -> tuple[list[dict[str, str]], tuple[str, ...]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        columns = tuple(reader.fieldnames or ())
        if len(columns) != len(set(columns)):
            errors.append(f"{path.name} has duplicate column names. Regenerate the table.")
            return [], columns
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            errors.append(f"{path.name} contains a row with the wrong number of fields.")
            return [], columns
        for number, row in enumerate(rows, start=2):
            _check_row(row, f"{path.name} row {number}", errors, reported_summary=reported_summary)
        if not reported_summary:
            check_condition_pairs(rows, errors)
        return rows, columns


def participant_id(value: Any) -> str:
    label = (optional_text(value) or "").removeprefix("sub-")
    if not label or label.startswith("sub-") or any(char.isspace() for char in label):
        return ""
    return f"sub-{label}"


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
    value: str = "crossnobis",
    across: str | None = None,
    levels: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Reduce one cell to one value per person, with equal weights for complete levels."""
    if across in ("participant_id", "subject_id", value, "analysis_variant", "family_id", *METHODS, *SOURCE_COLUMNS):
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
        if not optional_text(rows[0][column]) and column not in (*ENTITIES, *SOURCE_COLUMNS):
            errors.append(f"{label} requires a nonempty {column}.")
            return []
        context[column] = rows[0][column]
    by_person: dict[str, dict[str, float]] = {}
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
        number = finite_number(row.get(value))
        if number is None:
            errors.append(f"{label} {value} must be finite numeric. Check or rescale the distances.")
            return []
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
            mean = checked_mean(list(values.values())) if across else values[""]
        except ValueError as exc:
            errors.append(f"{label} within-participant aggregation failed. {exc}")
            return []
        output.append({
            **context,
            "participant_id": participant,
            "crossnobis": mean,
            "pooled_mean_ratio": str(mean) if across else "",
            "pooled_across": across or "",
            "pooled_levels": json.dumps(sorted(values)) if across else "",
            "pooled_row_count": len(values),
            "pooled_roi_count": len(values) if across == "roi_label" else "",
        })
    return output
