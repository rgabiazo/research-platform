from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import csv
import itertools
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from research_platform.utils.hashing import file_sha256 as _sha256
from research_platform.utils.text import optional_text as _optional_text

from ._inference import reject_inference_settings, student_summary, validate_interval
from ._participants import (
    CONTEXT,
    ENDPOINTS,
    POOL_COLUMNS,
    check_entities,
    configured_entities,
    declared_levels,
    filter_rows,
    participant_values,
    read_table,
    validate_selection,
)
from ._path_safety import configured_path_is_unsafe, published_value_contains_local_path_reference, safe_stem, validate_targets
from .contracts import _real_number


SUPPORTED_RDM_KINDS = ("rdm_heatmap",)
SUPPORTED_OUTPUT_FORMATS = ("svg", "pdf", "png")
DEFAULT_INPUT_RELATIVE_PATH = ".research-platform/mvpa/reports/{table_set}/{filename}"
DEFAULT_OUTPUT_RELATIVE_PATH = ".research-platform/mvpa/reports/{rdm_set}/rdms"
DEFAULT_DISTANCE_FILENAME = "{filename_prefix}_desc-SubjectLevelCrossnobisDistances_mvpa.tsv"
MATRIX_FIRST_COLUMN = "condition_id"
LONG_COLUMNS = (
    "rdm_id",
    "condition_a",
    "condition_b",
    "condition_a_label",
    "condition_b_label",
    "group_mean_crossnobis",
    "n",
    "sd",
    "sem",
    "ci_level",
    "ci_method",
    "ci_low",
    "ci_high",
    "source_contrast_id",
    "within_participant_aggregation",
    "aggregation_across",
    "pooled_across",
    "pooled_levels",
    *CONTEXT,
)
SUBJECT_PAIR_COLUMNS = (
    "participant_id",
    "rdm_id",
    "condition_a",
    "condition_b",
    "crossnobis",
    "source_contrast_id",
    *CONTEXT,
    *POOL_COLUMNS,
)


def validate_mvpa_rdm_export_document(document: Mapping[str, Any] | Any) -> list[str]:
    if not isinstance(document, Mapping):
        return ["MVPA RDM export config must contain a mapping."]
    payload = _payload(document)
    errors: list[str] = []
    validate_selection(payload, "mvpa_rdm_export", errors, filters_allowed=False)
    reject_inference_settings(payload, "mvpa_rdm_export", errors)
    rdm_set = _identifier(payload, "name", "id", "rdm_set")
    if rdm_set is None:
        errors.append("mvpa_rdm_export.name must be defined as consistent, trimmed text.")
    elif not _safe_label(rdm_set):
        errors.append("mvpa_rdm_export.name must be a safe label.")

    raw_input = payload.get("input") or payload.get("input_table")
    if raw_input is not None and not isinstance(raw_input, Mapping):
        errors.append("mvpa_rdm_export.input must be a mapping when defined.")
    elif isinstance(raw_input, Mapping):
        _validate_input_config(raw_input, label="mvpa_rdm_export.input", errors=errors)

    outputs = payload.get("outputs", {})
    if outputs is not None and not isinstance(outputs, Mapping):
        errors.append("mvpa_rdm_export.outputs must be a mapping when defined.")
    elif isinstance(outputs, Mapping):
        path = _optional_text(outputs.get("path") or outputs.get("relative_path"))
        if path is not None and configured_path_is_unsafe(path):
            errors.append("mvpa_rdm_export.outputs.path must be relative and stay under its root_ref.")
        root_ref = _optional_text(outputs.get("root_ref"))
        if root_ref is not None and not _safe_label(root_ref):
            errors.append("mvpa_rdm_export.outputs.root_ref must be a safe label.")

    rdms = payload.get("rdms")
    if not isinstance(rdms, Sequence) or isinstance(rdms, (str, bytes, bytearray)) or not rdms:
        errors.append("mvpa_rdm_export.rdms must define at least one RDM mapping.")
    else:
        seen: set[str] = set()
        for index, rdm in enumerate(rdms, start=1):
            if not isinstance(rdm, Mapping):
                errors.append(f"mvpa_rdm_export.rdms[{index}] must be a mapping.")
                continue
            errors.extend(_validate_rdm_mapping(rdm, index=index, seen_ids=seen))
    return errors


def plan_or_execute_mvpa_rdm_export(
    document: Mapping[str, Any],
    *,
    workspace_root: str | Path,
    root_refs: Mapping[str, str | Path],
    execute: bool = False,
) -> dict[str, Any]:
    payload = _payload(document)
    config_errors = validate_mvpa_rdm_export_document(document)
    rdm_set = _optional_text(payload.get("name") or payload.get("id") or payload.get("rdm_set")) or "mvpa_rdm_export"
    workspace = Path(workspace_root).resolve()
    roots = {str(key): Path(value).expanduser().resolve() for key, value in root_refs.items()}
    input_path, input_relative_path, input_errors = _input_table_path(payload, rdm_set=rdm_set, roots=roots)
    output_root, output_relative_root, output_errors = _output_root(payload, rdm_set=rdm_set, roots=roots)
    rdm_targets = {
        _rdm_id(rdm): _rdm_targets(rdm, output_root=output_root, output_relative_root=output_relative_root)
        for rdm in _rdm_mappings(payload)
    }
    errors: list[str] = [*config_errors, *output_errors]
    warnings: list[str] = []
    default_source_rows: list[dict[str, str]] = []
    default_input_columns: tuple[str, ...] = ()
    input_columns: tuple[str, ...] = ()
    if not errors and not input_errors and input_path.is_file():
        default_source_rows, default_input_columns = read_table(input_path, errors)
        input_columns = default_input_columns

    rdm_results: list[dict[str, Any]] = []
    if not errors:
        for rdm in _rdm_mappings(payload):
            rdm_input_path, rdm_input_relative_path, rdm_input_errors = _rdm_input_table_path(
                payload,
                rdm,
                rdm_set=rdm_set,
                roots=roots,
            )
            rdm_input = {
                "relative_path": rdm_input_relative_path,
                "path": rdm_input_path.as_posix(),
                "exists": rdm_input_path.is_file(),
                "row_count": 0,
                "columns": [],
            }
            if rdm_input_errors:
                result = _empty_rdm_result(rdm, targets=rdm_targets[_rdm_id(rdm)], input_table=rdm_input)
                result["status"] = "error" if result["status"] != "disabled" else "disabled"
                result["errors"] = _unique([*result["errors"], *rdm_input_errors])
                rdm_results.append(result)
                errors.extend(result["errors"])
                continue
            if not rdm_input_path.is_file():
                result = _empty_rdm_result(rdm, targets=rdm_targets[_rdm_id(rdm)], input_table=rdm_input)
                if result["status"] != "disabled":
                    result["status"] = "error"
                    result["errors"] = [f"MVPA subject-level table is missing: {rdm_input_relative_path}."]
                    errors.extend(result["errors"])
                rdm_results.append(result)
                continue
            if rdm_input_path == input_path and default_source_rows:
                source_rows = default_source_rows
                input_columns = default_input_columns
            else:
                source_rows, input_columns = read_table(rdm_input_path, errors)
            rdm_input["row_count"] = len(source_rows)
            rdm_input["columns"] = list(input_columns)
            result = _prepare_rdm(
                rdm,
                entities=configured_entities(payload),
                source_rows=source_rows,
                input_columns=input_columns,
                targets=rdm_targets[_rdm_id(rdm)],
                input_table=rdm_input,
            )
            rdm_results.append(result)
            warnings.extend(result["warnings"])
            errors.extend(result["errors"])
    else:
        for rdm in _rdm_mappings(payload):
            targets = rdm_targets[_rdm_id(rdm)]
            rdm_results.append(_empty_rdm_result(rdm, targets=targets))

    if not errors:
        validate_targets(
            (target for result in rdm_results if result.get("status") != "disabled"
             for target in result["outputs"].values()),
            output_root, errors, execute=execute,
        )

    if execute and not errors:
        try:
            plt = _load_matplotlib_pyplot()
        except ImportError as exc:
            errors.append(str(exc))
            plt = None
        if plt is not None:
            for rdm_result in rdm_results:
                if rdm_result["status"] == "disabled":
                    continue
                render_warnings = _render_and_write_rdm(
                    plt,
                    rdm_result,
                    input_relative_path=str(_mapping(rdm_result.get("input_table")).get("relative_path") or input_relative_path),
                    execute=execute,
                )
                rdm_result["layout_warnings"] = _unique([*rdm_result.get("layout_warnings", []), *render_warnings])
                rdm_result["warnings"] = _unique([*rdm_result["warnings"], *render_warnings])
                warnings.extend(render_warnings)
                if rdm_result["layout_warnings"] and bool(_mapping(rdm_result["config"]).get("fail_on_layout_warning")):
                    errors.append(f"RDM {rdm_result['rdm_id']} has layout warning(s).")

    valid = not errors
    return {
        "valid": valid,
        "executed": bool(execute and valid),
        "rdm_set": rdm_set,
        "input_table": {
            "relative_path": input_relative_path,
            "path": input_path.as_posix(),
            "exists": input_path.is_file(),
            "row_count": len(default_source_rows),
            "columns": list(input_columns),
            "errors": input_errors,
        },
        "output_root": {
            "relative_path": output_relative_root,
            "path": output_root.as_posix(),
        },
        "rdms": [
            _public_rdm_result(
                result,
                executed=bool(execute and valid),
                input_relative_path=str(_mapping(result.get("input_table")).get("relative_path") or input_relative_path),
            )
            for result in rdm_results
        ],
        "rdm_count": len(rdm_results),
        "enabled_rdm_count": sum(1 for result in rdm_results if result["status"] != "disabled"),
        "supported_rdm_kinds": list(SUPPORTED_RDM_KINDS),
        "warnings": _unique(warnings),
        "errors": _unique(errors),
    }


def _identifier(config: Mapping[str, Any], *keys: str) -> str | None:
    values = [config[key] for key in keys if key in config]
    for value in values:
        if not isinstance(value, str) or not value or str(value).strip() != value or value != values[0]:
            return None
    return values[0] if values else None


def _validate_rdm_mapping(rdm: Mapping[str, Any], *, index: int, seen_ids: set[str]) -> list[str]:
    errors: list[str] = []
    validate_selection(rdm, f"rdms[{index}]", errors)
    enabled = bool(rdm.get("enabled", True))
    rdm_id = _identifier(rdm, "rdm_id", "id")
    for flag in ("strict_all_pairs", "symmetric", "annotate_cells", "annotation_text_contrast", "fail_on_layout_warning"):
        if flag in rdm and not isinstance(rdm[flag], bool):
            errors.append(f"RDM {rdm_id} {flag} must be true or false, without quotes.")
    message = f"RDM {rdm_id} diagonal_value must be finite and zero."
    try:
        if _real_number(rdm.get("diagonal_value", 0), message=message) != 0:
            errors.append(message)
    except ValueError:
        errors.append(message)
    if rdm_id is None:
        errors.append(f"mvpa_rdm_export.rdms[{index}].rdm_id must be defined as consistent, trimmed text.")
    elif not _safe_label(rdm_id):
        errors.append(f"mvpa_rdm_export.rdms[{index}].rdm_id must be a safe label.")
    elif rdm_id in seen_ids:
        errors.append(f"mvpa_rdm_export.rdms[{index}].rdm_id duplicates {rdm_id!r}.")
    if rdm_id is not None:
        seen_ids.add(rdm_id)
    raw_input = rdm.get("input") or rdm.get("input_table")
    if raw_input is not None and not isinstance(raw_input, Mapping):
        errors.append(f"mvpa_rdm_export.rdms[{index}].input must be a mapping when defined.")
    elif isinstance(raw_input, Mapping):
        _validate_input_config(raw_input, label=f"mvpa_rdm_export.rdms[{index}].input", errors=errors)
    kind = _optional_text(rdm.get("kind"))
    if kind not in SUPPORTED_RDM_KINDS:
        errors.append(f"mvpa_rdm_export.rdms[{index}].kind must be one of: {', '.join(SUPPORTED_RDM_KINDS)}.")
    value_column = _optional_text(rdm.get("value_column")) or "crossnobis"
    if not _safe_column(value_column):
        errors.append(f"mvpa_rdm_export.rdms[{index}].value_column must be a safe column name.")
    output_basename = _optional_text(rdm.get("output_basename"))
    if output_basename is None:
        errors.append(f"mvpa_rdm_export.rdms[{index}].output_basename must be defined.")
    elif not safe_stem(rdm.get("output_basename")):
        errors.append(f"mvpa_rdm_export.rdms[{index}].output_basename must be a filename stem.")
    formats = _output_formats(rdm)
    if len(set(formats)) != len(formats):
        errors.append("rdm.output_formats must contain distinct formats.")
    unknown_formats = sorted(set(formats).difference(SUPPORTED_OUTPUT_FORMATS))
    if unknown_formats:
        errors.append(
            f"mvpa_rdm_export.rdms[{index}].output_formats contains unsupported format(s): "
            f"{', '.join(unknown_formats)}."
        )

    conditions = _condition_mappings(rdm)
    if len(conditions) < 2:
        errors.append(f"mvpa_rdm_export.rdms[{index}].conditions must define at least two conditions.")
    elif len(conditions) != len(rdm["conditions"]):
        errors.append(f"RDM {rdm_id} conditions must contain only mappings.")
    condition_ids: set[str] = set()
    labels: set[str] = set()
    for condition_index, condition in enumerate(conditions, start=1):
        condition_id = _identifier(condition, "condition_id", "id")
        label = _identifier(condition, "label") if "label" in condition else condition_id
        if label is None or label in labels or label == MATRIX_FIRST_COLUMN:
            errors.append(
                f"RDM {rdm_id} requires unique, trimmed, nonempty text labels distinct from {MATRIX_FIRST_COLUMN}."
            )
        else:
            labels.add(label)
        if condition_id is None:
            errors.append(f"RDM {rdm_id} condition {condition_index} requires a consistent, trimmed text condition_id.")
        elif not _safe_label(condition_id):
            errors.append(f"mvpa_rdm_export.rdms[{index}].conditions[{condition_index}].condition_id must be a safe label.")
        elif condition_id in condition_ids:
            errors.append(f"RDM {rdm_id} has a duplicate condition_id {condition_id!r}.")
        else:
            condition_ids.add(condition_id)

    pair_mappings = _pair_mappings(rdm)
    if "pair_mappings" in rdm and "pairs" in rdm and rdm["pairs"] != rdm["pair_mappings"]:
        errors.append(f"RDM {rdm_id} pairs and pair_mappings must agree.")
    raw_pairs = rdm.get("pair_mappings", rdm.get("pairs", ()))
    if (not isinstance(raw_pairs, Sequence) or isinstance(raw_pairs, (str, bytes, bytearray))
            or len(pair_mappings) != len(raw_pairs) or (enabled and not pair_mappings)):
        errors.append(f"RDM {rdm_id} requires a list of condition pair mappings.")
    seen_pairs: set[tuple[str, str]] = set()
    seen_contrasts: set[str] = set()
    for pair_index, pair in enumerate(pair_mappings, start=1):
        contrast_id = _identifier(pair, "contrast_id", "source_contrast_id")
        condition_a = _identifier(pair, "condition_a")
        condition_b = _identifier(pair, "condition_b")
        if contrast_id is None:
            errors.append(f"RDM {rdm_id} pair {pair_index} requires a consistent, trimmed text contrast_id.")
        elif not _safe_label(contrast_id):
            errors.append(f"mvpa_rdm_export.rdms[{index}].pair_mappings[{pair_index}].contrast_id must be a safe label.")
        elif contrast_id in seen_contrasts:
            errors.append(f"mvpa_rdm_export.rdms[{index}].pair_mappings[{pair_index}].contrast_id duplicates {contrast_id!r}.")
        if contrast_id is not None:
            seen_contrasts.add(contrast_id)
        for key, value in (("condition_a", condition_a), ("condition_b", condition_b)):
            if value is None:
                errors.append(f"RDM {rdm_id} pair {pair_index} requires a trimmed text {key}.")
            elif value not in condition_ids:
                errors.append(
                    f"mvpa_rdm_export.rdms[{index}].pair_mappings[{pair_index}].{key} "
                    f"{value!r} is not defined in conditions."
                )
        if condition_a and condition_b:
            if condition_a == condition_b:
                errors.append(f"mvpa_rdm_export.rdms[{index}].pair_mappings[{pair_index}] must map two different conditions.")
            pair_key = _pair_key(condition_a, condition_b)
            if pair_key in seen_pairs:
                errors.append(
                    f"mvpa_rdm_export.rdms[{index}].pair_mappings[{pair_index}] duplicates pair "
                    f"{pair_key[0]!r}/{pair_key[1]!r}."
                )
            seen_pairs.add(pair_key)

    if enabled and bool(rdm.get("strict_all_pairs", True)) and len(conditions) >= 2:
        missing_pairs = sorted(_required_pair_keys(tuple(condition_ids)).difference(seen_pairs))
        if missing_pairs:
            formatted = ", ".join(f"{a}/{b}" for a, b in missing_pairs)
            errors.append(f"mvpa_rdm_export.rdms[{index}] strict_all_pairs is missing pair mapping(s): {formatted}.")

    aggregate = _mapping(rdm.get("aggregate_within_participant"))
    if rdm.get("aggregate_within_participant") is not None and not isinstance(rdm["aggregate_within_participant"], Mapping):
        errors.append(f"RDM {rdm_id} aggregate_within_participant must be a mapping.")
    if aggregate:
        validate_selection(aggregate, "aggregate_within_participant", errors, filters_allowed=False)
        method = _optional_text(aggregate.get("method")) or "mean"
        if method != "mean":
            errors.append(f"mvpa_rdm_export.rdms[{index}].aggregate_within_participant.method must be mean.")
        if bool(aggregate.get("enabled", False)):
            across = _optional_text(aggregate.get("across"))
            group_by = _text_sequence(aggregate.get("group_by"))
            if "group_by" in aggregate and ("participant_id" not in group_by or across in group_by):
                errors.append(f"RDM {rdm_id} group_by must include participant_id and exclude across.")
            if not across or not _safe_column(across) or across == "contrast_id":
                errors.append(f"mvpa_rdm_export.rdms[{index}].aggregate_within_participant.across must be a safe column name.")

    if not isinstance(rdm.get("group_summary", {}), Mapping):
        errors.append(f"RDM {rdm_id} group_summary must be a mapping.")
    group_summary = _mapping(rdm.get("group_summary"))
    reject_inference_settings(rdm, f"RDM {rdm_id}", errors)
    reject_inference_settings(aggregate, "aggregate_within_participant", errors)
    if "statistics" in group_summary or "fdr_by" in group_summary:
        errors.append(f"RDM {rdm_id} group_summary does not support statistics or fdr_by.")
    validate_interval(group_summary, f"RDM {rdm_id} group_summary", errors)
    validate_selection(group_summary, "group_summary", errors, filters_allowed=False)
    method = group_summary.get("method", "mean")
    if method != "mean":
        errors.append(f"mvpa_rdm_export.rdms[{index}].group_summary.method must be mean.")
    return errors


def _validate_input_config(config: Mapping[str, Any], *, label: str, errors: list[str]) -> None:
    path = _optional_text(config.get("path") or config.get("relative_path"))
    if path is not None and configured_path_is_unsafe(path):
        errors.append(f"{label}.path must be relative and stay under its root_ref.")
    root_ref = _optional_text(config.get("root_ref"))
    if root_ref is not None and not _safe_label(root_ref):
        errors.append(f"{label}.root_ref must be a safe label.")
    table_set = _optional_text(config.get("table_set"))
    if table_set is not None and not _safe_label(table_set):
        errors.append(f"{label}.table_set must be a safe label.")
    filename = _optional_text(config.get("filename"))
    if filename is not None and (configured_path_is_unsafe(filename) or "/" in filename or "\\" in filename):
        errors.append(f"{label}.filename must be a filename, not a path.")


def _payload(document: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = document.get("mvpa_rdm_export") or document.get("mvpa_rdm_set") or document
    return payload if isinstance(payload, Mapping) else {}


def _input_config(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    config = payload.get("input") or payload.get("input_table") or {}
    return config if isinstance(config, Mapping) else {}


def _input_config_for_rdm(payload: Mapping[str, Any], rdm: Mapping[str, Any]) -> Mapping[str, Any]:
    merged = dict(_input_config(payload))
    rdm_input = _input_config(rdm)
    if rdm_input:
        merged.update(rdm_input)
    return merged


def _rdm_mappings(payload: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    rdms = payload.get("rdms")
    if not isinstance(rdms, Sequence) or isinstance(rdms, (str, bytes, bytearray)):
        return ()
    return tuple(rdm for rdm in rdms if isinstance(rdm, Mapping))


def _condition_mappings(rdm: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    conditions = rdm.get("conditions")
    if not isinstance(conditions, Sequence) or isinstance(conditions, (str, bytes, bytearray)):
        return ()
    return tuple(condition for condition in conditions if isinstance(condition, Mapping))


def _pair_mappings(rdm: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    pairs = rdm.get("pair_mappings") or rdm.get("pairs")
    if not isinstance(pairs, Sequence) or isinstance(pairs, (str, bytes, bytearray)):
        return ()
    return tuple(pair for pair in pairs if isinstance(pair, Mapping))


def _input_table_path(
    payload: Mapping[str, Any],
    *,
    rdm_set: str,
    roots: Mapping[str, Path],
) -> tuple[Path, str, list[str]]:
    config = _input_config(payload)
    return _input_table_path_from_config(config, payload=payload, rdm_set=rdm_set, roots=roots, label="mvpa_rdm_export.input")


def _rdm_input_table_path(
    payload: Mapping[str, Any],
    rdm: Mapping[str, Any],
    *,
    rdm_set: str,
    roots: Mapping[str, Path],
) -> tuple[Path, str, list[str]]:
    config = _input_config_for_rdm(payload, rdm)
    label = f"mvpa_rdm_export.rdms.{_rdm_id(rdm)}.input"
    return _input_table_path_from_config(config, payload=payload, rdm_set=rdm_set, roots=roots, label=label)


def _input_table_path_from_config(
    config: Mapping[str, Any],
    *,
    payload: Mapping[str, Any],
    rdm_set: str,
    roots: Mapping[str, Path],
    label: str,
) -> tuple[Path, str, list[str]]:
    root_ref = _optional_text(config.get("root_ref")) or "artifact_root"
    table_set = _optional_text(config.get("table_set")) or rdm_set
    filename_prefix = _optional_text(config.get("filename_prefix")) or _filename_prefix(payload)
    default_filename = DEFAULT_DISTANCE_FILENAME.format(filename_prefix=filename_prefix)
    filename = _optional_text(config.get("filename")) or default_filename
    relative_template = _optional_text(config.get("path") or config.get("relative_path")) or DEFAULT_INPUT_RELATIVE_PATH
    errors: list[str] = []
    if root_ref not in roots:
        errors.append(f"{label}.root_ref {root_ref!r} is not a known root_ref.")
        root = Path(".").resolve()
    else:
        root = roots[root_ref]
    if configured_path_is_unsafe(relative_template):
        errors.append(f"{label}.path must be relative and stay under its root_ref.")
        relative_path = DEFAULT_INPUT_RELATIVE_PATH.format(table_set=table_set, filename=filename)
    else:
        relative_path = _render_template(
            relative_template,
            rdm_set=rdm_set,
            table_set=table_set,
            filename=filename,
            filename_prefix=filename_prefix,
        )
    return (root / relative_path).resolve(), relative_path, errors


def _output_root(
    payload: Mapping[str, Any],
    *,
    rdm_set: str,
    roots: Mapping[str, Path],
) -> tuple[Path, str, list[str]]:
    outputs = _mapping(payload.get("outputs"))
    root_ref = _optional_text(outputs.get("root_ref")) or "artifact_root"
    relative_template = _optional_text(outputs.get("path") or outputs.get("relative_path")) or DEFAULT_OUTPUT_RELATIVE_PATH
    errors: list[str] = []
    if root_ref not in roots:
        errors.append(f"mvpa_rdm_export.outputs.root_ref {root_ref!r} is not a known root_ref.")
        root = Path(".").resolve()
    else:
        root = roots[root_ref]
    if configured_path_is_unsafe(relative_template):
        errors.append("mvpa_rdm_export.outputs.path must be relative and stay under its root_ref.")
        relative_path = DEFAULT_OUTPUT_RELATIVE_PATH.format(rdm_set=rdm_set)
    else:
        relative_path = _render_template(relative_template, rdm_set=rdm_set)
    destination = (root / relative_path).resolve()
    if not destination.is_relative_to(root):
        errors.append("The output directory resolves outside root_ref.")
    return destination, relative_path, errors


def _rdm_targets(
    rdm: Mapping[str, Any],
    *,
    output_root: Path,
    output_relative_root: str,
) -> dict[str, dict[str, Any]]:
    basename = _optional_text(rdm.get("output_basename")) or _rdm_id(rdm)
    files: OrderedDict[str, str] = OrderedDict()
    for output_format in _output_formats(rdm):
        files[f"figure_{output_format}"] = f"{basename}.{output_format}"
    files["matrix_tsv"] = f"{basename}_matrix.tsv"
    files["long_tsv"] = f"{basename}_long.tsv"
    files["subject_pairs_tsv"] = f"{basename}_subject-pairs.tsv"
    files["summary_tsv"] = f"{basename}_summary.tsv"
    files["manifest_json"] = f"{basename}_manifest.json"
    return {
        key: {
            "path": output_root / filename,
            "relative_path": f"{output_relative_root}/{filename}",
            "filename": filename,
        }
        for key, filename in files.items()
    }


def _prepare_rdm(
    rdm: Mapping[str, Any],
    *,
    entities: Mapping[str, Any],
    source_rows: Sequence[Mapping[str, Any]],
    input_columns: Sequence[str],
    targets: Mapping[str, Mapping[str, Any]],
    input_table: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not bool(rdm.get("enabled", True)):
        return _rdm_result(
            rdm,
            targets=targets,
            input_table=input_table,
            status="disabled",
            matrix_rows=[],
            long_rows=[],
            subject_pair_rows=[],
            summary_rows=[],
            warnings=[],
            errors=[],
        )
    rdm_id = _rdm_id(rdm)
    warnings: list[str] = []
    errors: list[str] = []
    required_columns = _required_columns(rdm)
    missing_columns = sorted(required_columns.difference(input_columns))
    if missing_columns:
        errors.append(f"RDM {rdm_id} input table is missing required column(s): {', '.join(missing_columns)}.")
        return _rdm_result(
            rdm,
            targets=targets,
            input_table=input_table,
            status="error",
            matrix_rows=[],
            long_rows=[],
            subject_pair_rows=[],
            summary_rows=[],
            warnings=warnings,
            errors=errors,
        )

    filtered_rows = filter_rows(source_rows, _mapping(rdm.get("filters")))
    check_entities(filtered_rows, entities, f"RDM {rdm_id}", errors, basename=str(rdm["output_basename"]))
    check_entities(filtered_rows, configured_entities(rdm), f"RDM {rdm_id}", errors)
    if any("rdm_id" in row and row["rdm_id"] != rdm_id for row in filtered_rows):
        errors.append(f"Selected rows do not match rdm_id {rdm_id!r}. Check filters.")
    if not filtered_rows:
        errors.append(f"RDM {rdm_id} has no rows after filters.")

    conditions = _condition_records(rdm)
    pair_records = _pair_records(rdm, conditions)
    subject_pair_rows = _subject_pair_rows(rdm, filtered_rows, pair_records=pair_records, errors=errors)
    long_rows, support = _long_summary_rows(
        rdm, subject_pair_rows=subject_pair_rows, pair_records=pair_records, conditions=conditions, errors=errors,
    )
    if support == "pair_specific":
        warnings.append(
            f"RDM {rdm_id} uses different participants across pairs. "
            "Each mean uses all participants for that pair. Check the subject-pairs table before comparing cells."
        )
    for row in subject_pair_rows:
        row["crossnobis"] = float(row["crossnobis"])
    matrix_rows = _matrix_rows(rdm, long_rows=long_rows, conditions=conditions)
    if published_value_contains_local_path_reference([*matrix_rows, *long_rows, *subject_pair_rows]):
        errors.append(f"RDM {rdm_id} export rows contain an absolute local path.")
    return _rdm_result(
        rdm,
        targets=targets,
        input_table=input_table,
        status="planned" if not errors else "error",
        matrix_rows=matrix_rows,
        long_rows=long_rows,
        subject_pair_rows=subject_pair_rows,
        summary_rows=long_rows,
        participant_support=support,
        warnings=warnings,
        errors=errors,
    )


def _required_columns(rdm: Mapping[str, Any]) -> set[str]:
    columns = {"participant_id", "contrast_id", _value_column(rdm)}
    columns.update(str(column) for column in _mapping(rdm.get("filters")).keys())
    aggregate = _mapping(rdm.get("aggregate_within_participant"))
    across = _optional_text(aggregate.get("across"))
    if bool(aggregate.get("enabled", False)) and across:
        columns.add(across)
        columns.update(_text_sequence(aggregate.get("group_by")))
    return {column for column in columns if column}


def _condition_records(rdm: Mapping[str, Any]) -> OrderedDict[str, dict[str, str]]:
    records: OrderedDict[str, dict[str, str]] = OrderedDict()
    for condition in _condition_mappings(rdm):
        condition_id = str(condition.get("condition_id") or condition.get("id") or "")
        records[condition_id] = {
            "condition_id": condition_id,
            "label": _optional_text(condition.get("label")) or condition_id,
        }
    return records


def _pair_records(
    rdm: Mapping[str, Any],
    conditions: Mapping[str, Mapping[str, str]],
) -> OrderedDict[tuple[str, str], dict[str, str]]:
    records: OrderedDict[tuple[str, str], dict[str, str]] = OrderedDict()
    for pair in _pair_mappings(rdm):
        condition_a = str(pair.get("condition_a") or "")
        condition_b = str(pair.get("condition_b") or "")
        pair_key = _pair_key(condition_a, condition_b)
        records[pair_key] = {
            "condition_a": condition_a,
            "condition_b": condition_b,
            "condition_a_label": conditions.get(condition_a, {}).get("label", condition_a),
            "condition_b_label": conditions.get(condition_b, {}).get("label", condition_b),
            "source_contrast_id": str(pair.get("contrast_id") or pair.get("source_contrast_id") or ""),
        }
    return records


def _subject_pair_rows(
    rdm: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    pair_records: Mapping[tuple[str, str], Mapping[str, str]],
    errors: list[str],
) -> list[dict[str, Any]]:
    rdm_id = _rdm_id(rdm)
    aggregate = _mapping(rdm.get("aggregate_within_participant"))
    across = _optional_text(aggregate.get("across")) if aggregate.get("enabled", False) else None
    levels = declared_levels(aggregate, _mapping(rdm.get("filters")), across, errors)
    for column in _text_sequence(aggregate.get("group_by")) if across else ():
        if column in ("participant_id", "subject_id", "contrast_id", "condition_pair_id", *ENDPOINTS):
            continue
        if len({row[column] for row in rows}) > 1:
            errors.append(f"RDM {rdm_id} contains multiple {column} groups. Filter or separate the matrices.")
    cells: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        cells.setdefault(row["contrast_id"], []).append(row)

    output: list[dict[str, Any]] = []
    for pair in pair_records.values():
        contrast = pair["source_contrast_id"]
        cell = cells.pop(contrast, [])
        label = f"RDM {rdm_id} pair {pair['condition_a']!r}/{pair['condition_b']!r}"
        expected = {pair["condition_a"], pair["condition_b"]}
        if any(row.get("condition_id_a") and {row.get(key) for key in ENDPOINTS} != expected for row in cell):
            errors.append(f"{label} disagrees with the supplied condition endpoints. Check pair_mappings.")
            continue
        participants = participant_values(
            cell, label=label, errors=errors, value=_value_column(rdm), across=across, levels=levels,
        )
        for participant in participants:
            output.append({
                **participant,
                "rdm_id": rdm_id,
                "condition_a": pair["condition_a"],
                "condition_b": pair["condition_b"],
                "source_contrast_id": contrast,
            })
    if cells:
        errors.append(f"RDM {rdm_id} has filtered rows with unmapped contrast_id(s). Check filters and pair_mappings.")
    return output


def _long_summary_rows(
    rdm: Mapping[str, Any],
    *,
    subject_pair_rows: Sequence[Mapping[str, Any]],
    pair_records: Mapping[tuple[str, str], Mapping[str, str]],
    conditions: Mapping[str, Mapping[str, str]],
    errors: list[str],
) -> tuple[list[dict[str, Any]], str | None]:
    rdm_id = _rdm_id(rdm)
    ci_level = _mapping(rdm.get("group_summary")).get("ci_level", 0.95)
    rows_by_pair: OrderedDict[tuple[str, str], list[Mapping[str, Any]]] = OrderedDict()
    for pair_key in _ordered_pair_keys(conditions):
        if pair_key in pair_records:
            rows_by_pair[pair_key] = []
    for row in subject_pair_rows:
        pair_key = _pair_key(str(row["condition_a"]), str(row["condition_b"]))
        rows_by_pair.setdefault(pair_key, []).append(row)
    summaries: list[dict[str, Any]] = []
    first_roster = None
    support = None
    for pair_key, rows in rows_by_pair.items():
        if not rows:
            continue
        participants = {str(row["participant_id"]) for row in rows if row.get("participant_id")}
        if len(participants) < 2:
            errors.append(f"RDM {rdm_id} pair {pair_key[0]!r}/{pair_key[1]!r} must have at least two participants.")
            continue
        if first_roster is None:
            first_roster = participants
            support = "common"
        elif first_roster != participants:
            support = "pair_specific"
        values = [row["crossnobis"] for row in rows]
        pair = pair_records[pair_key]
        try:
            summary = student_summary(values, ci_level)
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            errors.append(f"RDM {rdm_id} pair {pair_key} cannot compute a Student t interval. {exc}")
            continue
        summaries.append(
            {
                "rdm_id": rdm_id,
                "condition_a": pair["condition_a"],
                "condition_b": pair["condition_b"],
                "condition_a_label": pair["condition_a_label"],
                "condition_b_label": pair["condition_b_label"],
                **{column: rows[0].get(column, "") for column in (*CONTEXT, "pooled_across", "pooled_levels")},
                "within_participant_aggregation": "mean" if rows[0]["pooled_across"] else "none",
                "aggregation_across": "participant",
                "group_mean_crossnobis": summary.pop("mean"),
                "n": len(values),
                **summary,
                "source_contrast_id": pair["source_contrast_id"],
            }
        )
    for column in (*CONTEXT, "pooled_across", "pooled_levels"):
        if column != "contrast_id" and len({row[column] for row in summaries}) > 1:
            errors.append(f"RDM {rdm_id} mixes {column} across pairs. Filter or separate the matrices.")
    return summaries, support


def _matrix_rows(
    rdm: Mapping[str, Any],
    *,
    long_rows: Sequence[Mapping[str, Any]],
    conditions: Mapping[str, Mapping[str, str]],
) -> list[dict[str, Any]]:
    labels = {condition_id: record["label"] for condition_id, record in conditions.items()}
    matrix: dict[str, dict[str, Any]] = {}
    for condition, label in labels.items():
        row: dict[str, Any] = {MATRIX_FIRST_COLUMN: condition, **dict.fromkeys(labels.values(), "")}
        row[label] = 0.0
        matrix[condition] = row
    for row in long_rows:
        a, b = row["condition_a"], row["condition_b"]
        matrix[a][labels[b]] = row["group_mean_crossnobis"]
        if rdm.get("symmetric", True):
            matrix[b][labels[a]] = row["group_mean_crossnobis"]
    return list(matrix.values())


def _render_and_write_rdm(
    plt: Any,
    rdm_result: dict[str, Any],
    *,
    input_relative_path: str,
    execute: bool,
) -> list[str]:
    rdm = rdm_result["config"]
    targets = rdm_result["outputs"]
    fig, ax, annotations = _draw_rdm_heatmap(plt, rdm, matrix_rows=rdm_result["matrix_rows"], long_rows=rdm_result["long_rows"])
    layout_warnings = _layout_warnings(fig, ax, annotations=annotations, rdm=rdm)
    dpi = int(_number_or_default(rdm.get("dpi"), 300))
    matrix_columns = _matrix_columns(rdm_result["matrix_rows"])
    try:
        for output_format in _output_formats(rdm):
            target = Path(targets[f"figure_{output_format}"]["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(target, format=output_format, dpi=dpi)
        _write_tsv_atomic(Path(targets["matrix_tsv"]["path"]), rdm_result["matrix_rows"], matrix_columns)
        _write_tsv_atomic(Path(targets["long_tsv"]["path"]), rdm_result["long_rows"], LONG_COLUMNS)
        _write_tsv_atomic(Path(targets["subject_pairs_tsv"]["path"]), rdm_result["subject_pair_rows"], SUBJECT_PAIR_COLUMNS)
        _write_tsv_atomic(Path(targets["summary_tsv"]["path"]), rdm_result["summary_rows"], LONG_COLUMNS)
        manifest = _rdm_manifest(
            rdm_result,
            input_relative_path=input_relative_path,
            layout_warnings=layout_warnings,
            executed=execute,
        )
        _write_text_atomic(Path(targets["manifest_json"]["path"]), json.dumps(_json_safe(manifest), indent=2, sort_keys=True) + "\n")
    finally:
        plt.close(fig)
    return layout_warnings


def _draw_rdm_heatmap(
    plt: Any,
    rdm: Mapping[str, Any],
    *,
    matrix_rows: Sequence[Mapping[str, Any]],
    long_rows: Sequence[Mapping[str, Any]],
) -> tuple[Any, Any, list[Any]]:
    del long_rows
    conditions = _condition_records(rdm)
    labels = [conditions[condition_id]["label"] for condition_id in conditions]
    values: list[list[float]] = []
    for row in matrix_rows:
        values.append([_matrix_float(row.get(label, math.nan)) for label in labels])
    size_config = _mapping(rdm.get("figure_size")) or _mapping(rdm.get("layout"))
    width = float(_number_or_default(size_config.get("width_inches"), max(4.8, len(labels) * 1.25 + 2.4)))
    height = float(_number_or_default(size_config.get("height_inches"), max(4.4, len(labels) * 1.05 + 1.8)))
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
    layout_engine = fig.get_layout_engine()
    if layout_engine is not None and hasattr(layout_engine, "set"):
        layout_engine.set(
            w_pad=float(_number_or_default(rdm.get("layout_w_pad"), 0.28)),
            h_pad=float(_number_or_default(rdm.get("layout_h_pad"), 0.24)),
            wspace=float(_number_or_default(rdm.get("layout_wspace"), 0.03)),
            hspace=float(_number_or_default(rdm.get("layout_hspace"), 0.03)),
        )
    cmap = str(rdm.get("cmap") or "viridis")
    vmin = _optional_number(rdm.get("vmin"))
    vmax = _optional_number(rdm.get("vmax"))
    image = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax)
    colorbar = fig.colorbar(
        image,
        ax=ax,
        shrink=float(_number_or_default(rdm.get("colorbar_shrink"), 0.80)),
        pad=float(_number_or_default(rdm.get("colorbar_pad"), 0.08)),
    )
    colorbar.set_label(str(rdm.get("colorbar_label") or _value_column(rdm)))
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    rotation = int(_number_or_default(rdm.get("x_tick_rotation"), 35 if max((len(label) for label in labels), default=0) > 14 else 0))
    ax.set_xticklabels(labels, rotation=rotation, ha="right" if rotation else "center")
    ax.set_yticklabels(labels)
    ax.set_title(
        str(rdm.get("title") or _rdm_id(rdm)),
        pad=float(_number_or_default(rdm.get("title_pad"), 14)),
        fontsize=float(_number_or_default(rdm.get("title_fontsize"), 11)),
    )
    annotations: list[Any] = []
    if bool(rdm.get("annotate_cells", True)):
        decimals = int(_number_or_default(rdm.get("annotation_decimals"), 3))
        for y_index, row_values in enumerate(values):
            for x_index, value in enumerate(row_values):
                text_color = _annotation_text_color(value, image=image, rdm=rdm)
                text = "" if not math.isfinite(value) else f"{value:.{decimals}f}"
                annotations.append(ax.text(x_index, y_index, text, ha="center", va="center", color=text_color, fontsize=8))
    ax.tick_params(axis="both", pad=2.0)
    return fig, ax, annotations


def _layout_warnings(fig: Any, ax: Any, *, annotations: Sequence[Any], rdm: Mapping[str, Any]) -> list[str]:
    warnings: list[str] = []
    qc = _mapping(rdm.get("layout_qc"))
    max_title_chars = int(_number_or_default(qc.get("max_title_chars"), 120))
    title = _optional_text(rdm.get("title"))
    if title and len(title) > max_title_chars:
        warnings.append(f"title exceeds {max_title_chars} characters.")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.bbox
    text_artists = [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels(), *annotations]
    for artist in text_artists:
        text = _optional_text(artist.get_text()) if hasattr(artist, "get_text") else None
        if text is None:
            continue
        bbox = artist.get_window_extent(renderer=renderer)
        if bbox.x0 < fig_bbox.x0 or bbox.x1 > fig_bbox.x1 or bbox.y0 < fig_bbox.y0 or bbox.y1 > fig_bbox.y1:
            warnings.append(f"text artist is outside figure bounds: {text[:40]}.")
    return _unique(warnings)


def _rdm_result(
    rdm: Mapping[str, Any],
    *,
    targets: Mapping[str, Mapping[str, Any]],
    input_table: Mapping[str, Any] | None = None,
    status: str,
    matrix_rows: list[dict[str, Any]],
    long_rows: Sequence[Mapping[str, Any]],
    subject_pair_rows: Sequence[Mapping[str, Any]],
    summary_rows: Sequence[Mapping[str, Any]],
    warnings: Sequence[str],
    errors: Sequence[str],
    participant_support: str | None = None,
) -> dict[str, Any]:
    return {
        "participant_support": participant_support,
        "rdm_id": _rdm_id(rdm),
        "kind": str(rdm.get("kind") or ""),
        "enabled": bool(rdm.get("enabled", True)),
        "status": status,
        "disabled_reason": _optional_text(rdm.get("disabled_reason")) if not bool(rdm.get("enabled", True)) else None,
        "config": dict(rdm),
        "input_table": dict(input_table or {}),
        "outputs": _json_targets(targets, executed=False, status="disabled" if status == "disabled" else "planned"),
        "matrix_rows": matrix_rows,
        "long_rows": [dict(row) for row in long_rows],
        "subject_pair_rows": [dict(row) for row in subject_pair_rows],
        "summary_rows": [dict(row) for row in summary_rows],
        "row_counts": {
            "matrix": len(matrix_rows),
            "long": len(long_rows),
            "subject_pairs": len(subject_pair_rows),
            "summary": len(summary_rows),
        },
        "layout_warnings": [],
        "warnings": _unique(warnings),
        "errors": _unique(errors),
    }


def _empty_rdm_result(
    rdm: Mapping[str, Any],
    *,
    targets: Mapping[str, Mapping[str, Any]],
    input_table: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not bool(rdm.get("enabled", True)):
        return _rdm_result(
            rdm,
            targets=targets,
            input_table=input_table,
            status="disabled",
            matrix_rows=[],
            long_rows=[],
            subject_pair_rows=[],
            summary_rows=[],
            warnings=[],
            errors=[],
        )
    return _rdm_result(
        rdm,
        targets=targets,
        input_table=input_table,
        status="planned",
        matrix_rows=[],
        long_rows=[],
        subject_pair_rows=[],
        summary_rows=[],
        warnings=[],
        errors=[],
    )


def _public_rdm_result(result: Mapping[str, Any], *, executed: bool, input_relative_path: str) -> dict[str, Any]:
    public = {key: value for key, value in result.items() if key not in {"config"}}
    output_status = "disabled" if result["status"] == "disabled" else ("written" if executed else "planned")
    public["outputs"] = {
        key: {**dict(value), "status": output_status, "executed": bool(executed and result["status"] != "disabled")}
        for key, value in result["outputs"].items()
    }
    public["manifest"] = _rdm_manifest(
        result,
        input_relative_path=input_relative_path,
        layout_warnings=result.get("layout_warnings", []),
        executed=bool(executed and result["status"] != "disabled"),
    )
    return public


def _rdm_manifest(
    rdm_result: Mapping[str, Any],
    *,
    input_relative_path: str,
    layout_warnings: Sequence[str],
    executed: bool,
) -> dict[str, Any]:
    outputs = {
        key: {"relative_path": value["relative_path"], "filename": value["filename"]}
        for key, value in rdm_result["outputs"].items()
    }
    output_hashes = {
        key: _sha256(Path(value["path"]))
        for key, value in rdm_result["outputs"].items()
        if executed and Path(value["path"]).is_file()
    }
    conditions = _condition_records(_mapping(rdm_result.get("config")))
    return {
        "schema_version": "research_platform.analysis.mvpa.rdm_export.v1",
        "rdm_id": rdm_result["rdm_id"],
        "kind": rdm_result["kind"],
        "enabled": rdm_result["enabled"],
        "status": rdm_result["status"],
        "executed": executed,
        "input_table_relpath": input_relative_path,
        "outputs": outputs,
        "output_hashes": output_hashes,
        "row_counts": rdm_result["row_counts"],
        "condition_count": len(conditions),
        "conditions": list(conditions.values()),
        "pair_count": len(rdm_result["long_rows"]),
        "participant_support": rdm_result["participant_support"],
        "symmetric": _mapping(rdm_result.get("config")).get("symmetric", True),
        "strict_all_pairs": bool(_mapping(rdm_result.get("config")).get("strict_all_pairs", True)),
        "aggregation_within_participant_only": True,
        "matrix_columns": _matrix_columns(rdm_result["matrix_rows"]),
        "long_columns": list(LONG_COLUMNS),
        "subject_pair_columns": list(SUBJECT_PAIR_COLUMNS),
        "summary_columns": list(LONG_COLUMNS),
        "layout_qc": {
            "warnings": list(layout_warnings),
            "status": "warning" if layout_warnings else "ok",
        },
        "editable_text_settings": {
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        },
        "absolute_source_paths_excluded": True,
        "warnings": _unique([*rdm_result["warnings"], *layout_warnings]),
        "errors": rdm_result["errors"],
        "disabled_reason": rdm_result.get("disabled_reason"),
    }


def _json_targets(targets: Mapping[str, Mapping[str, Any]], *, executed: bool, status: str | None = None) -> dict[str, dict[str, Any]]:
    resolved_status = status or ("written" if executed else "planned")
    return {
        key: {
            "relative_path": str(target["relative_path"]),
            "path": Path(target["path"]).as_posix(),
            "filename": str(target["filename"]),
            "status": resolved_status,
            "executed": executed,
        }
        for key, target in targets.items()
    }


def _load_matplotlib_pyplot() -> Any:
    try:
        import matplotlib
    except ImportError as exc:
        raise ImportError(
            "MVPA RDM exports require matplotlib. Install it locally with: uv add matplotlib "
            "or run with: uv run --with matplotlib ..."
        ) from exc
    matplotlib.use("Agg", force=True)
    matplotlib.rcParams["svg.fonttype"] = "none"
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.pyplot as plt

    return plt


def _write_tsv_atomic(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
        tmp_path = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=list(columns), delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _format_cell(row.get(column)) for column in columns})
    os.replace(tmp_path, path)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        tmp_path = Path(handle.name)
        handle.write(text)
    os.replace(tmp_path, path)


def _output_formats(rdm: Mapping[str, Any]) -> tuple[str, ...]:
    values = _text_sequence(rdm.get("output_formats"))
    return tuple(value.lower().lstrip(".") for value in values) or SUPPORTED_OUTPUT_FORMATS


def _rdm_id(rdm: Mapping[str, Any]) -> str:
    return str(rdm.get("rdm_id") or rdm.get("id") or "rdm")


def _filename_prefix(payload: Mapping[str, Any]) -> str:
    input_config = _input_config(payload)
    configured = _optional_text(input_config.get("filename_prefix"))
    if configured:
        return configured
    entities = _mapping(payload.get("entities"))
    session = _optional_text(entities.get("session_id") or entities.get("session"))
    task = _optional_text(entities.get("task_id") or entities.get("task"))
    pieces: list[str] = []
    if session:
        pieces.append(session)
    if task:
        pieces.append(f"task-{task.removeprefix('task-')}")
    return "_".join(pieces) if pieces else "desc-Crossnobis"


def _value_column(rdm: Mapping[str, Any]) -> str:
    return _optional_text(rdm.get("value_column")) or "crossnobis"


def _pair_key(condition_a: str, condition_b: str) -> tuple[str, str]:
    return tuple(sorted((condition_a, condition_b)))  # type: ignore[return-value]


def _required_pair_keys(condition_ids: Sequence[str]) -> set[tuple[str, str]]:
    return {_pair_key(a, b) for a, b in itertools.combinations(condition_ids, 2)}


def _ordered_pair_keys(conditions: Mapping[str, Mapping[str, str]]) -> list[tuple[str, str]]:
    return [_pair_key(a, b) for a, b in itertools.combinations(list(conditions), 2)]


def _format_pairs(pairs: Sequence[tuple[str, str]]) -> str:
    return ", ".join(f"{a}/{b}" for a, b in pairs)


def _matrix_columns(matrix_rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    if not matrix_rows:
        return (MATRIX_FIRST_COLUMN,)
    return tuple(matrix_rows[0].keys())


def _annotation_text_color(value: float, *, image: Any, rdm: Mapping[str, Any]) -> str:
    configured = _optional_text(rdm.get("annotation_text_color"))
    if configured is None and not bool(rdm.get("annotation_text_contrast", True)):
        configured = "#111827"
    mode = (configured or "auto").lower()
    if mode in {"light", "white"}:
        return "#ffffff"
    if mode in {"dark", "black"}:
        return "#111827"
    if mode != "auto":
        return configured or "#111827"
    if not math.isfinite(value):
        return "#111827"
    rgba = image.cmap(image.norm(value))
    threshold = float(_number_or_default(rdm.get("annotation_luminance_threshold"), 0.52))
    return _annotation_text_color_for_rgba(rgba, threshold=threshold)


def _annotation_text_color_for_rgba(rgba: Sequence[float], *, threshold: float = 0.52) -> str:
    red, green, blue = (float(rgba[index]) for index in range(3))
    luminance = _relative_luminance(red, green, blue)
    return "#111827" if luminance >= threshold else "#ffffff"


def _relative_luminance(red: float, green: float, blue: float) -> float:
    def channel(value: float) -> float:
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    return 0.2126 * channel(red) + 0.7152 * channel(green) + 0.0722 * channel(blue)


def _matrix_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _optional_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _number_or_default(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _text_sequence(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        text = value.strip()
        return (text,) if text else ()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(text for text in (_optional_text(item) for item in value) if text)
    text = _optional_text(value)
    return (text,) if text else ()


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _safe_label(value: str) -> bool:
    return bool(value) and all(char.isalnum() or char in "._-" for char in value)


def _safe_column(value: str) -> bool:
    return bool(value) and all(char.isalnum() or char in "._-" for char in value)


def _render_template(template: str, **values: str) -> str:
    rendered = template
    for key, value in values.items():
        rendered = rendered.replace("{" + key + "}", value)
    return rendered


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        if value.is_integer():
            return f"{value:.1f}"
        return format(value, ".17g")
    return str(value)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _unique(values: Sequence[str]) -> list[str]:
    seen: OrderedDict[str, None] = OrderedDict()
    for value in values:
        if value:
            seen[str(value)] = None
    return list(seen)


__all__ = [
    "LONG_COLUMNS",
    "MATRIX_FIRST_COLUMN",
    "SUBJECT_PAIR_COLUMNS",
    "SUPPORTED_OUTPUT_FORMATS",
    "SUPPORTED_RDM_KINDS",
    "plan_or_execute_mvpa_rdm_export",
    "validate_mvpa_rdm_export_document",
]
