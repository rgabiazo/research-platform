from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import csv
import io
from itertools import chain
import json
import math
from pathlib import Path
import random
import re
import statistics
import tempfile
from typing import Any

from research_platform.utils.text import optional_text as _optional_text

from .._family_membership import planned_group_keys
from .._numeric import INFERENCE_INPUT_POLICY, benjamini_hochberg, inference_ratio, integer_weights, ratio_text
from .._signflip import sign_flip
from ._export_files import ExportError, publish_outputs
from ._inference import (
    STUDENT_METHOD,
    check_reported_student,
    error_lengths,
    format_mean_interval,
    provider_real,
    reject_inference_settings,
    student_summary,
    summary_float,
    validate_interval,
)
from ._participants import (
    CONTEXT,
    COUNTS,
    ENDPOINTS,
    ENTITIES,
    MEASUREMENT_CONTEXT,
    METHODS,
    SOURCE_COLUMNS,
    attach_pair_support,
    check_condition_pairs,
    check_entities,
    check_identity,
    check_rdm_context,
    configured_entities,
    count,
    filter_rows,
    finite_number as _float,
    participant_id,
    participant_values,
    read_table,
    validate_declarations,
    validate_selection,
)
from ._path_safety import (
    export_path,
    export_roots,
    published_text_contains_local_path_reference,
    safe_stem,
    validate_path_settings,
    validate_targets,
)


DEFAULT_OUTPUT_RELATIVE_PATH = ".research-platform/mvpa/reports/{publication_set}/publication"
OUTPUT_FORMATS = ("png", "pdf", "svg")
INFERENCE_COLUMNS = (
    "ci_level", "ci_method", "variance_status", "wilcoxon_method",
    "signflip_method", "signflip_seed", "signflip_draws", "signflip_exceedances",
    "bootstrap_method", "bootstrap_draws", "bootstrap_seed",
    "fdr_by", "fdr_family_size",
)
ROI_STATS_COLUMNS = (
    "analysis_variant",
    "family_id",
    "phase_id",
    "roi_label",
    "roi_display_label",
    "contrast_id",
    "contrast_display_label",
    "aggregation_level",
    "within_participant_aggregation",
    "aggregation_across",
    "N",
    "mean_crossnobis",
    "SD",
    "variance",
    "SEM",
    "ci_low",
    "ci_high",
    "median",
    "q1",
    "q3",
    "iqr",
    "min",
    "max",
    "percent_positive",
    "t",
    "df",
    "p_two",
    "p_one_greater",
    "p_signflip",
    "p_wilcoxon",
    "q_FDR",
    "dz",
    "bootstrap_ci_low",
    "bootstrap_ci_high",
    "feature_count_min",
    "feature_count_max",
    "cv_unit_count_min",
    "cv_unit_count_max",
    "observation_count_min",
    "observation_count_max",
    "mean_feature_count",
    "mean_cv_unit_count",
    "mean_observation_count",
    "fdr_family",
    *INFERENCE_COLUMNS,
    "source_table_relpath",
    *MEASUREMENT_CONTEXT,
)
PHASE_STATS_COLUMNS = (
    "analysis_variant",
    "family_id",
    "phase_id",
    "phase_display_label",
    "contrast_id",
    "contrast_display_label",
    "roi_set_id",
    "roi_family",
    "roi_set_display_label",
    "summary_level",
    "aggregation_level",
    "within_participant_aggregation",
    "aggregation_across",
    "N",
    "mean_crossnobis",
    "SD",
    "variance",
    "SEM",
    "ci_low",
    "ci_high",
    "median",
    "q1",
    "q3",
    "iqr",
    "min",
    "max",
    "percent_positive",
    "t",
    "df",
    "p_two",
    "p_one_greater",
    "p_signflip",
    "p_wilcoxon",
    "q_FDR",
    "dz",
    "bootstrap_ci_low",
    "bootstrap_ci_high",
    "mean_roi_count_per_participant",
    "mean_feature_count",
    "mean_cv_unit_count",
    "mean_observation_count",
    "mean_valid_cv_units",
    "fdr_family",
    *INFERENCE_COLUMNS,
    "source_table_relpath",
    *MEASUREMENT_CONTEXT,
    "roi_labels",
)
PHASE_SUBJECT_COLUMNS = (
    "participant_id",
    "analysis_variant",
    "family_id",
    "phase_id",
    "contrast_id",
    "roi_set_id",
    "roi_family",
    "roi_count",
    "crossnobis",
    "pooled_mean_ratio",
    "feature_count_mean",
    "cv_unit_count_mean",
    "observation_count_mean",
    "source_rows_count",
    *MEASUREMENT_CONTEXT,
    "roi_labels",
)
RDM_STATS_COLUMNS = (
    "rdm_id",
    "aggregation_level",
    "within_participant_aggregation",
    "aggregation_across",
    "condition_a",
    "condition_b",
    "condition_a_label",
    "condition_b_label",
    "source_contrast_id",
    "count_source",
    "ci_source",
    "ci_level",
    "ci_method",
    "N",
    "mean_crossnobis",
    "ci_low",
    "ci_high",
    "SD",
    "SEM",
    "pooled_across",
    "pooled_levels",
    *CONTEXT,
)
DEFAULT_COMPACT_COLUMNS = (
    "Functional ROIs",
    "Analysis",
    "Contrast",
    "N",
    "Mean Distance",
    "95% CI",
    "Effect Size",
    "Permutation",
    "qFDR",
)
MANUSCRIPT_PHASE_SUBJECT_COLUMNS = (
    "participant_id",
    "analysis_variant",
    "family_id",
    "phase_id",
    "phase_display_label",
    "contrast_id",
    "roi_set_id",
    "roi_family",
    "crossnobis",
    "pooled_mean_ratio",
    "plot_value",
    "x_position",
    "jittered_x_position",
    *MEASUREMENT_CONTEXT,
    "roi_labels",
)
MANUSCRIPT_ROI_SUBJECT_COLUMNS = (
    "participant_id",
    "analysis_variant",
    "family_id",
    "phase_id",
    "roi_label",
    "roi_display_label",
    "contrast_id",
    "crossnobis",
    "crossnobis_ratio",
    "plot_value",
    "x_position",
    "y_position",
    "jittered_y_position",
    *MEASUREMENT_CONTEXT,
)
MANUSCRIPT_PHASE_STATS_COLUMNS = (
    "phase_id",
    "phase_display_label",
    "analysis_variant",
    "family_id",
    "contrast_id",
    "roi_set_id",
    "N",
    "mean_crossnobis",
    "ci_low",
    "ci_high",
    "SD",
    "SEM",
    "p_two",
    "p_one_greater",
    "p_signflip",
    "p_wilcoxon",
    "q_FDR",
    "dz",
    *INFERENCE_COLUMNS,
    "fdr_family",
    "x_position",
    *MEASUREMENT_CONTEXT,
    "roi_labels",
)
MANUSCRIPT_ROI_STATS_COLUMNS = (
    "roi_label",
    "roi_display_label",
    "phase_id",
    "analysis_variant",
    "family_id",
    "contrast_id",
    "N",
    "mean_crossnobis",
    "ci_low",
    "ci_high",
    "SD",
    "SEM",
    "p_two",
    "p_one_greater",
    "p_signflip",
    "p_wilcoxon",
    "q_FDR",
    "dz",
    *INFERENCE_COLUMNS,
    "fdr_family",
    "y_position",
    *MEASUREMENT_CONTEXT,
)


_ROI_GROUP = ("analysis_variant", "family_id", "phase_id", "roi_label", "contrast_id")
_POOLED_GROUP = ("analysis_variant", "family_id", "phase_id", "contrast_id", "roi_set_id", "roi_family")
_GROUP_COLUMNS = {"roi_group_inference": _ROI_GROUP, "phase_pooled_group_inference": _POOLED_GROUP}


def _roster_label(value: Any) -> str | None:
    if not isinstance(value, str) or not value or value.strip() != value or any(c in value for c in "\t\r\n\0"):
        return None
    return value


def _table_rosters(
    config: Mapping[str, Any], columns: Sequence[str],
) -> tuple[set[tuple[str, ...]] | None, set[str] | None]:
    groups = None
    if "planned_groups" in config:
        groups = planned_group_keys(
            _sequence(config["planned_groups"]), columns, lambda _, value: _roster_label(value),
        )
    participants = None
    if "expected_participants" in config:
        labels = _sequence(config["expected_participants"])
        participants = {participant_id(label) for label in labels if _roster_label(label)}
        if not participants or "" in participants or len(participants) != len(labels):
            raise ValueError("expected_participants requires a nonempty list of distinct participant identifiers.")
    return groups, participants


def _reject_roster_controls(
    config: Any, errors: list[str], *, inference_table: bool = False,
    filter_columns: bool = False, manuscript: bool = False,
) -> None:
    for key in _mapping(config):
        if not isinstance(key, str):
            continue
        if inference_table and key in ("planned_groups", "expected_participants"):
            continue
        if manuscript and key == "expected_counts":
            continue
        if key in ("expected_subjects", "expected_participants", "planned_groups", "missing_unit_policy") or (
            not filter_columns and key.casefold().startswith(("expected_", "planned_"))
        ):
            name = key if key.isascii() and key.isidentifier() else ascii(key)
            errors.append(f"Unsupported {name}. Set planned_groups or expected_participants on an enabled inference table.")


def _validate_publication_declarations(config: Mapping[str, Any], label: str, errors: list[str]) -> None:
    _reject_roster_controls(config.get("entities"), errors)
    validate_declarations(config, label, errors)


def _validate_publication_selection(
    config: Mapping[str, Any], label: str, errors: list[str], *, filters_allowed: bool = True,
    entities_allowed: bool = False, aggregation_fields: tuple[str, ...] = (),
) -> None:
    _reject_roster_controls(config.get("entities"), errors)
    for key in ("input", "input_table", "outputs"):
        nested = _mapping(config.get(key))
        _reject_roster_controls(nested, errors)
        _reject_roster_controls(nested.get("entities"), errors)
    validate_selection(config, label, errors, filters_allowed=filters_allowed,
                       entities_allowed=entities_allowed, aggregation_fields=aggregation_fields)


def _check_table_rosters(
    config: Mapping[str, Any], columns: Sequence[str],
    groups: Mapping[tuple[str, ...], Sequence[Mapping[str, Any]]], errors: list[str],
) -> dict[str, Any]:
    planned, participants = _table_rosters(config, columns)
    evidence = {}
    if planned is not None:
        if planned != groups.keys():
            errors.append("Selected inference groups differ from planned_groups. Check filters and group identities.")
        evidence["planned_group_count"] = len(planned)
    if participants is not None:
        if any(participants != {row["participant_id"] for row in rows} for rows in groups.values()):
            errors.append("Selected participant identities differ from expected_participants in an inference group.")
        evidence.update(missing_unit_policy="strict", expected_participant_count=len(participants))
    return evidence


def _validate_statistics(payload: Mapping[str, Any], errors: list[str]) -> None:
    stats = payload.get("statistics", {})
    if not isinstance(stats, Mapping):
        errors.append("statistics must be a mapping.")
        return
    if set(stats) - {"signflip_seed", "bootstrap", "ci_level", "ci_method"}:
        errors.append("statistics accepts signflip_seed, bootstrap, ci_level and ci_method. Set fdr_by on each table.")
    validate_interval(stats, "statistics", errors, fixed=True)
    if type(stats.get("signflip_seed", 12345)) is not int:
        errors.append("statistics.signflip_seed must be an integer.")
    bootstrap = stats.get("bootstrap", {})
    if not isinstance(bootstrap, Mapping):
        errors.append("statistics.bootstrap must be a mapping.")
        return
    if set(bootstrap) - {"enabled", "draws", "seed", "method", "ci_level"}:
        errors.append("statistics.bootstrap accepts enabled, draws, seed, method and ci_level.")
    if not isinstance(bootstrap.get("enabled", False), bool):
        errors.append("statistics.bootstrap.enabled must be true or false.")
    draws = bootstrap.get("draws", 1000)
    if type(draws) is not int or draws < 2:
        errors.append("statistics.bootstrap.draws must be an integer of at least 2.")
    if type(bootstrap.get("seed", 12345)) is not int:
        errors.append("statistics.bootstrap.seed must be an integer.")
    if bootstrap.get("method", "percentile") != "percentile" or bootstrap.get("ci_level", 0.95) != 0.95:
        errors.append("statistics.bootstrap supports only method percentile with ci_level 0.95.")


def _validate_fdr(config: Mapping[str, Any], table: str, errors: list[str]) -> None:
    columns = _sequence(config.get("fdr_by"))
    allowed = ["analysis_variant", "family_id", "phase_id", "contrast_id"]
    allowed.extend(["roi_label"] if table == "roi_group_inference" else ["roi_set_id", "roi_family"])
    if (not columns or any(column not in allowed for column in columns)
            or len(set(columns)) != len(columns)):
        errors.append(f"{table}.fdr_by requires a nonempty list of distinct identifiers from {', '.join(allowed)}.")


def _validate_plot_settings(figure: Mapping[str, Any], errors: list[str], *, manuscript: bool = False) -> None:
    _reject_roster_controls(figure, errors, manuscript=manuscript)
    _reject_roster_controls(figure.get("figure_size"), errors)
    if manuscript:
        _reject_roster_controls(figure.get("expected_counts"), errors)
    reject_inference_settings(figure, "publication figure", errors)
    for key in ("output_basename", "output_desc"):
        if key in figure and not safe_stem(figure[key]):
            errors.append(f"Publication {key} must be a safe filename stem.")
    labels = figure.get("display_labels", {})
    if not isinstance(labels, Mapping) or any(not _optional_text(value) for value in labels.values()):
        errors.append("Publication display_labels must map categories to nonempty labels.")


def _validate_manuscript_orders(config: Mapping[str, Any], errors: list[str]) -> None:
    for key in ("phase_order", "roi_order", "encoding_roi_order", "recognition_roi_order"):
        if key not in config:
            continue
        values = _sequence(config[key])
        if (not values or any(not isinstance(value, str) or not value.strip() or value != value.strip() for value in values)
                or len(set(values)) != len(values)):
            errors.append(f"Manuscript {key} requires a nonempty list of distinct, trimmed identifiers.")


def validate_mvpa_publication_export_document(document: Mapping[str, Any] | Any) -> list[str]:
    if not isinstance(document, Mapping):
        return ["MVPA publication export config must contain a mapping."]
    payload = _payload(document)
    errors: list[str] = []
    _reject_roster_controls(payload, errors)
    if payload is not document:
        _reject_roster_controls(document, errors)
    for section in ("inputs", "tables", "figures", "statistics"):
        _reject_roster_controls(payload.get(section), errors)
    _validate_publication_selection(payload, "mvpa_publication_export", errors, filters_allowed=False, entities_allowed=True)
    if payload.get("enabled") is False:
        errors.append("This export is disabled. Skip this command or enable the export.")
    validate_interval(payload, "mvpa_publication_export", errors, fixed=True)
    _validate_statistics(payload, errors)
    if "fdr_by" in payload:
        errors.append("Set fdr_by on each publication inference table.")
    publication_set = _optional_text(payload.get("name") or payload.get("id") or payload.get("publication_set"))
    if publication_set is None:
        errors.append("mvpa_publication_export.name must be defined.")
    elif not _safe_label(publication_set):
        errors.append("mvpa_publication_export.name must be a safe label.")
    inputs = payload.get("inputs")
    if not isinstance(inputs, Mapping):
        errors.append("mvpa_publication_export.inputs must be a mapping.")
    else:
        _validate_publication_declarations(inputs, "inputs", errors)
        for key in ("subject_level_table", "audit_table"):
            item = _mapping(inputs.get(key))
            _reject_roster_controls(item, errors)
            _validate_publication_declarations(item, f"inputs.{key}", errors)
            validate_path_settings(item, f"inputs.{key}", errors, required=True)
            root_ref = _optional_text(item.get("root_ref"))
            if root_ref is not None and not _safe_label(root_ref):
                errors.append(f"mvpa_publication_export.inputs.{key}.root_ref must be a safe label.")
    outputs = payload.get("outputs", {})
    if outputs is not None and not isinstance(outputs, Mapping):
        errors.append("mvpa_publication_export.outputs must be a mapping when defined.")
    elif isinstance(outputs, Mapping):
        validate_path_settings(outputs, "mvpa_publication_export.outputs", errors)
        root_ref = _optional_text(outputs.get("root_ref"))
        if root_ref is not None and not _safe_label(root_ref):
            errors.append("mvpa_publication_export.outputs.root_ref must be a safe label.")
    for name, labels in _mapping(payload.get("labels")).items():
        if isinstance(labels, Mapping) and any(not _optional_text(value) for value in labels.values()):
            errors.append(f"Publication {name} requires nonempty display labels.")
    for section in ("tables", "figures"):
        settings = payload.get(section, {})
        if not isinstance(settings, Mapping):
            errors.append(f"Publication {section} must be a mapping.")
            continue
        _validate_publication_declarations(settings, section, errors)
        if "enabled" in settings:
            errors.append(f"Remove {section}.enabled. Enable individual table families or figures instead.")

    tables = _mapping(payload.get("tables"))
    for table, config in tables.items():
        if table not in (*_GROUP_COLUMNS, "rdm_group_summary", "entities"):
            _reject_roster_controls(config, errors)
    reject_inference_settings(tables, "tables", errors)
    for table in ("roi_group_inference", "phase_pooled_group_inference", "rdm_group_summary"):
        config = tables.get(table, {})
        if not isinstance(config, Mapping):
            errors.append(f"{table} must be a mapping.")
            continue
        _reject_roster_controls(config, errors, inference_table=table in _GROUP_COLUMNS and config.get("enabled", True))
        _reject_roster_controls(config.get("filters"), errors, filter_columns=True)
        for section in ("statistics", "compact_table"):
            _reject_roster_controls(config.get(section), errors)
        phase_fields = ("within_participant_aggregation",) if table == "phase_pooled_group_inference" else ()
        _validate_publication_selection(config, table, errors, filters_allowed=table != "rdm_group_summary",
                                        aggregation_fields=phase_fields)
        if table != "rdm_group_summary":
            try:
                _table_rosters(config, _GROUP_COLUMNS[table])
            except ValueError as exc:
                errors.append(f"{table}. {exc}")
            if "statistics" in config:
                errors.append(f"Set statistics at publication level, outside {table}.")
            validate_interval(config, table, errors, fixed=True)
            if "fdr_by" in config:
                _validate_fdr(config, table, errors)
        else:
            reject_inference_settings(config, table, errors)
        for group in _sequence(config.get("groups")):
            if isinstance(group, Mapping):
                _reject_roster_controls(group, errors)
                if "enabled" in group:
                    errors.append(f"Remove {table}.groups[].enabled. List only intended groups and review FDR families.")
                _validate_publication_selection(group, f"{table}.groups", errors, filters_allowed=False,
                                                aggregation_fields=phase_fields)
                reject_inference_settings(group, f"{table}.groups", errors)
        for source in _sequence(config.get("sources")):
            if isinstance(source, Mapping):
                _reject_roster_controls(source, errors)
                if "enabled" in source:
                    errors.append(f"Remove {table}.sources[].enabled. List only the intended sources.")
                fields = ("within_participant_aggregation", "aggregation_across") if table == "rdm_group_summary" else ()
                _validate_publication_selection(source, f"{table}.sources", errors, filters_allowed=False,
                                                aggregation_fields=fields)
                if table == "rdm_group_summary" and config.get("enabled", True):
                    validate_path_settings(source, f"{table}.sources", errors, required=True)
                if "statistics" in source or "fdr_by" in source:
                    errors.append(f"{table}.sources does not support statistics or fdr_by.")
    figures = _mapping(payload.get("figures"))
    reject_inference_settings(figures, "figures", errors)
    items = figures.get("items", ())
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes, bytearray)):
        errors.append("Use a list of mappings for figures.items, or [] to omit regular plots.")
    else:
        for figure in items:
            if not isinstance(figure, Mapping):
                errors.append("Each figures.items entry must be a mapping.")
                continue
            _validate_publication_selection(figure, "publication figure", errors)
            _validate_plot_settings(figure, errors)
    for key in ("manuscript_primary_main", "manuscript_primary_figures"):
        manuscript = _mapping(figures.get(key))
        _validate_publication_selection(manuscript, key, errors)
        _validate_manuscript_orders(manuscript, errors)
        plots = _mapping(manuscript.get("figures"))
        settings = [_mapping(manuscript.get("figure_defaults")), *map(_mapping, plots.values())]
        _reject_roster_controls(plots, errors)
        # Each mapping in plots is checked as a plot setting below.
        validate_declarations(plots, f"{key} figures", errors)
        for item in settings:
            _validate_publication_declarations(item, f"{key} figures", errors)
        if any("display_labels" in item for item in (manuscript, plots, *settings)):
            errors.append(f"Remove display_labels from {key}. Set labels.roi_display_labels or labels.phase_display_labels at publication level.")
        _validate_plot_settings(manuscript, errors, manuscript=True)
        for item in settings:
            _validate_plot_settings(item, errors)
        formats = _text_sequence(manuscript.get("output_formats")) or OUTPUT_FORMATS
        if len(set(formats)) != len(formats) or not set(formats).issubset(OUTPUT_FORMATS):
            errors.append(f"{key}.output_formats requires distinct png, pdf or svg formats.")
    return errors


def plan_or_execute_mvpa_publication_export(
    document: Mapping[str, Any],
    *,
    workspace_root: str | Path,
    root_refs: Mapping[str, str | Path],
    execute: bool = False,
) -> dict[str, Any]:
    payload = _payload(document)
    config_errors = validate_mvpa_publication_export_document(document)
    publication_set = _optional_text(payload.get("name") or payload.get("id") or payload.get("publication_set")) or "mvpa_publication"
    roots = export_roots(root_refs, execute, config_errors)
    output_root, output_relroot, output_errors = _output_root(payload, publication_set=publication_set, roots=roots)
    inputs = _mapping(payload.get("inputs"))
    subject_path, subject_relpath, subject_errors = _configured_path(
        _mapping(inputs.get("subject_level_table")),
        roots=roots,
        default_root_ref="artifact_root",
    )
    audit_path, audit_relpath, audit_errors = _configured_path(
        _mapping(inputs.get("audit_table")),
        roots=roots,
        default_root_ref="artifact_root",
    )
    warnings: list[str] = []
    errors: list[str] = [*config_errors, *output_errors, *subject_errors, *audit_errors]
    subject_rows: list[dict[str, str]] = []
    audit_rows: list[dict[str, str]] = []
    if not errors:
        if not subject_path.is_file():
            errors.append(f"MVPA publication subject-level table is missing: {subject_relpath}.")
        else:
            subject_rows, _ = read_table(subject_path, errors)
        if not audit_path.is_file():
            errors.append(f"MVPA publication audit table is missing: {audit_relpath}.")
        else:
            audit_rows, _ = read_table(audit_path, errors)
    labels = _mapping(payload.get("labels"))
    entities = configured_entities(payload)
    if not errors:
        subject_rows = _attach_audit_metadata(subject_rows, audit_rows, entities, errors)
    prefix = _entity_prefix(**entities)
    if not safe_stem(prefix):
        errors.append("Use safe filename labels in publication entities.")
    stats_config = _mapping(payload.get("statistics"))
    table_config = _mapping(payload.get("tables"))
    figure_config = _mapping(payload.get("figures"))
    roi_result = _empty_family_result("SubjectLevelROIGroupInference", output_root, output_relroot, prefix)
    phase_result = _empty_family_result("SubjectLevelPhasePooledGroupInference", output_root, output_relroot, prefix)
    rdm_result = _empty_rdm_result(output_root, output_relroot, prefix)
    figure_results: list[dict[str, Any]] = []
    manuscript_result = _empty_manuscript_primary_result(output_root, output_relroot, prefix)

    if not errors:
        roi_result = _roi_group_inference(
            subject_rows,
            entities=entities,
            labels=labels,
            config=_mapping(table_config.get("roi_group_inference")),
            stats_config=stats_config,
            output_root=output_root,
            output_relroot=output_relroot,
            prefix=prefix,
            source_table_relpath=subject_relpath,
        )
        phase_result = _phase_pooled_group_inference(
            subject_rows,
            entities=entities,
            labels=labels,
            config=_mapping(table_config.get("phase_pooled_group_inference")),
            stats_config=stats_config,
            output_root=output_root,
            output_relroot=output_relroot,
            prefix=prefix,
            source_table_relpath=subject_relpath,
        )
        rdm_result = _rdm_group_summary(
            payload,
            roots=roots,
            labels=labels,
            output_root=output_root,
            output_relroot=output_relroot,
            prefix=prefix,
        )
        warnings.extend([*roi_result["warnings"], *phase_result["warnings"], *rdm_result["warnings"]])
        errors.extend([*roi_result["errors"], *phase_result["errors"], *rdm_result["errors"]])

    if not errors:
        figure_results = _prepare_figures(
            roi_result=roi_result,
            phase_result=phase_result,
            config=figure_config,
            labels=labels,
            output_root=output_root,
            output_relroot=output_relroot,
            prefix=prefix,
        )
        errors.extend(error for figure in figure_results for error in figure["errors"])
        warnings.extend(warning for figure in figure_results for warning in figure["warnings"])

    if not errors:
        manuscript_result = _prepare_manuscript_primary_main_figures(
            phase_result=phase_result,
            roi_result=roi_result,
            config=_mapping(figure_config.get("manuscript_primary_main") or figure_config.get("manuscript_primary_figures")),
            labels=labels,
            output_root=output_root,
            output_relroot=output_relroot,
            prefix=prefix,
        )
        errors.extend(manuscript_result["errors"])
        warnings.extend(manuscript_result["warnings"])

    plots = [*figure_results, *manuscript_result["figures"]]
    groups = [family["outputs"] for family in (roi_result, phase_result, rdm_result) if family["enabled"]]
    groups.extend(figure["outputs"] for figure in plots)
    if manuscript_result["enabled"]:
        groups.append(manuscript_result["companion_outputs"])
    output_records = [record for group in groups for record in group.values()]
    identifiers = [_optional_text(figure["figure_id"]) for figure in plots]
    if None in identifiers or len(set(identifiers)) != len(identifiers):
        errors.append("Use distinct, nonempty figure_id values for publication figures.")
    if not errors:
        validate_targets(output_records, output_root, errors, execute=execute)
    plt = None
    if execute is True and plots and not errors:
        try:
            plt = _load_matplotlib_pyplot()
        except ImportError as exc:
            errors.append(str(exc))
    if execute is True and not errors:
        def write() -> None:
            for family in (roi_result, phase_result):
                if family["enabled"]:
                    _write_family_outputs(family)
            if rdm_result["enabled"]:
                _write_rdm_outputs(rdm_result)
            _write_figures(figure_results, plt)
            manuscript_result.update(_write_manuscript_primary_outputs(manuscript_result, plt))
            errors.extend(manuscript_result["errors"])
            warnings.extend(manuscript_result["warnings"])

        publish_outputs(output_root, groups, write, errors, warnings)
    valid = not errors
    executed = execute is True and valid and bool(output_records)
    return {
        "valid": valid,
        "executed": executed,
        "publication_set": publication_set,
        "output_root": {"relative_path": output_relroot, "path": output_root.as_posix()},
        "input_tables": {
            "subject_level": {"relative_path": subject_relpath, "exists": subject_path.is_file(), "row_count": len(subject_rows)},
            "audit": {"relative_path": audit_relpath, "exists": audit_path.is_file(), "row_count": len(audit_rows)},
        },
        "table_families": {
            "SubjectLevelROIGroupInference": _family_public_result(roi_result),
            "SubjectLevelPhasePooledGroupInference": _family_public_result(phase_result),
            "RDMGroupSummary": _rdm_public_result(rdm_result),
        },
        "figures": [_figure_public_result(figure) for figure in figure_results],
        "manuscript_primary_main": _manuscript_public_result(manuscript_result),
        "outputs": {record["relative_path"]: {"path": record["path"], "filename": record["filename"]} for record in output_records},
        "warnings": _unique(warnings),
        "errors": _unique(errors),
        "recomputed_mvpa_distances": False,
        "absolute_source_paths_excluded": True,
    }


def _payload(document: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = document.get("mvpa_publication_export") or document.get("mvpa_publication") or document
    return payload if isinstance(payload, Mapping) else {}


def _roi_group_inference(
    rows: Sequence[Mapping[str, str]],
    *,
    entities: Mapping[str, Any],
    labels: Mapping[str, Any],
    config: Mapping[str, Any],
    stats_config: Mapping[str, Any],
    output_root: Path,
    output_relroot: str,
    prefix: str,
    source_table_relpath: str,
) -> dict[str, Any]:
    desc = "SubjectLevelROIGroupInference"
    enabled = bool(config.get("enabled", True))
    result = _empty_family_result(desc, output_root, output_relroot, prefix)
    if not enabled:
        result["enabled"] = False
        return result
    filtered = filter_rows(rows, _mapping(config.get("filters")))
    if not filtered:
        result["errors"].append("ROI inference selected no rows. Check filters.")
    check_entities(filtered, entities, "ROI inference", result["errors"])
    groups = _group_rows(filtered, _ROI_GROUP)
    roster_evidence = _check_table_rosters(config, _ROI_GROUP, groups, result["errors"])
    if roster_evidence and result["errors"]:
        return result
    stats_rows: list[dict[str, Any]] = []
    subject_values: list[dict[str, Any]] = []
    for key, group_rows in sorted(groups.items()):
        analysis_variant, family_id, phase_id, roi_label, contrast_id = key
        participants = participant_values(group_rows, label=f"ROI {key}", errors=result["errors"], exact_values=True)
        if not participants:
            continue
        subject_values.extend(
            {**row, "crossnobis": float(row["crossnobis"]), "crossnobis_ratio": ratio_text(row["crossnobis"])}
            for row in participants
        )
        try:
            stat = _group_stats([row["crossnobis"] for row in participants], stats_config, warnings=result["warnings"])
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            result["errors"].append(f"Cannot compute participant statistics for {key}. {exc}")
            return result
        stat.update(
            {
                **{column: participants[0].get(column, "") for column in MEASUREMENT_CONTEXT},
                "analysis_variant": analysis_variant,
                "family_id": family_id,
                "phase_id": phase_id,
                "roi_label": roi_label,
                "roi_display_label": _display_label(labels, "roi_display_labels", roi_label),
                "contrast_id": contrast_id,
                "contrast_display_label": _display_label(labels, "contrast_display_labels", contrast_id),
                "aggregation_level": "subject_roi",
                "within_participant_aggregation": "none",
                "aggregation_across": "participant",
                "feature_count_min": _min_number(group_rows, "feature_count"),
                "feature_count_max": _max_number(group_rows, "feature_count"),
                "cv_unit_count_min": _min_number(group_rows, "cv_unit_count"),
                "cv_unit_count_max": _max_number(group_rows, "cv_unit_count"),
                "observation_count_min": _min_number(group_rows, "observation_count"),
                "observation_count_max": _max_number(group_rows, "observation_count"),
                "mean_feature_count": _mean_number(group_rows, "feature_count"),
                "mean_cv_unit_count": _mean_number(group_rows, "cv_unit_count"),
                "mean_observation_count": _mean_number(group_rows, "observation_count"),
                "source_table_relpath": source_table_relpath,
            }
        )
        stats_rows.append(stat)
    if result["errors"]:
        return result
    _apply_fdr(stats_rows, config.get("fdr_by", ("analysis_variant", "phase_id")))
    result["stats_rows"] = _ordered_rows(stats_rows, ROI_STATS_COLUMNS)
    result["subject_rows"] = subject_values
    result["table_rows"] = _compact_table_rows(result["stats_rows"], labels=labels, config=_mapping(config.get("compact_table")))
    result["table_full_precision_rows"] = _compact_table_rows(result["stats_rows"], labels=labels, config=_mapping(config.get("compact_table")), full_precision=True)
    result["manifest"] = _family_manifest(
        desc,
        source_table_relpath=source_table_relpath,
        note="One row per ROI/contrast. The independent unit is participant.",
        rows=result["stats_rows"],
        extra={"signflip_input_policy": INFERENCE_INPUT_POLICY, **roster_evidence},
    )
    return result


def _phase_pooled_group_inference(
    rows: Sequence[Mapping[str, str]],
    *,
    entities: Mapping[str, Any],
    labels: Mapping[str, Any],
    config: Mapping[str, Any],
    stats_config: Mapping[str, Any],
    output_root: Path,
    output_relroot: str,
    prefix: str,
    source_table_relpath: str,
) -> dict[str, Any]:
    desc = "SubjectLevelPhasePooledGroupInference"
    enabled = bool(config.get("enabled", True))
    result = _empty_family_result(desc, output_root, output_relroot, prefix)
    if not enabled:
        result["enabled"] = False
        return result
    subject_values: list[dict[str, Any]] = []
    errors = result["errors"]
    groups = _sequence(config.get("groups"))
    if not groups:
        errors.append("Define phase_pooled_group_inference.groups or disable phase pooling.")
        return result
    selected = filter_rows(rows, _mapping(config.get("filters")))
    seen: set[tuple[str, str]] = set()
    memberships: set[tuple[tuple[str, ...], frozenset[str]]] = set()
    for group in groups:
        if not isinstance(group, Mapping):
            errors.append("Each phase group must be a mapping.")
            continue
        roi_set_id = _optional_text(group.get("roi_set_id"))
        phase_id = _optional_text(group.get("phase_id"))
        if not roi_set_id or not phase_id or (phase_id, roi_set_id) in seen:
            errors.append("Provide a unique phase_id and roi_set_id combination for each group.")
            continue
        seen.add((phase_id, roi_set_id))
        if "roi_family" in config.get("fdr_by", ()):
            family = group.get("roi_family")
            if not isinstance(family, str) or not family.strip() or family != family.strip():
                errors.append(f"Group {roi_set_id} needs an explicit, trimmed roi_family for fdr_by.")
                continue
        if any(definition.get("method", "mean") != "mean"
               or definition.get("across", "roi_label") != "roi_label"
               or definition.get("within_participant_aggregation", "mean_across_rois") != "mean_across_rois"
               for definition in (config, group)):
            errors.append(f"Group {roi_set_id} supports only a within-participant mean across roi_label.")
            continue
        labels_raw = group.get("roi_labels")
        levels = None
        if labels_raw != "*":
            names = _sequence(labels_raw)
            if (not names or any(not isinstance(name, str) or not name.strip() or name == "*" for name in names)
                    or len(set(names)) != len(names)):
                errors.append(f"Group {roi_set_id} needs distinct roi_labels or an explicit '*'.")
                continue
            levels = set(names)
        base_rows = [row for row in selected if row["phase_id"] == phase_id
                     and (levels is None or row["roi_label"] in levels)]
        if not base_rows:
            errors.append(f"Group {roi_set_id} selected no rows. Check phase, ROI labels and filters.")
            continue
        check_entities(base_rows, entities, f"Group {roi_set_id}", errors)
        cells = _group_rows(base_rows, ("analysis_variant", "family_id", "phase_id", "contrast_id"))
        for key, cell in cells.items():
            membership = key, frozenset(row["roi_label"] for row in cell)
            if membership in memberships:
                errors.append(f"Group {roi_set_id} duplicates the same ROI set for {key}.")
                continue
            memberships.add(membership)
            participants = participant_values(
                cell, label=f"Group {roi_set_id} {key}", errors=errors, across="roi_label", levels=levels,
                exact_values=True,
            )
            sources = _group_rows(cell, ("participant_id",))
            for participant in participants:
                source_rows = sources[(participant["participant_id"],)]
                subject_values.append({
                    **participant,
                    "roi_set_id": roi_set_id,
                    "roi_family": _optional_text(group.get("roi_family")) or roi_set_id,
                    "roi_count": participant["pooled_roi_count"],
                    "roi_labels": participant["pooled_levels"],
                    "feature_count_mean": _mean_number(source_rows, "feature_count"),
                    "cv_unit_count_mean": _mean_number(source_rows, "cv_unit_count"),
                    "observation_count_mean": _mean_number(source_rows, "observation_count"),
                    "source_rows_count": len(source_rows),
                })
    if errors:
        return result
    stats_rows: list[dict[str, Any]] = []
    pooled = _group_rows(subject_values, _POOLED_GROUP)
    roster_evidence = _check_table_rosters(config, _POOLED_GROUP, pooled, errors)
    if errors:
        return result
    for key, group_rows in sorted(pooled.items()):
        analysis_variant, family_id, phase_id, contrast_id, roi_set_id, roi_family = key
        try:
            stat = _group_stats([row["crossnobis"] for row in group_rows], stats_config, warnings=result["warnings"])
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            result["errors"].append(f"Cannot compute participant statistics for {key}. {exc}")
            return result
        stat.update(
            {
                **{column: group_rows[0].get(column, "") for column in (*MEASUREMENT_CONTEXT, "roi_labels")},
                "analysis_variant": analysis_variant,
                "family_id": family_id,
                "phase_id": phase_id,
                "phase_display_label": _display_label(labels, "phase_display_labels", phase_id),
                "contrast_id": contrast_id,
                "contrast_display_label": _display_label(labels, "contrast_display_labels", contrast_id),
                "roi_set_id": roi_set_id,
                "roi_family": roi_family,
                "roi_set_display_label": _display_label(labels, "roi_set_display_labels", roi_set_id),
                "summary_level": "phase_pooled_mean_across_rois_per_subject",
                "aggregation_level": "subject_phase_roi_set",
                "within_participant_aggregation": "mean_across_rois",
                "aggregation_across": "participant",
                "mean_roi_count_per_participant": _mean_number(group_rows, "roi_count"),
                "mean_feature_count": _mean_number(group_rows, "feature_count_mean"),
                "mean_cv_unit_count": _mean_number(group_rows, "cv_unit_count_mean"),
                "mean_observation_count": _mean_number(group_rows, "observation_count_mean"),
                "mean_valid_cv_units": _mean_number(group_rows, "cv_unit_count_mean"),
                "source_table_relpath": source_table_relpath,
            }
        )
        stats_rows.append(stat)
    _apply_fdr(stats_rows, config.get("fdr_by", ("analysis_variant", "roi_set_id")))
    result["stats_rows"] = _ordered_rows(stats_rows, PHASE_STATS_COLUMNS)
    for row in subject_values:
        row["crossnobis"] = float(row["crossnobis"])
    result["subject_rows"] = _ordered_rows(subject_values, PHASE_SUBJECT_COLUMNS)
    result["table_rows"] = _compact_table_rows(result["stats_rows"], labels=labels, config=_mapping(config.get("compact_table")))
    result["table_full_precision_rows"] = _compact_table_rows(result["stats_rows"], labels=labels, config=_mapping(config.get("compact_table")), full_precision=True)
    result["manifest"] = _family_manifest(
        desc,
        source_table_relpath=source_table_relpath,
        note="One row per phase/contrast/ROI set after averaging ROI values within participant. This is not ROI-level inference or RDMGroupSummary.",
        rows=result["stats_rows"],
        extra={
            "within_participant_aggregation": "mean_across_rois",
            "independent_unit": "participant",
            "signflip_input_policy": INFERENCE_INPUT_POLICY,
            **roster_evidence,
            "native_replacement_for": "EnhancedPhasePooledStatsWithCI-style reporting output",
        },
    )
    return result


def _reported_interval(row: Mapping[str, str], source: Mapping[str, Any], n: int) -> dict[str, Any]:
    levels = set()
    methods = set()
    for record in (row, source):
        level = record.get("ci_level", "")
        if level not in ("", "unknown"):
            number = _float(level)
            if number is None or not 0 < number < 1:
                raise ValueError("ci_level must be a fraction strictly between 0 and 1.")
            levels.add(number)
        method = record.get("ci_method", "")
        if method == "t_95_two_sided":
            levels.add(0.95)
            method = STUDENT_METHOD
        if method not in ("", "unknown"):
            if method not in (STUDENT_METHOD, "percentile", "not_available"):
                raise ValueError("Use student_t_two_sided, percentile, not_available or unknown for ci_method.")
            methods.add(method)
    if len(levels) > 1 or len(methods) > 1:
        raise ValueError("Reconcile conflicting ci_level or ci_method declarations.")
    method = next(iter(methods), "unknown")
    for key in ("sd", "sem"):
        if row.get(key):
            value = _float(row[key])
            if value is None or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative.")
    low, high = row.get("ci_low", ""), row.get("ci_high", "")
    if low or high:
        lower, upper = _float(low), _float(high)
        if lower is None or upper is None or lower >= upper:
            raise ValueError("Supply finite paired bounds with ci_low < ci_high, or omit both.")
        if method == "not_available":
            raise ValueError("ci_method not_available conflicts with reported bounds.")
        if method == STUDENT_METHOD:
            if not lower < float(row["group_mean_crossnobis"]) < upper:
                raise ValueError("Student t bounds must contain the reported mean.")
            if any(_float(row.get(key)) == 0 for key in ("sd", "sem")):
                raise ValueError("Student t bounds require positive dispersion.")
            check_reported_student(row, n, next(iter(levels), None))
    elif method not in ("not_available", "unknown"):
        raise ValueError("Provide both bounds for a reported interval method.")
    return {
        "ci_source": "reported", "ci_level": next(iter(levels), "unknown"), "ci_method": method,
        "ci_low": low, "ci_high": high,
    }


def _rdm_group_summary(
    payload: Mapping[str, Any],
    *,
    roots: Mapping[str, Path],
    labels: Mapping[str, Any],
    output_root: Path,
    output_relroot: str,
    prefix: str,
) -> dict[str, Any]:
    result = _empty_rdm_result(output_root, output_relroot, prefix)
    config = _mapping(_mapping(payload.get("tables")).get("rdm_group_summary"))
    if not config.get("enabled", bool(config)):
        result["enabled"] = False
        return result
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    errors: list[str] = []
    pairs: set[tuple[str, str, str]] = set()
    pool_sizes: dict[str, str] = {}
    if not _sequence(config.get("sources")):
        errors.append("Provide RDM summary sources or disable the summary.")
    for source in _sequence(config.get("sources")):
        if not isinstance(source, Mapping):
            errors.append("Each RDM summary source must be a mapping.")
            continue
        path, relpath, path_errors = _configured_path(source, roots=roots, default_root_ref="artifact_root")
        errors.extend(path_errors)
        rdm_id = str(source.get("rdm_id") or "")
        if path_errors:
            continue
        if not path.is_file():
            errors.append(f"RDM group summary source is missing: {relpath}.")
            continue
        source_rows, _ = read_table(path, errors, reported_source=source)
        if not source_rows:
            errors.append(f"RDM group summary source has no rows: {relpath}.")
        configured = configured_entities(payload)
        reported = {
            column: value for column, value in configured.items()
            if any(row.get(column) or row.get("pooled_across") == column for row in source_rows)
        }
        check_entities(source_rows, reported, "RDM group summary", errors)
        for row in source_rows:
            n, mean = count(row.get("n")), _float(row.get("group_mean_crossnobis"))
            if n is None or n < 2 or mean is None:
                errors.append(f"RDM group summary requires n >= 2 and a finite group mean: {relpath}.")
                continue
            name = row.get("rdm_id") or rdm_id
            conditions = sorted((row.get("condition_a", ""), row.get("condition_b", "")))
            pair = (name, conditions[0], conditions[1])
            if (not all(pair) or pair in pairs or conditions[0] == conditions[1] or (rdm_id and name != rdm_id)):
                errors.append(f"Supply one row per matching RDM and distinct condition pair: {relpath}.")
                continue
            pairs.add(pair)
            size = row.get("pooled_row_count") or row.get("pooled_roi_count")
            if size and pool_sizes.setdefault(name, size) != size:
                errors.append(f"RDM {name} has different pooled counts across pairs. Check the levels or separate the matrices.")
                continue
            try:
                interval = _reported_interval(row, source, n)
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                errors.append(f"RDM summary {relpath} {pair} has invalid uncertainty. {exc}")
                continue
            rows.append(
                {
                    **{column: row.get(column, "") for column in (*CONTEXT, "pooled_across", "pooled_levels")},
                    "rdm_id": name,
                    "aggregation_level": "rdm_condition_pair",
                    "within_participant_aggregation": row["within_participant_aggregation"],
                    "aggregation_across": row["aggregation_across"],
                    "condition_a": row.get("condition_a", ""),
                    "condition_b": row.get("condition_b", ""),
                    "condition_a_label": row.get("condition_a_label") or _display_label(labels, "condition_display_labels", row.get("condition_a", "")),
                    "condition_b_label": row.get("condition_b_label") or _display_label(labels, "condition_display_labels", row.get("condition_b", "")),
                    "source_contrast_id": row.get("source_contrast_id", ""),
                    "count_source": "reported",
                    "N": n,
                    "mean_crossnobis": row.get("group_mean_crossnobis", ""),
                    **interval,
                    "SD": row.get("sd", ""),
                    "SEM": row.get("sem", ""),
                }
            )
    check_rdm_context(rows, errors)
    result["stats_rows"] = _ordered_rows(rows, RDM_STATS_COLUMNS)
    result["table_rows"] = _rdm_compact_rows(result["stats_rows"])
    result["manifest"] = {
        "table_family": "RDMGroupSummary",
        "value_column": "group_mean_crossnobis",
        "count_source": "reported",
        "ci_source": "reported",
        "description": "RDM/condition-pair group summary output. This is not ROI-level group inference and not phase-pooled group inference.",
        "row_count": len(rows),
        "warnings": warnings,
        "errors": errors,
    }
    result["warnings"] = warnings
    result["errors"] = errors
    return result


def _wilcoxon(values: Sequence[Fraction]) -> tuple[float | str, str, str | None]:
    if not any(values):
        return "", "not_available", None
    dependency_error = "Wilcoxon signed-rank test requires a loadable SciPy and its dependencies. Check the analysis environment."
    unsupported_error = "Wilcoxon signed-rank test is unsupported by the installed SciPy. Check the SciPy version."
    calculation_error = "Wilcoxon signed-rank calculation failed or returned an invalid result. Check the analysis environment and inputs."
    try:
        from scipy import stats
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError, TypeError):
        return "", "dependency_unavailable", dependency_error

    # Preserve exact order, ties and zeros before SciPy computes signed ranks.
    magnitudes = sorted({abs(x) for x in values if x})
    codes = {value: rank for rank, value in enumerate(magnitudes, 1)}
    codes[Fraction(0)] = 0
    signed = [codes[x] if x >= 0 else -codes[-x] for x in values]
    try:
        calculate = getattr(stats, "wilcoxon", None)
    except NotImplementedError:
        return "", "unsupported_capability", unsupported_error
    except (ImportError, OSError):
        return "", "dependency_unavailable", dependency_error
    except (ValueError, ArithmeticError, RuntimeError, TypeError, AttributeError):
        return "", "not_available", calculation_error
    if not callable(calculate):
        return "", "unsupported_capability", unsupported_error
    try:
        result = calculate(signed, alternative="two-sided", zero_method="wilcox", method="auto")
    except NotImplementedError:
        return "", "unsupported_capability", unsupported_error
    except ImportError:
        return "", "dependency_unavailable", dependency_error
    except (ValueError, ArithmeticError, RuntimeError, TypeError, AttributeError, OSError):
        return "", "not_available", calculation_error
    try:
        p = provider_real(result.pvalue)
        if 0 < p <= 1:
            return p, "scipy_auto_wilcox_two_sided", None
    except ImportError:
        return "", "dependency_unavailable", dependency_error
    except (ValueError, ArithmeticError, RuntimeError, TypeError, AttributeError, OSError):
        pass
    return "", "not_available", calculation_error


def _group_stats(
    values: Sequence[float | Fraction], stats_config: Mapping[str, Any], *, warnings: list[str] | None = None,
) -> dict[str, Any]:
    ordered = sorted(map(inference_ratio, values))
    n = len(ordered)
    summary = student_summary(ordered, 0.95, test_zero=True)
    sd = summary.pop("sd")
    try:
        variance = float(statistics.variance(ordered))
    except OverflowError:
        variance = None
    in_range = variance is not None and (sd == 0 or variance > 0)
    p_wilcoxon, wilcoxon_method, warning = _wilcoxon(ordered)
    if warning is not None and warnings is not None:
        warnings.append(warning)
    q1, median, q3 = (_percentile(ordered, Fraction(i, 4)) for i in (1, 2, 3))
    seed = stats_config.get("signflip_seed", 12345)
    test = sign_flip(ordered, seed=seed)
    return {
        "N": n,
        "mean_crossnobis": summary.pop("mean"),
        "SD": sd,
        "variance": variance if in_range else "",
        "variance_status": "available" if in_range else "out_of_range",
        "SEM": summary.pop("sem"),
        "df": n - 1,
        **summary,
        "median": summary_float(median, "median"),
        "q1": summary_float(q1, "first quartile"),
        "q3": summary_float(q3, "third quartile"),
        "iqr": summary_float(q3 - q1, "interquartile range"),
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
        "percent_positive": 100.0 * sum(value > 0 for value in ordered) / n,
        "p_signflip": test.p_value,
        "signflip_method": test.method,
        "signflip_seed": seed,
        "signflip_draws": test.draws,
        "signflip_exceedances": test.exceedances,
        "p_wilcoxon": p_wilcoxon,
        "wilcoxon_method": wilcoxon_method,
        **_bootstrap_ci(ordered, _mapping(stats_config.get("bootstrap"))),
    }


def _signflip_p_two(values: Sequence[float], *, seed: int) -> tuple[float, str]:
    test = sign_flip(values, seed=seed)
    return test.p_value, test.method


def _apply_fdr(rows: list[dict[str, Any]], family_columns: Sequence[str]) -> None:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row[column] for column in family_columns)
        grouped.setdefault(key, []).append(row)
    for key, group_rows in grouped.items():
        probabilities = [row["p_signflip"] for row in group_rows]
        if not all(0 < value <= 1 for value in probabilities):
            raise ValueError("FDR requires a valid sign-flip probability for every cell.")
        for row, q in zip(group_rows, benjamini_hochberg(probabilities), strict=True):
            row["q_FDR"] = q
            row["fdr_by"] = json.dumps(list(family_columns))
            row["fdr_family"] = json.dumps(key)
            row["fdr_family_size"] = len(group_rows)


def _manuscript_phase_rois(
    config: Mapping[str, Any], phase: str, roi_order: Sequence[str],
    stats: Sequence[Mapping[str, Any]], errors: list[str],
) -> set[str]:
    available = {row["roi_label"] for row in stats if row["phase_id"] == phase}
    key = f"{phase}_roi_order"
    if key not in config:
        return available
    requested = config[key]
    selected = set(requested)
    if not selected <= available:
        errors.append(f"Manuscript {key} must contain only ROIs in the selected {phase} cells. Check filters and ROI labels.")
    elif list(requested) != [roi for roi in roi_order if roi in selected]:
        errors.append(f"Manuscript {key} must follow roi_order. To reorder the figure, change the shared roi_order too.")
    return selected


def _prepare_manuscript_primary_main_figures(
    *,
    phase_result: Mapping[str, Any],
    roi_result: Mapping[str, Any],
    config: Mapping[str, Any],
    labels: Mapping[str, Any],
    output_root: Path,
    output_relroot: str,
    prefix: str,
) -> dict[str, Any]:
    result = _empty_manuscript_primary_result(output_root, output_relroot, prefix)
    if not config or not bool(config.get("enabled", False)):
        result["enabled"] = False
        return result
    configured_source_tables = _mapping(config.get("source_tables"))
    if configured_source_tables:
        result["source_tables"] = {
            str(key): _join_relative(output_relroot, str(value))
            for key, value in configured_source_tables.items()
            if value is not None
        }

    filters = _mapping(config.get("filters")) or {"analysis_variant": "main", "family_id": "primary_main"}
    phase_subject_rows = filter_rows(phase_result.get("subject_rows", []), filters)
    phase_stats_rows = filter_rows(phase_result.get("stats_rows", []), filters)
    roi_subject_rows = filter_rows(roi_result.get("subject_rows", []), filters)
    roi_stats_rows = filter_rows(roi_result.get("stats_rows", []), filters)

    phase_order = _text_sequence(config.get("phase_order"))
    if not phase_order:
        phases = {row["phase_id"] for row in chain(phase_subject_rows, phase_stats_rows) if row.get("phase_id")}
        phase_order = tuple(phase for phase in ("encoding", "recognition") if phase in phases) or tuple(sorted(phases))
    roi_order = _text_sequence(config.get("roi_order")) or tuple(
        sorted({row["roi_label"] for row in chain(roi_subject_rows, roi_stats_rows) if row.get("roi_label")})
    )
    encoding_rois = _manuscript_phase_rois(config, "encoding", roi_order, roi_stats_rows, result["errors"])
    recognition_rois = _manuscript_phase_rois(config, "recognition", roi_order, roi_stats_rows, result["errors"])
    for key, stats, order in (("phase_id", phase_stats_rows, phase_order), ("roi_label", roi_stats_rows, roi_order)):
        values = [row[key] for row in stats]
        if not values or len(set(values)) != len(values) or set(order) != set(values) or len(order) != len(values):
            setting = "phase_order" if key == "phase_id" else "roi_order"
            result["errors"].append(f"Manuscript {setting} must list every selected {key} once, with one inference cell per label. Check filters.")
    if not phase_subject_rows or not roi_subject_rows:
        result["errors"].append("Manuscript filters must retain complete participant cells.")
    if result["errors"]:
        return result
    jitter_seed = int(config.get("jitter_seed", 3107))
    jitter_width = float(config.get("jitter_width", 0.08))
    phase_subject_plot = _manuscript_phase_subject_rows(
        phase_subject_rows,
        labels=labels,
        phase_order=phase_order,
        jitter_seed=jitter_seed,
        jitter_width=jitter_width,
    )
    phase_stats_plot = _manuscript_phase_stats_rows(
        phase_stats_rows,
        labels=labels,
        phase_order=phase_order,
    )
    roi_subject_plot = _manuscript_roi_subject_rows(
        roi_subject_rows,
        labels=labels,
        roi_order=roi_order,
        jitter_seed=jitter_seed,
        jitter_width=jitter_width,
    )
    roi_stats_plot = _manuscript_roi_stats_rows(
        roi_stats_rows,
        labels=labels,
        roi_order=roi_order,
    )
    expected_errors = _manuscript_expected_count_errors(
        _mapping(config.get("expected_counts")),
        {
            "phase_subject_values": len(phase_subject_plot),
            "phase_stats": len(phase_stats_plot),
            "roi_subject_values": len(roi_subject_plot),
            "roi_stats": len(roi_stats_plot),
        },
    )
    result["errors"].extend(expected_errors)
    result["phase_subject_rows"] = _ordered_rows(phase_subject_plot, MANUSCRIPT_PHASE_SUBJECT_COLUMNS)
    result["phase_stats_rows"] = _ordered_rows(phase_stats_plot, MANUSCRIPT_PHASE_STATS_COLUMNS)
    result["roi_subject_rows"] = _ordered_rows(roi_subject_plot, MANUSCRIPT_ROI_SUBJECT_COLUMNS)
    result["roi_stats_rows"] = _ordered_rows(roi_stats_plot, MANUSCRIPT_ROI_STATS_COLUMNS)

    figure_defaults = _mapping(config.get("figure_defaults"))
    output_formats = _text_sequence(config.get("output_formats")) or OUTPUT_FORMATS
    figures = _mapping(config.get("figures"))
    result["figures"] = [
        _manuscript_figure_record(
            "manuscript_primary_main_phase_pooled",
            "manuscript_phase_pooled_violin_dot",
            _mapping(figures.get("phase_pooled_violin_dot")),
            figure_defaults=figure_defaults,
            output_root=output_root,
            output_relroot=output_relroot,
            basename=str(
                _mapping(figures.get("phase_pooled_violin_dot")).get("output_basename")
                or f"{prefix}_desc-ManuscriptPrimaryMainPhasePooledCrossnobisViolinDot"
            ),
            output_formats=output_formats,
            plot_rows=result["phase_subject_rows"],
            summary_rows=result["phase_stats_rows"],
            source_tables=result["source_tables"],
            filters=filters,
        ),
        _manuscript_figure_record(
            "manuscript_primary_main_roi_forest",
            "manuscript_roi_forest",
            _mapping(figures.get("roi_forest")),
            figure_defaults=figure_defaults,
            output_root=output_root,
            output_relroot=output_relroot,
            basename=str(
                _mapping(figures.get("roi_forest")).get("output_basename")
                or f"{prefix}_desc-ManuscriptPrimaryMainROICrossnobisForest"
            ),
            output_formats=output_formats,
            plot_rows=result["roi_stats_rows"],
            summary_rows=result["roi_stats_rows"],
            source_tables=result["source_tables"],
            filters=filters,
        ),
        _manuscript_figure_record(
            "manuscript_primary_main_encoding_roi_dot_ci",
            "manuscript_roi_dot_ci",
            _mapping(figures.get("encoding_roi_dot_ci")),
            figure_defaults=figure_defaults,
            output_root=output_root,
            output_relroot=output_relroot,
            basename=str(
                _mapping(figures.get("encoding_roi_dot_ci")).get("output_basename")
                or f"{prefix}_desc-ManuscriptPrimaryMainEncodingROICrossnobisDotCI"
            ),
            output_formats=output_formats,
            plot_rows=[row for row in result["roi_subject_rows"] if row.get("phase_id") == "encoding" and row.get("roi_label") in encoding_rois],
            summary_rows=[row for row in result["roi_stats_rows"] if row.get("phase_id") == "encoding" and row.get("roi_label") in encoding_rois],
            source_tables=result["source_tables"],
            filters={**dict(filters), "phase_id": "encoding"},
        ),
        _manuscript_figure_record(
            "manuscript_primary_main_recognition_roi_dot_ci",
            "manuscript_roi_dot_ci",
            _mapping(figures.get("recognition_roi_dot_ci")),
            figure_defaults=figure_defaults,
            output_root=output_root,
            output_relroot=output_relroot,
            basename=str(
                _mapping(figures.get("recognition_roi_dot_ci")).get("output_basename")
                or f"{prefix}_desc-ManuscriptPrimaryMainRecognitionROICrossnobisDotCI"
            ),
            output_formats=output_formats,
            plot_rows=[row for row in result["roi_subject_rows"] if row.get("phase_id") == "recognition" and row.get("roi_label") in recognition_rois],
            summary_rows=[row for row in result["roi_stats_rows"] if row.get("phase_id") == "recognition" and row.get("roi_label") in recognition_rois],
            source_tables=result["source_tables"],
            filters={**dict(filters), "phase_id": "recognition"},
        ),
    ]
    for figure in result["figures"]:
        if not figure["summary_rows"]:
            result["errors"].append(f"Figure {figure['figure_id']} has no selected cells. Check ROI order and filters.")
        basename = str(figure["config"].get("output_basename", ""))
        check_entities(figure["summary_rows"], {}, figure["figure_id"], result["errors"], basename=basename)
    return result


def _empty_manuscript_primary_result(output_root: Path, output_relroot: str, prefix: str) -> dict[str, Any]:
    source_tables = {
        "phase_subject_values": _join_relative(output_relroot, f"tables/{prefix}_desc-SubjectLevelPhasePooledGroupInference_subjectValues.tsv"),
        "phase_stats": _join_relative(output_relroot, f"tables/{prefix}_desc-SubjectLevelPhasePooledGroupInference_stats.tsv"),
        "roi_subject_values": _join_relative(output_relroot, f"tables/{prefix}_desc-SubjectLevelROIGroupInference_subjectValues.tsv"),
        "roi_stats": _join_relative(output_relroot, f"tables/{prefix}_desc-SubjectLevelROIGroupInference_stats.tsv"),
    }
    return {
        "enabled": True,
        "family": "ManuscriptPrimaryMainFigures",
        "source_tables": source_tables,
        "companion_outputs": {
            "phase_subject_values": _target(output_root, output_relroot, f"tables/{prefix}_desc-ManuscriptPrimaryMainPhasePooled_subjectValues.tsv"),
            "phase_stats": _target(output_root, output_relroot, f"tables/{prefix}_desc-ManuscriptPrimaryMainPhasePooled_stats.tsv"),
            "roi_subject_values": _target(output_root, output_relroot, f"tables/{prefix}_desc-ManuscriptPrimaryMainROI_subjectValues.tsv"),
            "roi_stats": _target(output_root, output_relroot, f"tables/{prefix}_desc-ManuscriptPrimaryMainROI_stats.tsv"),
        },
        "phase_subject_rows": [],
        "phase_stats_rows": [],
        "roi_subject_rows": [],
        "roi_stats_rows": [],
        "figures": [],
        "warnings": [],
        "errors": [],
    }


def _manuscript_figure_record(
    figure_id: str,
    kind: str,
    config: Mapping[str, Any],
    *,
    figure_defaults: Mapping[str, Any],
    output_root: Path,
    output_relroot: str,
    basename: str,
    output_formats: Sequence[str],
    plot_rows: Sequence[Mapping[str, Any]],
    summary_rows: Sequence[Mapping[str, Any]],
    source_tables: Mapping[str, str],
    filters: Mapping[str, Any],
) -> dict[str, Any]:
    merged_config = {**dict(figure_defaults), **dict(config)}
    outputs = _manuscript_figure_outputs(output_root, output_relroot, basename, output_formats=output_formats)
    return {
        "figure_id": str(config.get("figure_id") or figure_id),
        "kind": kind,
        "config": merged_config,
        "outputs": outputs,
        "plot_rows": [dict(row) for row in plot_rows],
        "summary_rows": [dict(row) for row in summary_rows],
        "warnings": [],
        "errors": [],
        "manifest": {
            "figure_id": str(config.get("figure_id") or figure_id),
            "figure_family": "ManuscriptPrimaryMainFigures",
            "kind": kind,
            "source_tables": dict(source_tables),
            "filters": dict(filters),
            "row_counts": {"plot_data": len(plot_rows), "summary": len(summary_rows)},
            "outputs": {key: value["relative_path"] for key, value in outputs.items()},
            "layout_warnings": [],
            "executed": False,
            "editable_text": {"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42},
            "recomputed_statistics": False,
            "recomputed_mvpa_distances": False,
        },
    }


def _manuscript_figure_outputs(output_root: Path, output_relroot: str, basename: str, *, output_formats: Sequence[str]) -> dict[str, dict[str, Any]]:
    outputs = {f"figure_{fmt}": _target(output_root, output_relroot, f"figures/{basename}.{fmt}") for fmt in output_formats}
    outputs["plot_data_tsv"] = _target(output_root, output_relroot, f"figures/{basename}_plot-data.tsv")
    outputs["summary_tsv"] = _target(output_root, output_relroot, f"figures/{basename}_summary.tsv")
    outputs["manifest_json"] = _target(output_root, output_relroot, f"figures/{basename}_manifest.json")
    return outputs


def _write_manuscript_primary_outputs(result: Mapping[str, Any], plt: Any) -> dict[str, Any]:
    if not result.get("enabled", True):
        return dict(result)
    updated = dict(result)
    companion_outputs = _mapping(updated.get("companion_outputs"))
    _write_tsv_atomic(Path(_mapping(companion_outputs.get("phase_subject_values")).get("path", "")), updated.get("phase_subject_rows", []))
    _write_tsv_atomic(Path(_mapping(companion_outputs.get("phase_stats")).get("path", "")), updated.get("phase_stats_rows", []))
    _write_tsv_atomic(Path(_mapping(companion_outputs.get("roi_subject_values")).get("path", "")), updated.get("roi_subject_rows", []))
    _write_tsv_atomic(Path(_mapping(companion_outputs.get("roi_stats")).get("path", "")), updated.get("roi_stats_rows", []))
    written_figures = []
    write_errors: list[str] = []
    for figure in updated.get("figures", []):
        figure = dict(figure)
        outputs = _mapping(figure.get("outputs"))
        _write_tsv_atomic(Path(_mapping(outputs.get("plot_data_tsv")).get("path", "")), figure.get("plot_rows", []))
        _write_tsv_atomic(Path(_mapping(outputs.get("summary_tsv")).get("path", "")), figure.get("summary_rows", []))
        layout_warnings: list[str] = []
        figure_errors = list(figure.get("errors", []))
        try:
            layout_warnings = _render_manuscript_figure(plt, figure)
        except Exception as exc:
            figure_errors.append(f"Manuscript-primary figure {figure.get('figure_id')} failed to render ({type(exc).__name__}).")
        manifest = dict(_mapping(figure.get("manifest")))
        manifest["layout_warnings"] = layout_warnings
        manifest["layout_warning_count"] = len(layout_warnings)
        manifest["layout_status"] = "ok" if not layout_warnings else "warning"
        manifest["executed"] = True
        figure["warnings"] = [*list(figure.get("warnings", [])), *layout_warnings]
        if layout_warnings and bool(_mapping(figure.get("config")).get("fail_on_layout_warning", False)):
            figure_errors.append(f"Manuscript-primary figure {figure.get('figure_id')} failed layout QC: {'; '.join(layout_warnings)}")
        figure["errors"] = figure_errors
        figure["manifest"] = manifest
        _write_json_atomic(Path(_mapping(outputs.get("manifest_json")).get("path", "")), manifest)
        write_errors.extend(figure_errors)
        written_figures.append(figure)
    updated["figures"] = written_figures
    updated["warnings"] = _unique([warning for figure in written_figures for warning in figure.get("warnings", [])])
    updated["errors"] = _unique([*list(updated.get("errors", [])), *write_errors])
    return updated


def _manuscript_phase_subject_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    labels: Mapping[str, Any],
    phase_order: Sequence[str],
    jitter_seed: int,
    jitter_width: float,
) -> list[dict[str, Any]]:
    positions = {phase: index + 1 for index, phase in enumerate(phase_order)}
    rng = random.Random(jitter_seed)
    output: list[dict[str, Any]] = []
    for row in _sort_by_order(rows, "phase_id", phase_order):
        phase_id = str(row.get("phase_id", ""))
        x_position = float(positions.get(phase_id, len(positions) + 1))
        value = row.get("crossnobis", "")
        output.append(
            {
                **row,
                "phase_display_label": _display_label(labels, "phase_display_labels", phase_id),
                "plot_value": value,
                "x_position": x_position,
                "jittered_x_position": x_position + rng.uniform(-jitter_width, jitter_width),
            }
        )
    return output


def _manuscript_phase_stats_rows(rows: Sequence[Mapping[str, Any]], *, labels: Mapping[str, Any], phase_order: Sequence[str]) -> list[dict[str, Any]]:
    positions = {phase: index + 1 for index, phase in enumerate(phase_order)}
    output: list[dict[str, Any]] = []
    for row in _sort_by_order(rows, "phase_id", phase_order):
        phase_id = str(row.get("phase_id", ""))
        output.append(
            {
                **row,
                "phase_display_label": row.get("phase_display_label") or _display_label(labels, "phase_display_labels", phase_id),
                "x_position": float(positions.get(phase_id, len(positions) + 1)),
            }
        )
    return output


def _manuscript_roi_subject_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    labels: Mapping[str, Any],
    roi_order: Sequence[str],
    jitter_seed: int,
    jitter_width: float,
) -> list[dict[str, Any]]:
    positions = {roi: index for index, roi in enumerate(roi_order)}
    rng = random.Random(jitter_seed + 101)
    output: list[dict[str, Any]] = []
    for row in _sort_by_order(rows, "roi_label", roi_order):
        roi_label = str(row.get("roi_label", ""))
        y_position = float(positions.get(roi_label, len(positions)))
        value = row.get("crossnobis", "")
        output.append(
            {
                **row,
                "roi_display_label": _display_label(labels, "roi_display_labels", roi_label),
                "plot_value": value,
                "x_position": value,
                "y_position": y_position,
                "jittered_y_position": y_position + rng.uniform(-jitter_width, jitter_width),
            }
        )
    return output


def _manuscript_roi_stats_rows(rows: Sequence[Mapping[str, Any]], *, labels: Mapping[str, Any], roi_order: Sequence[str]) -> list[dict[str, Any]]:
    positions = {roi: index for index, roi in enumerate(roi_order)}
    output: list[dict[str, Any]] = []
    for row in _sort_by_order(rows, "roi_label", roi_order):
        roi_label = str(row.get("roi_label", ""))
        output.append(
            {
                **row,
                "roi_display_label": row.get("roi_display_label") or _display_label(labels, "roi_display_labels", roi_label),
                "y_position": float(positions.get(roi_label, len(positions))),
            }
        )
    return output


def _render_manuscript_figure(plt: Any, figure: Mapping[str, Any]) -> list[str]:
    config = _mapping(figure.get("config"))
    kind = str(figure.get("kind", ""))
    plot_rows = list(figure.get("plot_rows", []))
    summary_rows = list(figure.get("summary_rows", []))
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    size = _mapping(config.get("figure_size"))
    width = float(size.get("width_inches", 8.0))
    height = float(size.get("height_inches", 5.0))
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=False)
    if kind == "manuscript_phase_pooled_violin_dot":
        _draw_manuscript_phase_violin_dot(ax, plot_rows, summary_rows, config)
    elif kind == "manuscript_roi_forest":
        _draw_manuscript_roi_forest(ax, summary_rows, config)
    elif kind == "manuscript_roi_dot_ci":
        _draw_manuscript_roi_dot_ci(ax, plot_rows, summary_rows, config)
    else:
        raise RuntimeError(f"Unsupported manuscript-primary figure kind: {kind}.")
    ax.set_title(str(config.get("title") or figure.get("figure_id") or ""), pad=float(config.get("title_pad", 12)))
    fig.tight_layout(pad=float(config.get("layout_pad", 1.4)))
    _apply_manuscript_margins(fig, kind, plot_rows, summary_rows, config)
    fig.canvas.draw()
    warnings = _figure_layout_warnings(fig, config)
    outputs = _mapping(figure.get("outputs"))
    for key, record in outputs.items():
        if not key.startswith("figure_"):
            continue
        fig.savefig(str(_mapping(record).get("path")), dpi=int(config.get("dpi", 300)))
    plt.close(fig)
    return warnings


def _apply_manuscript_margins(
    fig: Any,
    kind: str,
    plot_rows: Sequence[Mapping[str, Any]],
    summary_rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> None:
    if "left_margin" in config:
        left = float(config["left_margin"])
    elif kind in {"manuscript_roi_forest", "manuscript_roi_dot_ci"}:
        labels = [str(row.get("roi_display_label") or row.get("roi_label") or "") for row in [*plot_rows, *summary_rows]]
        max_chars = max((len(label) for label in labels), default=10)
        left = min(0.5, max(0.22, 0.12 + max_chars * 0.006))
    else:
        left = 0.17
    bottom = float(config.get("bottom_margin", 0.28))
    right = float(config.get("right_margin", 0.86))
    top = float(config.get("top_margin", 0.90))
    fig.subplots_adjust(left=left, bottom=bottom, right=right, top=top)


def _draw_manuscript_phase_violin_dot(ax: Any, plot_rows: Sequence[Mapping[str, Any]], summary_rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> None:
    positions = sorted({_float(row.get("x_position")) for row in [*plot_rows, *summary_rows] if _float(row.get("x_position")) is not None})
    labels_by_position = {
        _float(row.get("x_position")): str(row.get("phase_display_label") or row.get("phase_id") or "")
        for row in [*summary_rows, *plot_rows]
        if _float(row.get("x_position")) is not None
    }
    values_by_position: dict[float, list[float]] = {float(position): [] for position in positions}
    for row in plot_rows:
        position = _float(row.get("x_position"))
        value = _float(row.get("plot_value") or row.get("crossnobis"))
        if position is not None and value is not None:
            values_by_position.setdefault(float(position), []).append(value)
    if bool(config.get("violin", True)) and positions:
        ax.violinplot([values_by_position.get(float(position), []) for position in positions], positions=positions, showmeans=False, showextrema=False)
    for row in plot_rows:
        value = _float(row.get("plot_value") or row.get("crossnobis"))
        jittered = _float(row.get("jittered_x_position"))
        if value is not None and jittered is not None:
            ax.scatter([jittered], [value], s=float(config.get("dot_size", 18)), alpha=float(config.get("dot_alpha", 0.72)), color=str(config.get("dot_color", "#2f6f4e")), linewidths=0)
    for row in summary_rows:
        position = _float(row.get("x_position"))
        mean = _float(row.get("mean_crossnobis"))
        if position is None or mean is None:
            continue
        yerr = error_lengths(row, mean)
        ax.errorbar([position], [mean], yerr=yerr, fmt="D", color=str(config.get("mean_color", "#111111")), ecolor=str(config.get("mean_color", "#111111")), capsize=4, markersize=6)
    ax.axhline(0.0, linestyle="--", color="0.4", linewidth=1)
    ax.set_xticks(positions)
    ax.set_xticklabels([labels_by_position.get(float(position), str(position)) for position in positions])
    ax.set_ylabel(str(config.get("ylabel") or "Mean crossnobis distance across configured ROIs"))
    ax.set_xlabel(str(config.get("xlabel") or ""))
    _set_numeric_ylim(ax, [*(_float(row.get("plot_value") or row.get("crossnobis")) for row in plot_rows), *(_float(row.get("ci_low")) for row in summary_rows), *(_float(row.get("ci_high")) for row in summary_rows)])


def _draw_forest_points(
    ax: Any, rows: Sequence[Mapping[str, Any]], positions: Sequence[float], *, color: str, capsize: int,
) -> None:
    for row, position in zip(rows, positions, strict=True):
        mean = row["mean_crossnobis"]
        ax.errorbar([mean], [position], xerr=error_lengths(row, mean), fmt="D", color=color,
                    ecolor=color, capsize=capsize, markersize=6)


def _draw_manuscript_roi_forest(ax: Any, summary_rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> None:
    ordered = sorted(summary_rows, key=lambda row: _float(row.get("y_position")) or 0.0)
    y_positions = [_float(row.get("y_position")) or 0.0 for row in ordered]
    labels = [str(row.get("roi_display_label") or row.get("roi_label") or "") for row in ordered]
    _draw_forest_points(ax, ordered, y_positions, color=str(config.get("mean_color", "#1f4e79")), capsize=4)
    ax.axvline(0.0, linestyle="--", color="0.4", linewidth=1)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel(str(config.get("xlabel") or "Mean crossnobis distance"))
    ax.set_ylabel(str(config.get("ylabel") or ""))
    _set_numeric_xlim(ax, [_float(row[key]) for row in ordered for key in ("mean_crossnobis", "ci_low", "ci_high")])
    ax.invert_yaxis()


def _draw_manuscript_roi_dot_ci(ax: Any, plot_rows: Sequence[Mapping[str, Any]], summary_rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> None:
    ordered_stats = sorted(summary_rows, key=lambda row: _float(row.get("y_position")) or 0.0)
    y_positions = [_float(row.get("y_position")) or 0.0 for row in ordered_stats]
    labels = [str(row.get("roi_display_label") or row.get("roi_label") or "") for row in ordered_stats]
    for row in plot_rows:
        value = _float(row.get("plot_value") or row.get("crossnobis"))
        y_position = _float(row.get("jittered_y_position") or row.get("y_position"))
        if value is not None and y_position is not None:
            ax.scatter([value], [y_position], s=float(config.get("dot_size", 14)), alpha=float(config.get("dot_alpha", 0.62)), color=str(config.get("dot_color", "#2f6f4e")), linewidths=0)
    _draw_forest_points(ax, ordered_stats, y_positions, color=str(config.get("mean_color", "#111111")), capsize=4)
    ax.axvline(0.0, linestyle="--", color="0.4", linewidth=1)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel(str(config.get("xlabel") or "Crossnobis distance"))
    ax.set_ylabel(str(config.get("ylabel") or ""))
    values = [_float(row.get("plot_value") or row.get("crossnobis")) for row in plot_rows]
    values.extend(_float(row[key]) for row in ordered_stats for key in ("mean_crossnobis", "ci_low", "ci_high"))
    _set_numeric_xlim(ax, values)
    ax.invert_yaxis()


def _set_numeric_ylim(ax: Any, values: Sequence[float | None]) -> None:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not clean:
        return
    low = min(clean)
    high = max(clean)
    spread = high - low or max(abs(high), 0.01)
    ax.set_ylim(low - spread * 0.18, high + spread * 0.22)


def _set_numeric_xlim(ax: Any, values: Sequence[float | None]) -> None:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not clean:
        return
    low = min(clean)
    high = max(clean)
    spread = high - low or max(abs(high), 0.01)
    ax.set_xlim(low - spread * 0.18, high + spread * 0.22)


def _figure_layout_warnings(fig: Any, config: Mapping[str, Any]) -> list[str]:
    warnings: list[str] = []
    renderer = fig.canvas.get_renderer()
    width = fig.bbox.width
    height = fig.bbox.height
    max_label_chars = int(config.get("max_label_chars", 96))
    for artist in fig.findobj():
        if not hasattr(artist, "get_window_extent") or not hasattr(artist, "get_text"):
            continue
        text = str(artist.get_text())
        if not text:
            continue
        if len(text) > max_label_chars:
            warnings.append(f"text label exceeds configured maximum length: {text[:40]}")
        try:
            bbox = artist.get_window_extent(renderer=renderer)
        except Exception:
            continue
        if bbox.width <= 0 or bbox.height <= 0:
            continue
        if bbox.x0 < -1 or bbox.y0 < -1 or bbox.x1 > width + 1 or bbox.y1 > height + 1:
            warnings.append(f"text artist is outside figure bounds: {text[:40]}")
    return _unique(warnings)


def _manuscript_expected_count_errors(expected: Mapping[str, Any], actual: Mapping[str, int]) -> list[str]:
    errors: list[str] = []
    for key, value in expected.items():
        expected_value = _float(value)
        if expected_value is None:
            continue
        actual_value = int(actual.get(str(key), 0))
        if actual_value != int(expected_value):
            errors.append(f"ManuscriptPrimaryMainFigures expected {key}={int(expected_value)} but found {actual_value}.")
    return errors


def _sort_by_order(rows: Sequence[Mapping[str, Any]], key: str, order: Sequence[str]) -> list[Mapping[str, Any]]:
    positions = {value: index for index, value in enumerate(order)}
    return sorted(
        rows,
        key=lambda row: (positions.get(str(row.get(key, "")), len(positions)), str(row.get(key, "")), str(row.get("participant_id", ""))),
    )


def _label_figure_cells(
    plot_rows: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    figure: Mapping[str, Any],
    *,
    phase: bool,
    errors: list[str],
) -> None:
    category = "phase_id" if phase else "roi_label"
    columns = ("analysis_variant", "family_id", "phase_id", "contrast_id", "roi_set_id" if phase else "roi_label")
    display = _mapping(figure.get("display_labels"))
    counts = _group_rows(summaries, (category,))
    labels = {}
    for summary in summaries:
        key = tuple(summary[column] for column in columns)
        raw = summary[category]
        label = str(display.get(raw, summary.get("phase_display_label" if phase else "roi_display_label") or raw))
        same_category = counts[(raw,)]
        if len(same_category) > 1:
            details = [summary[column] for column in columns if len({row[column] for row in same_category}) > 1]
            label = " · ".join([label, *details])
        labels[key] = label
        summary["cell_label"] = label
    if len(set(labels.values())) != len(summaries):
        errors.append("Figure labels must distinguish all inference cells. Check display_labels.")
    for row in plot_rows:
        key = tuple(row[column] for column in columns)
        if key not in labels:
            errors.append("Figure filters must select complete inference cells.")
            return
        row["cell_label"] = labels[key]


def _prepare_figures(
    *,
    roi_result: Mapping[str, Any],
    phase_result: Mapping[str, Any],
    config: Mapping[str, Any],
    labels: Mapping[str, Any],
    output_root: Path,
    output_relroot: str,
    prefix: str,
) -> list[dict[str, Any]]:
    figure_defs = config.get("items")
    if not isinstance(figure_defs, Sequence) or isinstance(figure_defs, (str, bytes, bytearray)):
        figure_defs = [
            {"figure_id": "roi_group_inference_forest", "kind": "roi_group_forest", "title": "ROI group inference"},
            {"figure_id": "roi_group_inference_violin_dot", "kind": "roi_group_violin_dot", "title": "ROI subject values"},
            {"figure_id": "phase_pooled_group_inference_violin_dot", "kind": "phase_pooled_violin_dot", "title": "Phase-pooled subject values"},
        ]
        figure_defs = [item for item in figure_defs
                       if (phase_result if item["kind"].startswith("phase") else roi_result)["enabled"]]
    results: list[dict[str, Any]] = []
    for figure in figure_defs:
        if not isinstance(figure, Mapping) or not bool(figure.get("enabled", True)):
            continue
        kind = str(figure.get("kind") or "")
        desc = str(figure.get("output_desc") or _default_figure_desc(kind))
        basename = str(figure.get("output_basename") or f"{prefix}_desc-{desc}")
        outputs = _figure_outputs(output_root, output_relroot, basename)
        normalized_kind = _normalize_figure_kind(kind)
        if normalized_kind not in ("roi_group_forest", "roi_group_violin_dot", "phase_pooled_violin_dot"):
            results.append({"figure_id": str(figure.get("figure_id") or kind), "kind": kind, "outputs": outputs, "plot_rows": [], "summary_rows": [], "manifest": {}, "warnings": [], "errors": [f"Unsupported publication figure kind: {kind}."]})
            continue
        errors: list[str] = []
        filters = _mapping(figure.get("filters"))
        phase = normalized_kind == "phase_pooled_violin_dot"
        source = phase_result if phase else roi_result
        summaries = filter_rows(source.get("stats_rows", []), filters)
        points = summaries if normalized_kind == "roi_group_forest" else filter_rows(source.get("subject_rows", []), filters)
        # Labels belong to this figure, including separate forest plot and summary rows.
        plot_rows = [dict(row) for row in points]
        summary_rows = [dict(row) for row in summaries]
        if not plot_rows or not summary_rows:
            errors.append(f"Figure {kind} selected no complete inference cells. Check filters and enabled tables.")
        check_entities(summary_rows, {}, kind, errors, basename=basename)
        _label_figure_cells(plot_rows, summary_rows, figure, phase=phase, errors=errors)
        results.append(
            {
                "figure_id": str(figure.get("figure_id") or kind),
                "kind": normalized_kind,
                "config": dict(figure),
                "outputs": outputs,
                "plot_rows": plot_rows,
                "summary_rows": summary_rows,
                "manifest": {
                    "figure_id": str(figure.get("figure_id") or kind),
                    "kind": kind,
                    "editable_text": {"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42},
                    "row_counts": {"plot_data": len(plot_rows), "summary": len(summary_rows)},
                },
                "warnings": [],
                "errors": errors,
            }
        )
    return results


def _write_figures(figure_results: Sequence[Mapping[str, Any]], plt: Any) -> None:
    for figure in figure_results:
        outputs = figure["outputs"]
        _write_tsv_atomic(Path(outputs["plot_data_tsv"]["path"]), figure.get("plot_rows", []))
        _write_tsv_atomic(Path(outputs["summary_tsv"]["path"]), figure.get("summary_rows", []))
        _write_json_atomic(Path(outputs["manifest_json"]["path"]), figure.get("manifest", {}))
        _render_publication_figure(plt, figure)


def _render_publication_figure(plt: Any, figure: Mapping[str, Any]) -> None:
    config = _mapping(figure.get("config"))
    plot_rows = list(figure.get("plot_rows", []))
    kind = _normalize_figure_kind(str(figure.get("kind")))
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    width = float(_mapping(config.get("figure_size")).get("width_inches", 8.0))
    height = float(_mapping(config.get("figure_size")).get("height_inches", 5.0))
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
    title = str(config.get("title") or figure.get("figure_id") or "")
    ylabel = str(config.get("ylabel") or "Crossnobis distance")
    xlabel = str(config.get("xlabel") or "")
    if kind == "roi_group_forest":
        labels = [row["cell_label"] for row in plot_rows]
        y_positions = list(range(len(labels)))
        _draw_forest_points(ax, plot_rows, y_positions, color="#1f4e79", capsize=3)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels)
        ax.axvline(0.0, linestyle="--", color="0.4", linewidth=1)
        ax.set_xlabel(ylabel)
    else:
        summaries = {row["cell_label"]: row for row in figure["summary_rows"]}
        category_key = "cell_label"
        categories = sorted({str(row.get(category_key, "")) for row in plot_rows if row.get(category_key)})
        by_category = {category: [_float(row.get("crossnobis")) for row in plot_rows if str(row.get(category_key, "")) == category] for category in categories}
        positions = list(range(1, len(categories) + 1))
        if bool(config.get("violin", True)) and categories:
            ax.violinplot([[value for value in by_category[category] if value is not None] for category in categories], positions=positions, showmeans=False, showextrema=False)
        rng = random.Random(int(config.get("jitter_seed", 123)))
        for position, category in zip(positions, categories, strict=False):
            values = [value for value in by_category[category] if value is not None]
            xs = [position + rng.uniform(-0.08, 0.08) for _ in values]
            ax.scatter(xs, values, s=16, alpha=0.75, color="#2f6f4e")
            summary = summaries[category]
            mean = summary["mean_crossnobis"]
            ax.errorbar([position], [mean], yerr=error_lengths(summary, mean), fmt="D", color="#111111", capsize=4)
        ax.set_xticks(positions)
        ax.set_xticklabels(categories, rotation=float(config.get("tick_rotation", 25)), ha="right")
        ax.axhline(0.0, linestyle="--", color="0.4", linewidth=1)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
    ax.set_title(title, pad=12)
    for fmt in OUTPUT_FORMATS:
        fig.savefig(figure["outputs"][f"figure_{fmt}"]["path"], dpi=int(config.get("dpi", 300)))
    plt.close(fig)


def _write_family_outputs(result: Mapping[str, Any]) -> None:
    outputs = result["outputs"]
    _write_tsv_atomic(Path(outputs["stats_tsv"]["path"]), result.get("stats_rows", []))
    _write_tsv_atomic(Path(outputs["table_tsv"]["path"]), result.get("table_rows", []))
    _write_tsv_atomic(Path(outputs["table_full_precision_tsv"]["path"]), result.get("table_full_precision_rows", []))
    _write_tsv_atomic(Path(outputs["subject_values_tsv"]["path"]), result.get("subject_rows", []))
    _write_json_atomic(Path(outputs["manifest_json"]["path"]), result.get("manifest", {}))


def _write_rdm_outputs(result: Mapping[str, Any]) -> None:
    outputs = result["outputs"]
    _write_tsv_atomic(Path(outputs["stats_tsv"]["path"]), result.get("stats_rows", []))
    _write_tsv_atomic(Path(outputs["table_tsv"]["path"]), result.get("table_rows", []))
    _write_json_atomic(Path(outputs["manifest_json"]["path"]), result.get("manifest", {}))


def _compact_table_rows(rows: Sequence[Mapping[str, Any]], *, labels: Mapping[str, Any], config: Mapping[str, Any], full_precision: bool = False) -> list[dict[str, Any]]:
    columns = _text_sequence(config.get("columns")) or DEFAULT_COMPACT_COLUMNS
    output: list[dict[str, Any]] = []
    for row in rows:
        mean, interval = _formatted_mean_interval(row, full_precision=full_precision)
        label = row.get("roi_display_label") or row.get("roi_set_display_label") or row.get("roi_label") or row.get("roi_set_id") or ""
        values = {
            "Functional ROIs": label,
            "Functional ROI": label,
            "ROI": label,
            "Analysis": _display_label(labels, "analysis_variant_display_labels", str(row.get("analysis_variant", ""))),
            "Contrast": row.get("contrast_display_label") or row.get("contrast_id", ""),
            "N": row.get("N", ""),
            "Mean Distance": mean,
            "95% CI": interval,
            "Effect Size": _format_number(row.get("dz"), full_precision=full_precision),
            "Permutation": _format_number(row.get("p_signflip"), full_precision=full_precision),
            "qFDR": _format_number(row.get("q_FDR"), full_precision=full_precision),
            "SD": _format_number(row.get("SD"), full_precision=full_precision),
            "p_signflip": _format_number(row.get("p_signflip"), full_precision=full_precision),
            "q_FDR": _format_number(row.get("q_FDR"), full_precision=full_precision),
            "dz": _format_number(row.get("dz"), full_precision=full_precision),
            "Crossnobis M [95% CI]": f"{mean} {interval}".rstrip(),
        }
        output.append({column: values.get(column, row.get(column, "")) for column in columns})
    return output


def _rdm_compact_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        mean, interval = _formatted_mean_interval(row)
        output.append({
            "RDM": row.get("rdm_id", ""),
            "Condition A": row.get("condition_a_label", ""),
            "Condition B": row.get("condition_b_label", ""),
            "N": row.get("N", ""),
            "Count source": row["count_source"],
            "Mean Distance": mean,
            "Reported CI": interval,
            "CI level": row["ci_level"],
            "CI method": row["ci_method"],
        })
    return output


def _empty_family_result(desc: str, output_root: Path, output_relroot: str, prefix: str) -> dict[str, Any]:
    outputs = _family_outputs(output_root, output_relroot, prefix, desc)
    return {
        "enabled": True,
        "desc": desc,
        "outputs": outputs,
        "stats_rows": [],
        "table_rows": [],
        "table_full_precision_rows": [],
        "subject_rows": [],
        "manifest": {},
        "warnings": [],
        "errors": [],
    }


def _empty_rdm_result(output_root: Path, output_relroot: str, prefix: str) -> dict[str, Any]:
    desc = "RDMGroupSummary"
    return {
        "enabled": True,
        "desc": desc,
        "outputs": {
            "stats_tsv": _target(output_root, output_relroot, f"tables/{prefix}_desc-{desc}_stats.tsv"),
            "table_tsv": _target(output_root, output_relroot, f"tables/{prefix}_desc-{desc}_table.tsv"),
            "manifest_json": _target(output_root, output_relroot, f"tables/{prefix}_desc-{desc}_manifest.json"),
        },
        "stats_rows": [],
        "table_rows": [],
        "manifest": {},
        "warnings": [],
        "errors": [],
    }


def _family_outputs(output_root: Path, output_relroot: str, prefix: str, desc: str) -> dict[str, dict[str, Any]]:
    return {
        "stats_tsv": _target(output_root, output_relroot, f"tables/{prefix}_desc-{desc}_stats.tsv"),
        "table_tsv": _target(output_root, output_relroot, f"tables/{prefix}_desc-{desc}_table.tsv"),
        "table_full_precision_tsv": _target(output_root, output_relroot, f"tables/{prefix}_desc-{desc}_tableFullPrecision.tsv"),
        "subject_values_tsv": _target(output_root, output_relroot, f"tables/{prefix}_desc-{desc}_subjectValues.tsv"),
        "manifest_json": _target(output_root, output_relroot, f"tables/{prefix}_desc-{desc}_manifest.json"),
    }


def _figure_outputs(output_root: Path, output_relroot: str, basename: str) -> dict[str, dict[str, Any]]:
    outputs = {f"figure_{fmt}": _target(output_root, output_relroot, f"figures/{basename}.{fmt}") for fmt in OUTPUT_FORMATS}
    outputs["plot_data_tsv"] = _target(output_root, output_relroot, f"figures/{basename}_plotData.tsv")
    outputs["summary_tsv"] = _target(output_root, output_relroot, f"figures/{basename}_summary.tsv")
    outputs["manifest_json"] = _target(output_root, output_relroot, f"figures/{basename}_manifest.json")
    return outputs


def _target(output_root: Path, output_relroot: str, relative: str) -> dict[str, Any]:
    path = output_root / relative
    return {"relative_path": _join_relative(output_relroot, relative), "path": path.as_posix(), "filename": path.name}


def _family_public_result(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "enabled": result.get("enabled", True),
        "outputs": result.get("outputs", {}),
        "row_counts": {
            "stats": len(result.get("stats_rows", [])),
            "table": len(result.get("table_rows", [])),
            "subject_values": len(result.get("subject_rows", [])),
        },
    }


def _rdm_public_result(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "enabled": result.get("enabled", True),
        "outputs": result.get("outputs", {}),
        "row_counts": {"stats": len(result.get("stats_rows", [])), "table": len(result.get("table_rows", []))},
    }


def _figure_public_result(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "figure_id": result.get("figure_id"),
        "kind": result.get("kind"),
        "outputs": result.get("outputs", {}),
        "row_counts": {"plot_data": len(result.get("plot_rows", [])), "summary": len(result.get("summary_rows", []))},
        "warnings": result.get("warnings", []),
        "errors": result.get("errors", []),
    }


def _manuscript_public_result(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "enabled": result.get("enabled", True),
        "family": result.get("family", "ManuscriptPrimaryMainFigures"),
        "source_tables": result.get("source_tables", {}),
        "companion_outputs": result.get("companion_outputs", {}),
        "row_counts": {
            "phase_subject_values": len(result.get("phase_subject_rows", [])),
            "phase_stats": len(result.get("phase_stats_rows", [])),
            "roi_subject_values": len(result.get("roi_subject_rows", [])),
            "roi_stats": len(result.get("roi_stats_rows", [])),
        },
        "figures": [_figure_public_result(figure) for figure in result.get("figures", [])],
        "warnings": result.get("warnings", []),
        "errors": result.get("errors", []),
    }


def _family_manifest(desc: str, *, source_table_relpath: str, note: str, rows: Sequence[Mapping[str, Any]], extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {
        "table_family": desc,
        "description": note,
        "value_column": "crossnobis",
        "independent_unit": "participant",
        "source_table_relpath": source_table_relpath,
        "row_count": len(rows),
        "recomputed_mvpa_distances": False,
        **dict(extra or {}),
    }


def _default_figure_desc(kind: str) -> str:
    kind = _normalize_figure_kind(kind)
    return {
        "roi_group_forest": "SubjectLevelROIGroupInferenceForest",
        "roi_group_violin_dot": "SubjectLevelROIGroupInferenceViolinDot",
        "phase_pooled_violin_dot": "SubjectLevelPhasePooledGroupInferenceViolinDot",
    }.get(kind, kind)


def _normalize_figure_kind(kind: str) -> str:
    aliases = {
        "roi_forest": "roi_group_forest",
        "roi_violin_dot": "roi_group_violin_dot",
        "phase_violin_dot": "phase_pooled_violin_dot",
    }
    return aliases.get(kind, kind)


def _audit_join_columns(
    subject_rows: Sequence[Mapping[str, str]],
    audit_rows: Sequence[Mapping[str, str]],
    entities: Mapping[str, str],
    errors: list[str],
) -> tuple[list[str], list[str]]:
    key = ["participant_id", "analysis_variant", "phase_id", "roi_label", "contrast_id"]
    audit_required = ["subject_id", "family_id", "session_id"]
    task_present = bool(entities.get("task_id")) or any(
        row.get("task_id") for table in (subject_rows, audit_rows) for row in table
    )
    if task_present:
        audit_required.append("task_id")
    for column in ENTITIES:
        if column == "task_id" and not task_present:
            continue
        if column == "run_id" and not any(row.get(column) for table in (subject_rows, audit_rows) for row in table):
            if entities.get(column):
                errors.append("Output run_id requires a matching run_id in both tables.")
            continue
        if column in subject_rows[0]:
            key.append(column)
        elif column == "run_id":
            errors.append("Retain run_id in both tables when the audit contains runs.")
        else:
            # Table A may omit session/task only when invariant across the *entire* audit.
            if not entities.get(column) or len({row.get(column) for row in audit_rows}) != 1:
                errors.append(f"Retain {column} in both tables or explicitly label its single audit value.")
            else:
                check_entities(audit_rows, {column: entities[column]}, "Audit", errors)
    if "family_id" in subject_rows[0]:
        key.append("family_id")
    return key, audit_required


def _index_publication_rows(
    rows: Sequence[dict[str, str]], name: str, key: Sequence[str], errors: list[str],
    *, additional: Sequence[str] = (),
) -> dict[tuple[str, ...], dict[str, str]]:
    required = (*key, *additional)
    index: dict[tuple[str, ...], dict[str, str]] = {}
    for number, row in enumerate(rows, start=2):
        label = f"Publication {name} row {number}"
        row["participant_id"] = check_identity(row, label, errors)
        for column in required:
            if not _optional_text(row.get(column)) or row[column] != row[column].strip():
                errors.append(f"{label} needs a nonempty, trimmed {column}.")
        identity = tuple(row.get(column, "") for column in key)
        if identity in index:
            errors.append(f"{label} duplicates a participant/context key. Regenerate both tables.")
        else:
            index[identity] = row
    return index


def _attach_audit_row(row: dict[str, str], audit: Mapping[str, str], errors: list[str]) -> None:
    for column in (*ENTITIES, "family_id", *METHODS, *SOURCE_COLUMNS, "mvpa_set"):
        if column in SOURCE_COLUMNS and column not in audit:
            continue
        if column in row and row[column] != audit.get(column, ""):
            errors.append(f"Subject and audit {column} disagree. Regenerate both tables.")
        elif column in audit:
            row[column] = audit[column]
    if audit.get("condition_id_a"):
        if row.get("condition_id_a") and {row[key] for key in ENDPOINTS} != {audit[key] for key in ENDPOINTS}:
            errors.append("Subject and audit condition pairs disagree. Regenerate both tables.")
        row.update({key: audit[key] for key in ENDPOINTS})
    for column in COUNTS:
        if column in audit and audit[column] != row.get(column):
            errors.append(f"Subject and audit {column} disagree. Regenerate both tables.")
    attach_pair_support(row, audit, errors)
    if "crossnobis" in audit:
        try:
            matched = Decimal(audit["crossnobis"]) == Decimal(row.get("crossnobis", ""))
        except InvalidOperation:
            matched = False
        if not matched:
            errors.append("Subject and audit crossnobis disagree. Regenerate both tables.")
    value = _float(row.get("crossnobis"))
    if value is None:
        errors.append("Every subject crossnobis must be finite numeric. Check or rescale the source distances.")


def _attach_audit_metadata(
    subject_rows: list[dict[str, str]],
    audit_rows: list[dict[str, str]],
    entities: Mapping[str, str],
    errors: list[str],
) -> list[dict[str, str]]:
    if not subject_rows or not audit_rows:
        errors.append("Supply nonempty subject and audit tables from the same export.")
        return subject_rows

    key, audit_required = _audit_join_columns(subject_rows, audit_rows, entities, errors)
    subjects = _index_publication_rows(subject_rows, "subject", key, errors)
    audits = _index_publication_rows(audit_rows, "audit", key, errors, additional=audit_required)
    if subjects.keys() != audits.keys():
        errors.append(f"Subject and audit keys must match one-to-one on {', '.join(key)}. Regenerate both tables.")
    if errors:
        return subject_rows

    for identity, row in subjects.items():
        _attach_audit_row(row, audits[identity], errors)
    check_condition_pairs(subject_rows, errors)
    return subject_rows


def _group_rows(
    rows: Sequence[Mapping[str, Any]], columns: Sequence[str],
) -> dict[tuple[str, ...], list[Mapping[str, Any]]]:
    grouped: dict[tuple[str, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = tuple(str(row.get(column, "")) for column in columns)
        grouped.setdefault(key, []).append(row)
    return grouped


def _ordered_rows(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> list[dict[str, Any]]:
    return [{column: row.get(column, "") for column in columns} for row in rows]


def _percentile(ordered: Sequence[int | Fraction], q: Fraction) -> Fraction:
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    return Fraction(ordered[low]) + (position - low) * (ordered[high] - ordered[low])


def _bootstrap_ci(ordered: Sequence[Fraction], config: Mapping[str, Any]) -> dict[str, Any]:
    if not config.get("enabled", False):
        return {"bootstrap_method": "disabled"}
    draws = config.get("draws", 1000)
    seed = config.get("seed", 12345)
    result = {
        "bootstrap_method": "not_available", "bootstrap_draws": 0, "bootstrap_seed": seed,
        "bootstrap_ci_low": "", "bootstrap_ci_high": "",
    }
    if ordered[0] == ordered[-1]:
        return result
    rng = random.Random(seed)
    weights, denominator = integer_weights(ordered)
    divisor = len(weights) * denominator
    totals = sorted(sum(rng.choice(weights) for _ in weights) for _ in range(draws))
    low, high = (summary_float(_percentile(totals, Fraction(i, 40)) / divisor, "bootstrap bound")
                 for i in (1, 39))
    result["bootstrap_draws"] = draws
    if low < high:
        result.update(bootstrap_method="percentile_95_sorted_v1", bootstrap_ci_low=low, bootstrap_ci_high=high)
    return result


def _min_number(rows: Sequence[Mapping[str, Any]], key: str) -> float | str:
    values = [_float(row.get(key)) for row in rows]
    values = [value for value in values if value is not None]
    return min(values) if values else ""


def _max_number(rows: Sequence[Mapping[str, Any]], key: str) -> float | str:
    values = [_float(row.get(key)) for row in rows]
    values = [value for value in values if value is not None]
    return max(values) if values else ""


def _mean_number(rows: Sequence[Mapping[str, Any]], key: str) -> float | str:
    values = [_float(row.get(key)) for row in rows]
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else ""


def _format_number(value: Any, *, full_precision: bool = False) -> str:
    numeric = _float(value)
    if numeric is None:
        return ""
    if full_precision:
        return f"{numeric:.17g}"
    return f"{numeric:.3g}" if 0 < abs(numeric) < 0.001 else f"{numeric:.3f}"


def _formatted_mean_interval(row: Mapping[str, Any], *, full_precision: bool = False) -> tuple[str, str]:
    mean = _float(row.get("mean_crossnobis"))
    low, high = _float(row.get("ci_low")), _float(row.get("ci_high"))
    if mean is None or low is None or high is None:
        return _format_number(mean, full_precision=full_precision), ""
    return format_mean_interval(mean, low, high, ".17g" if full_precision else ".3f")


def _display_label(labels: Mapping[str, Any], section: str, value: str) -> str:
    mapping = _mapping(labels.get(section))
    return str(mapping.get(value, value))


def _output_root(payload: Mapping[str, Any], *, publication_set: str, roots: Mapping[str, Path]) -> tuple[Path, str, list[str]]:
    outputs = _mapping(payload.get("outputs"))
    root_ref = _optional_text(outputs.get("root_ref")) or "artifact_root"
    relative = _optional_text(outputs.get("path") or outputs.get("relative_path")) or DEFAULT_OUTPUT_RELATIVE_PATH.format(publication_set=publication_set)
    errors: list[str] = []
    return export_path(roots.get(root_ref), relative, errors, output=True), relative, errors


def _configured_path(config: Mapping[str, Any], *, roots: Mapping[str, Path], default_root_ref: str) -> tuple[Path, str, list[str]]:
    root_ref = _optional_text(config.get("root_ref")) or default_root_ref
    relative = _optional_text(config.get("path") or config.get("relative_path")) or ""
    errors: list[str] = []
    return export_path(roots.get(root_ref), relative, errors), relative, errors


def _entity_prefix(*, session_id: str, task_id: str, run_id: str, direction: str) -> str:
    parts = [prefix + value.removeprefix(prefix) for prefix, value in (
        ("ses-", session_id), ("task-", task_id), ("dir-", direction), ("run-", run_id),
    ) if value]
    return "_".join(parts) or "group"


def _write_tsv_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    columns = _columns(rows)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    _write_text_atomic(path, buffer.getvalue())


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    _write_text_atomic(path, json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n")


def _write_text_atomic(path: Path, content: str) -> None:
    if path.suffix in {".tsv", ".json", ".md"} and published_text_contains_local_path_reference(content):
        raise ExportError(f"Published text output contains a local absolute path marker: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temp_path = Path(handle.name)
            handle.write(content)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _columns(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    columns: list[str] = []
    for row in rows:
        for column in row:
            if column not in columns:
                columns.append(str(column))
    return columns or ["empty"]


def _load_matplotlib_pyplot() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("MVPA publication figure exports require matplotlib. Install it locally with: uv add matplotlib or run with: uv run --with matplotlib ...") from exc
    return plt


def _safe_label(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value))


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: Any) -> Sequence[Any]:
    return value if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)) else ()


def _text_sequence(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return ()
    return tuple(str(item) for item in value)


def _join_relative(root: str, child: str) -> str:
    root = root.strip("/")
    child = child.strip("/")
    return f"{root}/{child}" if root and child else root or child


def _unique(values: Sequence[str]) -> list[str]:
    output: list[str] = []
    for value in values:
        if value not in output:
            output.append(value)
    return output


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_json_safe(child) for child in value]
    if isinstance(value, tuple):
        return [_json_safe(child) for child in value]
    if isinstance(value, Path):
        return value.as_posix()
    return value


__all__ = [
    "plan_or_execute_mvpa_publication_export",
    "validate_mvpa_publication_export_document",
]
