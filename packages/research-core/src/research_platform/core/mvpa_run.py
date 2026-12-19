"""Managed local MVPA planning and transactional execution."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from typing import Any

from .config import WorkspaceRootNotFoundError, _ProjectEnvironment, _load_project_record, parse_yaml
from .config_values import _local_config_path, _reject_home_paths, scalar_environment
from .paths import to_workspace_relative
from ._analysis_inputs import (
    AnalysisInputError,
    _analysis_bundle_path,
    _analysis_mvpa_project_context,
    _analysis_mvpa_root_refs,
    _analysis_mvpa_set_path,
    _analysis_roi_lexical_absolute_path,
    _analysis_roi_project_context,
    _analysis_roi_set_config_path,
    _json_path_mapping,
    _load_analysis_roi_document,
    _normalize_analysis_bundle_name,
    _normalize_optional_value,
    _normalize_roi_config_name,
    _resolve_analysis_bundle,
    _unique_messages,
)


_MVPA_RUNTIME_OUTPUT_RELATIVE_PATHS: tuple[tuple[str, str], ...] = (
    ("neuro_patterns_tsv", "neuro/pattern-extraction/patterns.tsv"),
    ("neuro_pattern_qc_tsv", "neuro/pattern-extraction/qc.tsv"),
    ("neuro_pattern_provenance_json", "neuro/pattern-extraction/provenance.json"),
    ("neuro_pattern_vector_metadata_json", "neuro/pattern-extraction/vector_metadata.json"),
    ("analysis_prepared_pattern_rows_tsv", "analysis/prepared-patterns/rows.tsv"),
    ("analysis_prepared_pattern_qc_tsv", "analysis/prepared-patterns/qc.tsv"),
    ("analysis_prepared_pattern_provenance_json", "analysis/prepared-patterns/provenance.json"),
    ("analysis_prepared_distance_rows_tsv", "analysis/prepared-distances/distances.tsv"),
    ("analysis_prepared_distance_qc_tsv", "analysis/prepared-distances/qc.tsv"),
    ("analysis_prepared_distance_provenance_json", "analysis/prepared-distances/provenance.json"),
    ("analysis_prepared_summary_rows_tsv", "analysis/prepared-summaries/summaries.tsv"),
    ("analysis_prepared_summary_qc_tsv", "analysis/prepared-summaries/qc.tsv"),
    ("analysis_prepared_summary_provenance_json", "analysis/prepared-summaries/provenance.json"),
)

_MVPA_RUN_PLANNED_STEPS: tuple[str, ...] = (
    "validate_config",
    "resolve_analysis_bundle",
    "plan_discovery",
    "preflight_complete_output_set",
    "materialize_or_extract_patterns",
    "prepare_pattern_rows",
    "compute_distances",
    "summarize_distances",
    "stage_complete_runtime_tree",
    "validate_staged_runtime_tree",
    "promote_runtime_tree",
)


def run_mvpa(
    *,
    workspace_root: str | Path,
    project: str,
    name: str,
    bundle: str | None = None,
    environment: Mapping[str, str] | None = None,
    require_explicit_grouping: bool = True,
    execute: bool = False,
) -> dict[str, Any]:
    """Preview or execute a fresh managed MVPA run in a local workspace.

    Execution requires an explicit grouping choice by default and a new call
    with execute=True. An explicit environment is request-local, including an
    empty mapping. Early selection errors raise AnalysisInputError with a
    diagnostic payload.
    """
    if type(execute) is not bool or type(require_explicit_grouping) is not bool:
        raise ValueError("execute and require_explicit_grouping must be booleans.")
    if not isinstance(project, str) or not project.strip():
        raise ValueError("project must be a non-empty string.")
    if (
        project != project.strip()
        or project in {".", ".."}
        or "/" in project
        or "\\" in project
        or ":" in project
        or any(ord(character) < 32 for character in project)
    ):
        raise ValueError("project must be a simple project name, not a path.")
    if not isinstance(name, str):
        raise ValueError("name must be a string.")
    name = _normalize_roi_config_name(name, label="MVPA set")
    if bundle is not None:
        if not isinstance(bundle, str):
            raise ValueError("bundle must be a string or None.")
        bundle = _normalize_analysis_bundle_name(bundle)
    if environment is not None and not isinstance(environment, Mapping):
        raise ValueError("environment must be a mapping of strings or None.")
    if not isinstance(workspace_root, (str, Path)) or (
        isinstance(workspace_root, str) and not workspace_root.strip()
    ):
        raise ValueError("workspace_root must name a workspace directory.")
    root = _local_config_path(workspace_root, "workspace_root", reject_home_paths=environment is not None).resolve()
    if not root.is_dir() or not (root / "WORKSPACE.yaml").is_file():
        raise WorkspaceRootNotFoundError("workspace_root must name a workspace directory containing WORKSPACE.yaml.")
    request = _ProjectEnvironment(environment, root)
    if request.workspace_root != root:
        raise WorkspaceRootNotFoundError("workspace_root must name the selected workspace directory.")
    with scalar_environment(request.values, reject_home_paths=request.explicit):
        record = _load_project_record(project, root, request=request)
        context = _analysis_mvpa_project_context(_analysis_roi_project_context(record, project_name=project))
        return _run_mvpa_for_project(
            context=context,
            name=name,
            bundle=bundle,
            require_explicit_grouping=require_explicit_grouping,
            execute=execute,
            caller="research-core",
        )


def _admit_mvpa(
    *,
    context: dict[str, Any],
    name: str,
    bundle: str | None,
    require_explicit_grouping: bool,
    caller: str,
) -> tuple[str, Path, dict[str, Any], dict[str, Any]]:
    mvpa_name = _normalize_roi_config_name(name, label="MVPA set")
    mvpa_path = _analysis_mvpa_set_path(context=context, name=mvpa_name)
    document, mvpa_config_sha256 = _load_analysis_mvpa_document_with_digest(mvpa_path, config_label="MVPA set")
    state = _analysis_mvpa_lifecycle_state(
        context=context,
        mvpa_name=mvpa_name,
        mvpa_path=mvpa_path,
        document=document,
        bundle_name=bundle,
        mvpa_config_sha256=mvpa_config_sha256,
        require_explicit_grouping=require_explicit_grouping,
        caller=caller,
    )
    return mvpa_name, mvpa_path, document, state


def _run_mvpa_for_project(
    *,
    context: dict[str, Any],
    name: str,
    bundle: str | None,
    require_explicit_grouping: bool,
    execute: bool,
    caller: str,
) -> dict[str, Any]:
    mvpa_name, mvpa_path, document, state = _admit_mvpa(
        context=context,
        name=name,
        bundle=bundle,
        require_explicit_grouping=require_explicit_grouping,
        caller=caller,
    )
    if execute:
        return _execute_analysis_mvpa_run(
            context=context,
            mvpa_name=mvpa_name,
            mvpa_path=mvpa_path,
            document=document,
            state=state,
        )
    payload = {
        "mode": "plan",
        "command": "analysis mvpa run",
        "executed": False,
        "project": context["project_name"],
        "mvpa_set": mvpa_name,
        "config_path": to_workspace_relative(mvpa_path, context["workspace_root"]),
        "valid": state["ready_for_execution"],
        "schema_valid": state["schema_valid"],
        "bundle_valid": state["bundle_valid"],
        "plan_valid": state["plan_valid"],
        "ready_for_materialization": state["ready_for_materialization"],
        "ready_for_execution": state["ready_for_execution"],
        "plan_status": (
            state["plan_payload"].get("status") if state["plan_valid"] else "error"
        ),
        "discovery_status": state["plan_payload"].get("status"),
        "representation_kind": state["representation_kind"],
        "bundle": state["bundle_payload"],
        "mvpa_config_sha256": state["mvpa_config_sha256"],
        "counts": state["plan_counts"],
        "cv_contract": state["cv_contract"],
        "grouping": state["grouping"],
        "runtime_root": state["runtime_root"],
        "runtime": state["runtime_payload"],
        "planned_outputs": _analysis_mvpa_runtime_output_previews(
            state["runtime_root"],
            representation_kind=state["representation_kind"],
        ),
        "planned_steps": _analysis_mvpa_run_planned_steps(),
        "checks": state["checks"],
        "referenced_roi_sets": sorted(state["roi_sets"]),
        "missing_roi_sets": state["missing_roi_sets"],
        "root_refs": _json_path_mapping(state["roots"]),
        "warnings": state["warnings"],
        "errors": state["errors"],
        "backend_summary": state["plan_payload"].get("backend_summary", {}),
    }
    return payload


def _execute_analysis_mvpa_run(
    *,
    context: dict[str, Any],
    mvpa_name: str,
    mvpa_path: Path,
    document: dict[str, Any],
    state: dict[str, Any],
) -> dict[str, Any]:
    """Compute a complete MVPA run in memory, then publish it as one transaction."""

    plan = state["plan"]
    plan_payload = state["plan_payload"]
    runtime_root = state["runtime_root"]
    representation_kind = state["representation_kind"]
    transaction_plan = state["transaction_plan"]
    load_noise = _analysis_mvpa_load_noise_from_distance_rows(plan_payload)
    warnings = list(state["warnings"])

    def fail(
        stage: str,
        messages: list[str],
        *,
        extraction: dict[str, Any] | None = None,
        prepared: dict[str, Any] | None = None,
        distances: dict[str, Any] | None = None,
        summaries: dict[str, Any] | None = None,
        recovery_path: Path | None = None,
    ) -> dict[str, Any]:
        payload = _analysis_mvpa_execute_payload(
            context=context,
            mvpa_name=mvpa_name,
            mvpa_path=mvpa_path,
            state=state,
            executed=False,
            valid=False,
            load_noise=load_noise,
            warnings=warnings,
            errors=_unique_messages(messages),
            failure_stage=stage,
            extraction=extraction,
            prepared=prepared,
            distances=distances,
            summaries=summaries,
            recovery_path=recovery_path,
        )
        return payload

    if (
        not state["ready_for_execution"]
        or runtime_root is None
        or representation_kind not in {"image", "prepared_features"}
        or transaction_plan is None
        or not transaction_plan.valid
    ):
        return fail(
            "readiness",
            [
                *state["errors"],
                "MVPA execution refused because the complete lifecycle is not ready for execution.",
            ],
        )

    from research_platform.neuro.mvpa.plan import checked_managed_grouping

    try:
        group_by, require_explicit_grouping = checked_managed_grouping(
            document, plan_payload, plan=plan,
            require_explicit_grouping=state.get("require_explicit_grouping", False),
        )
    except ValueError as exc:
        return fail("readiness", [str(exc)])

    state["grouping"] = {
        "grouping_intent": "omitted" if group_by is None else "named" if group_by else "pool",
        "grouping_columns": list(group_by or ()),
        "require_explicit_grouping": require_explicit_grouping,
        "effective_grouping_columns": None,
    }
    distance_requests = _analysis_mvpa_distance_requests(plan_payload)
    if not distance_requests:
        return fail(
            "readiness",
            [*state["errors"], "MVPA discovery produced no distance computation rows."],
        )

    materialize_patterns, write_image_outputs = _mvpa_pattern_extraction_runtime_functions()
    try:
        extraction = materialize_patterns(plan, load_noise=load_noise)
    except BaseException as exc:  # transaction boundary also covers interruption
        return fail(
            "pattern_materialization",
            [*state["errors"], _analysis_mvpa_runtime_exception_message("MVPA pattern materialization", exc)],
        )

    extraction_summary = _analysis_mvpa_extraction_summary(extraction)
    if (
        _normalize_optional_value(_analysis_mvpa_object_value(extraction, "representation_kind"))
        != representation_kind
    ):
        return fail(
            "pattern_materialization",
            ["MVPA pattern materialization returned a representation that differs from the exact plan."],
            extraction=extraction_summary,
        )
    extraction_errors = [
        *extraction_summary["errors"],
        *(
            ["MVPA pattern materialization produced no usable pattern rows."]
            if extraction_summary["usable_pattern_rows"] < 1
            else []
        ),
    ]
    if extraction_errors:
        return fail(
            "pattern_materialization",
            extraction_errors,
            extraction=extraction_summary,
        )

    (
        prepare_pattern_rows,
        compute_distances,
        summarize_distances,
        write_prepared_patterns,
        write_prepared_distances,
        write_prepared_summaries,
    ) = _mvpa_analysis_runtime_functions()
    try:
        preparation_options: dict[str, Any] = {
            "group_by": group_by,
            "cv_unit": str(distance_requests[0]["cv_unit"]),
            "threshold_sweeps": _analysis_mvpa_threshold_sweeps(plan_payload),
        }
        if require_explicit_grouping:
            preparation_options["require_explicit_grouping"] = True
        if representation_kind == "prepared_features":
            preparation_options["cv_label_column"] = "cross_validation_label"
        prepared = prepare_pattern_rows(
            _analysis_mvpa_pattern_rows_for_preparation(extraction),
            **preparation_options,
        )
    except BaseException as exc:
        return fail(
            "row_preparation",
            [_analysis_mvpa_runtime_exception_message("MVPA row preparation", exc)],
            extraction=extraction_summary,
        )

    prepared_counts = _analysis_mvpa_prepared_counts(prepared)
    preparation_errors = list(prepared_counts["errors"])
    groups = _analysis_mvpa_result_sequence(prepared, "groups")
    effective_columns = [
        _analysis_mvpa_object_value(group, "group_by") for group in groups
    ]
    if effective_columns and all(
        isinstance(value, (tuple, list)) and all(isinstance(column, str) for column in value)
        for value in effective_columns
    ):
        effective = tuple(effective_columns[0])
        if any(tuple(value) != effective for value in effective_columns) or (
            group_by is not None and effective != group_by
        ):
            preparation_errors.append("MVPA prepared groups differ from the planned grouping.")
        else:
            state["grouping"]["effective_grouping_columns"] = list(effective)
    elif group_by is not None:
        preparation_errors.append("MVPA preparation returned no effective grouping evidence.")
    if (
        prepared_counts["group_count"] < 1
        or prepared_counts["prepared_row_count"] < 1
        or prepared_counts["usable_prepared_rows"] < 1
    ):
        preparation_errors.append("MVPA row preparation produced no usable prepared groups or rows.")
    if preparation_errors:
        return fail(
            "row_preparation",
            preparation_errors,
            extraction=extraction_summary,
            prepared=prepared_counts,
        )

    try:
        distance_results = [
            compute_distances(
                _analysis_mvpa_object_value(prepared, "groups", ()),
                metric=str(request["metric"]),
                engine_name=str(request["engine_name"]),
                noise_normalization_method=str(request["noise_normalization_method"]),
                noise_nonpositive_policy=str(request["noise_nonpositive_policy"]),
                min_retained_features=int(request["min_retained_features"]),
                warn_dropped_feature_fraction=float(request["warn_dropped_feature_fraction"]),
                condition_pairs=_analysis_mvpa_condition_pairs(plan_payload),
                threshold_sweeps=_analysis_mvpa_threshold_sweeps(plan_payload),
                preparation_qc_rows=_analysis_mvpa_object_value(prepared, "qc_rows", ()),
            )
            for request in distance_requests
        ]
        distances = _analysis_mvpa_combined_distance_result(distance_results, distance_requests=distance_requests)
    except BaseException as exc:
        return fail(
            "distance_computation",
            [_analysis_mvpa_runtime_exception_message("MVPA distance computation", exc)],
            extraction=extraction_summary,
            prepared=prepared_counts,
        )

    distance_counts = _analysis_mvpa_distance_counts(distances)
    distance_errors = list(distance_counts["errors"])
    if distance_counts["usable_distance_rows"] < 1:
        distance_errors.append("MVPA distance computation produced zero usable distance rows.")
    if distance_errors:
        return fail(
            "distance_computation",
            distance_errors,
            extraction=extraction_summary,
            prepared=prepared_counts,
            distances=distance_counts,
        )

    try:
        summaries = summarize_distances(
            distances,
            group_by=_analysis_mvpa_summary_group_by(group_by, plan_payload=plan_payload),
        )
    except BaseException as exc:
        return fail(
            "summary_computation",
            [_analysis_mvpa_runtime_exception_message("MVPA distance summary", exc)],
            extraction=extraction_summary,
            prepared=prepared_counts,
            distances=distance_counts,
        )

    summary_counts = _analysis_mvpa_summary_counts(summaries)
    summary_errors = list(summary_counts["errors"])
    if summary_counts["summary_row_count"] < 1:
        summary_errors.append("MVPA distance summary produced zero summary rows.")
    if summary_errors:
        return fail(
            "summary_computation",
            summary_errors,
            extraction=extraction_summary,
            prepared=prepared_counts,
            distances=distance_counts,
            summaries=summary_counts,
        )

    warnings = _unique_messages(
        [
            *warnings,
            *extraction_summary["warnings"],
            *prepared_counts["warnings"],
            *distance_counts["warnings"],
            *summary_counts["warnings"],
        ]
    )
    manifest_payload = _analysis_mvpa_success_manifest_payload(
        context=context,
        mvpa_name=mvpa_name,
        mvpa_path=mvpa_path,
        state=state,
        extraction=extraction,
        extraction_summary=extraction_summary,
        prepared_counts=prepared_counts,
        distance_counts=distance_counts,
        summary_counts=summary_counts,
        distance_requests=distance_requests,
        warnings=warnings,
    )

    def write_complete_runtime(staging_root: Path) -> dict[str, Any]:
        if representation_kind == "image":
            source_writer = write_image_outputs
            source_record = source_writer(
                extraction,
                output_root=staging_root,
                patterns_path="neuro/pattern-extraction/patterns.tsv",
                qc_path="neuro/pattern-extraction/qc.tsv",
                provenance_path="neuro/pattern-extraction/provenance.json",
                vector_metadata_path="neuro/pattern-extraction/vector_metadata.json",
                overwrite=False,
            )
            source_key = "neuro_pattern_extraction"
        else:
            source_writer = _mvpa_pattern_materialization_writer()
            source_record = source_writer(
                extraction,
                output_root=staging_root,
                patterns_path="neuro/pattern-materialization/patterns.tsv",
                qc_path="neuro/pattern-materialization/qc.tsv",
                provenance_path="neuro/pattern-materialization/provenance.json",
                vector_metadata_path="neuro/pattern-materialization/vector_metadata.json",
                overwrite=False,
            )
            source_key = "neuro_pattern_materialization"
        return {
            source_key: source_record,
            "analysis_prepared_patterns": write_prepared_patterns(
                prepared,
                output_root=staging_root,
                rows_path="analysis/prepared-patterns/rows.tsv",
                qc_path="analysis/prepared-patterns/qc.tsv",
                provenance_path="analysis/prepared-patterns/provenance.json",
                overwrite=False,
            ),
            "analysis_prepared_distances": write_prepared_distances(
                distances,
                output_root=staging_root,
                distances_path="analysis/prepared-distances/distances.tsv",
                qc_path="analysis/prepared-distances/qc.tsv",
                provenance_path="analysis/prepared-distances/provenance.json",
                overwrite=False,
            ),
            "analysis_prepared_summaries": write_prepared_summaries(
                summaries,
                output_root=staging_root,
                summaries_path="analysis/prepared-summaries/summaries.tsv",
                qc_path="analysis/prepared-summaries/qc.tsv",
                provenance_path="analysis/prepared-summaries/provenance.json",
                overwrite=False,
            ),
        }

    _plan_transaction, execute_transaction, _runtime_specs = _mvpa_runtime_transaction_functions()
    try:
        transaction_result = execute_transaction(
            transaction_plan,
            write_outputs=write_complete_runtime,
            manifest_payload=manifest_payload,
        )
    except BaseException as exc:
        return fail(
            "runtime_transaction",
            [_analysis_mvpa_runtime_exception_message("MVPA runtime transaction", exc)],
            extraction=extraction_summary,
            prepared=prepared_counts,
            distances=distance_counts,
            summaries=summary_counts,
            recovery_path=getattr(exc, "recovery_path", None),
        )

    payload = _analysis_mvpa_execute_payload(
        context=context,
        mvpa_name=mvpa_name,
        mvpa_path=mvpa_path,
        state=state,
        executed=True,
        valid=True,
        load_noise=load_noise,
        warnings=_unique_messages([*warnings, *transaction_result.warnings]),
        errors=[],
        extraction=extraction_summary,
        prepared=prepared_counts,
        distances=distance_counts,
        summaries=summary_counts,
        manifest=dict(transaction_result.manifest),
        output_sha256=dict(transaction_result.output_sha256),
        recovery_path=transaction_result.recovery_path,
    )
    return payload


def _analysis_mvpa_execute_payload(
    *,
    context: dict[str, Any],
    mvpa_name: str,
    mvpa_path: Path,
    state: dict[str, Any],
    executed: bool,
    valid: bool,
    load_noise: bool,
    warnings: list[str],
    errors: list[str],
    failure_stage: str | None = None,
    extraction: dict[str, Any] | None = None,
    prepared: dict[str, Any] | None = None,
    distances: dict[str, Any] | None = None,
    summaries: dict[str, Any] | None = None,
    manifest: dict[str, Any] | None = None,
    output_sha256: dict[str, str] | None = None,
    recovery_path: Path | None = None,
) -> dict[str, Any]:
    plan_payload = state["plan_payload"]
    runtime_root = state["runtime_root"]
    representation_kind = state["representation_kind"]
    payload: dict[str, Any] = {
        "mode": "execute",
        "command": "analysis mvpa run",
        "executed": executed,
        "project": context["project_name"],
        "mvpa_set": mvpa_name,
        "config_path": to_workspace_relative(mvpa_path, context["workspace_root"]),
        "valid": valid,
        "schema_valid": state["schema_valid"],
        "bundle_valid": state["bundle_valid"],
        "plan_valid": state["plan_valid"],
        "ready_for_materialization": state["ready_for_materialization"],
        "ready_for_execution": state["ready_for_execution"],
        "plan_status": plan_payload.get("status") if valid else "error",
        "representation_kind": representation_kind,
        "bundle": state["bundle_payload"],
        "runtime_root": runtime_root,
        "runtime": state["runtime_payload"],
        "grouping": state.get("grouping"),
        "load_noise": load_noise,
        "planned_outputs": _analysis_mvpa_runtime_output_previews(
            runtime_root,
            representation_kind=representation_kind,
            executed=executed,
        ),
        "output_paths": _analysis_mvpa_runtime_output_previews(
            runtime_root,
            representation_kind=representation_kind,
            executed=executed,
        ),
        "referenced_roi_sets": sorted(state["roi_sets"]),
        "missing_roi_sets": state["missing_roi_sets"],
        "root_refs": _json_path_mapping(state["roots"]),
        "warnings": warnings,
        "errors": errors,
        "backend_summary": plan_payload.get("backend_summary", {}),
    }
    if failure_stage is not None:
        payload["failure_stage"] = failure_stage
    if extraction is not None:
        payload["extraction"] = extraction
    if prepared is not None:
        payload["prepared"] = prepared
    if distances is not None:
        payload["distances"] = distances
    if summaries is not None:
        payload["summaries"] = summaries
    payload["row_counts"] = _analysis_mvpa_runtime_row_counts(
        extraction=extraction,
        prepared=prepared,
        distances=distances,
        summaries=summaries,
    )
    if manifest is not None:
        payload["manifest"] = manifest
        payload["outputs"] = manifest.get("outputs", [])
    if output_sha256 is not None:
        payload["output_sha256"] = output_sha256
    if recovery_path is not None:
        payload["recovery_path"] = str(recovery_path)
    return payload


def _analysis_mvpa_runtime_exception_message(label: str, exc: BaseException) -> str:
    if isinstance(exc, KeyboardInterrupt):
        return f"{label} was interrupted; no final runtime output was published."
    message = json.dumps(exc.payload, indent=2) if isinstance(exc, AnalysisInputError) else str(exc).strip()
    return f"{label} failed: {message or type(exc).__name__}."


def _analysis_mvpa_runtime_row_counts(
    *,
    extraction: dict[str, Any] | None,
    prepared: dict[str, Any] | None,
    distances: dict[str, Any] | None,
    summaries: dict[str, Any] | None,
) -> dict[str, int]:
    return {
        "source_pattern_rows": int((extraction or {}).get("pattern_rows", 0)),
        "source_qc_rows": int((extraction or {}).get("qc_rows", 0)),
        "prepared_groups": int((prepared or {}).get("group_count", 0)),
        "prepared_pattern_rows": int((prepared or {}).get("prepared_row_count", 0)),
        "prepared_qc_rows": int((prepared or {}).get("qc_row_count", 0)),
        "distance_rows": int((distances or {}).get("distance_row_count", 0)),
        "distance_qc_rows": int((distances or {}).get("qc_row_count", 0)),
        "summary_rows": int((summaries or {}).get("summary_row_count", 0)),
        "summary_qc_rows": int((summaries or {}).get("qc_row_count", 0)),
    }


def _analysis_mvpa_success_manifest_payload(
    *,
    context: dict[str, Any],
    mvpa_name: str,
    mvpa_path: Path,
    state: dict[str, Any],
    extraction: Any,
    extraction_summary: dict[str, Any],
    prepared_counts: dict[str, Any],
    distance_counts: dict[str, Any],
    summary_counts: dict[str, Any],
    distance_requests: list[dict[str, Any]],
    warnings: list[str],
) -> dict[str, Any]:
    plan_payload = state["plan_payload"]
    bundle = state["bundle_payload"] or {}
    pattern_rows = tuple(
        _analysis_mvpa_mapping_like(row)
        for row in _analysis_mvpa_result_sequence(extraction, "pattern_rows")
    )
    selected_units = _analysis_mvpa_stable_unit_audits(
        plan_payload.get("analysis_units", []),
        key_columns=bundle.get("unit_key_columns", []),
    )
    excluded_units = _analysis_mvpa_stable_unit_audits(
        bundle.get("excluded_units", []),
        key_columns=bundle.get("unit_key_columns", []),
        include_reasons=True,
    )
    return {
        "project": context["project_name"],
        "mvpa_set": mvpa_name,
        # Bind successful provenance to the exact configuration bytes used by
        # lifecycle planning.  Re-reading here could describe a concurrent
        # edit that was never validated or executed.
        "mvpa_config_sha256": state["mvpa_config_sha256"],
        "bundle": {
            "name": bundle.get("name"),
            "digests": dict(bundle.get("digests", {})),
        },
        "source_tables": _analysis_mvpa_source_digest_records(
            plan_payload=plan_payload,
            extraction=extraction,
        ),
        "adapter": {
            "names": _unique_messages(
                [
                    str(row.get("backend_name"))
                    for row in plan_payload.get("pattern_rows", [])
                    if isinstance(row, dict) and row.get("backend_name")
                ]
            ),
            "representation_kind": state["representation_kind"],
        },
        "selection": {
            "selected_unit_count": len(selected_units),
            "selected_units": selected_units,
            "excluded_unit_count": len(excluded_units),
            "excluded_units": excluded_units,
        },
        "selected_unit_count": len(selected_units),
        "excluded_unit_count": len(excluded_units),
        "grouping": state.get("grouping"),
        "cross_validation": {
            "unit": distance_requests[0]["cv_unit"],
            "label_column": (
                "cross_validation_label"
                if state["representation_kind"] == "prepared_features"
                else _analysis_mvpa_default_cv_label_column(distance_requests[0]["cv_unit"])
            ),
            "labels": sorted(
                {
                    str(row.get("cross_validation_label"))
                    for row in pattern_rows
                    if isinstance(row, dict) and row.get("cross_validation_label") is not None
                }
            ),
        },
        "conditions": [
            str(row.get("id"))
            for row in plan_payload.get("conditions", [])
            if isinstance(row, dict) and row.get("id")
        ],
        "condition_pairs": _analysis_mvpa_condition_pairs(plan_payload) or (),
        "feature_identities": _analysis_mvpa_runtime_feature_identities(pattern_rows),
        "centering": _json_safe_value(plan_payload.get("mean_centering", {})),
        "noise": _analysis_mvpa_runtime_noise_contract(
            pattern_rows=pattern_rows,
            distance_requests=distance_requests,
        ),
        "thresholds": {
            "event_thresholds": _json_safe_value(plan_payload.get("event_thresholds")),
            "sweeps": _json_safe_value(plan_payload.get("threshold_sweeps", [])),
        },
        "exclusions": _json_safe_value(plan_payload.get("exclusions", [])),
        "distance_engine": _json_safe_value(distance_requests),
        "row_counts": _analysis_mvpa_runtime_row_counts(
            extraction=extraction_summary,
            prepared=prepared_counts,
            distances=distance_counts,
            summaries=summary_counts,
        ),
        "warnings": warnings,
    }


def _analysis_mvpa_source_digest_records(
    *,
    plan_payload: dict[str, Any],
    extraction: Any,
) -> list[dict[str, Any]]:
    loaded_sources = _analysis_mvpa_object_value(extraction, "provenance", {})
    loaded_rows = loaded_sources.get("sources", []) if isinstance(loaded_sources, dict) else []
    loaded_by_name = {
        str(row.get("source_name")): row
        for row in loaded_rows
        if isinstance(row, dict) and row.get("source_name")
    }
    records: list[dict[str, Any]] = []
    for summary in plan_payload.get("pattern_source_summaries", []):
        if not isinstance(summary, dict):
            continue
        source_name = str(summary.get("source_name") or "")
        loaded = loaded_by_name.get(source_name, {})
        records.append(
            {
                "source_name": source_name,
                "backend": summary.get("backend"),
                "schema_version": summary.get("schema_version"),
                "portable_reference": summary.get("portable_reference"),
                "planned_sha256": summary.get("source_sha256"),
                "loaded_sha256": loaded.get("source_sha256"),
                "selected_rows": (summary.get("counts") or {}).get("selected_rows"),
                "unselected_rows": (summary.get("counts") or {}).get("unselected_rows"),
            }
        )
    return records


def _analysis_mvpa_stable_unit_audits(
    rows: Any,
    *,
    key_columns: Any,
    include_reasons: bool = False,
) -> list[dict[str, Any]]:
    if not isinstance(rows, (list, tuple)):
        return []
    keys = [str(value) for value in key_columns if str(value)] if isinstance(key_columns, (list, tuple)) else []
    audits: list[dict[str, Any]] = []
    for raw in rows:
        if not isinstance(raw, dict):
            continue
        values = raw.get("values") if isinstance(raw.get("values"), dict) else raw
        record: dict[str, Any] = {}
        if raw.get("unit_id") is not None:
            record["unit_id"] = raw.get("unit_id")
        if raw.get("source_row") is not None:
            record["source_row"] = raw.get("source_row")
        for key in keys:
            if values.get(key) not in {None, ""}:
                record[key] = values.get(key)
        if include_reasons:
            for key in ("exclusion_ids", "exclusion_reasons", "reason_ids", "reasons"):
                raw_value = raw.get(key)
                values_value = values.get(key) if isinstance(values, dict) else None
                if raw_value not in (None, "", (), []):
                    record[key] = raw_value
                elif values_value not in (None, "", (), []):
                    record[key] = values_value
        audits.append(record)
    return audits


def _analysis_mvpa_runtime_feature_identities(pattern_rows: tuple[Any, ...]) -> list[dict[str, Any]]:
    fields = (
        "roi_source_name",
        "roi_label",
        "feature_space_id",
        "voxel_order",
        "voxel_index_hash",
        "roi_definition_id",
        "feature_count",
    )
    records: dict[str, dict[str, Any]] = {}
    for raw in pattern_rows:
        if not isinstance(raw, dict):
            continue
        record = {key: raw.get(key) for key in fields if raw.get(key) not in {None, ""}}
        if not record:
            continue
        records[json.dumps(record, sort_keys=True, separators=(",", ":"))] = record
    return [records[key] for key in sorted(records)]


def _analysis_mvpa_runtime_noise_contract(
    *,
    pattern_rows: tuple[Any, ...],
    distance_requests: list[dict[str, Any]],
) -> dict[str, Any]:
    methods = _unique_messages([str(row["noise_normalization_method"]) for row in distance_requests])
    diagonal = "diagonal" in methods
    return {
        "methods": methods,
        "used": diagonal,
        "value_semantics": "variance" if diagonal else "unused",
        "sources": sorted(
            {
                str(row.get("noise_source"))
                for row in pattern_rows
                if isinstance(row, dict) and row.get("noise_source") is not None
            }
        ),
        "scopes": sorted(
            {
                str(row.get("noise_estimation_scope"))
                for row in pattern_rows
                if isinstance(row, dict) and row.get("noise_estimation_scope") is not None
            }
        ),
        "policies": _unique_messages([str(row["noise_nonpositive_policy"]) for row in distance_requests]),
    }


def _analysis_mvpa_default_cv_label_column(cv_unit: str) -> str:
    return {
        "run": "run_id",
        "session": "session_id",
        "subject": "subject_id",
    }.get(str(cv_unit), str(cv_unit))


def _mvpa_pattern_extraction_runtime_functions() -> tuple[Any, Any]:
    try:
        from research_platform.neuro.mvpa.runtime_execution import materialize_mvpa_patterns_from_plan
        from research_platform.neuro.mvpa.runtime_outputs import write_mvpa_pattern_extraction_outputs
    except ImportError as exc:
        raise AnalysisInputError({"error": f"MVPA execution requires research-neuro pattern runtime support: {exc}"}) from exc
    return materialize_mvpa_patterns_from_plan, write_mvpa_pattern_extraction_outputs


def _mvpa_pattern_materialization_writer() -> Any:
    try:
        from research_platform.neuro.mvpa.runtime_outputs import write_mvpa_pattern_materialization_outputs
    except ImportError as exc:
        raise AnalysisInputError({"error": f"MVPA execution requires research-neuro materialization outputs: {exc}"}) from exc
    return write_mvpa_pattern_materialization_outputs


def _mvpa_runtime_transaction_functions() -> tuple[Any, Any, Any]:
    try:
        from research_platform.neuro.mvpa.runtime_transaction import (
            execute_mvpa_runtime_transaction,
            plan_mvpa_runtime_transaction,
            runtime_output_specs,
        )
    except ImportError as exc:
        raise AnalysisInputError({"error": f"MVPA execution requires research-neuro runtime transactions: {exc}"}) from exc
    return plan_mvpa_runtime_transaction, execute_mvpa_runtime_transaction, runtime_output_specs


def _mvpa_analysis_runtime_functions() -> tuple[Any, Any, Any, Any, Any, Any]:
    try:
        from research_platform.analysis.mvpa.prepared_distances import compute_mvpa_distances_from_prepared_groups
        from research_platform.analysis.mvpa.prepared_summary import summarize_prepared_mvpa_distances
        from research_platform.analysis.mvpa.row_preparation import prepare_mvpa_pattern_row_groups
        from research_platform.analysis.mvpa.runtime_outputs import (
            write_prepared_mvpa_distance_outputs,
            write_prepared_mvpa_pattern_outputs,
            write_prepared_mvpa_summary_outputs,
        )
    except ImportError as exc:
        raise AnalysisInputError({"error": f"MVPA execution requires research-analysis MVPA APIs: {exc}"}) from exc
    return (
        prepare_mvpa_pattern_row_groups,
        compute_mvpa_distances_from_prepared_groups,
        summarize_prepared_mvpa_distances,
        write_prepared_mvpa_pattern_outputs,
        write_prepared_mvpa_distance_outputs,
        write_prepared_mvpa_summary_outputs,
    )


def _analysis_mvpa_load_noise_from_distance_rows(plan_payload: dict[str, Any]) -> bool:
    distances = plan_payload.get("distances")
    if not isinstance(distances, list):
        return False
    for row in distances:
        if not isinstance(row, dict):
            continue
        method = _normalize_optional_value(row.get("noise_normalization_method"))
        if method == "diagonal":
            return True
    return False


def _analysis_mvpa_extraction_summary(extraction: Any) -> dict[str, Any]:
    pattern_rows = _analysis_mvpa_result_sequence(extraction, "pattern_rows")
    qc_rows = _analysis_mvpa_result_sequence(extraction, "qc_rows")
    warnings = _analysis_mvpa_result_messages(extraction, "warnings")
    errors = _analysis_mvpa_result_messages(extraction, "errors")
    return {
        "pattern_rows": len(pattern_rows),
        "usable_pattern_rows": sum(1 for row in pattern_rows if _analysis_mvpa_object_bool(row, "usable")),
        "qc_rows": len(qc_rows),
        "warnings": warnings,
        "errors": errors,
    }


def _analysis_mvpa_prepared_counts(prepared: Any) -> dict[str, Any]:
    groups = _analysis_mvpa_result_sequence(prepared, "groups")
    prepared_rows = tuple(row for group in groups for row in _analysis_mvpa_result_sequence(group, "rows"))
    qc_rows = _analysis_mvpa_result_sequence(prepared, "qc_rows")
    warnings = _analysis_mvpa_result_messages(prepared, "warnings")
    errors = _analysis_mvpa_result_messages(prepared, "errors")
    return {
        "group_count": len(groups),
        "prepared_row_count": len(prepared_rows),
        "usable_prepared_rows": sum(1 for row in prepared_rows if _analysis_mvpa_object_bool(row, "usable", default=True)),
        "qc_row_count": len(qc_rows),
        "warnings": warnings,
        "errors": errors,
    }


def _analysis_mvpa_distance_counts(distances: Any) -> dict[str, Any]:
    distance_rows = _analysis_mvpa_result_sequence(distances, "distances")
    qc_rows = _analysis_mvpa_result_sequence(distances, "qc_rows")
    warnings = _analysis_mvpa_result_messages(distances, "warnings")
    errors = _analysis_mvpa_result_messages(distances, "errors")
    return {
        "distance_row_count": len(distance_rows),
        "usable_distance_rows": sum(1 for row in distance_rows if _analysis_mvpa_object_bool(row, "usable", default=True)),
        "qc_row_count": len(qc_rows),
        "warnings": warnings,
        "errors": errors,
    }


def _analysis_mvpa_summary_counts(summary: Any) -> dict[str, Any]:
    summary_rows = _analysis_mvpa_result_sequence(summary, "summary_rows")
    qc_rows = _analysis_mvpa_result_sequence(summary, "qc_rows")
    warnings = _analysis_mvpa_result_messages(summary, "warnings")
    errors = _analysis_mvpa_result_messages(summary, "errors")
    return {
        "summary_row_count": len(summary_rows),
        "qc_row_count": len(qc_rows),
        "warnings": warnings,
        "errors": errors,
    }


def _analysis_mvpa_result_sequence(value: Any, key: str) -> tuple[Any, ...]:
    raw = _analysis_mvpa_object_value(value, key, ())
    if raw is None or isinstance(raw, (str, bytes)):
        return ()
    try:
        return tuple(raw)
    except TypeError:
        return ()


def _analysis_mvpa_result_messages(value: Any, key: str) -> list[str]:
    return _unique_messages(list(_analysis_mvpa_result_sequence(value, key)))


def _analysis_mvpa_object_bool(value: Any, key: str, *, default: bool = False) -> bool:
    return bool(_analysis_mvpa_object_value(value, key, default))


def _analysis_mvpa_object_value(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    if hasattr(value, key):
        return getattr(value, key)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        mapped = to_dict()
        if isinstance(mapped, dict):
            return mapped.get(key, default)
    return default


def _analysis_mvpa_pattern_rows_for_preparation(extraction: Any) -> tuple[Any, ...]:
    return tuple(
        _analysis_mvpa_flatten_grouping_values(_analysis_mvpa_mapping_like(row))
        for row in _analysis_mvpa_result_sequence(extraction, "pattern_rows")
    )


def _analysis_mvpa_mapping_like(value: Any) -> Any:
    if isinstance(value, dict):
        return dict(value)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        mapped = to_dict()
        if isinstance(mapped, dict):
            return mapped
    return value


def _analysis_mvpa_flatten_grouping_values(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    grouping_values = value.get("grouping_values")
    if isinstance(grouping_values, dict):
        for key, item in grouping_values.items():
            value.setdefault(str(key), item)
    return value


def _analysis_mvpa_distance_group_by(
    document: dict[str, Any],
    *,
    plan_payload: dict[str, Any] | None = None,
) -> tuple[str, ...] | None:
    from research_platform.neuro.mvpa.config import resolve_managed_grouping
    from research_platform.neuro.mvpa.plan import checked_managed_grouping

    if plan_payload is None:
        return resolve_managed_grouping(document)[0]
    return checked_managed_grouping(document, plan_payload)[0]


def _analysis_mvpa_condition_pairs(plan_payload: dict[str, Any]) -> tuple[dict[str, str], ...] | None:
    pairs = plan_payload.get("condition_pairs")
    if not isinstance(pairs, list) or not pairs:
        return None
    normalized: list[dict[str, str]] = []
    for row in pairs:
        if not isinstance(row, dict):
            continue
        pair_id = _normalize_optional_value(row.get("id") or row.get("name"))
        left = _normalize_optional_value(row.get("condition_id_a") or row.get("left") or row.get("condition_a"))
        right = _normalize_optional_value(row.get("condition_id_b") or row.get("right") or row.get("condition_b"))
        if left is None or right is None:
            continue
        normalized.append({"id": pair_id or f"{left}__{right}", "left": left, "right": right})
    return tuple(normalized) or None


def _analysis_mvpa_threshold_sweeps(plan_payload: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    sweeps = plan_payload.get("threshold_sweeps")
    if not isinstance(sweeps, list):
        return ()
    normalized: list[dict[str, Any]] = []
    for row in sweeps:
        if not isinstance(row, dict):
            continue
        threshold_id = _normalize_optional_value(row.get("id") or row.get("name"))
        normalized_row: dict[str, Any] = {"id": threshold_id or f"threshold-{len(normalized) + 1}"}
        if row.get("min_events") is not None:
            normalized_row["min_events"] = row.get("min_events")
        if row.get("min_observations") is not None:
            normalized_row["min_observations"] = row.get("min_observations")
        normalized.append(normalized_row)
    return tuple(normalized)


def _analysis_mvpa_summary_group_by(
    declared_grouping: tuple[str, ...] | None,
    *,
    plan_payload: dict[str, Any],
) -> tuple[str, ...] | None:
    grouping_columns = declared_grouping or ()
    condition_pairs = _analysis_mvpa_condition_pairs(plan_payload)
    if not grouping_columns and not condition_pairs:
        return None
    fields = [
        "group_id",
        *grouping_columns,
        "condition_id_a",
        "condition_id_b",
    ]
    if condition_pairs:
        fields.append("condition_pair_id")
    fields.extend(["metric", "engine_name", "normalization_method"])
    return tuple(_unique_messages(fields))


def _analysis_mvpa_distance_requests(plan_payload: dict[str, Any]) -> list[dict[str, Any]]:
    distances = plan_payload.get("distances")
    if not isinstance(distances, list):
        return []
    requests: list[dict[str, str]] = []
    for row in distances:
        if not isinstance(row, dict):
            continue
        requests.append(
            {
                "metric": _normalize_optional_value(row.get("metric")) or "crossnobis",
                "engine_name": _normalize_optional_value(row.get("engine") or row.get("engine_name")) or "native_reference",
                "cv_unit": _normalize_optional_value(row.get("cv_unit")) or "run",
                "noise_normalization_method": _normalize_optional_value(row.get("noise_normalization_method")) or "identity",
                "noise_nonpositive_policy": _normalize_optional_value(
                    row.get("noise_nonpositive_policy") or row.get("nonpositive_noise_policy")
                )
                or "strict",
                "min_retained_features": _analysis_mvpa_positive_int(
                    row.get("min_retained_features"),
                    default=5,
                ),
                "warn_dropped_feature_fraction": _analysis_mvpa_fraction(
                    row.get("warn_dropped_feature_fraction"),
                    default=0.10,
                ),
            }
        )
    return requests


def _analysis_mvpa_positive_int(value: Any, *, default: int) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        resolved = int(value)
    except (TypeError, ValueError):
        return default
    if resolved < 1:
        return default
    return resolved


def _analysis_mvpa_fraction(value: Any, *, default: float) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        resolved = float(value)
    except (TypeError, ValueError):
        return default
    if resolved != resolved or resolved < 0.0 or resolved > 1.0:
        return default
    return resolved


def _analysis_mvpa_combined_distance_result(
    results: list[Any],
    *,
    distance_requests: list[dict[str, Any]],
) -> Any:
    if len(results) == 1:
        return results[0]
    return {
        "distances": [row for result in results for row in _analysis_mvpa_result_sequence(result, "distances")],
        "qc_rows": [row for result in results for row in _analysis_mvpa_result_sequence(result, "qc_rows")],
        "provenance": {
            "source": "research-core-cli",
            "distance_request_count": len(distance_requests),
            "distance_requests": distance_requests,
            "distance_result_provenance": [
                _analysis_mvpa_object_value(result, "provenance", ()) for result in results
            ],
        },
        "warnings": _unique_messages(
            [message for result in results for message in _analysis_mvpa_result_messages(result, "warnings")]
        ),
        "errors": _unique_messages(
            [message for result in results for message in _analysis_mvpa_result_messages(result, "errors")]
        ),
        "executed": all(_analysis_mvpa_object_bool(result, "executed", default=True) for result in results),
    }


def _mvpa_lifecycle_functions() -> tuple[Any, Any]:
    try:
        from research_platform.neuro.mvpa import plan_mvpa_discovery, validate_mvpa_set_document
    except ImportError as exc:
        raise AnalysisInputError({"error": f"MVPA validation and planning require research-neuro: {exc}"}) from exc
    return validate_mvpa_set_document, plan_mvpa_discovery


def _analysis_mvpa_bundle_handoff(
    *,
    context: dict[str, Any],
    mvpa_name: str,
    bundle_name: str | None,
) -> dict[str, Any] | None:
    """Resolve one requested bundle into the exact units accepted by MVPA planning."""

    if bundle_name is None:
        return None
    normalized_bundle = _normalize_analysis_bundle_name(bundle_name)
    bundle_path = _analysis_bundle_path(context=context, name=normalized_bundle)
    bundle_bytes = bundle_path.read_bytes()
    document = parse_yaml(bundle_bytes.decode("utf-8"), resolve_env=False)
    if not isinstance(document, dict):
        raise AnalysisInputError(
            {
                "error": f"Analysis bundle file {bundle_path.name} must contain a mapping.",
                "bundle": normalized_bundle,
                "expected_path": to_workspace_relative(bundle_path, context["workspace_root"]),
                "next_step": f"rp analysis bundle show {normalized_bundle} --project {context['project_name']}",
            },
        )
    resolution = _resolve_analysis_bundle(
        context=context,
        bundle_name=normalized_bundle,
        document=document,
    )
    observed_mvpa_set = resolution.components.get("mvpa_set")
    if observed_mvpa_set != mvpa_name:
        next_step = f"rp analysis bundle show {normalized_bundle} --project {context['project_name']}"
        raise AnalysisInputError(
            {
                "error": (
                    f"Analysis bundle {normalized_bundle!r} references components.mvpa_set="
                    f"{observed_mvpa_set!r}; expected {mvpa_name!r}. Review it with: {next_step}"
                ),
                "bundle": normalized_bundle,
                "expected_mvpa_set": mvpa_name,
                "observed_mvpa_set": observed_mvpa_set,
                "expected_path": to_workspace_relative(bundle_path, context["workspace_root"]),
                "next_step": next_step,
            },
        )
    return {
        "name": normalized_bundle,
        "path": bundle_path,
        "bundle_config_sha256": hashlib.sha256(bundle_bytes).hexdigest(),
        "document": document,
        "resolution": resolution,
        "exact_units": resolution.included_units,
        "unit_key_columns": resolution.key_columns,
    }


def _analysis_mvpa_document_name(document: dict[str, Any]) -> str | None:
    payload = document.get("mvpa_set")
    if not isinstance(payload, dict):
        payload = document
    return _normalize_optional_value(payload.get("name")) if isinstance(payload, dict) else None


def _analysis_mvpa_filename_errors(document: dict[str, Any], *, expected_name: str) -> list[str]:
    configured_name = _analysis_mvpa_document_name(document)
    if configured_name is None or configured_name == expected_name:
        return []
    return [
        (
            f"MVPA filename/name mismatch: requested {expected_name!r}, but mvpa_set.name is "
            f"{configured_name!r}. Rename the file or update mvpa_set.name so they match."
        )
    ]


def _analysis_mvpa_plan_context(context: dict[str, Any], *, mvpa_path: Path, caller: str) -> dict[str, Any]:
    return {
        "caller": caller,
        "project": context["project_name"],
        "workspace_root": context["workspace_root"],
        "project_root": context["project_root"],
        "config_path": to_workspace_relative(mvpa_path, context["workspace_root"]),
    }


def _analysis_mvpa_lifecycle_state(
    *,
    context: dict[str, Any],
    mvpa_name: str,
    mvpa_path: Path,
    document: dict[str, Any],
    bundle_name: str | None,
    mvpa_config_sha256: str,
    require_explicit_grouping: bool,
    caller: str,
) -> dict[str, Any]:
    """Resolve one read-only, exact MVPA lifecycle state for doctor/plan/run."""

    validate_mvpa_set_document, plan_mvpa_discovery = _mvpa_lifecycle_functions()
    schema_errors = _unique_messages(list(validate_mvpa_set_document(document)))
    filename_errors = _analysis_mvpa_filename_errors(document, expected_name=mvpa_name)
    payload = _analysis_mvpa_payload(document)
    unit_selection = payload.get("unit_selection") if isinstance(payload, dict) else None
    exact_mode = (
        isinstance(unit_selection, dict)
        and _normalize_optional_value(unit_selection.get("mode")) == "exact_units"
    )
    handoff = _analysis_mvpa_bundle_handoff(
        context=context,
        mvpa_name=mvpa_name,
        bundle_name=_normalize_optional_value(bundle_name),
    )
    bundle_errors: list[str] = []
    if exact_mode and handoff is None:
        bundle_errors.append(
            "Exact-unit MVPA execution requires --bundle <bundle>. "
            f"List configured bundles with: rp analysis bundle list --project {context['project_name']}"
        )
    resolution = handoff.get("resolution") if handoff is not None else None
    if resolution is not None:
        bundle_errors.extend(str(value) for value in getattr(resolution, "errors", ()))
    bundle_valid = (not exact_mode and handoff is None) or (
        handoff is not None and resolution is not None and bool(getattr(resolution, "valid", False))
    )

    roots = _analysis_mvpa_root_refs(context)
    roi_sets, missing_roi_sets = _analysis_mvpa_referenced_roi_sets(document, context=context)
    plan = plan_mvpa_discovery(
        document,
        context=_analysis_mvpa_plan_context(context, mvpa_path=mvpa_path, caller=caller),
        roots=roots,
        roi_sets=roi_sets,
        enable_backend_discovery=True,
        exact_units=handoff.get("exact_units") if handoff is not None else None,
        unit_key_columns=handoff.get("unit_key_columns") if handoff is not None else None,
        **({"require_explicit_grouping": True} if require_explicit_grouping else {}),
    )
    plan_payload = plan.to_dict()
    plan_errors = _unique_messages(list(plan_payload.get("errors", [])))
    if not schema_errors and not plan_errors:
        from research_platform.neuro.mvpa.plan import checked_managed_grouping

        try:
            checked_managed_grouping(
                document, plan_payload, plan=plan,
                require_explicit_grouping=require_explicit_grouping,
            )
        except ValueError as exc:
            plan_errors.append(str(exc))
    grouping = {
        "grouping_intent": plan_payload.get("grouping_intent", "omitted"),
        "grouping_columns": plan_payload.get("grouping_columns", []),
        "require_explicit_grouping": plan_payload.get("require_explicit_grouping", require_explicit_grouping),
        "effective_grouping_columns": None,
    }
    schema_valid = not schema_errors and bool(plan_payload.get("schema_valid", False))
    filename_valid = not filename_errors
    source_plan_valid = (
        schema_valid
        and filename_valid
        and bundle_valid
        and not plan_errors
        and str(plan_payload.get("status") or "") not in {"invalid", "error", "skipped-all"}
    )
    representation_kind, representation_errors = _analysis_mvpa_plan_representation(plan_payload)
    runtime_root, runtime_root_errors = _analysis_mvpa_runtime_root_preview(
        document,
        context=context,
        roots=roots,
        mvpa_name=mvpa_name,
    )
    transaction_plan = None
    transaction_errors: list[str] = []
    if runtime_root is not None and representation_kind is not None:
        plan_transaction, _execute_transaction, _runtime_specs = _mvpa_runtime_transaction_functions()
        named_root = roots.get(str(runtime_root["root_ref"]))
        if named_root is None:
            transaction_errors.append("The configured MVPA runtime named root is unavailable.")
        else:
            transaction_plan = plan_transaction(
                named_root=named_root,
                final_root=Path(str(runtime_root["path"])),
                representation_kind=representation_kind,
                existing_output=_analysis_mvpa_runtime_existing_output(document),
            )
            transaction_errors.extend(str(value) for value in transaction_plan.errors)
    else:
        transaction_errors.extend(runtime_root_errors)
    runtime_payload = transaction_plan.to_dict() if transaction_plan is not None else {
        "valid": False,
        "representation_kind": representation_kind,
        "existing_output": _analysis_mvpa_runtime_existing_output(document),
        "outputs": [],
        "collision_paths": [],
        "errors": _unique_messages([*runtime_root_errors, *transaction_errors]),
        "executed": False,
    }
    errors = _unique_messages(
        [
            *schema_errors,
            *filename_errors,
            *bundle_errors,
            *plan_errors,
            *representation_errors,
            *runtime_root_errors,
            *transaction_errors,
            *[f"Referenced ROI set is missing: {name}." for name in missing_roi_sets],
        ]
    )
    plan_valid = source_plan_valid and not representation_errors and not runtime_root_errors and not transaction_errors
    ready_for_materialization = source_plan_valid and bool(plan_payload.get("ready_for_materialization", False))
    ready_for_execution = (
        plan_valid
        and bool(plan_payload.get("ready_for_execution", False))
        and transaction_plan is not None
        and bool(transaction_plan.valid)
        and not missing_roi_sets
    )
    bundle_payload = _analysis_mvpa_bundle_payload(
        context=context,
        handoff=handoff,
        exact_mode=exact_mode,
    )
    checks = _analysis_mvpa_doctor_checks(
        schema_valid=schema_valid,
        schema_errors=schema_errors,
        filename_valid=filename_valid,
        filename_errors=filename_errors,
        exact_mode=exact_mode,
        bundle_valid=bundle_valid,
        bundle_errors=bundle_errors,
        plan_errors=plan_errors,
        plan_payload=plan_payload,
        representation_kind=representation_kind,
        runtime_root_valid=runtime_root is not None and not runtime_root_errors,
        runtime_root_errors=runtime_root_errors,
        transaction_valid=transaction_plan is not None and bool(transaction_plan.valid),
        transaction_errors=transaction_errors,
        missing_roi_sets=missing_roi_sets,
        ready_for_execution=ready_for_execution,
    )
    evidence_ready = all(
        bool(check.get("ok"))
        for check in checks
        if check.get("id") != "execution_readiness"
    )
    ready_for_execution = ready_for_execution and evidence_ready
    if not ready_for_execution:
        checks = _analysis_mvpa_doctor_checks(
            schema_valid=schema_valid,
            schema_errors=schema_errors,
            filename_valid=filename_valid,
            filename_errors=filename_errors,
            exact_mode=exact_mode,
            bundle_valid=bundle_valid,
            bundle_errors=bundle_errors,
            plan_errors=plan_errors,
            plan_payload=plan_payload,
            representation_kind=representation_kind,
            runtime_root_valid=runtime_root is not None and not runtime_root_errors,
            runtime_root_errors=runtime_root_errors,
            transaction_valid=transaction_plan is not None and bool(transaction_plan.valid),
            transaction_errors=transaction_errors,
            missing_roi_sets=missing_roi_sets,
            ready_for_execution=False,
        )
    return {
        "plan": plan,
        "plan_payload": plan_payload,
        "grouping": grouping,
        "require_explicit_grouping": require_explicit_grouping,
        "schema_valid": schema_valid,
        "bundle_valid": bundle_valid,
        "plan_valid": plan_valid,
        "ready_for_materialization": ready_for_materialization,
        "ready_for_execution": ready_for_execution,
        "representation_kind": representation_kind,
        "handoff": handoff,
        "bundle_payload": bundle_payload,
        "roots": roots,
        "roi_sets": roi_sets,
        "missing_roi_sets": missing_roi_sets,
        "runtime_root": runtime_root,
        "transaction_plan": transaction_plan,
        "runtime_payload": runtime_payload,
        "mvpa_config_sha256": mvpa_config_sha256,
        "plan_counts": _analysis_mvpa_plan_counts(
            plan_payload=plan_payload,
            bundle_payload=bundle_payload,
        ),
        "cv_contract": _analysis_mvpa_plan_cv_contract(plan_payload),
        "checks": checks,
        "warnings": _unique_messages(list(plan_payload.get("warnings", []))),
        "errors": errors,
    }


def _analysis_mvpa_plan_representation(plan_payload: dict[str, Any]) -> tuple[str | None, list[str]]:
    rows = plan_payload.get("pattern_rows")
    kinds = _unique_messages(
        [
            str(row.get("representation_kind"))
            for row in rows
            if isinstance(row, dict) and row.get("representation_kind")
        ]
        if isinstance(rows, list)
        else []
    )
    if len(kinds) == 1 and kinds[0] in {"image", "prepared_features"}:
        return kinds[0], []
    if len(kinds) > 1:
        return None, ["MVPA execution does not support mixed image and prepared_features sources in v1."]
    return None, ["MVPA planning did not produce one implemented image or prepared_features representation."]


def _analysis_mvpa_plan_counts(
    *,
    plan_payload: dict[str, Any],
    bundle_payload: dict[str, Any] | None,
) -> dict[str, int]:
    bundle = bundle_payload or {}
    roi_identities = {
        (
            str((row.get("backend_metadata") or {}).get("roi_source_name") or ""),
            str((row.get("backend_metadata") or {}).get("roi_label") or ""),
        )
        for row in plan_payload.get("pattern_rows", [])
        if isinstance(row, dict) and isinstance(row.get("backend_metadata"), dict)
    }
    return {
        "included_units": len(bundle.get("included_units", [])),
        "excluded_units": len(bundle.get("excluded_units", [])),
        "pattern_sources": len(plan_payload.get("pattern_sources", [])),
        "pattern_rows": len(plan_payload.get("pattern_rows", [])),
        "conditions": len(plan_payload.get("conditions", [])),
        "condition_pairs": len(plan_payload.get("condition_pairs", [])),
        "roi_sources": len(plan_payload.get("roi_sources", [])),
        "roi_identities": len({value for value in roi_identities if any(value)}),
    }


def _analysis_mvpa_plan_cv_contract(plan_payload: dict[str, Any]) -> dict[str, Any]:
    requests = _analysis_mvpa_distance_requests(plan_payload)
    units = _unique_messages([str(request["cv_unit"]) for request in requests])
    representations, _errors = _analysis_mvpa_plan_representation(plan_payload)
    return {
        "units": units,
        "label_column": (
            "cross_validation_label"
            if representations == "prepared_features"
            else (_analysis_mvpa_default_cv_label_column(units[0]) if len(units) == 1 else None)
        ),
    }


def _analysis_mvpa_runtime_existing_output(document: dict[str, Any]) -> str:
    payload = _analysis_mvpa_payload(document)
    runtime = payload.get("runtime") if isinstance(payload, dict) else None
    value = _normalize_optional_value(runtime.get("existing_output")) if isinstance(runtime, dict) else None
    return value or "fail"


def _analysis_mvpa_bundle_payload(
    *,
    context: dict[str, Any],
    handoff: dict[str, Any] | None,
    exact_mode: bool,
) -> dict[str, Any] | None:
    if handoff is None:
        return {
            "required": exact_mode,
            "mode": "exact_units" if exact_mode else "legacy_cartesian",
            "valid": not exact_mode,
            "included_units": [],
            "excluded_units": [],
            "unit_key_columns": [],
        }
    resolution = handoff["resolution"]
    return {
        "required": exact_mode,
        "mode": "exact_units",
        "name": handoff["name"],
        "path": to_workspace_relative(handoff["path"], context["workspace_root"]),
        "valid": bool(resolution.valid),
        "unit_key_columns": list(resolution.key_columns),
        "included_units": _json_safe_value(resolution.included_units),
        "excluded_units": _json_safe_value(resolution.excluded_units),
        "not_included_units": _json_safe_value(resolution.not_included_units),
        "dropped_units": _json_safe_value(resolution.dropped_units),
        "incomplete_subjects": _json_safe_value(resolution.incomplete_subjects),
        "components": _json_safe_value(resolution.components),
        "stages": list(resolution.stages),
        "counts": _json_safe_value(resolution.counts),
        "digests": {
            "bundle_config_sha256": handoff["bundle_config_sha256"],
            "source_batch_sha256": resolution.source_batch_sha256,
            "effective_selection_sha256": resolution.effective_config_sha256,
            "bundle_plan_sha256": resolution.plan_digest,
        },
    }


def _analysis_mvpa_doctor_checks(
    *,
    schema_valid: bool,
    schema_errors: list[str],
    filename_valid: bool,
    filename_errors: list[str],
    exact_mode: bool,
    bundle_valid: bool,
    bundle_errors: list[str],
    plan_errors: list[str],
    plan_payload: dict[str, Any],
    representation_kind: str | None,
    runtime_root_valid: bool,
    runtime_root_errors: list[str],
    transaction_valid: bool,
    transaction_errors: list[str],
    missing_roi_sets: list[str],
    ready_for_execution: bool,
) -> list[dict[str, Any]]:
    pattern_rows = tuple(
        row for row in plan_payload.get("pattern_rows", []) if isinstance(row, dict)
    )
    source_summaries = tuple(
        row for row in plan_payload.get("pattern_source_summaries", []) if isinstance(row, dict)
    )
    input_checks = tuple(
        row for row in plan_payload.get("input_checks", []) if isinstance(row, dict)
    )
    adapter_rows = tuple(
        row for row in plan_payload.get("adapter_availability", []) if isinstance(row, dict)
    )
    threshold_rows = tuple(
        row for row in plan_payload.get("event_threshold_rows", []) if isinstance(row, dict)
    )
    coverage = bool(plan_payload.get("analysis_units")) and bool(pattern_rows)
    materialized_summaries = tuple(
        row
        for row in source_summaries
        if row.get("backend") == "materialized_pattern_table"
    )
    usable_row_counts = tuple(
        (row.get("counts") or {}).get("usable_selected_rows")
        for row in materialized_summaries
    )
    usable_coverage_ready = (
        bool(materialized_summaries)
        and all(bool(row.get("usable_coverage_complete")) for row in materialized_summaries)
        and all(
            isinstance(count, int) and not isinstance(count, bool) and count > 0
            for count in usable_row_counts
        )
    )
    selected_coverage_ready = coverage and (
        usable_coverage_ready
        if representation_kind == "prepared_features"
        else True
    )
    has_digest = any(bool(row.get("source_sha256")) for row in source_summaries)
    adapter_ready = bool(plan_payload.get("adapter_availability")) and all(
        bool(row.get("registered")) and bool(row.get("ready_for_execution"))
        for row in adapter_rows
    )
    adapter_findings = [
        str(row.get("reason") or f"Adapter {row.get('backend')!r} is not execution-ready.")
        for row in adapter_rows
        if not bool(row.get("ready_for_execution"))
    ]
    root_checks = tuple(row for row in input_checks if row.get("input_kind") == "root")
    materialized_roots_ready = bool(source_summaries) and all(
        bool(row.get("root_ref"))
        and bool(row.get("portable_reference"))
        and bool(row.get("source_sha256"))
        for row in source_summaries
        if row.get("backend") == "materialized_pattern_table"
    )
    image_roots_ready = bool(root_checks) and all(
        str(row.get("status")) == "ok" and row.get("exists") is not False
        for row in root_checks
    )
    source_root_ready = (
        materialized_roots_ready
        if representation_kind == "prepared_features"
        else image_roots_ready
    )
    bad_input_checks = tuple(
        row
        for row in input_checks
        if str(row.get("status")) in {"error", "missing", "not_checked", "preview_only", "skipped"}
        or row.get("exists") is False
    )
    required_inputs_ready = selected_coverage_ready and not bad_input_checks and (
        has_digest if representation_kind == "prepared_features" else bool(input_checks)
    )
    prepared_metadata = tuple(
        row.get("backend_metadata")
        for row in pattern_rows
        if isinstance(row.get("backend_metadata"), dict)
    )
    condition_roi_ready = selected_coverage_ready and all(
        bool(row.get("condition_id")) for row in pattern_rows
    )
    if representation_kind == "prepared_features":
        condition_roi_ready = condition_roi_ready and len(prepared_metadata) == len(pattern_rows) and all(
            bool(metadata.get("roi_source_name")) and bool(metadata.get("roi_label"))
            for metadata in prepared_metadata
        )
    else:
        condition_roi_ready = condition_roi_ready and bool(plan_payload.get("roi_source_rows"))
    feature_space_ready = representation_kind == "prepared_features" and len(prepared_metadata) == len(pattern_rows) and all(
        bool(metadata.get("feature_count"))
        and bool(metadata.get("voxel_index_hash"))
        and bool(metadata.get("feature_space_id"))
        and bool(metadata.get("roi_definition_id"))
        for metadata in prepared_metadata
    )
    cv_ready = selected_coverage_ready and all(
        bool(row.get("cross_validation_label")) for row in pattern_rows
    )
    centering = plan_payload.get("mean_centering")
    centering_ready = representation_kind == "prepared_features" and isinstance(centering, dict) and all(
        metadata.get("mean_centering_applied") == bool(centering.get("enabled"))
        and str(metadata.get("mean_centering_scope")) == str(centering.get("scope"))
        for metadata in prepared_metadata
    )
    thresholds_ready = all(str(row.get("status")) == "passed" for row in threshold_rows)
    threshold_findings = [
        (
            f"{row.get('threshold')}={row.get('value')} is {row.get('status')}: "
            f"{row.get('reason') or 'no evaluation reason was reported'}."
        )
        for row in threshold_rows
        if str(row.get("status")) != "passed"
    ]
    noise_methods = {
        str(row.get("noise_normalization_method"))
        for row in plan_payload.get("distances", [])
        if isinstance(row, dict)
    }
    noise_ready = representation_kind == "prepared_features" and len(prepared_metadata) == len(pattern_rows)
    if noise_methods == {"identity"}:
        noise_ready = noise_ready and all(
            metadata.get("noise_status") == "unused" and metadata.get("noise_usable") is False
            for metadata in prepared_metadata
        )
    elif noise_methods == {"diagonal"}:
        noise_ready = noise_ready and all(
            metadata.get("noise_status") in {"ok", "warning", "usable"}
            and metadata.get("noise_usable") is True
            for metadata in prepared_metadata
        )
    else:
        noise_ready = False
    external_inputs_ready = required_inputs_ready and (
        representation_kind == "prepared_features" or adapter_ready
    )
    transaction_supported = representation_kind == "prepared_features" and transaction_valid
    values = (
        ("configuration_schema", schema_valid, "MVPA configuration schema is valid.", "Repair the MVPA YAML schema.", schema_errors),
        ("configuration_name", filename_valid, "Filename and mvpa_set.name agree.", "Make the filename and mvpa_set.name agree.", filename_errors),
        ("bundle_reference", bundle_valid, "Bundle selection is valid or not required for compatibility mode.", "Supply a valid --bundle whose components.mvpa_set matches this set.", bundle_errors),
        ("exact_unit_resolution", (not exact_mode) or coverage, "Exact units resolved in configured order.", "Resolve at least one exact included bundle unit.", bundle_errors or plan_errors),
        ("adapter_availability", adapter_ready, "All selected adapters have implemented local execution boundaries.", "Choose an implemented adapter or complete its runtime integration.", adapter_findings),
        ("source_root", source_root_ready, "Configured source roots are available and portable.", "Configure every required named source root.", plan_errors),
        ("required_inputs", required_inputs_ready, "Required source inputs passed planning checks.", "Provide the required table, image, ROI, or external input.", [str(row.get("message") or row.get("input_kind")) for row in bad_input_checks]),
        ("source_digest", representation_kind == "image" or has_digest, "The source digest contract is available.", "Replan a readable materialized source table to obtain its digest.", plan_errors),
        ("selected_coverage", coverage, "Selected unit rows have planned pattern coverage.", "Provide complete selected unit pattern coverage.", plan_errors),
        ("condition_roi_coverage", condition_roi_ready, "Condition and ROI coverage is complete and usable.", "Provide complete usable, non-duplicate condition/ROI rows.", plan_errors),
        ("feature_space_consistency", feature_space_ready, "Feature-space and ROI identities are coherent at planning time.", "Provide portable feature-space, feature-index, and ROI-definition identities.", plan_errors),
        ("canonical_cv_labels", cv_ready, "Canonical cross-validation labels are coherent.", "Repair missing or mismatched CV labels.", plan_errors),
        ("centering_contract", centering_ready, "Centering state and scope match configuration.", "Repair the centering declaration or source rows.", plan_errors),
        ("event_thresholds", thresholds_ready, "Configured event thresholds passed source planning.", "Provide event counts and run coverage that satisfy configured thresholds.", threshold_findings),
        ("noise_requirements", noise_ready, "Noise metadata matches the configured normalization method.", "Repair variance identity, scope, positivity, or width.", plan_errors),
        ("external_runtime_inputs", external_inputs_ready, "Required local/external inputs are ready for the selected representation.", "Provide the missing external runtime or input files.", adapter_findings),
        ("runtime_root", runtime_root_valid, "Runtime root is contained beneath its named root.", "Choose a safe relative runtime root beneath a configured named root.", runtime_root_errors),
        ("output_collisions", transaction_valid, "The complete runtime output set has no collision.", "Choose a new runtime root; existing_output=fail never overwrites.", transaction_errors),
        ("transaction_support", transaction_supported, "Whole-runtime-root transactional execution is implemented.", "Prepared-feature runtime transactions are supported; image execution remains deferred.", transaction_errors),
        ("execution_readiness", ready_for_execution, "All execution-readiness checks passed.", "Resolve the failing checks before using --execute.", [*adapter_findings, *threshold_findings, *missing_roi_sets]),
    )
    return [
        {
            "id": check_id,
            "status": "pass" if ok else "fail",
            "ok": bool(ok),
            "messages": [success if ok else failure],
            "findings": [] if ok else _unique_messages([str(value) for value in findings if str(value)]),
        }
        for check_id, ok, success, failure, findings in values
    ]


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _json_safe_value(to_dict())
    return str(value)


def _analysis_mvpa_referenced_roi_sets(
    document: dict[str, Any],
    *,
    context: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    roi_sets: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for roi_set_ref in _analysis_mvpa_referenced_roi_set_names(document):
        roi_path = _analysis_roi_set_config_path(context=context, name=roi_set_ref)
        if not roi_path.exists():
            missing.append(roi_set_ref)
            continue
        roi_sets[roi_set_ref] = _load_analysis_roi_document(roi_path, config_label="ROI set", resolve_env=False)
    return roi_sets, missing


def _analysis_mvpa_referenced_roi_set_names(document: dict[str, Any]) -> list[str]:
    payload = _analysis_mvpa_payload(document)
    sources = payload.get("roi_sources") if isinstance(payload, dict) else None
    if not isinstance(sources, list):
        return []
    names: list[str] = []
    seen: set[str] = set()
    roi_set_source_types = {"roi_set", "roi_set_runtime", "roi_set_publication"}
    for source in sources:
        if not isinstance(source, dict):
            continue
        source_type = _normalize_optional_value(source.get("source"))
        roi_set_ref = _normalize_optional_value(source.get("roi_set_ref") or source.get("roi_set"))
        if roi_set_ref is None or (source_type is not None and source_type not in roi_set_source_types):
            continue
        if roi_set_ref != Path(roi_set_ref).name or not re.fullmatch(r"[A-Za-z0-9_.-]+", roi_set_ref):
            continue
        if roi_set_ref not in seen:
            names.append(roi_set_ref)
            seen.add(roi_set_ref)
    return names


def _analysis_mvpa_payload(document: dict[str, Any]) -> dict[str, Any]:
    payload = document.get("mvpa_set")
    return payload if isinstance(payload, dict) else document


def _analysis_mvpa_runtime_root_preview(
    document: dict[str, Any],
    *,
    context: dict[str, Any],
    roots: dict[str, Path],
    mvpa_name: str,
) -> tuple[dict[str, Any] | None, list[str]]:
    payload = _analysis_mvpa_payload(document)
    outputs = payload.get("outputs") if isinstance(payload, dict) else None
    if not isinstance(outputs, dict):
        return None, ["mvpa_set.outputs.runtime_root must be defined for MVPA runs."]

    runtime_root = outputs.get("runtime_root")
    if not isinstance(runtime_root, dict):
        return None, ["mvpa_set.outputs.runtime_root must be defined for MVPA runs."]

    return _analysis_mvpa_declared_root_preview(
        runtime_root,
        context=context,
        roots=roots,
        mvpa_name=mvpa_name,
        label="mvpa_set.outputs.runtime_root",
    )


def _analysis_mvpa_declared_root_preview(
    declaration: dict[str, Any],
    *,
    context: dict[str, Any],
    roots: dict[str, Path],
    mvpa_name: str,
    label: str,
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    root_ref = _normalize_optional_value(declaration.get("root_ref"))
    relative_path_template = _normalize_optional_value(declaration.get("path") or declaration.get("relative_path"))
    if root_ref is None:
        errors.append(f"{label}.root_ref must be defined.")
    elif root_ref not in roots:
        errors.append(f"{label}.root_ref {root_ref!r} is not a known root_ref.")
    if relative_path_template is None:
        errors.append(f"{label}.path must be defined.")
    elif _is_absolute_or_parent_relative_path(relative_path_template):
        errors.append(f"{label}.path must be a relative path under root_ref.")

    if errors:
        return None, errors

    assert root_ref is not None
    assert relative_path_template is not None
    relative_path = _render_analysis_mvpa_runtime_path_template(
        relative_path_template,
        mvpa_name=mvpa_name,
        project_name=str(context["project_name"]),
    )
    root_path = _analysis_roi_lexical_absolute_path(roots[root_ref] / relative_path)
    return (
        {
            "root_ref": root_ref,
            "relative_path_template": relative_path_template,
            "relative_path": relative_path,
            "path": str(root_path),
        },
        [],
    )


def _analysis_mvpa_runtime_output_previews(
    runtime_root: dict[str, Any] | None,
    *,
    representation_kind: str | None = None,
    executed: bool = False,
) -> dict[str, dict[str, Any]]:
    root_path = Path(str(runtime_root["path"])) if runtime_root is not None else None
    if representation_kind in {"image", "prepared_features"}:
        _plan_transaction, _execute_transaction, runtime_specs = _mvpa_runtime_transaction_functions()
        relative_paths = tuple(
            (spec.name, spec.relative_path) for spec in runtime_specs(representation_kind)
        )
    else:
        relative_paths = _MVPA_RUNTIME_OUTPUT_RELATIVE_PATHS
    previews: dict[str, dict[str, Any]] = {}
    for name, relative_path in relative_paths:
        previews[name] = {
            "relative_path": relative_path,
            "path": str(root_path / relative_path) if root_path is not None else None,
            "status": "written" if executed else "planned",
            "executed": executed,
        }
    return previews


def _analysis_mvpa_run_planned_steps() -> list[dict[str, Any]]:
    return [{"name": name, "status": "planned", "executed": False} for name in _MVPA_RUN_PLANNED_STEPS]


def _render_analysis_mvpa_runtime_path_template(template: str, *, mvpa_name: str, project_name: str) -> str:
    values = {
        "mvpa_set": mvpa_name,
        "mvpa_set_name": mvpa_name,
        "name": mvpa_name,
        "project": project_name,
        "project_name": project_name,
    }
    rendered = template
    for key, value in values.items():
        rendered = rendered.replace("{" + key + "}", value)
    return rendered.strip("/")


def _is_absolute_or_parent_relative_path(value: str) -> bool:
    posix = PurePosixPath(value)
    windows = PureWindowsPath(value)
    if _reject_home_paths() and posix.parts and posix.parts[0].startswith("~"):
        return True
    return (
        Path(value).expanduser().is_absolute()
        or windows.is_absolute()
        or any(part == ".." for part in (*posix.parts, *windows.parts))
    )


def _load_analysis_mvpa_document_with_digest(
    path: Path,
    *,
    config_label: str,
) -> tuple[dict[str, Any], str]:
    """Parse and fingerprint the same immutable MVPA configuration bytes."""

    raw = path.read_bytes()
    document = parse_yaml(raw.decode("utf-8"), resolve_env=False)
    if not isinstance(document, dict):
        raise AnalysisInputError({"error": f"{config_label} file {path.name} must contain a mapping."})
    return document, hashlib.sha256(raw).hexdigest()
