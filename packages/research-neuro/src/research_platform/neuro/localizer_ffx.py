"""Plan-only localizer fixed-effects inventory helpers.

This module inspects FEAT-like directory metadata and builds JSON-safe
subject-level fixed-effects plans. It does not run FSL, write outputs, create
ROIs, transform masks, load NIfTI files, or import optional neuroimaging
dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import re
import shlex
import stat
from string import Formatter
from typing import Any
import unicodedata

from research_platform.neuro.fsl.feat_design import (
    ContrastAliasCopeMapping,
    FslContrastNameParseResult,
    _estimate_selector,
    parse_fsl_design_contrast_names,
    resolve_contrast_aliases_to_cope_numbers,
)
from research_platform.neuro.fsl.flame import build_fixed_effects_command_plan


@dataclass(frozen=True)
class LocalizerFeatSourceSpec:
    """A localizer run-level FEAT source declaration."""

    name: str
    root_ref: str
    feat_dir_template: str
    design_file: str = "design.fsf"
    mask_file: str = "mask.nii.gz"
    fields: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class LocalizerContrastAliasSpec:
    """A configured localizer contrast alias resolved through FEAT metadata."""

    contrast_id: str
    aliases: tuple[str, ...] = ()
    contrast_name: str | None = None
    fields: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class RunExclusionSpec:
    """A run exclusion selector applied before inventory grouping."""

    id: str
    reason: str | None = None
    source_name: str | None = None
    subject_id: str | None = None
    session_id: str | None = None
    task_id: str | None = None
    run_id: str | None = None
    fields: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class LocalizerRunSpec:
    """One expected localizer FEAT run."""

    source_name: str
    subject_id: str
    session_id: str | None
    task_id: str | None
    run_id: str
    fields: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class RunLevelFeatInventoryRow:
    """Inventory state for one run-level FEAT and one configured contrast."""

    source_name: str
    subject_id: str
    session_id: str | None
    task_id: str | None
    run_id: str
    contrast_id: str
    feat_dir: str | None
    design_path: str | None
    mask_path: str | None
    contrast_name: str | None
    contrast_number: int | None
    cope_number: int | None
    varcope_number: int | None
    cope_path: str | None
    varcope_path: str | None
    complete: bool
    status: str
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class MissingInputRow:
    """A missing or invalid plan prerequisite."""

    input_kind: str
    message: str
    source_name: str | None = None
    subject_id: str | None = None
    session_id: str | None = None
    task_id: str | None = None
    run_id: str | None = None
    contrast_id: str | None = None
    root_ref: str | None = None
    path: str | None = None
    severity: str = "error"
    status: str = "missing"

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class ExcludedRunRow:
    """A run removed from inventory by an explicit exclusion selector."""

    exclusion_id: str
    source_name: str
    subject_id: str
    session_id: str | None
    task_id: str | None
    run_id: str
    reason: str | None = None
    status: str = "excluded"

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class SubjectLevelFfxJobPlanRow:
    """A subject-level fixed-effects job planned from complete run inputs."""

    job_id: str
    source_name: str
    subject_id: str
    session_id: str | None
    task_id: str | None
    contrast_id: str
    contrast_name: str | None
    contrast_number: int | None
    complete_run_count: int
    run_ids: tuple[str, ...]
    cope_inputs: tuple[str, ...]
    varcope_inputs: tuple[str, ...]
    mask_path: str
    output_dir: str
    work_dir: str
    commands: tuple[tuple[str, ...], ...]
    status: str = "planned"
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class PlannedOutputPathRow:
    """One output path that would be materialized by a future execution step."""

    job_id: str
    path_kind: str
    path: str
    source_name: str
    subject_id: str
    session_id: str | None
    task_id: str | None
    contrast_id: str
    status: str = "planned"

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class RootRefProvenanceRow:
    """Concrete caller-supplied root-ref state used during planning."""

    root_ref: str
    role: str
    path: str | None
    status: str
    message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _json_safe_dataclass(self)


@dataclass(frozen=True)
class LocalizerFixedEffectsPlan:
    """Top-level JSON-safe localizer fixed-effects plan."""

    status: str
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    feat_sources: tuple[LocalizerFeatSourceSpec, ...] = ()
    contrast_aliases: tuple[LocalizerContrastAliasSpec, ...] = ()
    run_exclusions: tuple[RunExclusionSpec, ...] = ()
    inventory_rows: tuple[RunLevelFeatInventoryRow, ...] = ()
    excluded_run_rows: tuple[ExcludedRunRow, ...] = ()
    missing_input_rows: tuple[MissingInputRow, ...] = ()
    ffx_job_rows: tuple[SubjectLevelFfxJobPlanRow, ...] = ()
    output_path_rows: tuple[PlannedOutputPathRow, ...] = ()
    root_ref_rows: tuple[RootRefProvenanceRow, ...] = ()
    min_complete_runs: int = 1
    executed: bool = False
    request: Mapping[str, Any] = field(default_factory=dict)
    input_revisions: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    plan_sha256: str | None = None

    @property
    def valid(self) -> bool:
        return self.status != "error"

    def to_dict(self) -> dict[str, Any]:
        payload = _json_safe_dataclass(self)
        payload["valid"] = self.valid
        payload["plan_only"] = True
        return payload


@dataclass(frozen=True)
class _PlanConfig:
    workflow_name: str | None
    runtime_tag: str | None
    feat_sources: tuple[LocalizerFeatSourceSpec, ...]
    contrast_aliases: tuple[LocalizerContrastAliasSpec, ...]
    run_exclusions: tuple[RunExclusionSpec, ...]
    runs: tuple[LocalizerRunSpec, ...]
    output_root_ref: str | None
    output_subpath: str | None
    output_dir_template: str | None
    work_dir_template: str | None
    min_complete_runs: int
    case_sensitive: bool
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def plan_localizer_fixed_effects(
    document: Mapping[str, Any] | Any,
    *,
    roots: Mapping[str, str | Path | Mapping[str, Any]] | None = None,
    min_complete_runs: int | None = None,
    case_sensitive: bool | None = None,
) -> LocalizerFixedEffectsPlan:
    """Inventory run-level localizer FEATs and plan subject-level FFX jobs.

    Planning is read-only. The function reads only ``design.fsf`` plus the
    local file metadata for ``stats/cope<N>.nii.gz``, ``stats/varcope<N>.nii.gz``,
    and ``mask.nii.gz``-style files.
    """

    try:
        config = _parse_plan_config(
            document,
            min_complete_runs_override=min_complete_runs,
            case_sensitive_override=case_sensitive,
        )
    except ValueError as exc:
        return LocalizerFixedEffectsPlan(status="error", errors=(str(exc),))
    plan = _build_plan(config, roots, _PlanPaths())
    return replace(plan, plan_sha256=_plan_checksum(plan.to_dict())) if plan.valid else plan


def _plan_checksum(payload: Mapping[str, Any]) -> str:
    content = {key: value for key, value in payload.items() if key != "plan_sha256"}
    encoded = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


def _checked_request(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Check a saved plan without accessing the original FEAT tree."""
    request = _mapping(payload.get("request"), "Saved planner request")
    checksum = payload.get("plan_sha256")
    if request.get("version") != 1 or not isinstance(checksum, str):
        raise ValueError("Unsupported localizer plan version or missing checksum.")
    if _plan_checksum(payload) != checksum:
        raise ValueError("Saved localizer plan was edited or damaged (checksum mismatch).")
    return request


def _replay_plan(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, list[dict[str, str]]]]:
    """Rebuild an intact local plan and identify jobs blocked by vanished files."""
    request = _checked_request(payload)
    document = _mapping(request.get("document"), "Saved localizer document")
    settings = _mapping(document.get("localizer_fixed_effects"), "Saved localizer selection")
    runs = settings.get("runs")
    if not isinstance(runs, list) or not runs or not all(isinstance(row, Mapping) for row in runs):
        raise ValueError("Expected explicit saved localizer runs.")
    config = _parse_plan_config(document, min_complete_runs_override=None, case_sensitive_override=None)
    previous = _mapping(payload.get("input_revisions"), "Input revisions")
    paths = _PlanPaths(previous=previous)
    plan = _build_plan(config, _mapping(request.get("roots"), "Saved roots"), paths)
    if not plan.valid:
        raise ValueError("Localizer plan no longer valid: " + " ".join(plan.errors))
    for path, revision in paths.revisions.items():
        if revision != previous.get(path):
            raise ValueError(f"Changed localizer input: {path}.")
    rebuilt = plan.to_dict()
    if _plan_checksum(rebuilt) != payload["plan_sha256"]:
        raise ValueError("Localizer plan differs from the current input inventory or regenerated jobs.")
    rebuilt["plan_sha256"] = payload["plan_sha256"]

    blocked: dict[str, list[dict[str, str]]] = {}
    if paths.absent:
        for row in plan.inventory_rows:
            job_id = _job_id(row.source_name, row.subject_id, row.session_id, row.task_id, row.contrast_id)
            for kind, name in (("design_fsf", row.design_path), ("mask", row.mask_path),
                               ("cope", row.cope_path), ("varcope", row.varcope_path)):
                if name in paths.absent:
                    blocked.setdefault(job_id, []).append({"input_kind": kind, "path": name, "status": "missing"})
    return rebuilt, blocked


def _plan_request(config: _PlanConfig, roots: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only effective settings and values used by the source templates."""
    def settings(**values: Any) -> dict[str, Any]:
        return {key: value for key, value in values.items() if value is not None}

    source_keys = {
        "name", "id", "root_ref", "feat_dir_template", "path_template", "template",
        "design_file", "mask_file", "mask_path",
    }
    selected = {run.source_name for run in config.runs}
    standard = set(_SOURCE_NAMES).union(*_ENTITIES.values())
    templates = {}
    sources = []
    for source in config.feat_sources:
        names = set()
        if source.name in selected:
            names = {key for _, key, _, _ in Formatter().parse(source.feat_dir_template) if key}
        templates[source.name] = names - standard
        sources.append({k: v for k, v in source.fields.items() if k in source_keys or k in names})

    def selection(row: Any) -> dict[str, Any]:
        return {k: v for k, v in vars(row).items() if k != "fields" and v is not None}

    runs = []
    for run in config.runs:
        extras = {k: v for k, v in run.fields.items() if k in templates[run.source_name]}
        runs.append({**extras, **selection(run)})
    return {
        "version": 1,
        "roots": dict(roots),
        "document": {
            "analysis_workflow": settings(name=config.workflow_name, runtime_tag=config.runtime_tag),
            "localizer_fixed_effects": {
                "feat_sources": sources,
                "contrast_aliases": [selection(row) for row in config.contrast_aliases],
                "run_exclusions": [selection(row) for row in config.run_exclusions],
                "runs": runs,
                "min_complete_runs": config.min_complete_runs,
                "case_sensitive": config.case_sensitive,
                "outputs": settings(
                    root_ref=config.output_root_ref, path=config.output_subpath,
                    output_dir_template=config.output_dir_template, work_dir_template=config.work_dir_template,
                ),
            },
        },
    }


def _build_plan(
    config: _PlanConfig, roots: Mapping[str, Any] | None, paths: _PlanPaths,
) -> LocalizerFixedEffectsPlan:
    if config.errors:
        return LocalizerFixedEffectsPlan(
            status="error", errors=config.errors, warnings=config.warnings,
            feat_sources=config.feat_sources, contrast_aliases=config.contrast_aliases,
            run_exclusions=config.run_exclusions, min_complete_runs=config.min_complete_runs,
        )
    warnings = list(config.warnings)
    errors = list(config.errors)
    missing_inputs: list[MissingInputRow] = []
    root_ref_rows: list[RootRefProvenanceRow] = []
    inventory_rows: list[RunLevelFeatInventoryRow] = []
    excluded_rows: list[ExcludedRunRow] = []
    job_rows: list[SubjectLevelFfxJobPlanRow] = []
    output_rows: list[PlannedOutputPathRow] = []
    named_roots: dict[str, str] = {}

    root_cache: dict[tuple[str, str], Path | None] = {}
    source_by_name = {source.name: source for source in config.feat_sources}
    for source in config.feat_sources:
        root_cache[("source", source.root_ref)] = _record_root_ref(
            root_ref_rows,
            roots,
            source.root_ref,
            role=f"feat_source:{source.name}",
            named_roots=named_roots,
            missing_inputs=missing_inputs,
        )

    output_root = None
    if config.output_root_ref is None:
        missing = MissingInputRow(
            input_kind="output_root_ref",
            message="No localizer fixed-effects output root_ref was configured.",
            status="missing",
        )
        missing_inputs.append(missing)
        errors.append(missing.message)
    else:
        output_root = _record_root_ref(
            root_ref_rows,
            roots,
            config.output_root_ref,
            role="fixed_effects_output",
            named_roots=named_roots,
            missing_inputs=missing_inputs,
        )
        if output_root is not None and config.output_subpath:
            output_context = _base_template_context(
                workflow_name=config.workflow_name,
                runtime_tag=config.runtime_tag,
            )
            try:
                output_root = output_root / _render_template(config.output_subpath, output_context)
            except ValueError as exc:
                errors.append(str(exc))
                output_root = None

    if not config.feat_sources:
        errors.append("At least one localizer FEAT source must be configured.")
    if not config.contrast_aliases:
        errors.append("At least one localizer contrast alias must be configured.")
    if not config.runs:
        errors.append("At least one localizer run must be configured or derivable from selectors.")

    # Reserve exclusions before opening any design. Keep the original order within each inventory.
    selections = [
        (run, [item for item in config.run_exclusions if _exclusion_matches(item, run)])
        for run in config.runs
    ]
    for run, exclusion_matches in sorted(selections, key=lambda item: not item[1]):
        for exclusion in exclusion_matches:
            excluded_rows.append(
                ExcludedRunRow(
                    exclusion_id=exclusion.id,
                    source_name=run.source_name,
                    subject_id=run.subject_id,
                    session_id=run.session_id,
                    task_id=run.task_id,
                    run_id=run.run_id,
                    reason=exclusion.reason,
                )
            )

        source = source_by_name[run.source_name]
        source_root = root_cache.get(("source", source.root_ref))
        try:
            run_rows, run_missing = _inventory_run(
                source=source,
                run=run,
                source_root=source_root,
                aliases=config.contrast_aliases,
                workflow_name=config.workflow_name,
                runtime_tag=config.runtime_tag,
                case_sensitive=config.case_sensitive,
                paths=paths,
                excluded=bool(exclusion_matches),
            )
        except (ValueError, OSError, RuntimeError) as exc:
            message = f"Invalid FEAT inputs for {run.subject_id}/{run.run_id}: {exc}"
            missing_inputs.append(_missing_for_run("feat_input", message, run, source=source))
            continue
        inventory_rows.extend(run_rows)
        missing_inputs.extend(run_missing)

    matched = {row.exclusion_id for row in excluded_rows}
    for exclusion in config.run_exclusions:
        if exclusion.id not in matched:
            errors.append(f"Run exclusion {exclusion.id!r} matches no configured run.")
    if excluded_rows and not inventory_rows:
        errors.append("No localizer observations remain after exclusions and inventory checks.")

    request = _plan_request(config, named_roots) if not errors and not missing_inputs else {}
    complete_rows = [row for row in inventory_rows if row.complete]
    groups: dict[tuple[str, str, str | None, str | None, str], list[RunLevelFeatInventoryRow]] = {}
    for row in complete_rows:
        key = (row.source_name, row.subject_id, row.session_id, row.task_id, row.contrast_id)
        groups.setdefault(key, []).append(row)

    for key, rows in sorted(groups.items(), key=lambda item: _group_sort_key(item[0])):
        source_name, subject_id, session_id, task_id, contrast_id = key
        rows = sorted(rows, key=lambda row: row.run_id)
        if len(rows) < config.min_complete_runs:
            message = (
                f"Insufficient complete runs for {source_name}/{subject_id}/"
                f"{_none_to_label(session_id)}/{_none_to_label(task_id)}/{contrast_id}: "
                f"{len(rows)} complete, requires {config.min_complete_runs}."
            )
            missing_inputs.append(
                MissingInputRow(
                    input_kind="insufficient_complete_runs",
                    message=message,
                    source_name=source_name,
                    subject_id=subject_id,
                    session_id=session_id,
                    task_id=task_id,
                    contrast_id=contrast_id,
                    status="insufficient",
                )
            )
            errors.append(message)
            continue
        if output_root is None:
            continue

        try:
            job, planned_paths = _plan_job(
                source_name=source_name,
                subject_id=subject_id,
                session_id=session_id,
                task_id=task_id,
                contrast_id=contrast_id,
                rows=rows,
                output_root=output_root,
                output_dir_template=config.output_dir_template or _DEFAULT_OUTPUT_DIR_TEMPLATE,
                work_dir_template=config.work_dir_template or _DEFAULT_WORK_DIR_TEMPLATE,
                workflow_name=config.workflow_name,
                runtime_tag=config.runtime_tag,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            errors.append(f"Invalid fixed-effects job {key}: {exc}")
            continue
        job_rows.append(job)
        output_rows.extend(planned_paths)

    try:
        paths.validate_destinations(job_rows, output_rows)
    except (ValueError, OSError, RuntimeError) as exc:
        errors.append(f"Invalid fixed-effects destination: {exc}")

    expected_groups = _expected_group_keys(config.runs, config.contrast_aliases, excluded_rows)
    observed_groups = set(groups)
    for key in sorted(expected_groups - observed_groups, key=_group_sort_key):
        source_name, subject_id, session_id, task_id, contrast_id = key
        message = (
            f"No complete localizer runs for {source_name}/{subject_id}/"
            f"{_none_to_label(session_id)}/{_none_to_label(task_id)}/{contrast_id}."
        )
        missing_inputs.append(
            MissingInputRow(
                input_kind="insufficient_complete_runs",
                message=message,
                source_name=source_name,
                subject_id=subject_id,
                session_id=session_id,
                task_id=task_id,
                contrast_id=contrast_id,
                status="insufficient",
            )
        )
        errors.append(message)

    for row in inventory_rows:
        warnings.extend(row.warnings)
        errors.extend(row.errors)
    for row in missing_inputs:
        if row.severity == "warning":
            warnings.append(row.message)
        else:
            errors.append(row.message)

    status = _status(warnings, errors)
    return LocalizerFixedEffectsPlan(
        status=status,
        warnings=tuple(_dedupe(warnings)),
        errors=tuple(_dedupe(errors)),
        feat_sources=tuple(replace(source, fields={}) for source in config.feat_sources),
        contrast_aliases=config.contrast_aliases,
        run_exclusions=config.run_exclusions,
        inventory_rows=tuple(inventory_rows),
        excluded_run_rows=tuple(excluded_rows),
        missing_input_rows=tuple(missing_inputs),
        ffx_job_rows=tuple(job_rows) if not errors else (),
        output_path_rows=tuple(output_rows) if not errors else (),
        root_ref_rows=tuple(root_ref_rows),
        min_complete_runs=config.min_complete_runs,
        executed=False,
        request=request if not errors else {},
        input_revisions=paths.revisions,
    )


def _parse_plan_config(
    document: Mapping[str, Any] | Any,
    *,
    min_complete_runs_override: int | None,
    case_sensitive_override: bool | None,
) -> _PlanConfig:
    errors: list[str] = []
    warnings: list[str] = []
    document = _mapping(document, "localizer fixed-effects document")

    workflow_payload = _mapping(document.get("analysis_workflow", {}), "analysis_workflow")
    extensions = _mapping(workflow_payload.get("extensions", {}), "extensions")
    mvpa_payload = _nested((extensions, workflow_payload, document), "mvpa", "mvpa_extension", "mvpa_workflow")
    sections = ("localizer_fixed_effects", "localizer_ffx", "fixed_effects")
    ffx_payload = _nested((document, mvpa_payload), *sections)
    direct = _DIRECT_FFX_FIELDS.intersection(document)
    misplaced = _DIRECT_FFX_FIELDS.intersection(workflow_payload) - {"outputs"}
    if any(key in document or key in mvpa_payload for key in sections):
        misplaced.update(direct)
    if misplaced:
        raise ValueError(f"Move settings {sorted(misplaced)} into the single localizer_fixed_effects section.")
    if direct:
        ffx_payload = document
    source_payload = _merge(mvpa_payload, ffx_payload)
    outer_keys = ("exclude", "run_exclusions", "excluded_runs", "exclusions", "run_inventory", "localizer_runs")
    for scope in (document, workflow_payload):
        source_payload = _merge(source_payload, {key: scope[key] for key in outer_keys if key in scope})
    workflow_name = _choice(workflow_payload, "name")
    runtime_tag = _choice(workflow_payload, "runtime_tag")
    feat_sources = tuple(_parse_feat_sources(source_payload, errors))
    contrast_aliases = tuple(_parse_contrast_aliases(source_payload, errors))
    run_exclusions = tuple(_parse_run_exclusions(source_payload, errors))
    runs = tuple(_parse_runs(source_payload, (document, workflow_payload, source_payload), feat_sources))
    output_root_ref, output_subpath, output_dir_template, work_dir_template = _parse_output_settings(
        ffx_payload,
        workflow_payload,
        warnings,
    )
    configured_min = source_payload.get("min_complete_runs", 1)
    minimum = configured_min if min_complete_runs_override is None else min_complete_runs_override
    if any(type(value) is not int or value < 1 for value in (configured_min, minimum)):
        raise ValueError("min_complete_runs must be a positive integer.")
    configured_case = source_payload.get("case_sensitive", True)
    case_sensitive = configured_case if case_sensitive_override is None else case_sensitive_override
    if not isinstance(configured_case, bool) or not isinstance(case_sensitive, bool):
        raise ValueError("localizer_fixed_effects.case_sensitive must be a boolean.")

    return _PlanConfig(
        workflow_name=workflow_name,
        runtime_tag=runtime_tag,
        feat_sources=feat_sources,
        contrast_aliases=contrast_aliases,
        run_exclusions=run_exclusions,
        runs=runs,
        output_root_ref=output_root_ref,
        output_subpath=output_subpath,
        output_dir_template=output_dir_template,
        work_dir_template=work_dir_template,
        min_complete_runs=minimum,
        case_sensitive=case_sensitive,
        warnings=tuple(warnings),
        errors=tuple(errors),
    )


def _mapping(raw: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping) or not all(isinstance(k, str) for k in raw):
        raise ValueError(f"{label} must be a mapping with named fields.")
    return raw


def _merge(*rows: Mapping[str, Any]) -> dict[str, Any]:
    result = {}
    for row in rows:
        for key, value in row.items():
            if key in result and (type(result[key]) is not type(value) or result[key] != value):
                raise ValueError(f"Conflicting declarations for {key}.")
            result[key] = value
    return result


def _value(row: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    values = [row[key] for key in keys if key in row]
    if not values:
        return default
    if values[0] is None or any(type(v) is not type(values[0]) or v != values[0] for v in values[1:]):
        raise ValueError(f"Invalid or conflicting declarations for {' / '.join(keys)}.")
    return values[0]


def _nested(rows: Sequence[Mapping[str, Any]], *keys: str) -> Mapping[str, Any]:
    declared = [(key, row[key]) for row in rows for key in keys if key in row]
    if len(declared) > 1:
        raise ValueError(f"Choose one section for {' / '.join(keys)}.")
    if not declared:
        return {}
    key, value = declared[0]
    return _mapping(value, key)


def _text(value: Any, key: str, *, label: bool = True) -> str:
    if not isinstance(value, str) or not value or not value.isprintable() or value != value.strip():
        raise ValueError(f"{key} requires nonempty text without surrounding whitespace.")
    if label and (value in (".", "..") or any(char in value for char in "/\\{}")):
        raise ValueError(f"Use one literal label for {key}: {value!r}.")
    return value


def _choice(
    row: Mapping[str, Any], *keys: str, required: bool = False, label: bool = True,
) -> str | None:
    value = _value(row, *keys)
    if value is None and not required:
        return None
    return _text(value, keys[0], label=label)


_FFX_SELECTION_FIELDS = {
    "contrast_aliases", "contrasts", "localizer_contrasts", "pe_mapping_aliases",
    "sources", "feat_sources", "localizer_feat_sources", "case_sensitive", "min_complete_runs",
}
_DIRECT_FFX_FIELDS = _FFX_SELECTION_FIELDS | {
    "output", "outputs", "output_root_ref", "output_dir_template", "work_dir_template",
}
_MISPLACED_ROW_FIELDS = _FFX_SELECTION_FIELDS | {
    "cohort", "selector", "selectors", "run_inventory", "localizer_runs", "source_names",
    "subjects", "participants", "sessions", "tasks", "runs",
    "subject_ids", "participant_ids", "session_ids", "task_ids", "run_ids",
    "run_exclusions", "excluded_runs", "exclusions", "excluded", "exclude",
}


def _check_row_scope(row: Mapping[str, Any], label: str) -> None:
    misplaced = _MISPLACED_ROW_FIELDS.intersection(row)
    if misplaced:
        raise ValueError(
            f"Misplaced fields on {label}: {sorted(misplaced)}. Configure selection and run_exclusions "
            "under localizer_fixed_effects. Use singular selectors directly on explicit run rows."
        )


def _parse_feat_sources(payload: Mapping[str, Any], errors: list[str]) -> list[LocalizerFeatSourceSpec]:
    rows = _mapping_list(
        _value(payload, "feat_sources", "localizer_feat_sources", "sources"),
        "localizer_fixed_effects.feat_sources", errors,
    )
    sources = []
    for index, row in enumerate(rows):
        _check_row_scope(row, f"feat_sources[{index}]")
        sources.append(LocalizerFeatSourceSpec(
            name=_choice(row, "name", "id", required=True),
            root_ref=_choice(row, "root_ref", required=True),
            feat_dir_template=_choice(row, "feat_dir_template", "path_template", "template", required=True, label=False),
            design_file=_choice(row, "design_file", label=False) or "design.fsf",
            mask_file=_choice(row, "mask_file", "mask_path", label=False) or "mask.nii.gz",
            fields=dict(row),
        ))
    for duplicate in _duplicates([source.name for source in sources]):
        errors.append(f"Duplicate localizer FEAT source name: {duplicate}.")
    return sources


def _parse_contrast_aliases(payload: Mapping[str, Any], errors: list[str]) -> list[LocalizerContrastAliasSpec]:
    keys = ("contrast_aliases", "contrasts", "localizer_contrasts")
    label = "localizer_fixed_effects.contrast_aliases"
    selected = _value(payload, *keys, default=payload.get("pe_mapping_aliases"))
    before = len(errors)
    rows = _alias_rows(selected, label, errors)
    aliases = []
    for index, row in enumerate(rows):
        selector = _estimate_selector(row, contrast=True)
        if selector.errors or selector.identifier is None:
            errors.extend(f"{label}[{index}]: {message}" for message in selector.errors)
            continue
        aliases.append(LocalizerContrastAliasSpec(
            contrast_id=selector.identifier, aliases=selector.aliases, contrast_name=selector.title,
        ))
    for duplicate in _duplicates([alias.contrast_id for alias in aliases]):
        errors.append(f"{label} contains duplicate id: {duplicate}.")
    return aliases if len(errors) == before else []


_ENTITIES = {
    "subject": ("subject_id", "subject", "participant_id", "participant"),
    "session": ("session_id", "session"),
    "task": ("task_id", "task"),
    "run": ("run_id", "run"),
}
_SOURCE_NAMES = ("source_name", "source")


def _parse_run_exclusions(payload: Mapping[str, Any], errors: list[str]) -> list[RunExclusionSpec]:
    nested = _mapping(payload.get("exclusions", {}), "exclusions")
    if set(nested) - {"runs"} or "exclude" in payload:
        raise ValueError("Use run_exclusions with named selection fields.")
    raw = _value(payload, "run_exclusions", "excluded_runs")
    if "runs" in nested:
        if raw is not None and nested["runs"] != raw:
            raise ValueError("Conflicting run exclusions.")
        raw = _value(nested, "runs")
    allowed = set(_SOURCE_NAMES).union(*_ENTITIES.values())
    exclusions = []
    for row in _mapping_list(raw, "run_exclusions", errors):
        selectors = _mapping(row.get("selectors", {}), "run exclusion selectors")
        unknown = (set(row) - {"id", "name", "reason", "selectors"} | set(selectors)) - allowed
        if unknown or ("selectors" in row and not selectors):
            raise ValueError(f"Use nonempty run exclusion selectors. Unknown fields: {sorted(unknown)}.")
        fields = _merge(row, selectors)
        if not allowed.intersection(fields):
            raise ValueError("Each run exclusion must select a source, subject, session, task or run.")
        exclusions.append(RunExclusionSpec(
            id=_choice(row, "id", "name", required=True),
            reason=_choice(row, "reason", label=False),
            source_name=_choice(fields, *_SOURCE_NAMES),
            subject_id=_choice(fields, *_ENTITIES["subject"]),
            session_id=_choice(fields, *_ENTITIES["session"]),
            task_id=_choice(fields, *_ENTITIES["task"]),
            run_id=_choice(fields, *_ENTITIES["run"]),
        ))
    if _duplicates([item.id for item in exclusions]):
        raise ValueError("Provide a unique ID for each run exclusion.")
    return exclusions


def _cohort(
    scopes: Sequence[Mapping[str, Any]], explicit: bool,
) -> dict[str, tuple[str, ...]]:
    names = {alias: entity for entity, keys in _ENTITIES.items() for alias in (*keys, entity + "s")}
    names["participants"] = "subject"
    selected = {}
    for scope in scopes:
        sections = [{key: value for key, value in scope.items() if key in names}]
        if explicit and sections[0].get("runs") == scopes[-1].get("runs"):
            sections[0].pop("runs", None)
        for name in ("cohort", "selector", "selectors"):
            if name in scope:
                sections.append(_mapping(scope[name], name))
        for section in sections:
            for key, raw in section.items():
                if key not in names:
                    raise ValueError(f"Unknown cohort selector {key!r}. Use run_exclusions to exclude runs.")
                if isinstance(raw, Mapping):
                    if set(raw) - {"include", "values", "exclude"} or raw.get("exclude", []) != []:
                        raise ValueError(f"Use include or values for {key} and run_exclusions to exclude runs.")
                    raw = _value(raw, "include", "values")
                if isinstance(raw, str):
                    raw = (raw,)
                if not isinstance(raw, (list, tuple)) or not raw:
                    raise ValueError(f"Supply one or more labels for {key}.")
                labels = tuple(_text(value, key) for value in raw)
                if _duplicates(labels) or selected.setdefault(names[key], labels) != labels:
                    raise ValueError(f"Duplicate or conflicting cohort selection for {key}.")
    return selected


def _parse_runs(
    payload: Mapping[str, Any],
    scopes: Sequence[Mapping[str, Any]],
    feat_sources: Sequence[LocalizerFeatSourceSpec],
) -> list[LocalizerRunSpec]:
    raw = _value(payload, "runs", "run_inventory", "localizer_runs")
    explicit = "run_inventory" in payload or "localizer_runs" in payload or (
        isinstance(raw, (tuple, list)) and any(isinstance(item, Mapping) for item in raw)
    )
    selected = _cohort(scopes, explicit)
    source_names = tuple(source.name for source in feat_sources)
    runs = []
    if explicit:
        if selected or not isinstance(raw, (list, tuple)) or not raw:
            raise ValueError("Supply explicit run rows or a cohort selection, without mixing them.")
        for index, item in enumerate(raw):
            row = _mapping(item, f"runs[{index}]")
            _check_row_scope(row, f"runs[{index}]")
            source = _choice(row, *_SOURCE_NAMES)
            for name in (source,) if source is not None else source_names:
                if name not in source_names:
                    raise ValueError(f"No localizer FEAT source named {name!r} is configured.")
                runs.append(LocalizerRunSpec(
                    source_name=name,
                    subject_id=_choice(row, *_ENTITIES["subject"], required=True),
                    session_id=_choice(row, *_ENTITIES["session"]),
                    task_id=_choice(row, *_ENTITIES["task"]),
                    run_id=_choice(row, *_ENTITIES["run"], required=True),
                    fields=dict(row),
                ))
    else:
        runs = [LocalizerRunSpec(*values) for values in product(
            source_names, selected.get("subject", ()), selected.get("session", (None,)),
            selected.get("task", (None,)), selected.get("run", ()),
        )]
    seen = set()
    for run in runs:
        key = (run.source_name, run.subject_id, run.session_id, run.task_id, run.run_id)
        if key in seen:
            raise ValueError(f"Repeated localizer run {key}.")
        seen.add(key)
    return runs


def _parse_output_settings(
    ffx_payload: Mapping[str, Any],
    workflow_payload: Mapping[str, Any],
    warnings: list[str],
) -> tuple[str | None, str | None, str | None, str | None]:
    outputs = _nested((ffx_payload,), "outputs", "output")
    keys = ("output_root_ref", "output_dir_template", "work_dir_template")
    outputs = _merge(outputs, {key: ffx_payload[key] for key in keys if key in ffx_payload})
    root_ref = _choice(outputs, "root_ref", "output_root_ref")
    subpath = _choice(outputs, "path", "relative_path", label=False)
    if root_ref is None:
        roots = _nested((workflow_payload,), "output_roots", "outputs")
        if len(roots) > 1 and "runtime_root" not in roots:
            raise ValueError("Multiple workflow output roots. Set localizer_fixed_effects.outputs.root_ref.")
        if roots:
            declaration = _mapping(roots.get("runtime_root", next(iter(roots.values()))), "output root")
            root_ref = _choice(declaration, "root_ref", required=True)
            subpath = subpath or _choice(declaration, "path", "relative_path", label=False)
    output_template = _choice(outputs, "output_dir_template", label=False)
    work_template = _choice(outputs, "work_dir_template", label=False)
    if output_template is None:
        warnings.append("No localizer fixed-effects output_dir_template configured. Using a generic plan template.")
    if work_template is None:
        warnings.append("No localizer fixed-effects work_dir_template configured. Using a generic plan template.")
    return root_ref, subpath, output_template, work_template


def _record_root_ref(
    rows: list[RootRefProvenanceRow],
    roots: Mapping[str, str | Path | Mapping[str, Any]] | None,
    root_ref: str,
    *,
    role: str,
    named_roots: dict[str, str],
    missing_inputs: list[MissingInputRow],
) -> Path | None:
    existing = next((row for row in rows if row.root_ref == root_ref and row.role == role), None)
    if existing is not None:
        return Path(existing.path) if existing.path is not None else None
    try:
        root = _root_from_mapping(roots, root_ref)
        if root is None:
            raise ValueError(f"No concrete root was supplied for root_ref {root_ref!r}.")
        named_roots[root_ref] = str(root)
        root = root.resolve()
        if role == "fixed_effects_output" and str(root) != named_roots[root_ref]:
            raise ValueError(f"Choose an output root without symlinks: {named_roots[root_ref]}.")
    except (ValueError, OSError, RuntimeError) as exc:
        message = str(exc)
        rows.append(RootRefProvenanceRow(root_ref=root_ref, role=role, path=None, status="missing", message=message))
        missing_inputs.append(
            MissingInputRow(
                input_kind="root_ref",
                message=message,
                root_ref=root_ref,
                status="missing",
            )
        )
        return None
    rows.append(RootRefProvenanceRow(root_ref=root_ref, role=role, path=str(root), status="resolved"))
    return root


def _root_from_mapping(
    roots: Mapping[str, str | Path | Mapping[str, Any]] | None,
    root_ref: str,
) -> Path | None:
    if not isinstance(roots, Mapping) or root_ref not in roots:
        return None
    raw = roots[root_ref]
    if isinstance(raw, Mapping):
        raw = _value(raw, "path", "root")
    if not isinstance(raw, (str, Path)):
        return None
    path = Path(_text(str(raw), root_ref, label=False)).absolute()
    if ".." in path.parts or "{" in str(path) or "}" in str(path):
        raise ValueError(f"Use a concrete {root_ref} path without traversal: {path}.")
    return path


def _path_key(path: Path) -> Path:
    return Path(unicodedata.normalize("NFC", str(path).casefold()))


_ESTIMATE_NAME = re.compile(r"(?:var)?cope[0-9]+\.nii(?:\.gz)?", re.IGNORECASE)
_REVISION_FIELDS = ("dev", "ino", "size", "mtime_ns", "ctime_ns")


def _file_revision(path: Path, resolved: Path, info: os.stat_result | None) -> dict[str, Any]:
    revision = {k: getattr(info, f"st_{k}") for k in _REVISION_FIELDS} if info else {}
    if path != resolved:
        revision["resolved"] = str(resolved)
        try:
            link = path.lstat()
        except FileNotFoundError:
            return revision
        if stat.S_ISLNK(link.st_mode):
            revision["link"] = [link.st_dev, link.st_ino, link.st_ctime_ns]
    return revision


@dataclass
class _PlanPaths:
    """Track physical observations and path prefixes without pairwise comparisons."""

    owners: dict[tuple[int, int], tuple[str, Path]] = field(default_factory=dict)
    protected: set[Path] = field(default_factory=set)
    revisions: dict[str, dict[str, Any]] = field(default_factory=dict)
    previous: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    absent: set[str] = field(default_factory=set)

    def reserve(self, path: Path, root: Path, role: str) -> Path:
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"{role} escapes its configured source root: {path}.")
        if role == "FEAT directory" or resolved != path:
            self.protected.update((_path_key(path), _path_key(resolved)))
        return resolved

    def inspect(self, path: Path, root: Path, role: str, *, required: bool = True) -> bool:
        resolved = self.reserve(path, root, role)
        if required and role in {"mask", "COPE", "VARCOPE"}:
            for image in (path, resolved):
                if not image.name.endswith((".nii", ".nii.gz")):
                    raise ValueError(f"Use a single-file .nii or .nii.gz {role}, including link targets: {image}.")
        record = required and role != "FEAT directory"
        name = str(path)
        try:
            info = resolved.stat()
        except FileNotFoundError:
            if not record or name not in self.previous:
                return False
            # Preserve this slot for comparison only. Its entire job is ineligible.
            old = _mapping(self.previous[name], f"Saved revision for {path}")
            if any(type(old.get(k)) is not int for k in _REVISION_FIELDS) or old["size"] < 0:
                raise ValueError(f"Invalid saved revision for missing {role}: {path}.")
            self.absent.add(name)
            self.revisions[name] = {k: old[k] for k in _REVISION_FIELDS}
            self.revisions[name].update(_file_revision(path, resolved, None))
            return True
        expected = stat.S_ISDIR if role == "FEAT directory" else stat.S_ISREG
        if not expected(info.st_mode):
            raise ValueError(f"Wrong file type for {role}: {path}.")
        key = (info.st_dev, info.st_ino)
        if key in self.owners:
            other_role, other_path = self.owners[key]
            if role != other_role or role not in ("mask", "design", "excluded estimate"):
                raise ValueError(f"{role} {path} reuses {other_role} {other_path}. Supply distinct observations.")
        self.owners[key] = (role, path)
        if record:
            self.revisions[name] = _file_revision(path, resolved, info)
        return True

    def design(self, path: Path) -> FslContrastNameParseResult:
        revision = self.revisions[str(path)]
        if str(path) in self.absent:
            # Replay only the contrast layout needed to check the skipped jobs.
            old = self.previous[str(path)]
            if not re.fullmatch(r"[0-9a-f]{64}", old["sha256"]):
                raise ValueError(f"Invalid saved checksum for missing design: {path}.")
            revision["sha256"] = old["sha256"]
            text = "\n".join(
                f"set fmri(conname_real.{index}) {shlex.quote(title)}"
                for index, title in old["contrasts"]
            )
        else:
            data = path.read_bytes()
            revision["sha256"] = sha256(data).hexdigest()
            text = data.decode("utf-8")
        result = parse_fsl_design_contrast_names(text)
        revision["contrasts"] = [[c.contrast_number, c.contrast_name] for c in result.contrasts]
        return result

    def reserve_estimates(self, feat_dir: Path, root: Path, *, excluded: bool) -> None:
        # Check the stats directory itself before scanning any entries through it.
        stats = self.reserve(feat_dir / "stats", root, "stats directory")
        if not stats.is_dir():
            return
        with os.scandir(stats) as entries:
            for entry in entries:
                if not (excluded or entry.is_symlink()) or not _ESTIMATE_NAME.fullmatch(entry.name):
                    continue
                if excluded:
                    self.inspect(Path(entry.path), root, "excluded estimate", required=False)
                else:
                    # Even an unselected dangling link can name a future output.
                    self.reserve(Path(entry.path), root, "estimate")

    def validate_destinations(
        self, jobs: Sequence[SubjectLevelFfxJobPlanRow], outputs: Sequence[PlannedOutputPathRow],
    ) -> None:
        duplicates = _duplicates([job.job_id for job in jobs])
        if duplicates:
            raise ValueError(f"Duplicate job IDs {duplicates}. Choose distinct labels.")
        trees = set()
        for row in outputs:
            path = Path(row.path)
            if path.resolve() != path:
                raise ValueError(f"Choose an output path without symlinks: {path}.")
            directory = row.path_kind in ("work_dir", "output_dir")
            if directory:
                key = _path_key(path)
                if key in trees:
                    raise ValueError(f"Repeated work or output directory {path}.")
                trees.add(key)
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            if directory:
                if not stat.S_ISDIR(info.st_mode):
                    raise ValueError(f"Expected a directory at {path}.")
            elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(f"Expected a regular output file without extra links at {path}.")
        for tree in trees:
            if tree in self.protected or any(p in trees or p in self.protected for p in tree.parents):
                raise ValueError(f"Overlapping work, output or input tree at {tree}.")
        for path in self.protected:
            if any(p in trees for p in path.parents):
                raise ValueError(f"Input {path} lies inside a work or output tree.")


def _inventory_run(
    *,
    source: LocalizerFeatSourceSpec,
    run: LocalizerRunSpec,
    source_root: Path | None,
    aliases: Sequence[LocalizerContrastAliasSpec],
    workflow_name: str | None,
    runtime_tag: str | None,
    case_sensitive: bool,
    paths: _PlanPaths,
    excluded: bool,
) -> tuple[tuple[RunLevelFeatInventoryRow, ...], tuple[MissingInputRow, ...]]:
    missing: list[MissingInputRow] = []
    rows: list[RunLevelFeatInventoryRow] = []
    context = _run_template_context(
        source_name=source.name,
        subject_id=run.subject_id,
        session_id=run.session_id,
        task_id=run.task_id,
        run_id=run.run_id,
        workflow_name=workflow_name,
        runtime_tag=runtime_tag,
        extra=_merge(source.fields, run.fields),
    )
    feat_dir: Path | None = None
    design_path: Path | None = None
    mask_path: Path | None = None
    base_errors: list[str] = []
    base_warnings: list[str] = []
    alias_mappings: Mapping[str, ContrastAliasCopeMapping] = {}
    have_mask = False

    if source_root is None:
        if excluded:
            return (), ()
        base_errors.append(f"Missing source root for root_ref {source.root_ref!r}.")
    else:
        feat_dir = source_root / _render_template(source.feat_dir_template, context)
        design_path = feat_dir / _relative_path(source.design_file)
        mask_path = feat_dir / _relative_path(source.mask_file)
        exists = paths.inspect(feat_dir, source_root, "FEAT directory")
        if exists:
            paths.reserve_estimates(feat_dir, source_root, excluded=excluded)
        if excluded:
            if exists:
                paths.inspect(design_path, source_root, "design", required=False)
                paths.inspect(mask_path, source_root, "mask", required=False)
            return (), ()
        if not exists and str(design_path) not in paths.previous:
            message = f"Missing FEAT directory: {feat_dir}."
            missing.append(_missing_for_run("feat_dir", message, run, source=source, path=feat_dir))
            base_errors.append(message)
        elif not paths.inspect(design_path, source_root, "design"):
            message = f"Missing design.fsf: {design_path}."
            missing.append(_missing_for_run("design_fsf", message, run, source=source, path=design_path))
            base_errors.append(message)
        else:
            have_mask = paths.inspect(mask_path, source_root, "mask")
            design_result = paths.design(design_path)
            base_warnings.extend(design_result.warnings)
            base_errors.extend(design_result.errors)
            resolver = resolve_contrast_aliases_to_cope_numbers(
                aliases,
                design_result,
                case_sensitive=case_sensitive,
            )
            alias_mappings = {
                mapping.contrast_id: mapping
                for mapping in resolver.mappings
                if mapping.contrast_id is not None
            }

    for alias in aliases:
        row_warnings = list(base_warnings)
        row_errors = list(base_errors)
        mapping = alias_mappings.get(alias.contrast_id)
        cope_path = None
        varcope_path = None
        complete = False
        if mapping is None and not base_errors:
            message = f"No contrast alias resolver row was produced for {alias.contrast_id!r}."
            row_errors.append(message)
            missing.append(_missing_for_run("contrast_alias", message, run, source=source, contrast_id=alias.contrast_id))
        elif mapping is not None:
            row_warnings.extend(mapping.warnings)
            row_errors.extend(mapping.errors)
            if mapping.status == "error":
                message = "; ".join(mapping.errors) or f"Contrast alias {alias.contrast_id!r} could not be resolved."
                missing.append(
                    _missing_for_run(
                        "contrast_alias",
                        message,
                        run,
                        source=source,
                        contrast_id=alias.contrast_id,
                    )
                )
            elif feat_dir is not None and source_root is not None:
                cope_path = feat_dir / "stats" / str(mapping.cope_filename)
                varcope_path = feat_dir / "stats" / str(mapping.varcope_filename)
                if not paths.inspect(cope_path, source_root, "COPE"):
                    message = f"Missing COPE file: {cope_path}."
                    row_errors.append(message)
                    missing.append(_missing_for_run("cope", message, run, source=source, contrast_id=alias.contrast_id, path=cope_path))
                if not paths.inspect(varcope_path, source_root, "VARCOPE"):
                    message = f"Missing VARCOPE file: {varcope_path}."
                    row_errors.append(message)
                    missing.append(_missing_for_run("varcope", message, run, source=source, contrast_id=alias.contrast_id, path=varcope_path))
                if not have_mask:
                    message = f"Missing mask file: {mask_path}."
                    row_errors.append(message)
                    missing.append(_missing_for_run("mask", message, run, source=source, contrast_id=alias.contrast_id, path=mask_path))
                complete = not row_errors

        rows.append(
            RunLevelFeatInventoryRow(
                source_name=source.name,
                subject_id=run.subject_id,
                session_id=run.session_id,
                task_id=run.task_id,
                run_id=run.run_id,
                contrast_id=alias.contrast_id,
                feat_dir=str(feat_dir) if feat_dir is not None else None,
                design_path=str(design_path) if design_path is not None else None,
                mask_path=str(mask_path) if mask_path is not None else None,
                contrast_name=mapping.matched_contrast_name if mapping is not None else None,
                contrast_number=mapping.contrast_number if mapping is not None else None,
                cope_number=mapping.cope_number if mapping is not None else None,
                varcope_number=mapping.varcope_number if mapping is not None else None,
                cope_path=str(cope_path) if cope_path is not None else None,
                varcope_path=str(varcope_path) if varcope_path is not None else None,
                complete=complete,
                status=_inventory_status(complete, row_warnings, row_errors),
                warnings=tuple(row_warnings),
                errors=tuple(row_errors),
            )
        )
    return tuple(rows), tuple(missing)


def _product_paths(work_dir: Path, output_dir: Path) -> dict[str, Path]:
    return {
        "merged_cope": work_dir / "merged_cope.nii.gz",
        "merged_varcope": work_dir / "merged_varcope.nii.gz",
        "design_file": work_dir / "design.mat",
        "t_contrast_file": work_dir / "design.con",
        "cov_split_file": work_dir / "design.grp",
        "output_cope": output_dir / "stats" / "cope1.nii.gz",
        "output_varcope": output_dir / "stats" / "varcope1.nii.gz",
        "output_mask": output_dir / "mask.nii.gz",
    }


def _plan_job(
    *,
    source_name: str,
    subject_id: str,
    session_id: str | None,
    task_id: str | None,
    contrast_id: str,
    rows: Sequence[RunLevelFeatInventoryRow],
    output_root: Path,
    output_dir_template: str,
    work_dir_template: str,
    workflow_name: str | None,
    runtime_tag: str | None,
) -> tuple[SubjectLevelFfxJobPlanRow, tuple[PlannedOutputPathRow, ...]]:
    first = rows[0]
    contrast_name = _consensus({row.contrast_name for row in rows})
    contrast_number = _consensus({row.contrast_number for row in rows})
    context = _run_template_context(
        source_name=source_name,
        subject_id=subject_id,
        session_id=session_id,
        task_id=task_id,
        run_id=None,
        workflow_name=workflow_name,
        runtime_tag=runtime_tag,
        extra={
            "contrast_id": contrast_id,
            "contrast": contrast_id,
            "contrast_name": contrast_name,
            "contrast_number": contrast_number,
            "cope_number": contrast_number,
            "varcope_number": contrast_number,
        },
    )
    output_dir = output_root / _render_template(output_dir_template, context)
    work_dir = output_root / _render_template(work_dir_template, context)
    products = _product_paths(work_dir, output_dir)
    plan = build_fixed_effects_command_plan(
        cope_inputs=[row.cope_path for row in rows if row.cope_path is not None],
        varcope_inputs=[row.varcope_path for row in rows if row.varcope_path is not None],
        mask_path=str(first.mask_path),
        work_dir=work_dir,
        output_dir=output_dir,
        design_file=products["design_file"],
        t_contrast_file=products["t_contrast_file"],
        merged_cope_path=products["merged_cope"],
        merged_varcope_path=products["merged_varcope"],
    )
    job_id = _job_id(source_name, subject_id, session_id, task_id, contrast_id)
    job = SubjectLevelFfxJobPlanRow(
        job_id=job_id,
        source_name=source_name,
        subject_id=subject_id,
        session_id=session_id,
        task_id=task_id,
        contrast_id=contrast_id,
        contrast_name=contrast_name,
        contrast_number=contrast_number,
        complete_run_count=len(rows),
        run_ids=tuple(row.run_id for row in rows),
        cope_inputs=tuple(str(row.cope_path) for row in rows if row.cope_path is not None),
        varcope_inputs=tuple(str(row.varcope_path) for row in rows if row.varcope_path is not None),
        mask_path=str(first.mask_path),
        output_dir=str(output_dir),
        work_dir=str(work_dir),
        commands=plan.commands,
    )
    path_specs = (
        ("output_dir", output_dir),
        ("work_dir", work_dir),
        *products.items(),
    )
    paths = tuple(
        PlannedOutputPathRow(
            job_id=job_id,
            path_kind=kind,
            path=str(path),
            source_name=source_name,
            subject_id=subject_id,
            session_id=session_id,
            task_id=task_id,
            contrast_id=contrast_id,
        )
        for kind, path in path_specs
    )
    return job, paths


def _missing_for_run(
    input_kind: str,
    message: str,
    run: LocalizerRunSpec,
    *,
    source: LocalizerFeatSourceSpec | None = None,
    contrast_id: str | None = None,
    path: Path | None = None,
) -> MissingInputRow:
    return MissingInputRow(
        input_kind=input_kind,
        message=message,
        source_name=source.name if source is not None else run.source_name,
        subject_id=run.subject_id,
        session_id=run.session_id,
        task_id=run.task_id,
        run_id=run.run_id,
        contrast_id=contrast_id,
        root_ref=source.root_ref if source is not None else None,
        path=str(path) if path is not None else None,
        status="missing",
    )


def _expected_group_keys(
    runs: Sequence[LocalizerRunSpec],
    aliases: Sequence[LocalizerContrastAliasSpec],
    excluded_rows: Sequence[ExcludedRunRow],
) -> set[tuple[str, str, str | None, str | None, str]]:
    excluded_run_keys = {
        (row.source_name, row.subject_id, row.session_id, row.task_id, row.run_id)
        for row in excluded_rows
    }
    keys: set[tuple[str, str, str | None, str | None, str]] = set()
    for run in runs:
        if (run.source_name, run.subject_id, run.session_id, run.task_id, run.run_id) in excluded_run_keys:
            continue
        for alias in aliases:
            keys.add((run.source_name, run.subject_id, run.session_id, run.task_id, alias.contrast_id))
    return keys


def _exclusion_matches(exclusion: RunExclusionSpec, run: LocalizerRunSpec) -> bool:
    checks = (
        (exclusion.source_name, run.source_name),
        (exclusion.subject_id, run.subject_id),
        (exclusion.session_id, run.session_id),
        (exclusion.task_id, run.task_id),
        (exclusion.run_id, run.run_id),
    )
    return all(expected is None or expected == actual for expected, actual in checks)


def _run_template_context(
    *,
    source_name: str,
    subject_id: str,
    session_id: str | None,
    task_id: str | None,
    run_id: str | None,
    workflow_name: str | None,
    runtime_tag: str | None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    context = _base_template_context(workflow_name=workflow_name, runtime_tag=runtime_tag)
    context.update(
        {
            "source": source_name,
            "source_name": source_name,
            "subject": subject_id,
            "subject_id": subject_id,
            "participant": subject_id,
            "participant_id": subject_id,
            "session": session_id or "",
            "session_id": session_id or "",
            "task": task_id or "",
            "task_id": task_id or "",
            "run": run_id,
            "run_id": run_id,
        }
    )
    if extra:
        context = _merge(context, extra)
    return context


def _base_template_context(*, workflow_name: str | None, runtime_tag: str | None) -> dict[str, Any]:
    return {
        "workflow": workflow_name,
        "workflow_name": workflow_name,
        "runtime_tag": runtime_tag,
    }


def _render_template(template: str, context: Mapping[str, Any]) -> Path:
    for _, key, spec, conversion in Formatter().parse(template):
        if key is None:
            continue
        if key not in context or spec or conversion or not key.isidentifier():
            raise ValueError(f"Unknown or unsupported template field {key!r} in {template!r}.")
        value = context[key]
        if value is None:
            hint = " Use {contrast_id} instead." if "contrast_id" in context else ""
            raise ValueError(f"Field {key!r} is unavailable in {template!r}.{hint}")
        if not isinstance(value, (str, int)) or isinstance(value, bool):
            raise ValueError(f"Invalid template value for {key!r}.")
    return _relative_path(template.format_map(context))


def _relative_path(text: str) -> Path:
    path = Path(text)
    if (
        not text or path.is_absolute() or ".." in path.parts or text.startswith("~")
        or not text.isprintable() or any(c in text for c in "\\{}") or text[1:3] == ":/"
    ):
        raise ValueError(f"Use a concrete relative path without traversal: {text!r}.")
    return path


def _alias_rows(raw: Any, label: str, errors: list[str]) -> list[Mapping[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        rows: list[Mapping[str, Any]] = []
        for key, value in raw.items():
            if isinstance(value, Mapping):
                row = dict(value)
                if row.get("id") is not None and row["id"] != key:
                    errors.append(f"{label}.{key} conflicts with its id.")
                row["id"] = key
                rows.append(row)
            elif isinstance(value, str):
                rows.append({"id": key, "aliases": [value]})
            elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
                rows.append({"id": key, "aliases": list(value)})
            else:
                errors.append(f"{label}.{key} must be a mapping, string, or sequence of strings.")
        return rows
    return _mapping_list(raw, label, errors)


def _mapping_list(raw: Any, label: str, errors: list[str]) -> list[Mapping[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        errors.append(f"{label} must be a list of mappings.")
        return []
    rows: list[Mapping[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            errors.append(f"{label}[{index}] must be a mapping.")
            continue
        rows.append(_mapping(item, label))
    return rows


def _consensus(values: set[Any]) -> Any:
    return next(iter(values)) if len(values) == 1 else None


def _duplicates(values: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return tuple(sorted(duplicates))


def _job_id(
    source_name: str,
    subject_id: str,
    session_id: str | None,
    task_id: str | None,
    contrast_id: str,
) -> str:
    parts = [source_name, subject_id]
    if session_id:
        parts.append(session_id)
    if task_id:
        parts.append(task_id)
    parts.append(contrast_id)
    return "_".join(part.replace("/", "_") for part in parts)


def _inventory_status(complete: bool, warnings: Sequence[str], errors: Sequence[str]) -> str:
    if errors:
        return "error"
    if warnings:
        return "warning" if complete else "missing"
    return "complete" if complete else "missing"


def _status(warnings: Sequence[str], errors: Sequence[str]) -> str:
    if errors:
        return "error"
    if warnings:
        return "warning"
    return "ok"


def _group_sort_key(key: tuple[str, str, str | None, str | None, str]) -> tuple[str, str, str, str, str]:
    source_name, subject_id, session_id, task_id, contrast_id = key
    return (source_name, subject_id, session_id or "", task_id or "", contrast_id)


def _none_to_label(value: str | None) -> str:
    return value if value is not None else "<none>"


def _dedupe(values: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            result.append(value)
            seen.add(value)
    return tuple(result)


def _json_safe_dataclass(value: Any) -> dict[str, Any]:
    return {field.name: _json_safe(getattr(value, field.name)) for field in fields(value)}


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe_dataclass(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(child) for child in value]
    return str(value)


_DEFAULT_OUTPUT_DIR_TEMPLATE = "{source_name}/{subject_id}/{session_id}/{task_id}/{contrast_id}/fixed-effects.feat"
_DEFAULT_WORK_DIR_TEMPLATE = "{source_name}/{subject_id}/{session_id}/{task_id}/{contrast_id}/work"


__all__ = [
    "ExcludedRunRow",
    "LocalizerContrastAliasSpec",
    "LocalizerFeatSourceSpec",
    "LocalizerFixedEffectsPlan",
    "LocalizerRunSpec",
    "MissingInputRow",
    "PlannedOutputPathRow",
    "RootRefProvenanceRow",
    "RunExclusionSpec",
    "RunLevelFeatInventoryRow",
    "SubjectLevelFfxJobPlanRow",
    "plan_localizer_fixed_effects",
]
