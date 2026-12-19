"""Read-only planning for configured tabular statistics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any
import unicodedata

from research_platform.hpc.slurm import normalize_environment, normalize_prepare_directories

from . import remote_run
from ._run_planning import (
    _complete_run_manifest,
    _default_run_id,
    _execution_block,
    _render_run_shell_script,
    _resolve_execution_workspace_root,
    _resolve_manifest_hpc_connection_hint,
    _resolve_run_resources,
    _resolve_slurm_run_paths,
    _run_paths,
    _run_resource_workload_key,
    _tabular_planned_output_path,
    _tabular_transaction_plan,
    _timestamp,
)
from .config import ConfigurationParseError, _ENV_PATTERN, _project_binding, load_yaml
from .local_status import file_revision, stable_regular_file_bytes
from .paths import ScaffoldNameError, to_workspace_relative, validate_scaffold_name
from .publish_back import resolve_publish_back_policy
from .run_lifecycle import RunLifecycleError
from .tabular_output_transaction import TRANSACTION_MANIFEST_NAME as TABULAR_TRANSACTION_MANIFEST_NAME


@dataclass(frozen=True)
class StatisticsRequest:
    analysis: str
    mode: str
    run_id: str | None = None
    dry_run: bool = False
    profile: str | None = None
    role: str | None = None
    config: str | None = None


@dataclass(frozen=True)
class StatisticsPlan:
    run_root: Path
    _manifest_json: str = field(repr=False)
    execute_script: bytes
    slurm_script: bytes | None
    input_table_path: Path
    input_table_digest: str

    @property
    def manifest(self) -> dict[str, Any]:
        return json.loads(self._manifest_json)

    @property
    def command(self) -> list[str]:
        return self.manifest["execution"]["command"]


def _manifest_snapshot(manifest: dict[str, Any]) -> str:
    try:
        snapshot = json.dumps(manifest, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise RunLifecycleError("The statistics manifest must contain finite JSON data.") from exc
    if json.loads(snapshot) != manifest:
        raise RunLifecycleError("The statistics manifest must contain JSON data without type conversions.")
    return snapshot


def _planning_environment(context: dict) -> Mapping[str, str] | None:
    try:
        binding = _project_binding(context)
    except ConfigurationParseError as exc:
        raise RunLifecycleError(str(exc)) from exc
    return None if binding is None else binding.environment()


def plan_configured_statistics(request: StatisticsRequest, *, context: dict) -> StatisticsPlan:
    """Render a plan from the supplied resolved context, without persisting or executing it.

    Invalid planning inputs raise RunLifecycleError, and invalid analysis names
    raise ScaffoldNameError. Header validation and the digest use the same
    opened table bytes. The in-memory plan confers no execution authority.
    """
    name = _validate_request(request)
    _validate_context(context, mode=request.mode)
    environment = _planning_environment(context)
    spec = _load_tabular_analysis_spec(context=context, environment=environment, analysis_name=name)
    return _render_tabular_analysis(request, context=context, analysis_name=name, analysis_spec=spec, environment=environment)


def _contains_control(text: str) -> bool:
    return any(unicodedata.category(character) == "Cc" for character in text)


def _validate_request(request: StatisticsRequest, *, submission: bool = False) -> str:
    if not isinstance(request, StatisticsRequest):
        raise RunLifecycleError("Statistics planning requires a StatisticsRequest.")
    allowed_modes = ("slurm",) if submission else ("plan", "local", "slurm")
    if not isinstance(request.mode, str) or request.mode not in allowed_modes:
        raise RunLifecycleError(f"Unsupported statistics planning mode: {request.mode!r}.")
    if isinstance(request.analysis, str):
        if request.analysis != request.analysis.strip():
            raise ScaffoldNameError("--analysis must be a name without outer whitespace.")
        if _contains_control(request.analysis):
            raise ScaffoldNameError("--analysis must not contain control characters.")
    name = validate_scaffold_name(request.analysis, label="--analysis")
    hpc_options = {"--profile": request.profile, "--role": request.role, "--config": request.config}
    for option, value in hpc_options.items():
        if value is None:
            continue
        if not isinstance(value, str) or not value or value != value.strip():
            raise RunLifecycleError(f"{option} must be nonempty text without outer whitespace.")
        if _contains_control(value):
            raise RunLifecycleError(f"{option} must not contain control characters.")
    if request.role not in (None, "login", "robot"):
        raise RunLifecycleError("--role must be login or robot.")
    if request.mode != "slurm" and any(value is not None for value in hpc_options.values()):
        raise RunLifecycleError("Explicit --profile, --role and --config are supported only in SLURM planning.")
    if not isinstance(request.dry_run, bool):
        raise RunLifecycleError("dry_run must be a boolean.")
    _check_tabular_analysis_name(name)
    return name


def _mapping(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise RunLifecycleError(f"{label} must be a mapping in the resolved statistics context.")
    return value


def _require_absolute_path(value: Any, label: str) -> None:
    if not isinstance(value, Path) or not value.is_absolute() or "\0" in str(value):
        raise RunLifecycleError(f"{label} must be an absolute Path in the resolved statistics context.")


def _validate_resource_fields(section: dict, label: str, fields: tuple[str, ...]) -> None:
    for key in fields:
        value = section.get(key)
        if value is None:
            continue
        if not isinstance(value, (str, int, float)) or (isinstance(value, float) and not math.isfinite(value)):
            raise RunLifecycleError(f"{label}.{key} must be a finite resource value.")


def _validate_compute_policy(policy: dict) -> None:
    fields = ("cpus", "ram_gb", "threads", "n_jobs")
    presets = _mapping(policy.get("presets", {}), "compute.policy.presets")
    workloads = _mapping(policy.get("workloads", {}), "compute.policy.workloads")
    for name, value in presets.items():
        label = f"compute.policy.presets.{name}"
        _validate_resource_fields(_mapping(value, label), label, fields)
    for name, value in workloads.items():
        if not isinstance(value, str):
            label = f"compute.policy.workloads.{name}"
            _validate_resource_fields(_mapping(value, label), label, fields)


def _validate_slurm_context(context: dict, paths: dict, slurm: dict) -> None:
    _require_absolute_path(paths.get("ops_root"), "paths.ops_root")
    for field_name in ("remote_workspace_root", "remote_artifacts_root", "ssh_host"):
        value = slurm.get(field_name)
        if value is not None and (not isinstance(value, str) or _contains_control(value)):
            raise RunLifecycleError(f"compute.slurm.{field_name} must be text without control characters.")
    if context.get("hpc_target") is not None:
        target_name = _mapping(context["hpc_target"], "hpc_target").get("name", "")
        if not isinstance(target_name, str) or _contains_control(target_name):
            raise RunLifecycleError("hpc_target.name must be text without control characters.")
    bootstrap = _mapping(slurm.get("bootstrap", {}), "compute.slurm.bootstrap")
    if bootstrap.get("enabled"):
        _mapping(bootstrap.get("hooks", {}), "compute.slurm.bootstrap.hooks")
    try:
        normalize_environment(slurm.get("environment"))
        normalize_prepare_directories(slurm.get("prepare_directories"))
    except ValueError as exc:
        raise RunLifecycleError(str(exc)) from exc


def _validate_publish_back(context: dict) -> None:
    preprocessing = _mapping(context.get("preprocessing", {}), "preprocessing")
    publish_back = _mapping(preprocessing.get("publish_back", {}), "preprocessing.publish_back")
    if not publish_back:
        analysis = _mapping(context.get("analysis", {}), "analysis")
        publish_back = _mapping(analysis.get("publish_back", {}), "analysis.publish_back")
    items = publish_back.get("items")
    if items is not None and not isinstance(items, list):
        raise RunLifecycleError("publish_back.items must be a list.")
    try:
        resolve_publish_back_policy(publish_back.get("default_policy"), default="never")
    except ValueError as exc:
        raise RunLifecycleError(str(exc)) from exc


def _validate_context(context: dict, *, mode: str) -> None:
    _mapping(context, "context")
    for key in ("workspace_root", "project_root"):
        _require_absolute_path(context.get(key), key)
    paths = _mapping(context.get("paths"), "paths")
    _require_absolute_path(paths.get("artifacts_root"), "paths.artifacts_root")
    project = _mapping(context.get("project"), "project")
    name = project.get("name")
    if not isinstance(name, str) or not name.strip() or _contains_control(name):
        raise RunLifecycleError("project.name must be nonblank text without control characters.")
    compute = _mapping(context.get("compute"), "compute")
    local = _mapping(compute.get("local", {}), "compute.local")
    slurm = _mapping(compute.get("slurm", {}), "compute.slurm")
    policy = _mapping(compute.get("policy", {}), "compute.policy")
    _validate_resource_fields(local, "compute.local", ("jobs",))
    _validate_resource_fields(slurm, "compute.slurm", ("cpus", "mem"))
    _validate_compute_policy(policy)
    if mode == "slurm":
        _validate_slurm_context(context, paths, slurm)
    _validate_publish_back(context)


def _plan_submission_statistics(
    request: StatisticsRequest, *, context: dict, reviewed: remote_run.ReviewedTable | None,
) -> tuple[StatisticsPlan, remote_run.ReviewedTable]:
    """Bind the header-checked plan to a submission review and verify each re-render."""
    name = _validate_request(request, submission=True)
    if reviewed is not None and not isinstance(reviewed, remote_run.ReviewedTable):
        raise RunLifecycleError("Statistics submission requires a ReviewedTable or None.")
    _validate_context(context, mode=request.mode)
    environment = _planning_environment(context)
    spec = _load_tabular_analysis_spec(context=context, environment=environment, analysis_name=name, reviewed=reviewed)
    if reviewed is None:
        reviewed = remote_run.ReviewedTable.read(spec["input_table_path"])
        if reviewed.digest != spec["digest"] or reviewed.revision != spec["revision"]:
            raise RunLifecycleError("The input table changed during submission review.")
    plan = _render_tabular_analysis(request, context=context, analysis_name=name, analysis_spec=spec, environment=environment)
    return plan, reviewed


def _resolve_statistics_resources(context: dict, mode: str) -> dict[str, Any]:
    try:
        return _resolve_run_resources(context=context, workload=_run_resource_workload_key("analysis", "tabular"), mode=mode)
    except OverflowError as exc:
        raise RunLifecycleError("Compute resource values exceed the supported numeric range.") from exc


def _render_tabular_analysis(
    request: StatisticsRequest, *, context: dict, analysis_name: str, analysis_spec: dict,
    environment: Mapping[str, str] | None = None,
) -> StatisticsPlan:
    mode = request.mode
    context = dict(context, slice="tabular", feature_table_path=analysis_spec["input_table_path"])
    run_id = request.run_id if request.run_id is not None else _default_run_id(mode, "analysis", "tabular")
    run_root_path, work_dir, output_dir, log_dir, status_path, manifest_path = _run_paths(context, run_id)
    slurm_run_paths = _resolve_slurm_run_paths(context=context, run_id=run_id) if mode == "slurm" else None
    work_dir_value: Path | str = slurm_run_paths["work_dir"] if slurm_run_paths else work_dir
    output_dir_value: Path | str = slurm_run_paths["output_dir"] if slurm_run_paths else output_dir
    log_dir_value: Path | str = slurm_run_paths["log_dir"] if slurm_run_paths else log_dir
    status_path_value: Path | str = slurm_run_paths["status_path"] if slurm_run_paths else status_path
    report_filename = f"{analysis_name}.json"
    report_path_value = _tabular_planned_output_path(
        mode=mode,
        output_dir=output_dir_value,
        filename=report_filename,
    )
    source_table_sha256 = analysis_spec["digest"]
    stats_command = [
        "python3", "-m", "research_platform.analysis.cli", *analysis_spec["arguments"],
        "--output", report_path_value, "--expected-table-sha256", source_table_sha256,
    ]
    execute_script = _render_run_shell_script(
        commands=[stats_command],
        workspace_root_ref=_resolve_execution_workspace_root(context=context, mode=mode),
    )
    shell_script_path = run_root_path / "execute.sh"
    command = (
        ["bash", str(PurePosixPath(slurm_run_paths["run_root"]) / "execute.sh")]
        if slurm_run_paths
        else ["bash", to_workspace_relative(shell_script_path, context["workspace_root"])]
    )
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "created_at": _timestamp(),
        "slice": "tabular",
        "workflow": {"action": "analysis", "target": "tabular"},
        "project": {"name": context["project"]["name"], "root": to_workspace_relative(context["project_root"], context["workspace_root"])},
        "analysis": {
            "name": analysis_name,
            "path": to_workspace_relative(analysis_spec["path"], context["workspace_root"]),
            "kind": analysis_spec["analysis"]["kind"],
        },
        "batch": {"name": "", "path": "", "row_count": 0, "selected_row": {}},
        "resources": _resolve_statistics_resources(context, mode),
        "tool": {"analysis": analysis_spec["analysis"]["kind"]},
        "source_digests": {"input_table_sha256": source_table_sha256},
        "plan": {"commands": [list(stats_command)]},
        "outputs": {
            "analysis_report": report_path_value if slurm_run_paths else to_workspace_relative(output_dir / report_filename, context["workspace_root"]),
        },
        "execution": _execution_block(
            mode=mode,
            command=command,
            work_dir=work_dir_value,
            output_dir=output_dir_value,
            log_dir=log_dir_value,
            status_path=status_path_value,
            workspace_root=context["workspace_root"],
            dry_run=bool(request.dry_run or mode == "plan"),
        ),
    }
    manifest["analysis"]["config"] = dict(analysis_spec["analysis"])
    if mode in {"plan", "local"}:
        manifest["output_transaction"] = _tabular_transaction_plan(
            run_id=run_id,
            workflow=dict(manifest["workflow"]),
            outputs=[("analysis_report", report_filename, "json")],
        )
    manifest, slurm_script = _complete_run_manifest(
        context=context,
        run_root_path=run_root_path,
        manifest=manifest,
        command=command,
        mode=mode,
        job_name=f"analysis-tabular-{run_id}",
        environment=environment,
        hpc_connection=_resolve_manifest_hpc_connection_hint(
            profile=request.profile, role=request.role, config=request.config, environment=environment,
        ),
    )
    return StatisticsPlan(
        run_root=run_root_path, _manifest_json=_manifest_snapshot(manifest),
        execute_script=execute_script, slurm_script=slurm_script,
        input_table_path=analysis_spec["input_table_path"], input_table_digest=source_table_sha256,
    )


def _check_tabular_analysis_name(name: str) -> None:
    if f"{name}.json".casefold() == TABULAR_TRANSACTION_MANIFEST_NAME.casefold():
        raise ScaffoldNameError(f"Analysis name {name!r} is reserved. Choose a different name.")


def _load_tabular_analysis_spec(
    *, context: dict[str, Any], analysis_name: str, reviewed: remote_run.ReviewedTable | None = None,
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    spec_path = context["project_root"] / "config" / "analysis" / f"{analysis_name}.yaml"
    if not spec_path.exists():
        raise RunLifecycleError(f"Analysis spec was not found: {spec_path}")
    try:
        document = load_yaml(spec_path, resolve_env=False)
    except (OSError, ValueError) as exc:
        raise RunLifecycleError(f"Cannot read analysis spec {spec_path}. {exc}") from exc
    if not isinstance(document, dict) or not isinstance(document.get("analysis"), dict):
        raise RunLifecycleError(f"Analysis spec must define an analysis mapping: {spec_path}")
    if set(document) != {"analysis"}:
        raise RunLifecycleError("Place all tabular analysis settings inside the analysis mapping.")
    prepared = _prepare_tabular_statistics(context["workspace_root"], document["analysis"], reviewed, environment=environment)
    return {"path": spec_path, **prepared}


def _statistics_path_value(match: re.Match[str], values: Mapping[str, str]) -> str:
    name, _, fallback = match.groups()
    value = values.get(name, fallback)
    if not value or value.strip() != value:
        raise RunLifecycleError(f"Set {name} to a nonempty, unpadded path for analysis.input_table.")
    return value


def _prepare_tabular_statistics(
    root: Path, analysis: dict[str, Any], reviewed: remote_run.ReviewedTable | None = None, *,
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    try:
        from research_platform.analysis.statistics import plan_statistics
    except ImportError as exc:
        raise RunLifecycleError("Install research-analysis to plan tabular statistics.") from exc
    table = analysis.get("input_table")
    if isinstance(table, str):
        values = os.environ if environment is None else environment
        table = _ENV_PATTERN.sub(lambda match: _statistics_path_value(match, values), table)
    if not isinstance(table, str) or not table or table.strip() != table or "\0" in table or "${" in table:
        raise RunLifecycleError("Supply analysis.input_table as a text path without leading or trailing spaces.")
    try:
        path = (root / table).resolve(strict=True)
        if reviewed is None:
            revision = file_revision(path.lstat())
            source = stable_regular_file_bytes(path, label="Tabular input table")
            digest = hashlib.sha256(source).hexdigest()
        else:
            # Repeated submission checks compare the full request to the header-checked plan.
            reviewed.verify(path)
            revision = reviewed.revision
            source = None
            digest = reviewed.digest
        config, arguments = plan_statistics(source, dict(analysis, input_table=to_workspace_relative(path, root)))
    except (OSError, RuntimeError) as exc:
        raise RunLifecycleError("Cannot open analysis.input_table. Check the path and permissions.") from exc
    except ValueError as exc:
        raise RunLifecycleError(str(exc)) from exc
    return {"analysis": config, "input_table_path": path, "digest": digest, "arguments": arguments, "revision": revision}
