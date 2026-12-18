"""Read-only planning for configured tabular statistics."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any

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
from .config import _ENV_PATTERN, load_yaml
from .local_status import file_revision, stable_regular_file_bytes
from .paths import ScaffoldNameError, to_workspace_relative, validate_scaffold_name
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
    manifest: dict[str, Any]
    command: list[str]
    execute_script: bytes
    slurm_script: bytes | None
    input_table_path: Path
    input_table_digest: str


def plan_configured_statistics(request: StatisticsRequest, *, context: dict) -> StatisticsPlan:
    """Render a plan from the supplied resolved context, without persisting or executing it.

    Invalid planning inputs raise RunLifecycleError, and invalid analysis names
    raise ScaffoldNameError. Header validation and the digest use the same
    opened table bytes. The in-memory plan confers no execution authority.
    """
    if request.mode not in ("plan", "local", "slurm"):
        raise RunLifecycleError(f"Unsupported statistics planning mode: {request.mode!r}.")
    if isinstance(request.analysis, str) and request.analysis != request.analysis.strip():
        raise ScaffoldNameError("--analysis must be a name without outer whitespace.")
    name = validate_scaffold_name(request.analysis, label="--analysis")
    hpc_options = {"--profile": request.profile, "--role": request.role, "--config": request.config}
    for option, value in hpc_options.items():
        if value is not None and (not isinstance(value, str) or not value or value != value.strip()):
            raise RunLifecycleError(f"{option} must be nonempty text without outer whitespace.")
    if request.role not in (None, "login", "robot"):
        raise RunLifecycleError("--role must be login or robot.")
    if request.mode != "slurm" and any(value is not None for value in hpc_options.values()):
        raise RunLifecycleError("Explicit --profile, --role and --config are supported only in SLURM planning.")
    if not isinstance(request.dry_run, bool):
        raise RunLifecycleError("dry_run must be a boolean.")
    spec = _load_tabular_analysis_spec(context=context, analysis_name=name)
    return _render_tabular_analysis(request, context=context, analysis_name=name, analysis_spec=spec)


def _plan_submission_statistics(
    request: StatisticsRequest, *, context: dict, reviewed: remote_run.ReviewedTable | None,
) -> tuple[StatisticsPlan, remote_run.ReviewedTable]:
    """Bind the header-checked plan to a submission review and verify each re-render."""
    name = validate_scaffold_name(request.analysis, label="--analysis")
    spec = _load_tabular_analysis_spec(context=context, analysis_name=name, reviewed=reviewed)
    if reviewed is None:
        reviewed = remote_run.ReviewedTable.read(spec["input_table_path"])
        if reviewed.digest != spec["digest"] or reviewed.revision != spec["revision"]:
            raise RunLifecycleError("The input table changed during submission review.")
    plan = _render_tabular_analysis(request, context=context, analysis_name=name, analysis_spec=spec)
    return plan, reviewed


def _render_tabular_analysis(
    request: StatisticsRequest, *, context: dict, analysis_name: str, analysis_spec: dict,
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
        "resources": _resolve_run_resources(context=context, workload=_run_resource_workload_key("analysis", "tabular"), mode=mode),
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
        hpc_connection=_resolve_manifest_hpc_connection_hint(
            profile=request.profile, role=request.role, config=request.config,
        ),
    )
    return StatisticsPlan(
        run_root=run_root_path, manifest=manifest, command=command,
        execute_script=execute_script, slurm_script=slurm_script,
        input_table_path=analysis_spec["input_table_path"], input_table_digest=source_table_sha256,
    )


def _check_tabular_analysis_name(name: str) -> None:
    if f"{name}.json".casefold() == TABULAR_TRANSACTION_MANIFEST_NAME.casefold():
        raise ScaffoldNameError(f"Analysis name {name!r} is reserved. Choose a different name.")


def _load_tabular_analysis_spec(
    *, context: dict[str, Any], analysis_name: str, reviewed: remote_run.ReviewedTable | None = None,
) -> dict[str, Any]:
    _check_tabular_analysis_name(analysis_name)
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
    return {"path": spec_path, **_prepare_tabular_statistics(context["workspace_root"], document["analysis"], reviewed)}


def _statistics_path_value(match: re.Match[str]) -> str:
    name, _, fallback = match.groups()
    value = os.environ.get(name, fallback)
    if not value or value.strip() != value:
        raise RunLifecycleError(f"Set {name} to a nonempty, unpadded path for analysis.input_table.")
    return value


def _prepare_tabular_statistics(
    root: Path, analysis: dict[str, Any], reviewed: remote_run.ReviewedTable | None = None,
) -> dict[str, Any]:
    try:
        from research_platform.analysis.statistics import plan_statistics
    except ImportError as exc:
        raise RunLifecycleError("Install research-analysis to plan tabular statistics.") from exc
    table = analysis.get("input_table")
    if isinstance(table, str):
        table = _ENV_PATTERN.sub(_statistics_path_value, table)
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
