"""Read-only rendering helpers for managed workflow plans."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
from pathlib import Path, PurePosixPath
import shlex
from typing import Any

from research_platform.hpc.connection import build_manifest_hpc_connection_hint
from research_platform.hpc.remote import resolve_remote_run_root
from research_platform.hpc.slurm import (
    build_slurm_command_script,
    build_slurm_jobspec,
    build_slurm_setup_commands,
    normalize_slurm_batch_script,
    normalize_modules as normalize_slurm_modules,
    normalize_prepare_directories as normalize_slurm_prepare_directories,
    normalize_shell_commands as normalize_slurm_shell_commands,
    render_slurm_script,
    verify_slurm_time,
)

from . import remote_run
from .bootstrap import build_bootstrap_manifest
from .compute import resolve_resource_plan
from .config import resolve_hpc_slurm_site_settings
from .paths import run_path, to_workspace_relative
from .provision import build_provision_plan
from .publish_back import build_publish_back_scaffold
from .run_lifecycle import RunLifecycleError, validate_run_id
from .tabular_output_transaction import (
    OutputSpec as TabularOutputSpec,
    build_transaction_plan as build_tabular_transaction_plan,
)


_NOTEBOOK_BOOTSTRAP_STAMP_FILENAME = ".rp-notebook-bootstrap.sha256"
_NOTEBOOK_BOOTSTRAP_METADATA_FILENAMES = ("pyproject.toml", "setup.cfg", "setup.py")
_TABULAR_OUTPUT_ROOT_TOKEN = "${RP_TABULAR_OUTPUT_ROOT}"


def _resolve_manifest_hpc_connection_hint(
    *, profile: str | None, role: str | None, config: str | None, environment: Mapping[str, str] | None = None,
) -> dict[str, str] | None:
    connection = build_manifest_hpc_connection_hint(profile_name=profile, role=role, config_path=config, environment=environment)
    if connection is None and (role is not None or config is not None):
        raise RunLifecycleError("--role and --config require --profile or a configured SSH profile.")
    return connection


def _run_paths(context: dict[str, Any], run_id: str) -> tuple[Path, Path, Path, Path, Path, Path]:
    validate_run_id(run_id)
    run_root_path = run_path(context["paths"]["artifacts_root"], run_id)
    work_dir = run_root_path / "work"
    output_dir = run_root_path / "outputs"
    log_dir = run_root_path / "logs"
    return run_root_path, work_dir, output_dir, log_dir, run_root_path / "status.yaml", run_root_path / "run-manifest.yaml"


def _execution_block(
    *,
    mode: str,
    command: list[str],
    work_dir: Path | str,
    output_dir: Path | str,
    log_dir: Path | str,
    status_path: Path | str,
    workspace_root: Path,
    dry_run: bool,
) -> dict[str, Any]:
    work_dir_value = str(work_dir) if isinstance(work_dir, str) else to_workspace_relative(work_dir, workspace_root)
    output_dir_value = str(output_dir) if isinstance(output_dir, str) else to_workspace_relative(output_dir, workspace_root)
    log_dir_value = str(log_dir) if isinstance(log_dir, str) else to_workspace_relative(log_dir, workspace_root)
    status_path_value = str(status_path) if isinstance(status_path, str) else to_workspace_relative(status_path, workspace_root)
    return {
        "mode": mode,
        "dry_run": dry_run,
        "cwd": ".",
        "command": command,
        "work_dir": work_dir_value,
        "output_dir": output_dir_value,
        "log_dir": log_dir_value,
        "status_path": status_path_value,
    }


def _infer_slurm_required_executables(command: list[str]) -> list[str]:
    if not command:
        return []
    executable = str(command[0]).strip()
    if not executable or "/" in executable:
        return []
    return [executable]


def _resolve_slurm_run_paths(*, context: dict[str, Any], run_id: str) -> dict[str, str]:
    remote_run_root = resolve_remote_run_root(
        run_id=run_id,
        remote_workspace_root=context["compute"]["slurm"].get("remote_workspace_root"),
        remote_artifacts_root=context["compute"]["slurm"].get("remote_artifacts_root"),
    )
    if not remote_run_root:
        raise RunLifecycleError("SLURM planning requires a remote run root.")
    return {
        "run_root": remote_run_root,
        "work_dir": str(PurePosixPath(remote_run_root) / "work"),
        "output_dir": str(PurePosixPath(remote_run_root) / "outputs"),
        "log_dir": str(PurePosixPath(remote_run_root) / "logs"),
        "status_path": str(PurePosixPath(remote_run_root) / "status.yaml"),
        "manifest_path": str(PurePosixPath(remote_run_root) / "run-manifest.yaml"),
    }


def _render_run_shell_script(
    *,
    commands: list[list[str]],
    workspace_root_ref: str | Path,
) -> bytes:
    package_srcs = [
        "packages/research-analysis/src",
        "packages/research-ml/src",
        "packages/research-utils/src",
    ]
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"cd {shlex.quote(str(workspace_root_ref))}",
        f'export PYTHONPATH="{":".join(package_srcs)}:${{PYTHONPATH:-}}"',
        "",
    ]
    lines.extend(" ".join(_quote_reviewed_command_part(part) for part in command) for command in commands)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _quote_reviewed_command_part(part: str) -> str:
    """Quote a reviewed command argument while retaining the logical output root."""

    prefix = f"{_TABULAR_OUTPUT_ROOT_TOKEN}/"
    if part.startswith(prefix):
        relative = part.removeprefix(prefix)
        candidate = PurePosixPath(relative)
        if not relative or candidate.is_absolute() or any(value in {"", ".", ".."} for value in candidate.parts):
            raise RunLifecycleError("Tabular output arguments must remain beneath the logical output root.")
        return f'"{_TABULAR_OUTPUT_ROOT_TOKEN}/{candidate.as_posix()}"'
    return shlex.quote(part)


def _resolve_execution_workspace_root(*, context: dict[str, Any], mode: str) -> str | Path:
    if mode != "slurm":
        return context["workspace_root"]
    return str(context["compute"]["slurm"].get("remote_workspace_root", ""))


def _resolve_slurm_environment(slurm_config: dict[str, Any]) -> dict[str, str]:
    environment = slurm_config.get("environment")
    if not isinstance(environment, dict):
        return {}
    return {
        str(key).strip(): str(value).strip()
        for key, value in environment.items()
        if str(key).strip() and isinstance(value, str) and str(value).strip()
    }


def _resolve_slurm_prepare_directories(slurm_config: dict[str, Any]) -> list[str]:
    return normalize_slurm_prepare_directories(slurm_config.get("prepare_directories"))


def _complete_run_manifest(
    *,
    context: dict[str, Any],
    run_root_path: Path,
    manifest: dict[str, Any],
    command: list[str],
    mode: str,
    job_name: str,
    hpc_connection: dict[str, str] | None = None,
    environment: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], bytes | None]:
    completed_manifest = dict(manifest)
    slurm_script_bytes: bytes | None = None
    if mode == "slurm":
        remote_run_root = _resolve_slurm_run_paths(context=context, run_id=completed_manifest["run_id"])["run_root"]
        slurm_config = context["compute"]["slurm"]
        setup_commands = _build_repo_slurm_setup_commands(
            remote_workspace_root=str(slurm_config.get("remote_workspace_root", "")),
            workspace_root=Path(context["workspace_root"]),
            modules=normalize_slurm_modules(slurm_config.get("modules")),
            environment=_resolve_slurm_environment(slurm_config),
            pre_activate_commands=normalize_slurm_shell_commands(slurm_config.get("pre_activate_commands")),
            prepare_directories=_resolve_slurm_prepare_directories(slurm_config),
        )
        jobspec = build_slurm_jobspec(
            resources=completed_manifest.get("resources", {}),
            job_name=job_name,
            time=str(slurm_config.get("time", "02:00:00")),
            log_out=str(PurePosixPath(completed_manifest["execution"]["log_dir"]) / "slurm.out"),
            log_err=str(PurePosixPath(completed_manifest["execution"]["log_dir"]) / "slurm.err"),
            command=build_slurm_command_script(
                setup_commands=setup_commands,
                required_executables=_infer_slurm_required_executables(command),
                workflow_command=" ".join(shlex.quote(part) for part in command),
            ),
            slurm_site=resolve_hpc_slurm_site_settings(slurm_config),
        )
        script_path = run_root_path / "submit.sbatch"
        template = context["paths"]["ops_root"] / "slurm" / "job_templates" / "sbatch.job.sh"
        try:
            render = normalize_slurm_batch_script(render_slurm_script(template_path=template, jobspec=jobspec))
            if completed_manifest.get("slice") == "bids":
                verify_slurm_time(render, jobspec["time"])
        except (OSError, ValueError) as exc:
            raise RunLifecycleError(f"Cannot render SLURM template {template}. {exc}") from exc
        slurm_script_bytes = render.encode("utf-8")
        completed_manifest["slurm"] = {"script_path": to_workspace_relative(script_path, context["workspace_root"]), "jobspec": jobspec, "job_id": ""}
        completed_manifest["hpc"] = {
            "target": (context.get("hpc_target") or {}).get("name", ""),
            "ssh_host": slurm_config.get("ssh_host", ""),
            "remote_workspace_root": slurm_config.get("remote_workspace_root", ""),
            "remote_artifacts_root": slurm_config.get("remote_artifacts_root", ""),
            "remote_run_root": remote_run_root,
            "site": {"slurm": resolve_hpc_slurm_site_settings(slurm_config)},
        }
        if hpc_connection is not None:
            completed_manifest["hpc"]["connection"] = dict(hpc_connection)
        try:
            completed_manifest["provision"] = build_provision_plan(
                context=context, manifest=completed_manifest, review_exclusions=True,
            )
        except (OSError, ValueError) as exc:
            raise RunLifecycleError(f"Cannot review transfer exclusions. {exc}") from exc
        bootstrap = build_bootstrap_manifest(context=context, manifest=completed_manifest)
        if bootstrap is not None:
            completed_manifest["bootstrap"] = bootstrap
        try:
            options = {} if environment is None else {"environment": environment}
            remote_run.bind_commands(context["workspace_root"], run_root_path, completed_manifest, **options)
        except (OSError, ValueError) as exc:
            raise RunLifecycleError(f"Cannot review the SLURM connection. {exc}") from exc

    publish_back_payload = dict(context.get("preprocessing", {}).get("publish_back", {}))
    if not publish_back_payload:
        publish_back_payload = dict(context.get("analysis", {}).get("publish_back", {}))
    if completed_manifest.get("slice") == "bids":
        adapter_scaffold = context["tool_adapter"].build_publish_back_scaffold(
            manifest=completed_manifest,
            run_root=str(run_root_path),
            workspace_root=str(context["workspace_root"]),
        )
        if adapter_scaffold.get("default_policy") and not publish_back_payload.get("default_policy"):
            publish_back_payload["default_policy"] = adapter_scaffold["default_policy"]
        if adapter_scaffold.get("items"):
            publish_back_payload["items"] = list(adapter_scaffold["items"])

    completed_manifest["publish_back"] = build_publish_back_scaffold(
        workspace_root=context["workspace_root"],
        run_root=run_root_path,
        publish_back=publish_back_payload,
    )
    return completed_manifest, slurm_script_bytes


def _tabular_planned_output_path(*, mode: str, output_dir: Path | str, filename: str) -> str:
    if mode == "slurm":
        return str(PurePosixPath(output_dir) / filename)
    return f"{_TABULAR_OUTPUT_ROOT_TOKEN}/{filename}"


def _tabular_transaction_plan(
    *,
    run_id: str,
    workflow: dict[str, str],
    outputs: list[tuple[str, str, str]],
) -> dict[str, Any]:
    """Return the stable, reviewed local output-transaction contract."""

    return build_tabular_transaction_plan(
        run_id=run_id,
        workflow_action=workflow["action"],
        workflow_target=workflow["target"],
        outputs=tuple(
            TabularOutputSpec(
                logical_name=logical_name,
                relative_path=relative_path,
                content_type=content_type,
            )
            for logical_name, relative_path, content_type in outputs
        ),
    )


def _build_repo_slurm_setup_commands(
    *,
    remote_workspace_root: str,
    workspace_root: Path,
    modules: list[str],
    environment: dict[str, str] | None,
    pre_activate_commands: list[str],
    prepare_directories: list[str],
) -> list[str]:
    return build_slurm_setup_commands(
        remote_workspace_root=remote_workspace_root,
        modules=modules,
        environment=environment,
        pre_activate_commands=pre_activate_commands,
        prepare_directories=prepare_directories,
        bootstrap_command=_build_repo_bootstrap_command(workspace_root),
        activate_command=_build_repo_activate_command(workspace_root),
    )


def _build_repo_bootstrap_command(workspace_root: Path) -> str | None:
    bootstrap_script = workspace_root / "ops" / "envs" / "dev" / "bootstrap.sh"
    if not bootstrap_script.exists():
        return None
    activate_path = ".venv/bin/activate"
    stamp_path = _NOTEBOOK_BOOTSTRAP_STAMP_FILENAME
    current_stamp = _compute_notebook_bootstrap_stamp(workspace_root)
    return "; ".join(
        [
            (
                f"if [ -f {shlex.quote(activate_path)} ] && [ -f {shlex.quote(stamp_path)} ]"
                f" && [ \"$(tr -d '\\r\\n' < {shlex.quote(stamp_path)})\" = {shlex.quote(current_stamp)} ]"
            ),
            f"then printf '%s\\n' {shlex.quote('Bootstrap already current; skipping.')}",
            (
                "else "
                f"bash {shlex.quote(to_workspace_relative(bootstrap_script, workspace_root))}"
                f" && printf '%s\\n' {shlex.quote(current_stamp)} > {shlex.quote(stamp_path)}"
            ),
            "fi",
        ]
    )


def _build_repo_activate_command(workspace_root: Path) -> str | None:
    bootstrap_script = workspace_root / "ops" / "envs" / "dev" / "bootstrap.sh"
    activate_script = workspace_root / ".venv" / "bin" / "activate"
    if not activate_script.exists() and not bootstrap_script.exists():
        return None
    return f"source {shlex.quote(to_workspace_relative(activate_script, workspace_root))}"


def _compute_notebook_bootstrap_stamp(workspace_root: Path) -> str:
    digest = hashlib.sha256()

    def update_text(value: str) -> None:
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")

    def update_file(path: Path) -> None:
        update_text(str(path.relative_to(workspace_root)))
        if path.exists():
            digest.update(path.read_bytes())
        else:
            digest.update(b"<missing>")
        digest.update(b"\0")

    update_text("notebook-bootstrap-stamp:v1")
    update_file(workspace_root / "ops" / "envs" / "dev" / "bootstrap.sh")
    update_file(workspace_root / "ops" / "envs" / "dev" / "requirements-notebook.txt")
    update_file(workspace_root / "ops" / "envs" / "hpc" / "requirements-runtime.txt")
    update_file(workspace_root / "ops" / "scripts" / "detect_execution_profile.sh")

    packages_root = workspace_root / "packages"
    for package_dir in sorted(packages_root.glob("research-*")):
        if not package_dir.is_dir():
            continue
        update_text(f"package:{package_dir.relative_to(workspace_root)}")
        metadata_found = False
        for filename in _NOTEBOOK_BOOTSTRAP_METADATA_FILENAMES:
            metadata_path = package_dir / filename
            if metadata_path.exists():
                update_file(metadata_path)
                metadata_found = True
        if not metadata_found:
            update_text("metadata:<missing>")

    return digest.hexdigest()


def _resolve_run_resources(*, context: dict[str, Any], workload: str, mode: str) -> dict[str, Any]:
    try:
        return resolve_resource_plan(compute_config=context["compute"], workload=workload, mode=mode)
    except ValueError as exc:
        raise RunLifecycleError(str(exc)) from exc


def _run_resource_workload_key(action: str, target: str) -> str:
    mapping = {
        ("preprocess", "bids"): "bids_preprocess",
        ("analysis", "bids"): "bids_analysis_first_level",
        ("analysis", "tabular"): "tabular_analysis",
        ("preprocess", "tabular"): "tabular_preprocess",
        ("train", "model"): "tabular_train_model",
        ("evaluate", "model"): "tabular_evaluate_model",
    }
    return mapping[(action, target)]


def _default_run_id(mode: str, action: str, target: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{mode}-{action}-{target}"


def _timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
