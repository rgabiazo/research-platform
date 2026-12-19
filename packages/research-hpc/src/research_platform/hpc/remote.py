
"""Remote stage/status/pull helpers for already planned runs."""

from __future__ import annotations

from collections.abc import Mapping
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
from typing import Any, Callable

from ._pull_storage import PullBackendUnavailable, local_pull_storage, publish_pull as _publish_pull
from ._yaml import write_yaml
from .workspace import acquire, reservation, run_owner
from .manifest import _directory, _run_claim, verify_stage_files
from .connection import ResolvedHpcConnection, build_manifest_hpc_connection_hint, resolve_hpc_connection
from .exclusions import capture_exclusions, command_exclusions, exclusion_path, exclusion_values, read_exclusion, verify_exclusions
from .ssh import build_ssh_command
from .submission import checked_submission, render_submit_command, valid_allocation
from .sync import (
    build_rsync_pull_command as build_host_rsync_pull_command,
    build_rsync_push_command as build_host_rsync_push_command,
)
from .transfers import build_rsync_pull_command as build_profile_rsync_pull_command, build_rsync_push_command as build_profile_rsync_push_command

_INVALID_VERIFICATION = "Invalid remote path verification reply. Check SSH output and retry verification."
Runner = Callable[..., subprocess.CompletedProcess[str]]
_FILE_ONLY = ("--no-recursive", "--no-links", "--no-devices", "--no-specials", "--")
_SOURCE_TYPES = {"file": stat.S_ISREG, "directory": stat.S_ISDIR}


def resolve_remote_run_root(*, run_id: str, remote_workspace_root: str | None, remote_artifacts_root: str | None) -> str:
    if remote_artifacts_root:
        return str(PurePosixPath(remote_artifacts_root) / "runs" / run_id)
    if remote_workspace_root:
        return str(PurePosixPath(remote_workspace_root) / "artifacts" / "runs" / run_id)
    return ""


def submission_command(manifest: dict) -> str:
    workspace = manifest.get("provision", {}).get("remote_workspace_root") or manifest["hpc"].get("remote_workspace_root")
    return render_submit_command(_require_remote_run_root(manifest), workspace)


def _stage_roots(manifest: dict) -> dict:
    hpc = manifest.get("hpc", {})
    fields = ("remote_run_root", "remote_workspace_root", "remote_artifacts_root")
    roots = {field: hpc[field] for field in fields if field in hpc}
    provision = manifest.get("provision", {})
    if "remote_workspace_root" in provision:
        roots["provision_workspace_root"] = provision["remote_workspace_root"]
    roots["runtime_directories"] = _runtime_remote_directories(manifest)
    return roots


def _absolute_destination(value: object, field: str) -> PurePosixPath:
    raw = value if isinstance(value, str) else ""
    path = PurePosixPath(raw)
    if (
        path.anchor != "/" or len(path.parts) < 2 or ".." in path.parts or str(path) != raw
        or any(not char.isalnum() and char not in "/._-+@" for char in raw)
    ):
        raise ValueError(
            f"Invalid {field} {value!r}. Configure an absolute POSIX {field} below / using letters, digits and /._-+@."
        )
    return path


def _check_destinations(roots: dict, entries: list[dict]) -> None:
    run = _absolute_destination(roots.get("remote_run_root"), "remote_run_root")
    for field in ("remote_workspace_root", "provision_workspace_root", "remote_artifacts_root"):
        if field in roots and roots[field] != "":
            shared = _absolute_destination(roots[field], field)
            if shared.is_relative_to(run):
                raise ValueError(f"{field} {shared} overlaps remote run {run}. Choose separate roots and replan.")
    for field, value in roots["runtime_directories"].items():
        directory = _absolute_destination(value, field)
        if not directory.is_relative_to(run):
            raise ValueError(f"Set {field} to use the remote run directory {run} or one of its subdirectories.")
    workspace = roots.get("provision_workspace_root") or roots.get("remote_workspace_root", "")
    if workspace and roots.get("remote_workspace_root") not in (None, "", workspace):
        raise ValueError("Provision and execution must use the same remote workspace.")
    if workspace and run.is_relative_to(reservation(workspace)):
        raise ValueError("Choose a remote run outside the workspace reservation.")
    for entry in entries:
        destination = entry.get("destination")
        if not isinstance(destination, str) or not destination.strip() or destination == ".":
            raise ValueError("A shared transfer needs a nonempty remote destination. Check the provision plan.")
        effective = _resolve_remote_destination_path(remote_workspace_root=workspace, destination=destination)
        target = _absolute_destination(effective, "transfer destination")
        if not workspace or not target.is_relative_to(workspace):
            raise ValueError("Stage transfers must stay within the reserved workspace. Provision external inputs separately.")
        if target.is_relative_to(reservation(workspace)) or reservation(workspace).is_relative_to(target):
            raise ValueError("A transfer would overwrite the workspace reservation. Choose separate roots.")
        if target.is_relative_to(run) or run.is_relative_to(target):
            raise ValueError(f"Shared transfer {target} overlaps remote run {run}. Choose separate roots and replan.")


def validate_stage_destinations(manifest: dict, *, require_workspace: bool = False) -> None:
    roots = _stage_roots(manifest)
    if require_workspace and not roots.get("remote_workspace_root"):
        raise ValueError("Configure an absolute POSIX remote_workspace_root before planning.")
    entries = [entry for scope in manifest.get("provision", {}).get("scopes", []) for entry in scope.get("entries", [])]
    _check_destinations(roots, entries)


def render_stage_commands(
    *,
    workspace_root: str | Path,
    run_root: str | Path,
    manifest: dict[str, Any],
    exclude_file: str | Path | None,
    run_files: tuple[str, ...] | None = None,
    profile_name: str | None = None,
    role: str | None = None,
    config_path: str | Path | None = None,
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Render transfer and submission commands together without writing a stage."""
    workspace_root_path = Path(workspace_root).resolve()
    provision = manifest.get("provision", {})
    remote_workspace_root = provision.get("remote_workspace_root") or manifest.get("hpc", {}).get("remote_workspace_root", "")
    run_root_path = Path(run_root)
    stage_dir = run_root_path / "hpc" / "stage"
    connection = resolve_hpc_connection(
        for_stage=True,
        manifest=manifest,
        profile_name=profile_name,
        role=role,
        config_path=config_path,
        environment=environment,
        workspace_root=workspace_root_path,
    )
    remote_run_root = _require_remote_run_root(manifest)
    push_commands: list[dict[str, Any]] = []
    roots = _stage_roots(manifest)
    prepare = _prepare_run_command(roots, [
        entry for scope in provision.get("scopes", []) for entry in scope.get("entries", [])
    ])
    policies = []
    run_exclusions = capture_exclusions([] if exclude_file is None else [exclude_file])
    run_command = _build_push_command(
        connection=connection, source=stage_dir, destination=remote_run_root, exclude_file=exclude_file,
    )
    verify_exclusions(run_command, run_exclusions)
    if run_files is not None:
        if exclude_file is not None or not run_files or any(
            not name or name == "." or ".." in Path(name).parts or Path(name).is_absolute() or str(Path(name)) != name
            for name in run_files
        ):
            raise ValueError("An explicit run transfer requires relative file names and no exclusion file.")
        policies = _review_exclusions(workspace_root_path, provision)
        # Keep the destination and SSH options. /./ marks where rsync starts preserving subdirectories.
        run_command[-2:-1] = [
            "--relative", *_FILE_ONLY,
            *(f"{stage_dir}/./{name}" for name in run_files),
        ]
    push_commands.append(
        {
            "scope": "run",
            "label": "run-bundle",
            "kind": "directory",
            "source": str(stage_dir),
            "destination": remote_run_root,
            "exclude_files": [item["path"] for item in run_exclusions],
            **({"exclude_evidence": run_exclusions} if run_exclusions else {}),
            "command": run_command,
        }
    )
    for scope in provision.get("scopes", []):
        for entry in scope.get("entries", []):
            push_commands.append(
                _build_scope_push_command(
                    workspace_root=workspace_root_path,
                    connection=connection,
                    remote_workspace_root=remote_workspace_root,
                    scope_name=str(scope["name"]),
                    entry=entry,
                    review_exclusions=run_files is not None,
                )
            )
    submit_command = _build_remote_command(connection, submission_command(manifest))
    return {
        "connection": _render_connection_report(connection),
        "remote_roots": roots,
        "prepare_commands": [_build_remote_command(connection, prepare)],
        **({"exclude_policies": policies} if policies else {}),
        "push_command": push_commands[0]["command"] if push_commands else [],
        "push_commands": push_commands,
        "submit_command": submit_command,
    }


def build_stage_plan(
    *,
    workspace_root: str | Path,
    run_root: str | Path,
    manifest: dict[str, Any],
    status: dict[str, Any],
    exclude_file: str | Path | None,
    run_files: tuple[str, ...] | None = None,
    profile_name: str | None = None,
    role: str | None = None,
    config_path: str | Path | None = None,
    require_new_stage: bool = False,
) -> dict[str, Any]:
    workspace_root_path = Path(workspace_root).resolve()
    provision = manifest.get("provision", {})
    remote_workspace_root = provision.get("remote_workspace_root") or manifest.get("hpc", {}).get("remote_workspace_root", "")
    _validate_workspace_package_transfers(
        workspace_root=workspace_root_path,
        remote_workspace_root=remote_workspace_root,
        provision=provision,
    )
    run_root_path = Path(run_root)
    stage_dir = run_root_path / "hpc" / "stage"
    commands = render_stage_commands(
        workspace_root=workspace_root_path, run_root=run_root_path, manifest=manifest,
        exclude_file=exclude_file, run_files=run_files,
        profile_name=profile_name, role=role, config_path=config_path,
    )
    if require_new_stage:
        stage_dir.parent.mkdir()
    staged_files = _stage_scope_payload(workspace_root=workspace_root_path, run_root=run_root_path, manifest=manifest, stage_dir=stage_dir)
    plan_path = run_root_path / "hpc" / "stage-plan.yaml"

    plan = {
        "run_id": manifest["run_id"],
        "stage_dir": str(stage_dir),
        "staged_files": staged_files,
        **commands,
        "local_files_written": [*staged_files, str(plan_path)],
    }
    write_yaml(plan_path, plan)
    next_status = dict(status) | {"state": "stage-prepared", "last_updated": _timestamp()}
    return {"report": plan, "status": next_status}


def build_pull_plan(
    *,
    workspace_root: str | Path,
    run_root: str | Path,
    manifest: dict[str, Any],
    status: dict[str, Any],
    exclude_file: str | Path | None,
    subpath: str | None = None,
    destination: str | Path | None = None,
    profile_name: str | None = None,
    role: str | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    run_root_path = Path(run_root).resolve()
    pull_root = run_root_path / "hpc" / "pulled"
    normalized_subpath = _normalize_pull_subpath(subpath)
    remote_source = _resolve_pull_remote_source(manifest=manifest, subpath=normalized_subpath)
    pull_dir = _resolve_pull_destination(
        run_root=run_root_path,
        pull_root=pull_root,
        subpath=normalized_subpath,
        destination=destination,
    )
    connection = resolve_hpc_connection(
        manifest=manifest,
        profile_name=profile_name,
        role=role,
        config_path=config_path,
        workspace_root=workspace_root,
    )
    exclusions = capture_exclusions([] if exclude_file is None else [exclude_file])
    pull_command = _build_pull_command(
        connection=connection,
        source=remote_source,
        destination=pull_dir,
        exclude_file=exclude_file,
        progress=True,
    )
    verify_exclusions(pull_command, exclusions)
    plan = {
        "run_id": manifest["run_id"],
        "connection": _render_connection_report(connection),
        "pull_scope": "artifacts",
        "subpath": normalized_subpath,
        "remote_source": remote_source,
        "destination": str(pull_dir),
        "publication_root": str(pull_root if pull_dir.is_relative_to(pull_root) else pull_dir),
        "progress": True,
        "pull_dir": str(pull_dir),
        "pull_command": pull_command,
        **({"exclude_evidence": exclusions} if exclusions else {}),
        "local_files_written": [],
    }
    plan["pull_identity"] = _pull_identity(plan)
    return {"report": plan, "status": dict(status)}


def recorded_job(manifest: dict, status: dict, *, for_action: bool = False) -> tuple[str, str]:
    execution = manifest.get("execution", {})
    sources = (status, manifest.get("slurm", {}), execution)

    def agreed(field):
        values = [entry[field] for entry in sources if field in entry and entry[field] != ""]
        if any(not isinstance(value, str) or value != values[0] for value in values):
            raise ValueError(f"Expected a single consistent SLURM {field}.")
        return values[0] if values else ""

    job, cluster = agreed("job_id"), agreed("cluster")
    if status.get("run_id", manifest["run_id"]) != manifest["run_id"]:
        raise ValueError("The manifest and status identify different runs.")
    if job or cluster or for_action:
        if execution.get("mode") != "slurm" or status.get("mode", "slurm") != "slurm":
            raise ValueError("Job controls require a SLURM run with matching local status.")
        if (job or cluster) and not valid_allocation(job, cluster):
            raise ValueError("Expected a single SLURM job ID and optional cluster for a SLURM run.")
        if job and any(item.get("dry_run", False) is not False for item in (execution, status)):
            raise ValueError("A dry run cannot identify a submitted SLURM job.")
        states = {"pull-prepared", "pulled", "pull-failed", "cancel-requested"}
        if job:
            states.add("submitted")
        else:
            states.update({"planned", "stage-prepared", "staged", "bootstrap-planned", "bootstrap-complete"})
        if status.get("state") not in states:
            raise ValueError("The recorded state does not establish a usable job or jobless SLURM plan.")
    return job, cluster


def build_cancel_plan(
    *, manifest: dict, status: dict, connection: ResolvedHpcConnection | None = None, workspace_root: Path | None = None,
) -> dict:
    job_id, cluster = recorded_job(manifest, status, for_action=True)
    cancel_command: list[str] = []
    hpc = manifest.get("hpc", {})
    if job_id and (connection or hpc.get("ssh_host") or hpc.get("connection") or build_manifest_hpc_connection_hint()):
        connection = connection or resolve_hpc_connection(manifest=manifest, workspace_root=workspace_root, for_stage=True)
        selection = f" -M {cluster}" if cluster else ""
        cancel_command = _build_remote_command(connection, f"scancel{selection} {job_id}")
    report = {
        "run_id": manifest["run_id"],
        "job_id": job_id,
        "cluster": cluster,
        "executed": False,
        "cancel_command": cancel_command,
    }
    next_status = dict(status) | {"state": "cancel-requested", "last_updated": _timestamp()}
    return {"report": report, "status": next_status}


def _stage_steps(plan: dict) -> list[dict]:
    """Snapshot every command before the first process starts."""
    if not isinstance(plan, dict):
        raise ValueError("Invalid stage plan. Replan with a fresh ID.")
    prepare = plan.get("prepare_commands", [])
    pushes = plan.get("push_commands", [])
    if not isinstance(prepare, list) or not isinstance(pushes, list) or not (prepare or pushes):
        raise ValueError("Missing or invalid stage commands. Replan with a fresh ID.")
    steps = []
    for entry in [{"command": argv} for argv in prepare] + pushes:
        argv = entry.get("command") if isinstance(entry, dict) else None
        if (
            not isinstance(argv, list) or not argv
            or not all(isinstance(arg, str) and "\0" not in arg for arg in argv)
            or not argv[0].strip()
            or any(entry.get(key) is not None and not isinstance(entry[key], str) for key in ("scope", "label"))
        ):
            raise ValueError("Invalid stage command. Replan with a fresh ID.")
        steps.append({
            "command": argv.copy(), "scope": entry.get("scope") or "",
            "label": entry.get("label") or "", "kind": entry.get("kind"),
        })
    return steps


def _stage_step_succeeded(record: Any, step: dict | None = None) -> bool:
    return (
        isinstance(record, dict) and type(record.get("returncode")) is int
        and record["returncode"] == 0 and record.get("ok", True) is True
        and record.get("executed", True) is True and record.get("error") in (None, "")
        and (step is None or (
            record.get("command") == step["command"]
            and all(key not in record or record[key] == step[key] for key in ("scope", "label"))
        ))
    )


def stage_failure_code(result: Any) -> int:
    code = result.get("returncode") if isinstance(result, dict) else None
    return code if type(code) is int and 1 <= code <= 255 else 1


def transfer_succeeded(stage: dict, result: Any) -> bool:
    if not _stage_step_succeeded(result) or result.get("ok") is not True:
        return False
    try:
        expected = _stage_steps(stage)
    except ValueError:
        return False
    actual = result.get("commands")
    if not isinstance(actual, list) or len(actual) != len(expected):
        return False
    return all(_stage_step_succeeded(record, step) for record, step in zip(actual, expected))


def stage_recovery(plan: dict) -> str:
    roots = plan.get("remote_roots") if isinstance(plan, dict) else None
    root = (roots.get("remote_run_root") if isinstance(roots, dict) else None) or "the remote run directory"
    return (
        f"Inspect {root}, local status and scheduler jobs. A remote directory may already exist even if SSH lost its reply. "
        "Do not remove, reuse or retry it. Inspect .rp-workspace-in-use in the remote workspace. "
        "Reconcile the run before choosing a fresh ID."
    )


def _shared_source(path: Path, *, strict: bool) -> Path:
    try:
        return path.resolve(strict=strict)
    except RuntimeError as exc:
        raise ValueError("Cannot resolve shared transfer source. Check for link loops.") from exc


def _shared_kind(entry: dict) -> str:
    kind = entry.get("kind")
    if not isinstance(kind, str) or kind not in _SOURCE_TYPES:
        raise ValueError("Declare each shared transfer kind as file or directory.")
    return kind


def _check_shared_push(entry: dict) -> None:
    kind = _shared_kind(entry)
    argv = entry["command"]
    if len(argv) < 3 or not Path(argv[-2]).is_absolute():
        raise ValueError("Missing canonical source for a shared transfer.")
    if kind == "file" and tuple(argv[-(len(_FILE_ONLY) + 2) : -2]) != _FILE_ONLY:
        raise ValueError("Shared file transfer lacks nonrecursive options. Replan with a fresh ID.")
    source = Path(argv[-2])
    if _shared_source(source, strict=True) != source:
        raise ValueError(f"Shared transfer source redirected: {source}")
    if not _SOURCE_TYPES[kind](source.lstat().st_mode):
        raise ValueError(f"Expected a shared {kind} at {source}. Review the source and replan.")


def _stage_exclusions(plan: dict, pushes: list[dict]) -> tuple[list[list[dict]], dict[Path, dict | None]]:
    """Bind reviewed paths, their current contents and the order in each push."""
    if "commands_sha256" in plan:
        keys = ("connection", "remote_roots", "prepare_commands", "exclude_policies",
                "push_command", "push_commands", "submit_command")
        commands = {key: plan[key] for key in keys if key in plan}
        digest = hashlib.sha256(json.dumps(commands, sort_keys=True).encode()).hexdigest()
        if digest != plan["commands_sha256"]:
            raise ValueError("The reviewed stage commands changed. Review the workspace and replan.")
    policies = {}
    by_name = {}
    for policy in plan.get("exclude_policies", []):
        path = Path(policy["path"])
        record = _policy_record(path, optional=policy["sha256"] == "")
        if (record["sha256"] if record is not None else "") != policy["sha256"]:
            raise ValueError(f"Transfer exclusion file changed: {path}")
        name = str(Path(*path.parts[-4:]))
        if name in by_name:
            raise ValueError("Duplicate reviewed stage exclusion file. Review the workspace and replan.")
        by_name[name] = record
        policies[path] = record
    managed = bool(policies) or bool(pushes and "--relative" in pushes[0]["command"])
    if managed:
        active_names = {name for push in pushes for name in exclusion_values(push.get("exclude_files"))}
        if active_names != {name for name, record in by_name.items() if record is not None}:
            raise ValueError("Reviewed exclusion files differ from their transfer selections. Review the workspace and replan.")
    evidence = []
    for push in pushes:
        names = exclusion_values(push.get("exclude_files"))
        if managed:
            if any(name not in by_name or by_name[name] is None for name in names):
                raise ValueError("Missing reviewed transfer exclusion files. Review the workspace and replan.")
            records = [by_name[name] for name in names]
        else:
            records = push.get("exclude_evidence", [])
            declared = [exclusion_path(name) for name in dict.fromkeys(names)]
            if len(declared) != len(records) or any(
                Path(record["path"]).parts[-len(name.parts):] != name.parts
                for name, record in zip(declared, records)
            ):
                raise ValueError("Stage transfer exclusion files differ from planning. Review the workspace and replan.")
        evidence.append(verify_exclusions(push["command"], records))
    return evidence, policies


def execute_stage_plan(plan: dict[str, Any]) -> dict[str, Any]:
    executed = []

    def failure(message: str, code: int = 1) -> dict:
        return {"ok": False, "returncode": code, "error": message, "recovery": stage_recovery(plan), "commands": executed}

    try:
        steps = _stage_steps(plan)
        pushes = plan.get("push_commands", [])
        exclusions, policies = _stage_exclusions(plan, pushes)
        run_step = None
        if "remote_roots" in plan:
            roots = plan["remote_roots"]
            if "runtime_directories" not in roots:
                return failure("The stage plan lacks reviewed runtime directories. Replan with a fresh ID.")
            _check_destinations(roots, pushes[1:])
            if (
                len(plan.get("prepare_commands", [])) != 1 or not pushes or pushes[0].get("scope") != "run"
                or pushes[0].get("destination") != roots["remote_run_root"]
            ):
                return failure("Incomplete remote run preparation. Replan with a fresh ID.")
            if steps[0]["command"][-1] != _prepare_run_command(roots, pushes[1:]):
                return failure("The remote reservation changed. Review a fresh plan.")
            target = plan["connection"]["target"]
            if len(steps[0]["command"]) < 3 or steps[0]["command"][-2] != target:
                return failure("The stage target changed. Review a fresh plan.")
            workspace = roots.get("provision_workspace_root") or roots.get("remote_workspace_root", "")
            for push in pushes:
                destination = PurePosixPath(workspace) / push["destination"]
                suffix = "/" if push["kind"] == "directory" else ""
                if push["command"][-1] != f"{target}:{destination}{suffix}":
                    return failure("The transfer destination changed. Review a fresh plan.")
            run_step = len(plan["prepare_commands"])
            for entry in steps[run_step + 1:]:
                _check_shared_push(entry)
        elif pushes and pushes[0].get("scope") == "run":
            return failure("The stage plan predates exclusive run directories. Replan with a fresh ID.")
        # Only the first push after preparation is the run. Shared scopes have user-defined names.
        push_start = len(plan.get("prepare_commands", []))
        for index, entry in enumerate(steps):
            if index == run_step and "files_sha256" in plan:
                verify_stage_files(plan)
            if run_step is not None and index > run_step:
                for path, record in policies.items():
                    if _policy_record(path, optional=record is None) != record:
                        return failure(f"Transfer exclusion file changed: {path}")
                _check_shared_push(entry)
            if index >= push_start:
                verify_exclusions(entry["command"], exclusions[index - push_start])
            result = _run_command(entry["command"].copy(), scope=entry["scope"], label=entry["label"], stage=True)
            if isinstance(result, dict) and type(result.get("returncode")) is not int:
                result = result | {"returncode": None}
            executed.append(result)
            if not _stage_step_succeeded(result, entry):
                return failure("Remote preparation or transfer failed.", stage_failure_code(result))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        return failure(str(exc))
    return {"ok": True, "returncode": 0, "commands": executed}


def _pull_identity(plan: dict) -> str:
    review = {key: plan[key] for key in (
        "run_id", "connection", "pull_scope", "subpath", "remote_source",
        "destination", "pull_dir", "pull_command", "publication_root",
    )}
    if "exclude_evidence" in plan:
        review["exclude_evidence"] = plan["exclude_evidence"]
    return hashlib.sha256(json.dumps(review, sort_keys=True).encode()).hexdigest()


def _check_pulled_files(path: Path) -> None:
    _directory(path)

    def fail(exc: OSError) -> None:
        raise exc

    has_content = False
    for root, directories, files in os.walk(path, onerror=fail):
        for name in directories:
            _directory(Path(root) / name)
        for name in files:
            item = Path(root) / name
            info = item.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(f"Unexpected linked or special entry in the transfer: {item.relative_to(path)}.")
            has_content |= info.st_size > 0
    if not has_content:
        raise ValueError("The transfer returned no nonempty regular files. Check the remote source and exclusions.")


def _probe_pull_publication(scratch: Path) -> None:
    """Verify both successful and exclusive directory rename on this filesystem."""
    source, target = scratch / "probe", scratch / "occupied"
    parent = _directory(scratch)
    try:
        source.mkdir()
        original = _directory(source)
        _publish_pull(source, target, parent)
        if _directory(target) != original:
            raise ValueError("The probe directory changed.")
        source.mkdir()
        other = _directory(source)
        try:
            _publish_pull(source, target, parent)
        except FileExistsError:
            if _directory(source) == other and _directory(target) == original:
                return
        raise ValueError("The filesystem did not preserve both probe directories.")
    except (ValueError, OSError) as exc:
        raise ValueError(
            "Cannot verify native no-replace publication here. No transfer started. "
            f"Choose a writable local --destination on a supported Linux or macOS filesystem. {exc}"
        ) from exc


def _pull_marker(path: Path) -> Path:
    return path.with_name(f".{path.name}.rp-pull")


def _check_pull_location(root: Path) -> None:
    if os.path.lexists(root) or os.path.lexists(_pull_marker(root)):
        raise ValueError(f"Pull destination already exists or is reserved: {root}. Choose a fresh --destination.")
    if root.parent.resolve() != root.parent:
        raise ValueError("Pull destination parent is redirected. Choose a real directory.")
    for parent in root.parents:
        if parent.name and any(
            os.path.lexists(parent.with_name(f".{parent.name}.{suffix}")) for suffix in ("claim", "rp-pull")
        ):
            raise ValueError("Choose a fresh --destination outside existing or active pulls and run claims.")


def _pull_paths(plan: dict) -> tuple[Path, Path, list[str]]:
    destination = Path(plan["destination"])
    root = Path(plan["publication_root"])
    command = plan["pull_command"]
    source = plan["remote_source"]
    endpoint = f"{plan['connection']['target']}:{source.rstrip('/')}/"
    if (
        plan.get("pull_identity") != _pull_identity(plan)
        or not destination.is_absolute() or not destination.name or ".." in destination.parts
        or not root.name or not destination.is_relative_to(root)
        or str(destination) != plan["pull_dir"]
        or not isinstance(command, list) or command[:2] != ["rsync", "-az"]
        or command[-2:] != [endpoint, f"{destination}/"]
    ):
        raise ValueError("The pull plan changed. Generate a fresh plan before executing.")
    # Historical manifests can name a directory relative to the SSH login directory.
    if source == "~" or source.startswith("~/"):
        raise ValueError(
            "Legacy ~/ sources need a verified absolute remote path. Keep the original manifest intact "
            "and use a site-approved transfer for this run. Configure an absolute run root for future runs."
        )
    if source.startswith("-") or source == ".":
        raise ValueError("Choose a literal remote run directory for the pull.")
    _absolute_destination(source if source.startswith("/") else "/" + source, "pull source")
    return root, destination, command.copy()


def _check_pull_tree(tree: Path, incoming: Path, target: tuple[int, int]) -> None:
    # A focused pull must publish just the selected subtree and its real parents.
    child = incoming
    while child != tree:
        parent = child.parent
        _directory(parent)
        if list(parent.iterdir()) != [child]:
            raise ValueError("Unexpected content outside the selected transfer.")
        child = parent
    if _directory(incoming) != target:
        raise ValueError("The temporary pull directory changed before publication.")
    _check_pulled_files(incoming)


# A lost reply or an I/O error can follow a committed rename on network storage.
_PULL_REFUSALS = frozenset({
    errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL, errno.EXDEV,
    errno.EEXIST, errno.ENOTEMPTY, errno.EISDIR, errno.ENOTDIR,
    errno.EROFS, errno.EPERM, errno.EACCES, errno.ENOSPC, errno.EDQUOT, errno.ENAMETOOLONG,
})


def _commit_pull(
    tree: Path, root: Path, parent: tuple[int, int], check_claim: Callable[[], None], evidence: dict,
) -> None:
    """Keep a sibling marker for published trees and uncertain outcomes."""
    marker = _pull_marker(root)
    original = _directory(tree)
    marker.mkdir(mode=0o700)
    evidence["reservation"] = str(marker)
    written = evidence["local_files_written"]
    written.append(str(marker))
    # Pin the identity until cleanup, even if the name is removed and reused.
    fd = os.open(marker, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            _publish_pull(tree, root, parent)
        except (OSError, PullBackendUnavailable) as exc:
            if isinstance(exc, PullBackendUnavailable) or (
                exc.errno in _PULL_REFUSALS and local_pull_storage(fd)
            ):
                check_claim()
                if (
                    _directory(root.parent) == parent and _directory(tree) == original
                    and os.path.samestat(marker.lstat(), os.fstat(fd))
                ):
                    # rmdir also refuses a marker to which another writer added evidence.
                    marker.rmdir()
                    written.remove(str(marker))
                    del evidence["reservation"]
            raise
        written.append(str(root))
    finally:
        os.close(fd)


def execute_pull_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Publish a fresh directory after one transfer in a cooperative workspace."""
    executed = []
    written: list[str] = []
    evidence: dict[str, Any] = {"commands": executed, "local_files_written": written}

    def failure(message: str, code: int = 1) -> dict:
        if "reservation" in evidence:
            message += " Publication or ownership is uncertain. Preserve the reservation and inspect both paths."
        return {"ok": False, "returncode": code, "error": message, **evidence}

    try:
        root, destination, command = _pull_paths(plan)
        exclusions = verify_exclusions(command, plan.get("exclude_evidence", []))
        _check_pull_location(root)
        parent = root.parent
        parent.mkdir(parents=True, exist_ok=True)
        identity = _directory(parent)
        with _run_claim(root) as check_claim:
            _check_pull_location(root)
            with tempfile.TemporaryDirectory(prefix=".rp-pull-", dir=parent) as scratch:
                _probe_pull_publication(Path(scratch))
                tree = Path(scratch) / "contents"
                incoming = tree / destination.relative_to(root)
                incoming.mkdir(mode=0o700, parents=True)
                target = _directory(incoming)
                if incoming.resolve(strict=True) != incoming or _directory(parent) != identity:
                    return failure("The pull destination changed before transfer.")
                issued = [*command[:-1], f"{incoming}/"]
                verify_exclusions(issued, exclusions)
                result = _run_command(issued, scope=plan["pull_scope"], label="pull", verify_args=True)
                executed.append(result)
                code = result["returncode"]
                if result["command"] != issued or type(code) is not int or not 0 <= code <= 255:
                    return failure("Could not verify the rsync result. Check the transfer output before retrying.")
                if code != 0:
                    return failure("Pull transfer failed. Inspect the rsync output and remote source before retrying.", code)
                _check_pull_location(root)
                check_claim()
                _check_pull_tree(tree, incoming, target)
                _commit_pull(tree, root, identity, check_claim, evidence)
    except FileExistsError:
        return failure("Pull destination or its claim already exists. Check for an active or interrupted pull.")
    except PullBackendUnavailable as exc:
        return failure(f"{exc} Check the destination filesystem before retrying with a fresh path.")
    except KeyboardInterrupt:
        return failure("Pull interrupted. Check the destination before retrying.", 130)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
        return failure(f"Could not complete pull. Check the destination before retrying. {exc}")
    return {
        "ok": True, "returncode": 0, "published": str(destination), "remote_completeness": "unverified",
        **evidence,
    }


def build_submit_plan(
    *,
    manifest: dict[str, Any],
    status: dict[str, Any],
    profile_name: str | None = None,
    role: str | None = None,
    config_path: str | Path | None = None,
    workspace_root: str | Path | None = None,
) -> dict[str, Any]:
    _ = status
    submit_command = list(manifest.get("hpc", {}).get("submit_command", []))
    if not submit_command:
        submit_command = _build_remote_command(
            resolve_hpc_connection(
                for_stage=True,
                manifest=manifest,
                profile_name=profile_name,
                role=role,
                config_path=config_path,
                workspace_root=workspace_root,
            ),
            submission_command(manifest),
        )
    return {
        "run_id": manifest["run_id"],
        "submit_command": submit_command,
    }


def verification_paths(paths: list[str | PurePosixPath] | tuple[str | PurePosixPath, ...]) -> list[str]:
    """Check literal probe requests and retain the first occurrence of each path."""
    if not isinstance(paths, (list, tuple)) or not paths:
        raise ValueError("Remote verification requires a nonempty list of paths.")
    unique: dict[str, None] = {}
    for index, path in enumerate(paths, start=1):
        if isinstance(path, PurePosixPath):
            path = str(path)
        if (
            not isinstance(path, str) or not path or path != path.strip() or not path.isprintable()
            or any(part in {".", ".."} for part in path.split("/"))
        ):
            raise ValueError(
                f"Invalid remote verification path {index}. Provide literal paths without outer whitespace, "
                "control characters or '.' and '..' components."
            )
        unique[path] = None
    return list(unique)


def _verification_code(value: object) -> int:
    if type(value) is not int or not -255 <= value <= 255:
        raise ValueError(_INVALID_VERIFICATION)
    return value


def verified_path_status(paths: list[str], report: dict[str, Any]) -> dict[str, bool]:
    """Require exactly one boolean result per requested path after a successful probe."""
    if not isinstance(report, dict):
        raise ValueError(_INVALID_VERIFICATION)
    if _verification_code(report.get("returncode")) != 0:
        return {}
    rows = report.get("paths")
    expected = set(paths)
    if (
        not expected or not isinstance(rows, list) or len(rows) != len(expected)
        or not isinstance(report.get("connection", {}), dict)
    ):
        raise ValueError(_INVALID_VERIFICATION)
    statuses = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("exists")) is not bool:
            raise ValueError(_INVALID_VERIFICATION)
        path = row.get("path")
        if not isinstance(path, str) or path not in expected or path in statuses:
            raise ValueError(_INVALID_VERIFICATION)
        statuses[path] = row["exists"]
    if "ok" in report and report["ok"] is not all(statuses.values()):
        raise ValueError(_INVALID_VERIFICATION)
    return statuses


def _matches_probe(args: object, command: list[str]) -> bool:
    return (
        isinstance(args, (list, tuple)) and len(args) == len(command)
        and all(type(arg) is str and arg == expected for arg, expected in zip(args, command))
    )


def verify_remote_paths(
    *,
    paths: list[str | PurePosixPath],
    profile_name: str | None = None,
    role: str | None = None,
    config_path: str | Path | None = None,
    workspace_root: str | Path | None = None,
    runner: Runner | None = None,
) -> dict[str, Any]:
    requested = verification_paths(paths)
    connection = resolve_hpc_connection(
        manifest=_verification_connection_manifest(
            profile_name=profile_name,
            role=role,
            config_path=config_path,
        ),
        profile_name=profile_name,
        role=role,
        config_path=config_path,
        workspace_root=workspace_root,
    )
    command = _build_remote_path_verify_command(connection, requested)
    issued = command.copy()
    run = subprocess.run if runner is None else runner
    try:
        completed = run(issued, check=False, text=True, capture_output=True)
        code = _verification_code(completed.returncode)
        if code == 0 and (not _matches_probe(issued, command) or not _matches_probe(completed.args, command)):
            raise ValueError("Remote verification did not confirm the issued SSH command. Check the runner arguments.")
        stdout, stderr = completed.stdout, completed.stderr
    except OSError as exc:
        raise ValueError(f"Remote verification failed. Check SSH or try a smaller batch. {exc}") from exc
    except (AttributeError, TypeError, UnicodeError) as exc:
        raise ValueError(_INVALID_VERIFICATION) from exc
    if code != 0:
        stdout = stdout if isinstance(stdout, str) else ""
        stderr = stderr if isinstance(stderr, str) else ""
    elif not isinstance(stdout, str) or not isinstance(stderr, str):
        raise ValueError(_INVALID_VERIFICATION)
    report = {
        "connection": _render_connection_report(connection),
        "command": command,
        "paths": _parse_remote_path_status_output(stdout) if code == 0 else [],
        "returncode": code,
        "stdout": stdout,
        "stderr": stderr,
    }
    statuses = verified_path_status(requested, report)
    if code == 0:
        report["paths"] = [{"path": path, "exists": statuses[path]} for path in requested]
    report["ok"] = code == 0 and all(statuses.values())
    return report


def execute_submit_plan(plan: dict[str, Any]) -> dict[str, Any]:
    return checked_submission(
        plan, lambda issued: _run_command(issued["submit_command"], capture_output=True), raw=True,
    )


def _timestamp() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _validate_workspace_package_transfers(
    *, workspace_root: Path, remote_workspace_root: str, provision: dict[str, Any]
) -> None:
    if provision.get("kind") != "workspace-sync-plan":
        return
    entries = [
        entry
        for scope in provision.get("scopes", [])
        for entry in scope.get("entries", [])
    ]
    core_sources = {workspace_root / "packages/research-core", workspace_root / "packages/research-hpc"}
    if not any((workspace_root / entry["source"]) in core_sources for entry in entries):
        return

    utils_path = "packages/research-utils"
    utils_source = workspace_root / utils_path
    source_root = utils_source / "src"
    package_dir = source_root / "research_platform/utils"
    project_file = utils_source / "pyproject.toml"
    package_marker = package_dir / "__init__.py"
    # Check parent paths first so the check stops at a redirected directory.
    source_paths = (
        utils_source.parent, utils_source, source_root, package_dir.parent, package_dir, project_file, package_marker
    )
    if any(path.is_symlink() for path in source_paths) or not (project_file.is_file() and package_marker.is_file()):
        raise ValueError(
            f"Cannot stage the run without a complete local {utils_path} directory. "
            "Restore a complete workspace checkout and regenerate the plan with a new run ID."
        )
    utils_destination = _resolve_remote_destination_path(
        remote_workspace_root=remote_workspace_root, destination=utils_path
    )
    if not any(
        entry.get("kind") == "directory"
        and (workspace_root / entry["source"]) == utils_source
        and _resolve_remote_destination_path(
            remote_workspace_root=remote_workspace_root, destination=entry["destination"]
        ) == utils_destination
        for entry in entries
    ):
        raise ValueError(
            f"The workspace sync plan needs a {utils_path} directory transfer to the matching remote path. "
            "Regenerate the plan with a new run ID."
        )


def _checked_batch_bytes(path: Path, digest: str) -> bytes:
    entry = path.lstat()
    if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
        raise ValueError("The filtered batch must be a regular file without links.")
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_NONBLOCK"):
        raise ValueError("Staging a filtered batch requires POSIX no-follow and nonblocking file access.")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        if not os.path.samestat(entry, os.fstat(fd)):
            raise ValueError("The filtered batch changed while opening.")
        data = handle.read()
    current = path.lstat()
    if not os.path.samestat(entry, current) or current.st_nlink != 1 or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("The filtered batch changed. Review the input and plan with a new run ID.")
    return data


def _stage_filtered_batch(
    workspace_root: Path, run_root: Path, stage_dir: Path, manifest: dict[str, Any]
) -> Path | None:
    """Bind one remote command argument to its reviewed run-local file."""
    batch = manifest.get("batch")
    if not isinstance(batch, dict):
        batch = {}
    command = manifest.get("execution", {}).get("command", [])
    arguments = [
        arg.removeprefix("batch_manifest=") for arg in (command or ())
        if isinstance(arg, str) and arg.startswith("batch_manifest=")
    ]
    remote_inputs = PurePosixPath(_require_remote_run_root(manifest)) / "inputs"
    inputs = run_root.absolute() / "inputs"
    local_inputs = inputs.relative_to(workspace_root) if inputs.is_relative_to(workspace_root) else inputs
    # An argument alone can request a remote input. Keep generic local command-only staging intact.
    reserved = {remote_inputs}
    if batch:
        reserved.add(PurePosixPath(local_inputs))
    if not any(
        isinstance(value, str) and value.endswith("-filtered.tsv") and PurePosixPath(value).parent in reserved
        for value in (*arguments, batch.get("path"), batch.get("local_path"))
    ):
        return None
    name = batch.get("name")
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or "\0" in name:
        raise ValueError("Invalid filtered batch name.")
    filename = f"{name}-filtered.tsv"
    source = inputs / filename
    remote = str(remote_inputs / filename)
    digest = batch.get("source_sha256")
    if (
        not isinstance(batch.get("source_path"), str) or not batch["source_path"]
        or not isinstance(batch.get("filters"), dict) or not batch["filters"]
        or batch.get("local_path") != str(local_inputs / filename)
        or batch.get("path") != remote
        or not isinstance(command, list)
        or arguments != [remote]
        or not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
    ):
        raise ValueError("Inconsistent filtered batch paths, command or digest. Plan with a new run ID.")

    target = stage_dir / "inputs" / filename
    try:
        for directory in (run_root, source.parent, stage_dir.parent, stage_dir, target.parent):
            if directory.is_symlink():
                raise ValueError("The filtered batch and staging directories must not be links.")
        data = _checked_batch_bytes(source, digest)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass  # Reuse a previous stage only after verifying its contents.
        else:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
    except OSError as exc:
        raise ValueError(f"Unable to stage the filtered batch. Review the run inputs. {exc}") from exc
    return target


def _stage_scope_payload(
    *,
    workspace_root: Path,
    run_root: Path,
    manifest: dict[str, Any],
    stage_dir: Path,
) -> list[str]:
    batch_target = _stage_filtered_batch(workspace_root, run_root, stage_dir, manifest)
    staged_files = [str(batch_target)] if batch_target else []
    stage_dir.mkdir(parents=True, exist_ok=True)
    run_root_resolved = run_root.resolve()
    copies = [run_root / "run-manifest.yaml"]
    execute_script = run_root / "execute.sh"
    if execute_script.exists():
        copies.append(execute_script)
    script_path = manifest.get("slurm", {}).get("script_path")
    if script_path:
        copies.append((workspace_root / script_path).resolve())
    for command_part in manifest.get("execution", {}).get("command", []):
        if batch_target and str(command_part).startswith("batch_manifest="):
            continue
        for candidate_text in _command_part_path_candidates(str(command_part)):
            candidate = Path(candidate_text)
            if batch_target and candidate.is_absolute() and not candidate.is_relative_to(run_root_resolved):
                continue
            if not candidate.is_absolute():
                candidate = (workspace_root / candidate).resolve()
            if candidate.exists() and candidate.is_file():
                try:
                    candidate.relative_to(run_root_resolved)
                except ValueError:
                    continue
                copies.append(candidate)
    seen: set[Path] = set()
    for source_path in copies:
        if source_path in seen or not source_path.exists():
            continue
        seen.add(source_path)
        try:
            relative_path = source_path.resolve().relative_to(run_root_resolved)
        except ValueError:
            relative_path = Path(source_path.name)
        target_path = stage_dir / relative_path
        if target_path == batch_target:
            continue
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target_path)
        staged_files.append(str(target_path))
    if batch_target:
        try:
            _checked_batch_bytes(batch_target, manifest["batch"]["source_sha256"])
        except OSError as exc:
            raise ValueError(f"Cannot verify the staged batch. {exc}") from exc
    return staged_files


def _command_part_path_candidates(command_part: str) -> list[str]:
    candidates = [command_part]
    if "=" in command_part:
        _, value = command_part.split("=", 1)
        if value:
            candidates.append(value)
    return candidates


def _review_exclusions(workspace: Path, provision: dict) -> list[dict]:
    entries = [entry for scope in provision.get("scopes", []) for entry in scope["entries"]]
    if any(not isinstance(entry.get("exclude_candidates"), list) for entry in entries):
        raise ValueError("The plan lacks per-transfer exclusion rules. Review the workspace and replan.")
    policies = {}
    active_names = {name for entry in entries for name in exclusion_values(entry.get("exclude_files"))}
    for name in sorted({name for entry in entries for name in entry["exclude_candidates"]}):
        path = workspace / exclusion_path(name)
        if path.parent != workspace / "ops/sync/rsync" or str(path.relative_to(workspace)) != name:
            raise ValueError(f"Expected a workspace exclusion file: {name}")
        record = _policy_record(path, optional=name not in active_names)
        policies[name] = {"path": str(path), "sha256": record["sha256"] if record is not None else ""}
    for entry in entries:
        active = [name for name in entry["exclude_candidates"] if policies[name]["sha256"]]
        if entry.get("exclude_files") != active:
            raise ValueError(f"Transfer exclusion files changed for {entry['label']}. Review the workspace and replan.")
    return list(policies.values())


def _policy_record(path: Path, *, optional: bool) -> dict | None:
    if (
        not path.is_absolute() or ".." in path.parts or path.parent.parts[-3:] != ("ops", "sync", "rsync")
        or not re.fullmatch(r"exclude(?:\.[A-Za-z0-9_-]+)*\.txt", path.name)
    ):
        raise ValueError(f"Expected a workspace exclusion file under ops/sync/rsync: {path}")
    return read_exclusion(path, optional=optional)


def _build_scope_push_command(
    *,
    workspace_root: Path,
    connection: ResolvedHpcConnection,
    remote_workspace_root: str,
    scope_name: str,
    entry: dict[str, Any],
    review_exclusions: bool,
) -> dict[str, Any]:
    kind = _shared_kind(entry)
    source_path = _shared_source(workspace_root / entry["source"], strict=False)
    destination_path = _resolve_remote_destination_path(
        remote_workspace_root=remote_workspace_root,
        destination=entry["destination"],
    )
    names = exclusion_values(entry.get("exclude_files"))
    filters = [workspace_root / exclusion_path(path) for path in names]
    exclusions = capture_exclusions(filters)
    command = _build_push_command(
        connection=connection,
        source=source_path,
        destination=destination_path,
        exclude_files=filters,
        source_is_directory=kind == "directory",
    )
    if kind == "file":
        command[-2:-2] = _FILE_ONLY
    verify_exclusions(command, exclusions)
    if review_exclusions and command_exclusions(command) != [str(path) for path in filters]:
        raise ValueError(f"Rendered transfer exclusion files differ for {entry['label']}. Review the workspace and replan.")
    return {
        "scope": scope_name,
        "label": entry["label"],
        "kind": kind,
        "source": entry["source"],
        "destination": entry["destination"],
        "exclude_files": names,
        **({"exclude_evidence": exclusions} if exclusions and not review_exclusions else {}),
        "command": command,
    }


def _build_remote_command(connection: ResolvedHpcConnection, remote_command: str) -> list[str]:
    if connection.profile is not None:
        return build_ssh_command(connection.profile, mode=connection.mode, remote_command=remote_command, allocate_tty=False)
    return ["ssh", connection.ssh_target, remote_command]


def _build_push_command(
    *,
    connection: ResolvedHpcConnection,
    source: str | Path,
    destination: str,
    exclude_file: str | Path | None = None,
    exclude_files: list[str | Path] | None = None,
    source_is_directory: bool = True,
) -> list[str]:
    if connection.profile is not None:
        return build_profile_rsync_push_command(
            source=source,
            profile=connection.profile,
            destination=destination,
            mode=connection.mode,
            exclude_file=exclude_file,
            exclude_files=exclude_files,
            source_is_directory=source_is_directory,
        )
    return build_host_rsync_push_command(
        source=source,
        ssh_host=connection.ssh_target,
        destination=destination,
        exclude_file=exclude_file,
        exclude_files=exclude_files,
        source_is_directory=source_is_directory,
    )


def _build_pull_command(
    *,
    connection: ResolvedHpcConnection,
    source: str,
    destination: str | Path,
    exclude_file: str | Path | None = None,
    exclude_files: list[str | Path] | None = None,
    progress: bool = False,
    source_is_directory: bool = True,
) -> list[str]:
    if connection.profile is not None:
        return build_profile_rsync_pull_command(
            profile=connection.profile,
            source=source,
            destination=destination,
            mode=connection.mode,
            exclude_file=exclude_file,
            exclude_files=exclude_files,
            progress=progress,
            source_is_directory=source_is_directory,
        )
    return build_host_rsync_pull_command(
        ssh_host=connection.ssh_target,
        source=source,
        destination=destination,
        exclude_file=exclude_file,
        exclude_files=exclude_files,
        progress=progress,
        source_is_directory=source_is_directory,
    )


def _normalize_pull_subpath(subpath: str | None) -> str:
    if subpath is None:
        return ""
    normalized = str(subpath).strip()
    if not normalized:
        raise ValueError("Pull subpath must be a non-empty relative directory under the remote run root.")
    if "\\" in normalized:
        raise ValueError("Pull subpath must use forward slashes and stay relative to the remote run root.")
    candidate = PurePosixPath(normalized)
    if candidate.is_absolute():
        raise ValueError("Pull subpath must be relative to the remote run root.")
    parts = candidate.parts
    if not parts or str(candidate) in {".", ""}:
        raise ValueError("Pull subpath must be a non-empty relative directory under the remote run root.")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("Pull subpath must stay within the remote run root and must not contain traversal segments.")
    rendered = str(candidate)
    if rendered != normalized:
        raise ValueError("Pull subpath must be normalized without redundant separators or dot segments.")
    return rendered


def _resolve_pull_remote_source(*, manifest: dict[str, Any], subpath: str) -> str:
    remote_run_root = PurePosixPath(_require_remote_run_root(manifest))
    if not subpath:
        return str(remote_run_root)
    return str(remote_run_root / PurePosixPath(subpath))


def _resolve_pull_destination(
    *,
    run_root: Path,
    pull_root: Path,
    subpath: str,
    destination: str | Path | None,
) -> Path:
    if destination is None:
        if not subpath:
            return pull_root
        return pull_root / Path(*PurePosixPath(subpath).parts)
    requested = Path(destination).expanduser().absolute()
    if not requested.name or requested.name == "..":
        raise ValueError("Choose a fresh pull destination below an existing directory.")
    candidate = requested.parent.resolve() / requested.name
    if candidate.is_relative_to(run_root) and not candidate.is_relative_to(pull_root):
        raise ValueError("Use hpc/pulled or a destination outside this run directory.")
    return candidate


def _render_connection_report(connection: ResolvedHpcConnection) -> dict[str, str]:
    report = {
        "kind": connection.kind,
        "target": connection.ssh_target,
        "mode": connection.mode,
    }
    if connection.profile_name:
        report["profile"] = connection.profile_name
    if connection.role:
        report["role"] = connection.role
    if connection.config_path is not None:
        report["config"] = str(connection.config_path)
    return report


def _verification_connection_manifest(
    *,
    profile_name: str | None,
    role: str | None,
    config_path: str | Path | None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {"hpc": {}}
    connection_hint = build_manifest_hpc_connection_hint(
        profile_name=profile_name,
        role=role,
        config_path=config_path,
    )
    if connection_hint is not None:
        manifest["hpc"]["connection"] = connection_hint
    return manifest


def _build_remote_path_verify_command(connection: ResolvedHpcConnection, paths: list[str]) -> list[str]:
    script = (
        f"set -eu\nfor file in {shlex.join(paths)}; do\n"
        '  if [ -e "$file" ]; then result=present; else result=missing; fi\n'
        """  printf '%s\\t%s\\n' "$result" "$file"\ndone"""
    )
    return _build_remote_command(connection, script)


def _parse_remote_path_status_output(stdout: str) -> list[dict[str, Any]]:
    rows = []
    for line in stdout.split("\n"):
        if "\t" not in line and not re.match(r"\s*(present|missing)\b", line, re.IGNORECASE):
            continue  # Separate login banners can precede the probe.
        status, separator, path = line.partition("\t")
        if not separator or status not in {"present", "missing"}:
            raise ValueError(_INVALID_VERIFICATION)
        rows.append({"path": path, "exists": status == "present"})
    return rows


def _prepare_run_command(roots: dict, entries: list[dict]) -> str:
    remote_run_root = roots["remote_run_root"]
    remote_workspace_root = roots.get("provision_workspace_root") or roots.get("remote_workspace_root", "")
    required = [path for path in roots["runtime_directories"].values() if path != "."]
    for entry in entries:
        destination = PurePosixPath(remote_workspace_root) / entry["destination"]
        required.append(str(destination if _shared_kind(entry) == "directory" else destination.parent))
    # A plain mkdir claims the final name. Losing contenders must stop before any transfer.
    run = PurePosixPath(remote_run_root)
    command = f"mkdir -p {shlex.quote(str(run.parent))} && mkdir {shlex.quote(remote_run_root)}"
    if remote_workspace_root:
        marker = shlex.quote(str(reservation(remote_workspace_root)))
        # This precheck avoids consuming a run name on a workspace already in use.
        # The exclusive mkdir still arbitrates concurrent arrivals.
        owner = run_owner(remote_workspace_root, remote_run_root)
        command = f"test ! -e {marker} && test ! -L {marker} && {command} && {acquire(owner)}"
    remaining = dict.fromkeys(path for path in required if PurePosixPath(path) != run)
    if remaining:
        command += " && mkdir -p " + shlex.join(remaining)
    return command


def _runtime_remote_directories(manifest: dict) -> dict[str, str]:
    """Preserve path spelling for authorization, including the parents of SLURM log files."""
    execution = manifest.get("execution", {})
    slurm = manifest.get("slurm", {})
    if not isinstance(execution, dict) or not isinstance(slurm, dict) or not isinstance(slurm.get("jobspec", {}), dict):
        raise ValueError("Expected mappings for execution, slurm and slurm.jobspec.")
    directories = {}
    for section, values, keys in (
        ("execution", execution, ("log_dir", "work_dir", "output_dir")),
        ("slurm.jobspec", slurm.get("jobspec", {}), ("log_out", "log_err")),
    ):
        for key in keys:
            if key not in values:
                continue
            field = f"{section}.{key}"
            value = values[key]
            if (
                not isinstance(value, str) or not value or value != value.strip()
                or not value.isprintable() or value.startswith("-")
            ):
                raise ValueError(f"Set {field} to a nonempty path inside the remote run directory.")
            if section == "slurm.jobspec":
                parent, separator, filename = value.rpartition("/")
                if filename in {"", ".", ".."}:
                    raise ValueError(f"Set {field} to a log file inside the remote run directory.")
                value = parent or ("/" if separator else ".")
            directories[field] = value
    return directories


def _resolve_remote_destination_path(*, remote_workspace_root: str, destination: str) -> str:
    if remote_workspace_root:
        return str(PurePosixPath(remote_workspace_root) / destination)
    return destination


def _require_remote_run_root(manifest: dict[str, Any]) -> str:
    remote_run_root = str(manifest.get("hpc", {}).get("remote_run_root", "")).strip()
    if remote_run_root:
        return remote_run_root
    raise ValueError("Remote run root is not configured for this run manifest.")


def _run_command(
    command: list[str],
    *,
    scope: str | None = None,
    label: str | None = None,
    capture_output: bool = False,
    stage: bool = False,
    verify_args: bool = False,
) -> dict[str, Any]:
    if not command:
        return {
            "scope": scope or "",
            "label": label or "",
            "command": [],
            "returncode": 1,
            "stdout": "",
            "stderr": "Missing command.",
        }
    check_args = stage or capture_output or verify_args
    issued = command.copy() if check_args else command
    completed = subprocess.run(issued, check=False, text=True, capture_output=capture_output)
    if check_args:
        actual = getattr(completed, "args", None)
        if issued != command or not isinstance(actual, list) or actual != command:
            command = []
    return {
        "scope": scope or "",
        "label": label or "",
        "command": command,
        "returncode": getattr(completed, "returncode", None),
        "stdout": getattr(completed, "stdout", None) if capture_output else "",
        "stderr": getattr(completed, "stderr", None) if capture_output else "",
    }
