"""Separate SLURM staging and local transfer evidence in a cooperative workspace."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

from research_platform.utils.fileio import write_text_atomic

from . import attempts, remote
from ._yaml import dump_yaml, parse_yaml
from .manifest import _check_tree, _directory, _read, _regular, _run_claim, payload_digest, verify_stage_files
from .slurm import verify_slurm_command, verify_slurm_time


def command_digest(commands: dict) -> str:
    return hashlib.sha256(json.dumps(commands, sort_keys=True).encode()).hexdigest()


def _local_files(workspace: Path, root: Path, manifest: dict) -> set[str]:
    if (
        manifest.keys() - {"run_id", "execution", "hpc", "slurm", "provision", "created_at"}
        or "commands_sha256" in manifest["hpc"]
        or manifest.get("provision", {}).get("kind") == "workspace-sync-plan"
    ):
        raise ValueError("Use rp hpc stage for a project SLURM plan. Do not stage run submit plans separately.")
    files = {"run-manifest.yaml", "submit.sbatch"}
    command = manifest["execution"].get("command")
    if not isinstance(command, list) or not all(isinstance(arg, str) for arg in command):
        raise ValueError("Declare the run's execution.command as a list of arguments.")
    for arg in command:
        for value in remote._command_part_path_candidates(arg):
            candidate = workspace / value
            if candidate.is_relative_to(root):
                relative = candidate.relative_to(root)
                if not relative.parts or ".." in relative.parts or relative.parts[0] in {"hpc", "status.yaml"}:
                    raise ValueError("Invalid run-local input path.")
                files.add(str(relative))
    return files


def _standalone(manifest: dict) -> dict:
    """Use the standalone manifest's declared filters for explicit-file transfers."""
    provision = deepcopy(manifest.get("provision", {}))
    for scope in provision.get("scopes", []):
        for entry in scope["entries"]:
            entry.setdefault("exclude_candidates", entry.setdefault("exclude_files", []))
    return manifest | {"provision": provision}


@dataclass
class _Run:
    root: Path
    identity: tuple[int, int]
    manifest: dict
    status: dict
    original: bytes
    current: bytes
    revisions: dict = field(default_factory=dict)

    @classmethod
    def open(cls, path: Path, *, states: set[str], execute: bool) -> _Run:
        root = path.absolute()
        if ".." in root.parts or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,247}", root.name) or root.name.endswith("."):
            raise ValueError("Use a canonical run directory and a simple run ID.")
        for directory in reversed(root.parents):
            _directory(directory)
        identity = _directory(root)
        attempts.require_unused(root)
        if os.path.lexists(root.with_name(f".{root.name}.claim")):
            raise ValueError("This run already has an execution claim. Inspect it before continuing.")
        original, current = _read(root / "run-manifest.yaml"), _read(root / "status.yaml")
        manifest, status = parse_yaml(original.decode()), parse_yaml(current.decode())
        if any(not isinstance(item, dict) or item.get("run_id") != root.name for item in (manifest, status)):
            raise ValueError("The run directory, manifest and status must name the same run ID.")
        if "submission_identity" in manifest:
            raise ValueError("Use rp run submit for this prepared submission. Separate staging is not allowed.")
        execution = manifest["execution"]
        if status.get("state") == "planned":
            fields = {"run_id", "state", "mode", "job_id", "last_updated"}
            if status.keys() - fields or ("plan_identity" in manifest and status.keys() != fields):
                raise ValueError("Expected a fresh planned SLURM status without earlier execution evidence.")
        updated = status.get("last_updated", "unknown")
        if (
            not isinstance(updated, str) or not updated.strip() or execution.get("job_id", "") != ""
            or execution.get("mode") != "slurm" or status.get("mode", "slurm") != "slurm"
            or status.get("state") not in states or manifest.get("slurm", {}).get("job_id", "") != ""
            or status.get("job_id", "") != "" or status.get("cluster", "") != ""
            or not isinstance(execution.get("dry_run", False), bool) or (execute and execution.get("dry_run"))
        ):
            raise ValueError("Expected a jobless SLURM run in the correct state. Never execute a dry run or retry a transfer.")
        return cls(root, identity, manifest, status, original, current)

    def check(self) -> None:
        if (
            _directory(self.root) != self.identity or _read(self.root / "run-manifest.yaml") != self.original
            or _read(self.root / "status.yaml") != self.current
        ):
            raise ValueError("The run root, manifest or status changed during review.")

    def transition(self, state: str, plan: bytes, **details) -> None:
        status = {
            "run_id": self.root.name, "mode": "slurm", "state": state, "job_id": "",
            "last_updated": remote._timestamp(), **details,
        }
        status["stage_sha256"] = _seal(plan, status)
        self.check()
        text = dump_yaml(status)
        write_text_atomic(self.root / "status.yaml", text)
        self.status, self.current = status, text.encode()
        self.check()


def _seal(plan: bytes, status: dict) -> str:
    return hashlib.sha256(plan + dump_yaml(status).encode()).hexdigest()


def _saved_plan(run: _Run) -> bytes:
    _directory(run.root / "hpc")
    raw = _read(run.root / "hpc/stage-plan.yaml")
    status = run.status.copy()
    if status.pop("stage_sha256", None) != _seal(raw, status) or dump_yaml(run.status).encode() != run.current:
        raise ValueError("The reviewed stage or status changed. Inspect the run and replan with a fresh ID.")
    return raw


def _report(run: _Run, workspace: Path, files: set[str], options: dict, *, managed: bool) -> dict:
    root = run.root
    manifest = run.manifest if managed else _standalone(run.manifest)
    if workspace / manifest["slurm"]["script_path"] != root / "submit.sbatch":
        raise ValueError("The SLURM job script must be submit.sbatch in this run.")
    jobspec = manifest["slurm"].get("jobspec", {})
    if managed or "command" in jobspec:
        script = _read(root / "submit.sbatch").decode()
        verify_slurm_command(script, jobspec.get("command"))
        if managed and manifest.get("slice") == "bids":
            verify_slurm_time(script, jobspec["time"])
    provision = manifest.get("provision", {})
    remote._validate_workspace_package_transfers(
        workspace_root=workspace, provision=provision,
        remote_workspace_root=provision.get("remote_workspace_root") or manifest["hpc"].get("remote_workspace_root", ""),
    )
    commands = remote.render_stage_commands(
        workspace_root=workspace, run_root=root, manifest=manifest, exclude_file=None,
        run_files=tuple(sorted(files)), **options,
    )
    if commands["connection"]["kind"] != "ssh-profile" and (options.get("role") or options.get("config_path")):
        raise ValueError("--role and --config require a named SSH profile.")
    if manifest["hpc"].get("submit_command", commands["submit_command"]) != commands["submit_command"]:
        raise ValueError("Supply only the generated submission command for this run.")
    stage = root / "hpc/stage"
    staged_files = [str(stage / name) for name in sorted(files)]
    return {
        "run_id": root.name, "workspace_root": str(workspace), "run_identity": list(run.identity),
        "submission_record": str(attempts.evidence_path(root)),
        "stage_dir": str(stage), "staged_files": staged_files, "managed": managed,
        "files_sha256": {name: payload_digest(root / name, run.revisions) for name in sorted(files)},
        "commands_sha256": command_digest(commands), **commands,
        "local_files_written": [*staged_files, str(root / "hpc/stage-plan.yaml"), str(root / "status.yaml")],
    }


def _inventory(run: _Run, files: set[str], *, prepared: bool) -> None:
    if not {"submit.sbatch", "run-manifest.yaml"} <= files or any(
        not name or Path(name).is_absolute() or ".." in Path(name).parts
        or str(Path(name)) != name or name in {".", "status.yaml"} or name.startswith("hpc/")
        for name in files
    ):
        raise ValueError("A run transfer requires canonical run-local files and submit.sbatch.")
    dirs = {"hpc"} if prepared else set()
    for name in ("work", "logs", "outputs"):
        path = run.root / name
        if os.path.lexists(path):
            _check_tree(path, set())
            dirs.add(name)
    _check_tree(run.root, files | {"status.yaml"}, directories=dirs)


def _check_stage(run: _Run, report: dict, *, transferred: bool = False) -> None:
    hpc = run.root / "hpc"
    names = {"stage-plan.yaml"} | ({"transfer.json"} if transferred else set())
    _check_tree(hpc, names, directories={"stage"})
    verify_stage_files(report, run.revisions)
    if _saved_plan(run) != dump_yaml(report).encode():
        raise ValueError("The stage files, commands or target changed. Inspect this run and replan with a fresh ID.")


def _prepare(run: _Run, report: dict) -> None:
    hpc = run.root / "hpc"
    data = dump_yaml(report)
    if parse_yaml(data) != report:
        raise ValueError("Stage metadata cannot be saved unambiguously. Review file names and command arguments.")
    hpc.mkdir()
    for name in report["files_sha256"]:
        target = hpc / "stage" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        _regular(run.root / name)
        with (run.root / name).open("rb") as source, target.open("xb") as destination:
            os.fchmod(destination.fileno(), os.fstat(source.fileno()).st_mode & 0o777)
            shutil.copyfileobj(source, destination, length=1024 * 1024)
    with (hpc / "stage-plan.yaml").open("xb") as stream:
        stream.write(data.encode())
    run.transition("stage-prepared", data.encode())


def stage(
    root: Path, workspace: Path, *, options: dict, execute: bool, transfer, review=None,
) -> dict:
    """Prepare or transfer once. Core supplies its additional project input checks."""
    run = _Run.open(root, states={"planned", "stage-prepared"}, execute=execute)
    workspace = workspace.resolve(strict=True)
    if execute:
        remote.validate_stage_destinations(run.manifest, require_workspace=review is not None)
    managed = review is not None

    def inspect() -> dict:
        run.check()
        prepared = run.status["state"] != "planned"
        files = review(run.manifest, prepared) if managed else _local_files(workspace, run.root, run.manifest)
        _inventory(run, files, prepared=prepared)
        return _report(run, workspace, files, options, managed=managed)

    report = inspect()
    hpc = run.manifest["hpc"]
    if managed:
        matches = hpc.get("commands_sha256") == report["commands_sha256"]
    else:
        matches = report["connection"]["kind"] == "ssh-host" or bool(hpc.get("connection"))
        if matches and any(options.values()):
            matches = report == _report(run, workspace, set(report["files_sha256"]), {}, managed=False)
    if not matches:
        message = "Inspection only. Check the SSH profile and transfer filters, then replan with the intended target and a fresh ID."
        selected = hpc.get("connection", {})
        alternate = any(
            options.get(option) is not None and options[option] != selected.get(field)
            for option, field in (("profile_name", "profile"), ("role", "role"), ("config_path", "config"))
        )
        if execute or (not alternate and (selected or hpc.get("ssh_host"))):
            raise ValueError(message)
        return report | {"inspection": message, "local_files_written": [], "staged_files": []}

    with _run_claim(run.root) as check_claim:
        run.check()
        attempts.require_unused(run.root)
        fresh = run.status["state"] == "planned"
        if fresh:
            _prepare(run, report)
        _check_stage(run, report)
        if not execute:
            return report if fresh else report | {"local_files_written": []}
        plan = dump_yaml(report).encode()
        run.transition("staging", plan)
        result = None
        try:
            _check_stage(run, inspect())
            check_claim()
            attempts.require_unused(run.root)
            result = transfer(deepcopy(report))
            if not remote.transfer_succeeded(report, result):
                error = result.get("error") if isinstance(result, dict) else None
                raise ValueError(error or "Preparation or transfer did not report success for every planned command.")
            _check_stage(run, inspect())
            check_claim()
            receipt = {
                "plan_sha256": hashlib.sha256(plan).hexdigest(),
                "commands": [{"command": step["command"], "returncode": step["returncode"]} for step in result["commands"]],
                "ok": True, "returncode": 0,
            }
            data = json.dumps(receipt, sort_keys=True).encode()
            with (run.root / "hpc/transfer.json").open("xb") as stream:
                stream.write(data)
            run.transition("staged", plan, transfer_sha256=hashlib.sha256(data).hexdigest())
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
            recovery = remote.stage_recovery(report)
            try:
                run.transition("stage-failed", plan, recovery=recovery)
            except (OSError, ValueError) as status_error:
                raise ValueError(f"Stage failed and status could not be saved. {recovery} {status_error}") from exc
            result = {"ok": False, "error": str(exc), "recovery": recovery, "returncode": remote.stage_failure_code(result)}
        written = report["local_files_written"] if fresh else [str(run.root / "status.yaml")]
        if result["ok"]:
            written = [*written, str(run.root / "hpc/transfer.json")]
        return report | {"local_files_written": written, "execution": result, "returncode": result["returncode"]}


def _current_submission_stage(run: _Run, plan: bytes) -> dict:
    saved = parse_yaml(plan.decode())
    try:
        prepare, = saved["prepare_commands"]
        submit = saved["submit_command"]
        expected_prepare = remote._prepare_run_command(saved["remote_roots"], saved["push_commands"][1:])
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(
            "The saved stage commands are incomplete or invalid. Preserve the stage, reconcile the remote run "
            "and scheduler records, then replan with a fresh run ID."
        ) from exc
    if (
        not isinstance(prepare, list) or prepare[-1:] != [expected_prepare]
        or not isinstance(submit, list) or submit[-1:] != [remote.submission_command(run.manifest)]
    ):
        raise ValueError(
            "The stage has older generated commands or no longer matches the current run. "
            "This request stopped before submission. "
            "Preserve the stage, reconcile the remote run and scheduler records, then replan with a fresh run ID."
        )
    return saved


def _verified_transfer(run: _Run, plan: bytes, options: dict) -> dict:
    saved = _current_submission_stage(run, plan)
    workspace = Path(saved["workspace_root"])
    files = set(saved["files_sha256"])
    _inventory(run, files, prepared=True)
    remote.validate_stage_destinations(run.manifest, require_workspace=saved["managed"])
    report = _report(run, workspace, files, options, managed=saved["managed"])
    _check_stage(run, report, transferred=True)
    data = _read(run.root / "hpc/transfer.json")
    if run.status.get("transfer_sha256") != hashlib.sha256(data).hexdigest():
        raise ValueError("Missing or altered transfer receipt. Reconcile the run before submission.")
    receipt = json.loads(data)
    if receipt.get("plan_sha256") != hashlib.sha256(plan).hexdigest() or not remote.transfer_succeeded(report, receipt):
        raise ValueError("No successful transfer for these commands.")
    return report


def submit(root: Path, *, options: dict, execute: bool, dispatch) -> dict:
    """Require a matching separate transfer before standalone scheduler handoff."""
    run = _Run.open(root, states={"staged"} if execute else {"planned", "stage-prepared", "staged"}, execute=execute)
    if not execute:
        workspace = None
        if "stage_sha256" in run.status:
            saved = _current_submission_stage(run, _saved_plan(run))
            workspace = saved["workspace_root"]
        return remote.build_submit_plan(
            manifest=run.manifest, status=run.status, workspace_root=workspace, **options,
        ) | {"executed": False}
    result = None
    try:
        with _run_claim(run.root) as check_claim:
            run.check()
            plan = _saved_plan(run)
            report = _verified_transfer(run, plan, options)
            run.check()
            check_claim()
            request = {"run_id": run.root.name, "submit_command": report["submit_command"]}

            def verify():
                run.check()
                if _verified_transfer(run, plan, options) != report:
                    raise ValueError("The reviewed transfer changed.")
                run.check()
                check_claim()

            def save_status(state, job, cluster):
                run.transition(state, plan, transfer_sha256=run.status["transfer_sha256"], job_id=job, cluster=cluster)

            result = attempts.submit_once(
                run.root, request, stage=report, verify=verify, dispatch=dispatch, save_status=save_status,
            )
    except (OSError, ValueError, KeyboardInterrupt):
        if result is None:
            raise
        result = attempts.incomplete(run.root, result)
    return request | {"execution": result, "executed": result.get("executed", True), "returncode": result["returncode"]}
