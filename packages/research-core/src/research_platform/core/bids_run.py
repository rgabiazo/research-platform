"""Review the inputs and remote commands of a BIDS SLURM run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
from typing import Any

from research_platform.hpc.remote import render_stage_commands, resolve_remote_run_root

from . import bids_batches
from .config import dump_yaml
from .paths import project_path
from .run_lifecycle import RunLifecycleError


def stage_options(workspace: Path, root: Path) -> dict[str, Path]:
    return {
        "workspace_root": workspace,
        "run_root": root,
        "exclude_file": workspace / "ops/sync/rsync/exclude.txt",
    }


def _command_digest(commands: dict) -> str:
    return hashlib.sha256(json.dumps(commands, sort_keys=True).encode()).hexdigest()


def bind_commands(workspace: Path, root: Path, manifest: dict) -> None:
    hpc = manifest["hpc"]
    if hpc.get("connection") or hpc.get("ssh_host"):
        commands = render_stage_commands(manifest=manifest, **stage_options(workspace, root))
        hpc["commands_sha256"] = _command_digest(commands)


def verify_commands(workspace: Path, root: Path, manifest: dict, stage: dict, submit: dict) -> None:
    commands = render_stage_commands(manifest=manifest, **stage_options(workspace, root))
    if (
        manifest["hpc"].get("commands_sha256") != _command_digest(commands)
        or any(stage.get(key) != value for key, value in commands.items())
        or submit != {"run_id": root.name, "submit_command": commands["submit_command"]}
    ):
        raise RunLifecycleError.for_reuse(root.name, "the remote connection or reviewed commands changed")


def check_request(manifest: dict, status: dict, *, action: str, options: dict, filters: dict) -> None:
    run_id = manifest["run_id"]
    if manifest.get("slice") != "bids" or manifest.get("workflow") != {"action": action, "target": "bids"}:
        raise RunLifecycleError.for_reuse(run_id, "the run belongs to a different workflow")
    if (
        status.get("run_id") != run_id or status.get("state") != "planned"
        or status.get("mode") != "slurm" or status.get("job_id") != ""
        or not isinstance(status.get("last_updated"), str) or not status["last_updated"].strip()
        or manifest["execution"].get("mode") != "slurm" or manifest["slurm"].get("job_id") != ""
    ):
        raise RunLifecycleError.for_reuse(run_id, "submission requires a planned SLURM run without a job")
    if options["execute"]:
        if manifest["execution"].get("dry_run") is not False or "--dry-run" in manifest["execution"]["command"]:
            raise RunLifecycleError.for_reuse(run_id, "a dry run cannot be submitted")
        hpc = manifest["hpc"]
        if not hpc.get("commands_sha256"):
            raise RunLifecycleError.for_reuse(run_id, "plan with a configured SSH connection before execution")
        for field in ("remote_workspace_root", "remote_run_root"):
            path = PurePosixPath(hpc[field])
            if (
                path.anchor != "/" or ".." in path.parts or str(path) != hpc[field]
                or any(not char.isalnum() and char not in "/._-+@" for char in hpc[field])
            ):
                raise RunLifecycleError.for_reuse(
                    run_id, f"configure an absolute POSIX {field} using letters, digits and /._-+@ before planning",
                )
    analysis = manifest.get("analysis", {})
    stage = analysis.get("stage_config", {})
    connection = manifest["hpc"].get("connection", {})
    reviewed = {
        "project": manifest["project"]["name"], "batch": manifest["batch"]["name"],
        "stage": analysis.get("stage"), "model": analysis.get("model_ref"),
        "output_desc": stage.get("outputs", {}).get("desc"),
        "empty_ev_policy": stage.get("validation", {}).get("empty_ev_policy"),
        **{key: connection.get(key) for key in ("profile", "role", "config")},
    }
    for key, value in reviewed.items():
        if options.get(key) is not None and options[key] != value:
            flag = key.replace("_", "-")
            raise RunLifecycleError.for_reuse(run_id, f"--{flag} differs from the reviewed plan")
    saved = manifest["batch"].get("filters", {})
    for key, labels in filters.items():
        if set(saved.get(key, ())) != set(labels):
            raise RunLifecycleError.for_reuse(run_id, f"the reviewed {key} selection differs")


def _check_directory(directory: Path, *, files: set[str], directories: set[str]) -> None:
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise RunLifecycleError(f"Expected a real directory at {directory}.")
    if {path.name for path in directory.iterdir()} != files | directories:
        raise RunLifecycleError(f"Unexpected or missing run material in {directory}. Choose a new run id.")
    for name in directories:
        if not stat.S_ISDIR((directory / name).lstat().st_mode):
            raise RunLifecycleError(f"Expected a real directory at {directory / name}.")
    for name in files:
        entry = (directory / name).lstat()
        if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
            raise RunLifecycleError(f"Expected a regular file with no links at {directory / name}.")


def check_inputs(
    context: dict, root: Path, manifest: dict, *, staged: bool, reviewed_batch: tuple[Path, str, int] | None,
) -> tuple[Path, str, int]:
    workspace = context["workspace_root"]
    project = manifest["project"]
    project_root = project_path(workspace, context["workspace"], project["name"])
    if (
        Path(project["name"]).name != project["name"] or ".." in project_root.parts
        or not project_root.is_relative_to(workspace) or project["root"] != str(project_root.relative_to(workspace))
    ):
        raise RunLifecycleError.for_reuse(root.name, "the project path changed")
    batch = manifest["batch"]
    filtered = "filters" in batch
    directories = {"work", "logs", "outputs"}
    if filtered:
        directories.add("inputs")
    if staged:
        directories.add("hpc")
    _check_directory(root, files={"run-manifest.yaml", "status.yaml", "submit.sbatch"}, directories=directories)
    for name in ("work", "logs", "outputs"):
        _check_directory(root / name, files=set(), directories=set())

    hpc = manifest["hpc"]
    remote_root = resolve_remote_run_root(
        run_id=root.name, remote_workspace_root=hpc["remote_workspace_root"],
        remote_artifacts_root=hpc.get("remote_artifacts_root"),
    )
    source = bids_batches.batch_path(project_root, batch["name"])
    expected = str(source.relative_to(workspace))
    if filtered:
        local = bids_batches.batch_path(root, batch["name"], filtered=True)
        _check_directory(local.parent, files={local.name}, directories=set())
        local_name = local.relative_to(workspace) if local.is_relative_to(workspace) else local
        if batch.get("source_path") != expected or batch.get("local_path") != str(local_name) or not batch["filters"]:
            raise RunLifecycleError.for_reuse(root.name, "the filtered batch paths or selectors changed")
        expected = str(PurePosixPath(remote_root) / "inputs" / local.name)
    else:
        if {"source_path", "local_path"} & batch.keys():
            raise RunLifecycleError.for_reuse(root.name, "unexpected batch source or local path")
        local = source
    command = manifest["execution"]["command"]
    if (
        remote_root != hpc["remote_run_root"]
        or manifest["provision"]["remote_workspace_root"] != hpc["remote_workspace_root"]
        or workspace / manifest["slurm"]["script_path"] != root / "submit.sbatch"
        or batch["path"] != expected
        or [item for item in command if item.startswith("batch_manifest=")] != [f"batch_manifest={expected}"]
        or not {"source_sha256", "row_count"} <= batch.keys()
    ):
        raise RunLifecycleError.for_reuse(root.name, "the reviewed SLURM or batch details are inconsistent")
    evidence = (local, batch["source_sha256"], batch["row_count"])
    if reviewed_batch is None:
        bids_batches.read_runtime_table(local, batch, compact=None)
    elif reviewed_batch != evidence:
        raise RunLifecycleError.for_reuse(root.name, "the reviewed batch details changed")
    else:
        bids_batches.verify_digest(local, batch["source_sha256"])
    return evidence


def check_stage(root: Path, manifest: dict, *, persisted: bool) -> None:
    hpc = root / "hpc"
    stage = hpc / "stage"
    filtered = "filters" in manifest["batch"]
    files = {"stage-plan.yaml", "submit-plan.json"} if persisted else {"stage-plan.yaml"}
    _check_directory(hpc, files=files, directories={"stage"})
    _check_directory(stage, files={"run-manifest.yaml", "submit.sbatch"}, directories={"inputs"} if filtered else set())
    if filtered:
        filename = Path(manifest["batch"]["local_path"]).name
        _check_directory(stage / "inputs", files={filename}, directories=set())


def verify_payload(manifest: dict, script: bytes, files: dict[str, bytes]) -> None:
    reviewed = dict(manifest)
    reviewed.pop("submission_identity", None)
    expected = {"hpc/stage/run-manifest.yaml": dump_yaml(reviewed).encode(), "hpc/stage/submit.sbatch": script}
    batch = manifest["batch"]
    if "filters" in batch:
        key = "hpc/stage/inputs/" + Path(batch["local_path"]).name
        if key not in files or hashlib.sha256(files[key]).hexdigest() != batch["source_sha256"]:
            raise RunLifecycleError.for_reuse(manifest["run_id"], "the staged batch changed")
    if any(files.get(key) != value for key, value in expected.items()):
        raise RunLifecycleError.for_reuse(manifest["run_id"], "the staged manifest or SLURM script changed")


def transfer_succeeded(stage: dict, result: Any) -> bool:
    def successful(record: Any) -> bool:
        return (
            isinstance(record, dict) and type(record.get("returncode")) is int
            and record["returncode"] == 0 and record.get("ok", True) is True
        )

    if not successful(result) or result.get("ok") is not True:
        return False
    expected = [*stage["prepare_commands"], *(entry["command"] for entry in stage["push_commands"])]
    actual = result.get("commands")
    if not expected or not isinstance(actual, list) or len(actual) != len(expected):
        return False
    return all(successful(record) and record.get("command") == argv for record, argv in zip(actual, expected))
