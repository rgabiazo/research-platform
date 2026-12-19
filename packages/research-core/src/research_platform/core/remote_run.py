"""Validate reviewed local inputs and commands for remote runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import stat

from research_platform.hpc import staging
from research_platform.hpc.remote import render_stage_commands, validate_stage_destinations

from .config import dump_yaml
from .provision import require_provision_exclusions
from .run_lifecycle import RunLifecycleError, validate_run_id, verify_plan_identity


def _revision(info: os.stat_result) -> tuple[int, ...]:
    if not stat.S_ISREG(info.st_mode):
        raise RunLifecycleError("The input table must be a regular file.")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class ReviewedTable:
    path: Path
    revision: tuple[int, ...]
    digest: str

    @classmethod
    def read(cls, path: Path) -> ReviewedTable:
        digest = hashlib.sha256()
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            revision = _revision(os.fstat(fd))
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            if revision != _revision(os.fstat(fd)):
                raise RunLifecycleError(f"Input table changed while hashing {path}.")
        table = cls(path, revision, digest.hexdigest())
        table.verify(path)
        return table

    def verify(self, path: Path) -> None:
        if self.path != path or path.resolve() != path or _revision(path.lstat()) != self.revision:
            raise RunLifecycleError(f"Reviewed input table changed at {path}. Choose a new run id.")


def stage_options(workspace: Path, root: Path, manifest: dict) -> dict:
    require_provision_exclusions(manifest.get("provision", {}))
    files = _run_files(manifest)
    if "filters" in manifest["batch"]:
        files.add("inputs/" + Path(manifest["batch"]["local_path"]).name)
    return {
        "workspace_root": workspace, "run_root": root, "exclude_file": None,
        "run_files": tuple(sorted(files)),
    }


def planned_command_digest(
    workspace: Path, root: Path, manifest: dict, *, environment: Mapping[str, str] | None = None,
) -> str | None:
    hpc = manifest["hpc"]
    if not (hpc.get("connection") or hpc.get("ssh_host")):
        return None
    commands = render_stage_commands(manifest=manifest, environment=environment, **stage_options(workspace, root, manifest))
    return staging.command_digest(commands)


def bind_commands(
    workspace: Path, root: Path, manifest: dict, *, environment: Mapping[str, str] | None = None,
) -> None:
    digest = planned_command_digest(workspace, root, manifest, environment=environment)
    if digest is not None:
        manifest["hpc"]["commands_sha256"] = digest


def verify_commands(workspace: Path, root: Path, manifest: dict, stage: dict, submit: dict) -> None:
    commands = render_stage_commands(manifest=manifest, **stage_options(workspace, root, manifest))
    if (
        manifest["hpc"].get("commands_sha256") != staging.command_digest(commands)
        or any(stage.get(key) != value for key, value in commands.items())
        or submit != {"run_id": root.name, "submit_command": commands["submit_command"]}
    ):
        raise RunLifecycleError.for_reuse(root.name, "the remote connection or reviewed commands changed, including transfer filters")


def check_submission(manifest: dict, status: dict, *, execute: bool) -> None:
    run_id = manifest["run_id"]
    if (
        set(status) != {"run_id", "state", "mode", "job_id", "last_updated"}
        or status.get("run_id") != run_id or status.get("state") != "planned"
        or status.get("mode") != "slurm" or status.get("job_id") != ""
        or not isinstance(status.get("last_updated"), str) or not status["last_updated"].strip()
        or manifest["execution"].get("mode") != "slurm" or manifest["slurm"].get("job_id") != ""
    ):
        raise RunLifecycleError.for_reuse(run_id, "submission requires a planned SLURM run without a job")
    if execute:
        if manifest["execution"].get("dry_run") is not False or "--dry-run" in manifest["execution"]["command"]:
            raise RunLifecycleError.for_reuse(run_id, "a dry run cannot be submitted")
        hpc = manifest["hpc"]
        if not hpc.get("commands_sha256"):
            raise RunLifecycleError.for_reuse(
                run_id, "the plan lacks reviewed commands or an SSH target. Check local and remote state before replanning",
            )
        try:
            validate_stage_destinations(manifest, require_workspace=True)
        except ValueError as exc:
            raise RunLifecycleError.for_reuse(run_id, str(exc)) from exc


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


def _run_files(manifest: dict) -> set[str]:
    files = {"run-manifest.yaml", "submit.sbatch"}
    if manifest["slice"] == "tabular":
        files.add("execute.sh")
    return files


def check_inventory(root: Path, manifest: dict, *, staged: bool) -> None:
    directories = {"work", "logs", "outputs"}
    if "filters" in manifest["batch"]:
        directories.add("inputs")
    if staged:
        directories.add("hpc")
    _check_directory(root, files=_run_files(manifest) | {"status.yaml"}, directories=directories)
    for name in ("work", "logs", "outputs"):
        _check_directory(root / name, files=set(), directories=set())


def check_stage(root: Path, manifest: dict, *, persisted: bool) -> set[str]:
    hpc = root / "hpc"
    stage = hpc / "stage"
    filtered = "filters" in manifest["batch"]
    files = {"stage-plan.yaml", "submit-plan.json"} if persisted else {"stage-plan.yaml"}
    _check_directory(hpc, files=files, directories={"stage"})
    contents = _run_files(manifest)
    _check_directory(stage, files=contents, directories={"inputs"} if filtered else set())
    if filtered:
        filename = Path(manifest["batch"]["local_path"]).name
        _check_directory(stage / "inputs", files={filename}, directories=set())
        contents.add(f"inputs/{filename}")
    return {f"hpc/stage/{name}" for name in contents}


def verify_payload(manifest: dict, script: bytes, execute: bytes | None, files: dict[str, bytes]) -> None:
    reviewed = dict(manifest)
    reviewed.pop("submission_identity", None)
    expected = {"hpc/stage/run-manifest.yaml": dump_yaml(reviewed).encode(), "hpc/stage/submit.sbatch": script}
    if execute is not None:
        expected["hpc/stage/execute.sh"] = execute
    batch = manifest["batch"]
    if "filters" in batch:
        key = "hpc/stage/inputs/" + Path(batch["local_path"]).name
        if key not in files or hashlib.sha256(files[key]).hexdigest() != batch["source_sha256"]:
            raise RunLifecycleError.for_reuse(manifest["run_id"], "the staged batch changed")
    if any(files.get(key) != value for key, value in expected.items()):
        raise RunLifecycleError.for_reuse(manifest["run_id"], "the staged manifest or script changed")


def stage_managed(context: dict, run_id: str, *, options: dict, execute: bool, transfer) -> dict:
    """Review project material before handing a separate transfer to HPC."""
    from . import bids_run

    workspace = context["workspace_root"]
    root = context["paths"]["artifacts_root"] / "runs" / validate_run_id(run_id)
    reviewed_batch = None
    tables = {}

    def check_table(path: Path, expected: str) -> None:
        if path not in tables:
            if path.resolve() != path:
                raise RunLifecycleError(f"Use a canonical unlinked tabular input path at {path}.")
            tables[path] = ReviewedTable.read(path)
        table = tables[path]
        table.verify(path)
        if table.digest != expected:
            raise RunLifecycleError(f"Tabular input changed at {path}. Review the table and batch before replanning.")

    def review(manifest: dict, prepared: bool) -> set[str]:
        nonlocal reviewed_batch
        kind = manifest.get("slice")
        if kind not in {"bids", "tabular"} or "plan_identity" not in manifest:
            raise RunLifecycleError("Expected a reviewed project SLURM plan. Use rp run slurm with a fresh ID.")
        check_inventory(root, manifest, staged=prepared)
        verify_plan_identity(
            manifest, execute_script=(root / "execute.sh").read_bytes() if kind == "tabular" else None,
            slurm_script=(root / "submit.sbatch").read_bytes(),
        )
        if kind == "bids":
            reviewed_batch = bids_run.check_inputs(context, root, manifest, reviewed_batch=reviewed_batch)
        else:
            digests = manifest["source_digests"]
            if manifest["workflow"]["action"] == "analysis":
                command, = manifest["plan"]["commands"]
                source = command[command.index("--table") + 1]
            else:
                source = manifest["dataset"]["feature_table"]
                check_table(workspace / manifest["batch"]["path"], digests["batch_sha256"])
            check_table(workspace / source, digests["input_table_sha256"])
        return set(stage_options(workspace, root, manifest)["run_files"])

    return staging.stage(root, workspace, options=options, execute=execute, transfer=transfer, review=review)
