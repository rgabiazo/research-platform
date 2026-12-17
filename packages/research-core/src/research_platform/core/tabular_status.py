"""Verify tabular run controls and local execution ownership in a cooperative workspace."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import stat
from typing import Any

from research_platform.hpc import attempts

from .config import dump_yaml, parse_yaml
from .run_lifecycle import ExecutionClaim, RunLifecycleError
from .tabular_output_transaction import OwnedStaging


def control_document(data: bytes, *, run_id: str, label: str) -> dict[str, Any]:
    try:
        document = parse_yaml(data.decode("utf-8"), resolve_env=False)
    except (ValueError, RecursionError) as exc:
        raise RunLifecycleError.for_reuse(run_id, f"the {label} is malformed") from exc
    if not isinstance(document, dict) or document.get("run_id") != run_id:
        raise RunLifecycleError.for_reuse(run_id, f"the {label} does not identify this run")
    return document


def checked_status(
    data: bytes, *, run_id: str, manifest: dict[str, Any], state: str, slurm: bool = False,
) -> dict[str, Any]:
    """Check the generated status and execution fields excluded from the plan digest."""
    status = control_document(data, run_id=run_id, label="status")
    if status.get("state") != state:
        raise RunLifecycleError.for_reuse(run_id, f"expected status {state!r}, found {status.get('state')!r}")
    execution = manifest.get("execution")
    modes = ("slurm",) if slurm else ("plan", "local")
    if not isinstance(execution, dict) or execution.get("mode") not in modes:
        raise RunLifecycleError.for_reuse(run_id, "the execution mode conflicts with this workflow")
    mode = execution["mode"]
    if type(execution.get("dry_run")) is not bool or (mode == "plan" and not execution["dry_run"]):
        raise RunLifecycleError.for_reuse(run_id, "the reviewed dry-run setting is invalid")
    try:
        updated = datetime.fromisoformat(status.get("last_updated"))
    except (TypeError, ValueError) as exc:
        raise RunLifecycleError.for_reuse(run_id, "the status timestamp is invalid") from exc
    keys = {"run_id", "state", "last_updated", "job_id", "mode"}
    if state == "succeeded":
        mode = "local"
        keys.add("transaction_manifest_sha256")
        if not isinstance(status.get("transaction_manifest_sha256"), str):
            raise RunLifecycleError.for_reuse(run_id, "the training status has no transaction manifest digest")
    if (
        updated.tzinfo is None or status.get("mode") != mode or status.get("job_id") != ""
        or "submission_identity" in manifest or set(status) != keys or dump_yaml(status).encode() != data
    ):
        raise RunLifecycleError.for_reuse(run_id, "the run status or scheduler metadata conflicts with the reviewed plan")
    return status


def file_revision(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def stable_regular_file_bytes(path: Path, *, label: str, limit: int | None = None) -> bytes:
    """Read one regular nonsymlink file while detecting in-read replacement."""

    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise RunLifecycleError(f"{label} could not be opened safely: {path}") from exc
    try:
        before = os.fstat(descriptor)

        if not stat.S_ISREG(before.st_mode):
            raise RunLifecycleError(f"{label} is not a regular file: {path}")
        chunks: list[bytes] = []
        if limit is not None and before.st_size > limit:
            raise RunLifecycleError(f"{label} exceeds the expected file size: {path}")
        size = 0
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if limit is not None and size > limit:
                raise RunLifecycleError(f"{label} grew beyond the expected file size: {path}")
            chunks.append(chunk)
        after = os.fstat(descriptor)
        if file_revision(before) != file_revision(after):
            raise RunLifecycleError(f"{label} changed while it was hashed: {path}")
        current = os.lstat(path)
        if file_revision(current) != file_revision(after):
            raise RunLifecycleError(f"{label} changed filesystem identity while it was hashed: {path}")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def check_file(path: Path, original: os.stat_result, data: bytes) -> None:
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not os.path.samestat(info, original)
        or info.st_size != len(data)
        or stable_regular_file_bytes(path, label=path.name, limit=len(data)) != data
        or file_revision(info) != file_revision(path.lstat())
    ):
        raise RunLifecycleError(f"Reviewed control file changed: {path}")


@dataclass
class LocalControls:
    root: Path
    directories: dict[Path, os.stat_result]
    files: dict[str, tuple[os.stat_result, bytes]]

    @classmethod
    def read(cls, root: Path, *, manifest_size: int, script_size: int) -> LocalControls:
        """Pin one prior plan before parsing. Allow for the timestamp and dry-run fields."""
        directories = {}
        files = {}
        try:
            attempts.require_unused(root)
            for path in (root, root / "work", root / "logs"):
                directories[path] = path.lstat()
                if not stat.S_ISDIR(directories[path].st_mode):
                    raise RunLifecycleError(f"Expected a real directory at {path}")
            limits = {"run-manifest.yaml": manifest_size + 1024, "execute.sh": script_size, "status.yaml": 1024}
            for name, limit in limits.items():
                path = root / name
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise RunLifecycleError(f"Expected a single-link regular file at {path}")
                files[name] = info, stable_regular_file_bytes(path, label=name, limit=limit)
            return cls(root, directories, files)
        except (OSError, ValueError) as exc:
            raise RunLifecycleError.for_reuse(root.name, f"cannot read the reviewed local plan. {exc}") from exc

    def verify(
        self, claim: ExecutionClaim, output: OwnedStaging | None = None, temporary: Path | None = None,
    ) -> None:
        attempts.require_unused(self.root)
        claim.verify_ownership()
        if (
            claim.released or claim.path != self.root.with_name(f".{self.root.name}.claim")
            or any(claim.path.iterdir())
        ):
            raise RunLifecycleError(f"Execution claim changed: {claim.path}")
        expected = set(self.files)
        for path, original in self.directories.items():
            if not os.path.samestat(original, path.lstat()):
                raise RunLifecycleError(f"Run directory changed: {path}")
            if path != self.root:
                expected.add(path.name)
                if any(path.iterdir()):
                    raise RunLifecycleError(f"Unexpected files in {path}")
        if output is not None:
            info = output.path.lstat()
            if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != output.filesystem_identity:
                raise RunLifecycleError(f"Output directory changed: {output.path}")
            expected.add(output.path.name)
        if temporary is not None:
            expected.add(temporary.name)
        if {p.name for p in self.root.iterdir()} != expected:
            raise RunLifecycleError(f"Unexpected entries in the run directory: {self.root}")
        for name, (info, data) in self.files.items():
            check_file(self.root / name, info, data)
