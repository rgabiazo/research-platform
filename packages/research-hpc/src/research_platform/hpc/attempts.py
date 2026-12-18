"""One scheduler handoff per local run in a cooperative workspace."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from .manifest import _directory, _read, _regular, payload_digest
from .submission import checked_submission


def evidence_path(root: Path) -> Path:
    return root.with_name(f".{root.name}.job")


def _recovery(root: Path) -> str:
    return (
        f"Do not resubmit. Preserve {evidence_path(root)} and the run. "
        "Check scheduler records and the remote run directory before planning a fresh ID."
    )


def require_unused(root: Path) -> None:
    try:
        evidence_path(root).lstat()
    except FileNotFoundError:
        return
    raise ValueError(f"A submission attempt already exists for {root.name}. {_recovery(root)}")


def incomplete(root: Path, result: dict) -> dict:
    message = "SLURM acknowledged this job but local confirmation failed." if result.get("job_id") else (
        "SLURM submission is uncertain or could not be recorded."
    )
    return result | {"ok": False, "returncode": result.get("returncode") or 1, "error": f"{message} {_recovery(root)}"}


@contextmanager
def _open_directory(path: Path, parent: int | None = None):
    fd = os.open(path if parent is None else path.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        info = os.fstat(fd)
        identity = info.st_dev, info.st_ino
        if _directory(path) != identity:
            raise ValueError("Run directory changed.")
        yield fd, identity
    finally:
        os.close(fd)


def _encode(record: dict) -> bytes:
    return (json.dumps(record, sort_keys=True) + "\n").encode()


def _publish(fd: int, name: str, data: bytes) -> None:
    """Link complete records without replacing any existing entry."""
    temporary = f".{name}.tmp"
    file = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
    with os.fdopen(file, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(file)
        original = os.fstat(file)
        if not os.path.samestat(original, os.stat(temporary, dir_fd=fd, follow_symlinks=False)):
            raise ValueError("Submission record changed.")
        os.link(temporary, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
        if not all(os.path.samestat(original, os.stat(item, dir_fd=fd, follow_symlinks=False)) for item in (temporary, name)):
            raise ValueError("Submission record changed during publication.")
        os.unlink(temporary, dir_fd=fd)
    os.fsync(fd)


class _Evidence:
    def __init__(self, root: Path, identity: tuple[int, int], fd: int, owned: tuple[int, int]):
        self.root, self.identity = root, identity
        self.path, self.fd, self.owned = evidence_path(root), fd, owned
        self.records = {}

    def check(self) -> None:
        for path in reversed(self.root.parents):
            _directory(path)
        if _directory(self.root) != self.identity or _directory(self.path) != self.owned:
            raise ValueError("Submission directory changed.")
        if set(os.listdir(self.fd)) != self.records.keys():
            raise ValueError("Unexpected submission evidence.")
        for name, (data, revision) in self.records.items():
            if _regular(self.path / name) != revision or _read(self.path / name) != data:
                raise ValueError("Submission evidence changed.")

    def publish(self, name: str, data: bytes) -> None:
        self.check()
        _publish(self.fd, name, data)
        self.records[name] = data, _regular(self.path / name)
        self.check()


@contextmanager
def _reserve(root: Path, identity: tuple[int, int]):
    path = evidence_path(root)
    with _open_directory(root.parent) as (parent, _):
        os.mkdir(path.name, mode=0o700, dir_fd=parent)
        with _open_directory(path, parent) as (fd, owned):
            os.fsync(parent)
            yield _Evidence(root, identity, fd, owned)


def submit_once(root: Path, request: dict, *, stage: dict, verify, dispatch, save_status, stream: bytes | None = None) -> dict:
    """Dispatch a just-verified, claimed run once and retain its allocation."""
    command = request["submit_command"].copy()
    result = {"command": command, "job_id": "", "cluster": "", "executed": False}
    try:
        for path in reversed(root.parents):
            _directory(path)
        identity = _directory(root)
        remote_root = stage["remote_roots"]["remote_run_root"]
        script_digest = payload_digest(root / "submit.sbatch")
        if stream is None:
            _directory(root / "hpc")
            review = {
                "stage_plan_sha256": payload_digest(root / "hpc/stage-plan.yaml"),
                "manifest_sha256": payload_digest(root / "run-manifest.yaml"),
            }
        else:
            if script_digest != hashlib.sha256(stream).hexdigest():
                raise ValueError("The script differs from the reviewed input.")
            review = {"notebook_plan_sha256": payload_digest(root / "notebook-plan.json")}
        intent = _encode({
            "run_id": root.name, "root": str(root), "run_identity": identity,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "command": command, "target": stage["connection"]["target"],
            "remote_run_root": remote_root,
            "script_sha256": script_digest,
            **review,
        })
        with _reserve(root, identity) as evidence:
            evidence.publish("intent.json", intent)
            verify()
            evidence.check()
            result["executed"] = True
            issued = request | {"submit_command": command.copy()}
            if stream is not None:
                issued["stdin"] = stream
            result = checked_submission(
                issued, dispatch,
                raw=stream is not None, stream_root=remote_root if stream is not None else None,
            )
            if result["ok"]:
                evidence.publish("acknowledgement.json", _encode({
                    "intent_sha256": hashlib.sha256(intent).hexdigest(), "command": command,
                    "job_id": result["job_id"], "cluster": result["cluster"],
                }))
            verify()
            evidence.check()
            save_status("submitted" if result["ok"] else "submit-uncertain", result["job_id"], result["cluster"])
            verify()
            evidence.check()
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, KeyboardInterrupt, SystemExit):
        return incomplete(root, result)
    return result
