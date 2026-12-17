"""Durable status replacement for locally executed runs."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import stat
import tempfile
from typing import Any

from .config import dump_yaml
from .run_lifecycle import RunLifecycleError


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


class StatusPersistenceError(RuntimeError):
    """An atomic status replacement failed before or after the rename point."""

    def __init__(
        self,
        message: str,
        *,
        replacement_committed: bool,
        recovery_path: Path | None = None,
    ) -> None:
        super().__init__(message)
        self.replacement_committed = replacement_committed
        self.recovery_path = recovery_path


def write_status_atomic(
    *, run_root_path: Path, root_identity: os.stat_result, files: dict[str, tuple[os.stat_result, bytes]],
    status: dict[str, Any], verify: Callable[[Path | None], None], check_evidence: Callable[[], None] | None = None,
) -> None:
    """Durably replace status.yaml without exposing truncated YAML."""

    status_path = run_root_path / "status.yaml"
    verify(None)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=run_root_path,
        prefix=".status.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    temporary_identity = None
    replacement_committed = False
    replacing = False
    try:
        try:
            temporary_identity = os.fstat(descriptor)
            payload = dump_yaml(status).encode("utf-8")
            view = memoryview(payload)
            while view:
                written = os.write(descriptor, view)
                if written <= 0:
                    raise OSError("Short status write")
                view = view[written:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        if check_evidence:
            check_evidence()
        verify(temporary_path)
        check_file(temporary_path, temporary_identity, payload)
        replacing = True
        os.replace(temporary_path, status_path)
        replacement_committed = True
        files["status.yaml"] = temporary_identity, payload
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        directory_descriptor = os.open(run_root_path, flags)
        try:
            if not os.path.samestat(os.fstat(directory_descriptor), root_identity):
                raise RunLifecycleError("Run root changed during status replacement.")
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except BaseException as exc:
        if temporary_identity is None:
            raise StatusPersistenceError(
                f"Cannot verify the temporary status file. Preserve {temporary_path} for recovery.",
                replacement_committed=False, recovery_path=temporary_path,
            ) from exc
        try:
            current = os.lstat(temporary_path)
        except FileNotFoundError:
            # A rename can commit before os.replace returns to Python.
            replacement_committed = replacing
        except OSError as cleanup_error:
            raise StatusPersistenceError(
                "Atomic status persistence failed and temporary cleanup state is "
                f"uncertain at {temporary_path}.",
                replacement_committed=replacement_committed,
                recovery_path=temporary_path,
            ) from cleanup_error
        else:
            if not os.path.samestat(current, temporary_identity):
                raise StatusPersistenceError(
                    f"Temporary status was replaced. Preserve {temporary_path} for recovery.",
                    replacement_committed=replacing, recovery_path=temporary_path,
                ) from exc
            if not replacement_committed:
                try:
                    temporary_path.unlink()
                except OSError as cleanup_error:
                    raise StatusPersistenceError(
                        "Atomic status persistence failed and owned temporary cleanup "
                        f"requires recovery at {temporary_path}.",
                        replacement_committed=replacement_committed,
                        recovery_path=temporary_path,
                    ) from cleanup_error
        state = status.get("state")
        raise StatusPersistenceError(
            f"Atomic persistence of status {state!r} failed. {exc}"
            + (" Replacement or durability is uncertain." if replacement_committed else ""),
            replacement_committed=replacement_committed,
        ) from exc
