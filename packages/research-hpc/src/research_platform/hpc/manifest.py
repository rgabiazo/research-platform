"""Run-manifest persistence helpers."""

from __future__ import annotations

from collections.abc import Callable, Set
from contextlib import contextmanager, suppress
from pathlib import Path
import stat
from typing import Any

from research_platform.utils.fileio import write_text_atomic
from research_platform.utils.hashing import file_sha256

from ._yaml import dump_yaml, load_yaml, write_yaml


def write_run_manifest(run_root: str | Path, manifest: dict[str, Any]) -> Path:
    return write_yaml(Path(run_root) / "run-manifest.yaml", manifest)


def read_run_manifest(run_root: str | Path) -> dict[str, Any]:
    return load_yaml(Path(run_root) / "run-manifest.yaml")


def write_status(
    run_root: str | Path, status: dict[str, Any], *, before_replace: Callable[[], None] | None = None,
) -> Path:
    path = Path(run_root) / "status.yaml"
    with suppress(FileNotFoundError):
        _regular(path)
    write_text_atomic(path, dump_yaml(status), before_replace=before_replace)
    return path


def read_status(run_root: str | Path) -> dict[str, Any]:
    return load_yaml(Path(run_root) / "status.yaml")


def _directory(path: Path) -> tuple[int, int]:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"Expected a real directory without links at {path}.")
    return info.st_dev, info.st_ino


@contextmanager
def _run_claim(root: Path):
    path = root.with_name(f".{root.name}.claim")
    path.mkdir()
    identity = _directory(path)

    def check():
        if _directory(path) != identity or any(path.iterdir()):
            raise ValueError(f"Execution claim changed. Inspect {path}.")

    try:
        yield check
    finally:
        check()
        path.rmdir()


def _regular(path: Path) -> tuple[int, ...]:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Expected a single regular file without links at {path}.")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read(path: Path) -> bytes:
    _regular(path)
    return path.read_bytes()


def _check_tree(parent: Path, names: set[str], *, directories: Set[str] = frozenset()) -> None:
    """Allow only the declared files and their parent directories."""
    _directory(parent)
    folders = {}
    for name in names:
        first, _, tail = name.partition("/")
        folders.setdefault(first, set()).add(tail)
    if {item.name for item in parent.iterdir()} != folders.keys() | directories:
        raise ValueError(f"Unexpected or missing material in {parent}. Inspect this run before replanning.")
    for name, nested in folders.items():
        if nested == {""}:
            _regular(parent / name)
        else:
            _check_tree(parent / name, nested)
    for name in directories:
        _directory(parent / name)


def payload_digest(path: Path, revisions: dict | None = None) -> str:
    """Reuse a digest only for an unchanged file within the same local review."""
    before = _regular(path)
    if revisions is not None and path in revisions:
        revision, digest = revisions[path]
        if before != revision:
            raise ValueError(f"Run file changed during review: {path}")
        return digest
    digest = file_sha256(path)
    if before != _regular(path):
        raise ValueError(f"Run file changed during hashing: {path}")
    if revisions is not None:
        revisions[path] = before, digest
    return digest


def verify_stage_files(plan: dict, revisions: dict | None = None) -> None:
    stage = Path(plan["stage_dir"])
    digests = plan["files_sha256"]
    _directory(stage.parent.parent)
    _directory(stage.parent)
    _check_tree(stage, set(digests))
    for name, digest in digests.items():
        if payload_digest(stage / name, revisions) != digest:
            raise ValueError(f"Staged file changed: {name}. Inspect the run before continuing.")
