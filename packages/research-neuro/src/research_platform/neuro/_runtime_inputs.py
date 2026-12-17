"""Execution-host change detection for the files selected by an imaging step."""

from __future__ import annotations

from hashlib import file_digest, sha256
import json
from pathlib import Path
import stat
from typing import Iterable, Mapping

from ._runtime_files import runtime_directory


def input_sha256(
    files: Iterable[Path] = (), *, text: Iterable[Path] = (), prior: str = "",
) -> str:
    """Bind paths and file revisions, also hashing the bytes of small text inputs."""
    digest = sha256(prior.encode())
    checked = set()
    for paths, read in ((files, False), (text, True)):
        for path in sorted(paths):
            if path.parent not in checked:
                runtime_directory(path.parent)
                checked.add(path.parent)
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(f"Use a regular scientific input without symlinks or hard links: {path}")
            if not read and not info.st_size:
                raise ValueError(f"Managed image and reconstruction inputs must be nonempty: {path}")
            content = None
            if read:
                with path.open("rb") as stream:
                    content = file_digest(stream, "sha256").hexdigest()
            revision = (str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, content)
            digest.update(json.dumps(revision).encode())
    return digest.hexdigest()


def verify_input_sha256(step: Mapping, actual: str) -> None:
    if step.get("input_sha256") != actual:
        raise ValueError(f"Selected inputs changed or lack evidence for {step['unit_id']}. Check inputs and use a fresh run ID.")
