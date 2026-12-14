"""Lossless identity checks for derivative BOLD inputs."""

from __future__ import annotations

from pathlib import Path
import re

RUN_FIELDS = {"sub": "subject_id", "ses": "session_id", "task": "task_id", "run": "run_id"}
_RUN_ENTITIES = {*RUN_FIELDS, "acq", "ce", "rec", "dir", "echo"}
_IDENTITY_KEYS = _RUN_ENTITIES | {"part"}
IMAGE_ENTITIES = {"space", "res", "desc"}


def parse_bold_entities(path: Path, *, root: Path) -> dict[str, str]:
    if not path.name.endswith(("_bold.nii.gz", "_bold.nii")):
        raise ValueError(f"Expected a BOLD NIfTI ending in _bold.nii or _bold.nii.gz: {path}")
    stem = path.name.removesuffix(".gz").removesuffix(".nii").removesuffix("_bold")
    entities: dict[str, str] = {}
    for token in stem.split("_"):
        key, _, label = token.partition("-")
        field = RUN_FIELDS.get(key, key)
        if key not in _RUN_ENTITIES and key not in IMAGE_ENTITIES:
            raise ValueError(f"Unsupported BOLD entity {token!r}: {path}")
        if field in entities:
            raise ValueError(f"Repeated BOLD entity {key!r}: {path}")
        pattern = r"[0-9]+" if key in {"run", "echo"} else r"[a-zA-Z0-9+]+"
        if not re.fullmatch(pattern, label):
            raise ValueError(f"Invalid BOLD entity {token!r}: {path}")
        entities[field] = token
    if not {"subject_id", "task_id"} <= entities.keys():
        raise ValueError(f"BOLD filename requires sub- and task- labels: {path}")
    validate_run_identity(path, entities, root=root)
    return entities


def validate_run_identity(
    path: Path, entities: dict[str, str], *, root: Path, auxiliary: bool = False
) -> None:
    """Check explicit labels without requiring BIDS names for auxiliary inputs."""
    relative = path.relative_to(root) if path.is_relative_to(root) else path
    for part in relative.parent.parts:
        for token in part.split("_"):
            key, sep, label = token.partition("-")
            if not sep or key not in _IDENTITY_KEYS:
                continue
            if not re.fullmatch(r"[0-9]+" if key in {"run", "echo"} else r"[A-Za-z0-9+]+", label):
                continue
            if token != entities.get(RUN_FIELDS.get(key, key)):
                raise ValueError(f"Directory {part!r} conflicts with the selected run: {path}")

    if auxiliary:
        seen = set()
        for token in path.stem.split("_"):
            key, sep, _ = token.partition("-")
            if not sep or key not in _IDENTITY_KEYS:
                continue
            if key in seen or token != entities.get(RUN_FIELDS.get(key, key)):
                raise ValueError(f"Repeated or conflicting run label {token!r}: {path}")
            seen.add(key)
