"""Protect build inputs across all actions in a runtime or publication transaction."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

from ._roi_runtime_outputs import RoiRuntimeOutputError, _path_key, _reject_symlink_ancestors


def _sources(actions: Sequence[Any], publication: bool) -> set[Path]:
    paths: set[Path] = set()
    for action in actions:
        job = action.metadata.get("loso_group_job", {})
        generated = job.get("generated_group_mask") or {}
        for name, path in getattr(action, "input_paths", {}).items():
            if not publication and (name == "loso_zstat" or (generated and name == "group_mask")):
                continue
            paths.add(path if isinstance(path, Path) else Path(path))
        paths.update(getattr(action, "_loso_inputs", ()))
        if publication:
            paths.update((Path(action.mask_path), Path(action.sidecar_path)))
            # A direct publication request may supply job metadata alone.
            for item in (*job.get("training_inputs", ()), job.get("heldout_input")):
                if isinstance(item, Mapping):
                    paths.update(Path(item[key]) for key in ("cope_path", "varcope_path", "mask_path") if item.get(key))
            job_paths = ("group_mask_path", "zstat_path", "sidecar_path", "work_dir")
            paths.update(Path(job[key]) for key in job_paths if job.get(key))
            paths.update(Path(generated[key]) for key in ("mask_path", "sidecar_path") if generated.get(key))
            paths.update(Path(path) for path in generated.get("source_mask_paths", ()))
            paths.update(Path(path) for path in action.metadata.get("coverage_masks", {}).values())
    return paths


def _input_locations(source: Path) -> set[Path]:
    """Allow one link only when the declared and final paths cover the entire route."""
    resolved = source.resolve()
    if source == resolved:
        return {source}
    for part in (*reversed(source.parents), source):
        if not part.is_symlink():
            continue
        target = part.readlink() / source.relative_to(part)
        via = part.parent / target
        # Leading ../ is safe. Backtracking after a directory can depend on
        # an intermediate entry that neither endpoint records.
        if any(a != ".." and b == ".." for a, b in pairwise(target.parts)) or any(
            path.is_symlink() for path in (via, *via.parents)
        ):
            raise RoiRuntimeOutputError(
                "Ambiguous link chain in an ROI build input. Use its actual path or one direct link."
            )
        break
    return {source, resolved}


def validate_build_destinations(
    actions: Sequence[Any], destinations: Iterable[Path], *, publication: bool = False,
) -> None:
    def refuse(path: Path, reason: str) -> None:
        location = "" if publication else f" {path}"
        raise RoiRuntimeOutputError(f"Unsafe ROI build destination{location}: {reason}. Choose a separate output path.")

    outputs = {}
    for path in destinations:
        if ".." in path.parts:
            refuse(path, "parent traversal")
        key = _path_key(path)
        if key in outputs:
            refuse(path, "duplicate destinations after case and Unicode normalization")
        outputs[key] = path
        _reject_symlink_ancestors(path, show_path=not publication)
        if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
            refuse(path, "symbolic link or extra hard links")

    inputs = set()
    for source in _sources(actions, publication):
        for location in _input_locations(source):
            key = _path_key(location)
            inputs.add(key)
            for candidate in (key, *key.parents):
                if candidate in outputs:
                    refuse(outputs[candidate], "overlaps a build input")
    for key, path in outputs.items():
        if any(parent in outputs or parent in inputs for parent in key.parents):
            refuse(path, "nested within another output or a build input")
