"""Protect build inputs across all actions in a runtime or publication transaction."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ._roi_runtime_outputs import validate_output_paths


def build_inputs(actions: Sequence[Any], *, publication: bool = False) -> set[Path]:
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


def validate_build_destinations(actions: Sequence[Any], destinations: Iterable[Path]) -> None:
    validate_output_paths(build_inputs(actions), destinations)
