"""Check managed extraction destinations against the complete input and output set."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re
from typing import Any, TYPE_CHECKING

from ._roi_runtime_outputs import RoiRuntimeOutput, RoiRuntimeOutputError, _path_key as _key, _reject_symlink_ancestors
from .fsl import featquery
from ._roi_native_psc import input_paths as native_inputs

if TYPE_CHECKING:
    from .roi_execution import RoiExtractionPlan


def _refuse(path: Path, reason: str) -> None:
    raise RoiRuntimeOutputError(f"Unsafe ROI extraction destination {path}: {reason}. Choose a fresh destination.")


def _protected_feat_path(path: Path, feat_dirs: set[Path]) -> bool:
    if path.name.endswith((".feat", ".gfeat")):
        return True
    for parent in path.parents:
        if parent in feat_dirs:
            first = path.relative_to(parent).parts[0]
            return (
                first in {"stats", "reg", "logs", "reg_standard", "tsplot", "mc", "custom_timing_files"}
                or first.split(".")[0] in {"design", "mean_func", "filtered_func_data", "mask", "example_func"}
                or first.endswith((".feat", ".gfeat"))
            )
        if parent.name.endswith((".feat", ".gfeat")):
            return True
    return False


def extraction_inputs(actions: Sequence[Any], skipped: Sequence[Path] = ()) -> set[Path]:
    """Protect scientific inputs and external reports across all targets."""
    from research_platform.bids.roi import build_roi_sidecar_path

    paths = set(skipped)
    for action in actions:
        if getattr(action, "backend", None) == "native_psc":
            paths.update(native_inputs(action).values())
        mask = getattr(action, "mask_path", None)
        if mask:
            paths.update((Path(mask), build_roi_sidecar_path(Path(mask))))
        image = getattr(action, "value_map_path", None)
        if image:
            paths.add(Path(image))
        for name in ("feat_dir", "featquery_output_dir", "report_path"):
            raw = action.metadata.get(name)
            if raw:
                paths.add(Path(raw))
    return paths


def validate_destinations(
    plan: RoiExtractionPlan, outputs: Sequence[RoiRuntimeOutput], *, existing_output: str,
) -> None:
    destinations = {_key(output.destination): output for output in outputs}
    if len(destinations) != len(outputs):
        raise RoiRuntimeOutputError(
            "Duplicate ROI extraction destinations after case and Unicode normalization. Choose distinct paths."
        )

    inputs = set()
    queries = {}
    feat_dirs = set()
    fsl_inputs = set()
    native_images = set()
    native_roots = set()
    for action in plan.actions:
        inputs.update((action.value_map_path, action.mask_path))
        if action.backend == "native_psc":
            paths = native_inputs(action)
            inputs.update(paths.values())
            native_images.update(paths[k] for k in ("estimate", "baseline", "mask"))
            if "feat_dir" in paths:
                native_roots.add(_key(paths["feat_dir"]))
        if action.backend == "fsl_featquery":
            fsl_inputs.update((action.value_map_path, action.mask_path))
            queries[Path(action.metadata["featquery_output_dir"])] = action

    inputs.update(item.sidecar for item in plan._featquery_inputs if item.mask in fsl_inputs)
    for source in inputs:
        _reject_symlink_ancestors(source)
        if source.is_symlink():
            raise RoiRuntimeOutputError(f"ROI extraction input is a symbolic link: {source}. Use its actual path.")

    if native_images:
        from .psc_files import _image_candidates

        for image in native_images:
            for candidate in _image_candidates(image):
                # Siblings share the canonical image's protected parents.
                # Only a link can introduce a different set of ancestors.
                native_roots.add(_key(candidate))
                if candidate.is_symlink():
                    resolved = candidate.resolve()
                    native_roots.add(_key(resolved))
                    inputs.add(resolved)

    # Check location only for skipped rows. Some of their files may be absent.
    for item in plan._featquery_inputs:
        feat_dirs.add(_key(item.feat_dir))
        inputs.update(item)
    for source in inputs:
        key = _key(source)
        for candidate in (key, *key.parents):
            if candidate in destinations:
                _refuse(destinations[candidate].destination, f"overlaps input {source}")
    selected = {path: featquery._nifti_input(path) for path in fsl_inputs}
    for source in {path for item in plan._featquery_inputs for path in (item.image, item.mask)}:
        stem = featquery._image_stem(_key(source))
        for suffix in ("", *featquery._FSL_SUFFIXES):
            candidate = Path(f"{stem}{suffix}")
            if candidate in destinations:
                _refuse(destinations[candidate].destination, f"conflicts with the image name for {source}")

    for key, output in destinations.items():
        path = output.destination
        if key in native_roots or any(parent in native_roots for parent in key.parents):
            _refuse(path, "reserved native PSC input location")
        if any(parent in destinations for parent in key.parents):
            _refuse(path, "nested extraction outputs")
        if _protected_feat_path(key, feat_dirs):
            _refuse(path, "reserved FEAT location")
        _reject_symlink_ancestors(path)
        if path.is_symlink():
            _refuse(path, "symbolic link")
        if output.kind == "file":
            if key.suffix not in {".csv", ".tsv"}:
                _refuse(path, "expected a .csv or .tsv table")
            if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
                _refuse(path, "expected a regular file without extra hard links")
        else:
            action = queries[path]
            image = selected[action.value_map_path]
            if image.samefile(selected[action.mask_path]):
                raise RoiRuntimeOutputError(f"Choose a separate ROI mask for {image}.")
            if existing_output == "replace" and path.is_dir() and any(path.iterdir()):
                _check_prior_report(path, image)


def _check_prior_report(directory: Path, image: Path) -> None:
    """Recognize a previous result without inferring directory ownership."""
    try:
        path = directory / "report.txt"
        text = featquery._report_bytes(path).decode("utf-8")
        positional = text.lstrip().startswith(("1", "stats/", "cope"))
        report = featquery._parse_report(
            text, report_path=path, required_metrics=(),
            expected_image=str(image.relative_to(directory.parent)) if positional else None,
        )
        if report.stats_image or (report.usable and report.mean_psc is not None):
            return
        if report.usable and report.mean_cope is not None:
            if report.roi_voxel_count is not None or re.search(r"^\s*mean[ \t_]+cope\b", text, re.I | re.M):
                return
    except (OSError, ValueError):
        pass
    _refuse(directory, "nonempty directory without a recognizable matching featquery report.txt")
