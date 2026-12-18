"""Read aligned NIfTI inputs for voxelwise percent signal change."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any
import zlib

import nibabel as nib

from ._local_files import _require_fresh_output, _require_separate_output, _write_optional_output
from .fsl._psc import _feat_inputs
from .fsl.featquery import _FSL_SUFFIXES, _image_stem
from .nifti import _image_values, _raw_image, _validate_image_grid, _validate_real_image, load_nifti_image
from .psc import PercentSignalChangeResult, _validate_settings, compute_percent_signal_change
from .roi_masks import validate_binary_mask


def _path(value: str | Path | None, role: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip() or not str(value).isprintable():
        raise ValueError(f"Supply a local path for {role}.")
    return Path(value)


def _image_path(value: str | Path | None, role: str) -> Path:
    path = _path(value, role)
    suffixes = (".nii", ".nii.gz")
    if not str(value).endswith(suffixes) or not path.name.endswith(suffixes):
        raise ValueError(f"Use a single-file .nii or .nii.gz image for {role}.")
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"Expected a separate regular file without links for {role}: {path}.")
    return path.resolve(strict=True)


def _open_image(path: Path) -> Any:
    try:
        image = load_nifti_image(path)
    except (
        OSError, EOFError, ValueError, zlib.error, nib.filebasedimages.ImageFileError,
        nib.spatialimages.HeaderDataError, nib.spatialimages.HeaderTypeError,
    ) as exc:
        raise ValueError(f"Could not read NIfTI header {path}: {exc}") from exc
    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError(f"Use a single-file NIfTI image for {path}.")
    _validate_real_image(image, label=str(path))
    if min(image.shape) < 1 or image.get_data_dtype().itemsize > 8:
        raise ValueError(f"Provide nonempty spatial axes and at most 64-bit values for {path}.")
    if not (image.header["sform_code"] or image.header["qform_code"]):
        raise ValueError(f"Provide a coded sform or qform for {path}.")
    return image


def _image_candidates(image: Path) -> tuple[Path, ...]:
    stem = _image_stem(image)
    return tuple(Path(f"{stem}{suffix}") for suffix in ("", *_FSL_SUFFIXES))


def _check_output(path: str | Path, images: dict[str, Path], feat_dir: str | None) -> Path:
    target = _path(path, "output_path").absolute()
    if target.suffix != ".json" or not str(path).endswith(".json"):
        raise ValueError("Choose a new output file ending in .json.")
    _require_fresh_output(target)
    reserved = [Path(feat_dir)] if feat_dir else []
    for image in images.values():
        reserved.extend(_image_candidates(image))
    _require_separate_output(target, reserved)
    return target


def compute_psc_from_files(
    *,
    mask: str | Path,
    level: str,
    estimate: str | Path | None = None,
    baseline: str | Path | None = None,
    contrast_id: str | None = None,
    scaling: str | None = None,
    height: float | None = None,
    mean_run_height: float | None = None,
    feat_dir: str | Path | None = None,
    cope: int | None = None,
    local_cope: int | None = None,
    invalid_voxels: str = "fail",
    plan_only: bool = False,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Summarize a fitted contrast in one aligned binary mask.

    Supply explicit estimate, baseline, contrast_id and scaling, or a FEAT
    directory and source COPE index. Specify the local COPE for renamed or
    multi-contrast fixed-effects designs. Verify model, units, correspondence
    and interpretation independently. Planning reads headers and metadata.
    Only a usable result can create a requested new local JSON file.
    """
    if type(plan_only) is not bool:
        raise ValueError("plan_only must be a boolean.")
    evidence: dict[str, Any] = {"source": "explicit"}
    if feat_dir is not None:
        if any(v is not None for v in (estimate, baseline, scaling, height, mean_run_height)):
            raise ValueError("Use either feat_dir and cope or explicit files and scaling.")
        evidence = _feat_inputs(
            _path(feat_dir, "feat_dir"), level=level, cope=cope, local_cope=local_cope,
        )
        evidence["source"] = "feat"
        estimate, baseline = evidence["estimate"], evidence["baseline"]
        height, mean_run_height = evidence["height"], evidence["mean_run_height"]
        scaling = "height" if level == "run" else "fixed_heights"
        if contrast_id is None:
            contrast_id = f"cope{cope}"
            if level == "fixed_effects":
                contrast_id += f"_local{evidence['local_cope']}"
    elif cope is not None or local_cope is not None:
        raise ValueError("COPE indices require feat_dir.")

    settings = _validate_settings(
        contrast_id, level, scaling, height, mean_run_height, invalid_voxels,
    )
    paths = {
        "estimate": _image_path(estimate, "estimate"),
        "baseline": _image_path(baseline, "baseline"),
        "mask": _image_path(mask, "mask"),
    }
    if any(a.samefile(b) for a, b in combinations(paths.values(), 2)):
        raise ValueError("Use distinct files for estimate, baseline and mask.")
    effect = _open_image(paths["estimate"])
    signal = _open_image(paths["baseline"])
    roi = _open_image(paths["mask"])
    units = _validate_image_grid(effect, signal)
    _validate_image_grid(effect, roi)
    _validate_image_grid(signal, roi)
    evidence.update({k: str(v) for k, v in paths.items()})
    evidence.update(shape=list(effect.shape), affine=effect.affine.tolist(), spatial_units=units)
    output = None
    if output_path is not None:
        output = _check_output(output_path, paths, evidence.get("feat_dir"))
        evidence["output"] = str(output)
    if plan_only:
        deferred = ["binary_mask", "voxel_values", "support", "percent_signal_change"]
        if output is not None:
            deferred.append("output_creation")
        return {**evidence, **settings, "status": "planned", "deferred_checks": deferred}

    result = _measure(effect, signal, roi, settings)
    summary = {**evidence, **result.to_dict()}
    if result.mean_psc is None:
        summary.pop("output", None)
    else:
        _write_optional_output(summary, output)
    return summary


def _measure(
    effect: Any, signal: Any, roi: Any, settings: dict[str, Any],
) -> PercentSignalChangeResult:
    selected = validate_binary_mask(_image_values(roi, label="mask"), allow_empty=True)
    return compute_percent_signal_change(
        _image_values(effect, label="estimate", mask=selected),
        _image_values(signal, label="baseline", mask=selected),
        **settings,
    )


def _measure_managed(plan: dict[str, Any], operands: dict[Path, Any]) -> dict[str, Any]:
    """Measure a freshly grid-checked target with one pair of native-width arrays."""
    for role in ("estimate", "baseline"):
        path = Path(plan[role])
        if path not in operands:
            operands[path] = _raw_image(_open_image(path), label=role)
    settings = {key: plan[key] for key in (
        "contrast_id", "level", "scaling", "height", "mean_run_height", "invalid_voxels",
    )}
    result = _measure(
        operands[Path(plan["estimate"])], operands[Path(plan["baseline"])],
        _open_image(Path(plan["mask"])), settings,
    )
    summary = {**plan, **result.to_dict()}
    del summary["deferred_checks"]
    return summary
