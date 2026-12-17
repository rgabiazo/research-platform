"""Eligibility and sampling evidence for managed Featquery conversion."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from itertools import combinations
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from research_platform.neuro.nifti import (
    _RawImage, _image_values, _raw_image, _single_file_nifti, _validate_image_grid,
    _validate_real_image, load_nifti_image,
)
from research_platform.neuro.roi_masks import validate_binary_mask
from research_platform.utils.hashing import file_sha256

from ._psc import _feat_inputs
from .featquery import _FSL_SUFFIXES, _nifti_input, FeatqueryReport


def _check_image(image: Any, path: Path) -> None:
    _validate_real_image(image, label=str(path))
    if not _single_file_nifti(image) or image.get_data_dtype().itemsize > 8:
        raise ValueError(f"Select a single-file NIfTI of at most 64 bits per voxel for {path}.")
    if not (image.header["sform_code"] or image.header["qform_code"]):
        raise ValueError(f"Provide a coded sform or qform for {path}.")


def _check_registration(folder: Path, shape: tuple[int, ...]) -> None:
    # The reference script can infer another mask space by dimensions alone.
    marker = folder / "design.lev"
    if marker.is_symlink() or (marker.exists() and not marker.is_file()):
        raise ValueError("Use a regular design.lev file without symbolic links.")
    if marker.is_file():
        return
    reg = folder / "reg"
    if reg.is_symlink():
        raise ValueError(f"Cannot verify Featquery registration references through {reg}.")
    if not reg.exists():
        return
    for name in ("standard", "highres"):
        stem = reg / name
        candidates = (reg / (name + suffix) for suffix in ("", *_FSL_SUFFIXES))
        if not any(path.exists() or path.is_symlink() for path in candidates):
            continue
        reference = load_nifti_image(_nifti_input(stem))
        if reference.shape[:3] == shape:
            raise ValueError(
                f"{stem} matches mask dimensions. Featquery may transform the mask. "
                "Check alignment and consider native PSC on an explicitly matched grid."
            )


def prepare(
    metadata: Mapping[str, Any], mask_path: Path, effect: Any, roi: Any, selected: np.ndarray,
    *, operands: dict[Path, _RawImage] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Check selected voxels without calculating or predicting FSL percentages."""
    folder = Path(metadata["feat_dir"])
    run = metadata["level"] == "run"
    evidence = _feat_inputs(
        folder, level="run" if run else "fixed_effects", cope=int(metadata["cope"]),
        local_cope=int(metadata["local_cope"]), external_image=metadata["value_image"],
    )
    height, lower = evidence["height"], evidence["mean_run_height"]
    factor = 100.0 * height * (lower if lower is not None else 1.0)
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("The Featquery height product is not representable. Check design.con and design.lcon.")
    _check_registration(folder, roi.shape)
    baseline = Path(evidence["baseline"])
    estimate = Path(evidence["estimate"])
    if mask_path.samefile(baseline):
        raise ValueError("Use a separate ROI mask and mean_func baseline.")
    signal = load_nifti_image(baseline)
    for path, image in ((estimate, effect), (baseline, signal), (mask_path, roi)):
        if path.stat().st_nlink != 1:
            raise ValueError(f"Use independent PSC files without hard links: {path}.")
        _check_image(image, path)
    for left, right in combinations((effect, signal, roi), 2):
        _validate_image_grid(left, right)
    if operands is not None and operands.keys() != {estimate, baseline}:
        operands.clear()

    def selected_values(path: Path, image: Any, label: str) -> np.ndarray:
        if operands is not None:
            if path not in operands:
                operands[path] = _raw_image(image, label=label)
            image = operands[path]
        return _image_values(image, label=label, mask=selected)

    cope = selected_values(estimate, effect, "PSC COPE")
    denominator = selected_values(baseline, signal, "PSC mean_func")
    if not cope.size or not np.isfinite(cope).all():
        raise ValueError("Managed PSC requires a finite COPE throughout a nonempty mask.")
    if not np.isfinite(denominator).all() or not (denominator > 0).all():
        raise ValueError("Managed PSC requires a finite positive mean_func throughout the mask.")
    qc = {
        "support_sha256": sha256(np.ascontiguousarray(selected)).hexdigest(),
        "value_image": str(estimate.relative_to(folder)),
        "psc_baseline": baseline.name,
        "psc_height": height,
        "psc_mean_run_height": lower,
        "design_evidence": evidence["design_evidence"],
        "level": metadata["level"],
        "level_source": metadata["level_source"],
        "nonzero_cope_voxel_count": int(np.count_nonzero(cope)),
    }
    return qc, {
        "shape": effect.shape,
        "nonnegative": bool(cope.min() >= 0),
        "nonpositive": bool(cope.max() <= 0),
    }


def returned_mask(directory: Path) -> Path:
    path = _nifti_input(directory / "mask")
    if path.stat().st_nlink != 1:
        raise ValueError("The returned Featquery mask must be an independent file.")
    return path


def check_sample(directory: Path, mask_path: Path, metadata: Mapping[str, Any]) -> dict[str, str]:
    path = returned_mask(directory)
    digest = file_sha256(path)
    image = load_nifti_image(path)
    _check_image(image, path)
    evidence = metadata["psc"]
    folder = Path(metadata["feat_dir"])
    for reference in (mask_path, folder / evidence["value_image"], folder / evidence["psc_baseline"]):
        _validate_image_grid(load_nifti_image(_nifti_input(reference)), image)
    selected = validate_binary_mask(_image_values(image, label="returned mask"))
    if sha256(np.ascontiguousarray(selected)).hexdigest() != evidence["support_sha256"]:
        raise ValueError("The returned Featquery mask differs from the supplied binary support.")
    return {"returned_mask": path.name, "returned_mask_sha256": digest}


def check_report(report: FeatqueryReport, metadata: Mapping[str, Any]) -> FeatqueryReport:
    count = report.roi_voxel_count
    support = metadata["source_mask_voxel_count"]
    nonzero = metadata["psc"]["nonzero_cope_voxel_count"]
    if not report.usable:
        return replace(report, mean_psc=None)
    checks = metadata["psc_checks"]
    voxel = report.max_voxel_coordinate
    # Positional extrema bound the mean, median and percentiles, but not the SD.
    values = report._psc_range or (report.mean_psc, report.median_psc or 0.0)
    if count not in (support, nonzero):
        reason = f"Reported count {count} disagrees with mask support {support} and nonzero COPE count {nonzero}."
    elif voxel is not None and any(i >= n for i, n in zip(voxel, checks["shape"], strict=True)):
        reason = "The maximum voxel coordinate is outside the selected COPE grid."
    elif nonzero == 0 and (report.all_intensities_zero is False or report.mean_psc or report.median_psc):
        reason = "Nonzero report statistics disagree with the all-zero COPE in the verified mask."
    elif (checks["nonnegative"] and min(values) < 0) or (checks["nonpositive"] and max(values) > 0):
        reason = "Reported PSC statistics have a sign inconsistent with the selected COPE values."
    else:
        return report
    return replace(report, mean_psc=None, qc_flags=("ambiguous_report_values",), warnings=(*report.warnings, reason))
