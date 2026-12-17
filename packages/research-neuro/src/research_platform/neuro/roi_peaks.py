"""Peak selection helpers for existing generic NIfTI statistical maps."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from research_platform.neuro.nifti import (
    _affine_mm,
    _finite_number,
    _image_values,
    _validate_image_grid,
    create_sphere_mask,
    spatial_shape,
    voxel_to_xyz,
)
from research_platform.neuro.roi_masks import validate_binary_mask


@dataclass(frozen=True)
class PeakSelection:
    """Selected peak from an existing statistical image."""

    voxel_index: tuple[int, int, int]
    coordinate_xyz_mm: tuple[float, float, float]
    value: float
    threshold: float | None
    fallback_status: str
    searched_voxel_count: int
    thresholded_voxel_count: int

    def provenance_fields(self) -> dict[str, Any]:
        """Return JSON-friendly provenance fields for ROI sidecars."""

        return {
            "selected_peak_voxel": list(self.voxel_index),
            "selected_peak_coordinate": [float(value) for value in self.coordinate_xyz_mm],
            "selected_peak_stat": float(self.value),
            "z_threshold": self.threshold,
            "fallback_status": self.fallback_status,
            "searched_voxel_count": self.searched_voxel_count,
            "thresholded_voxel_count": self.thresholded_voxel_count,
        }


def _peak_values(
    stat_image: Any, *, search_mask_image: Any, search_mask: Any,
    seed_xyz_mm: Sequence[float] | None, search_radius_mm: float | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode only the search region, before excluding nonfinite values."""
    domain = None
    if search_mask_image is not None:
        _validate_image_grid(stat_image, search_mask_image)
        values = _image_values(search_mask_image, label="search_mask_image")
        domain = validate_binary_mask(values, allow_empty=True, label="search_mask_image")
    if search_mask is not None:
        search = validate_binary_mask(search_mask, allow_empty=True, label="search_mask")
        if search.shape != spatial_shape(stat_image):
            raise ValueError("search_mask shape must match the statistical map.")
        domain = search if domain is None else domain & search
    if seed_xyz_mm is not None:
        if search_radius_mm is None:
            raise ValueError("search_radius_mm is required when seed_xyz_mm is supplied.")
        sphere = create_sphere_mask(spatial_shape(stat_image), stat_image, seed_xyz_mm, search_radius_mm)
        domain = sphere if domain is None else domain & sphere
    elif search_radius_mm is not None:
        raise ValueError("seed_xyz_mm is required when search_radius_mm is supplied.")
    if domain is not None and domain.all():
        domain = None
    return _image_values(stat_image, label="stat_image", mask=domain), domain


def select_peak_from_map(
    stat_image: Any,
    *,
    threshold: float | None = None,
    search_mask_image: Any | None = None,
    search_mask: Any | None = None,
    seed_xyz_mm: Sequence[float] | None = None,
    search_radius_mm: float | None = None,
    allow_below_threshold_fallback: bool = False,
    local_maxima: bool = True,
) -> PeakSelection:
    """Select the strongest local maximum from an existing statistical map."""

    if not isinstance(allow_below_threshold_fallback, bool) or not isinstance(local_maxima, bool):
        raise ValueError("allow_below_threshold_fallback and local_maxima must be boolean.")
    if threshold is not None:
        threshold = _finite_number(threshold, "threshold")
    affine = _affine_mm(stat_image)
    data, domain = _peak_values(
        stat_image, search_mask_image=search_mask_image, search_mask=search_mask,
        seed_xyz_mm=seed_xyz_mm, search_radius_mm=search_radius_mm,
    )
    origin = (0, 0, 0)
    if domain is not None:
        box = _active_box(domain)
        if box is None:
            raise ValueError("No voxels are available in the peak search domain.")
        origin = tuple(axis.start for axis in box)
        region = np.full(domain[box].shape, np.nan)
        region[domain[box]] = data
        data = region
    domain_mask = np.isfinite(data)

    searched_voxel_count = int(np.count_nonzero(domain_mask))
    if searched_voxel_count == 0:
        raise ValueError("No voxels are available in the peak search domain.")

    candidate_mask = _local_maxima_mask(data, domain_mask) if local_maxima else domain_mask
    if not np.any(candidate_mask):
        candidate_mask = domain_mask

    if threshold is None:
        selected_mask = candidate_mask
        thresholded_count = int(np.count_nonzero(candidate_mask))
        fallback_status = "not_applicable"
    else:
        thresholded_mask = candidate_mask & (data >= np.float64(threshold))
        thresholded_count = int(np.count_nonzero(thresholded_mask))
        if thresholded_count:
            selected_mask = thresholded_mask
            fallback_status = "thresholded"
        elif allow_below_threshold_fallback:
            selected_mask = candidate_mask
            fallback_status = "below_threshold_fallback"
        else:
            raise ValueError("No local maximum met the configured threshold.")

    local = _argmax_index(data, selected_mask)
    voxel_index = tuple(int(start + i) for start, i in zip(origin, local))
    return PeakSelection(
        voxel_index=voxel_index,
        coordinate_xyz_mm=voxel_to_xyz(voxel_index, affine),
        value=float(data[local]),
        threshold=float(threshold) if threshold is not None else None,
        fallback_status=fallback_status,
        searched_voxel_count=searched_voxel_count,
        thresholded_voxel_count=thresholded_count,
    )


def _active_box(domain_mask: np.ndarray) -> tuple[slice, ...] | None:
    bounds = []
    for axes in ((1, 2), (0, 2), (0, 1)):
        active = np.flatnonzero(domain_mask.any(axis=axes))
        if not active.size:
            return None
        bounds.append(slice(active[0], active[-1] + 1))
    return tuple(bounds)


def _local_maxima_mask(data: np.ndarray, domain_mask: np.ndarray) -> np.ndarray:
    maxima = np.zeros(domain_mask.shape, dtype=bool)
    box = _active_box(domain_mask)
    if box is None:
        return maxima
    # Three one-axis maxima give the full 3x3x3 neighborhood, including ties.
    work = np.where(domain_mask[box], data[box], -np.inf)
    for axis in range(3):
        lines = np.moveaxis(work, axis, 0)
        pairs = np.maximum(lines[1:], lines[:-1])
        np.maximum(lines[1:], pairs, out=lines[1:])
        np.maximum(lines[:-1], pairs, out=lines[:-1])
    maxima[box] = domain_mask[box] & (data[box] == work)
    return maxima


def _argmax_index(data: np.ndarray, mask: np.ndarray) -> tuple[int, int, int]:
    indices = np.argwhere(mask)
    if indices.size == 0:
        raise ValueError("Cannot select a peak from an empty mask.")
    values = data[tuple(indices.T)]
    selected = indices[int(np.argmax(values))]
    return tuple(int(value) for value in selected)
