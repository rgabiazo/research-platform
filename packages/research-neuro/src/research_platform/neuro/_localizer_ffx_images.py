"""Localizer image checks loaded only for explicit execution."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .nifti import (
    _check_integer_codes,
    _read_image_values,
    _require_nibabel,
    _scaled_values,
    _validate_image_grid,
    make_nifti_like,
    save_nifti_image,
)


def read_mask(path: Path, *, reference: Any = None) -> tuple[Any, np.ndarray]:
    image, values = _read_image_values(path, reference=reference)
    if not np.all((values == 0) | (values == 1)) or not np.any(values):
        raise ValueError(f"Supply a nonempty binary mask: {path}.")
    if np.linalg.matrix_rank(image.affine[:3, :3]) < 3:
        raise ValueError(f"Mask affine must be invertible: {path}.")
    return image, values == 1


def check_mask(path: Path, reference: Any, support: np.ndarray) -> None:
    _, other = read_mask(path, reference=reference)
    if not np.array_equal(other, support):
        raise ValueError(f"Mask support differs at {path}. Supply identical masks on a common grid.")


def estimate(path: Path, reference: Any, support: np.ndarray, *, variance: bool) -> np.ndarray:
    _, data = _read_image_values(path, reference=reference, mask=support)
    if not np.isfinite(data).all() or (variance and (data <= 0).any()):
        requirement = "positive finite VARCOPE" if variance else "finite COPE"
        raise ValueError(f"Expected {requirement} on common mask support: {path}.")
    return data


def check_stack(
    path: Path, sources: Sequence[str], reference: Any, support: np.ndarray, *, variance: bool,
) -> None:
    """Compare each volume with its run on the shared mask, in merge order."""
    image = _require_nibabel().load(path, keep_file_open=True)
    _validate_image_grid(reference, image)
    shape = tuple(image.shape)
    count = len(sources)
    single = count == 1 and shape == tuple(reference.shape)
    if not single and shape != (*reference.shape, count):
        raise ValueError(f"Expected {count} merged 3D volumes: {path}.")
    proxy = image.dataobj
    if proxy.dtype.kind not in "biuf":
        raise ValueError(f"Expected real scalar merged volumes: {path}.")

    # Stream ordinary compressed stacks. Scaled storage needs the native
    # codes before decoding to guard against cancellation and rounding.
    slope, offset = float(proxy.slope), float(proxy.inter)
    scaled = slope != 1 or offset != 0
    raw = proxy.get_unscaled() if scaled else proxy
    for index, source in enumerate(sources):
        values = np.asarray(raw if single else raw[..., index])[support]
        if values.dtype.kind in "iu":
            _check_integer_codes(values, slope, offset, str(path))
        if scaled:
            values = _scaled_values(values, slope, offset, str(path))
        expected = estimate(Path(source), reference, support, variance=variance)
        if not np.array_equal(values, expected):
            raise ValueError(f"Merged volume {index + 1} of {path} differs from {source} on mask support.")


def write_mask(path: Path, reference: Any, support: np.ndarray) -> None:
    image = make_nifti_like(reference, support, dtype=np.uint8)
    save_nifti_image(image, path)
    check_mask(path, reference, support)
