
"""NIfTI IO and geometry helpers for generic ROI workflows."""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
from typing import Any, Literal, NamedTuple
import zlib

import numpy as np

try:  # Keep config-only imports independent from the image runtime.
    import nibabel as nib
except ImportError:  # pragma: no cover - exercised only in minimal installs.
    nib = None  # type: ignore[assignment]


RoundMode = Literal["nearest", "floor", "ceil"]


class NiftiDependencyError(RuntimeError):
    """Raised when a NIfTI helper is used without nibabel installed."""


class GeometryMismatchError(ValueError):
    """Raised when NIfTI images do not share compatible geometry."""


def _single_file_nifti(image: Any) -> bool:
    return nib is not None and isinstance(image, (nib.Nifti1Image, nib.Nifti2Image))


def load_nifti_image(path: str | Path) -> Any:
    """Load a NIfTI image from disk using nibabel."""

    backend = _require_nibabel()
    try:
        image = backend.load(str(path))
    except OverflowError as exc:
        raise ValueError(f"Out-of-range image header value in {path}.") from exc
    if _single_file_nifti(image):
        # NiBabel normalizes these fields on the loaded image. Inspect only
        # the fixed header bytes, leaving extensions and voxel data alone.
        cls = image.header_class
        with image.file_map["image"].get_prepare_fileobj(mode="rb") as source:
            header = cls(source.read(cls.sizeof_hdr), check=False)
        if header["magic"] != cls.single_magic:
            raise ValueError(f"Expected single-file NIfTI magic for {path}.")
        if math.isinf(float(header["scl_slope"])):
            raise ValueError(f"Infinite NIfTI scaling slope in {path}.")
        offset = float(header["vox_offset"])
        if not offset.is_integer() or offset < cls.single_vox_offset:
            raise ValueError(f"Invalid single-file NIfTI voxel offset in {path}.")
    return image


def save_nifti_image(image: Any, path: str | Path) -> Path:
    """Save a NIfTI image to disk, creating parent directories as needed."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _require_nibabel().save(image, str(output_path))
    return output_path


def spatial_shape(image: Any) -> tuple[int, int, int]:
    """Return the first three dimensions of a NIfTI-like image."""

    shape = tuple(int(value) for value in image.shape)
    if len(shape) < 3:
        raise ValueError("NIfTI image must have at least three spatial dimensions.")
    return shape[:3]


def affine_matrix(image_or_affine: Any) -> np.ndarray:
    """Return a 4x4 affine matrix from an image or matrix-like object."""

    affine = getattr(image_or_affine, "affine", image_or_affine)
    matrix = np.asarray(affine, dtype=float)
    if matrix.shape != (4, 4):
        raise ValueError("Affine must be a 4x4 matrix.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Affine must contain only finite values.")
    return matrix


def validate_compatible_geometry(
    reference_image: Any,
    other_image: Any,
    *,
    check_shape: bool = True,
    check_affine: bool = True,
    atol: float = 1e-5,
) -> None:
    """Raise if two images do not share compatible spatial shape and affine."""

    if check_shape and spatial_shape(reference_image) != spatial_shape(other_image):
        raise GeometryMismatchError(
            f"Spatial shapes differ: {spatial_shape(reference_image)} != {spatial_shape(other_image)}."
        )
    if check_affine and not np.allclose(
        affine_matrix(reference_image),
        affine_matrix(other_image),
        rtol=0.0,
        atol=atol,
    ):
        raise GeometryMismatchError("Affine matrices differ beyond tolerance.")


def _handedness(affine: np.ndarray, label: str) -> float:
    linear = affine[:3, :3]
    try:
        if np.linalg.matrix_rank(linear) == 3:
            sign, _ = np.linalg.slogdet(linear)
            if sign in (-1, 1):
                return float(sign)
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        raise GeometryMismatchError(f"Cannot determine {label} handedness.") from exc
    raise GeometryMismatchError(f"{label} is numerically singular. Check all three spatial axes.")


def _image_grid(image: Any) -> tuple[np.ndarray, float, str]:
    try:
        selected = affine_matrix(image)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometryMismatchError(f"Invalid selected affine: {exc}") from exc
    sign = _handedness(selected, "Selected affine")
    header = getattr(image, "header", None)
    if header is None:
        return selected, sign, "unknown"
    try:
        unit = header.get_xyzt_units()[0]
    except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise GeometryMismatchError("Invalid NIfTI spatial units.") from exc

    backend = _require_nibabel()
    for name in ("sform", "qform"):
        try:
            form, _ = getattr(header, f"get_{name}")(coded=True)
            if form is None or np.array_equal(form, selected):
                continue
            matrix = affine_matrix(form)
        except (
            AttributeError, KeyError, IndexError, TypeError, ValueError, ArithmeticError,
            backend.spatialimages.HeaderDataError, backend.spatialimages.HeaderTypeError,
        ) as exc:
            raise GeometryMismatchError(f"Invalid coded NIfTI {name}: {exc}") from exc
        if _handedness(matrix, name) != sign:
            raise GeometryMismatchError(f"Coded {name} and selected affine have opposite handedness.")
    return selected, sign, unit


def _validate_image_grid(reference: Any, other: Any) -> str:
    """Check orientation and alignment over the full extraction grid."""
    validate_compatible_geometry(reference, other, check_affine=False)
    first, sign, unit = _image_grid(reference)
    if reference is other:
        return unit
    second, other_sign, other_unit = _image_grid(other)
    if unit != other_unit:
        raise GeometryMismatchError("NIfTI spatial units differ.")
    if sign != other_sign:
        raise GeometryMismatchError("Selected affines have opposite handedness.")
    if np.array_equal(first, second):
        return unit
    with np.errstate(over="ignore"):
        if not np.allclose(first, second, rtol=0.0, atol=1e-5):
            raise GeometryMismatchError("Affine matrices differ beyond tolerance.")

    # For each axis, the worst absolute displacement over the voxel boundaries
    # [-0.5, n-0.5] is the absolute center displacement plus the projected radii.
    radius = np.asarray(spatial_shape(reference)) / 2
    center = radius - 0.5
    for source, target in ((first, second), (second, first)):
        try:
            shift = np.linalg.solve(source[:3, :3], target[:3] - source[:3])
            linear = shift[:, :3]
            maximum = np.abs(linear @ center + shift[:, 3]) + np.abs(linear) @ radius
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            raise GeometryMismatchError("Cannot determine voxel displacement between grids.") from exc
        if not np.all(maximum <= 0.01):
            raise GeometryMismatchError("Grid displacement exceeds 0.01 voxel along a spatial axis.")
    return unit


def _validate_real_image(image: Any, *, label: str) -> None:
    if len(image.shape) != 3:
        raise ValueError(f"{label} must be a 3D image.")
    dtype = getattr(getattr(image, "dataobj", None), "dtype", None)
    if dtype is None and hasattr(image, "get_data_dtype"):
        dtype = image.get_data_dtype()
    if dtype is not None and np.dtype(dtype).kind not in "biuf":
        raise ValueError(f"{label} must contain real scalar values.")


def _check_integer_codes(values: np.ndarray, slope: float, offset: float, label: str) -> None:
    wide = values.dtype.itemsize >= 8
    if not (wide or offset):
        return
    magnitude = max(abs(int(values.min())), abs(int(values.max())))
    if magnitude > 2**53:
        raise ValueError(f"{label} contains integers outside the exact binary64 range ±2^53.")

    # Bound significand width before multiplication. For narrower codes,
    # ordinary rounding matters here only if the offset can amplify it.
    numerator = abs(slope.as_integer_ratio()[0])
    odd_part = numerator // (numerator & -numerator)
    if magnitude * odd_part <= 2**53:
        return
    if not wide:
        cancellation = -offset / slope
        lo, hi = sorted((cancellation / 2, cancellation * 2))
        if not np.any((values >= lo) & (values <= hi)):
            return
    raise ValueError(f"{label} integer scaling exceeds binary64 precision before the offset.")


def _scaling_ratio(slope: float, offset: float) -> tuple[int, int, int]:
    """Express the stored slope and offset over one common denominator."""
    a, b = slope.as_integer_ratio()
    c, d = offset.as_integer_ratio()
    return a * d, c * b, b * d


def _check_integer_offset(
    raw: np.ndarray, decoded: np.ndarray, slope: float, offset: float, label: str,
) -> None:
    spacing = math.ulp(max(abs(float(decoded.min())), abs(float(decoded.max()))))
    step = abs(slope)
    if spacing > step:
        raise ValueError(f"{label} scaling loses binary64 precision. Check the stored slope and offset.")
    # At this spacing, rounding the sum consumes at most half the error
    # budget. Checked wide products are exact and narrower codes use at most 32 bits.
    if spacing * 2**20 <= step:
        return
    if raw.itemsize == 8 and slope % spacing == 0 and offset % spacing == 0:
        return

    # Compare actual error in stored steps without rounding the threshold.
    multiplier, intercept, denominator = _scaling_ratio(slope, offset)
    for code, value in zip(raw.flat, decoded.flat, strict=True):
        n, m = float(value).as_integer_ratio()
        error = n * denominator - (int(code) * multiplier + intercept) * m
        if abs(error) * 2**20 > abs(multiplier) * m:
            raise ValueError(
                f"{label} binary64 rounding exceeds 2^-20 of one integer step. "
                "Check the stored slope and offset."
            )


def _scaled_values(raw: np.ndarray, slope: float, offset: float, label: str) -> np.ndarray:
    message = f"{label} scaling loses binary64 precision. Check the stored slope and offset."
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        decoded = np.multiply(raw, slope, dtype=np.float64)
        if offset:
            decoded += offset
        if np.any((decoded == offset) & (raw != 0)):
            raise ValueError(message)
        if not offset:
            if np.any(np.isfinite(raw) & ~np.isfinite(decoded)):
                raise ValueError(message)
            return decoded

        # Recheck the upper range, including overflowing products that a
        # subsequent offset can bring back into range.
        limits = np.finfo(np.float64)
        refine = (decoded >= limits.max / 2) | (decoded <= -limits.max / 2)
        # Cancellation can amplify product rounding. Two binary32 operands
        # multiply exactly in binary64 and integer products are checked separately.
        if raw.dtype.kind == "f" and (raw.itemsize > 4 or float(np.float32(slope)) != slope):
            threshold = max(abs(offset) / 2, limits.tiny)
            refine |= (decoded >= -threshold) & (decoded <= threshold)
        refine &= np.isfinite(raw)

    if np.any(refine):
        # Combine stored ratios over a common denominator and round only once.
        multiplier, intercept, denominator = _scaling_ratio(slope, offset)
        codes, output = raw.flat, decoded.flat
        for index in np.flatnonzero(refine):
            n, m = float(codes[index]).as_integer_ratio()
            numerator = n * multiplier + m * intercept
            try:
                value = numerator / (m * denominator)
            except OverflowError as exc:
                raise ValueError(message) from exc
            if numerator and (output[index] == 0 or value == 0):
                raise ValueError(message)
            if n and value == offset:
                raise ValueError(message)
            output[index] = value

    if raw.dtype.kind in "iu":
        _check_integer_offset(raw, decoded, slope, offset, label)
    return decoded


class _RawImage(NamedTuple):
    values: np.ndarray
    slope: float
    offset: float


def _raw_image(image: Any, *, label: str) -> _RawImage:
    """Read native-width voxels once, leaving scaling until after mask selection."""
    _validate_real_image(image, label=label)
    proxy = getattr(image, "dataobj", None)
    # Select before scaling to avoid caching a full float64 volume.
    slope, offset = 1.0, 0.0
    if hasattr(proxy, "get_unscaled"):
        # A caller may also supply an image loaded outside load_nifti_image.
        if _single_file_nifti(image) and proxy.offset < image.header_class.single_vox_offset:
            raise ValueError(f"{label} voxel offset overlaps the NIfTI header.")
        slope, offset = float(proxy.slope), float(proxy.inter)
    scaled = slope != 1 or offset != 0
    try:
        if proxy is None:
            proxy = image.get_fdata()
        values = np.asarray(proxy.get_unscaled() if scaled else proxy)
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"Could not read {label} voxel data. Check the image file.") from exc
    if values.dtype.kind not in "biuf" or values.shape != tuple(image.shape):
        raise ValueError(f"{label} must contain real scalar values on the declared grid.")
    return _RawImage(values, slope, offset)


def _image_values(image: Any, *, label: str, mask: np.ndarray | None = None) -> np.ndarray:
    """Decode selected intensities in C order or read a mask at native width."""
    values, slope, offset = image if isinstance(image, _RawImage) else _raw_image(image, label=label)
    if mask is not None:
        values = values[mask]
    if values.size and values.dtype.kind in "iu":
        _check_integer_codes(values, slope, offset, label)
    if values.size and (slope != 1 or offset != 0):
        values = _scaled_values(values, slope, offset, label)
    # Widening a signaling NaN leaves a missing value for the caller's QC.
    with np.errstate(invalid="ignore"):
        return values if mask is None else np.asarray(values, dtype=np.float64)


def _read_image_values(
    path: Path, *, reference: Any = None, mask: np.ndarray | None = None,
) -> tuple[Any, np.ndarray]:
    """Read a real 3D volume, optionally selecting voxels on a reference grid."""
    backend = _require_nibabel()
    try:
        image = load_nifti_image(path)
        _validate_image_grid(reference if reference is not None else image, image)
        return image, _image_values(image, label=str(path), mask=mask)
    except (
        OSError, EOFError, ValueError, zlib.error, backend.filebasedimages.ImageFileError,
        backend.spatialimages.HeaderDataError, backend.spatialimages.HeaderTypeError,
    ) as exc:
        raise ValueError(f"Could not read NIfTI image {path}: {exc}") from exc


def _affine_mm(image_or_affine: Any, *, require_origin: bool = True) -> np.ndarray:
    """Convert all three spatial rows for calculations only. Bare affines are in mm."""
    if not hasattr(image_or_affine, "affine"):
        matrix = affine_matrix(image_or_affine)
        _handedness(matrix, "Affine")
        return matrix
    matrix, _, unit = _image_grid(image_or_affine)
    scale = {"meter": 1000.0, "mm": 1.0, "micron": 0.001}.get(unit)
    if scale is None:
        raise GeometryMismatchError(
            "Physical ROI calculations require known spatial units. "
            "Verify the NIfTI header against the acquisition information."
        )
    if require_origin:
        header = image_or_affine.header
        if not (header["sform_code"] or header["qform_code"]):
            raise GeometryMismatchError("World coordinates require a coded NIfTI sform or qform.")
    result = matrix.copy()
    with np.errstate(over="ignore"):
        result[:3] *= scale
    if not np.all(np.isfinite(result)):
        raise GeometryMismatchError("Spatial coordinates exceed the millimeter range.")
    return result


def xyz_to_voxel(
    xyz_mm: Sequence[float],
    affine: Any,
    *,
    round_mode: RoundMode = "nearest",
    shape: Sequence[int] | None = None,
    clip: bool = False,
) -> tuple[int, int, int]:
    """Convert xyz millimeter coordinates into voxel indices."""

    xyz = _coordinate_array(xyz_mm, "xyz_mm")
    voxel_float = np.linalg.solve(_affine_mm(affine), np.array([*xyz, 1.0]))
    rounded = _round_voxel(voxel_float[:3], round_mode)
    if shape is not None:
        shape3 = _shape_tuple(shape)
        if clip:
            rounded = np.clip(rounded, [0, 0, 0], np.array(shape3) - 1)
        elif not _inside_shape(rounded, shape3):
            raise IndexError(f"Voxel index {tuple(int(value) for value in rounded)} is outside shape {shape3}.")
    return tuple(int(value) for value in rounded)


def voxel_to_xyz(voxel_index: Sequence[int], affine: Any) -> tuple[float, float, float]:
    """Convert voxel indices into xyz millimeter coordinates."""

    voxel = _coordinate_array(voxel_index, "voxel_index")
    xyz = _affine_mm(affine) @ np.array([*voxel, 1.0])
    return tuple(float(value) for value in xyz[:3])


def create_sphere_mask(
    shape: Sequence[int],
    affine: Any,
    center_xyz_mm: Sequence[float],
    radius_mm: float,
    *,
    include_boundary: bool = True,
) -> np.ndarray:
    """Create a 3D boolean mask containing voxel centers inside a sphere."""

    if not isinstance(include_boundary, bool):
        raise ValueError("include_boundary must be a boolean.")
    shape3 = _shape_tuple(shape)
    radius = _finite_number(radius_mm, "radius_mm")
    if radius <= 0:
        raise ValueError("radius_mm must be greater than zero.")

    center = _coordinate_array(center_xyz_mm, "center_xyz_mm")
    matrix = _affine_mm(affine)
    if hasattr(affine, "affine") and spatial_shape(affine) != shape3:
        raise GeometryMismatchError("Sphere shape must match the reference grid.")
    # Reuse the in-plane displacements instead of building full coordinate volumes.
    j = np.arange(shape3[1], dtype=float)[:, None]
    k = np.arange(shape3[2], dtype=float)
    plane = [row[1] * j + row[2] * k + (row[3] - c) for row, c in zip(matrix[:3], center)]
    tolerance = 1e-9 if include_boundary else -1e-9
    mask = np.empty(shape3, dtype=bool)
    for i in range(shape3[0]):
        x, y, z = (base + i * step for base, step in zip(plane, matrix[:3, 0]))
        mask[i] = np.hypot(np.hypot(x, y), z) <= radius + tolerance
    return mask


def count_voxels(mask: Any) -> int:
    """Count non-zero voxels in an array-like mask."""

    return int(np.count_nonzero(np.asarray(mask)))


def voxel_volume_mm3(image_or_affine: Any) -> float:
    """Return the voxel volume implied by an affine matrix, in cubic mm."""

    volume = float(abs(np.linalg.det(_affine_mm(image_or_affine, require_origin=False)[:3, :3])))
    if not 0 < volume < math.inf:
        raise GeometryMismatchError("Voxel volume is outside the representable range in cubic mm.")
    return volume


def image_geometry_metadata(image: Any, *, mask: Any | None = None) -> dict[str, Any]:
    """Return shape and voxel-volume metadata for an image and optional mask."""

    metadata: dict[str, Any] = {
        "shape": list(spatial_shape(image)),
        "voxel_volume_mm3": voxel_volume_mm3(image),
    }
    if mask is not None:
        voxel_count = count_voxels(mask)
        metadata["voxel_count"] = voxel_count
        metadata["volume_mm3"] = voxel_count * metadata["voxel_volume_mm3"]
    return metadata


def make_nifti_like(reference_image: Any, data: Any, *, dtype: Any | None = None) -> Any:
    """Create a NIfTI image with data using a reference image's affine/header."""

    nib_module = _require_nibabel()
    array = np.asarray(data)
    if array.shape[:3] != spatial_shape(reference_image):
        raise GeometryMismatchError(
            f"Data spatial shape {array.shape[:3]} does not match reference {spatial_shape(reference_image)}."
        )
    header = reference_image.header.copy()
    if dtype is not None:
        array = array.astype(dtype)
        header.set_data_dtype(np.dtype(dtype))
    version = nib_module.Nifti2Image if isinstance(reference_image, nib_module.Nifti2Image) else nib_module.Nifti1Image
    return version(array, affine_matrix(reference_image), header=header)


def _require_nibabel() -> Any:
    if nib is None:
        raise NiftiDependencyError("nibabel is required for NIfTI image IO helpers.")
    return nib


def _shape_tuple(shape: Sequence[int]) -> tuple[int, int, int]:
    if len(shape) != 3 or any(
        not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v <= 0 for v in shape
    ):
        raise ValueError("shape must contain three positive spatial dimensions.")
    return tuple(int(value) for value in shape)


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or np.iscomplexobj(value):
        raise ValueError(f"{label} must be a finite number.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number.")
    return number


def _coordinate_array(values: Sequence[float], label: str) -> np.ndarray:
    if isinstance(values, (str, bytes)) or np.shape(values) != (3,):
        raise ValueError(f"{label} must contain exactly three values.")
    return np.array([_finite_number(value, label) for value in values])


def _round_voxel(values: np.ndarray, round_mode: RoundMode) -> np.ndarray:
    if round_mode == "nearest":
        return np.rint(values).astype(int)
    if round_mode == "floor":
        return np.floor(values).astype(int)
    if round_mode == "ceil":
        return np.ceil(values).astype(int)
    raise ValueError("round_mode must be one of: nearest, floor, ceil.")


def _inside_shape(voxel_index: np.ndarray, shape: tuple[int, int, int]) -> bool:
    return bool(np.all(voxel_index >= 0) and np.all(voxel_index < np.asarray(shape)))
