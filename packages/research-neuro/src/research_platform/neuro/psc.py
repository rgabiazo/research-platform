"""Voxelwise percent signal change for a supplied fitted contrast."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, fields
from fractions import Fraction
from itertools import chain
import math
import sys
from typing import Any

import numpy as np


_BLOCK = 65_536
_NO_SIGNAL = -4096  # Below all nonzero binary64 exponent differences.
_LOW = 4 * sys.float_info.min
_HIGH = sys.float_info.max / 2


@dataclass(frozen=True, eq=False)
class PercentSignalChangeResult:
    """The input-shaped percentage map and a summary of its selected support."""

    voxel_psc: np.ndarray
    mean_psc: float | None
    mask_voxel_count: int
    valid_voxel_count: int
    invalid_voxel_count: int
    nonfinite_estimate_count: int
    nonfinite_baseline_count: int
    nonpositive_baseline_count: int
    status: str
    contrast_id: str
    level: str
    scaling: str
    height: float | None
    mean_run_height: float | None
    invalid_voxels: str
    units: str = "percent"
    algorithm: str = "voxelwise_psc_v1"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe summary without the potentially large voxel map."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name != "voxel_psc"}


def _label(value: str, name: str, choices: tuple[str, ...] = ()) -> str:
    if (
        not isinstance(value, str) or not value or not value.isprintable()
        or value.strip() != value or str(value) != value
    ):
        raise ValueError(f"{name} requires printable nonblank text without surrounding whitespace.")
    if choices and value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}.")
    return str(value)


def _check_number(value: object, name: str) -> None:
    if type(value) in (int, float) or (
        isinstance(value, np.generic) and value.dtype.kind in "iuf" and value.dtype.itemsize <= 8
    ):
        return
    raise ValueError(f"{name} requires real binary64-compatible numbers.")


def _check_sequence(values: list | tuple, name: str) -> None:
    # Check leaves before NumPy can promote a boolean or drop a nested mask.
    for value in values:
        if isinstance(value, (tuple, list)):
            _check_sequence(value, name)
        elif not (name == "mask" and isinstance(value, (bool, np.bool_))):
            _check_number(value, name)


def _scalar(value: object, name: str) -> float:
    if isinstance(value, (int, np.integer)) and abs(int(value)) > 2**53:
        raise ValueError(f"{name} integer exceeds the exact binary64 range.")
    return float(value)


def _height(value: object, name: str, required: bool) -> float | None:
    if not required:
        if value is not None:
            raise ValueError(f"{name} is incompatible with the declared scaling.")
        return None
    _check_number(value, name)
    number = _scalar(value, name)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be positive and finite.")
    return number


def _array(value: object, name: str) -> np.ndarray:
    if isinstance(value, np.ndarray):
        kinds = "biuf" if name == "mask" else "iuf"
        if np.ma.isMaskedArray(value) or value.dtype.kind not in kinds or value.dtype.itemsize > 8:
            raise ValueError(f"{name} requires an unmasked real numeric array of at most 64 bits.")
        array = np.asarray(value)
    elif isinstance(value, (tuple, list)):
        _check_sequence(value, name)
        array = np.asarray(value, dtype=object)
        if any(isinstance(item, (list, tuple)) for item in array.flat):
            raise ValueError(f"{name} must be rectangular.")
    else:
        raise ValueError(f"{name} must be an array or sequence.")
    if array.ndim == 0:
        raise ValueError(f"{name} cannot be scalar.")
    return array


def _selected(array: np.ndarray, mask: np.ndarray | None, name: str) -> np.ndarray:
    values = array.ravel() if mask is None else array[mask]
    if values.dtype.kind == "O":
        return np.fromiter((_scalar(v, name) for v in values), dtype=np.float64, count=values.size)
    if values.size and values.dtype.kind in "iu" and values.dtype.itemsize == 8:
        if int(values.min()) < -(2**53) or int(values.max()) > 2**53:
            raise ValueError(f"{name} integer exceeds the exact binary64 range.")
    return np.asarray(values, dtype=np.float64)


def _validate_settings(
    contrast_id: str | None, level: str, scaling: str | None, height: float | None,
    mean_run_height: float | None, invalid_voxels: str,
) -> dict[str, Any]:
    if contrast_id is None or scaling is None:
        raise ValueError("Specify contrast_id and scaling for the supplied estimate.")
    contrast_id = _label(contrast_id, "contrast_id")
    level = _label(level, "level", ("run", "fixed_effects"))
    scaling = _label(scaling, "scaling", ("signal", "height", "fixed_heights"))
    invalid_voxels = _label(invalid_voxels, "invalid_voxels", ("fail", "omit"))
    if scaling == "fixed_heights" and level != "fixed_effects":
        raise ValueError("fixed_heights requires fixed_effects.")
    height = _height(height, "height", scaling != "signal")
    mean_run_height = _height(mean_run_height, "mean_run_height", scaling == "fixed_heights")
    return dict(
        contrast_id=contrast_id, level=level, scaling=scaling, height=height,
        mean_run_height=mean_run_height, invalid_voxels=invalid_voxels,
    )


def compute_percent_signal_change(
    estimate: np.ndarray | list | tuple,
    baseline: np.ndarray | list | tuple,
    *,
    contrast_id: str,
    level: str,
    scaling: str,
    height: float | None = None,
    mean_run_height: float | None = None,
    mask: np.ndarray | list | tuple | None = None,
    invalid_voxels: str = "fail",
) -> PercentSignalChangeResult:
    """Compute 100 × scaled effect / baseline and its equal-voxel mean.

    Supply aligned, equal-shaped arrays from a compatible fitted model.
    The caller verifies the signed contrast, baseline definition and height
    sources. Choose level "run" or "fixed_effects". Use "signal" for an
    effect already in baseline units, "height" for one effective height,
    or "fixed_heights" for a compatible fixed coefficient requiring both
    the fixed height and the recorded mean contributing-run height.

    By default any selected invalid input withholds the whole result.
    "omit" uses only finite estimates with positive finite baselines.
    Unavailable voxels are NaN. A nonrepresentable result raises ValueError.
    """
    settings = _validate_settings(
        contrast_id, level, scaling, height, mean_run_height, invalid_voxels,
    )
    weight = 100 * Fraction(settings["height"] or 1) * Fraction(settings["mean_run_height"] or 1)

    estimates = _array(estimate, "estimate")
    baselines = _array(baseline, "baseline")
    shape = estimates.shape
    if baselines.shape != shape:
        raise ValueError("estimate and baseline must have the same shape.")
    # Signaling NaNs can raise during comparison or conversion before QC.
    with np.errstate(invalid="ignore"):
        if mask is not None:
            mask = _array(mask, "mask")
            if mask.shape != shape or not np.all((mask == 0) | (mask == 1)):
                raise ValueError("mask must have the same shape and contain only zeros and ones.")
            mask = None if mask.all() else mask.astype(bool, copy=False)

        x = _selected(estimates, mask, "estimate")
        b = _selected(baselines, mask, "baseline")
    eligible = np.isfinite(x)
    bad_x = int(x.size - np.count_nonzero(eligible))
    finite_b = np.isfinite(b)
    bad_b = int(b.size - np.count_nonzero(finite_b))
    nonpositive = int(np.count_nonzero(finite_b & (b <= 0)))
    eligible &= finite_b & (b > 0)
    n = int(np.count_nonzero(eligible))
    invalid = int(x.size) - n
    if invalid:
        x, b = x[eligible], b[eligible]
        if mask is None:
            mask = eligible.reshape(shape)
        else:
            support = mask.copy()
            support[mask] = eligible
            mask = support

    # A range error in an eligible voxel must also surface in strict mode.
    percentages, mean = _percentages(x, b, weight)
    status = "partial" if invalid else "ok"
    if invalid and settings["invalid_voxels"] == "fail":
        status = "invalid_voxels"
    elif not n:
        status = "no_support"
    if status in ("invalid_voxels", "no_support"):
        output = np.full(shape, np.nan)
        mean = None
    elif mask is None:
        output = percentages.reshape(shape)
    else:
        output = np.full(shape, np.nan)
        output[mask] = percentages
    output.setflags(write=False)
    return PercentSignalChangeResult(
        voxel_psc=output, mean_psc=mean, mask_voxel_count=n + invalid, valid_voxel_count=n,
        invalid_voxel_count=invalid, nonfinite_estimate_count=bad_x, nonfinite_baseline_count=bad_b,
        nonpositive_baseline_count=nonpositive,
        status=status, **settings,
    )


def _report(value: Fraction, label: str) -> float:
    message = f"{label} is outside binary64 range. Check signal units and scaling."
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if value and result == 0:
        raise ValueError(message)
    return result


def _blocks(x: np.ndarray, b: np.ndarray) -> Iterator[tuple[slice, np.ndarray, np.ndarray, np.ndarray]]:
    for start in range(0, x.size, _BLOCK):
        block = slice(start, start + _BLOCK)
        m, e = np.frexp(x[block])
        r, f = np.frexp(b[block])
        yield block, m, r, e - f


def _percentages(x: np.ndarray, b: np.ndarray, weight: Fraction) -> tuple[np.ndarray, float]:
    # Separate powers of two so neither the height product nor x/b needs to fit.
    exponent = weight.numerator.bit_length() - weight.denominator.bit_length()
    factor = float(weight / (Fraction(2) ** exponent))
    output = np.empty_like(x)
    largest = _NO_SIGNAL
    with np.errstate(over="ignore", under="ignore"):
        for block, m, r, powers in _blocks(x, b):
            largest = max(largest, int(powers.max(where=m != 0, initial=_NO_SIGNAL)))
            values = output[block]
            np.ldexp((m / r) * factor, powers + exponent, out=values)
            # Rounding the common factor first can change a range-boundary tie.
            magnitude = np.abs(values)
            for index in np.flatnonzero((m != 0) & ((magnitude < _LOW) | (magnitude > _HIGH))):
                exact = Fraction(float(x[block][index])) * weight / Fraction(float(b[block][index]))
                values[index] = _report(exact, "voxel_psc")
    if largest == _NO_SIGNAL:
        return output, 0.0
    return output, _regional_mean(x, b, weight, largest)


def _ratio_parts(x: np.ndarray, b: np.ndarray, largest: int) -> Iterator[memoryview]:
    # Assume binary64 round-to-nearest and gradual underflow.
    # The nearest integer a has magnitude <= 2^26. Splitting
    # r at 26 bits makes both products with a exact. The near subtraction
    # is exact, and the residual fits on the 2^-53 grid with magnitude < 1.
    with np.errstate(under="ignore"):
        for _, m, r, powers in _blocks(x, b):
            q = np.ldexp(m, 25)
            a = np.rint(q / r)
            high = np.ldexp(np.rint(np.ldexp(r, 26)), -26)
            residual = (q - a * high) - a * (r - high)
            shifts = powers - largest - 25
            yield memoryview(np.ldexp(a, shifts))
            yield memoryview(np.ldexp(residual / r, shifts))


def _bounded_mean(lo: Fraction, hi: Fraction) -> float | None:
    if lo <= 0 <= hi:
        return None
    try:
        left, right = float(lo), float(hi)
    except OverflowError:
        return None
    if left == right:
        return _report(lo, "mean_psc")
    # Away from endpoints, accept a midpoint within two local ulps before rounding.
    if _LOW < min(abs(left), abs(right)) and max(abs(left), abs(right)) < _HIGH:
        if hi - lo <= 4 * Fraction(min(math.ulp(left), math.ulp(right))):
            return float((lo + hi) / 2)
    return None


def _regional_mean(x: np.ndarray, b: np.ndarray, weight: Fraction, largest: int) -> float:
    # Sum the two parts across all blocks in one pass. Rounding residual/r
    # after scaling contributes at most 2^-77 per term, including gradual
    # underflow. Include an ulp for the final summation.
    total = math.fsum(chain.from_iterable(_ratio_parts(x, b, largest)))
    error = Fraction(x.size, 1 << 77) + Fraction(math.ulp(total))
    scale = Fraction(2) ** largest * weight / x.size
    mean = _bounded_mean((Fraction(total) - error) * scale, (Fraction(total) + error) * scale)
    if mean is not None:
        return mean

    # Near cancellation, narrow the interval by summing integer floors.
    # Unlike an exact sum, its denominator cannot grow with the ROI size.
    if x.size > 128:
        for precision in (128, 256, 2200):
            shift = precision - largest
            up, down = max(shift, 0), max(-shift, 0)
            lower = 0
            for value, base in zip(memoryview(x), memoryview(b)):
                if value:
                    u, v = value.as_integer_ratio()
                    p, q = base.as_integer_ratio()
                    lower += ((u * q) << up) // ((v * p) << down)
            step = scale / (1 << precision)
            mean = _bounded_mean(lower * step, (lower + x.size) * step)
            if mean is not None:
                return mean
    return _report(_exact_ratio_sum(x, b) * weight / x.size, "mean_psc")


def _exact_ratio_sum(x: np.ndarray, b: np.ndarray) -> Fraction:
    # Resolve exact zeros and ties. Cancel like denominators before
    # combining the remaining fractions in balanced pairs.
    grouped: dict[int, int] = {}
    for value, base in zip(memoryview(x), memoryview(b)):
        if value:
            ratio = Fraction(value) / Fraction(base)
            den = ratio.denominator
            grouped[den] = grouped.get(den, 0) + ratio.numerator
    # Denominators differing only by powers of two can cancel cheaply
    # before unrelated odd factors grow during pairwise addition.
    by_odd: dict[int, Fraction] = {}
    while grouped:
        den, num = grouped.popitem()
        if num:
            odd = den // (den & -den)
            part = Fraction(num, den)
            by_odd[odd] = by_odd[odd] + part if odd in by_odd else part
    parts = [part for part in by_odd.values() if part]
    while len(parts) > 1:
        pairs = iter(parts)
        parts = [left + next(pairs, 0) for left in pairs]
    return parts[0] if parts else Fraction(0)
