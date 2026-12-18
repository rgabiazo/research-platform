from __future__ import annotations

import math
from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def _exact_sum(row: np.ndarray, vector: np.ndarray, intercept: float | Fraction) -> float:
    """Accumulate binary products and the intercept exactly, then round once."""
    numerator, denominator = intercept.as_integer_ratio()
    for x, y in zip(row, vector, strict=True):
        if x == 0 or y == 0:
            continue
        a, b = float(x).as_integer_ratio()
        c, d = float(y).as_integer_ratio()
        product, divisor = a * c, b * d
        # Both denominators are powers of two, so the larger is a common denominator.
        if divisor > denominator:
            numerator = numerator * (divisor // denominator) + product
            denominator = divisor
        else:
            numerator += product * (denominator // divisor)
    try:
        value = numerator / denominator
    except OverflowError as exc:
        raise ValueError("Linear sum exceeds the finite float64 range. Please rescale the features.") from exc
    if numerator and value == 0:
        raise ValueError("Linear sum underflows float64. Please rescale the features.")
    return value


def linear_sums(
    matrix: np.ndarray,
    vector: np.ndarray,
    intercept: float | Fraction = 0.0,
    *,
    gradient: bool = False,
    target_offset: float = 0.0,
) -> np.ndarray:
    """Compute float64 row products with selective recovery of unstable sums."""
    import numpy as np

    count, width = matrix.shape
    base = float(intercept)
    if not vector.any():
        return np.full(count, base, dtype=np.float64)
    info = np.finfo(np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        sums = np.einsum("ij,j->i", matrix, vector) + base
        magnitude = np.empty(count)
        absolute = np.abs(vector)
        # Limit temporary absolute values to about 8 MiB or a single wide row.
        block = max(1, (1 << 20) // width)
        for start in range(0, count, block):
            rows = matrix[start : start + block]
            magnitude[start : start + block] = np.einsum("ij,j->i", np.abs(rows), absolute)
        zero_magnitude = magnitude == 0
        magnitude += abs(base)

        # Screen each sum locally. Gradient tolerance applies to the per-row mean.
        error = 2 * (width + 1) * (info.eps * magnitude + info.smallest_subnormal)
        size = np.abs(sums)
        suspect = ~np.isfinite(sums) | ~np.isfinite(error)
        suspect |= error > 1e-10 * np.maximum(width if gradient else 1, size)
        if target_offset:
            # A large outcome baseline can hide errors in small predicted differences.
            suspect |= error > 1e-10 * np.maximum(1, np.abs(sums - target_offset))
        if gradient:
            suspect |= (size <= error) | (magnitude <= width * info.tiny)
        else:
            suspect |= (size <= error + 2 * info.eps) | (size <= math.sqrt(info.eps) * magnitude)

    # Skip intercept-only rows, but retain nonzero products that underflowed.
    if np.any(zero_magnitude & suspect):
        suspect &= ~zero_magnitude | np.any(matrix, axis=1, where=vector != 0)
    for index in np.flatnonzero(suspect):
        sums[index] = _exact_sum(matrix[index], vector, intercept)
    return sums
