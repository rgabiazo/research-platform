"""Shared integer scaling for exact comparisons and differences."""

from collections.abc import Sequence
from fractions import Fraction
from math import lcm


def integer_weights(values: Sequence[float | Fraction]) -> tuple[list[int], int]:
    """Scale observations to a common denominator without changing order."""
    ratios = [(value if isinstance(value, Fraction) else float(value)).as_integer_ratio() for value in values]
    denominator = lcm(*{d for _, d in ratios})
    return [n * (denominator // d) for n, d in ratios], denominator
