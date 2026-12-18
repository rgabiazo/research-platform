"""Population standardization of finite binary64 predictors."""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from fractions import Fraction
from statistics import pstdev
from typing import Any


def fit_column(values: list[float], column: str) -> dict[str, float | str]:
    # Group binary denominators to accumulate the exact sum without a Fraction per row.
    totals: dict[int, int] = {}
    for value in values:
        numerator, denominator = value.as_integer_ratio()
        totals[denominator] = totals.get(denominator, 0) + numerator
    center = sum(Fraction(total, d) for d, total in totals.items()) / len(values)
    std = pstdev(values)
    if std < sys.float_info.min and any(value != values[0] for value in values):
        raise ValueError(f"Training spread for {column!r} is too small. Rescale the predictor before fitting.")
    return {
        "mean": float(center),
        "center_numerator": str(center.numerator),
        "center_denominator": str(center.denominator),
        "std": std,
        "scale": std or 1.0,
    }


@dataclass(frozen=True, slots=True)
class Standardizer:
    column: str
    numerator: int
    denominator: int
    scale_numerator: int
    scale_denominator: int

    def score(self, value: float, row_number: int) -> float:
        u, v = value.as_integer_ratio()
        numerator = (u * self.denominator - self.numerator * v) * self.scale_denominator
        denominator = v * self.denominator * self.scale_numerator
        try:
            result = numerator / denominator
        except OverflowError:
            result = math.inf
        if not math.isfinite(result) or (numerator and result == 0):
            raise ValueError(
                f"Standardized {self.column!r} at row {row_number} is outside floating-point range. "
                "Rescale the input and refit the plan."
            )
        return result


def compile_column(column: str, stats: dict[str, Any]) -> Standardizer:
    """Check the serialized fit and prepare integer factors once per predictor."""

    error = f"Invalid standardization statistics for {column!r}. Refit the plan."
    required = {"mean", "center_numerator", "center_denominator", "std", "scale"}
    if not isinstance(stats, dict) or set(stats) != required:
        raise ValueError(error)
    mean, std, scale = stats["mean"], stats["std"], stats["scale"]
    if any(type(v) is not float or not math.isfinite(v) for v in (mean, std, scale)):
        raise ValueError(error)
    # A binary64 denominator is at most 2**1074 before dividing by the training count.
    p, q = stats["center_numerator"], stats["center_denominator"]
    if (
        not isinstance(p, str) or not re.fullmatch(r"0|-?[1-9][0-9]{0,650}", p)
        or not isinstance(q, str) or not re.fullmatch(r"[1-9][0-9]{0,342}", q)
    ):
        raise ValueError(error)
    numerator, denominator = int(p), int(q)
    if (
        math.gcd(numerator, denominator) != 1
        or abs(numerator) > int(sys.float_info.max) * denominator
        or (numerator / denominator).hex() != mean.hex()
        or math.copysign(1.0, std) < 0
        or 0 < std < sys.float_info.min
        or (std == 0 and mean.as_integer_ratio() != (numerator, denominator))
        or scale != (std or 1.0)
    ):
        raise ValueError(error)
    return Standardizer(column, numerator, denominator, *scale.as_integer_ratio())
