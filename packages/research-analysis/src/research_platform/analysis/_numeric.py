"""Numeric helpers for comparisons, differences, correlations and FDR."""

from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from math import isfinite, isqrt, lcm, ldexp
from numbers import Integral, Rational, Real
from sys import float_info


INFERENCE_INPUT_POLICY = "shortest_roundtrip_decimal_for_floats_exact_decimal_and_rational_v1"


def inference_ratio(value: object) -> Fraction:
    """Parse inference input, retaining exact precision within the reporting range."""
    message = "Supply a finite numeric value within the binary64 range."
    if isinstance(value, bool) or not isinstance(value, (Real, Decimal, str)):
        raise ValueError(message)
    try:
        if isinstance(value, str):
            value = Decimal(value)
        number = float(value)
        if not isfinite(number) or (not number and value != 0):
            raise ValueError(message)
    except (InvalidOperation, OverflowError, TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not number:
        return Fraction()
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, (Decimal, Rational)):
        return Fraction(value)
    # Convert after range validation and before grouping or centering.
    return Fraction(str(number))


def ratio_text(value: Fraction) -> str:
    """Serialize both exact integers, including high-precision decimal inputs."""
    try:
        return str(value)
    except ValueError:
        return f"{Decimal(value.numerator):f}/{Decimal(value.denominator):f}"


def integer_weights(values: Sequence[float | Fraction]) -> tuple[list[int], int]:
    """Scale observations to a common denominator without changing order."""
    ratios = [(value if isinstance(value, Fraction) else float(value)).as_integer_ratio() for value in values]
    denominator = lcm(*{d for _, d in ratios})
    return [n * (denominator // d) for n, d in ratios], denominator


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Adjust one family of validated probabilities, returning input order."""
    size = len(p_values)
    order = sorted(range(size), key=p_values.__getitem__)
    adjusted = [1.0] * size
    running_min = 1.0
    for rank in range(size, 0, -1):
        index = order[rank - 1]
        # Rounding p * size before division can move q across a threshold.
        numerator, denominator = p_values[index].as_integer_ratio()
        running_min = min(running_min, (numerator * size) / (denominator * rank))
        adjusted[index] = running_min
    return adjusted


def average_ranks(values: Sequence[Decimal]) -> tuple[list[float], int, int]:
    """Return one-based midranks, number of tied observations and number of tie groups."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    tied = groups = start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for index in range(start, end):
            ranks[order[index]] = rank
        if end - start > 1:
            tied += end - start
            groups += 1
        start = end
    return ranks, tied, groups


def pearson(x_values: Sequence[float], y_values: Sequence[float]) -> float:
    """Compute Pearson's r for finite binary floats, rounding only the result."""
    # Float denominators are powers of two. Each axis can use its own scale.
    try:
        x_scale = max((x.as_integer_ratio()[1] for x in x_values), default=1)
        y_scale = max((y.as_integer_ratio()[1] for y in y_values), default=1)
    except (OverflowError, ValueError) as exc:
        raise ValueError("Correlation requires finite values.") from exc
    sx = sy = sxx = syy = sxy = 0
    for x, y in zip(x_values, y_values, strict=True):
        xn, xd = x.as_integer_ratio()
        yn, yd = y.as_integer_ratio()
        ix, iy = xn * (x_scale // xd), yn * (y_scale // yd)
        sx += ix
        sy += iy
        sxx += ix * ix
        syy += iy * iy
        sxy += ix * iy
    n = len(x_values)
    numerator = n * sxy - sx * sy
    product = (n * sxx - sx * sx) * (n * syy - sy * sy)
    if not product:
        raise ValueError("Correlation is undefined for a constant series.")
    if not numerator:
        return 0.0

    # Locate |r| in units of the smallest subnormal, then truncate to the
    # final float spacing before comparing the squared midpoint (ties to even).
    bits = float_info.mant_dig - float_info.min_exp
    square = numerator * numerator << (2 * bits)
    k = isqrt(square // product)
    drop = max(0, k.bit_length() - float_info.mant_dig)
    k >>= drop
    product <<= 2 * drop
    midpoint = product * (2 * k + 1) ** 2
    if 4 * square > midpoint or (4 * square == midpoint and k % 2):
        k += 1
    if not k:
        raise ValueError("Nonzero correlation is too small to represent in binary64.")
    return ldexp(-k if numerator < 0 else k, drop - bits)
