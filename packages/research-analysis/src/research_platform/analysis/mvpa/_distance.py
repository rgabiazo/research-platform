"""Native distances on aligned vectors of binary64 observations or exact cell means."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
import math
import sys

from .._numeric import integer_weights
from .contracts import _float_tuple


Vector = Sequence[float | Fraction]
_RANGE_ERROR = "Distance is outside the finite float range. Rescale the features or variances."


def distance_ratio(numerator: int, denominator: int) -> float:
    try:
        result = numerator / denominator
    except OverflowError as exc:
        raise ValueError(_RANGE_ERROR) from exc
    if result == 0 and numerator:
        raise ValueError(_RANGE_ERROR)
    return result


def mean_vector(vectors: Sequence[Vector]) -> Vector:
    if len(vectors) == 1:
        return vectors[0]
    result = []
    for column in zip(*vectors, strict=True):
        weights, scale = integer_weights(column)
        result.append(Fraction(sum(weights), scale * len(vectors)))
    return tuple(result)


class _PreparedMean(tuple[float | Fraction, ...]):
    """Immutable cell or variance mean of validated binary64 inputs."""

    __slots__ = ()

    def __new__(cls, vectors: Sequence[Sequence[float]]) -> _PreparedMean:
        if not vectors:
            raise ValueError("A prepared mean requires at least one vector.")
        rows = tuple(_float_tuple(vector, field_name="prepared vector") for vector in vectors)
        return super().__new__(cls, mean_vector(rows))


def crossnobis(
    left: Sequence[Vector],
    right: Sequence[Vector],
    variances: Vector | None,
) -> float:
    """Average ordered cross-unit products for each feature, then sum features."""
    count = len(left)
    contributions = []
    for index, column in enumerate(zip(*left, *right, strict=True)):
        weights, scale = integer_weights(column)
        # Two times the sum over earlier units equals the ordered off-diagonal sum.
        prior = products = 0
        for i in range(count):
            delta = weights[i] - weights[i + count]
            products += prior * delta
            prior += delta
        numerator, denominator = 2 * products, scale * scale * count * (count - 1)
        if variances is not None:
            n, d = variances[index].as_integer_ratio()
            numerator *= d
            denominator *= n
        contributions.append((numerator, denominator))

    if variances is None:
        common = math.lcm(*(d for _, d in contributions))
        return distance_ratio(sum(n * (common // d) for n, d in contributions), common)
    return _diagonal_sum(contributions)


def _diagonal_sum(contributions: Sequence[tuple[int, int]]) -> float:
    # Bound total truncation error below half the smallest subnormal without
    # multiplying unrelated variance denominators.
    bits = sys.float_info.mant_dig - sys.float_info.min_exp + 1 + len(contributions).bit_length()
    scale = 1 << bits
    lower = error = 0
    for n, d in contributions:
        quotient, remainder = divmod(n << bits, d)
        lower += quotient
        error += bool(remainder)
    if not error:
        return distance_ratio(lower, scale)

    upper = lower + error
    try:
        rounded = lower / scale
        if rounded == upper / scale:
            if rounded:
                return rounded
            if lower >= 0 or upper <= 0:
                raise ValueError(_RANGE_ERROR)
    except OverflowError:
        pass

    # Resolve rounding boundaries and possible exact zero by pairwise addition.
    total = pairwise_sum(Fraction(n, d) for n, d in contributions if n)
    return distance_ratio(total.numerator, total.denominator)


def pairwise_sum(values: Iterable[Fraction]) -> Fraction:
    """Combine terms of comparable size as exact denominators grow."""
    terms = list(values)
    while len(terms) > 1:
        terms = [sum(terms[i:i + 2]) for i in range(0, len(terms), 2)]
    return terms[0] if terms else Fraction()


def euclidean(left: Vector, right: Vector) -> float:
    differences = []
    for column in zip(left, right, strict=True):
        (a, b), scale = integer_weights(column)
        differences.append(distance_ratio(a - b, scale))
    distance = math.hypot(*differences)
    if not math.isfinite(distance):
        raise ValueError(_RANGE_ERROR)
    return distance


def _centered(vector: Vector) -> list[int]:
    weights, _ = integer_weights(vector)
    total = sum(weights)
    return [len(weights) * value - total for value in weights]


def correlation(left: Vector, right: Vector) -> float:
    # Pearson r is invariant to each vector's positive integer scale.
    a, b = _centered(left), _centered(right)
    norm_squared = sum(x * x for x in a) * sum(y * y for y in b)
    if not norm_squared:
        raise ValueError("Correlation distance is undefined for constant condition mean vectors.")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    magnitude = math.sqrt((dot * dot) / norm_squared)
    if dot <= 0:
        return 1 + magnitude
    # (1 - r²) / (1 + r) preserves near-perfect positive correlations.
    n, d = (1 + magnitude).as_integer_ratio()
    return distance_ratio((norm_squared - dot * dot) * d, norm_squared * n)
