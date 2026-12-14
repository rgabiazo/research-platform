"""Sign flips of the sum, with exact comparisons for binary floats and rational means."""

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import lcm
import random


@dataclass(frozen=True)
class SignFlipResult:
    p_value: float
    method: str
    draws: int
    exceedances: int


def integer_weights(values: Sequence[float | Fraction]) -> tuple[list[int], int]:
    """Scale observations to a common denominator without changing order."""
    ratios = [(value if isinstance(value, Fraction) else float(value)).as_integer_ratio() for value in values]
    denominator = lcm(*{d for _, d in ratios})
    return [n * (denominator // d) for n, d in ratios], denominator


def _signed_sums(weights: Sequence[int]) -> list[int]:
    # Index bit i negates weight i. Keep repeated totals, including those due to zeros.
    sums = [0]
    for weight in weights:
        sums = [total + weight for total in sums] + [total - weight for total in sums]
    return sums


def _exact_count(weights: Sequence[int], observed: int, alternative: str) -> int:
    if alternative == "two_sided" and observed == 0:
        return 1 << len(weights)
    middle = len(weights) // 2
    right = sorted(_signed_sums(weights[middle:]))
    count = 0
    for left in _signed_sums(weights[:middle]):
        if alternative != "less":
            count += len(right) - bisect_left(right, observed - left)
        if alternative != "greater":
            limit = -observed if alternative == "two_sided" else observed
            count += bisect_right(right, limit - left)
    return count


def sign_flip(
    values: Sequence[float | Fraction],
    *,
    seed: int,
    alternative: str = "two_sided",
    exact_max_n: int = 28,
    iterations: int = 100_000,
) -> SignFlipResult:
    if not values:
        raise ValueError("Supply observations for the sign-flip test.")
    weights, _ = integer_weights(values)
    return sign_flip_weights(
        weights, seed=seed, alternative=alternative, exact_max_n=exact_max_n, iterations=iterations,
    )


def sign_flip_weights(
    weights: Sequence[int], *, seed: int, alternative: str, exact_max_n: int, iterations: int,
) -> SignFlipResult:
    """Test integer contrasts on a common scale, including exact ties."""
    if type(exact_max_n) is not int or not 0 <= exact_max_n <= 28:
        raise ValueError("exact_max_n must be an integer from 0 to 28.")
    if type(iterations) is not int or iterations < 1 or type(seed) is not int:
        raise ValueError("Use a positive integer iteration count and an integer seed.")
    if not weights or alternative not in ("greater", "less", "two_sided"):
        raise ValueError("Supply observations and a greater, less or two_sided alternative.")
    observed = sum(weights)
    if alternative == "two_sided":
        observed = abs(observed)
    if len(weights) <= exact_max_n:
        count = _exact_count(weights, observed, alternative)
        draws = 1 << len(weights)
        return SignFlipResult(count / draws, "exact_meet_in_middle", draws, count)

    # Canonical order makes seeded draws reproducible under input reordering.
    weights = sorted(weights)
    blocks = []
    for start in range(0, len(weights), 8):
        block = weights[start:start + 8]
        blocks.append((_signed_sums(block), len(block)))
    bits = random.Random(seed).getrandbits
    count = 0
    for _ in range(iterations):
        total = sum(sums[bits(size)] for sums, size in blocks)
        if alternative == "two_sided":
            total = abs(total)
        count += total <= observed if alternative == "less" else total >= observed
    return SignFlipResult(
        (count + 1) / (iterations + 1), "monte_carlo_block8_plus_one_v1", iterations, count,
    )
