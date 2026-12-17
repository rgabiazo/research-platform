"""Dependency-free critical values for two-sided Student mean intervals."""

import math


def _beta_fraction(a: float, b: float, x: float) -> float:
    """Evaluate the incomplete beta continued fraction by modified Lentz iteration."""
    tiny = 1e-300
    c = 1.0
    d = 1.0 / max(1.0 - (a + b) * x / (a + 1.0), tiny)
    result = d
    for m in range(1, 257):
        am = a + 2 * m
        even = m * (b - m) * x / ((am - 1.0) * am)
        odd = -(a + m) * (a + b + m) * x / (am * (am + 1.0))
        for step in (even, odd):
            d = 1.0 + step * d
            c = 1.0 + step / c
            d = 1.0 / (d if abs(d) > tiny else math.copysign(tiny, d))
            c = c if abs(c) > tiny else math.copysign(tiny, c)
            factor = c * d
            result *= factor
        if abs(factor - 1.0) <= 4e-16:
            return result
    raise ArithmeticError("Student critical value did not converge.")


def _log_student_beta(a: float) -> float:
    if a < 32:
        return math.lgamma(a) + math.lgamma(0.5) - math.lgamma(a + 0.5)
    # Stirling expansion of log Gamma(a + 1/2) - log Gamma(a).
    inverse = 1.0 / a
    log_gamma_ratio_correction = inverse * (-1 / 8 + inverse**2 * (1 / 192 - inverse**2 / 640))
    return 0.5 * (math.log(math.pi) - math.log(a)) - log_gamma_ratio_correction


def student_critical(level: float, df: int) -> float:
    """Return the positive t critical value enclosing central probability level."""
    tail = 1.0 - level
    if df == 1:
        # The Cauchy formula avoids cancellation near either end of the range.
        return math.tan(math.pi * level / 2) if level <= 0.5 else 1 / math.tan(math.pi * tail / 2)

    a = df / 2
    log_beta = _log_student_beta(a)

    def below_quantile(t: float) -> bool:
        # The central mass is I_x(1/2, df/2) with x = t**2 / (df + t**2).
        # Evaluate whichever beta fraction has the better convergence and
        # compare its probability directly to the corresponding target.
        ratio = t * t / df
        log_complement = -math.log1p(ratio)
        log_center = math.log(ratio) + log_complement
        beta_kernel = math.exp(a * log_complement + 0.5 * log_center - log_beta)
        x = ratio / (1 + ratio)
        if x <= 1.5 / (a + 2.5):
            central = 2 * beta_kernel * _beta_fraction(0.5, a, x)
            return central < level
        survival = beta_kernel * _beta_fraction(a, 0.5, 1 / (1 + ratio)) / a
        return survival > tail

    lo, hi = 0.0, min(1.0, 2 * level)
    for _ in range(32):
        if not below_quantile(hi):
            break
        lo, hi = hi, hi * 2
    else:
        raise ArithmeticError("Cannot bracket the Student critical value.")

    for _ in range(64):
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            break
        if below_quantile(mid):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
