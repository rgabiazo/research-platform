"""Least squares with an intercept for complete, finite tabular measurements."""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from sys import float_info

from ._numeric import integer_weights


_RELATIVE_LIMIT = math.sqrt(float_info.epsilon)
_ZERO_BOUNDARY = Fraction(math.ulp(0.0)) / 2
_OVERFLOW_BOUNDARY = Fraction(float_info.max) + Fraction(math.ulp(float_info.max)) / 2


class FitError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _singular() -> FitError:
    return FitError("singular_design_matrix", "The design is singular. Check for constant or redundant columns.")


def _numpy():
    try:
        import numpy as np
    except (ImportError, OSError) as exc:
        raise FitError("numpy_unavailable", "This fit requires NumPy. Check the Analysis installation.") from exc
    return np


def _center(np, values, *, predictor: bool):
    # Binary scaling keeps opposing extremes finite. A nearby origin preserves
    # variation at large offsets even when the raw mean is between two floats.
    low, high = float(values.min()), float(values.max())
    if low == high:
        if predictor:
            raise _singular()
        return np.zeros_like(values), Fraction(low), Fraction(1)
    exponent = math.frexp(max(abs(low), abs(high)))[1]
    with np.errstate(under="ignore"):
        scaled = np.ldexp(values, -exponent)
    if np.any((scaled == 0) & (values != 0)):
        raise FitError("scaling_precision_loss", "Scaling would erase nonzero measurements. Check the within-column range.")
    origin = math.ldexp(max(low, min(high, 0.0)), -exponent)
    scaled -= origin
    mean = math.fsum(scaled) / len(values)
    scaled -= mean
    with np.errstate(under="ignore"):
        rms = math.sqrt(float(np.mean(scaled * scaled)))
    # Keep response contrasts intact by adjusting only their binary exponent.
    scale = rms if predictor else math.ldexp(1.0, math.frexp(rms)[1])
    unit = Fraction(2) ** exponent
    return scaled / scale, (Fraction(origin) + Fraction(mean)) * unit, Fraction(scale) * unit


def _design(np, rows):
    design = np.array(rows, dtype=float, order="F")
    centers, units = [], []
    for column in design.T:
        column[:], center, unit = _center(np, column, predictor=True)
        centers.append(center)
        units.append(unit)
    return design, centers, units


def _solve(np, design, responses):
    try:
        slopes, _, rank, singular_values = np.linalg.lstsq(design, responses, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise FitError("least_squares_failed", "NumPy least squares failed to converge. Check the design.") from exc
    if not np.isfinite(slopes).all() or not np.isfinite(singular_values).all():
        raise FitError("least_squares_failed", "NumPy returned a nonfinite fit. Check the design and input scale.")
    if rank != design.shape[1] or singular_values[-1] <= 0:
        raise _singular()
    if singular_values[-1] < singular_values[0] * _RELATIVE_LIMIT:
        raise FitError("ill_conditioned_design", "The scaled design is ill-conditioned. Check for near-redundant columns.")
    return slopes, singular_values


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def _small_fit(rows, response) -> tuple[Fraction, ...]:
    """Exact centered products for one or two predictors."""
    n = len(response)
    xs, dx = integer_weights([row[0] for row in rows])
    ys, dy = integer_weights(response)
    sx, sy = sum(xs), sum(ys)
    xx = n * _dot(xs, xs) - sx * sx
    xy = n * _dot(xs, ys) - sx * sy
    if not xx:
        raise _singular()
    if len(rows[0]) == 1:
        slope = Fraction(xy * dx, xx * dy)
        return Fraction(sy, n * dy) - slope * Fraction(sx, n * dx), slope

    zs, dz = integer_weights([row[1] for row in rows])
    sz = sum(zs)
    zz = n * _dot(zs, zs) - sz * sz
    xz = n * _dot(xs, zs) - sx * sz
    zy = n * _dot(zs, ys) - sz * sy
    determinant = xx * zz - xz * xz
    if not determinant:
        raise _singular()
    bx = Fraction((xy * zz - zy * xz) * dx, determinant * dy)
    bz = Fraction((zy * xx - xy * xz) * dz, determinant * dy)
    return Fraction(sy, n * dy) - bx * Fraction(sx, n * dx) - bz * Fraction(sz, n * dz), bx, bz


def _exact_column(values, unit):
    weights, denominator = integer_weights(values)
    n, total = len(weights), sum(weights)
    centered = [n * w - total for w in weights], n * denominator * unit
    return centered, Fraction(total, n * denominator)


def _score(xs, target, beta):
    # Evaluate Z.T @ (y - Z @ b) exactly on the original measurements.
    y, dy = target
    weights, denominator = integer_weights([
        1 / dy, *(-Fraction(b) / dx for b, (_, dx) in zip(beta, xs, strict=True))
    ])
    residual = [weights[0] * value for value in y]
    for w, (x, _) in zip(weights[1:], xs, strict=True):
        for i, value in enumerate(x):
            residual[i] += w * value
    return [_dot(x, residual) / (dx * denominator) for x, dx in xs]


def _correction(np, r, score):
    delta = np.linalg.solve(r, np.linalg.solve(r.T, np.asarray(score, dtype=float)))
    if not np.isfinite(delta).all():
        raise FitError("unstable_coefficients", "NumPy returned a nonfinite correction. Check the design.")
    return delta


def _refine(np, r, slopes, condition, xs, target, target_rms):
    # Near collinearity can amplify design rounding twice when the response
    # has a large unexplained component. Correct once and check convergence.
    updated = slopes + _correction(np, r, _score(xs, target, slopes))
    if not np.isfinite(updated).all():
        raise FitError("unstable_coefficients", "Nonfinite refined slopes. Check the design.")
    norm = np.linalg.norm
    tolerance = 32 * float_info.epsilon * condition * max(norm(updated), target_rms)
    remaining = _correction(np, r, _score(xs, target, updated))
    if norm(remaining) > tolerance:
        raise FitError("unstable_coefficients", "Least squares refinement was unstable. Check for redundant predictors.")
    return updated, np.any(abs(remaining) > _RELATIVE_LIMIT * abs(updated))


def _near_limit(value):
    magnitude = abs(value)
    return magnitude >= float_info.max / 2 or 0 < magnitude <= float_info.min


def _resolved(value, error_squared):
    # Work in input units and keep the error away from both rounding ties.
    magnitude = abs(value)
    allowance = Fraction(_RELATIVE_LIMIT) * magnitude
    if _near_limit(value):
        boundary = _ZERO_BOUNDARY if magnitude <= float_info.min else _OVERFLOW_BOUNDARY
        allowance = min(allowance, abs(magnitude - boundary))
    return error_squared <= (allowance / 2) ** 2


def _resolve(np, r, slopes, smallest, xs, target, factors, intercept):
    # A small change in the whole vector can overwhelm an individual slope.
    # For the centered problem ||error|| <= ||score|| / sigma_min**2.
    divisor = Fraction(float(smallest)) ** 4
    requested = 1 if intercept is None else len(slopes)

    def intercept_resolved(beta, error_squared):
        if intercept is None:
            return True
        mean, terms = intercept
        return _resolved(mean - _dot(terms, beta), error_squared * _dot(terms, terms))

    beta = list(map(Fraction, slopes))
    max_steps = 4
    for step in range(max_steps + 1):
        score = _score(xs, target, beta)
        error_squared = _dot(score, score) / divisor
        unresolved = {
            i for i, (b, f) in enumerate(zip(beta, factors, strict=True))
            if not _resolved(b * f, error_squared * f**2)
        }
        if not any(i < requested for i in unresolved) and intercept_resolved(beta, error_squared):
            return beta
        if step == max_steps:
            break
        # Normalize before conversion and retain each update exactly, including
        # corrections smaller than one ulp of a large nuisance coefficient.
        peak = max(map(abs, score))
        unit = Fraction(2) ** (peak.numerator.bit_length() - peak.denominator.bit_length())
        delta = _correction(np, r, [s / unit for s in score])
        beta = [b + Fraction(d) * unit for b, d in zip(beta, delta, strict=True)]

    # A relative check cannot certify zero. Round the other slopes in input
    # units, then check all score equations exactly, including nuisance terms.
    try:
        candidate = [
            0 if i in unresolved else Fraction(float(b * factor)) / factor
            for i, (b, factor) in enumerate(zip(beta, factors, strict=True))
        ]
    except OverflowError:
        candidate = None
    if candidate is not None and not any(_score(xs, target, candidate)):
        return candidate
    y, dy = target
    for i in unresolved:
        if i >= requested:
            continue
        x, dx = xs[i]
        if any(_dot(x, z) for j, (z, _) in enumerate(xs) if j != i):
            raise FitError("unstable_coefficients", "Could not resolve a slope. Check the design or rescale the measurements.")
        beta[i] = _dot(x, y) * dx / (_dot(x, x) * dy)
    score = _score(xs, target, beta)
    if not intercept_resolved(beta, _dot(score, score) / divisor):
        raise FitError("unstable_coefficients", "Could not resolve the intercept. Center predictors or rescale the measurements.")
    return beta


def coefficients(
    rows: Sequence[Sequence[float]], response: Sequence[float], *, primary_only: bool = False,
) -> tuple[Fraction, ...]:
    """Restore the intercept and slopes before rounding the requested coefficients."""
    if len(rows[0]) == 1:
        return _small_fit(rows, response)
    np = _numpy()
    design, centers, units = _design(np, rows)
    target, intercept, scale = _center(np, np.asarray(response, dtype=float), predictor=False)
    slopes, singular_values = _solve(np, design, target)
    if len(slopes) == 2:
        return _small_fit(rows, response)
    condition = singular_values[0] / singular_values[-1]
    target_rms = np.linalg.norm(target) / math.sqrt(len(target))
    if not target_rms:
        return (intercept,) + (Fraction(),) * len(slopes)
    factors = [scale / unit for unit in units]

    def restore(beta):
        restored = [Fraction(b) * f for b, f in zip(beta, factors, strict=True)]
        return (intercept - _dot(centers, restored), *restored)

    def sensitive_fit(beta):
        # Before QR refinement an unexplained component can amplify roundoff
        # by the square of the condition number.
        threshold = _RELATIVE_LIMIT * (condition**2 if condition <= 32 else 1)
        size = max(np.linalg.norm(beta), target_rms)
        if np.min(abs(beta)) <= threshold * size:
            return True
        if primary_only:
            return _near_limit(Fraction(beta[0]) * factors[0])
        native = restore(beta)
        distance = math.hypot(*(c / u for c, u in zip(centers, units, strict=True)))
        reference = abs(intercept) + scale * Fraction((1 + distance) * size)
        return any(map(_near_limit, native)) or abs(native[0]) <= Fraction(threshold) * reference

    sensitive = sensitive_fit(slopes)
    if condition > 32 or sensitive:
        columns = (_exact_column([row[j] for row in rows], unit) for j, unit in enumerate(units))
        xs, centers = zip(*columns, strict=True)
        y, intercept = _exact_column(response, scale)
        try:
            r = np.linalg.qr(design, mode="r")
            if condition > 32:
                slopes, relative_change = _refine(np, r, slopes, condition, xs, y, target_rms)
                sensitive = sensitive or relative_change or sensitive_fit(slopes)
            if sensitive:
                terms = [c * f for c, f in zip(centers, factors, strict=True)]
                origin = None if primary_only else (intercept, terms)
                slopes = _resolve(np, r, slopes, singular_values[-1], xs, y, factors, origin)
        except np.linalg.LinAlgError as exc:
            raise FitError("least_squares_failed", "NumPy could not refine the coefficients. Check the design.") from exc
    return restore(slopes)


def reported_value(value: Fraction) -> float:
    try:
        result = float(value)
    except OverflowError:
        result = math.inf
    if not math.isfinite(result) or (not result and value):
        raise FitError("coefficient_not_representable", "Cannot represent the coefficient. Please rescale the measurements.")
    return result


def partial_residuals(
    rows: Sequence[Sequence[float]], outcome: Sequence[float], predictor: Sequence[float],
) -> tuple[list[float], list[float], bool]:
    """Project both variables onto the same controls and check each residual separately."""
    np = _numpy()
    design, _, _ = _design(np, rows)
    targets = np.column_stack([_center(np, np.asarray(y, dtype=float), predictor=False)[0] for y in (outcome, predictor)])
    slopes, singular_values = _solve(np, design, targets)
    residuals = targets - design @ slopes
    n, p = design.shape
    threshold = 8 * max(n, p + 1) * float_info.epsilon
    norm = np.linalg.norm
    sensitive = False
    for i, role in enumerate(("outcome", "predictor")):
        limit = threshold * (norm(targets[:, i]) + singular_values[0] * norm(slopes[:, i]))
        size = norm(residuals[:, i])
        if size <= limit:
            raise FitError(
                f"zero_residual_variance_{role}",
                f"The {role} residual is zero or numerically unresolved. Check the covariates.",
            )
        if limit / size > 1e-6:
            sensitive = True
    return residuals[:, 0].tolist(), residuals[:, 1].tolist(), sensitive
