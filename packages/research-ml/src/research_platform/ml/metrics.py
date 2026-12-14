from __future__ import annotations

import random
from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ._validation import binary_targets, finite_float, integer

if TYPE_CHECKING:
    import numpy as np


def _check_vector(values: Sequence[object], name: str) -> None:
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray, memoryview)):
        return
    import numpy as np

    if not isinstance(values, np.ndarray) or values.ndim != 1:
        raise ValueError(f"{name} must be an ordered one-dimensional sequence.")


def _classification_summary(labels: list[int], probabilities: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    """Score validated pairs and return the decisions used for the confusion matrix."""
    import numpy as np

    actual = np.asarray(labels, dtype=bool)
    predicted = probabilities >= 0.5
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted & ~actual))
    tn = int(np.count_nonzero(~predicted & ~actual))
    fn = int(np.count_nonzero(~predicted & actual))
    clipped = np.clip(probabilities, 1e-9, 1 - 1e-9)
    metrics: dict[str, float | int | str | None] = {
        "accuracy": (tp + tn) / len(labels),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "log_loss": float(-np.log(np.where(actual, clipped, 1 - clipped)).mean()),
        "test_count": len(labels),
    }
    if metrics["precision"] is None:
        metrics["precision_reason"] = "no_predicted_positives"
    if metrics["recall"] is None:
        metrics["recall_reason"] = "no_actual_positives"
    confusion = {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
    return {"metrics": metrics, "confusion_matrix": confusion}, predicted


def classification_scores(*, targets: Sequence[int], probabilities: Sequence[float]) -> dict[str, Any]:
    """Score aligned binary labels and positive-class probabilities as one batch."""
    import numpy as np

    _check_vector(targets, "targets")
    _check_vector(probabilities, "probabilities")
    if len(probabilities) == 0 or len(targets) != len(probabilities):
        raise ValueError("targets and probabilities must have the same nonzero length.")
    if not isinstance(targets, (list, tuple)):
        targets = list(targets)
    labels = binary_targets(targets, len(probabilities), training=False)
    values = np.fromiter((finite_float(p, "Probability") for p in probabilities), dtype=float, count=len(labels))
    if np.any((values < 0) | (values > 1)):
        raise ValueError("Probabilities must be between 0 and 1 inclusive.")
    summary, _ = _classification_summary(labels, values)
    return summary


def _ratio(numerator: int, denominator: int, metric: str) -> float:
    try:
        result = numerator / denominator
    except OverflowError as exc:
        raise ValueError(f"{metric} exceeds the float64 range. Please rescale the data.") from exc
    if numerator and result == 0:
        raise ValueError(f"{metric} underflows float64. Please rescale the data.")
    return result


def _r2(count: int, total: int, squares: int, squared_error: int) -> float | None:
    variation = count * squares - total * total
    if variation == 0:
        return None
    return _ratio(variation - count * squared_error, variation, "R²")


class _RegressionSample:
    """Exact row contributions shared by point estimates and paired draws."""

    def __init__(self, actuals: Sequence[float], predictions: Sequence[float], *, keep_rows: bool = False) -> None:
        _check_vector(actuals, "actuals")
        _check_vector(predictions, "predictions")
        self.count = len(actuals)
        if not self.count or len(predictions) != self.count:
            raise ValueError("actuals and predictions must have the same nonzero length.")

        self.rows: list[tuple[int, int, int]] = []
        self.total = self.squares = self.squared_error = self.absolute_error = 0
        self.scale = 1
        for actual, predicted in zip(actuals, predictions, strict=True):
            a, b = finite_float(actual, "Actual").as_integer_ratio()
            p, q = finite_float(predicted, "Prediction").as_integer_ratio()
            # Binary64 denominators are powers of two. Increase the common scale exactly.
            scale = max(b, q)
            if scale > self.scale:
                factor = scale // self.scale
                self.total *= factor
                self.absolute_error *= factor
                self.squares *= factor * factor
                self.squared_error *= factor * factor
                self.scale = scale
            value = a * (self.scale // b)
            residual = value - p * (self.scale // q)
            self.total += value
            self.squares += value * value
            self.squared_error += residual * residual
            self.absolute_error += abs(residual)
            if keep_rows:
                self.rows.append((value, residual, self.scale))

        # Convert retained rows in place to contributions for paired draws.
        for index, (value, residual, scale) in enumerate(self.rows):
            factor = self.scale // scale
            value *= factor
            residual *= factor
            self.rows[index] = (value, value * value, residual * residual)

    def mse(self) -> float:
        return _ratio(self.squared_error, self.count * self.scale**2, "MSE")

    def mae(self) -> float:
        return _ratio(self.absolute_error, self.count * self.scale, "MAE")

    def r2(self) -> float | None:
        return _r2(self.count, self.total, self.squares, self.squared_error)

    def _reason(self, estimate: float | None) -> str | None:
        if estimate is not None:
            return None
        return "insufficient_rows" if self.count < 2 else "constant_target"

    def scores(self) -> dict[str, float | str | None]:
        estimate = self.r2()
        return {"r2": estimate, "r2_reason": self._reason(estimate), "mse": self.mse(), "mae": self.mae()}

    def _draw_r2(self, rng: random.Random) -> float | None:
        total = squares = squared_error = 0
        for _ in range(self.count):
            value, square, error = self.rows[rng.randrange(self.count)]
            total += value
            squares += square
            squared_error += error
        return _r2(self.count, total, squares, squared_error)

    def interval(self, *, iterations: int, confidence_level: float, seed: int) -> dict[str, float | int | str | None]:
        if not self.rows:
            raise ValueError("Bootstrap intervals require paired rows. Construct the sample with keep_rows=True.")
        iterations = integer(iterations, "iterations")
        seed = integer(seed, "seed")
        level = finite_float(confidence_level, "confidence_level")
        if iterations < 1:
            raise ValueError("iterations must be positive.")
        if not 0 < level < 1:
            raise ValueError("confidence_level must be between 0 and 1.")

        estimate = self.r2()
        reason = self._reason(estimate)
        estimates: list[float] = []
        lower = upper = None
        # With constant targets every possible resample is also constant.
        if estimate is not None:
            rng = random.Random(seed)
            for _ in range(iterations):
                draw = self._draw_r2(rng)
                if draw is not None:
                    estimates.append(draw)

            tail = (1 - Fraction(str(level))) / 2
            k = int(tail * len(estimates))
            if k < 1:
                reason = "insufficient_tail_draws"
            else:
                estimates.sort()
                if estimates[k] == estimates[-1 - k]:
                    reason = "equal_endpoints"
                else:
                    lower, upper = estimates[k], estimates[-1 - k]

        return {
            "estimate": estimate,
            "lower": lower,
            "upper": upper,
            "confidence_level": level,
            "bootstrap_iterations": iterations,
            "seed": seed,
            "valid_draws": len(estimates),
            "invalid_draws": iterations - len(estimates),
            "method": "conditional_paired_row_percentile_fixed_predictions",
            "reason": reason,
        }


def regression_scores(*, actuals: Sequence[float], predictions: Sequence[float]) -> dict[str, float | str | None]:
    """Compute R², MSE and MAE over all aligned rows without resampling."""
    return _RegressionSample(actuals, predictions).scores()


def mean_squared_error(*, actuals: Sequence[float], predictions: Sequence[float]) -> float:
    return _RegressionSample(actuals, predictions).mse()


def mean_absolute_error(*, actuals: Sequence[float], predictions: Sequence[float]) -> float:
    return _RegressionSample(actuals, predictions).mae()


def r2_score(*, actuals: Sequence[float], predictions: Sequence[float]) -> float | None:
    """Return R², or None for a single observation or constant targets."""
    return _RegressionSample(actuals, predictions).r2()


def bootstrap_r2_confidence_interval(
    *,
    actuals: Sequence[float],
    predictions: Sequence[float],
    iterations: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 23,
) -> dict[str, float | int | str | None]:
    """Resample independent paired rows with predictions fixed, conditional on estimable R²."""
    return _RegressionSample(actuals, predictions, keep_rows=True).interval(
        iterations=iterations, confidence_level=confidence_level, seed=seed
    )
