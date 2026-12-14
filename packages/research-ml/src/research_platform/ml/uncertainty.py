from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal

from ._validation import finite_float, integer
from .metrics import _check_vector, _ratio

if TYPE_CHECKING:
    import numpy as np


@dataclass(slots=True)
class _Unit:
    stratum: str
    rows: int = 0
    correct: int = 0
    absolute: int = 0
    squared: int = 0
    scale: int = 1

    def add_error(self, actual: float, predicted: float) -> None:
        # All binary64 denominators divide the largest denominator encountered.
        a, b = actual.as_integer_ratio()
        p, q = predicted.as_integer_ratio()
        scale = max(b, q)
        if scale > self.scale:
            factor = scale // self.scale
            self.absolute *= factor
            self.squared *= factor * factor
            self.scale = scale
        residual = a * (self.scale // b) - p * (self.scale // q)
        self.absolute += abs(residual)
        self.squared += residual * residual


def _identifier(value: str, name: str) -> str:
    # A text enum can display its member name instead of the stored identifier.
    text = str.__str__(value) if isinstance(value, str) else None
    if not text or text != text.strip() or not text.isprintable():
        raise ValueError(f"Each {name} must be a nonempty text identifier without padding or controls.")
    return text


def _group_rows(
    task: str, actuals: Sequence[float], predictions: Sequence[float], units: Sequence[str], strata: Sequence[str] | None
) -> dict[str, list[_Unit]]:
    _check_vector(actuals, "actuals")
    _check_vector(predictions, "predictions")
    _check_vector(units, "units")
    if strata is not None:
        _check_vector(strata, "strata")
        if len(strata) != len(units):
            raise ValueError("Supply one stratum per row.")
    if len(units) == 0 or len(actuals) != len(units) or len(predictions) != len(units):
        raise ValueError("actuals, predictions and units must have the same nonzero length.")

    by_id: dict[str, _Unit] = {}
    for i, identifier in enumerate(units):
        key = _identifier(identifier, "unit")
        label = "all" if strata is None else _identifier(strata[i], "stratum")
        if key not in by_id:
            by_id[key] = _Unit(label)
        unit = by_id[key]
        if unit.stratum != label:
            raise ValueError("Each independent unit must belong to exactly one stratum.")
        actual = finite_float(actuals[i], "Actual")
        predicted = finite_float(predictions[i], "Prediction")
        unit.rows += 1
        if task == "classification":
            if actual not in (0, 1) or predicted not in (0, 1):
                raise ValueError("Classification requires observed and predicted labels of 0 or 1.")
            unit.correct += actual == predicted
        else:
            unit.add_error(actual, predicted)

    # Ordering by unit ID makes replay independent of row order and stratum names.
    groups: dict[str, list[_Unit]] = {}
    for key in sorted(by_id):
        unit = by_id[key]
        groups.setdefault(unit.stratum, []).append(unit)
    return groups


def _contributions(task: str, units: list[_Unit]) -> dict[str, tuple[list[int], int]]:
    if task == "classification":
        return {"accuracy": ([unit.correct for unit in units], 1)}
    scale = max(unit.scale for unit in units)
    absolute, squared = [], []
    for unit in units:
        factor = scale // unit.scale
        absolute.append(unit.absolute * factor)
        squared.append(unit.squared * factor * factor)
    return {"mae": (absolute, scale), "mse": (squared, scale * scale)}


def _array(values: list[int]) -> np.ndarray:
    import numpy as np

    # A draw can select the largest contribution once for each unit.
    dtype = np.int64 if max(values) * len(values) < 2**63 else object
    return np.asarray(values, dtype=dtype)


def _draws(sizes: list[int], iterations: int, seed: int) -> Iterator[np.ndarray]:
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(seed))
    width = sum(sizes)
    if len(sizes) == 1:
        low, high = 0, width
    else:
        ends = np.cumsum(sizes)
        low = np.repeat(ends - sizes, sizes)
        high = np.repeat(ends, sizes)
    block = max(1, min(64, 65536 // width))
    for start in range(0, iterations, block):
        yield rng.integers(low, high, size=(min(block, iterations - start), width))


def _intervals(
    task: str, units: list[_Unit], sizes: list[int], iterations: int, seed: int, level: float
) -> dict[str, dict[str, Any]]:
    k = int((1 - Fraction(str(level))) * iterations / 2)
    unavailable = None
    if 1 in sizes:
        unavailable = "singleton_stratum"
    elif k < 1:
        unavailable = "insufficient_tail_draws"
    counts = [unit.rows for unit in units]
    row_count = sum(counts)
    results: dict[str, dict[str, Any]] = {}
    active: dict[str, tuple[np.ndarray, int, list[float]]] = {}
    for name, (totals, scale) in _contributions(task, units).items():
        reason = unavailable
        try:
            estimate = _ratio(sum(totals), row_count * scale, name)
        except ValueError:
            estimate, reason = None, "unrepresentable_estimate"
        results[name] = {"estimate": estimate, "lower": None, "upper": None, "reason": reason}
        if reason is None:
            active[name] = (_array(totals), scale, [])

    if not active:
        return results
    rows = _array(counts)
    for indices in _draws(sizes, iterations, seed):
        denominators = rows[indices].sum(axis=1).tolist()
        for name, (values, scale, draws) in list(active.items()):
            numerators = values[indices].sum(axis=1).tolist()
            for total, count in zip(numerators, denominators, strict=True):
                try:
                    draws.append(_ratio(total, count * scale, name))
                except ValueError:
                    results[name]["reason"] = "unrepresentable_draw"
                    del active[name]
                    break
        if not active:
            return results

    for name, (_, _, draws) in active.items():
        draws.sort()
        lower, upper = draws[k], draws[-1 - k]
        if lower == upper:
            results[name]["reason"] = "equal_endpoints"
        else:
            results[name].update(lower=lower, upper=upper)
    return results


def bootstrap_prediction_intervals(
    *,
    task: Literal["classification", "regression"],
    actuals: Sequence[float],
    predictions: Sequence[float],
    units: Sequence[str],
    strata: Sequence[str] | None = None,
    iterations: int = 1000,
    seed: int = 23,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Resample independent units within strata, keeping predictions fixed and weighting each row equally."""
    import numpy as np

    if not isinstance(task, str) or task not in {"classification", "regression"}:
        raise ValueError("task must be classification or regression.")
    iterations = integer(iterations, "iterations")
    seed = integer(seed, "seed")
    level = finite_float(confidence_level, "confidence_level")
    if iterations < 1 or seed < 0 or not 0 < level < 1:
        raise ValueError("Use positive iterations, a nonnegative seed and confidence_level strictly between 0 and 1.")

    groups = _group_rows(task, actuals, predictions, units, strata)
    ordered = [unit for group in groups.values() for unit in group]
    sizes = [len(group) for group in groups.values()]
    return {
        "task": task,
        "method": "stratified_unit_percentile_fixed_predictions",
        "weighting": "per_row",
        "rng": "PCG64",
        "numpy_version": np.__version__,
        "iterations": iterations,
        "seed": seed,
        "confidence_level": level,
        "row_count": len(units),
        "unit_count": len(ordered),
        "strata": [
            {"stratum": label, "row_count": sum(unit.rows for unit in group), "unit_count": len(group)}
            for label, group in groups.items()
        ],
        "intervals": _intervals(task, ordered, sizes, iterations, seed, level),
    }
