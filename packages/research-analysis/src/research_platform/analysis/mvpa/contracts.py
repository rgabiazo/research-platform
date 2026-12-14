from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import math
from numbers import Integral, Real
from typing import Any, Iterable, Mapping, Sequence, TypeVar


METRIC_CROSSNOBIS = "crossnobis"
METRIC_EUCLIDEAN = "euclidean"
METRIC_CORRELATION = "correlation"

NOISE_NORMALIZATION_IDENTITY = "identity"
NOISE_NORMALIZATION_DIAGONAL = "diagonal"
SUPPORTED_NOISE_NORMALIZATION_METHODS = frozenset(
    {
        NOISE_NORMALIZATION_IDENTITY,
        NOISE_NORMALIZATION_DIAGONAL,
    }
)


@dataclass(frozen=True)
class PatternObservation:
    pattern_id: str
    condition_id: str
    cv_unit: str
    features: Sequence[float]
    context: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "pattern_id", _non_empty_label(self.pattern_id, field_name="pattern_id"))
        object.__setattr__(self, "condition_id", _non_empty_label(self.condition_id, field_name="condition_id"))
        object.__setattr__(self, "cv_unit", _non_empty_label(self.cv_unit, field_name="cv_unit"))
        object.__setattr__(self, "features", _float_tuple(self.features, field_name="features"))
        object.__setattr__(self, "context", dict(self.context))


@dataclass(frozen=True)
class PatternDataset:
    observations: Sequence[PatternObservation]
    feature_names: Sequence[str]

    def __post_init__(self) -> None:
        observations = _ordered_tuple(self.observations, field_name="observations")
        feature_names = _unique_labels(self.feature_names, field_name="feature_names")
        if not observations:
            raise ValueError("PatternDataset requires at least one observation.")

        expected_width = len(feature_names)
        pattern_ids: set[str] = set()
        for observation in observations:
            if not isinstance(observation, PatternObservation):
                raise ValueError("observations must contain PatternObservation values.")
            if observation.pattern_id in pattern_ids:
                raise ValueError(f"pattern_id must be unique within a dataset: {observation.pattern_id!r}.")
            pattern_ids.add(observation.pattern_id)
            if len(observation.features) != expected_width:
                raise ValueError(
                    "Observation feature width must match feature_names "
                    f"({len(observation.features)} != {expected_width}) for pattern_id {observation.pattern_id!r}."
                )

        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "feature_names", feature_names)


@dataclass(frozen=True)
class CrossValidationSpec:
    minimum_units: int = 2
    require_balanced_units: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "minimum_units", _count(self.minimum_units, field_name="minimum_units", minimum=1))
        if not isinstance(self.require_balanced_units, bool):
            raise ValueError("require_balanced_units must be a boolean.")


@dataclass(frozen=True)
class NoiseNormalization:
    method: str = NOISE_NORMALIZATION_IDENTITY

    def __post_init__(self) -> None:
        method = _non_empty_label(self.method, field_name="method")
        if method not in SUPPORTED_NOISE_NORMALIZATION_METHODS:
            supported = ", ".join(sorted(SUPPORTED_NOISE_NORMALIZATION_METHODS))
            raise ValueError(f"Unsupported noise normalization method {method!r}. Use one of: {supported}.")
        object.__setattr__(self, "method", method)


@dataclass(frozen=True)
class DistanceRequest:
    metric: str
    condition_order: Sequence[str] | None = None
    cross_validation: CrossValidationSpec = field(default_factory=CrossValidationSpec)
    noise_normalization: NoiseNormalization = field(default_factory=NoiseNormalization)
    engine_name: str = "adapter"

    def __post_init__(self) -> None:
        if not isinstance(self.cross_validation, CrossValidationSpec):
            raise ValueError("cross_validation must be a CrossValidationSpec.")
        if not isinstance(self.noise_normalization, NoiseNormalization):
            raise ValueError("noise_normalization must be a NoiseNormalization.")
        object.__setattr__(self, "metric", _non_empty_label(self.metric, field_name="metric"))
        object.__setattr__(self, "engine_name", _non_empty_label(self.engine_name, field_name="engine_name"))
        if self.condition_order is not None:
            condition_order = _unique_labels(self.condition_order, field_name="condition_order")
            object.__setattr__(self, "condition_order", condition_order)


@dataclass(frozen=True)
class DistanceEstimate:
    condition_id_a: str
    condition_id_b: str
    distance: float
    metric: str
    engine_name: str = "adapter"
    normalization_method: str = NOISE_NORMALIZATION_IDENTITY
    cv_unit_count: int | None = None
    context: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "condition_id_a", _non_empty_label(self.condition_id_a, field_name="condition_id_a")
        )
        object.__setattr__(
            self, "condition_id_b", _non_empty_label(self.condition_id_b, field_name="condition_id_b")
        )
        object.__setattr__(self, "distance", _finite_distance(self.distance, allow_text=True))
        object.__setattr__(self, "metric", _non_empty_label(self.metric, field_name="metric"))
        object.__setattr__(self, "engine_name", _non_empty_label(self.engine_name, field_name="engine_name"))
        object.__setattr__(
            self,
            "normalization_method",
            _non_empty_label(self.normalization_method, field_name="normalization_method"),
        )
        if self.cv_unit_count is not None:
            object.__setattr__(self, "cv_unit_count", _count(self.cv_unit_count, field_name="cv_unit_count"))
        object.__setattr__(self, "context", dict(self.context))


def _non_empty_label(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{field_name} must be non-empty text without leading or trailing whitespace.")
    return value


_T = TypeVar("_T")


def _ordered_tuple(values: Iterable[_T], *, field_name: str) -> tuple[_T, ...]:
    message = f"{field_name} must be an ordered sequence."
    if isinstance(values, (str, bytes, bytearray, Mapping, set, frozenset)):
        raise ValueError(message)
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError(message) from exc


def _unique_labels(values: Sequence[str], *, field_name: str, allow_empty: bool = False) -> tuple[str, ...]:
    labels = _ordered_tuple(values, field_name=field_name)
    if not labels and not allow_empty:
        raise ValueError(f"{field_name} must contain at least one label.")
    seen: set[str] = set()
    for label in labels:
        _non_empty_label(label, field_name=field_name)
        if label in seen:
            raise ValueError(f"{field_name} must be unique: {label!r}.")
        seen.add(label)
    return labels


def _is_temporal(value: object) -> bool:
    # NumPy durations can satisfy Integral and convert to numbers in some units.
    return getattr(getattr(value, "dtype", None), "kind", None) in ("m", "M")


def _count(value: object, *, field_name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or _is_temporal(value) or value < minimum:
        raise ValueError(f"{field_name} must be an integer of at least {minimum}.")
    return int(value)


def _finite_distance(value: object, *, allow_text: bool = False) -> float:
    return _real_number(
        value,
        message="distance must be a finite real number. Check or rescale the distances.",
        allow_text=allow_text,
    )


def _real_number(value: object, *, message: str, allow_text: bool = True, allow_nonfinite: bool = False) -> float:
    """Reject lossy conversion to zero or infinity, even for maskable manual inputs."""
    if type(value) is float and (allow_nonfinite or math.isfinite(value)):
        return value
    text = allow_text and isinstance(value, str)
    if not text and (isinstance(value, bool) or not isinstance(value, (Real, Decimal)) or _is_temporal(value)):
        raise ValueError(message)
    try:
        numeric = float(value)
        if text and (numeric == 0 or math.isinf(numeric)):
            value = Decimal(value)
    except (TypeError, ValueError, OverflowError, InvalidOperation) as exc:
        raise ValueError(message) from exc
    if numeric == 0 and value != 0:
        raise ValueError(message)
    if not math.isfinite(numeric):
        if not allow_nonfinite or (math.isinf(numeric) and value != numeric):
            raise ValueError(message)
    return numeric


def _float_tuple(values: Sequence[float], *, field_name: str, allow_nonfinite: bool = False) -> tuple[float, ...]:
    raw_values = _ordered_tuple(values, field_name=field_name)
    if not raw_values:
        raise ValueError(f"{field_name} must contain at least one value.")
    kind = "real" if allow_nonfinite else "finite real"
    message = f"{field_name} must contain {kind} numbers in range for float conversion."
    return tuple(_real_number(value, message=message, allow_nonfinite=allow_nonfinite) for value in raw_values)


__all__ = [
    "CrossValidationSpec",
    "DistanceEstimate",
    "DistanceRequest",
    "METRIC_CORRELATION",
    "METRIC_CROSSNOBIS",
    "METRIC_EUCLIDEAN",
    "NOISE_NORMALIZATION_DIAGONAL",
    "NOISE_NORMALIZATION_IDENTITY",
    "NoiseNormalization",
    "PatternDataset",
    "PatternObservation",
    "SUPPORTED_NOISE_NORMALIZATION_METHODS",
]
