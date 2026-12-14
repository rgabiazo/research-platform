"""Pattern aggregation and pair membership shared by the distance engines."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations

from ._distance import Vector, _PreparedMean, mean_vector
from .contracts import (
    DistanceEstimate,
    DistanceRequest,
    METRIC_CROSSNOBIS,
    NOISE_NORMALIZATION_IDENTITY,
    PatternDataset,
    _ordered_tuple,
    _real_number,
)
from .cv import condition_order, validate_cross_validation


@dataclass(frozen=True)
class Pair:
    index_a: int
    index_b: int
    condition_a: str
    condition_b: str
    units: tuple[str, ...]
    observation_count: int


@dataclass(frozen=True)
class Patterns:
    order: tuple[str, ...]
    units: tuple[str, ...]
    cells: dict[str, dict[str, Vector]]
    counts: dict[tuple[str, str], int]
    feature_count: int
    variances: Vector | None
    request: DistanceRequest

    def pairs(self, pair_keys: frozenset[frozenset[str]] | None = None) -> Iterator[Pair]:
        for (i, a), (j, b) in combinations(enumerate(self.order), 2):
            if pair_keys is not None and frozenset((a, b)) not in pair_keys:
                continue
            if self.request.metric == METRIC_CROSSNOBIS:
                units = tuple(u for u in self.units if u in self.cells[a] and u in self.cells[b])
                minimum = max(2, self.request.cross_validation.minimum_units)
                if len(units) < minimum:
                    raise ValueError(
                        f"Crossnobis requires at least {minimum} CV units with observations for conditions "
                        f"{a!r} and {b!r}; found {len(units)}."
                    )
            else:
                units = tuple(u for u in self.units if u in self.cells[a] or u in self.cells[b])
            count = sum(self.counts.get((c, u), 0) for c in (a, b) for u in units)
            yield Pair(i, j, a, b, units, count)

    def estimate(self, pair: Pair, distance: float, engine: str) -> DistanceEstimate:
        context: dict[str, object] = {
            "condition_index_a": pair.index_a,
            "condition_index_b": pair.index_b,
            "feature_count": self.feature_count,
            "observation_count": pair.observation_count,
        }
        if self.request.metric == METRIC_CROSSNOBIS:
            context["cv_labels"] = pair.units
        return DistanceEstimate(
            condition_id_a=pair.condition_a,
            condition_id_b=pair.condition_b,
            distance=distance,
            metric=self.request.metric,
            engine_name=engine,
            normalization_method=self.request.noise_normalization.method,
            cv_unit_count=len(pair.units),
            context=context,
        )


def _diagonal_variances(values: Sequence[float] | None, width: int) -> Vector:
    if values is None:
        raise ValueError("diagonal_variances are required for diagonal crossnobis normalization.")
    raw = _ordered_tuple(values, field_name="diagonal_variances")
    if len(raw) != width:
        raise ValueError(f"diagonal_variances length must match feature count ({len(raw)} != {width}).")
    message = "diagonal_variances must contain positive finite numeric values."
    variances = raw if isinstance(values, _PreparedMean) else tuple(
        _real_number(value, message=message) for value in raw
    )
    if any(value <= 0 for value in variances):
        raise ValueError(message)
    return variances


def aggregate_patterns(
    dataset: PatternDataset, request: DistanceRequest, diagonal_variances: Sequence[float] | None
) -> Patterns:
    units = tuple(dict.fromkeys(obs.cv_unit for obs in dataset.observations))
    width = len(dataset.feature_names)
    variances = None
    if request.metric == METRIC_CROSSNOBIS:
        order = validate_cross_validation(dataset, request.cross_validation, request.condition_order)
        if len(units) < 2:
            raise ValueError("Crossnobis requires at least two CV units.")
        if request.noise_normalization.method != NOISE_NORMALIZATION_IDENTITY:
            variances = _diagonal_variances(diagonal_variances, width)
    else:
        if request.noise_normalization.method != NOISE_NORMALIZATION_IDENTITY:
            raise ValueError("Diagonal variance normalization is only supported for crossnobis distances.")
        order = condition_order(dataset, request.condition_order)
        if len(order) < 2:
            raise ValueError(f"{request.metric} distance requires at least two conditions.")

    grouped: dict[tuple[str, str], list[Vector]] = {}
    for obs in dataset.observations:
        grouped.setdefault((obs.condition_id, obs.cv_unit), []).append(obs.features)
    cells: dict[str, dict[str, Vector]] = {condition: {} for condition in order}
    counts = {}
    for (condition, unit), rows in grouped.items():
        cells[condition][unit] = mean_vector(rows)
        counts[condition, unit] = len(rows)
    return Patterns(order, units, cells, counts, width, variances, request)
