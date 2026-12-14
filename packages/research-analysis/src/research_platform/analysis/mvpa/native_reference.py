from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from ._distance import correlation, crossnobis, euclidean, mean_vector
from ._patterns import aggregate_patterns
from .contracts import (
    DistanceEstimate,
    DistanceRequest,
    METRIC_CORRELATION,
    METRIC_CROSSNOBIS,
    METRIC_EUCLIDEAN,
    PatternDataset,
)


@dataclass(frozen=True)
class NativeReferenceDistanceEngine:
    """Pure standard-library reference distance engine for MVPA contracts."""

    diagonal_variances: Sequence[float] | None = None

    name: ClassVar[str] = "native_reference"
    supported_metrics: ClassVar[frozenset[str]] = frozenset({METRIC_CROSSNOBIS, METRIC_EUCLIDEAN, METRIC_CORRELATION})

    def compute_distances(
        self,
        dataset: PatternDataset,
        request: DistanceRequest,
    ) -> tuple[DistanceEstimate, ...]:
        return self._compute_distances(dataset, request, pair_keys=None)

    def _compute_distances(
        self,
        dataset: PatternDataset,
        request: DistanceRequest,
        *,
        pair_keys: frozenset[frozenset[str]] | None,
    ) -> tuple[DistanceEstimate, ...]:
        if request.metric not in self.supported_metrics:
            supported = ", ".join(sorted(self.supported_metrics))
            raise ValueError(f"Unsupported distance metric {request.metric!r}. Use one of: {supported}.")

        patterns = aggregate_patterns(dataset, request, self.diagonal_variances)
        if request.metric == METRIC_CROSSNOBIS:
            estimates = []
            for pair in patterns.pairs(pair_keys):
                left = [patterns.cells[pair.condition_a][unit] for unit in pair.units]
                right = [patterns.cells[pair.condition_b][unit] for unit in pair.units]
                distance = crossnobis(left, right, patterns.variances)
                estimates.append(patterns.estimate(pair, distance, self.name))
            return tuple(estimates)

        means = {condition: mean_vector(tuple(cells.values())) for condition, cells in patterns.cells.items()}
        metric = euclidean if request.metric == METRIC_EUCLIDEAN else correlation
        return tuple(
            patterns.estimate(pair, metric(means[pair.condition_a], means[pair.condition_b]), self.name)
            for pair in patterns.pairs()
        )


__all__ = ["NativeReferenceDistanceEngine"]
