from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import importlib
import math
from typing import Any, ClassVar

from ._patterns import Patterns, aggregate_patterns
from .contracts import (
    DistanceEstimate,
    DistanceRequest,
    METRIC_CROSSNOBIS,
    PatternDataset,
)


_CONDITION_DESCRIPTOR = "condition"
_CV_DESCRIPTOR = "cv_unit"
_CHANNEL_DESCRIPTOR = "feature_index"


@dataclass(frozen=True)
class _OptionalDependencies:
    np: Any
    data: Any
    rdm: Any


@dataclass(frozen=True)
class RsatoolboxDistanceEngine:
    """Optional rsatoolbox-backed crossnobis adapter for MVPA distances."""

    diagonal_variances: Sequence[float] | None = None

    name: ClassVar[str] = "rsatoolbox"
    supported_metrics: ClassVar[frozenset[str]] = frozenset({METRIC_CROSSNOBIS})

    def compute_distances(
        self,
        dataset: PatternDataset,
        request: DistanceRequest,
    ) -> tuple[DistanceEstimate, ...]:
        if request.metric not in self.supported_metrics:
            supported = ", ".join(sorted(self.supported_metrics))
            raise ValueError(f"Unsupported distance metric {request.metric!r}. Use one of: {supported}.")
        if not request.cross_validation.require_balanced_units:
            raise ValueError("RsatoolboxDistanceEngine requires balanced CV units.")

        patterns = aggregate_patterns(dataset, request, self.diagonal_variances)
        if patterns.variances is not None and not math.isfinite(1.0 / min(patterns.variances)):
            raise ValueError("Diagonal precision exceeds the rsatoolbox float range. Rescale the variances.")
        deps = _require_rsatoolbox()
        try:
            rsa_dataset = _to_rsatoolbox_dataset(deps, patterns)
            noise = _noise_precision(deps, patterns.variances, feature_count=patterns.feature_count)
            rsa_rdms = deps.rdm.calc_rdm(
                rsa_dataset,
                method=METRIC_CROSSNOBIS,
                descriptor=_CONDITION_DESCRIPTOR,
                noise=noise,
                cv_descriptor=_CV_DESCRIPTOR,
            )
            matrix = _rdm_matrix(rsa_rdms, condition_count=len(patterns.order))
        except Exception as exc:  # pragma: no cover - exercised when third-party APIs drift.
            raise RuntimeError(
                "rsatoolbox crossnobis computation failed in the optional MVPA adapter. "
                "The adapter did not fall back to native_reference."
            ) from exc

        estimates = []
        for pair in patterns.pairs():
            # rsatoolbox averages channels. Restore the platform's feature sum.
            distance = float(matrix[pair.index_a][pair.index_b]) * patterns.feature_count
            if not math.isfinite(distance):
                raise RuntimeError("Crossnobis distance returned by rsatoolbox must be finite.")
            estimates.append(patterns.estimate(pair, distance, self.name))
        return tuple(estimates)


def _require_rsatoolbox() -> _OptionalDependencies:
    try:
        np = importlib.import_module("numpy")
    except ImportError as exc:
        raise RuntimeError(
            "Optional dependency 'numpy' is required to use RsatoolboxDistanceEngine. "
            "The adapter did not fall back to native_reference."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            "Optional dependency 'numpy' could not be imported for RsatoolboxDistanceEngine. "
            "The adapter did not fall back to native_reference."
        ) from exc

    try:
        importlib.import_module("rsatoolbox")
        data = importlib.import_module("rsatoolbox.data")
        rdm = importlib.import_module("rsatoolbox.rdm")
    except ImportError as exc:
        raise RuntimeError(
            "Optional dependency 'rsatoolbox' is required to use RsatoolboxDistanceEngine. "
            "The adapter did not fall back to native_reference."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            "Optional dependency 'rsatoolbox' could not be imported for RsatoolboxDistanceEngine. "
            "The adapter did not fall back to native_reference."
        ) from exc

    if not hasattr(data, "Dataset") or not hasattr(rdm, "calc_rdm"):
        raise RuntimeError("Installed rsatoolbox does not provide the expected API.")

    return _OptionalDependencies(np=np, data=data, rdm=rdm)


def _to_rsatoolbox_dataset(deps: _OptionalDependencies, patterns: Patterns) -> Any:
    measurements = []
    condition_descriptors = []
    cv_descriptors = []
    for i, unit in enumerate(patterns.units):
        for j, condition in enumerate(patterns.order):
            measurements.append(patterns.cells[condition][unit])
            condition_descriptors.append(j)
            cv_descriptors.append(i)

    return deps.data.Dataset(
        measurements=deps.np.asarray(measurements, dtype=float),
        descriptors={"source": "research-platform"},
        obs_descriptors={
            _CONDITION_DESCRIPTOR: deps.np.asarray(condition_descriptors, dtype=int),
            _CV_DESCRIPTOR: deps.np.asarray(cv_descriptors, dtype=int),
        },
        channel_descriptors={_CHANNEL_DESCRIPTOR: deps.np.arange(patterns.feature_count, dtype=int)},
    )


def _noise_precision(
    deps: _OptionalDependencies,
    diagonal_variances: Sequence[float] | None,
    *,
    feature_count: int,
) -> Any:
    if diagonal_variances is None:
        return None
    precision = deps.np.zeros((feature_count, feature_count), dtype=float)
    for index, variance in enumerate(diagonal_variances):
        precision[index, index] = 1.0 / variance
    return precision


def _rdm_matrix(rsa_rdms: Any, *, condition_count: int) -> Any:
    get_matrices = getattr(rsa_rdms, "get_matrices", None)
    if not callable(get_matrices):
        raise RuntimeError("rsatoolbox returned an unexpected result shape.")

    matrices = get_matrices()
    shape = getattr(matrices, "shape", None)
    expected_shape = (1, condition_count, condition_count)
    if shape != expected_shape:
        raise RuntimeError(f"rsatoolbox returned an unexpected RDM matrix shape {shape!r}; expected {expected_shape!r}.")
    return matrices[0]


__all__ = ["RsatoolboxDistanceEngine"]
