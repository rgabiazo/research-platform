from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from ._participants import check_manual_method, check_pair_support, original_feature_count
from .contracts import (
    METRIC_CORRELATION,
    METRIC_CROSSNOBIS,
    METRIC_EUCLIDEAN,
    DistanceEstimate,
    _count,
    _non_empty_label,
    _unique_labels,
)
from .tables import (
    DISTANCE_CONDITION_A_COLUMN,
    DISTANCE_CONDITION_B_COLUMN,
    DISTANCE_CV_UNIT_COUNT_COLUMN,
    DISTANCE_ENGINE_COLUMN,
    DISTANCE_METRIC_COLUMN,
    DISTANCE_NORMALIZATION_COLUMN,
    DISTANCE_VALUE_COLUMN,
    RDM_INDEX_COLUMN,
)


def rdm_long_rows_from_estimates(
    estimates: Iterable[DistanceEstimate],
    condition_order: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    estimate_list, resolved_order = _validated_estimates(estimates, condition_order)
    order_index = {condition_id: index for index, condition_id in enumerate(resolved_order)}

    return [
        _estimate_to_row(estimate, order_index=order_index)
        for estimate in sorted(estimate_list, key=lambda item: _pair_sort_key(item, order_index))
    ]


def rdm_wide_rows_from_estimates(
    estimates: Iterable[DistanceEstimate],
    condition_order: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    estimate_list, order = _validated_estimates(estimates, condition_order)
    if RDM_INDEX_COLUMN in order:
        raise ValueError(f"Condition ids must not collide with the wide RDM index column {RDM_INDEX_COLUMN!r}.")
    rows: dict[str, dict[str, Any]] = {}
    for condition in order:
        row: dict[str, Any] = {RDM_INDEX_COLUMN: condition}
        row.update(dict.fromkeys(order))
        row[condition] = 0.0
        rows[condition] = row
    for estimate in estimate_list:
        a, b = estimate.condition_id_a, estimate.condition_id_b
        rows[a][b] = rows[b][a] = estimate.distance
    return list(rows.values())


def _estimate_to_row(estimate: DistanceEstimate, *, order_index: dict[str, int]) -> dict[str, Any]:
    condition_id_a = estimate.condition_id_a
    condition_id_b = estimate.condition_id_b
    if order_index[condition_id_a] > order_index[condition_id_b]:
        condition_id_a, condition_id_b = condition_id_b, condition_id_a
    return {
        DISTANCE_CONDITION_A_COLUMN: condition_id_a,
        DISTANCE_CONDITION_B_COLUMN: condition_id_b,
        DISTANCE_VALUE_COLUMN: estimate.distance,
        DISTANCE_METRIC_COLUMN: estimate.metric,
        DISTANCE_ENGINE_COLUMN: estimate.engine_name,
        DISTANCE_NORMALIZATION_COLUMN: estimate.normalization_method,
        DISTANCE_CV_UNIT_COUNT_COLUMN: (
            int(estimate.context["cv_unit_count"]) if "cv_unit_count" in estimate.context else estimate.cv_unit_count
        ),
        "cv_labels": tuple(estimate.context["cv_labels"]) if "cv_labels" in estimate.context else None,
    }


def _pair_sort_key(estimate: DistanceEstimate, order_index: dict[str, int]) -> tuple[int, int]:
    index_a = order_index[estimate.condition_id_a]
    index_b = order_index[estimate.condition_id_b]
    return (index_a, index_b) if index_a <= index_b else (index_b, index_a)


def _validated_estimates(
    estimates: Iterable[DistanceEstimate], condition_order: Sequence[str] | None,
) -> tuple[list[DistanceEstimate], tuple[str, ...]]:
    observed: dict[str, None] = {}
    pairs: set[tuple[str, str]] = set()
    common: dict[str, Any] = {}
    items = list(estimates)
    for item in items:
        if not isinstance(item, DistanceEstimate):
            raise ValueError("RDM inputs must be DistanceEstimate values.")
        a, b = item.condition_id_a, item.condition_id_b
        observed[a] = observed[b] = None
        pair = (a, b) if a <= b else (b, a)
        if pair in pairs:
            raise ValueError("Provide at most one estimate per unordered condition pair.")
        pairs.add(pair)
        if a == b and item.distance != 0:
            raise ValueError("A self-distance must be zero.")
        if item.metric == METRIC_EUCLIDEAN and item.distance < 0:
            raise ValueError("Euclidean distances must be nonnegative.")
        if item.metric == METRIC_CORRELATION and not 0 <= item.distance <= 2:
            raise ValueError("Correlation distances must be between zero and two.")

        context = item.context
        manual = check_manual_method(context, item.engine_name, item.metric, item.normalization_method)
        evidence = {
            "metric": item.metric, "engine_name": item.engine_name, "normalization_method": item.normalization_method,
            "original_feature_count": original_feature_count(context, manual=manual),
        }
        for key in ("feature_space_id", "voxel_index_hash", "voxel_order", "roi_definition_id"):
            if key in context:
                evidence[key] = _non_empty_label(context[key], field_name=key)
        for key, value in evidence.items():
            if value is not None and common.setdefault(key, value) != value:
                raise ValueError(f"All RDM estimates must share the same {key}.")

        units = item.cv_unit_count
        if "cv_unit_count" in context:
            supplied = _count(context["cv_unit_count"], field_name="cv_unit_count")
            if units is not None and supplied != units:
                raise ValueError("cv_unit_count disagrees with the estimate context.")
            units = supplied
        observations = None
        if "observation_count" in context:
            observations = _count(context["observation_count"], field_name="observation_count")
        check_pair_support(
            context, endpoints=(a, b), units=units, observations=observations,
            manual=manual,
            crossnobis=item.metric == METRIC_CROSSNOBIS and a != b,
        )

    order = _unique_labels(tuple(observed) if condition_order is None else condition_order, field_name="condition_order")
    missing = observed.keys() - set(order)
    if missing:
        raise ValueError(f"condition_order is missing estimated conditions: {', '.join(sorted(missing))}.")
    return items, order


__all__ = [
    "rdm_long_rows_from_estimates",
    "rdm_wide_rows_from_estimates",
]
