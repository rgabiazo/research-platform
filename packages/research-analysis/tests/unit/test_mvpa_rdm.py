from __future__ import annotations

from dataclasses import replace

import pytest

from research_platform.analysis.mvpa import METRIC_CROSSNOBIS, DistanceEstimate
from research_platform.analysis.mvpa import rdm_long_rows_from_estimates, rdm_wide_rows_from_estimates


def _estimate(condition_id_a: str, condition_id_b: str, distance: float) -> DistanceEstimate:
    return DistanceEstimate(
        condition_id_a=condition_id_a,
        condition_id_b=condition_id_b,
        distance=distance,
        metric=METRIC_CROSSNOBIS,
        engine_name="fake",
        normalization_method="identity",
        cv_unit_count=2,
    )


def test_rdm_long_rows_are_deterministic() -> None:
    rows = rdm_long_rows_from_estimates(
        [
            _estimate("c", "b", 1.0),
            _estimate("b", "a", 2.0),
            _estimate("c", "a", 3.0),
        ],
        condition_order=["a", "b", "c"],
    )

    assert [(row["condition_id_a"], row["condition_id_b"], row["distance"]) for row in rows] == [
        ("a", "b", 2.0),
        ("a", "c", 3.0),
        ("b", "c", 1.0),
    ]
    assert rows[0]["metric"] == METRIC_CROSSNOBIS
    assert rows[0]["engine_name"] == "fake"


def test_rdm_wide_rows_are_symmetric_and_diagonal_zero() -> None:
    rows = rdm_wide_rows_from_estimates(
        [
            _estimate("c", "b", 1.0),
            _estimate("b", "a", 2.0),
            _estimate("c", "a", 3.0),
        ],
        condition_order=["a", "b", "c"],
    )

    assert rows == [
        {"condition_id": "a", "a": 0.0, "b": 2.0, "c": 3.0},
        {"condition_id": "b", "a": 2.0, "b": 0.0, "c": 1.0},
        {"condition_id": "c", "a": 3.0, "b": 1.0, "c": 0.0},
    ]


def test_rdm_wide_rejects_duplicate_empty_and_index_collision_condition_ids() -> None:
    with pytest.raises(ValueError, match="unique"):
        rdm_wide_rows_from_estimates([], condition_order=["a", "a"])
    with pytest.raises(ValueError, match="empty"):
        rdm_wide_rows_from_estimates([], condition_order=["a", ""])
    with pytest.raises(ValueError, match="index column"):
        rdm_wide_rows_from_estimates([], condition_order=["a", "condition_id"])


@pytest.mark.parametrize("build", [rdm_long_rows_from_estimates, rdm_wide_rows_from_estimates])
@pytest.mark.parametrize("order", ["ab", {"a", "b"}, {"a": 1, "b": 2}, [1, "b"], [" a", "b"]])
def test_rdm_requires_ordered_exact_text(build, order) -> None:
    with pytest.raises(ValueError, match="condition_order"):
        build([], condition_order=order)


@pytest.mark.parametrize("build", [rdm_long_rows_from_estimates, rdm_wide_rows_from_estimates])
@pytest.mark.parametrize("estimates", [
    [object()],
    [_estimate("a", "a", 1)],
    [_estimate("a", "a", 0)] * 2,
    [_estimate("a", "b", 1), _estimate("b", "a", 1)],
    [replace(_estimate("a", "b", 1), cv_unit_count=1)],
    [replace(_estimate("a", "b", -1), metric="euclidean")],
    [replace(_estimate("a", "b", -0.1), metric="correlation")],
    [replace(_estimate("a", "b", 2.1), metric="correlation")],
])
def test_rdm_rejects_ambiguous_pairs_and_impossible_distances(build, estimates) -> None:
    with pytest.raises(ValueError):
        build(estimates)


@pytest.mark.parametrize("build", [rdm_long_rows_from_estimates, rdm_wide_rows_from_estimates])
@pytest.mark.parametrize("changes", [
    {"metric": "euclidean"}, {"engine_name": "other"}, {"normalization_method": "diagonal"},
    {"context": {"feature_count": 3}}, {"context": {"feature_space_id": "other"}},
    {"context": {"feature_count": 4, "retained_feature_count": 3}},
    {"context": {"feature_count": 5, "original_feature_count": 4}},
    {"context": {"feature_count": 3, "original_feature_count": 4, "dropped_feature_count": 2}},
    {"context": {"feature_count": True}}, {"context": {"cv_labels": ["x", "x"]}},
    {"context": {"cv_labels": ["x"]}}, {"context": {"cv_labels": "xy"}},
    {"context": {"cv_labels": ["x", " y"]}},
    {"context": {"cv_labels": ["x", "y"], "excluded_cv_labels": ["y"]}},
])
def test_rdm_checks_method_and_pair_support(build, changes: dict) -> None:
    first = replace(_estimate("a", "b", 1), context={"feature_count": 4, "feature_space_id": "grid"})
    with pytest.raises(ValueError):
        build([first, replace(_estimate("a", "c", 1), **changes)])


def test_rdm_retains_pair_specific_support_and_missing_distances() -> None:
    estimates = [
        replace(_estimate("b", "a", -2), context={
            "feature_count": 3, "original_feature_count": 4, "dropped_feature_count": 1, "cv_labels": ["y", "x"],
        }),
        replace(_estimate("c", "a", 0), context={"feature_count": 4, "cv_labels": ("y", "z")}),
        replace(_estimate("b", "b", 0), cv_unit_count=0),
    ]
    rows = rdm_long_rows_from_estimates(estimates, ["a", "b", "c"])
    assert [(r["condition_id_a"], r["condition_id_b"], r["distance"], r["cv_labels"]) for r in rows] == [
        ("a", "b", -2, ("y", "x")), ("a", "c", 0, ("y", "z")), ("b", "b", 0, None),
    ]
    assert rdm_wide_rows_from_estimates(estimates, ["a", "b", "c"]) == [
        {"condition_id": "a", "a": 0, "b": -2, "c": 0},
        {"condition_id": "b", "a": -2, "b": 0, "c": None},
        {"condition_id": "c", "a": 0, "b": None, "c": 0},
    ]


@pytest.mark.parametrize("build", [rdm_long_rows_from_estimates, rdm_wide_rows_from_estimates])
@pytest.mark.parametrize("change", [
    {"metric": "euclidean"}, {"normalization_method": "identity"}, {"context": {"estimator": "other"}},
    {"context": {"feature_count": 1}}, {"context": {"original_feature_count": 3, "dropped_feature_count": 2}},
    {"engine_name": "other", "context": {"estimator": "manual_diagonal_crossnobis_v1"}},
])
def test_manual_rdm_requires_consistent_estimator_and_retained_width(build, change: dict) -> None:
    estimate = replace(_estimate("a", "b", 1), engine_name="manual_diagonal_crossnobis_v1",
                       normalization_method="diagonal")
    with pytest.raises(ValueError):
        build([replace(estimate, **change)])


def test_long_rdm_retains_context_only_unit_count_for_custom_engine() -> None:
    estimate = replace(_estimate("a", "b", -1), cv_unit_count=None,
                       context={"estimator": "custom", "feature_count": 1, "cv_unit_count": 3})
    assert rdm_long_rows_from_estimates([estimate])[0]["cv_unit_count"] == 3


def test_manual_rdm_accepts_two_retained_features() -> None:
    engine = "manual_diagonal_crossnobis_v1"
    estimate = DistanceEstimate(
        "a", "b", -1, "crossnobis", engine_name=engine, normalization_method="diagonal", cv_unit_count=2,
        context={"estimator": engine, "original_feature_count": 5, "dropped_feature_count": 3},
    )
    assert rdm_wide_rows_from_estimates([estimate])[0]["b"] == -1
