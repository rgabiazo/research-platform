from __future__ import annotations

from dataclasses import replace
import math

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


@pytest.mark.parametrize("render", [rdm_long_rows_from_estimates, rdm_wide_rows_from_estimates])
def test_typed_cv_checks_entity_membership_and_shared_units(render) -> None:
    estimate = _estimate("a", "b", -1)
    for context in (
        {"cv_unit": "session", "cv_labels": ["01", "ses-01"]},
        {"cv_unit": "run", "cv_labels": ["01", "02"], "excluded_cv_labels": ["run-01"]},
        {"cv_unit": "subject", "excluded_cv_labels": ["01", "sub-01"]},
        {"cv_unit": "session", "cv_labels": ["ses-ses-01", "02"]},
        {"cv_unit": "unknown"}, {"cv_unit": None},
    ):
        with pytest.raises(ValueError):
            render([replace(estimate, context=context)])
    session = replace(_estimate("a", "c", 3), context={"cv_unit": "session"})
    with pytest.raises(ValueError, match="cv_unit"):
        render([session, replace(estimate, context={"cv_unit": "run"})])
    render([session, estimate])
    render([replace(estimate, context={"cv_labels": ["01", "run-01"]})])


def test_manual_rdm_accepts_two_retained_features() -> None:
    engine = "manual_diagonal_crossnobis_v1"
    estimate = DistanceEstimate(
        "a", "b", -1, "crossnobis", engine_name=engine, normalization_method="diagonal", cv_unit_count=2,
        context={"estimator": engine, "original_feature_count": 5, "dropped_feature_count": 3},
    )
    assert rdm_wide_rows_from_estimates([estimate])[0]["b"] == -1


def _manual_estimate(details, *, units=2, **context):
    return DistanceEstimate(
        "a", "b", -1, "crossnobis", engine_name="manual_diagonal_crossnobis_v1",
        normalization_method="diagonal", cv_unit_count=units,
        context={"run_pair_details": details, **context},
    )


@pytest.mark.parametrize("render", [rdm_long_rows_from_estimates, rdm_wide_rows_from_estimates])
def test_run_pair_details_match_the_declared_units(render) -> None:
    pair = {"run_id_i": "ses-03", "run_id_j": "04"}
    estimate = _manual_estimate([pair], cv_unit="session", valid_runs=["03", "ses-04"])
    render([estimate])
    for invalid in (
        _manual_estimate([dict(pair, run_id_j="03")], cv_unit="session"),
        _manual_estimate([pair], cv_unit="session", cv_labels=["03", "05"]),
        _manual_estimate([pair], cv_unit="session", excluded_cv_labels=["ses-04"]),
        _manual_estimate([pair], n_valid_runs=4),
        _manual_estimate([pair], units=10**100),
        _manual_estimate([{"run_id_i": "run-01", "run_id_j": "01"}]),
        _manual_estimate([pair, {"run_id_i": "04", "run_id_j": "03"}], cv_unit="session"),
        _manual_estimate([pair, dict(pair, run_id_j="05")], units=None),
        _manual_estimate([]), _manual_estimate(None), _manual_estimate([{}]), _manual_estimate([1]),
    ):
        with pytest.raises(ValueError):
            render([invalid])
    render([_manual_estimate([dict(pair, run_id_j="03")], cv_unit="custom")])
    render([replace(_estimate("a", "b", 2), context={"run_pair_details": "third-party"})])


def test_run_pair_details_reconcile_width_and_independent_rounding() -> None:
    pair = {"run_id_i": "1", "run_id_j": "2", "dot_product": 0.3, "distance": 0.1}
    assert pair["dot_product"] / 3 != pair["distance"]
    step = math.ulp(0)
    for details in (pair, dict(pair, dot_product=-0.3, distance=-0.1),
                    dict(pair, dot_product=7 * step, distance=2 * step),
                    # A dot of 4.5 steps and its third both round to even.
                    dict(pair, dot_product=4 * step, distance=2 * step)):
        estimate = _manual_estimate([details], feature_count=3)
        rdm_long_rows_from_estimates([replace(estimate, distance=details["distance"])])
    for change in (
        {"n_voxels_used": 2}, {"n_voxels_used": True}, {"distance": False},
        {"dot_product": math.inf}, {"distance": math.nan}, {"distance": "1e-500"},
        {"dot_product": 0.5}, {"distance": -0.1}, {"distance": math.nextafter(0.1, math.inf)},
        {"dot_product": step, "distance": 0}, {"dot_product": 7 * step, "distance": 3 * step},
    ):
        with pytest.raises(ValueError):
            estimate = _manual_estimate([{**pair, **change}], feature_count=3)
            rdm_long_rows_from_estimates([replace(estimate, distance=0.1)])


def test_manual_distance_matches_context_and_sole_pair() -> None:
    pair = {"run_id_i": "1", "run_id_j": "2"}
    for evidence in ({"distance": math.nextafter(-1, 0)}, {"dot_product": 2}):
        with pytest.raises(ValueError, match="run_pair_details"):
            rdm_long_rows_from_estimates([_manual_estimate([{**pair, **evidence}], feature_count=2)])
    for value in (1, False, None):
        with pytest.raises(ValueError, match="crossnobis"):
            rdm_long_rows_from_estimates([_manual_estimate([pair], crossnobis=value)])


def test_manual_distance_allows_independent_rounding_and_mixed_pair_evidence() -> None:
    pairs = [
        dict(run_id_i="1", run_id_j="2", dot_product=2**56),
        dict(run_id_i="1", run_id_j="3", distance=-(2**55)),
        dict(run_id_i="2", run_id_j="3", distance=-2),
    ]
    estimate = _manual_estimate(pairs, units=3, feature_count=2)
    # The two largest products may differ by one before rounding.
    rdm_long_rows_from_estimates([estimate])
    with pytest.raises(ValueError, match="run_pair_details"):
        rdm_wide_rows_from_estimates([replace(estimate, distance=10)])
    del pairs[-1]["distance"]
    rdm_long_rows_from_estimates([_manual_estimate(pairs, units=3, feature_count=2)])


def test_manual_distance_checks_subnormal_reports_without_a_tolerance_floor() -> None:
    step = math.ulp(0)
    pairs = [
        dict(run_id_i=i, run_id_j=j, distance=step)
        for i, j in (("1", "2"), ("2", "3"), ("3", "1"))
    ]
    estimate = _manual_estimate(pairs, units=3)
    rdm_long_rows_from_estimates([replace(estimate, distance=step)])
    with pytest.raises(ValueError, match="run_pair_details"):
        rdm_long_rows_from_estimates([replace(estimate, distance=-step)])


def _three_pairs(*reports):
    return [
        dict(run_id_i=i, run_id_j=j, **report)
        for (i, j), report in zip((("1", "2"), ("2", "3"), ("3", "1")), reports, strict=True)
    ]


@pytest.mark.parametrize("width", [None, 2, 4])
def test_manual_mean_respects_asymmetric_rounding_at_powers_of_two(width) -> None:
    values = (2**56, -(2**56), 14)
    pairs = _three_pairs(*(dict(distance=v, dot_product=width * v) if width else dict(distance=v) for v in values))
    estimate = _manual_estimate(pairs, units=3, **({"feature_count": width} if width else {}))
    # The first two terms can move down by at most 4 and 8, respectively.
    rdm_long_rows_from_estimates([replace(estimate, distance=14 / 3)])
    with pytest.raises(ValueError, match="run_pair_details"):
        rdm_long_rows_from_estimates([replace(estimate, distance=-0.5)])


@pytest.mark.parametrize("report,invalid", [
    ({"distance": 1}, math.nextafter(1, 2)),
    ({"distance": math.nextafter(1, 0), "dot_product": 3}, 1),
    ({"dot_product": 3}, math.nextafter(1, 2)),
])
def test_manual_mean_intersects_all_reports_with_ties_to_even(report, invalid) -> None:
    estimate = _manual_estimate(_three_pairs(report, report, report), units=3, feature_count=3)
    rdm_long_rows_from_estimates([replace(estimate, distance=report.get("distance", 1))])
    with pytest.raises(ValueError, match="run_pair_details"):
        rdm_long_rows_from_estimates([replace(estimate, distance=invalid)])


@pytest.mark.parametrize("dot,distance", [(1, -0.5), (-1, 0.5), (1, 0), (0, 1), (-1, -1)])
def test_manual_pair_without_width_requires_consistent_sign_and_minimum_width(dot, distance) -> None:
    pair = dict(run_id_i="1", run_id_j="2", dot_product=dot)
    estimate = _manual_estimate([pair])
    rdm_long_rows_from_estimates([replace(estimate, distance=dot / 2)])
    with pytest.raises(ValueError, match="run_pair_details"):
        rdm_long_rows_from_estimates([replace(estimate, distance=distance)])


@pytest.mark.parametrize("dots", [(1, 1, 1), (2, -1, 2)])
def test_manual_mean_requires_consistent_dot_sum_even_without_width(dots) -> None:
    pairs = _three_pairs(*(dict(dot_product=v) for v in dots))
    estimate = _manual_estimate(pairs, units=3)
    rdm_long_rows_from_estimates([replace(estimate, distance=0.5)])
    with pytest.raises(ValueError, match="run_pair_details"):
        rdm_long_rows_from_estimates([replace(estimate, distance=-0.1)])


@pytest.mark.parametrize("first,second,third,valid,invalid", [
    ({"dot_product": 4}, -3, 0.125, 0.125, -0.1),
    ({"dot_product": -4}, 3, -0.125, -0.125, 0.1),
    ({"dot_product": 4, "distance": 1}, -3, 0.125, 0.125, -0.1),
    ({"dot_product": 4}, -4, 0, 0, 0.1),
])
def test_manual_mixed_reports_share_one_unknown_width(first, second, third, valid, invalid) -> None:
    pairs = _three_pairs(first, {"dot_product": second}, {"distance": third})
    estimate = _manual_estimate(pairs, units=3)
    rdm_long_rows_from_estimates([replace(estimate, distance=valid)])  # Four retained features.
    with pytest.raises(ValueError, match="run_pair_details"):
        rdm_long_rows_from_estimates([replace(estimate, distance=invalid)])
    # An unreported third value could change the sign of the aggregate.
    del pairs[-1]["distance"]
    partial = _manual_estimate(pairs, units=3)
    rdm_long_rows_from_estimates([replace(partial, distance=invalid)])
