from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import math
import sys

import pytest

from research_platform.analysis.mvpa import (
    METRIC_CROSSNOBIS,
    DistanceEstimate,
    PreparedMvpaDistanceRow,
    distance_summary_rows_from_estimates,
    distance_summary_rows_from_long_rows,
    prepared_mvpa_distance_summary_rows,
    summarize_prepared_mvpa_distances,
)


def test_grouped_long_rows_are_summarized_deterministically() -> None:
    rows = [
        {"contrast": "b_vs_c", "metric": "crossnobis", "distance": 6.0},
        {"contrast": "a_vs_b", "metric": "crossnobis", "distance": 1.0},
        {"contrast": "b_vs_c", "metric": "crossnobis", "distance": 4.0},
        {"contrast": "a_vs_b", "metric": "crossnobis", "distance": 3.0},
    ]

    summary_rows = distance_summary_rows_from_long_rows(rows, group_by=["contrast", "metric"])

    assert [list(row) for row in summary_rows] == [
        [
            "contrast",
            "metric",
            "n",
            "mean_distance",
            "std_distance",
            "sem_distance",
            "min_distance",
            "max_distance",
        ],
        [
            "contrast",
            "metric",
            "n",
            "mean_distance",
            "std_distance",
            "sem_distance",
            "min_distance",
            "max_distance",
        ],
    ]
    assert summary_rows == [
        {
            "contrast": "a_vs_b",
            "metric": "crossnobis",
            "n": 2,
            "mean_distance": 2.0,
            "std_distance": pytest.approx(math.sqrt(2.0)),
            "sem_distance": pytest.approx(1.0),
            "min_distance": 1.0,
            "max_distance": 3.0,
        },
        {
            "contrast": "b_vs_c",
            "metric": "crossnobis",
            "n": 2,
            "mean_distance": 5.0,
            "std_distance": pytest.approx(math.sqrt(2.0)),
            "sem_distance": pytest.approx(1.0),
            "min_distance": 4.0,
            "max_distance": 6.0,
        },
    ]


def test_distance_estimates_can_group_by_context_and_preserve_negative_distances() -> None:
    estimates = [
        _estimate("a", "b", -2.0, context={"analysis_unit": "unit-a"}),
        _estimate("a", "c", 4.0, context={"analysis_unit": "unit-a"}),
        _estimate("b", "c", 7.5, context={"analysis_unit": "unit-b"}),
    ]

    summary_rows = distance_summary_rows_from_estimates(estimates, group_by=["analysis_unit"])

    assert summary_rows == [
        {
            "analysis_unit": "unit-a",
            "n": 2,
            "mean_distance": 1.0,
            "std_distance": pytest.approx(math.sqrt(18.0)),
            "sem_distance": pytest.approx(3.0),
            "min_distance": -2.0,
            "max_distance": 4.0,
        },
        {
            "analysis_unit": "unit-b",
            "n": 1,
            "mean_distance": 7.5,
            "std_distance": None,
            "sem_distance": None,
            "min_distance": 7.5,
            "max_distance": 7.5,
        },
    ]


def test_empty_long_rows_with_no_groups_return_empty_summary_row() -> None:
    assert distance_summary_rows_from_long_rows([], group_by=()) == [
        {
            "n": 0,
            "mean_distance": None,
            "std_distance": None,
            "sem_distance": None,
            "min_distance": None,
            "max_distance": None,
        }
    ]


def test_empty_long_rows_with_groups_return_no_rows() -> None:
    assert distance_summary_rows_from_long_rows([], group_by=["contrast"]) == []


def test_singleton_has_no_sample_variance_estimate() -> None:
    assert distance_summary_rows_from_long_rows([{"distance": 7.5}], group_by=()) == [
        {
            "n": 1,
            "mean_distance": 7.5,
            "std_distance": None,
            "sem_distance": None,
            "min_distance": 7.5,
            "max_distance": 7.5,
        }
    ]


@pytest.mark.parametrize(
    "row",
    [
        {},
        {"distance": math.nan},
        {"distance": math.inf},
        {"distance": -math.inf},
        {"distance": True},
        {"distance": "not-numeric"},
    ],
)
def test_invalid_or_missing_long_row_distances_raise_value_error(row: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        distance_summary_rows_from_long_rows([row], group_by=())


def test_missing_requested_long_row_group_field_raises_value_error() -> None:
    with pytest.raises(ValueError, match="missing requested group field"):
        distance_summary_rows_from_long_rows([{"distance": 1.0}], group_by=["contrast"])


def test_empty_group_by_field_name_raises_value_error() -> None:
    with pytest.raises(ValueError, match="empty field"):
        distance_summary_rows_from_long_rows([{"distance": 1.0}], group_by=[""])


def test_duplicate_group_by_field_name_raises_value_error() -> None:
    with pytest.raises(ValueError, match="unique"):
        distance_summary_rows_from_long_rows(
            [{"distance": 1.0, "contrast": "a_vs_b"}],
            group_by=["contrast", "contrast"],
        )


@pytest.mark.parametrize("context_key", ["metric", "n"])
def test_distance_estimate_context_key_collisions_raise_value_error(context_key: str) -> None:
    with pytest.raises(ValueError, match="collides"):
        distance_summary_rows_from_estimates(
            [_estimate("a", "b", 1.0, context={context_key: "collision"})],
            group_by=(),
        )


@pytest.mark.parametrize(
    "first, second, mean",
    [
        (1e15 + 0.5, 1e15 + 0.625, 1e15 + 0.5),
        (1e-186, 3e-186, 2e-186),
        (1e155, 3e155, 2e155),
        (1e308, 1e308, 1e308),
        (-1e308, 1e308, 0.0),
    ],
)
def test_two_row_sample_moments_across_scales(first, second, mean) -> None:
    rows = [{"distance": first}, {"distance": second}]
    summary, = distance_summary_rows_from_long_rows(rows)
    assert summary == distance_summary_rows_from_estimates([_estimate("a", "b", x) for x in (first, second)])[0]
    assert summary == summarize_prepared_mvpa_distances(rows, group_by=()).summary_rows[0]
    # For two rows the SEM is half the absolute difference. Halve before subtracting at large scales.
    sem = second / 2 - first / 2
    assert summary["mean_distance"] == mean
    assert summary["std_distance"] == pytest.approx(sem * math.sqrt(2), rel=1e-15, abs=0)
    assert summary["sem_distance"] == pytest.approx(sem, rel=1e-15, abs=0)


@pytest.mark.parametrize(
    "values",
    [
        [-sys.float_info.max, sys.float_info.max],
        [0.0, math.ulp(0.0)],
        [0.0, 0.0, 0.0, math.ulp(0.0), -math.ulp(0.0)],
    ],
)
def test_unrepresentable_mean_sd_or_sem_requests_rescaling(values) -> None:
    rows = [{"distance": value} for value in values]
    with pytest.raises(ValueError, match="Rescale"):
        distance_summary_rows_from_long_rows(rows)
    result = summarize_prepared_mvpa_distances(rows, group_by=())
    assert result.errors and "Rescale" in result.errors[0]
    assert not result.summary_rows
    with pytest.raises(ValueError, match="Rescale"):
        prepared_mvpa_distance_summary_rows(rows, group_by=())


def test_finite_subnormal_sem_has_explicit_precision_diagnostic() -> None:
    rows = [{"distance": 0.0}, {"distance": sys.float_info.min}]
    with pytest.raises(ValueError, match="normal binary64 range"):
        distance_summary_rows_from_long_rows(rows)


def _prepared(distance: float) -> PreparedMvpaDistanceRow:
    return PreparedMvpaDistanceRow("g", {}, "a", "b", distance, "crossnobis", "native_reference", "identity")


def _check_invalid_scalar(value: object) -> None:
    with pytest.raises(ValueError):
        _estimate("a", "b", value)
    with pytest.raises(ValueError):
        _prepared(value)
    with pytest.raises(ValueError, match="row 1"):
        distance_summary_rows_from_long_rows([{"distance": value}])
    result = summarize_prepared_mvpa_distances([{"distance": value}], group_by=())
    assert result.qc_rows[0].code == "invalid_distance"
    assert result.qc_rows[0].source_row_index == 0


@pytest.mark.parametrize("value", [True, 1j, Decimal("1e-600"), pytest.param(10**500, id="huge_int")])
def test_nonreal_and_out_of_range_distances_are_rejected(value) -> None:
    _check_invalid_scalar(value)


def test_numpy_real_scalars_but_no_boolean_complex_or_array_distances() -> None:
    np = pytest.importorskip("numpy")
    for value in (np.bool_(True), np.complex128(2 + 1j), np.array(2.0)):
        _check_invalid_scalar(value)
    assert _prepared(np.float32(1.25)).distance == 1.25


@pytest.mark.parametrize("unit", ["D", "ns"])
def test_temporal_scalars_are_neither_distances_nor_numeric_group_labels(unit) -> None:
    np = pytest.importorskip("numpy")
    value = np.timedelta64(2, unit)
    rows = [{"id": value, "distance": 1.0}]
    with pytest.raises(ValueError):
        distance_summary_rows_from_long_rows(rows, ("id",))
    assert summarize_prepared_mvpa_distances(rows, group_by=("id",)).errors
    _check_invalid_scalar(value)


@pytest.mark.parametrize("value", ["-1.25", Decimal("-1.25"), Fraction(-5, 4)])
def test_distance_constructors_preserve_representable_numbers_and_numeric_text(value) -> None:
    assert _estimate("a", "b", value).distance == _prepared(value).distance == -1.25


@pytest.mark.parametrize("value", ["1e-600", "1e_10", "1__2"])
def test_numeric_text_requires_valid_float_syntax_without_underflow(value) -> None:
    _check_invalid_scalar(value)


def test_numeric_text_supported_only_by_constructors() -> None:
    assert _prepared("1_250.0e-3").distance == 1.25
    assert _prepared("-0.0e-999").distance == 0
    with pytest.raises(ValueError):
        distance_summary_rows_from_long_rows([{"distance": "1.25"}])
    assert summarize_prepared_mvpa_distances([{"distance": "1.25"}], group_by=()).errors


def test_group_order_preserves_integer_precision_and_optional_fields() -> None:
    ids = [2**60 + 1, None, 2**60]
    rows = [{"id": label, "distance": 1.0} for label in ids]
    assert [row["id"] for row in distance_summary_rows_from_long_rows(rows, ("id",))] == [None, 2**60, 2**60 + 1]


def test_numeric_labels_canonicalize_exact_integers_without_merging_large_ids() -> None:
    rows = [{"id": label, "distance": 1} for label in (2**60 + 1, float(2**60), -0.0, 0, 0.5)]
    results = prepared_mvpa_distance_summary_rows(rows, group_by=("id",))
    assert [(row["id"], row["n"]) for row in results] == [(0, 2), (0.5, 1), (2**60, 1), (2**60 + 1, 1)]
    assert type(results[0]["id"]) is int


@pytest.mark.parametrize("labels", [(True, 1), (1, "1"), (True, "true")])
def test_group_labels_must_be_unambiguous_in_memory_and_on_export(labels) -> None:
    rows = [{"id": label, "distance": 1.0} for label in labels]
    with pytest.raises(ValueError):
        distance_summary_rows_from_long_rows(rows, ("id",))
    for order in (rows, rows[::-1]):
        result = summarize_prepared_mvpa_distances(order, group_by=("id",))
        assert result.errors and not result.summary_rows


def test_flat_and_nested_group_keys_must_agree_even_across_boolean_aliases() -> None:
    row = {"id": 1, "group_key": {"id": True}, "distance": 1.0}
    with pytest.raises(ValueError, match="group_key"):
        distance_summary_rows_from_long_rows([row], ("id",))
    assert summarize_prepared_mvpa_distances(row, group_by=("id",)).errors


@pytest.mark.parametrize("nested", [{"id": 2}, {"condition_id_a": "b"}])
def test_estimate_context_group_key_must_agree_with_flat_and_standard_fields(nested) -> None:
    estimate = _estimate("a", "b", 1.0, context={"id": 1, "group_key": nested})
    with pytest.raises(ValueError, match="group_key"):
        distance_summary_rows_from_estimates([estimate], group_by=("id",))


@pytest.mark.parametrize("field", ["n", "mean_distance", "sem_distance"])
def test_group_fields_cannot_be_overwritten_by_summary_columns(field) -> None:
    rows = [{field: "group", "distance": 1.0}]
    with pytest.raises(ValueError, match="reserved"):
        distance_summary_rows_from_long_rows(rows, (field,))
    with pytest.raises(ValueError, match="reserved"):
        summarize_prepared_mvpa_distances(rows, group_by=(field,))


def _estimate(
    condition_id_a: str,
    condition_id_b: str,
    distance: float,
    *,
    context: dict[str, object] | None = None,
) -> DistanceEstimate:
    return DistanceEstimate(
        condition_id_a=condition_id_a,
        condition_id_b=condition_id_b,
        distance=distance,
        metric=METRIC_CROSSNOBIS,
        engine_name="native_reference",
        normalization_method="identity",
        cv_unit_count=2,
        context=context or {},
    )
