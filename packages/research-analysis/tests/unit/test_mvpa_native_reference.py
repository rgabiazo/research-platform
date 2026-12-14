from __future__ import annotations

from fractions import Fraction
import math

import pytest

from research_platform.analysis.mvpa import (
    CrossValidationSpec,
    METRIC_CORRELATION,
    METRIC_CROSSNOBIS,
    METRIC_EUCLIDEAN,
    NOISE_NORMALIZATION_DIAGONAL,
    NativeReferenceDistanceEngine,
    NoiseNormalization,
    DistanceRequest,
    PatternDataset,
    PatternObservation,
    pattern_dataset_from_rows,
)


def _dataset(rows: list[dict[str, object]], feature_columns: list[str] | None = None):
    return pattern_dataset_from_rows(rows, feature_columns=feature_columns or ["f1", "f2"])


def _patterns(*rows):
    return PatternDataset(
        [PatternObservation(str(i), condition, unit, vector) for i, (condition, unit, vector) in enumerate(rows)],
        [f"f{i}" for i in range(len(rows[0][2]))],
    )


def _descriptive(metric, left, right):
    dataset = _patterns(("a", "u", left), ("b", "u", right))
    return NativeReferenceDistanceEngine().compute_distances(dataset, DistanceRequest(metric))[0].distance


@pytest.mark.parametrize("scale", [1e-205, 1e155])
def test_euclidean_avoids_squaring_outside_float_range(scale) -> None:
    assert _descriptive(METRIC_EUCLIDEAN, [scale], [0]) == scale


@pytest.mark.parametrize("scale", [1e-128, 1e128, 1e308])
def test_correlation_ignores_scale(scale) -> None:
    assert _descriptive(METRIC_CORRELATION, [-scale, scale], [scale, -scale]) == pytest.approx(2)


def test_correlation_retains_small_differences_at_large_offsets() -> None:
    assert _descriptive(METRIC_CORRELATION, [1e15 + 0.5, 1e15 + 0.625], [1, 2]) == 0


@pytest.mark.parametrize("value", [0.2, 1e308])
def test_constant_vectors_are_undefined_even_when_the_sum_rounds_or_overflows(value) -> None:
    with pytest.raises(ValueError, match="constant"):
        _descriptive(METRIC_CORRELATION, [value] * 3, [1, 2, 3])


def test_descriptive_means_weight_all_available_units_equally() -> None:
    dataset = _patterns(("a", "u", [0]), ("a", "u", [2]), ("a", "v", [5]), ("b", "w", [0]))
    (estimate,) = NativeReferenceDistanceEngine().compute_distances(dataset, DistanceRequest(METRIC_EUCLIDEAN))
    assert estimate.distance == 3
    assert estimate.cv_unit_count == 3
    assert estimate.context["observation_count"] == 4


@pytest.mark.parametrize(
    "repeats,baseline,second_delta,expected",
    [
        ([1e15 + 0.5, 1e15 + 0.625], 1e15 + 0.5, 1, 0.0625),
        ([1e20, 1, -1e20], 0, 3, 1),
        ([1e308, 1e308], 0, 1, 1e308),
    ],
)
def test_repeated_patterns_retain_the_contrast_before_rounding(repeats, baseline, second_delta, expected) -> None:
    for order in (repeats, repeats[::-1]):
        dataset = _patterns(
            *(("a", "u", [value]) for value in order),
            ("b", "u", [baseline]), ("a", "v", [second_delta]), ("b", "v", [0]),
        )
        (estimate,) = NativeReferenceDistanceEngine().compute_distances(dataset, DistanceRequest(METRIC_CROSSNOBIS))
        assert estimate.distance == expected


@pytest.mark.parametrize("scale", [5e-324, 1e-208, 1e208])
def test_diagonal_crossnobis_respects_variance_before_rounding_products(scale) -> None:
    dataset = _patterns(("a", "u", [scale]), ("b", "u", [0]), ("a", "v", [scale]), ("b", "v", [0]))
    request = DistanceRequest(METRIC_CROSSNOBIS, noise_normalization=NoiseNormalization("diagonal"))
    engine = NativeReferenceDistanceEngine(diagonal_variances=[scale])
    assert engine.compute_distances(dataset, request)[0].distance == scale


@pytest.mark.parametrize("scale", [1e-199, 1e199])
def test_crossnobis_outside_float_range_requires_rescaling(scale) -> None:
    dataset = _patterns(("a", "u", [scale]), ("b", "u", [0]), ("a", "v", [scale]), ("b", "v", [0]))
    with pytest.raises(ValueError, match="(?i)rescale"):
        NativeReferenceDistanceEngine().compute_distances(dataset, DistanceRequest(METRIC_CROSSNOBIS))


def test_tiny_diagonal_contribution_does_not_hide_a_representable_sum() -> None:
    dataset = _patterns(
        ("a", "u", [1e-199, 1]), ("b", "u", [0, 0]),
        ("a", "v", [1e-199, 1]), ("b", "v", [0, 0]),
    )
    request = DistanceRequest(METRIC_CROSSNOBIS, noise_normalization=NoiseNormalization("diagonal"))
    (estimate,) = NativeReferenceDistanceEngine([3, 5]).compute_distances(dataset, request)
    assert estimate.distance == 0.2


@pytest.mark.parametrize("variances", [None, [3, 5], list(range(3, 35))])
def test_feature_cancellation_keeps_the_small_contrast(variances) -> None:
    padding = [0] * (len(variances or []) - 2)
    dataset = _patterns(
        ("a", "u", [1e19, -1e19, *padding]), ("b", "u", [1, 0, *padding]),
        ("a", "v", variances or [1, 1]), ("b", "v", [0, 0, *padding]),
    )
    normalization = NoiseNormalization("diagonal" if variances else "identity")
    request = DistanceRequest(METRIC_CROSSNOBIS, noise_normalization=normalization)
    (estimate,) = NativeReferenceDistanceEngine(variances).compute_distances(dataset, request)
    assert estimate.distance == -1


@pytest.mark.parametrize("width", [16, 17, 64])
@pytest.mark.parametrize("third,expected", [(0, 1), (-1.5, 0.5), (-3, 0)])
def test_zero_padding_preserves_diagonal_cancellation(width, third, expected) -> None:
    # (x + 1)^2 - x(x + 2) + third / 3 = 1 + third / 3.
    x = 1e20
    pad = [0] * (width - 3)
    dataset = _patterns(
        ("a", "u", [x, x, 1, *pad]), ("b", "u", [-1, -2, 0, *pad]),
        ("a", "v", [x, -2 * x, third, *pad]), ("b", "v", [-1, 0, 0, *pad]),
    )
    request = DistanceRequest(METRIC_CROSSNOBIS, noise_normalization=NoiseNormalization("diagonal"))
    engine = NativeReferenceDistanceEngine(range(1, width + 1))
    assert engine.compute_distances(dataset, request)[0].distance == expected


def test_exact_cancellation_is_distinct_from_diagonal_underflow() -> None:
    # The first two nonzero terms are 1/3 and -2/6.
    request = DistanceRequest(METRIC_CROSSNOBIS, noise_normalization=NoiseNormalization("diagonal"))
    engine = NativeReferenceDistanceEngine(range(1, 18))
    vector = [0, 0, 1, 0, 0, -2] + [0] * 11

    def distance():
        dataset = _patterns(
            ("a", "u", vector), ("b", "u", [0] * 17),
            ("a", "v", [1] * 17), ("b", "v", [0] * 17),
        )
        return engine.compute_distances(dataset, request)[0].distance

    assert distance() == 0
    vector[-1] = 5e-324
    with pytest.raises(ValueError, match="(?i)rescale"):
        distance()


def test_crossnobis_uses_only_matched_units_in_first_seen_order_for_each_pair() -> None:
    dataset = _patterns(
        ("a", "v", [1]), ("b", "v", [0]), ("z", "v", [3]),
        ("z", "u", [2]), ("a", "u", [2]), ("b", "u", [0]),
        ("a", "w", [3]), ("b", "w", [0]), ("b", "w", [0]),
    )
    engine = NativeReferenceDistanceEngine()
    request = DistanceRequest(METRIC_CROSSNOBIS, ["z", "b", "a"], CrossValidationSpec(2, False))
    estimates = engine.compute_distances(dataset, request)
    assert [(e.condition_id_a, e.condition_id_b) for e in estimates] == [("z", "b"), ("z", "a"), ("b", "a")]
    assert [e.context["cv_labels"] for e in estimates] == [("v", "u"), ("v", "u"), ("v", "u", "w")]
    assert [e.context["observation_count"] for e in estimates] == [4, 4, 7]
    assert [e.distance for e in estimates] == pytest.approx([6, 0, (2 + 3 + 6) / 3])
    with pytest.raises(ValueError, match="at least 3"):
        strict = DistanceRequest(METRIC_CROSSNOBIS, cross_validation=CrossValidationSpec(3, False))
        engine.compute_distances(dataset, strict)


def test_crossnobis_identity_normalization() -> None:
    dataset = _dataset(
        [
            {"pattern_id": "p1", "condition_id": "a", "cv_unit": "run-1", "f1": 1, "f2": 2},
            {"pattern_id": "p2", "condition_id": "b", "cv_unit": "run-1", "f1": 0, "f2": 0},
            {"pattern_id": "p3", "condition_id": "a", "cv_unit": "run-2", "f1": 3, "f2": 4},
            {"pattern_id": "p4", "condition_id": "b", "cv_unit": "run-2", "f1": 0, "f2": 0},
        ]
    )
    engine = NativeReferenceDistanceEngine()

    estimates = engine.compute_distances(dataset, DistanceRequest(metric=METRIC_CROSSNOBIS))

    assert engine.name == "native_reference"
    assert {METRIC_CROSSNOBIS, METRIC_EUCLIDEAN, METRIC_CORRELATION} <= engine.supported_metrics
    assert len(estimates) == 1
    estimate = estimates[0]
    assert estimate.condition_id_a == "a"
    assert estimate.condition_id_b == "b"
    assert estimate.distance == pytest.approx(11.0)
    assert estimate.metric == METRIC_CROSSNOBIS
    assert estimate.engine_name == "native_reference"
    assert estimate.cv_unit_count == 2
    assert estimate.context == {
        "cv_labels": ("run-1", "run-2"),
        "condition_index_a": 0,
        "condition_index_b": 1,
        "feature_count": 2,
        "observation_count": 4,
    }


def test_negative_crossnobis_remains_valid() -> None:
    dataset = _dataset(
        [
            {"pattern_id": "p1", "condition_id": "a", "cv_unit": "run-1", "f1": 1, "f2": 0},
            {"pattern_id": "p2", "condition_id": "b", "cv_unit": "run-1", "f1": 0, "f2": 0},
            {"pattern_id": "p3", "condition_id": "a", "cv_unit": "run-2", "f1": -2, "f2": 0},
            {"pattern_id": "p4", "condition_id": "b", "cv_unit": "run-2", "f1": 0, "f2": 0},
        ]
    )

    estimates = NativeReferenceDistanceEngine().compute_distances(
        dataset,
        DistanceRequest(metric=METRIC_CROSSNOBIS),
    )

    assert estimates[0].distance == pytest.approx(-2.0)


def test_multiple_observations_are_averaged_before_crossnobis() -> None:
    dataset = _dataset(
        [
            {"pattern_id": "p1", "condition_id": "a", "cv_unit": "run-1", "f1": 1, "f2": 1},
            {"pattern_id": "p2", "condition_id": "a", "cv_unit": "run-1", "f1": 3, "f2": 3},
            {"pattern_id": "p3", "condition_id": "b", "cv_unit": "run-1", "f1": 0, "f2": 0},
            {"pattern_id": "p4", "condition_id": "a", "cv_unit": "run-2", "f1": 4, "f2": 0},
            {"pattern_id": "p5", "condition_id": "b", "cv_unit": "run-2", "f1": 1, "f2": 0},
        ]
    )

    estimates = NativeReferenceDistanceEngine().compute_distances(
        dataset,
        DistanceRequest(metric=METRIC_CROSSNOBIS),
    )

    assert estimates[0].distance == pytest.approx(6.0)
    assert estimates[0].context["observation_count"] == 5


def test_euclidean_condition_means() -> None:
    dataset = _dataset(
        [
            {"pattern_id": "p1", "condition_id": "a", "cv_unit": "run-1", "f1": 1, "f2": 2},
            {"pattern_id": "p2", "condition_id": "b", "cv_unit": "run-1", "f1": 4, "f2": 6},
        ]
    )

    estimates = NativeReferenceDistanceEngine().compute_distances(
        dataset,
        DistanceRequest(metric=METRIC_EUCLIDEAN),
    )

    assert estimates[0].distance == pytest.approx(5.0)
    assert estimates[0].cv_unit_count == 1
    assert estimates[0].context["feature_count"] == 2
    assert estimates[0].context["observation_count"] == 2


def test_correlation_distance() -> None:
    dataset = _dataset(
        [
            {
                "pattern_id": "p1",
                "condition_id": "a",
                "cv_unit": "run-1",
                "f1": 1,
                "f2": 2,
                "f3": 3,
            },
            {
                "pattern_id": "p2",
                "condition_id": "b",
                "cv_unit": "run-1",
                "f1": 1,
                "f2": 3,
                "f3": 2,
            },
        ],
        feature_columns=["f1", "f2", "f3"],
    )

    estimates = NativeReferenceDistanceEngine().compute_distances(
        dataset,
        DistanceRequest(metric=METRIC_CORRELATION),
    )

    assert estimates[0].distance == pytest.approx(0.5)


def test_correlation_constant_vector_failure() -> None:
    dataset = _dataset(
        [
            {
                "pattern_id": "p1",
                "condition_id": "a",
                "cv_unit": "run-1",
                "f1": 1,
                "f2": 1,
                "f3": 1,
            },
            {
                "pattern_id": "p2",
                "condition_id": "b",
                "cv_unit": "run-1",
                "f1": 1,
                "f2": 2,
                "f3": 3,
            },
        ],
        feature_columns=["f1", "f2", "f3"],
    )

    with pytest.raises(ValueError, match="constant"):
        NativeReferenceDistanceEngine().compute_distances(
            dataset,
            DistanceRequest(metric=METRIC_CORRELATION),
        )


def test_deterministic_condition_ordering() -> None:
    dataset = _dataset(
        [
            {"pattern_id": "p1", "condition_id": "b", "cv_unit": "run-1", "f1": 1, "f2": 0},
            {"pattern_id": "p2", "condition_id": "a", "cv_unit": "run-1", "f1": 4, "f2": 0},
        ]
    )
    engine = NativeReferenceDistanceEngine()

    default_estimate = engine.compute_distances(dataset, DistanceRequest(metric=METRIC_EUCLIDEAN))[0]
    explicit_estimate = engine.compute_distances(
        dataset,
        DistanceRequest(metric=METRIC_EUCLIDEAN, condition_order=["a", "b"]),
    )[0]

    assert (default_estimate.condition_id_a, default_estimate.condition_id_b) == ("b", "a")
    assert (explicit_estimate.condition_id_a, explicit_estimate.condition_id_b) == ("a", "b")


def test_diagonal_crossnobis() -> None:
    dataset = _dataset(
        [
            {"pattern_id": "p1", "condition_id": "a", "cv_unit": "run-1", "f1": 2, "f2": 4},
            {"pattern_id": "p2", "condition_id": "b", "cv_unit": "run-1", "f1": 0, "f2": 0},
            {"pattern_id": "p3", "condition_id": "a", "cv_unit": "run-2", "f1": 6, "f2": 8},
            {"pattern_id": "p4", "condition_id": "b", "cv_unit": "run-2", "f1": 0, "f2": 0},
        ]
    )
    request = DistanceRequest(
        metric=METRIC_CROSSNOBIS,
        noise_normalization=NoiseNormalization(method=NOISE_NORMALIZATION_DIAGONAL),
    )

    estimates = NativeReferenceDistanceEngine(diagonal_variances=[2, 4]).compute_distances(dataset, request)

    assert estimates[0].distance == pytest.approx(14.0)
    assert estimates[0].normalization_method == NOISE_NORMALIZATION_DIAGONAL


@pytest.mark.parametrize(
    "variances,match",
    [
        (None, "required"),
        ([1.0], "length"),
        ([True, 1.0], "positive finite"),
        ([Fraction(1, 2**1075), 1.0], "positive finite"),
        ([0.0, 1.0], "positive finite"),
        ([-1.0, 1.0], "positive finite"),
        ([math.nan, 1.0], "positive finite"),
        ([math.inf, 1.0], "positive finite"),
    ],
)
def test_diagonal_variance_validation(variances: list[float] | None, match: str) -> None:
    dataset = _dataset(
        [
            {"pattern_id": "p1", "condition_id": "a", "cv_unit": "run-1", "f1": 1, "f2": 0},
            {"pattern_id": "p2", "condition_id": "b", "cv_unit": "run-1", "f1": 0, "f2": 0},
            {"pattern_id": "p3", "condition_id": "a", "cv_unit": "run-2", "f1": 2, "f2": 0},
            {"pattern_id": "p4", "condition_id": "b", "cv_unit": "run-2", "f1": 0, "f2": 0},
        ]
    )
    request = DistanceRequest(
        metric=METRIC_CROSSNOBIS,
        noise_normalization=NoiseNormalization(method=NOISE_NORMALIZATION_DIAGONAL),
    )

    with pytest.raises(ValueError, match=match):
        NativeReferenceDistanceEngine(diagonal_variances=variances).compute_distances(dataset, request)


@pytest.mark.parametrize("metric", [METRIC_EUCLIDEAN, METRIC_CORRELATION])
def test_diagonal_normalization_is_rejected_for_non_crossnobis_metrics(metric: str) -> None:
    dataset = _dataset(
        [
            {"pattern_id": "p1", "condition_id": "a", "cv_unit": "run-1", "f1": 1, "f2": 2},
            {"pattern_id": "p2", "condition_id": "b", "cv_unit": "run-1", "f1": 2, "f2": 1},
        ]
    )

    with pytest.raises(ValueError, match="only supported for crossnobis"):
        NativeReferenceDistanceEngine(diagonal_variances=[1, 1]).compute_distances(
            dataset,
            DistanceRequest(
                metric=metric,
                noise_normalization=NoiseNormalization(method=NOISE_NORMALIZATION_DIAGONAL),
            ),
        )


def test_unsupported_metrics_raise_value_error() -> None:
    dataset = _dataset(
        [
            {"pattern_id": "p1", "condition_id": "a", "cv_unit": "run-1", "f1": 1, "f2": 2},
            {"pattern_id": "p2", "condition_id": "b", "cv_unit": "run-1", "f1": 3, "f2": 4},
        ]
    )

    with pytest.raises(ValueError, match="Unsupported distance metric"):
        NativeReferenceDistanceEngine().compute_distances(dataset, DistanceRequest(metric="manhattan"))
