from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import math

import pytest

from research_platform.analysis.mvpa import (
    ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
    ManualCrossnobisRun,
    NOISE_NONPOSITIVE_POLICY_DROP_FEATURES,
    compute_manual_diagonal_crossnobis_v1,
)


def _run(
    run_id: str,
    diff: list[float],
    *,
    sigma: list[float] | None = None,
    events_a: int | None = 3,
    events_b: int | None = 3,
    excluded: bool = False,
) -> ManualCrossnobisRun:
    return ManualCrossnobisRun(
        run_id=run_id,
        condition_a=diff,
        condition_b=[0.0] * len(diff),
        sigma_squared=sigma or [1.0] * len(diff),
        event_count_a=events_a,
        event_count_b=events_b,
        excluded=excluded,
        exclusion_reason="configured exclusion" if excluded else None,
    )


def test_manual_estimator_name_is_explicit() -> None:
    assert ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1 == "manual_diagonal_crossnobis_v1"


def test_opposing_runs_have_negative_distance_and_cannot_share_an_id() -> None:
    first = _run("1", [2, 0])
    result = compute_manual_diagonal_crossnobis_v1([first, _run("2", [0, 2])])
    assert result.valid_runs == ("1", "2")
    assert result.n_valid_runs == 2
    assert result.crossnobis == -1.0
    with pytest.raises(ValueError, match="run_id"):
        compute_manual_diagonal_crossnobis_v1([first, _run("1", [0, 2])])


def test_typed_cv_manual_checks_run_aliases_before_exclusions() -> None:
    first = _run("01", [2, 0])
    with pytest.raises(ValueError, match="run_id"):
        compute_manual_diagonal_crossnobis_v1([first, _run("run-01", [0, 2])])
    for invalid in ("run-01", "run-", "run-run-2", "run- 2"):
        with pytest.raises(ValueError, match="run_id"):
            compute_manual_diagonal_crossnobis_v1([first, _run(invalid, [0, 2], excluded=True)])
    result = compute_manual_diagonal_crossnobis_v1([first, _run("run-1", [0, 2])])
    assert result.valid_runs == ("01", "run-1") and result.crossnobis == -1


@pytest.mark.parametrize("duplicate", [_run("1", [1], excluded=True), _run("1", [1, 0], events_a=None)])
def test_duplicate_runs_fail_before_width_checks_or_exclusions(duplicate) -> None:
    with pytest.raises(ValueError, match="run_id"):
        compute_manual_diagonal_crossnobis_v1([_run("1", [1, 0]), duplicate])


@pytest.mark.parametrize("value", [None, True, 1, " ", "1 "])
def test_manual_run_id_requires_trimmed_text(value) -> None:
    with pytest.raises(ValueError, match="run_id"):
        _run(value, [1])


@pytest.mark.parametrize("value", [True, 1.0, -1, "1", float("nan")])
def test_manual_counts_require_integers(value) -> None:
    with pytest.raises(ValueError, match="event_count_a"):
        _run("1", [1], events_a=value)
    with pytest.raises(ValueError, match="min_events"):
        compute_manual_diagonal_crossnobis_v1([], min_events=value)
    with pytest.raises(ValueError, match="min_valid_voxels"):
        compute_manual_diagonal_crossnobis_v1([], min_valid_voxels=value)


def test_manual_exclusion_and_minimum_voxel_count_are_explicit() -> None:
    with pytest.raises(ValueError, match="excluded"):
        _run("1", [1], excluded="false")
    with pytest.raises(ValueError, match="min_valid_voxels"):
        compute_manual_diagonal_crossnobis_v1([], min_valid_voxels=0)


@pytest.mark.parametrize(
    "value", ["1e-700", Decimal("-1e-700"), Fraction(1, 2**1075), "1e700", Decimal("1e700"), 10**500],
)
def test_out_of_range_values_are_not_zeroed_or_masked(value) -> None:
    with pytest.raises(ValueError, match="condition_a"):
        _run("1", [value])
    with pytest.raises(ValueError, match="sigma_squared"):
        _run("1", [1], sigma=[value])


def test_numpy_scalar_types_cannot_bypass_manual_input_checks() -> None:
    np = pytest.importorskip("numpy")
    for value in (np.bool_(True), np.complex128(1j), np.timedelta64(2, "ns"), np.datetime64(1, "ns")):
        with pytest.raises(ValueError, match="condition_a"):
            _run("1", [value])
        with pytest.raises(ValueError, match="event_count_b"):
            _run("1", [1], events_b=value)


def test_manual_missing_event_metadata_and_nonfinite_mask() -> None:
    runs = [
        _run("1", ["2", 0, "nan", 1], sigma=[1, 1, 1, float("inf")], events_a=None),
        _run("2", [0, 2, 3, 4]),
    ]
    assert compute_manual_diagonal_crossnobis_v1(runs).invalid_runs == ("1",)
    result = compute_manual_diagonal_crossnobis_v1(runs, min_events=None)
    assert result.crossnobis == -1.0
    assert result.dropped_noise_feature_count == result.dropped_nonfinite_feature_count == 1


def test_two_run_case_equals_single_run_pair_dot_divided_by_voxels() -> None:
    result = compute_manual_diagonal_crossnobis_v1(
        [
            _run("run-1", [1.0, -1.0]),
            _run("run-2", [1.0, -1.0]),
        ],
        min_events=1,
    )

    assert result.status == "ok"
    assert result.n_voxels_used == 2
    assert len(result.run_pair_details) == 1
    assert result.run_pair_details[0].dot_product == pytest.approx(2.0)
    assert result.run_pair_details[0].distance == pytest.approx(1.0)
    assert result.crossnobis == pytest.approx(1.0)


def test_three_run_case_averages_all_unordered_run_pair_dot_over_voxels() -> None:
    result = compute_manual_diagonal_crossnobis_v1(
        [
            _run("run-1", [1.0, 2.0]),
            _run("run-2", [3.0, 4.0]),
            _run("run-3", [5.0, 8.0]),
        ],
        min_events=1,
    )

    pair_distances = [pair.distance for pair in result.run_pair_details]
    assert pair_distances == pytest.approx([0.25, 0.75, 0.75])
    assert result.crossnobis == pytest.approx(sum(pair_distances) / 3.0)


def test_min_events_filtering_happens_before_sigma_pooling_and_run_pairs() -> None:
    result = compute_manual_diagonal_crossnobis_v1(
        [
            _run("run-1", [1.0, 3.0], sigma=[1.0, 1.0], events_a=3, events_b=3),
            _run("run-2", [1.0, 3.0], sigma=[1.0, 1.0], events_a=3, events_b=3),
            _run("run-3", [100.0, 300.0], sigma=[10000.0, 10000.0], events_a=3, events_b=2),
        ],
        min_events=3,
    )

    assert result.status == "ok"
    assert result.valid_runs == ("run-1", "run-2")
    assert result.invalid_runs == ("run-3",)
    assert result.sigma_pooling_source_runs == ("run-1", "run-2")
    assert [(pair.run_id_i, pair.run_id_j) for pair in result.run_pair_details] == [("run-1", "run-2")]
    assert result.crossnobis == pytest.approx(1.0)


def test_configured_run_exclusion_is_not_used_for_events_sigma_or_run_pairs() -> None:
    result = compute_manual_diagonal_crossnobis_v1(
        [
            _run("run-1", [1.0, 3.0], sigma=[1.0, 1.0]),
            _run("run-2", [1.0, 3.0], sigma=[1.0, 1.0]),
            _run("run-3", [100.0, 300.0], sigma=[10000.0, 10000.0], excluded=True),
        ],
        min_events=3,
    )

    assert result.status == "ok"
    assert result.valid_runs == ("run-1", "run-2")
    assert result.excluded_runs == ("run-3",)
    assert result.sigma_pooling_source_runs == ("run-1", "run-2")
    assert result.n_valid_runs == 2
    assert [(pair.run_id_i, pair.run_id_j) for pair in result.run_pair_details] == [("run-1", "run-2")]
    assert result.crossnobis == pytest.approx(1.0)


def test_centering_occurs_after_diagonal_normalization_with_nonuniform_sigma() -> None:
    result = compute_manual_diagonal_crossnobis_v1(
        [
            _run("run-1", [1.0, 5.0], sigma=[1.0, 4.0]),
            _run("run-2", [3.0, 7.0], sigma=[1.0, 4.0]),
        ],
        min_events=1,
    )

    pre_normalization_centering_value = 2.5
    assert result.crossnobis == pytest.approx(0.1875)
    assert result.crossnobis != pytest.approx(pre_normalization_centering_value)


def test_finite_pe_and_positive_pooled_sigma_define_valid_voxel_count() -> None:
    result = compute_manual_diagonal_crossnobis_v1(
        [
            _run("run-1", [1.0, float("nan"), 3.0], sigma=[1.0, 1.0, 0.0]),
            _run("run-2", [1.0, 2.0, 3.0], sigma=[1.0, 1.0, 0.0]),
        ],
        min_events=1,
        min_valid_voxels=2,
    )

    assert result.status == "insufficient_valid_voxels"
    assert result.crossnobis is None
    assert result.n_voxels_raw == 3
    assert result.n_voxels_used == 1


def test_drop_features_policy_requires_each_run_noise_value_to_be_positive() -> None:
    result = compute_manual_diagonal_crossnobis_v1(
        [
            _run("run-1", [1.0, 5.0], sigma=[1.0, 0.0]),
            _run("run-2", [3.0, 7.0], sigma=[1.0, 4.0]),
        ],
        min_events=1,
        min_valid_voxels=1,
        noise_nonpositive_policy=NOISE_NONPOSITIVE_POLICY_DROP_FEATURES,
    )

    assert result.status == "insufficient_valid_voxels"
    assert result.min_valid_voxels == 2
    assert result.crossnobis is None
    assert not result.run_pair_details
    assert result.n_voxels_raw == 2
    assert result.n_voxels_used == 1
    assert result.retained_feature_count == 1
    assert result.dropped_noise_feature_count == 1
    assert result.dropped_feature_fraction == pytest.approx(0.5)
    assert result.run_qc[0].dropped_noise_feature_count == 1


@pytest.mark.parametrize(
    "condition_a,condition_b,sigma,expected",
    [
        ([1e15 + 0.5, 1e15 + 0.625], [0, 0], [1, 1], 0.00390625),
        ([0.2] * 3, [0] * 3, [1] * 3, 0),
        ([1e16, 1e16], [1, 2], [1, 1], 0.25),
        ([1e16, 2e16], [0, 2], [1, 4], 0.25),
        ([1e16, 3e16], [0, 0], [1, 9], 0),
        ([1e154, 0], [0, 0], [1e308, 1e308], 0.25),
    ],
)
def test_normalization_retains_small_differences_and_constants(condition_a, condition_b, sigma, expected) -> None:
    runs = [ManualCrossnobisRun(label, condition_a, condition_b, sigma) for label in ("u", "v")]
    result = compute_manual_diagonal_crossnobis_v1(runs, min_events=None)
    assert result.crossnobis == expected
    assert result.n_voxels_used == len(condition_a)
    assert result.run_pair_details[0].dot_product == expected * len(condition_a)


@pytest.mark.parametrize("sd", [[1, 1, 1], [1, 2, 3]])
def test_large_first_feature_cannot_erase_an_orthogonal_contrast(sd) -> None:
    sigma = [value**2 for value in sd]
    runs = [
        _run("u", [1e16, 0, sd[2]], sigma=sigma),
        _run("v", [0, -sd[1], sd[2]], sigma=sigma),
    ]
    result = compute_manual_diagonal_crossnobis_v1(runs)
    assert result.run_pair_details[0].dot_product == 1
    assert result.crossnobis == 1 / 3


def test_nonbinary_normalization_can_still_cancel_exactly() -> None:
    # Normalized vectors [1, 1/2, 1/3] and [1, -4, 3] have zero covariance.
    runs = [_run("u", [1, 1, 1], sigma=[1, 4, 9]), _run("v", [1, -8, 9], sigma=[1, 4, 9])]
    assert compute_manual_diagonal_crossnobis_v1(runs).crossnobis == 0


def test_proportional_variances_preserve_the_sign_of_a_small_contrast() -> None:
    # The two centered half-contrasts are 1/(6 sqrt(2)) and 1/(2 sqrt(2)).
    runs = [
        ManualCrossnobisRun("u", [1e16, 3e16], [0, 1], [2, 18]),
        ManualCrossnobisRun("v", [1, 0], [0, 0], [2, 18]),
    ]
    result = compute_manual_diagonal_crossnobis_v1(runs, min_events=None)
    assert result.crossnobis == 1 / 24
    assert result.run_pair_details[0].dot_product == 1 / 12


def test_proportional_variances_keep_normalized_constants_exactly_zero() -> None:
    runs = [_run(label, [1e16, 3e16], sigma=[2, 18]) for label in ("u", "v")]
    assert compute_manual_diagonal_crossnobis_v1(runs).crossnobis == 0


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("factor", [2.0**-450, 2.0**450])
def test_reversing_features_and_scaling_noise_preserves_the_signed_distance(sign, factor) -> None:
    sigma = [18 * factor**2, 2 * factor**2]
    runs = [
        ManualCrossnobisRun("u", [3e16 * factor, 1e16 * factor], [factor, 0], sigma),
        _run("v", [0, sign * factor], sigma=sigma),
    ]
    result = compute_manual_diagonal_crossnobis_v1(runs, min_events=None)
    assert result.crossnobis == sign / 24


def test_pool_subnormal_variances_before_normalization() -> None:
    minimum = math.ulp(0.0)
    runs = [
        _run("u", [math.sqrt(minimum), 0], sigma=[minimum, 1]),
        _run("v", [math.sqrt(minimum), 0], sigma=[2 * minimum, 1]),
    ]
    assert compute_manual_diagonal_crossnobis_v1(runs).crossnobis == 1 / 6


@pytest.mark.parametrize("offset", [0, 2**-300])
def test_mixed_variance_cancellation_resolves_zero_and_small_nonzero_values(offset) -> None:
    runs = [
        ManualCrossnobisRun("u", [1, -1, 0, 0], [0] * 4, [1, 1, 2, 2]),
        ManualCrossnobisRun("v", [1, 1, 1, 0], [offset, 0, 0, 0], [1, 1, 2, 2]),
    ]
    assert compute_manual_diagonal_crossnobis_v1(runs, min_events=None).crossnobis == -offset / 4


def test_unresolved_cancellation_between_irrational_scales_does_not_emit_an_estimate() -> None:
    runs = [
        _run("u", [1, 1, 2, 0], sigma=[1, 1, 2, 2]),
        _run("v", [1, 1, -1.5, -0.5], sigma=[1, 1, 2, 2]),
    ]
    with pytest.raises(ValueError, match="resolve manual distance"):
        compute_manual_diagonal_crossnobis_v1(runs)


def test_distinct_nonzero_pair_distances_can_average_to_zero() -> None:
    runs = [_run(str(i), [amplitude] * 3, sigma=[1, 4, 9]) for i, amplitude in enumerate((1, -2, -2))]
    result = compute_manual_diagonal_crossnobis_v1(runs)
    assert all(pair.distance != 0 for pair in result.run_pair_details)
    assert result.crossnobis == 0


@pytest.mark.parametrize("d", [3, 5, 7, 11])
@pytest.mark.parametrize("tail", [[], [1.31, 2.87, 9.79, 13.427]])
def test_zero_features_with_unrelated_variances_preserve_zero_dot_product(d, tail) -> None:
    sigma = [d * d, d * d, 1, *tail]
    pad = [0] * len(tail)
    # The second normalized vector has zero sum and is orthogonal to the first.
    first = [v * 2**220 for v in (d * d, -d * d, 2 - d)]
    runs = [_run("u", first + pad, sigma=sigma), _run("v", [1, d - 1, -1] + pad, sigma=sigma)]
    result = compute_manual_diagonal_crossnobis_v1(runs)
    assert result.crossnobis == result.run_pair_details[0].dot_product == 0


def test_finite_average_of_large_pair_distances() -> None:
    runs = [_run(str(i), [7e153, -7e153]) for i in range(4)]
    result = compute_manual_diagonal_crossnobis_v1(runs)
    assert len(result.run_pair_details) == 6
    assert result.crossnobis == pytest.approx(4.9e307)


@pytest.mark.parametrize("scale", [1e-190, 1e200])
def test_unrepresentable_run_pair_requires_rescaling(scale) -> None:
    with pytest.raises(ValueError, match="(?i)rescale"):
        compute_manual_diagonal_crossnobis_v1([_run("u", [scale, -scale]), _run("v", [-scale, scale])])


def test_strict_negative_noise_cannot_be_offset_by_a_second_run() -> None:
    with pytest.raises(ValueError, match="negative"):
        compute_manual_diagonal_crossnobis_v1(
            [_run("u", [1, 0], sigma=[-1, 1]), _run("v", [1, 0], sigma=[3, 1])]
        )


def test_strict_noise_uses_eligible_runs_and_allows_zero_with_a_positive_pool() -> None:
    result = compute_manual_diagonal_crossnobis_v1([
        _run("u", [2, 0], sigma=[0, 1]),
        _run("v", [2, 0], sigma=[2, 1]),
        _run("x", [2, 0], sigma=[-1, 1], excluded=True),
        _run("y", [2, 0], sigma=[-1, 1], events_b=0),
    ])
    assert result.crossnobis == 1
    assert result.sigma_pooling_source_runs == ("u", "v")
    assert result.dropped_noise_feature_count == 0
    assert result.run_qc[0].dropped_noise_feature_count == 0


def test_drop_features_uses_one_common_mask_for_all_pairs() -> None:
    runs = [
        _run("u", [1, -1, 5, 5], sigma=[1, 1, -1, 1]),
        _run("v", [1, -1, 2, 4], sigma=[1, 1, 3, float("nan")]),
        _run("w", [-1, 1, 1, 2]),
    ]
    result = compute_manual_diagonal_crossnobis_v1(runs, noise_nonpositive_policy="drop_features")
    assert result.dropped_noise_feature_count == 2
    assert [row.dropped_noise_feature_count for row in result.run_qc] == [1, 1, 0]
    assert [row.distance for row in result.run_pair_details] == [1, -1, -1]
    assert result.crossnobis == pytest.approx(-1 / 3)
    blocked = compute_manual_diagonal_crossnobis_v1(
        runs, noise_nonpositive_policy="drop_features", min_valid_voxels=3,
    )
    assert blocked.status == "insufficient_valid_voxels"
    assert blocked.min_valid_voxels == 3
