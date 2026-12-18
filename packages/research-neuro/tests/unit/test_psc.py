"""Synthetic reference calculations for fitted contrasts."""

from fractions import Fraction
import json
import math
import sys

import pytest

np = pytest.importorskip("numpy")

from research_platform.neuro.psc import compute_percent_signal_change


def _psc(estimate, baseline, **options):
    arguments = {"contrast_id": "signed", "level": "run", "scaling": "signal"}
    return compute_percent_signal_change(estimate, baseline, **{**arguments, **options})


def test_different_fitted_contrasts_and_baselines() -> None:
    run = _psc([2, -1, 6], [200, 100, 300], scaling="height", height=1.5)
    np.testing.assert_array_equal(run.voxel_psc, [1.5, -1.5, 3])
    assert run.mean_psc == 1 and run.status == "ok"
    assert run.mean_psc != 150 * 7 / 600
    other = _psc([-1, 8, -1], [100, 800, 400], scaling="height", height=0.75)
    assert other.mean_psc == -1 / 16
    fixed = _psc(
        [1, 7, 5], [150, 450, 350], level="fixed_effects", scaling="fixed_heights",
        height=0.5, mean_run_height=1.125,
    )
    np.testing.assert_array_max_ulp(fixed.voxel_psc, [3 / 8, 7 / 8, 45 / 56], maxulp=4)
    assert fixed.mean_psc == pytest.approx(115 / 168)
    assert fixed.mean_psc != (run.mean_psc + other.mean_psc) / 2
    summary = json.loads(json.dumps(fixed.to_dict(), allow_nan=False))
    assert "voxel_psc" not in summary
    assert summary["height"] == 0.5 and summary["mean_run_height"] == 1.125
    assert summary["contrast_id"] == "signed" and summary["units"] == "percent"
    assert summary["algorithm"] == "voxelwise_psc_v1"


def test_rescaling_and_reversing_an_already_fitted_contrast() -> None:
    baseline = [15, 50, 100]
    signal = _psc([3, -2, 0], baseline)
    for level in ("run", "fixed_effects"):
        reversed_effect = _psc([-6, 4, 0], baseline, level=level, scaling="height", height=0.5)
        np.testing.assert_array_equal(reversed_effect.voxel_psc, -signal.voxel_psc)
        assert reversed_effect.mean_psc == -signal.mean_psc


def test_mask_and_overlap_counts_are_explicit() -> None:
    estimate = np.array([[0, -4, 3], [np.nan, np.inf, np.nan]])
    baseline = np.array([[1, 2, np.nan], [0, np.inf, -3]])
    mask = np.array([[1, 1, 1], [1, 1, 0]])
    originals = [x.copy() for x in (estimate, baseline, mask)]
    strict = _psc(estimate, baseline, mask=mask)
    assert strict.status == "invalid_voxels" and strict.mean_psc is None
    assert np.isnan(strict.voxel_psc).all()
    omitted = _psc(estimate, baseline, mask=mask, invalid_voxels="omit")
    assert omitted.status == "partial" and omitted.mean_psc == -100
    assert omitted.mask_voxel_count == 5 and omitted.valid_voxel_count == 2
    assert omitted.invalid_voxel_count == 3 and omitted.nonfinite_estimate_count == 2
    assert omitted.nonfinite_baseline_count == 2 and omitted.nonpositive_baseline_count == 1
    np.testing.assert_equal(omitted.voxel_psc, [[0.0, -200, np.nan], [np.nan, np.nan, np.nan]])
    for actual, original in zip((estimate, baseline, mask), originals):
        np.testing.assert_equal(actual, original)
    for result in (strict, omitted):
        json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("mask", [[0, 0], [1, 1]])
def test_no_support_has_no_estimate(mask) -> None:
    result = _psc([2, 1], [-1, 0], mask=mask, invalid_voxels="omit")
    assert result.status == "no_support" and result.mean_psc is None
    assert result.valid_voxel_count == 0 and np.isnan(result.voxel_psc).all()


@pytest.mark.parametrize("options", [
    {"level": "mixed"}, {"contrast_id": 1}, {"contrast_id": " "}, {"scaling": "auto"},
    {"height": 1}, {"mean_run_height": 1}, {"scaling": "height"},
    {"scaling": "height", "height": 2, "mean_run_height": 1},
    {"scaling": "fixed_heights", "height": 1, "mean_run_height": 1},
    {"scaling": "fixed_heights", "level": "fixed_effects", "height": 2},
    {"invalid_voxels": "ignore"},
])
def test_scaling_requires_explicit_compatible_operands(options) -> None:
    with pytest.raises(ValueError):
        _psc([1], [2], **options)


@pytest.mark.parametrize("height", [0, -1, np.inf, np.nan, 1j, "1", True, np.bool_(True), 2**53 + 1])
def test_invalid_height(height) -> None:
    with pytest.raises(ValueError):
        _psc([1], [2], scaling="height", height=height)


@pytest.mark.parametrize("bad", [
    [True, 2], [1, np.bool_(True)], [1j, 2], ["1", "2"], [2**53 + 1, 1.0], np.array([1, 2], dtype=object),
    np.ma.array([1, 2], mask=[False, True]), np.array([1, 2], dtype="timedelta64[D]"),
])
def test_invalid_arrays_never_become_numbers_by_coercion(bad) -> None:
    for pair in ((bad, [1, 2]), ([1, 2], bad)):
        with pytest.raises(ValueError):
            _psc(*pair, invalid_voxels="omit")


def test_shapes_masks_and_selected_precision() -> None:
    for pair in ((1, 1), ([1, 2], [1]), ([[1], [2]], [1, 2])):
        with pytest.raises(ValueError):
            _psc(*pair)
    for mask in ([1], [0, 2], [1, 0.5], [np.nan, 1], [1j, 0], np.ma.array([0, 1])):
        with pytest.raises(ValueError):
            _psc([1, 2], [1, 1], mask=mask)
    result = _psc(np.array([1, 2**53 + 1]), [100, np.nan], mask=[True, False])
    assert result.mean_psc == 1 and result.invalid_voxel_count == 0


TINY = math.ulp(0.0)
MAX = sys.float_info.max


def _check_reference(estimate, baseline, **options):
    factor = 100 * Fraction(options.get("height", 1)) * Fraction(options.get("mean_run_height", 1))
    exact = [factor * Fraction(x) / Fraction(b) for x, b in zip(estimate, baseline)]
    result = _psc(estimate, baseline, **options)
    np.testing.assert_array_max_ulp(result.voxel_psc, [float(v) for v in exact], maxulp=4)
    expected = float(sum(exact) / len(exact))
    assert abs(result.mean_psc - expected) <= 4 * math.ulp(expected)
    assert np.sign(result.mean_psc) == np.sign(expected)
    return result


def test_original_ratios_preserve_exact_zero_and_signed_residual() -> None:
    for last in (-1.0, math.nextafter(-1.0, 0), math.nextafter(-1.0, -2)):
        _check_reference([1, 2, last], [3, 3, 1])
    _check_reference([MAX, MAX], [MAX, MAX])
    _check_reference([MAX, MAX], [100, 100])
    _check_reference([TINY], [200], scaling="height", height=1.0 + math.ulp(1.0))
    for h, x, b in [(1e300, 1e-300, 1e300), (1e-300, 1e300, 1e-300)]:
        _check_reference([x], [b], scaling="fixed_heights", level="fixed_effects", height=h, mean_run_height=h)


@pytest.mark.parametrize("x,b", [([TINY], [200]), ([MAX], [1]), ([TINY, 0], [100, 100])])
def test_range_loss_is_not_an_exclusion(x, b) -> None:
    with pytest.raises(ValueError, match="binary64"):
        _psc(x, b, invalid_voxels="omit")


def test_cross_block_cancellation_and_quotient_half_ties() -> None:
    x = np.zeros(65539)
    x[[0, 5, -1]] = [1e250, -1e-75, -1e250]
    result = _psc(x, np.full(x.shape, 100.0))
    assert result.mean_psc == -1e-75 / len(x)
    x[5] = 0
    assert _psc(x, np.full(x.shape, 100.0)).mean_psc == 0.0
    r = math.nextafter(1, 0)
    q = (2**24 + 0.5) * r / 2**25
    near = [math.nextafter(q, 0), q, math.nextafter(q, 1)]
    for sign in (-1, 1):
        _check_reference([sign * v for v in near] + [-sign * q] * 3, [r] * 6)
        _check_reference([sign * v for v in near] + [-sign * q] * 2 + [-sign * near[0]], [r] * 6)


@pytest.mark.parametrize("field", ["estimate", "baseline", "mask"])
@pytest.mark.parametrize("container", [list, tuple])
def test_nested_masked_arrays_are_never_silently_unmasked(field, container) -> None:
    data = dict(estimate=[[1, 2]], baseline=[[15, 30]])
    data[field] = container([np.ma.array([1, 1], mask=[True, False])])
    with pytest.raises(ValueError, match=field):
        _psc(**data)


@pytest.mark.parametrize("control", ["\t", "\x00", "\n"])
def test_contrast_label_must_be_printable(control) -> None:
    with pytest.raises(ValueError, match="contrast_id"):
        _psc([1], [1], contrast_id="a" + control + "b")
    assert _psc([1], [1], contrast_id="α − β").contrast_id == "α − β"


def test_masked_out_large_integer_codes_do_not_limit_support() -> None:
    result = _psc([np.int64(2**53 + 1), 2], [1.0, 100.0], mask=[0, 1])
    assert result.mean_psc == 2 and result.mask_voxel_count == 1


@pytest.mark.parametrize("height,lower", [(100.0, 0.01), (0.1, 10.0)])
def test_true_result_just_above_half_minimum_survives(height, lower) -> None:
    result = _check_reference([TINY], [200], level="fixed_effects", scaling="fixed_heights",
                              height=height, mean_run_height=lower)
    assert result.mean_psc == TINY and result.voxel_psc[0] == TINY


def test_mixed_sign_ratios_and_noncontiguous_selection() -> None:
    rng = np.random.default_rng(243)
    estimate = rng.normal(1, 10, (5, 7)).T
    baseline = rng.uniform(10, 1000, (5, 7)).T
    mask = estimate < 8
    selected = _check_reference(estimate[mask], baseline[mask], scaling="height", height=1.25)
    result = _psc(estimate, baseline, mask=mask, scaling="height", height=1.25)
    assert result.mean_psc == selected.mean_psc
    np.testing.assert_equal(result.voxel_psc[mask], selected.voxel_psc)
    assert np.isnan(result.voxel_psc[~mask]).all()
    assert not result.voxel_psc.flags.writeable


def test_repeated_opposite_ratios_cancel_across_blocks() -> None:
    baseline = np.arange(3, 66_000, dtype=np.float64)
    estimate = np.ones_like(baseline)
    result = _psc(np.concatenate((estimate, -2 * estimate)), np.concatenate((baseline, 2 * baseline)))
    assert result.mean_psc == 0.0 and math.copysign(1, result.mean_psc) == 1


@pytest.mark.parametrize("width,bits", [(2, 0x7C01), (4, 0x7F800001), (8, 0x7FF0000000000001)])
@pytest.mark.parametrize("invalid", ["raise", "warn"])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_signaling_nan_uses_voxel_policy_under_strict_numpy_settings(width, bits, invalid) -> None:
    data = np.array([bits, 0], dtype=f"u{width}").view(f"f{width}")
    data[1] = 1
    with np.errstate(invalid=invalid):
        strict = _psc(data, [1, 2])
        assert strict.status == "invalid_voxels" and strict.nonfinite_estimate_count == 1
        omitted = _psc([1, 2], data, invalid_voxels="omit")
        assert omitted.mean_psc == 200 and omitted.nonfinite_baseline_count == 1
        for mask in (data, list(data)):
            with pytest.raises(ValueError, match="mask"):
                _psc([1, 2], [1, 2], mask=mask)
        assert np.geterr()["invalid"] == invalid


def test_shuffled_scaled_triples_cancel_across_distinct_denominators() -> None:
    rng = np.random.default_rng(421)
    z = rng.uniform(500, 30_000, 2048)
    x = rng.uniform(0, 2, z.size)
    estimates = np.concatenate((x, -x, -x))
    baselines = np.concatenate((z, 2 * z, 2 * z))
    order = rng.permutation(estimates.size)
    assert _psc(estimates[order], baselines[order]).mean_psc == 0.0
    estimates[0] = math.nextafter(x[0], math.inf)
    exact = 100 * Fraction(estimates[0] - x[0]) / Fraction(z[0]) / estimates.size
    assert _psc(estimates[order], baselines[order]).mean_psc == float(exact)
