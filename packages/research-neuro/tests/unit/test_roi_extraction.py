"""Known-answer checks for generic ROI summaries and image representation."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import sys

import pytest

np = pytest.importorskip("numpy")
nib = pytest.importorskip("nibabel")

from research_platform.neuro.nifti import load_nifti_image
from research_platform.neuro.roi_extraction import (
    build_extraction_result,
    extract_roi_metrics,
    extraction_result_to_row,
)


def _image(values, *, unit="unknown", dtype=np.float64):
    data = np.asarray(values, dtype=dtype).reshape(1, 1, -1)
    image = nib.Nifti1Image(data, np.eye(4), dtype=data.dtype)
    image.header.set_xyzt_units(xyz=unit)
    return image


MAX = sys.float_info.max
TINY = math.ulp(0.0)


@pytest.mark.parametrize("values,metric,expected", [
    ([1e30, 1, -1e30, 1, 0, 0, 0, 0], "sum", 2),
    ([1e30, 1, -1e30, 1, 0, 0, 0, 0], "mean", 0.25),
    ([MAX, MAX, -MAX, -MAX, 1], "sum", 1),
    ([MAX] * 8, "mean", MAX),
    ([MAX] * 8, "median", MAX),
    ([MAX, -MAX] * 41, "std", MAX),
    ([TINY, -TINY], "std", TINY),
    ([2**53 - 1, 2**53], "std", 0.5),
    ([MAX], "std", 0),
    ([0, 2 * TINY], "median", TINY),
])
def test_requested_metric_is_stable_and_independent(values, metric, expected) -> None:
    for order in (values, values[::-1]):
        image = _image(order)
        result = extract_roi_metrics(image, _image([1] * len(order)), metrics=[metric])
        assert result == {metric: expected}
        np.testing.assert_array_equal(image.dataobj.ravel(), order)


@pytest.mark.parametrize("values,metric", [
    ([MAX, MAX], "sum"), ([0, TINY], "mean"), ([0, TINY], "median"), ([0, TINY], "std"),
])
def test_unreportable_nonzero_statistic_raises_only_when_requested(values, metric) -> None:
    images = _image(values), _image([1, 1])
    with pytest.raises(ValueError, match=metric):
        extract_roi_metrics(*images, metrics=[metric])
    assert extract_roi_metrics(*images, metrics=["max"]) == {"max": max(values)}


@pytest.mark.parametrize("data_type", [np.int64, np.uint64])
def test_integer_precision_checked_inside_mask_only(tmp_path: Path, data_type) -> None:
    path = tmp_path / "wide.nii.gz"
    nib.save(_image([2**53 - 1, 2**53, 2**53 + 1], dtype=data_type), path)
    image = nib.load(path)
    with pytest.raises(ValueError, match="precision|binary64"):
        extract_roi_metrics(image, _image([0, 1, 1]))
    assert extract_roi_metrics(image, _image([1, 1, 0]))["std"] == 0.5
    assert not image.in_memory


@pytest.mark.parametrize("slope", [0.5, -0.5])
def test_scaled_integer_variation_must_survive_decoding(tmp_path: Path, slope) -> None:
    image = _image([1, 2], dtype=np.int16)
    path = tmp_path / "scaled.nii"
    image.header.set_slope_inter(slope, 10)
    nib.save(image, path)
    result = extract_roi_metrics(nib.load(path), _image([1, 1]))
    assert result["mean"] == 10 + 1.5 * slope
    assert result["std"] == 0.25
    image.header.set_slope_inter(slope, 2**53)
    nib.save(image, path)
    with pytest.raises(ValueError, match="precision|binary64"):
        extract_roi_metrics(nib.load(path), _image([1, 1]))


@pytest.mark.parametrize("complex_mask", [True, False])
def test_image_representation_and_units(complex_mask) -> None:
    with pytest.raises(ValueError, match="real"):
        extract_roi_metrics(
            _image([1], dtype=float if complex_mask else complex),
            _image([1], dtype=complex if complex_mask else float),
        )
    with pytest.raises(ValueError, match="units"):
        extract_roi_metrics(_image([1], unit="meter"), _image([1], unit="mm"))


@pytest.mark.parametrize("version", [nib.Nifti1Image, nib.Nifti2Image])
@pytest.mark.parametrize("scales,offset,reason", [
    ((-1, 1, 1), (0, 0, 0), "handedness"),
    ((1, 1, 1), (1, 0, 0), "voxel"),
    ((-1, -1, 1), (3, 3, 0), "voxel"),  # half turn around the center
    ((1.003, 1, 1), (0, 0, 0), "voxel"),  # drift only exceeds the bound at the outer edge
    ((1, 1, 0.9802), (0, 0, 0), "voxel"),  # singleton axis, only exceeds in the second grid
    ((1, 1, 1), (0.001, 0, 0), None),
])
def test_meter_grids_in_both_directions(version, scales, offset, reason) -> None:
    affine = np.diag([3e-6, 3e-6, 4e-6, 1])
    change = np.diag([*scales, 1.0])
    change[:3, 3] = offset
    mask = np.zeros((4, 4, 1))
    mask[0, 0, 0] = 1
    first, second = version(mask, affine), version(mask, affine @ change)
    first.header.set_xyzt_units(xyz="meter")
    second.header.set_xyzt_units(xyz="meter")
    for values, roi in ((first, second), (second, first)):
        if reason:
            with pytest.raises(ValueError, match=reason):
                extract_roi_metrics(values, roi)
        else:
            assert extract_roi_metrics(values, roi)["mean"] == 1


@pytest.mark.parametrize("mask_value", [-1, 0.5, 2, math.inf, math.nan, TINY])
def test_mask_must_be_exactly_binary(mask_value) -> None:
    with pytest.raises(ValueError):
        extract_roi_metrics(_image([1]), _image([mask_value]))


@pytest.mark.parametrize("field,value", [
    ("backend", "fsl_featquery"), ("roi_label", "wrong"), ("value_desc", "wrong"),
    ("metrics", ["max"]), ("max", 100), ("mean_psc", 42), ("effective_height", 3),
    ("valid_voxel_count", 5), (" mean ", 3),
])
def test_provenance_cannot_relabel_generic_measurements(field, value) -> None:
    images = _image([0, 2]), _image([1, 1])
    options = dict(roi_label="seed", value_desc="contrast", metrics=["mean"])
    with pytest.raises(ValueError):
        build_extraction_result(*images, **options, provenance={field: value})
    result = build_extraction_result(*images, **options, provenance={"subject_id": "a"})
    assert extraction_result_to_row(result)["subject_id"] == "a"
    if field not in {"roi_label", "value_desc"}:
        with pytest.raises(ValueError):
            extraction_result_to_row(replace(result, provenance={**result.provenance, field: value}))


@pytest.mark.parametrize("metrics", [[], ["mean", "mean"], ["mean", None], "mean"])
def test_ambiguous_metrics_are_rejected(metrics) -> None:
    with pytest.raises(ValueError, match="metric"):
        extract_roi_metrics(_image([1]), _image([1]), metrics=metrics)


@pytest.mark.parametrize("slope,boundary", [(0.5, 2**53), (1.5, 2**52), (1.5, 2**53), (-2.0, 2**53)])
def test_scaled_wide_integers_keep_adjacent_values_or_fail_before_offset(tmp_path: Path, slope, boundary) -> None:
    image = _image([boundary - 1, boundary, boundary - 2], dtype=np.int64)
    path = tmp_path / "offset.nii.gz"
    image.header.set_slope_inter(slope, -slope * boundary)
    nib.save(image, path)
    if slope == 1.5:
        with pytest.raises(ValueError, match="binary64"):
            extract_roi_metrics(nib.load(path), _image([1, 1, 0]))
    else:
        result = extract_roi_metrics(nib.load(path), _image([1, 1, 1]))
        assert result["sum"] == -3 * slope
        image.header.set_slope_inter(slope, 0)
        nib.save(image, path)
        assert extract_roi_metrics(nib.load(path), _image([1, 1, 1]))["median"] == slope * (boundary - 1)


@pytest.mark.parametrize("mask,voxel_count", [([0, 0], 0), ([1, 1], 2)])
def test_empty_support_retains_standalone_missing_indicator(mask, voxel_count) -> None:
    class ArrayImage:
        affine = np.eye(4)
        shape = (1, 1, 2)

        def get_fdata(self, dtype=float):
            return np.array([np.nan, np.inf], dtype=dtype).reshape(self.shape)

    result = extract_roi_metrics(ArrayImage(), _image(mask))
    assert result.pop("voxel_count") == voxel_count
    assert result.pop("valid_voxel_count") == 0
    assert all(math.isnan(value) for value in result.values())


def _scaled_image(path, values, slope, offset, *, dtype=np.float64, version=nib.Nifti2Image):
    data = np.asarray(values, dtype=dtype).reshape(1, 1, -1)
    image = version(data, np.eye(4), dtype=data.dtype)
    image.header.set_slope_inter(slope, offset)
    nib.save(image, path)
    return nib.load(path)


@pytest.mark.parametrize("version", [nib.Nifti1Image, nib.Nifti2Image])
@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
@pytest.mark.parametrize("start,slope", [(2**52 + 1, 0.5), (2**51, -1.5)])
def test_integer_offset_cannot_collapse_or_inflate_adjacent_steps(tmp_path, version, dtype, start, slope) -> None:
    path = tmp_path / "neighbors.nii"
    codes = [start, start + 1]
    exact = _scaled_image(path, codes, slope, 0.5, dtype=dtype, version=version)
    assert extract_roi_metrics(exact, _image([1, 1]))["std"] == abs(slope) / 2
    rounded = _scaled_image(path, codes, slope, math.copysign(0.25, slope), dtype=dtype, version=version)
    with pytest.raises(ValueError, match="binary64"):
        extract_roi_metrics(rounded, _image([1, 1]))


def test_integer_offset_error_limit_is_inclusive_and_local_to_the_mask(tmp_path) -> None:
    codes = [1, 2**52 + 1]
    path = tmp_path / "step.nii"
    image = _scaled_image(path, codes, 1, 2**-20, dtype=np.int64)
    assert extract_roi_metrics(image, _image([0, 1]))["mean"] == codes[1]
    image = _scaled_image(path, codes, 1, math.nextafter(2**-20, 1), dtype=np.int64)
    assert extract_roi_metrics(image, _image([1, 0]))["mean"] == 1 + 2**-20
    with pytest.raises(ValueError, match="binary64"):
        extract_roi_metrics(image, _image([1, 1]))


@pytest.mark.parametrize("version", [nib.Nifti1Image, nib.Nifti2Image])
@pytest.mark.parametrize("scale", [2**52, -(2**52)])
def test_selected_signal_survives_large_opposing_offset(tmp_path, version, scale) -> None:
    # Adjacent binary64 codes decode to 1.25 and 2 (or their negatives).
    x = 1 / 3 + 2**-53
    y = x + 2**-54
    image = _scaled_image(tmp_path / "signal.nii", [x, y, y, MAX], 3 * scale, -scale, version=version)
    result = extract_roi_metrics(image, _image([1, 1, 1, 0]))
    assert result["mean"] == math.copysign(1.75, scale)
    with pytest.raises(ValueError, match="binary64"):
        extract_roi_metrics(image, _image([1, 1, 1, 1]))


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("code,offset", [(1, -1), (5, -7)])
def test_scaled_half_subnormal_rounds_to_zero_and_must_fail(tmp_path, sign, code, offset) -> None:
    image = _scaled_image(tmp_path / "tie.nii", [sign * code * TINY], 1.5, sign * offset * TINY)
    with pytest.raises(ValueError, match="binary64"):
        extract_roi_metrics(image, _image([1]))


def test_scaled_product_can_overflow_with_finite_final_signal(tmp_path) -> None:
    image = _scaled_image(tmp_path / "range.nii", [2, 3, np.inf], MAX, -MAX)
    assert extract_roi_metrics(image, _image([1, 0, 1]), metrics=["mean"]) == {"mean": MAX}
    with pytest.raises(ValueError, match="binary64"):
        extract_roi_metrics(image, _image([0, 1, 1]))


@pytest.mark.parametrize("version", [nib.Nifti1Image, nib.Nifti2Image])
@pytest.mark.parametrize("slope", [1, 2])
def test_signaling_nan_stays_missing_under_strict_numpy_policy(tmp_path, version, slope) -> None:
    codes = np.array([0x7F800001, 0x3F800000], dtype=np.uint32).view(np.float32)
    image = _scaled_image(tmp_path / "nan.nii", codes, slope, 0, dtype=np.float32, version=version)
    with np.errstate(invalid="raise"):
        result = extract_roi_metrics(image, _image([1, 1]))
        assert np.geterr()["invalid"] == "raise"
    assert result["valid_voxel_count"] == 1
    assert result["mean"] == slope


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float64])
def test_rounding_before_cancellation_must_not_create_false_zeros(tmp_path: Path, dtype) -> None:
    slope = 1 + 2**-52
    image = _scaled_image(tmp_path / "scaled.nii", [5, 5], slope, -5 * slope, dtype=dtype)
    with pytest.raises(ValueError, match="binary64"):
        extract_roi_metrics(image, _image([1, 1]))


def test_scaled_nifti1_int32_with_cancelling_offset(tmp_path: Path) -> None:
    slope = 1 + 2**-23
    image = _scaled_image(
        tmp_path / "scaled.nii", [2**30 - 3, 2**30 - 2], slope, -(2**30) * slope,
        dtype=np.int32, version=nib.Nifti1Image,
    )
    with pytest.raises(ValueError, match="binary64"):
        extract_roi_metrics(image, _image([1, 1]))


@pytest.mark.parametrize("values,slope,offset", [
    ([2, 0], 1e308, 0), ([TINY, 2], 0.5, 0), ([1, 0], 1, 2**53),
])
def test_floating_scaling_is_checked_on_selected_support_only(tmp_path: Path, values, slope, offset) -> None:
    image = _scaled_image(tmp_path / "scaled.nii", values, slope, offset)
    with pytest.raises(ValueError, match="binary64"):
        extract_roi_metrics(image, _image([1, 1]))
    result = extract_roi_metrics(image, _image([0, 1]))
    assert result["mean"] == values[1] * slope + offset
    assert result["valid_voxel_count"] == 1


def test_mask_scaling_cannot_round_to_false_zero(tmp_path: Path) -> None:
    image = _scaled_image(tmp_path / "mask.nii", [TINY, 2], 0.5, 0)
    with pytest.raises(ValueError, match="binary64"):
        extract_roi_metrics(_image([100, 2]), image)


@pytest.mark.parametrize("dtype,values,slope,offset,expected", [
    (np.int16, [4, 5], 0.1, 0, 0.45),
    (np.int16, [-7, 18], 0.01, 100, 100.055),
    (np.float64, [np.nan, np.inf, -np.inf, 2], 2, -4, 0),
])
def test_ordinary_decoding_and_exact_zero_remain_usable(tmp_path, dtype, values, slope, offset, expected) -> None:
    image = _scaled_image(tmp_path / "scaled.nii", values, slope, offset, dtype=dtype)
    result = extract_roi_metrics(image, _image([1] * len(values)))
    assert result["mean"] == pytest.approx(expected)
    assert result["valid_voxel_count"] == sum(math.isfinite(x) for x in values)


def test_scaled_mask_accepts_exact_decoded_binary_values(tmp_path: Path) -> None:
    mask = _scaled_image(tmp_path / "mask.nii", [0, 10], 0.1, 0, dtype=np.uint8)
    result = extract_roi_metrics(_image([100, 2]), mask)
    assert result["mean"] == 2 and result["voxel_count"] == 1


def test_integer_scaling_checks_only_selected_codes(tmp_path: Path) -> None:
    image = _scaled_image(tmp_path / "selected.nii", [2, 1], 1e308, 0, dtype=np.int16)
    result = extract_roi_metrics(image, _image([0, 1]))
    assert result["mean"] == 1e308
    assert result["std"] == 0
    with pytest.raises(ValueError, match="binary64"):
        extract_roi_metrics(image, _image([1, 1]))


def test_direct_proxy_offset_cannot_point_into_header(tmp_path):
    path = tmp_path / "broken.nii"
    nib.save(_image([2.]), path)
    with path.open("r+b") as target:
        target.seek(108)  # NIfTI-1 vox_offset
        target.write(bytes(4))
    with pytest.raises(ValueError, match="offset|header"):
        extract_roi_metrics(nib.load(path), _image([1]))


@pytest.mark.parametrize("offset", [352.5, np.inf])
def test_single_file_needs_whole_byte_data_offset(tmp_path, offset):
    path = tmp_path / "bad-offset.nii"
    nib.save(_image([2.]), path)
    with path.open("r+b") as target:
        target.seek(108)
        target.write(np.float32(offset).tobytes())
    with pytest.raises(ValueError):
        load_nifti_image(path)


@pytest.mark.parametrize("slope", [0., np.nan])
def test_single_file_preserves_extensions_and_unscaled_convention(tmp_path, slope):
    path = tmp_path / "extension.nii"
    image = _image([2.])
    image.header.extensions.append(nib.nifti1.Nifti1Extension(6, b"comment"))
    nib.save(image, path)
    with path.open("r+b") as target:
        target.seek(112)  # NIfTI-1 scl_slope
        target.write(np.float32(slope).tobytes())
    loaded = load_nifti_image(path)
    assert loaded.dataobj.offset > 352
    assert extract_roi_metrics(loaded, _image([1]))["mean"] == 2


def test_separate_nifti_image_file_can_start_at_zero(tmp_path):
    path = tmp_path / "pair.hdr"
    nib.save(_image([2.]), path)
    loaded = load_nifti_image(path)
    assert loaded.dataobj.offset == 0
    assert extract_roi_metrics(loaded, _image([1]))["mean"] == 2
