"""Physical ROI operations on synthetic NIfTI grids."""

import pytest

np = pytest.importorskip("numpy")
nib = pytest.importorskip("nibabel")

from research_platform.neuro.nifti import create_sphere_mask, voxel_to_xyz, voxel_volume_mm3, xyz_to_voxel
from research_platform.neuro.psc_files import compute_psc_from_files
from research_platform.neuro.roi_builders import build_coordinate_sphere_roi, copy_manual_mask_roi
from research_platform.neuro.roi_masks import check_min_voxel_count
from research_platform.neuro.roi_peaks import _local_maxima_mask, select_peak_from_map


def _image(data, unit="mm", affine=None, version=nib.Nifti1Image):
    image = version(data, np.eye(4) if affine is None else affine)
    image.header.set_xyzt_units(unit)
    return image


@pytest.mark.parametrize("version", [nib.Nifti1Image, nib.Nifti2Image])
@pytest.mark.parametrize("unit,scale", [("mm", 1), ("meter", 0.001), ("micron", 1000)])
def test_physical_sphere_peak_and_psc_on_stored_grid(tmp_path, version, unit, scale):
    affine = np.diag([-2.0, 2, 2, 1])
    affine[:3, 3] = [18, -11, -2]
    affine[:3] *= scale
    data = np.zeros((7, 7, 7))
    data[4, 3, 3], data[1, 4, 3], data[6, 6, 6] = 6, 12, 99
    effect, baseline = tmp_path / "effect.nii", tmp_path / "baseline.nii"
    nib.save(_image(data, unit, affine, version), effect)
    nib.save(_image(np.full(data.shape, 100.0), unit, affine, version), baseline)
    reference = nib.load(effect)
    center = [12, -5, 4]
    peak = select_peak_from_map(reference, seed_xyz_mm=center, search_radius_mm=2.25)
    assert peak.coordinate_xyz_mm == pytest.approx((10, -5, 4))
    assert peak.value == 6
    assert xyz_to_voxel(center, reference) == (3, 3, 3)
    result = build_coordinate_sphere_roi(
        reference_image=reference, center_xyz_mm=center, radius_mm=2.25,
        roi_label="Seed", output_mask_path=tmp_path / "mask.nii.gz",
    )
    mask = nib.load(result.mask_path)
    assert type(mask) is version
    np.testing.assert_array_equal(mask.affine, reference.affine)
    assert mask.header.get_xyzt_units()[0] == unit
    assert result.voxel_count == 7
    assert result.provenance["volume_mm3"] == pytest.approx(56)
    psc = compute_psc_from_files(
        mask=result.mask_path, estimate=effect, baseline=baseline,
        contrast_id="example", level="run", scaling="signal",
    )
    assert psc["mean_psc"] == pytest.approx(6 / 7)


def test_sheared_grid_uses_voxel_centers_and_boundary_policy():
    affine = np.array([[-2, 1, 0, 12], [0, 1, 0.5, 2], [0, 0, 2, -3], [0, 0, 0, 1]])
    center = voxel_to_xyz([2, 2, 2], affine)
    for include in (True, False):
        actual = create_sphere_mask((5, 5, 5), affine, center, 2, include_boundary=include)
        for index in np.ndindex(actual.shape):
            d = np.linalg.norm((affine @ [*index, 1])[:3] - center)
            assert actual[index] == (d <= 2 if include else d < 2)


@pytest.mark.parametrize("radius", [np.nan, np.inf, True, "nan"])
def test_invalid_physical_radius(radius):
    with pytest.raises(ValueError):
        create_sphere_mask((2, 2, 2), np.eye(4), [0, 0, 0], radius)


def test_boundary_flag_requires_a_boolean():
    with pytest.raises(ValueError, match="bool"):
        create_sphere_mask((2, 2, 2), np.eye(4), [0, 0, 0], 1, include_boundary="false")


def test_uncoded_transform_does_not_establish_world_coordinates():
    image = _image(np.ones((7, 7, 7)))
    image.set_sform(None)
    with pytest.raises(ValueError, match="coded"):
        create_sphere_mask(image.shape, image, [0, 0, 0], 1)
    assert voxel_volume_mm3(image) == 1


def test_unknown_units_block_physical_quantities_only(tmp_path):
    image = _image(np.ones((2, 2, 2)), "unknown")
    for func in (select_peak_from_map, voxel_volume_mm3):
        with pytest.raises(ValueError, match="unit"):
            func(image)
    source = tmp_path / "manual.nii"
    nib.save(image, source)
    result = copy_manual_mask_roi(source_mask_path=source, output_mask_path=tmp_path / "copy.nii", roi_label="ROI")
    assert result.voxel_count == 8
    assert "volume_mm3" not in result.provenance and "voxel_volume_mm3" not in result.provenance


def test_peak_requires_real_values_and_aligned_search_domain():
    data = np.ones((3, 3, 3))
    with pytest.raises(ValueError, match="real"):
        select_peak_from_map(_image(data + 1j))
    for settings in (
        {"search_mask_image": _image(data, "meter")}, {"search_mask": data[:1]},
        {"threshold": np.nan, "allow_below_threshold_fallback": True},
    ):
        with pytest.raises(ValueError):
            select_peak_from_map(_image(data), **settings)


@pytest.mark.parametrize("minimum", [True, 7.5, -1])
def test_direct_qc_requires_nonnegative_integer_counts(minimum):
    with pytest.raises(ValueError):
        check_min_voxel_count(np.ones((3, 3, 3)), min_voxels_fail=minimum)


@pytest.mark.parametrize("flag", ["local_maxima", "allow_below_threshold_fallback"])
def test_peak_flags_require_booleans(flag):
    with pytest.raises(ValueError, match="bool"):
        select_peak_from_map(_image(np.ones((1, 1, 2))), **{flag: "false"})


def test_peak_support_excludes_unrepresentable_codes():
    data = np.array([[[1, 2**53 + 1, 3]]], dtype=np.int64)
    image = nib.Nifti2Image(data, np.eye(4), dtype=np.int64)
    image.header.set_xyzt_units("mm")
    assert select_peak_from_map(image, search_mask=data < 4).value == 3
    assert select_peak_from_map(image, seed_xyz_mm=[0, 0, 0], search_radius_mm=0.1).value == 1
    with pytest.raises(ValueError, match="binary64"):
        select_peak_from_map(image, search_mask=data > 0)


def test_peak_comparison_preserves_threshold_precision():
    image = _image(np.ones((2, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="threshold"):
        select_peak_from_map(image, threshold=1 + 2**-40)


def test_empty_sphere_never_passes_qc(tmp_path):
    settings = dict(
        reference_image=_image(np.ones((2, 2, 2))), center_xyz_mm=[9, 9, 9],
        radius_mm=1, roi_label="Empty", output_mask_path=tmp_path / "empty.nii",
    )
    with pytest.raises(ValueError, match="voxel"):
        build_coordinate_sphere_roi(**settings)
    assert not build_coordinate_sphere_roi(**settings, fail_on_qc=False).qc.passed


@pytest.mark.parametrize("shape", [(1, 6, 7), (8, 7, 6)])
def test_local_maxima_keep_ties_and_ignore_holes(shape):
    values = np.random.default_rng(42).integers(-4, 0, size=shape)
    keep = values != -1
    keep[:, 0] = False
    keep[0, 2, 2:4] = True
    values[0, 2, 2:4] = 0
    expected = np.zeros(shape, dtype=bool)
    for index in np.ndindex(shape):
        box = tuple(slice(max(0, v - 1), v + 2) for v in index)
        if keep[index]:
            expected[index] = values[index] == values[box][keep[box]].max()
    np.testing.assert_array_equal(_local_maxima_mask(values, keep), expected)
