from __future__ import annotations

from pathlib import Path
import hashlib
import json
import struct
import subprocess
import sys
import textwrap

import pytest

np = pytest.importorskip("numpy")
nib = pytest.importorskip("nibabel")

from research_platform.neuro.mvpa.extraction import extract_mvpa_patterns_from_discovery_plan


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]


def test_valid_pe_and_roi_mask_extracts_deterministic_pattern(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.arange(27, dtype=float).reshape((3, 3, 3)))
    mask_data = np.zeros((3, 3, 3), dtype=np.uint8)
    mask_data.ravel(order="C")[[0, 4, 13]] = 1
    mask_path = _write_image(tmp_path / "mask.nii.gz", mask_data)
    noise_path = _write_image(tmp_path / "noise.nii.gz", np.ones((3, 3, 3), dtype=float))

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path, noise_path=noise_path))
    repeated = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path, noise_path=noise_path))

    assert len(result.pattern_rows) == 1
    row = result.pattern_rows[0]
    assert row.usable is True
    assert row.voxel_count == 3
    assert row.valid_voxel_count == 3
    assert row.feature_count == 3
    assert row.voxel_order == "c_flat_index"
    assert row.feature_values == (0.0, 4.0, 13.0)
    assert row.voxel_index_hash == repeated.pattern_rows[0].voxel_index_hash
    assert row.noise_loaded is False
    assert row.noise_status == "not_requested"
    assert row.noise_usable is False
    assert row.noise_feature_count == 0
    assert row.noise_values == ()
    assert result.qc_rows[0].status == "ok"
    assert result.qc_rows[0].noise_status == "not_requested"
    assert result.provenance["load_noise"] is False
    assert result.provenance["noise_status_counts"] == {"not_requested": 1}


@pytest.mark.parametrize("version", [nib.Nifti1Image, nib.Nifti2Image])
def test_scaled_pe_and_noise_keep_signal_after_cancellation(tmp_path, version) -> None:
    x = 1 / 3 + 2**-53
    y = x + 2**-54
    image = version(np.array([[[x, y, y]]]), np.eye(4))
    image.header.set_slope_inter(3 * 2**52, -(2**52))
    path = tmp_path / "scaled.nii.gz"
    nib.save(image, path)
    mask = _write_image(tmp_path / "mask.nii.gz", np.ones(image.shape))
    result = extract_mvpa_patterns_from_discovery_plan(_plan(path, mask, noise_path=path), load_noise=True)
    row = result.pattern_rows[0]
    assert row.feature_values == row.noise_values == (1.25, 2.0, 2.0)


def test_load_noise_true_extracts_noise_in_same_c_flat_voxel_order(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.arange(27, dtype=float).reshape((3, 3, 3)))
    mask_data = np.zeros((3, 3, 3), dtype=np.uint8)
    mask_data.ravel(order="C")[[1, 3, 14]] = 1
    mask_path = _write_image(tmp_path / "mask.nii.gz", mask_data)
    noise_data = (np.arange(27, dtype=float).reshape((3, 3, 3)) + 100.0) / 10.0
    noise_path = _write_image(tmp_path / "sigmasquareds.nii.gz", noise_data)

    result = extract_mvpa_patterns_from_discovery_plan(
        _plan(pe_path, mask_path, noise_path=noise_path),
        load_noise=True,
    )

    assert len(result.pattern_rows) == 1
    row = result.pattern_rows[0]
    assert row.usable is True
    assert row.feature_values == (1.0, 3.0, 14.0)
    assert row.noise_loaded is True
    assert row.noise_status == "ok"
    assert row.noise_usable is True
    assert row.noise_values == (10.1, 10.3, 11.4)
    assert row.noise_feature_count == row.feature_count
    assert row.noise_voxel_order == "c_flat_index"
    assert row.noise_voxel_index_hash == row.voxel_index_hash
    assert row.noise_min == 10.1
    assert row.noise_max == 11.4
    assert row.noise_mean == pytest.approx((10.1 + 10.3 + 11.4) / 3.0)
    assert row.noise_nonfinite_count == 0
    assert row.noise_nonpositive_count == 0

    qc = result.qc_rows[0]
    assert qc.status == "ok"
    assert qc.usable is True
    assert qc.noise_status == "ok"
    assert qc.noise_usable is True
    assert qc.noise_feature_count == row.feature_count
    assert qc.noise_voxel_index_hash == row.voxel_index_hash
    assert result.provenance["noise_requested_count"] == 1
    assert result.provenance["noise_loaded_count"] == 1
    assert result.provenance["noise_usable_count"] == 1
    assert result.provenance["noise_status_counts"] == {"ok": 1}


def test_voxel_identity_binds_ordered_indices_to_exact_pe_grid(tmp_path: Path) -> None:
    def extract(shape=(3, 3, 3), *, shift=0.0, scale=1.0, unit="mm", indices=(0, 4, 13)):
        affine = np.eye(4)
        affine[0, 0] = scale
        affine[0, 3] = shift
        mask = np.zeros(shape, dtype=np.uint8)
        mask.flat[list(indices)] = 1
        pe_path = _write_image(tmp_path / "pe.nii", np.ones(shape), affine=affine, unit=unit)
        mask_path = _write_image(tmp_path / "mask.nii", mask, affine=affine, unit=unit)
        result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path, noise_path=pe_path), load_noise=True)
        row = result.pattern_rows[0]
        assert row.voxel_index_hash == row.noise_voxel_index_hash
        return row, result.provenance

    row, provenance = extract()
    for changed, _ in (
        extract((1, 3, 9)), extract(shift=40.0), extract(unit="meter"), extract(unit="unknown"),
        extract(scale=np.nextafter(np.float32(1), np.float32(2))), extract(indices=(0, 4, 14)),
    ):
        assert changed.voxel_index_hash != row.voxel_index_hash
        assert changed.pattern_id != row.pattern_id
    assert extract(shift=-0.0)[0].voxel_index_hash == row.voxel_index_hash
    domain = "research_platform.neuro.mvpa.voxel_index.v2"
    expected = hashlib.sha256(
        domain.encode("ascii") + b"\0" + struct.pack("<3Q16d", 3, 3, 3, *np.eye(4).flat)
        + b"mm\0" + struct.pack("<3Q", 0, 4, 13)
    ).hexdigest()
    assert row.voxel_index_hash == expected
    assert provenance["voxel_index_hash_version"] == domain


@pytest.mark.parametrize("unit", ["unknown", "meter"])
def test_mask_and_noise_spatial_units_must_match_pe(tmp_path: Path, unit: str) -> None:
    data = np.ones((2, 2, 2))
    pe = _write_image(tmp_path / "pe.nii", data, unit="mm")
    other = _write_image(tmp_path / "other.nii", data, unit=unit)
    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe, other))
    assert not result.pattern_rows
    assert result.qc_rows[0].status == "geometry_mismatch"
    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe, pe, noise_path=other), load_noise=True)
    row = result.pattern_rows[0]
    assert row.usable and not row.noise_usable
    assert row.noise_status == "noise_geometry_mismatch"
    assert row.noise_voxel_index_hash is None


def test_opposing_coded_orientation_blocks_only_affected_mvpa_values(tmp_path: Path) -> None:
    data = np.ones((2, 2, 2))
    valid = _write_image(tmp_path / "valid.nii", data)
    image = nib.Nifti1Image(data, np.eye(4))
    image.set_qform(np.diag([-1, 1, 1, 1]), code=1)
    conflict = tmp_path / "conflict.nii"
    nib.save(image, conflict)
    for plan in (_plan(valid, conflict), _plan(conflict, valid)):
        result = extract_mvpa_patterns_from_discovery_plan(plan)
        assert not result.pattern_rows
        assert result.qc_rows[0].status == "geometry_mismatch"
    result = extract_mvpa_patterns_from_discovery_plan(_plan(valid, valid, noise_path=conflict), load_noise=True)
    row = result.pattern_rows[0]
    assert row.usable and not row.noise_usable
    assert row.noise_status == "noise_geometry_mismatch"


@pytest.mark.parametrize("shift, valid", [(5e-6, True), (2e-5, False)])
def test_mask_and_noise_affine_tolerance_within_a_unit(tmp_path: Path, shift: float, valid: bool) -> None:
    data = np.ones((2, 2, 2))
    affine = np.eye(4)
    affine[0, 3] = shift
    pe = _write_image(tmp_path / "pe.nii", data)
    other = _write_image(tmp_path / "other.nii", data, affine=affine)
    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe, other))
    assert bool(result.pattern_rows) == valid
    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe, pe, noise_path=other), load_noise=True)
    assert result.pattern_rows[0].noise_usable == valid


def test_nonfinite_chosen_affine_gives_geometry_qc(tmp_path: Path, monkeypatch) -> None:
    path = _write_image(tmp_path / "pe.nii", np.ones((2, 2, 2)))
    image = nib.load(path)
    image.affine[0, 3] = np.inf
    monkeypatch.setattr("research_platform.neuro.mvpa.extraction.load_nifti_image", lambda _: image)
    result = extract_mvpa_patterns_from_discovery_plan(_plan(path, path))
    assert not result.pattern_rows
    assert result.qc_rows[0].status == "geometry_mismatch"


def test_empty_roi_mask_emits_qc_without_pattern(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.arange(27, dtype=float).reshape((3, 3, 3)))
    mask_path = _write_image(tmp_path / "empty_mask.nii.gz", np.zeros((3, 3, 3), dtype=np.uint8))

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path))

    assert result.pattern_rows == ()
    qc = result.qc_rows[0]
    assert qc.usable is False
    assert qc.status == "empty_roi_mask"
    assert qc.mask_status == "empty"
    assert qc.voxel_count == 0


def test_geometry_mismatch_emits_qc_without_pattern(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.ones((3, 3, 3), dtype=float))
    mask_data = np.ones((2, 2, 2), dtype=np.uint8)
    mask_path = _write_image(tmp_path / "mask.nii.gz", mask_data)

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path))

    assert result.pattern_rows == ()
    qc = result.qc_rows[0]
    assert qc.usable is False
    assert qc.status == "geometry_mismatch"
    assert qc.geometry_status == "mismatch"


def test_missing_pe_image_emits_qc_without_pattern(tmp_path: Path) -> None:
    pe_path = tmp_path / "missing_pe.nii.gz"
    mask_path = _write_image(tmp_path / "mask.nii.gz", np.ones((3, 3, 3), dtype=np.uint8))

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path))

    assert result.pattern_rows == ()
    qc = result.qc_rows[0]
    assert qc.usable is False
    assert qc.status == "missing_pe_image"
    assert qc.pe_exists is False


def test_missing_roi_mask_emits_qc_without_pattern(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.ones((3, 3, 3), dtype=float))
    mask_path = tmp_path / "missing_mask.nii.gz"

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path))

    assert result.pattern_rows == ()
    qc = result.qc_rows[0]
    assert qc.usable is False
    assert qc.status == "missing_roi_mask"
    assert qc.mask_exists is False


def test_missing_noise_with_load_noise_false_keeps_pattern_usable(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.arange(8, dtype=float).reshape((2, 2, 2)))
    mask_path = _write_image(tmp_path / "mask.nii.gz", np.ones((2, 2, 2), dtype=np.uint8))
    noise_path = tmp_path / "missing_noise.nii.gz"

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path, noise_path=noise_path), load_noise=False)

    assert len(result.pattern_rows) == 1
    qc = result.qc_rows[0]
    assert qc.usable is True
    assert qc.status == "ok"
    assert qc.noise_image == noise_path.as_posix()
    assert qc.noise_exists is False
    assert qc.noise_status == "not_requested"
    assert result.pattern_rows[0].noise_status == "not_requested"


def test_missing_noise_with_load_noise_true_keeps_pe_pattern_usable(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.arange(8, dtype=float).reshape((2, 2, 2)))
    mask_path = _write_image(tmp_path / "mask.nii.gz", np.ones((2, 2, 2), dtype=np.uint8))
    noise_path = tmp_path / "missing_noise.nii.gz"

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path, noise_path=noise_path), load_noise=True)

    assert len(result.pattern_rows) == 1
    row = result.pattern_rows[0]
    assert row.usable is True
    assert row.feature_count == 8
    assert row.noise_loaded is False
    assert row.noise_status == "missing_noise_image"
    assert row.noise_usable is False
    assert row.noise_feature_count == 0
    assert row.noise_values == ()
    qc = result.qc_rows[0]
    assert qc.status == "ok"
    assert qc.usable is True
    assert qc.noise_exists is False
    assert qc.noise_status == "missing_noise_image"
    assert qc.noise_usable is False
    assert result.provenance["noise_status_counts"] == {"missing_noise_image": 1}


def test_noise_geometry_mismatch_keeps_pe_pattern_usable(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.arange(27, dtype=float).reshape((3, 3, 3)))
    mask_path = _write_image(tmp_path / "mask.nii.gz", np.ones((3, 3, 3), dtype=np.uint8))
    noise_path = _write_image(tmp_path / "noise_wrong_shape.nii.gz", np.ones((2, 2, 2), dtype=float))

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path, noise_path=noise_path), load_noise=True)

    assert len(result.pattern_rows) == 1
    row = result.pattern_rows[0]
    assert row.usable is True
    assert row.noise_loaded is True
    assert row.noise_status == "noise_geometry_mismatch"
    assert row.noise_usable is False
    assert row.noise_feature_count == 0
    assert row.noise_voxel_index_hash is None
    assert row.noise_values == ()
    qc = result.qc_rows[0]
    assert qc.status == "ok"
    assert qc.noise_status == "noise_geometry_mismatch"
    assert qc.noise_loaded is True


def test_nonfinite_noise_values_are_flagged_without_exposing_values(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.arange(8, dtype=float).reshape((2, 2, 2)))
    mask_data = np.zeros((2, 2, 2), dtype=np.uint8)
    mask_data.ravel(order="C")[[0, 1, 7]] = 1
    mask_path = _write_image(tmp_path / "mask.nii.gz", mask_data)
    noise_data = np.ones((2, 2, 2), dtype=float)
    noise_data.ravel(order="C")[1] = np.nan
    noise_path = _write_image(tmp_path / "noise_nan.nii.gz", noise_data)

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path, noise_path=noise_path), load_noise=True)

    row = result.pattern_rows[0]
    assert row.usable is True
    assert row.noise_status == "nonfinite_noise_values"
    assert row.noise_usable is False
    assert row.noise_feature_count == row.feature_count
    assert row.noise_voxel_index_hash == row.voxel_index_hash
    assert row.noise_nonfinite_count == 1
    assert row.noise_nonpositive_count == 0
    assert row.noise_values == ()
    assert row.noise_min == 1.0
    assert row.noise_max == 1.0
    qc = result.qc_rows[0]
    assert qc.noise_status == "nonfinite_noise_values"
    assert qc.noise_nonfinite_count == 1


def test_zero_or_negative_noise_values_are_flagged_without_exposing_values(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.arange(8, dtype=float).reshape((2, 2, 2)))
    mask_data = np.zeros((2, 2, 2), dtype=np.uint8)
    mask_data.ravel(order="C")[[0, 1, 7]] = 1
    mask_path = _write_image(tmp_path / "mask.nii.gz", mask_data)
    noise_data = np.ones((2, 2, 2), dtype=float)
    noise_data.ravel(order="C")[0] = 0.0
    noise_data.ravel(order="C")[7] = -2.0
    noise_path = _write_image(tmp_path / "noise_nonpositive.nii.gz", noise_data)

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path, noise_path=noise_path), load_noise=True)

    row = result.pattern_rows[0]
    assert row.usable is True
    assert row.noise_status == "nonpositive_noise_values"
    assert row.noise_usable is False
    assert row.noise_feature_count == row.feature_count
    assert row.noise_voxel_index_hash == row.voxel_index_hash
    assert row.noise_nonfinite_count == 0
    assert row.noise_nonpositive_count == 2
    assert row.noise_values == ()
    assert row.noise_min == -2.0
    assert row.noise_max == 1.0
    qc = result.qc_rows[0]
    assert qc.noise_status == "nonpositive_noise_values"
    assert qc.noise_nonpositive_count == 2


def test_drop_features_noise_policy_preserves_nonpositive_noise_values(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.arange(8, dtype=float).reshape((2, 2, 2)))
    mask_data = np.zeros((2, 2, 2), dtype=np.uint8)
    mask_data.ravel(order="C")[[0, 1, 7]] = 1
    mask_path = _write_image(tmp_path / "mask.nii.gz", mask_data)
    noise_data = np.ones((2, 2, 2), dtype=float)
    noise_data.ravel(order="C")[0] = 0.0
    noise_data.ravel(order="C")[7] = -2.0
    noise_path = _write_image(tmp_path / "noise_nonpositive.nii.gz", noise_data)

    result = extract_mvpa_patterns_from_discovery_plan(
        _plan(pe_path, mask_path, noise_path=noise_path, noise_nonpositive_policy="drop_features"),
        load_noise=True,
    )

    row = result.pattern_rows[0]
    assert row.noise_status == "nonpositive_noise_values"
    assert row.noise_usable is False
    assert row.noise_nonpositive_count == 2
    assert row.noise_values == (0.0, 1.0, -2.0)
    assert result.provenance["noise_nonpositive_policy"] == "drop_features"


def test_excluded_unit_emits_qc_without_loading_images(tmp_path: Path) -> None:
    pe_path = tmp_path / "would_fail_if_loaded_pe.nii.gz"
    mask_path = tmp_path / "would_fail_if_loaded_mask.nii.gz"
    noise_path = tmp_path / "would_fail_if_loaded_noise.nii.gz"
    plan = _plan(pe_path, mask_path, noise_path=noise_path)
    plan["condition_pe_rows"][0]["excluded"] = True
    plan["condition_pe_rows"][0]["exclusion_reason"] = "Configured motion exclusion"

    result = extract_mvpa_patterns_from_discovery_plan(plan, load_noise=True)

    assert result.pattern_rows == ()
    qc = result.qc_rows[0]
    assert qc.status == "excluded"
    assert qc.usable is False
    assert qc.excluded is True
    assert qc.exclusion_reason == "Configured motion exclusion"
    assert qc.pe_exists is None
    assert qc.mask_exists is None
    assert qc.noise_exists is None
    assert qc.noise_loaded is False
    assert qc.noise_status == "not_checked"


def test_configured_run_exclusion_records_policy_and_skips_before_extraction(tmp_path: Path) -> None:
    plan = _plan(
        tmp_path / "would_fail_if_loaded_pe.nii.gz",
        tmp_path / "would_fail_if_loaded_mask.nii.gz",
        noise_path=tmp_path / "would_fail_if_loaded_noise.nii.gz",
        subject_id="participant-a",
        session_id="session-a",
        run_id="run-a",
        condition_id="condition-a",
        task_id="task-alpha",
        roi_label="roi-alpha",
    )
    plan["exclusions"] = [
        {
            "id": "exclude-run-a",
            "subject_id": "participant-a",
            "session_id": "session-a",
            "run_id": "run-a",
            "reason": "Synthetic configured exclusion",
            "source_config_field": "mvpa_set.run_exclusions",
        }
    ]

    result = extract_mvpa_patterns_from_discovery_plan(plan, load_noise=True)

    assert result.pattern_rows == ()
    qc = result.qc_rows[0]
    assert qc.status == "excluded"
    assert qc.exclusion_id == "exclude-run-a"
    assert qc.exclusion_source_field == "mvpa_set.run_exclusions"
    assert qc.skipped_stage == "before_extraction"
    assert qc.pe_exists is None
    assert qc.mask_exists is None
    assert qc.noise_exists is None
    assert result.provenance["run_exclusion_policy_rows"] == (
        {
            "id": "exclude-run-a",
            "subject_id": "participant-a",
            "session_id": "session-a",
            "run_id": "run-a",
            "reason": "Synthetic configured exclusion",
            "source_config_field": "mvpa_set.run_exclusions",
            "status": "configured",
        },
    )
    assert result.provenance["excluded_run_rows"] == (
        {
            "subject_id": "participant-a",
            "session_id": "session-a",
            "run_id": "run-a",
            "reason": "Synthetic configured exclusion",
            "exclusion_id": "exclude-run-a",
            "source_config_field": "mvpa_set.run_exclusions",
            "skipped_stage": "before_extraction",
            "status": "excluded",
        },
    )


def test_within_roi_mean_centering_preserves_noise_and_grouping_values(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.arange(8, dtype=float).reshape((2, 2, 2)))
    mask_data = np.zeros((2, 2, 2), dtype=np.uint8)
    mask_data.ravel(order="C")[[1, 3, 7]] = 1
    mask_path = _write_image(tmp_path / "mask.nii.gz", mask_data)
    noise_path = _write_image(tmp_path / "noise.nii.gz", np.arange(8, dtype=float).reshape((2, 2, 2)) + 10.0)
    plan = _plan(
        pe_path,
        mask_path,
        noise_path=noise_path,
        subject_id="participant-a",
        session_id="session-a",
        run_id="run-a",
        condition_id="condition-a",
        task_id="task-alpha",
        roi_label="roi-alpha",
    )
    plan["mean_centering"] = {"enabled": True, "scope": "roi"}
    plan["grouping_columns"] = ["cohort_label", "task_id"]
    plan["condition_pe_rows"][0]["cohort_label"] = "cohort-alpha"  # type: ignore[index]
    plan["roi_source_rows"][0]["cohort_label"] = "cohort-alpha"  # type: ignore[index]

    result = extract_mvpa_patterns_from_discovery_plan(plan, load_noise=True)

    row = result.pattern_rows[0]
    assert row.mean_centering_applied is True
    assert row.mean_centering_scope == "roi"
    assert row.feature_values == pytest.approx((-8.0 / 3.0, -2.0 / 3.0, 10.0 / 3.0))
    assert row.noise_values == (11.0, 13.0, 17.0)
    assert row.grouping_values == {"cohort_label": "cohort-alpha", "task_id": "task-alpha"}
    assert row.to_dict()["cohort_label"] == "cohort-alpha"
    assert row.to_dict()["task_id"] == "task-alpha"


def _vector_plan(tmp_path: Path, values: list[float]) -> dict[str, object]:
    shape = (1, 1, len(values))
    pe = _write_image(tmp_path / "pe.nii", np.array(values).reshape(shape))
    mask = _write_image(tmp_path / "mask.nii", np.ones(shape, dtype=np.uint8))
    return _plan(pe, mask, noise_path=pe)


@pytest.mark.parametrize(
    "values, expected",
    [
        ([1e15 + 0.5, 1e15 + 0.625], (-0.0625, 0.0625)),
        ([0.2] * 3, (0.0,) * 3),
        ([1e308] * 3, (0.0,) * 3),
        ([0.0, 1e-323], (-5e-324, 5e-324)),
        ([1e308, -1e308, 3.0], (1e308, -1e308, 2.0)),
    ],
)
def test_centering_rounds_only_the_final_differences(tmp_path: Path, values, expected) -> None:
    plan = _vector_plan(tmp_path, values)
    assert extract_mvpa_patterns_from_discovery_plan(plan).pattern_rows[0].feature_values == tuple(values)
    plan["mean_centering"] = {"enabled": True, "scope": "roi"}
    result = extract_mvpa_patterns_from_discovery_plan(plan, load_noise=True)
    assert result.pattern_rows[0].feature_values == expected
    json.dumps(result.to_dict(), allow_nan=False)


def test_noise_summary_stays_finite_when_the_sum_overflows(tmp_path: Path) -> None:
    result = extract_mvpa_patterns_from_discovery_plan(_vector_plan(tmp_path, [1e308] * 3), load_noise=True)
    assert result.pattern_rows[0].noise_mean == 1e308
    assert result.qc_rows[0].noise_mean == 1e308
    json.dumps(result.to_dict(), allow_nan=False)


def test_mixed_extreme_noise_retains_nonpositive_qc_after_sum_overflow(tmp_path: Path) -> None:
    values = [1e308, 1e308, -1e308, -1e308, 1.0]
    result = extract_mvpa_patterns_from_discovery_plan(_vector_plan(tmp_path, values), load_noise=True)
    row = result.pattern_rows[0]
    assert row.noise_mean == result.qc_rows[0].noise_mean == 0.2
    assert row.noise_status == "nonpositive_noise_values"
    assert not row.noise_usable and row.noise_nonpositive_count == 2
    assert row.feature_values == tuple(values)


@pytest.mark.parametrize("values", [[0.0, 5e-324], [1.7e308, -1.7e308, -1.7e308]])
def test_unrepresentable_centered_features_fail_qc(tmp_path: Path, values) -> None:
    plan = _vector_plan(tmp_path, values)
    plan["mean_centering"] = {"enabled": True}
    result = extract_mvpa_patterns_from_discovery_plan(plan)
    assert not result.pattern_rows
    assert result.errors and not result.qc_rows[0].usable
    assert result.qc_rows[0].status == "invalid_centered_values"
    with pytest.raises(ValueError, match="centered"):
        extract_mvpa_patterns_from_discovery_plan(plan, fail_fast=True)


@pytest.mark.parametrize("counts", [
    {"event_count": 1.5}, {"event_count": float("inf")}, {"n_events": True},
    {"event_count": -1}, {"event_count": 1, "n_events": 2}, {"event_count": 1, "n_events": True},
])
def test_invalid_saved_event_counts_fail_before_image_loading(tmp_path: Path, counts) -> None:
    plan = _plan(tmp_path / "missing.nii", tmp_path / "mask.nii")
    plan["condition_pe_rows"][0].update(counts)
    with pytest.raises(ValueError, match="event"):
        extract_mvpa_patterns_from_discovery_plan(plan)


@pytest.mark.parametrize("raw", [
    True, {"enabled": "true"}, {"enabled": False, "scope": "roi"},
    {"enabled": True, "scope": "none"}, {"enabled": True, "scope": "other"},
])
def test_invalid_saved_centering_fails_before_image_loading(tmp_path: Path, raw) -> None:
    plan = _plan(tmp_path / "missing.nii", tmp_path / "mask.nii")
    plan["mean_centering"] = raw
    with pytest.raises(ValueError, match="mean_centering"):
        extract_mvpa_patterns_from_discovery_plan(plan)


def test_equivalent_event_counts_and_centering_aliases(tmp_path: Path) -> None:
    plan = _vector_plan(tmp_path, [1.0, 2.0])
    plan["condition_pe_rows"][0].update(event_count="03", n_events=3)
    plan["mean_centering"] = {"enabled": True, "scope": "within_roi"}
    row = extract_mvpa_patterns_from_discovery_plan(plan).pattern_rows[0]
    assert row.event_count == 3 and row.mean_centering_scope == "roi"
    assert row.feature_values == (-0.5, 0.5)


def test_event_threshold_metadata_remains_not_evaluated(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.ones((2, 2, 2), dtype=float))
    mask_path = _write_image(tmp_path / "mask.nii.gz", np.ones((2, 2, 2), dtype=np.uint8))

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path))

    assert result.qc_rows[0].event_threshold_status == "not_evaluated"
    assert result.provenance["event_threshold_rows"][0]["status"] == "not_evaluated"


def test_condition_event_count_is_preserved_on_pattern_rows(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.ones((2, 2, 2), dtype=float))
    mask_path = _write_image(tmp_path / "mask.nii.gz", np.ones((2, 2, 2), dtype=np.uint8))

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path, event_count=3))

    assert result.pattern_rows[0].event_count == 3
    assert result.pattern_rows[0].to_dict()["event_count"] == 3


def test_output_is_json_safe(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.ones((2, 2, 2), dtype=float))
    mask_path = _write_image(tmp_path / "mask.nii.gz", np.ones((2, 2, 2), dtype=np.uint8))

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path))

    encoded = json.dumps(result.to_dict(), sort_keys=True, allow_nan=False)
    assert '"executed": true' in encoded
    assert '"pattern_rows"' in encoded
    assert '"qc_rows"' in encoded


def test_output_with_invalid_noise_is_json_safe_without_nan(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.ones((2, 2, 2), dtype=float))
    mask_path = _write_image(tmp_path / "mask.nii.gz", np.ones((2, 2, 2), dtype=np.uint8))
    noise_data = np.ones((2, 2, 2), dtype=float)
    noise_data[0, 0, 0] = np.nan
    noise_path = _write_image(tmp_path / "noise_nan.nii.gz", noise_data)

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path, noise_path=noise_path), load_noise=True)

    encoded = json.dumps(result.to_dict(), sort_keys=True, allow_nan=False)
    assert '"noise_status": "nonfinite_noise_values"' in encoded
    assert '"noise_values": []' in encoded


def test_extraction_does_not_write_outputs(tmp_path: Path) -> None:
    pe_path = _write_image(tmp_path / "pe.nii.gz", np.arange(8, dtype=float).reshape((2, 2, 2)))
    mask_path = _write_image(tmp_path / "mask.nii.gz", np.ones((2, 2, 2), dtype=np.uint8))
    noise_path = _write_image(tmp_path / "noise.nii.gz", np.ones((2, 2, 2), dtype=float))
    before = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file())

    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe_path, mask_path, noise_path=noise_path), load_noise=True)

    after = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file())
    assert len(result.pattern_rows) == 1
    assert after == before


def test_extraction_imports_use_no_forbidden_dependencies() -> None:
    script = textwrap.dedent(
        """
        import builtins
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path("packages/research-neuro/src").resolve()))
        forbidden = {
            "research_platform.analysis",
            "research_platform.bids",
            "research_platform.core",
            "research_platform.viz",
            "research_platform.ml",
            "rsatoolbox",
            "nilearn",
            "pandas",
            "polars",
            "scipy",
            "sklearn",
            "pipelines",
            "ops",
        }
        real_import = builtins.__import__

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name in forbidden or any(name.startswith(prefix + ".") for prefix in forbidden):
                raise RuntimeError(f"forbidden import: {name}")
            return real_import(name, globals, locals, fromlist, level)

        builtins.__import__ = guarded_import
        import research_platform.neuro.mvpa.extraction  # noqa: F401
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=WORKSPACE_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def _write_image(path: Path, data: object, *, affine: object | None = None, unit: str = "unknown") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(np.asarray(data), np.eye(4) if affine is None else affine)
    image.header.set_xyzt_units(xyz=unit)
    nib.save(image, path)
    return path


def _plan(
    pe_path: Path,
    mask_path: Path,
    *,
    noise_path: Path | None = None,
    subject_id: str = "001",
    session_id: str = "01",
    run_id: str = "01",
    condition_id: str = "faces",
    task_id: str = "memory",
    roi_label: str = "SeedA",
    event_count: int | None = None,
    noise_nonpositive_policy: str | None = None,
) -> dict[str, object]:
    distance_row = {"metric": "crossnobis", "engine": "native_reference", "cv_unit": "run"}
    if noise_nonpositive_policy is not None:
        distance_row["noise_nonpositive_policy"] = noise_nonpositive_policy
    return {
        "mvpa_set": "memory_mvpa",
        "status": "valid",
        "distances": [distance_row],
        "condition_pe_rows": [
            {
                "subject_id": subject_id,
                "session_id": session_id,
                "run_id": run_id,
                "condition_id": condition_id,
                "pattern_source_name": "first_level_pe",
                "source_name": "first_level_pe",
                "pe_image": pe_path.as_posix(),
                "noise_image": noise_path.as_posix() if noise_path is not None else None,
                "event_count": event_count,
                "status": "ok",
            }
        ],
        "roi_source_rows": [
            {
                "subject_id": subject_id,
                "session_id": session_id,
                "run_id": run_id,
                "task_id": task_id,
                "direction": "AP",
                "model": "modelA",
                "roi_source_name": "explicit_rois",
                "source_name": "explicit_rois",
                "roi_label": roi_label,
                "mask_path": mask_path.as_posix(),
                "status": "ok",
            }
        ],
        "input_checks": [],
        "provenance_rows": [],
        "event_threshold_rows": [
            {
                "threshold": "min_events_per_condition_per_run",
                "value": 1,
                "status": "not_evaluated",
                "reason": "event_counts_not_read_phase_2f",
            }
        ],
    }


@pytest.mark.parametrize("role", ["pe", "mask", "noise"])
@pytest.mark.parametrize("kind", ["complex64", "complex128", "wide", "scaled"])
def test_image_precision_is_checked_separately_for_each_input(tmp_path: Path, role: str, kind: str) -> None:
    paths = {name: _write_image(tmp_path / f"{name}.nii", np.ones((1, 1, 2))) for name in ("pe", "mask", "noise")}
    if kind == "wide":
        data = np.array([2**53, 2**53 + 1], dtype=np.int64)
    elif kind == "scaled":
        data = np.array([0, 1], dtype=np.int16)
    else:
        data = np.ones(2, dtype=kind)
    image = nib.Nifti1Image(data.reshape(1, 1, 2), np.eye(4), dtype=data.dtype)
    if kind == "scaled":
        image.header.set_slope_inter(1, 2**53)
    nib.save(image, paths[role])
    result = extract_mvpa_patterns_from_discovery_plan(
        _plan(paths["pe"], paths["mask"], noise_path=paths["noise"]), load_noise=True,
    )
    if role == "noise":
        row, = result.pattern_rows
        assert row.usable and not row.noise_usable and not row.noise_values
        assert row.noise_status == "invalid_noise_image"
    else:
        assert not result.pattern_rows
        assert result.qc_rows[0].status == ("invalid_pe_image" if role == "pe" else "invalid_roi_mask")


def test_selected_integer_features_keep_their_unit_difference(tmp_path: Path) -> None:
    values = np.array([2**53 - 1, 2**53, 2**53 + 1], dtype=np.int64)
    pe = tmp_path / "pe.nii"
    nib.save(nib.Nifti1Image(values.reshape(1, 1, 3), np.eye(4), dtype=values.dtype), pe)
    mask = _write_image(tmp_path / "mask.nii", np.array([[[1, 1, 0]]], dtype=np.uint8))
    result = extract_mvpa_patterns_from_discovery_plan(_plan(pe, mask, noise_path=pe), load_noise=True)
    row, = result.pattern_rows
    assert row.feature_values == (2**53 - 1, 2**53)
    assert row.noise_values == row.feature_values


@pytest.mark.parametrize("role", ["pe", "mask", "noise"])
@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
def test_incomplete_voxel_data_has_image_specific_qc(tmp_path: Path, role: str, suffix: str) -> None:
    import gzip

    paths = {name: _write_image(tmp_path / f"{name}{suffix}", np.ones((1, 1, 3))) for name in ("pe", "mask", "noise")}
    path = paths[role]
    data = path.read_bytes()
    if suffix == ".nii.gz":
        data = gzip.compress(gzip.decompress(data)[:-10])
    else:
        data = data[:-10]
    path.write_bytes(data)
    assert nib.load(path).shape == (1, 1, 3)
    plan = _plan(paths["pe"], paths["mask"], noise_path=paths["noise"])
    result = extract_mvpa_patterns_from_discovery_plan(plan, load_noise=True)
    if role == "noise":
        row, = result.pattern_rows
        assert row.usable and not row.noise_usable and not row.noise_values
        assert row.noise_status == "invalid_noise_image"
    else:
        assert not result.pattern_rows
        assert result.qc_rows[0].status == ("invalid_pe_image" if role == "pe" else "invalid_roi_mask")
        with pytest.raises(ValueError, match="read"):
            extract_mvpa_patterns_from_discovery_plan(plan, load_noise=True, fail_fast=True)


@pytest.mark.parametrize("role", ["pe", "noise"])
@pytest.mark.parametrize("slope,offset", [(1 + 2**-52, -5 * (1 + 2**-52)), (1.5, 2**52)])
def test_narrow_integer_scaling_loss_keeps_input_specific_qc(tmp_path, role, slope, offset) -> None:
    valid = _write_image(tmp_path / "valid.nii", np.ones((1, 1, 2)))
    invalid = tmp_path / "invalid.nii"
    image = nib.Nifti2Image(np.full((1, 1, 2), 5, dtype=np.int16), np.eye(4))
    image.header.set_slope_inter(slope, offset)
    nib.save(image, invalid)
    plan = _plan(invalid if role == "pe" else valid, valid, noise_path=invalid if role == "noise" else valid)
    result = extract_mvpa_patterns_from_discovery_plan(plan, load_noise=True)
    if role == "pe":
        assert not result.pattern_rows and result.qc_rows[0].status == "invalid_pe_image"
    else:
        row, = result.pattern_rows
        assert row.usable and not row.noise_usable and row.noise_status == "invalid_noise_image"
