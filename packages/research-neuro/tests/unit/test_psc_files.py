"""Synthetic file-level checks for native percent signal change."""

import gzip
import json
import os

import pytest

np = pytest.importorskip("numpy")
nib = pytest.importorskip("nibabel")

from research_platform.neuro.psc import compute_percent_signal_change
from research_platform.neuro.psc_files import compute_psc_from_files


def _image(path, values, *, unit="mm", affine=np.eye(4), coded=True, slope=1, offset=0):
    data = np.asarray(values)
    if data.ndim == 1:
        data = data.reshape((-1, 1, 1))
    image = nib.Nifti2Image(data, affine, dtype=data.dtype)
    image.header.set_xyzt_units(unit)
    image.header.set_slope_inter(slope, offset)
    if not coded:
        image.set_sform(None, code=0)
        image.set_qform(None, code=0)
    nib.save(image, path)
    return path


@pytest.fixture
def inputs(tmp_path):
    return dict(
        mask=_image(tmp_path / " mask.nii.gz", [1, 1, 1, 0]),
        estimate=_image(tmp_path / "signed effect.nii", [2., -1., 6., np.nan]),
        baseline=_image(tmp_path / "mean.nii.gz", [200, 100, 300, 0]),
        level="run", contrast_id="task", scaling="height", height=1.5,
    )


def _feat(tmp_path, *, fixed=False):
    folder = tmp_path / "model.gfeat" / "cope2.feat" if fixed else tmp_path / "run 1.feat"
    (folder / "stats").mkdir(parents=True)
    (folder / "design.con").write_text(
        "/ContrastName1\tA vs B\n/ContrastName2\tB vs A\n"
        "/NumContrasts 2\n/NumWaves 2\n/PPheights .50 7.5e-1\n/Matrix\n1 0\n-1 0\n"
    )
    if fixed:
        (folder / "design.lcon").write_text("1.125\n")
    _image(folder / "stats/cope1.nii", [1, 7, 5])
    _image(folder / "stats/cope2.nii.gz", [-1, -7, -5])
    _image(folder / "mean_func.nii", [150, 450, 350])
    return dict(mask=_image(tmp_path / "roi.nii", [1, 1, 1]),
                level="fixed_effects" if fixed else "run", feat_dir=folder, cope=2)


def test_explicit_equivalence_and_plan(inputs):
    plan = compute_psc_from_files(**inputs, plan_only=True)
    assert plan["status"] == "planned" and plan["deferred_checks"] and "mean_psc" not in plan
    assert plan["mask"] == str(inputs["mask"].resolve())
    assert plan["spatial_units"] == "mm" and plan["shape"] == [4, 1, 1]
    assert plan["affine"] == np.eye(4).tolist()
    actual = compute_psc_from_files(**inputs)
    expected = compute_percent_signal_change(
        [2, -1, 6], [200, 100, 300], level="run", contrast_id="task", scaling="height", height=1.5,
    ).to_dict()
    assert expected.items() <= actual.items()
    assert actual["mean_psc"] == 1.0 and actual["source"] == "explicit"
    json.dumps([actual, plan], allow_nan=False)


def test_selected_only_offset_precision(inputs):
    _image(inputs["estimate"], [.3333333333333334 * 2**52, 0., 0., np.finfo(float).max],
           slope=3, offset=-(2**52))
    _image(inputs["mask"], [2, 0, 0, 0], slope=.5)
    _image(inputs["baseline"], [125, 0, 0, 0])
    inputs["height"] = 1
    assert compute_psc_from_files(**inputs)["mean_psc"] == 1
    _image(inputs["mask"], [1, 0, 0, 1])
    with pytest.raises(ValueError):
        compute_psc_from_files(**inputs, invalid_voxels="omit")


def test_qc_and_strict_mask(inputs):
    _image(inputs["baseline"], [0, 100, np.inf, 1])
    strict = compute_psc_from_files(**inputs)
    assert strict["status"] == "invalid_voxels" and strict["mean_psc"] is None
    omitted = compute_psc_from_files(**inputs, invalid_voxels="omit")
    assert omitted["status"] == "partial" and omitted["mean_psc"] == -1.5
    _image(inputs["mask"], [0, 0, 0, 0])
    assert compute_psc_from_files(**inputs)["status"] == "no_support"
    _image(inputs["mask"], [1, .5, 0, 0])
    assert compute_psc_from_files(**inputs, plan_only=True)["status"] == "planned"
    with pytest.raises(ValueError, match="binary"):
        compute_psc_from_files(**inputs, invalid_voxels="omit")


def test_fixed_source_and_local_contrasts(tmp_path):
    args = _feat(tmp_path, fixed=True)
    with pytest.raises(ValueError, match="local_cope"):
        compute_psc_from_files(**args)
    a = compute_psc_from_files(**args, local_cope=1)
    b = compute_psc_from_files(**args, local_cope=2)
    np.testing.assert_array_max_ulp(
        [a["mean_psc"], b["mean_psc"]], [115 / 168, -115 / 112], maxulp=4,
    )
    assert a["cope"] == b["cope"] == 2 and a["local_cope"] == 1 and b["local_cope"] == 2
    assert a["contrast_id"] != b["contrast_id"]
    assert b["height"] == .75 and b["mean_run_height"] == 1.125
    assert b["local_contrast_name"] == "B vs A" and b["cope_association"] == "layout"
    for wrong in (dict(cope=1), dict(level="run"), dict(local_cope=3)):
        with pytest.raises(ValueError):
            compute_psc_from_files(**{**args, "local_cope": 1, **wrong})


@pytest.mark.parametrize("name", ["cope1 .feat", "cope-2.feat", "cope3.feat"])
def test_fixed_folder_does_not_hide_a_contradictory_source(tmp_path, name):
    args = _feat(tmp_path, fixed=True)
    parent = tmp_path if name == "cope3.feat" else args["feat_dir"].parent
    args["feat_dir"] = args["feat_dir"].rename(parent / name)
    with pytest.raises(ValueError, match="cope|COPE"):
        compute_psc_from_files(**args, local_cope=1)


@pytest.mark.parametrize("path", ["example.gfeat", "example.gfeat/inner/run.feat"])
def test_run_cannot_use_higher_level_folder(tmp_path, path):
    args = _feat(tmp_path)
    folder = tmp_path / path
    folder.parent.mkdir(parents=True, exist_ok=True)
    args["feat_dir"] = args["feat_dir"].rename(folder)
    with pytest.raises(ValueError, match="gfeat"):
        compute_psc_from_files(**args, plan_only=True)
    explicit = compute_psc_from_files(
        estimate=folder / "stats/cope2.nii.gz", baseline=folder / "mean_func.nii", mask=args["mask"],
        level="run", contrast_id="Example", scaling="height", height=.75, plan_only=True,
    )
    assert explicit["source"] == "explicit"


def test_run_matches_explicit_and_array(tmp_path):
    args = _feat(tmp_path)
    result = compute_psc_from_files(**args, contrast_id="test label")
    assert result["local_contrast_name"] == "B vs A" and result["local_cope"] == 2
    actual = compute_psc_from_files(
        estimate=result["estimate"], baseline=result["baseline"], mask=args["mask"],
        level="run", contrast_id="test label", scaling="height", height=.75,
    )
    expected = compute_percent_signal_change(
        [-1, -7, -5], [150, 450, 350], level="run", contrast_id="test label",
        scaling="height", height=.75,
    ).to_dict()
    assert expected.items() <= actual.items() and expected.items() <= result.items()
    with pytest.raises(ValueError, match="local_cope"):
        compute_psc_from_files(**args, local_cope=1)


@pytest.mark.parametrize("options", [
    {"cope": 1}, {"local_cope": 1}, {"feat_dir": "model.feat"},
    {"contrast_id": None}, {"estimate": None}, {"baseline": None},
    {"scaling": "signal"}, {"height": True}, {"mean_run_height": 1},
    {"plan_only": "true"}, {"invalid_voxels": "maybe"},
])
def test_reject_ambiguous_explicit_options(inputs, options):
    with pytest.raises(ValueError):
        compute_psc_from_files(**{**inputs, "plan_only": True, **options})


@pytest.mark.parametrize("options", [
    {"cope": True}, {"cope": "2"}, {"cope": 0}, {"local_cope": 2.0},
    {"height": 1}, {"mean_run_height": 1}, {"scaling": "height"},
    {"baseline": "alt.nii"}, {"estimate": "alt.nii"},
])
def test_reject_ambiguous_feat_options(tmp_path, options):
    with pytest.raises(ValueError):
        compute_psc_from_files(**{**_feat(tmp_path), **options})


@pytest.mark.parametrize("values,options", [
    ([1, 1, 1, 1], {"unit": "meter"}),
    ([1, 1, 1, 1], {"coded": False}),
    ([1, 1, 1, 1], {"affine": np.diag([1, 2, 1, 1])}),
    ([1, 1, 1], {}),
    ([1j] * 4, {}),
    (np.ones((4, 1, 1, 1)), {}),
])
def test_plan_requires_compatible_real_3d_grid(inputs, values, options):
    _image(inputs["baseline"], values, **options)
    with pytest.raises(ValueError):
        compute_psc_from_files(**inputs, plan_only=True)


@pytest.mark.parametrize("kind", ["directory", "symlink", "hardlink", "analyze", "wrong_suffix"])
def test_no_alias_or_companion_files(inputs, tmp_path, kind):
    other = tmp_path / "other.nii"
    if kind == "symlink":
        other.symlink_to(inputs["estimate"])
    elif kind == "hardlink":
        other.hardlink_to(inputs["estimate"])
    elif kind == "directory":
        other.mkdir()
    elif kind == "analyze":
        other = _image(tmp_path / "pair.hdr", [1, 1, 1, 1])
    else:
        other = inputs["mask"].rename(tmp_path / "mask")
    inputs["mask"] = other
    with pytest.raises(ValueError):
        compute_psc_from_files(**inputs)


@pytest.mark.parametrize("name", ["design.lev", "design.lcon", "stats/cope2.nii", "mean_func.hdr"])
def test_run_rejects_competing_inputs_and_higher_level_markers(tmp_path, name):
    args = _feat(tmp_path)
    (args["feat_dir"] / name).symlink_to(tmp_path / "absent")
    with pytest.raises(ValueError):
        compute_psc_from_files(**args)


@pytest.mark.parametrize("support,evidence", [
    ("/NumContrasts 1", "declared_count"), ("/Matrix\n-1 0", "matrix"),
])
def test_single_local_default_only_in_matching_layout(tmp_path, support, evidence):
    args = _feat(tmp_path, fixed=True)
    folder = args["feat_dir"]
    (folder / "design.con").write_text("/PPheights .5\n" + support)
    result = compute_psc_from_files(**args)
    assert result["mean_psc"] == 115 / 168 and result["design_evidence"] == evidence
    args["feat_dir"] = folder.rename(tmp_path / "renamed")
    with pytest.raises(ValueError, match="local_cope"):
        compute_psc_from_files(**args)
    assert compute_psc_from_files(**args, local_cope=1)["cope_association"] == "declared"


@pytest.mark.parametrize("text", [
    "", "/PPheights", "/PPheights 0", "/PPheights -1", "/PPheights 1e-500",
    "/PPheights 1e500", "/PPheights nan", "/PPheights １", "/PPheights 1_0",
    "/PPheights 1\n/PPheights 2", "/NumContrasts 2\n/PPheights 1",
    "/ContrastName2 other\n/PPheights 1", "/ContrastName1 A\n/ContrastName1 B\n/PPheights 1",
    "/PPheights 1\n/Matrix\n1\n2", "/PPheights 1\n/Matrix\n",
    "/PPheights 1\n/NumWaves 2\n/Matrix\n1", "/PPheights 1\n/Matrix\n1 unknown",
    "/PPheights 1 2\n/Matrix\n1 0\n2",
])
def test_design_requires_unambiguous_local_heights_and_shape(tmp_path, text):
    args = _feat(tmp_path, fixed=True)
    (args["feat_dir"] / "design.con").write_text(text)
    with pytest.raises(ValueError):
        compute_psc_from_files(**args, local_cope=1)


@pytest.mark.parametrize("text", [None, "1 2", "-1", "0", "1e-900", "inf", "bad"])
def test_fixed_requires_one_positive_mean_height(tmp_path, text):
    args = _feat(tmp_path, fixed=True)
    path = args["feat_dir"] / "design.lcon"
    if text is None:
        path.unlink()
    else:
        path.write_text(text)
    with pytest.raises(ValueError):
        compute_psc_from_files(**args, local_cope=1)


def test_explicit_signal_ignores_unused_siblings_and_rejects_repeated_path(inputs, tmp_path):
    inputs.update(scaling="signal", height=None)
    (tmp_path / "design.lcon").write_text("bad")
    (tmp_path / "signed effect.nii.gz").touch()
    assert compute_psc_from_files(**inputs)["mean_psc"] == 2 / 3
    inputs["baseline"] = inputs["estimate"]
    with pytest.raises(ValueError, match="distinct"):
        compute_psc_from_files(**inputs)


def test_plan_requires_actual_file_argument(inputs):
    inputs["estimate"] = str(inputs["estimate"]) + "/"
    with pytest.raises(ValueError):
        compute_psc_from_files(**inputs, plan_only=True)


def test_reject_empty_spatial_axis(inputs):
    _image(inputs["estimate"], np.empty((0, 1, 1)))
    _image(inputs["baseline"], np.empty((0, 1, 1)))
    _image(inputs["mask"], np.empty((0, 1, 1)))
    with pytest.raises(ValueError):
        compute_psc_from_files(**inputs, plan_only=True)


def test_matching_layout_cannot_be_established_by_symlink(tmp_path):
    args = _feat(tmp_path, fixed=True)
    folder = args["feat_dir"]
    dest = folder.rename(tmp_path / "renamed")
    folder.symlink_to(dest)
    with pytest.raises(ValueError):
        compute_psc_from_files(**args, local_cope=1)


def test_native_height_product_can_exceed_binary64(tmp_path):
    args = _feat(tmp_path, fixed=True)
    folder = args["feat_dir"]
    (folder / "design.lcon").write_text("1e200")
    (folder / "design.con").write_text("/PPheights 1e200")
    _image(folder / "stats/cope1.nii", [1e-200] * 3)
    _image(folder / "mean_func.nii", [1e200] * 3)
    assert compute_psc_from_files(**args, local_cope=1)["mean_psc"] == pytest.approx(100)


def test_mask_and_baseline_must_also_align_with_each_other(inputs):
    affine = np.eye(4)
    affine[0, 3] = 9e-6
    _image(inputs["mask"], [1, 1, 1, 1], affine=affine)
    affine[0, 3] = -9e-6
    _image(inputs["baseline"], [100, 100, 100, 100], affine=affine)
    with pytest.raises(ValueError, match="Affine"):
        compute_psc_from_files(**inputs, plan_only=True)


def test_reject_dangling_implicit_image(tmp_path):
    args = _feat(tmp_path)
    image = args["feat_dir"] / "mean_func.nii"
    image.unlink()
    image.symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="mean_func"):
        compute_psc_from_files(**args)


def test_height_alone_does_not_establish_single_contrast(tmp_path):
    args = _feat(tmp_path, fixed=True)
    (args["feat_dir"] / "design.con").write_text("/PPheights .5")
    with pytest.raises(ValueError, match="local_cope"):
        compute_psc_from_files(**args)
    result = compute_psc_from_files(**args, local_cope=1)
    assert result["design_evidence"] == "heights_only"
    assert result["mean_psc"] == 115 / 168


@pytest.mark.parametrize("extra", [
    "/NumPoints 2", "/NumContrast 1", "/Unknown 2", "/RequiredEffect 1 2\n/RequiredEffect 1 2",
])
def test_reject_other_vest_formats_and_conflicting_headers(tmp_path, extra):
    args = _feat(tmp_path)
    (args["feat_dir"] / "design.con").write_text(
        f"/NumWaves 2\n{extra}\n/PPheights 1 1\n/Matrix\n0 1\n1 0"
    )
    with pytest.raises(ValueError, match="design.con"):
        compute_psc_from_files(**args)


def test_selected_local_row_requires_nonzero_weight(tmp_path):
    args = _feat(tmp_path)
    design = args["feat_dir"] / "design.con"
    design.write_text("/PPheights -1 1\n/RequiredEffect 1 2\n/Matrix\n0 0\n-1 2")
    assert compute_psc_from_files(**args)["height"] == 1
    design.write_text("/PPheights 1 1\n/Matrix\n-1 2\n0 -0")
    with pytest.raises(ValueError, match="design.con"):
        compute_psc_from_files(**args)


@pytest.mark.parametrize("version", [nib.Nifti1Image, nib.Nifti2Image])
@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
@pytest.mark.parametrize("field,value", [
    ("vox_offset", 0), ("scl_slope", np.inf), ("magic", None),
])
def test_plan_rejects_bad_disk_header(inputs, tmp_path, version, suffix, field, value):
    path = inputs["estimate"] = tmp_path / ("effect" + suffix)
    effect = version(np.ones((4, 1, 1)), np.eye(4))
    effect.header.set_xyzt_units("mm")
    nib.save(effect, path)
    opener = gzip.open if suffix.endswith(".gz") else open
    with opener(path, "rb") as source:
        header = version.header_class.from_fileobj(source, check=False)
        data = source.read()
    header[field] = header.pair_magic if field == "magic" else value
    with opener(path, "wb") as target:
        target.write(header.binaryblock + b"\0" * 4 + data)
    with pytest.raises(ValueError):
        compute_psc_from_files(**inputs, plan_only=True)


def test_fresh_json_output_requires_usable_estimate(inputs, tmp_path):
    path = tmp_path / "new results/answer.json"
    plan = compute_psc_from_files(**inputs, output_path=path, plan_only=True)
    assert plan["output"] == str(path) and not path.parent.exists()
    assert "output_creation" in plan["deferred_checks"]
    _image(inputs["baseline"], [200, 100, 0, 0])
    qc = compute_psc_from_files(**inputs, output_path=path)
    assert qc["status"] == "invalid_voxels" and not path.parent.exists()
    good = compute_psc_from_files(**inputs, output_path=path, invalid_voxels="omit")
    assert json.loads(path.read_text()) == good and good["status"] == "partial"
    with pytest.raises(ValueError):
        compute_psc_from_files(**inputs, output_path=path, plan_only=True)


def test_output_cannot_redirect_or_occupy_input_locations(tmp_path):
    args = _feat(tmp_path)
    folder = args["feat_dir"]
    alias = tmp_path / "alias"
    alias.symlink_to(folder)
    dangling = tmp_path / "new.json"
    dangling.symlink_to(tmp_path / "absent")
    for path in (
        alias / "new.json", folder / "new.json", dangling, tmp_path / "old.txt",
        tmp_path / "unused/../new.json", args["mask"] / "new.json", tmp_path / "roi.nii.gz/new.json",
    ):
        with pytest.raises(ValueError):
            compute_psc_from_files(**args, output_path=path, plan_only=True)
    assert not (tmp_path / "absent").exists()
    assert not (folder / "new.json").exists()


def test_output_keeps_dangling_alternate_image_unoccupied(inputs, tmp_path):
    path = tmp_path / "answer.json"
    (tmp_path / "mean.nii").symlink_to(path)
    with pytest.raises(ValueError, match="separate"):
        compute_psc_from_files(**inputs, output_path=path)
    assert not path.exists()


def test_concurrent_output_is_never_replaced(inputs, tmp_path, monkeypatch):
    path = tmp_path / "answer.json"
    before = set(tmp_path.iterdir())
    link = os.link

    def publish_first(source, target):
        path.write_text("other")
        link(source, target)

    monkeypatch.setattr(os, "link", publish_first)
    with pytest.raises(FileExistsError):
        compute_psc_from_files(**inputs, output_path=path)
    assert path.read_text() == "other" and set(tmp_path.iterdir()) == before | {path}
