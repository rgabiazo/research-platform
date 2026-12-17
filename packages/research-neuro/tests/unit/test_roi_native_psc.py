"""Synthetic managed PSC measurements and failure boundaries."""

from copy import deepcopy
import csv
import json

import pytest

np = pytest.importorskip("numpy")
nib = pytest.importorskip("nibabel")

from research_platform.neuro import roi_execution as runner
from research_platform.neuro.psc_files import compute_psc_from_files
from research_platform.neuro.roi import validate_extraction_set_document
from research_platform.neuro.roi_doctor import doctor_extraction_set


def _image(path, values):
    data = np.array(values, dtype=float).reshape(3, 1, 1)
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)


@pytest.fixture
def study(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    context = runner.RoiExecutionContext(tmp_path, project, tmp_path / "out")
    _image(project / "full.nii", [1, 1, 1])
    _image(project / "ends.nii", [1, 0, 1])
    targets = []
    for run, effect, baseline, height in (
        ("01", [2, -1, 6], [200, 100, 300], 1.5),
        ("02", [-1, 8, -1], [100, 800, 400], .75),
    ):
        _image(project / f"effect{run}.nii.gz", effect)
        _image(project / f"base{run}.nii.gz", baseline)
        targets.append(dict(
            name="Run" + run, backend="native_psc", contrast_id="A > B (signed)", level="run",
            run=run, scaling="height", height=height,
            inputs={"estimate": {"root_ref": "project_root", "pattern": "effect{run}.nii.gz"},
                    "baseline": "base{run}.nii.gz"},
            roi_masks=[{"label": "full", "path": "full.nii"}, {"label": "ends", "pattern": "{roi_label}.nii"}],
        ))
    folder = project / "model.gfeat/cope2.feat"
    (folder / "stats").mkdir(parents=True)
    _image(folder / "stats/cope1.nii", [1, 7, 5])
    _image(folder / "mean_func.nii", [150, 450, 350])
    (folder / "design.con").write_text("/ContrastName1 Local group\n/PPheights .5 .75")
    (folder / "design.lcon").write_text("1.125")
    targets.append(dict(
        name="Combined", backend="native_psc", contrast_id="A > B (signed)", level="fixed_effects",
        inputs={"feat_dir": "model.gfeat/cope2.feat"}, cope=2, local_cope=1,
        roi_masks=deepcopy(targets[0]["roi_masks"]),
    ))
    return context, {"extraction_set": dict(
        name="native", subject="sub-01", session="ses-02", task="memory", model="fit", space="T1w",
        outputs={"root_ref": "artifacts_root", "path": "tables"}, targets=targets,
    )}


def _read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def test_managed_known_answers_and_qc(study):
    context, doc = study
    assert not validate_extraction_set_document(doc)
    plan = runner.plan_roi_extraction(doc, context=context)
    assert len(plan.actions) == 6
    assert all(a.metadata["psc"]["deferred_checks"] for a in plan.actions)
    check = doctor_extraction_set(doc, context=context, command_finder=lambda _: pytest.fail("external call"))
    assert check["ready_for_execution"] and not context.artifacts_root.exists()
    result = runner.run_roi_extraction(doc, context=context)
    assert result.executed and len(result.tables) == 6
    assert "deferred_checks" not in json.dumps(result.to_dict(), allow_nan=False)
    values = [a.result["mean_psc"] for a in result.actions]
    np.testing.assert_array_max_ulp(values, [1, 9 / 4, -1 / 16, -15 / 32, 115 / 168, 33 / 56], maxulp=4)
    for i, run in enumerate(("01", "02", "")):
        table, qc = map(_read, result.tables[2*i:2*i+2])
        assert len(table) == len(qc) == 2
        for row, details in zip(table, qc):
            assert row["backend"] == "native_psc" and row["contrast_id"] == "A > B (signed)"
            assert row["run_id"] == run and row["subject_id"] == "01" and row["session_id"] == "02"
            assert row["units"] == "percent" and row["mean_psc"] == details["mean_psc"]
            assert "estimate" not in row and "affine" not in row
            assert details["baseline"] and details["affine"] and details["included_in_values"] == "true"
    direct = compute_psc_from_files(
        mask=context.project_root / "full.nii", level="fixed_effects",
        feat_dir=context.project_root / "model.gfeat/cope2.feat", cope=2, local_cope=1,
    )
    assert float(table[0]["mean_psc"]) == direct["mean_psc"]
    assert table[0]["local_cope"] == "1" and table[0]["mean_run_height"] == "1.125"


@pytest.mark.parametrize("bad", [
    {"subjects": ["01"]}, {"subject_id": "02"}, {"scaling": "signal"},
    {"level": "wrong"}, {"height": True}, {"height": 0}, {"mean_run_height": 1},
    {"cope": 1}, {"invalid_voxels": "skip"}, {"metrics": ["mean"]}, {"roi_masks": []},
    {"inputs": {"estimate": "one.nii"}}, {"inputs": {"feat_dir": "run.feat"}},
    {"backend": "generic_nifti"}, {"backend": "fsl_featquery"},
])
def test_reject_unmatched_declarations(study, bad):
    _, doc = study
    doc["extraction_set"]["targets"][0].update(bad)
    assert validate_extraction_set_document(doc)


def test_omit_counts_zero_and_fail_without_writes(study):
    context, doc = study
    _image(context.project_root / "base01.nii.gz", [200, 100, 0])
    check = runner.preflight_roi_extraction(doc, context=context)
    assert not check.ready_for_execution and "invalid_voxels" in str(check.checks)
    assert not context.artifacts_root.exists()
    doc["extraction_set"]["targets"][0]["invalid_voxels"] = "omit"
    result = runner.run_roi_extraction(doc, context=context)
    row = _read(result.tables[0])[0]
    assert row["status"] == "partial" and float(row["mean_psc"]) == 0
    assert row["invalid_voxel_count"] == "1" and row["nonpositive_baseline_count"] == "1"
    assert row["mask_voxel_count"] == "3" and row["valid_voxel_count"] == "2"
    prior = {path: path.read_bytes() for path in result.tables}
    doc["extraction_set"]["runtime"] = {"existing_output": "replace"}
    _image(context.project_root / "ends.nii", [0, 0, 0])
    with pytest.raises(runner.RoiRuntimeOutputError, match="no_support"):
        runner.run_roi_extraction(doc, context=context)
    assert prior == {path: path.read_bytes() for path in result.tables}


@pytest.mark.parametrize("issue", ["duplicate_mask", "duplicate_estimate", "duplicate_name", "table", "cleanup", "publication"])
def test_conflicts_fail_before_output(study, issue):
    context, doc = study
    spec = doc["extraction_set"]
    first, second, _ = spec["targets"]
    if issue == "duplicate_mask":
        first["roi_masks"][1] = {"label": "else", "path": "./full.nii"}
    elif issue == "duplicate_estimate":
        second["inputs"]["estimate"] = "effect01.nii.gz"
    elif issue == "duplicate_name":
        second["name"] = first["name"]
    elif issue == "table":
        second["desc"] = first["name"]
    elif issue == "cleanup":
        spec["runtime"] = {"cleanup": {"after_extraction": "extraction_runtime"}}
    else:
        spec["publication"] = {"enabled": True}
    assert not runner.preflight_roi_extraction(doc, context=context).ready_for_execution
    assert not context.artifacts_root.exists()


def test_protect_renamed_feat_and_alternate_images(study):
    context, doc = study
    renamed = context.project_root / "renamed"
    (context.project_root / "model.gfeat/cope2.feat").rename(renamed)
    spec = doc["extraction_set"]
    spec["targets"][2]["inputs"] = {"feat_dir": "renamed"}
    for root in ("renamed", "base01.nii", "ends.nii.gz"):
        spec["outputs"] = {"root_ref": "project_root", "path": root}
        assert not runner.preflight_roi_extraction(doc, context=context).ready_for_execution


def test_doctor_records_all_measurement_sources(study):
    context, doc = study
    report = doctor_extraction_set(doc, context=context)
    checked = str(report["checked_inputs"])
    for name in ("base01.nii.gz", "mean_func.nii", "design.con", "design.lcon"):
        assert name in checked


def test_managed_raw_pair_read_once_per_target(study, monkeypatch):
    from research_platform.neuro import psc_files

    context, doc = study
    counts = []
    read = psc_files._raw_image

    def counted(image, *, label):
        counts.append(label)
        return read(image, label=label)

    monkeypatch.setattr(psc_files, "_raw_image", counted)
    runner.run_roi_extraction(doc, context=context)
    assert counts == ["estimate", "baseline"] * 3


def test_shared_backend_and_fixed_effects_identity(study):
    context, doc = study
    spec = doc["extraction_set"]
    spec["backend"] = "native_psc"
    for target in spec["targets"]:
        del target["backend"]
    assert runner.preflight_roi_extraction(doc, context=context).ready_for_execution
    spec["targets"][2]["run_id"] = "01"
    assert "run" in " ".join(validate_extraction_set_document(doc))


def test_multiple_backends_must_use_separate_tables(study):
    context, doc = study
    spec = doc["extraction_set"]
    spec["roi_set"] = "masks"
    spec["targets"].append(dict(
        name="Generic", desc="Run01", backend="generic_nifti", inputs="effect01.nii.gz",
        roi_masks=[{"label": "full", "path": "full.nii"}],
    ))
    roi = {"roi_set": {"name": "masks", "rois": [{"label": "full", "family": "manual_mask", "mask": "full.nii"}]}}
    with pytest.raises(runner.RoiRuntimeOutputError, match="same summary"):
        runner.plan_roi_extraction(doc, context=context, roi_set_document=roi)
    spec["targets"][-1]["desc"] = "Other"
    assert runner.preflight_roi_extraction(doc, context=context, roi_set_document=roi).ready_for_execution


def test_staged_change_blocks_replacement_for_all_targets(study, monkeypatch):
    context, doc = study
    doc["extraction_set"]["runtime"] = {"existing_output": "replace"}
    result = runner.run_roi_extraction(doc, context=context)
    prior = {path: path.read_bytes() for path in result.tables}
    write = runner._write_extraction_summary_tables

    def damaged(*args, **kwargs):
        values, qc = write(*args, **kwargs)
        qc.write_bytes(qc.read_bytes().replace(b"native_psc", b"other"))
        return values, qc

    monkeypatch.setattr(runner, "_write_extraction_summary_tables", damaged)
    with pytest.raises(runner.RoiRuntimeOutputError):
        runner.run_roi_extraction(doc, context=context)
    assert prior == {path: path.read_bytes() for path in result.tables}
    assert not list(context.artifacts_root.rglob(".roi-runtime-*"))


@pytest.mark.parametrize("backend", ["generic_nifti", "fsl_featquery"])
@pytest.mark.parametrize("key,value", [
    ("implementation", "native_psc"), ("estimate", "map.nii"), ("baseline", "signal.nii"),
    ("scaling", "signal"), ("height", 1), ("mean_run_height", 1), ("invalid_voxels", "omit"),
])
def test_native_settings_cannot_be_ignored_by_another_method(backend, key, value):
    target = dict(name="Other", backend=backend, inputs={"path": "image.nii"})
    doc = {"extraction_set": {"name": "set", "roi_set": "existing", "targets": [target]}}
    assert not validate_extraction_set_document(doc)
    for scope in (doc["extraction_set"], target, target["inputs"]):
        scope[key] = value
        assert validate_extraction_set_document(doc)
        del scope[key]


@pytest.mark.parametrize("key,value", [
    ("subject", "sub-sub-0007"), ("subject", "sub-"), ("subject", "sub-01_02"),
    ("session", "ses-ses-A"), ("session", "ses-"), ("session", "sub-01"),
    ("run", "run-run-01"), ("run", "run-"),
])
def test_identity_rejects_repeated_or_empty_prefixes(study, key, value):
    _, doc = study
    spec = doc["extraction_set"]
    scope = spec["targets"][0] if key == "run" else spec
    scope[key] = value
    assert key in " ".join(validate_extraction_set_document(doc))


def test_bare_and_prefixed_labels_agree_across_paths_and_rows(study):
    context, doc = study
    spec = doc["extraction_set"]
    spec.update(subject="sub-0007", session="A")
    first, second, _ = spec["targets"]
    first["run"] = "run-01"
    second["run"] = "1"
    second["inputs"] = {"estimate": "effect02.nii.gz", "baseline": "base02.nii.gz"}
    plan = runner.plan_roi_extraction(doc, context=context)
    assert plan.actions[0].value_map_path.name == "effect01.nii.gz"
    assert plan.actions[0].metadata["run_id"] == "01"
    result = runner.run_roi_extraction(doc, context=context)
    for i, path in enumerate(result.tables[:4]):
        row = _read(path)[0]
        assert (row["subject_id"], row["session_id"], row["run_id"]) == ("0007", "A", "01" if i < 2 else "1")
    second["run"] = "01"
    with pytest.raises(ValueError, match="Duplicate"):
        runner.plan_roi_extraction(doc, context=context)


@pytest.mark.parametrize("path", ["tables/{}", "tables/{run}", "tables/{"])
def test_output_placeholders_are_not_accepted(study, path):
    context, doc = study
    doc["extraction_set"]["outputs"]["path"] = path
    assert "outputs.path" in " ".join(validate_extraction_set_document(doc))
    assert not doctor_extraction_set(doc, context=context)["ready_for_execution"]
    assert not runner.preflight_roi_extraction(doc, context=context).ready_for_execution


@pytest.mark.parametrize("backend", ["generic_nifti", "fsl_featquery"])
def test_conflicting_unused_shared_backend(study, backend):
    _, doc = study
    doc["extraction_set"]["backend"] = backend
    assert "backend" in " ".join(validate_extraction_set_document(doc))
    doc["extraction_set"]["backend"] = "unknown"
    assert "native_psc" in " ".join(validate_extraction_set_document(doc))


@pytest.mark.parametrize("role,name,target", [
    ("estimate", "effect01.nii.gz", "Run01"), ("baseline", "base01.nii.gz", "Run01"),
    ("mask", "ends.nii", "Run01"), ("feat_dir", "model.gfeat/cope2.feat", "Combined"),
    ("design_con", "model.gfeat/cope2.feat/design.con", "Combined"),
])
def test_doctor_marks_inventory_incomplete_when_planning_stops(study, role, name, target):
    context, doc = study
    path = context.project_root / name
    path.rename(context.project_root / "moved")
    report = doctor_extraction_set(doc, context=context)
    assert not report["ready_for_execution"] and not report["input_inventory_complete"]
    assert "incomplete" in " ".join(report["warnings"]).lower()
    assert target in " ".join(report["errors"]) and str(path) in " ".join(report["errors"])
    if role != "design_con":
        assert any(row["kind"] == role and row["path"] == str(path) for row in report["missing_inputs"])
    assert not context.artifacts_root.exists()


@pytest.mark.parametrize("overlap", ["stem", "alias", "alias_parent", "alias_child"])
def test_output_cannot_occupy_alternate_image_location(study, overlap):
    context, doc = study
    table = runner.plan_roi_extraction(doc, context=context).tables[0]
    if overlap == "stem":
        effect = table.with_name(table.name + ".nii")
        effect.parent.mkdir(parents=True)
        _image(effect, [2, -1, 6])
        doc["extraction_set"]["targets"][0]["inputs"]["estimate"] = {
            "root_ref": "artifacts_root", "path": str(effect.relative_to(context.artifacts_root)),
        }
    else:
        alias = {"alias": table, "alias_parent": table.parent, "alias_child": table / "nested"}[overlap]
        (context.project_root / "base01.nii").symlink_to(alias)
    with pytest.raises(runner.RoiRuntimeOutputError):
        runner.plan_roi_extraction(doc, context=context)
    assert not table.exists()
