"""Managed Featquery PSC checks with synthetic images and a recorded command."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

np = pytest.importorskip("numpy")
nib = pytest.importorskip("nibabel")

from research_platform.bids.roi import build_roi_sidecar_path
from research_platform.neuro import roi_execution as roi
from research_platform.neuro.fsl import featquery


def image(path, values, *, unit="mm", coded=True):
    data = np.asarray(values, dtype=float).reshape((-1, 1, 1))
    obj = nib.Nifti1Image(data, np.eye(4))
    obj.header.set_xyzt_units(unit)
    if not coded:
        obj.set_sform(None, code=0)
        obj.set_qform(None, code=0)
    path.parent.mkdir(exist_ok=True, parents=True)
    nib.save(obj, path)


@pytest.fixture
def case(tmp_path, monkeypatch):
    folder = tmp_path / "run.feat"
    mask = tmp_path / "source.nii.gz"
    estimate = folder / "stats/cope1.nii.gz"
    baseline = folder / "mean_func.nii"
    design = folder / "design.con"
    image(mask, [1, 1, 1, 0])
    image(estimate, [2, -1, 6, np.nan])
    image(baseline, [200, 100, 300, 0])
    design.write_text("/ContrastName1 Réponse\n/NumContrasts 1\n/PPheights\t+1.5e0\n/Matrix\n1\n")
    target = {
        "name": "Values", "backend": "fsl_featquery", "metrics": ["percent_signal_change"],
        "inputs": {"feat_dir": folder.name}, "contrasts": [{"id": "Example", "cope": 1}],
        "roi_masks": [{"label": "Seed", "pattern": mask.name}], "featquery_output_name": "query",
    }
    doc = {"extraction_set": {"name": "example", "subject": "001", "task": "memory", "targets": [target]}}
    context = roi.RoiExecutionContext(tmp_path, tmp_path, tmp_path / "results")
    case = SimpleNamespace(
        folder=folder, baseline=baseline, design=design, estimate=estimate, mask=mask,
        doc=doc, target=target, context=context, report="Mean PSC: 1\nVoxels: 3",
        returned=lambda path: image(path, [1, 1, 1, 0]),
    )

    def invoke(argv, **kwargs):
        output = Path(argv[2]) / argv[5]
        output.mkdir()
        (output / "report.txt").write_text(case.report)
        case.returned(output / "mask.nii")
        return SimpleNamespace(args=argv, returncode=0)

    case.runner = Mock(side_effect=invoke)
    monkeypatch.setattr(featquery.subprocess, "run", case.runner)
    monkeypatch.setattr(roi.shutil, "which", lambda *_a, **_k: "/mock/featquery")
    return case


def execute(case):
    plan = roi.run_roi_extraction(case.doc, context=case.context)
    rows = []
    for path in plan.tables:
        with path.open() as stream:
            rows.append(list(csv.DictReader(stream, delimiter="\t")))
    return rows[0], rows[1][0]


def refused(case):
    assert not roi.preflight_roi_extraction(case.doc, context=case.context).ready_for_execution
    with pytest.raises(roi.RoiRuntimeOutputError):
        execute(case)
    case.runner.assert_not_called()


def add_mask(case, values):
    path = case.mask.with_name("second.nii.gz")
    image(path, values)
    case.target.pop("featquery_output_name")
    case.target["roi_masks"].append({"label": "Second", "pattern": path.name})


def test_adjacent_masks_share_operand_reads_only_within_preflight(case, monkeypatch):
    add_mask(case, [0, 1, 1, 0])
    reads = []
    read = nib.arrayproxy.ArrayProxy._get_unscaled

    def track(proxy, *args, **kwargs):
        reads.append(Path(proxy.file_like))
        return read(proxy, *args, **kwargs)

    monkeypatch.setattr(nib.arrayproxy.ArrayProxy, "_get_unscaled", track)
    result = roi.preflight_roi_extraction(case.doc, context=case.context)
    assert result.ready_for_execution, result.errors
    assert reads.count(case.estimate) == reads.count(case.baseline) == 1
    image(case.baseline, [0, 100, 300, 0])
    result = roi.preflight_roi_extraction(case.doc, context=case.context)
    assert not result.ready_for_execution and "positive" in result.errors[0]
    assert reads.count(case.estimate) == reads.count(case.baseline) == 2


@pytest.mark.parametrize("bad_cope", [True, False])
def test_adjacent_mask_checks_newly_selected_voxels(case, bad_cope):
    add_mask(case, [0, 0, 0, 1])
    if not bad_cope:
        image(case.estimate, [2, -1, 6, 1])
    result = roi.preflight_roi_extraction(case.doc, context=case.context)
    assert len(result.errors) == 1
    assert ("finite COPE" if bad_cope else "positive mean_func") in result.errors[0]


def test_cope_change_invalidates_shared_inputs(case):
    add_mask(case, [0, 1, 1, 0])
    case.target["contrasts"].append({"id": "Other", "cope": 2})
    case.design.write_text("/PPheights 1 1\n/Matrix\n1 0\n0 1\n")
    image(case.estimate.with_name("cope2.nii.gz"), [np.nan, 1, 1, 1])
    result = roi.preflight_roi_extraction(case.doc, context=case.context)
    assert len(result.errors) == 1
    assert "finite COPE" in result.errors[0]


def test_shared_operands_apply_scaling_and_precision_checks_after_selection(case):
    add_mask(case, [0, 0, 0, 1])
    # Negative codes in the first mask decode to positive baseline values.
    codes = np.array([-1, -2, -3, 2**53 + 1], dtype=np.int64).reshape(4, 1, 1)
    signal = nib.Nifti1Image(codes, np.eye(4), dtype=codes.dtype)
    signal.header.set_xyzt_units("mm")
    signal.header.set_slope_inter(-2, 0)
    nib.save(signal, case.baseline)
    image(case.estimate, [2, -1, 6, 1])
    result = roi.preflight_roi_extraction(case.doc, context=case.context)
    assert len(result.errors) == 1
    assert "exact binary64 range" in result.errors[0]


def test_run_preserves_report_and_records_input_evidence(case):
    # The three simulated per-voxel percentages 1.5, -1.5, 3 average to 1.
    values, qc = execute(case)
    assert values[0]["mean_psc"] == "1.0"
    assert values[0]["roi_voxel_count"] == qc["reported_voxel_count"] == "3"
    assert qc["roi_voxel_count_source"] == "returned_mask"
    assert qc["psc_height"] == "1.5" and qc["design_evidence"] == "matrix"
    assert qc["psc_baseline"] == "mean_func.nii" and qc["value_image"] == "stats/cope1.nii.gz"
    assert "psc_baseline" not in values[0]
    assert "-p" in case.runner.call_args.args[0]


def test_psc_publication_has_portable_operands_and_reports_request_without_assuming_model(case):
    case.doc["extraction_set"].update(
        model="Example", publication={"enabled": True, "root": {"root_ref": "artifacts_root", "path": "public"}},
    )
    case.estimate.rename(case.folder / "cope1.nii.gz")
    case.target["inputs"]["value_image"] = "cope1"
    case.report = "Mean PSC: 1.0000345\nVoxels: 3"
    values, _ = execute(case)
    assert values[0]["mean_psc"] == "1.0000345"
    root = case.context.artifacts_root / "public"
    table = next(root.rglob("*QC_roistats.tsv"))
    assert str(case.folder.parent) not in table.read_text()
    with table.open() as stream:
        qc = next(csv.DictReader(stream, delimiter="\t"))
    assert qc["value_image"] == "cope1.nii.gz" and qc["include_percent_signal_change"] == "True"
    assert "featquery_command" not in qc and "report_path" not in qc
    columns = json.loads(table.with_suffix(".json").read_text())["Columns"]
    assert "fixed-effects" not in columns["model"]["Description"]
    assert "design.con" in columns["psc_height"]["Description"]


@pytest.mark.parametrize("report, issue", [
    ("Mean PSC: 2\nVoxels: 4", "count"),
    ("1 stats/cope1 3 -4 -4 -3 -3 -2 -2 1 2 0 0", "sign"),
    ("1 stats/cope1 3 1 1 2 2 3 3 1 99 99 99", "coordinate"),
])
def test_bad_report_fail_policy_keeps_previous_result(case, report, issue):
    image(case.estimate, [2, 4, 6, -7])
    execute(case)
    original = case.folder / "query/report.txt"
    before = original.read_bytes()
    case.doc["extraction_set"]["runtime"] = {"existing_output": "replace"}
    case.target["missing"] = {"report_values": "fail"}
    case.report = report
    with pytest.raises(ValueError, match=issue):
        execute(case)
    assert original.read_bytes() == before
    case.target["missing"]["report_values"] = "warn"
    values, qc = execute(case)
    assert not values and qc["usable"] == "False"
    assert not qc["mean_psc"] and issue in qc["warnings"]
    assert original.read_text() == case.report


@pytest.mark.parametrize("cope, report, usable", [
    ([0, 1, 2], "Mean PSC: -1\nVoxels: 2", False),
    ([-2, 0, -1], "Mean PSC: -1\nMedian PSC: 1\nVoxels: 3", False),
    ([2, 4, 6], "1 stats/cope1 3 -1 0 2 2 3 3 1 1 0 0", False),
    ([-2, -1, -6], "1 stats/cope1 3 -3 -3 -2 -2 0 1 1 2 0 0", False),
    ([-2, -1, -6], "1 stats/cope1 3 -3 -3 -2 -1.5 -1.5 -1.5 .87 0 0 0", True),
    ([2, 1, 6], "1 stats/cope1 3 1.5 1.5 2 1.5 3 3 .87 2 0 0 -1 8 -2", True),
    ([1, -2, 3], "Mean PSC: -1\nVoxels: 3", True),
    ([0, 0, 1], "1 stats/cope1 3 0 0 0 0 0 0 0 3 0 0", True),
    ([1, -2, 3], "1 stats/cope1 3 -1 0 0 0 0 1 1 0 1 0", False),
    ([1, -2, 3], "1 stats/cope1 3 -1 0 0 0 0 1 1 0 0 1", False),
    ([0, 0, 0], "1 stats/cope1 0 0 0 0 0 0 0 0 4 0 0", False),
])
def test_psc_sign_and_maximum_grid_location(case, cope, report, usable):
    image(case.estimate, [*cope, 0])
    case.report = report
    values, qc = execute(case)
    assert bool(values) == usable
    assert qc["usable"] == str(usable)


@pytest.mark.parametrize("fault", [
    "missing", "bad_unit", "uncoded", "same_file", "signal", "cope", "design.lev",
    "design.lcon", "reg/standard", "reg/highres", "competing", "mask_as_baseline", "ambiguous_layout",
])
def test_input_ineligibility_precedes_invocation(case, fault):
    if fault == "missing":
        case.baseline.unlink()
    elif fault == "mask_as_baseline":
        image(case.baseline, [1, 1, 1, 0])
        case.target["roi_masks"][0]["pattern"] = "run.feat/mean_func.nii"
    elif fault == "ambiguous_layout":
        folder = case.folder.parent / "session.gfeat/custom.feat"
        folder.parent.mkdir()
        case.folder.rename(folder)
        case.target["inputs"]["feat_dir"] = "session.gfeat/custom.feat"
    elif fault == "same_file":
        case.mask.unlink()
        case.mask.hardlink_to(case.estimate)
    elif fault == "bad_unit":
        image(case.baseline, [1]*4, unit="meter")
    elif fault == "uncoded":
        image(case.baseline, [1]*4, coded=False)
    elif fault == "signal":
        image(case.baseline, [1, 0, 3, 4])
    elif fault == "cope":
        image(case.estimate, [np.inf, 1, 1, 0])
    elif fault.startswith("reg/"):
        image(case.folder / (fault + ".nii.gz"), [1]*4)
    elif fault == "competing":
        (case.folder / "mean_func.hdr").touch()
    else:
        (case.folder / fault).write_text("1")
    refused(case)


@pytest.mark.parametrize("text", [
    "/PPheights 0", "/PPheights 0012", "/PPheights ١", "/PPheights\u00a01", "/PPheights\v1",
    "/NumContrasts 1\r/PPheights 1", "/PPheights 1e308", "/NumContrasts 2\n/PPheights 1",
    "/ContrastName1 PPheights\n/PPheights 1", "/PPheights 1\n/PPheights 2",
])
def test_external_design_syntax_and_scale(case, text):
    case.design.write_bytes(text.encode())
    refused(case)


@pytest.mark.parametrize("path", ["example.gfeat", "example.gfeat/inner/run.feat"])
def test_run_rejects_higher_level_layout(case, path):
    folder = case.folder.parent / path
    folder.parent.mkdir(parents=True, exist_ok=True)
    case.folder.rename(folder)
    case.target["inputs"]["feat_dir"] = path
    refused(case)


def higher_level(case):
    folder = case.folder.parent / "example.gfeat/cope2.feat"
    folder.parent.mkdir()
    case.folder.rename(folder)
    case.target["inputs"].update(feat_dir="example.gfeat/cope2.feat", value_image="stats/cope1")
    case.target["contrasts"][0]["cope"] = 2
    return folder


@pytest.mark.parametrize("marker", ["absent", "regular", "directory", "link", "dangling"])
@pytest.mark.parametrize("reference", ["standard", "highres"])
def test_registration_branch_depends_on_design_lev(case, marker, reference):
    folder = higher_level(case)
    (folder / "design.lcon").write_text("1")
    lev = folder / "design.lev"
    if marker == "directory":
        lev.mkdir()
    elif marker == "regular":
        lev.write_text("1")
    elif marker != "absent":
        lev.symlink_to(folder / ("design.con" if marker == "link" else "absent"))
    if marker in ("regular", "absent"):
        image(folder / "reg" / f"{reference}.nii.gz", [1] * 4)
    if marker == "regular":
        assert execute(case)[0]
    else:
        refused(case)


@pytest.mark.parametrize("lower", [None, "0", "1 2", "0012", "1e308", "1e-300", "2.5e-1"])
def test_higher_level_selects_local_row_and_lower_scale(case, lower):
    folder = higher_level(case)
    height = "1e-100" if lower == "1e-300" else "6"
    (folder / "design.con").write_text(f"/PPheights {height} 7\n/Matrix\n1 0\n0 1\n")
    if lower is not None:
        (folder / "design.lcon").write_text(lower)
    if lower != "2.5e-1":
        refused(case)
        return
    _, qc = execute(case)
    assert (qc["cope"], qc["local_cope"]) == ("2", "1")
    assert (qc["psc_height"], qc["psc_mean_run_height"]) == ("6.0", "0.25")
    assert qc["level"] == "higher_level"


@pytest.mark.parametrize("fault", [
    "missing", "support", "fraction", "unit", "uncoded", "hardlink", "changed", "competing", "symlink",
])
def test_invalid_returned_mask_prevents_promotion(case, fault, monkeypatch):
    if fault == "missing":
        case.returned = lambda path: None
    elif fault == "support":
        case.returned = lambda path: image(path, [0, 1, 1, 1])
    elif fault == "fraction":
        case.returned = lambda path: image(path, [1, 1, .5, 0])
    elif fault == "unit":
        case.returned = lambda path: image(path, [1, 1, 1, 0], unit="meter")
    elif fault == "uncoded":
        case.returned = lambda path: image(path, [1, 1, 1, 0], coded=False)
    elif fault == "hardlink":
        case.returned = lambda path: path.hardlink_to(case.mask)
    elif fault == "symlink":
        case.returned = lambda path: path.symlink_to(case.mask)
    else:
        original = roi._validate_staged_featquery_outputs

        def change(actions, transaction):
            folder = transaction.candidate_path(case.folder / "query")
            if fault == "competing":
                (folder / "mask.img").touch()
            else:
                image(folder / "mask.nii", [0, 1, 1, 1])
            original(actions, transaction)

        monkeypatch.setattr(roi, "_validate_staged_featquery_outputs", change)
    with pytest.raises(roi.RoiRuntimeOutputError, match="mask"):
        execute(case)
    case.runner.assert_called_once()
    assert not (case.folder / "query").exists()


@pytest.mark.parametrize("cope, count, mean, usable", [
    ([0, -1, 6], 2, .5, True), ([0, -1, 6], 3, .5, True), ([0, -1, 6], 4, .5, False),
    ([2, -1, 0], 0, 0, False), ([2, -1, 0], 2, 0, True), ([0, 0, 0], 3, 1, False),
    ([0, 0, 0], 0, 0, True), ([0, 0, 0], 0, .5, False), ([0, 0, 0], 3, 0, True),
])
def test_verified_counts_and_cancellation(case, cope, count, mean, usable):
    image(case.estimate, [*cope, 1])
    build_roi_sidecar_path(case.mask).write_text('{"VoxelCount": 3}')
    case.report = f"1 stats/cope1 {count} 0 0 {mean} 0 0 {mean} 0 0 0 0"
    values, qc = execute(case)
    assert bool(values) == usable
    assert qc["reported_voxel_count"] == str(count)
    assert qc["roi_voxel_count"] == qc["sidecar_voxel_count"] == "3"
    if not usable:
        assert not qc["mean_psc"] and qc["warnings"]


@pytest.mark.parametrize("report", ["Mean PSC: 0", "Mean PSC: 0\nVoxels: 0", "1 stats/cope1 0 0 0 0 0 0 1 0 0 0 0"])
def test_zero_support_claim_requires_positional_zero_summaries(case, report):
    image(case.estimate, [0]*4)
    case.report = report
    values, qc = execute(case)
    assert not values and qc["usable"] == "False"
