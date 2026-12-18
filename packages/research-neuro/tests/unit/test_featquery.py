from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from research_platform.neuro.fsl.featquery import (
    build_featquery_command_plan,
    execute_featquery_command_plan,
    parse_featquery_report_text,
)


ROW = "1 stats/cope2 42 -3 -2 1.25 1 2 3 1.5 1 2 3"


def command(root, **overrides):
    options = dict(
        feat_dir=root / "my run.feat", roi_mask_path=root / "seed mask.nii.gz",
        value_image="stats/cope2.nii.gz", output_name="SeedA", metrics=["percent_signal_change"],
    )
    return build_featquery_command_plan(**{**options, **overrides})


@pytest.fixture
def plan(tmp_path):
    plan = command(tmp_path)
    (plan.feat_dir / "stats").mkdir(parents=True)
    (plan.feat_dir / plan.value_image).write_bytes(b"image")
    plan.roi_mask_path.write_bytes(b"mask")
    return plan


def write_report(plan, text=ROW):
    plan.output_dir.mkdir()
    plan.report_path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize("value", ["cope1", "stats/cope2.nii", "stats/cope2.nii.gz"])
def test_psc_uses_the_cope_stem_without_changing_the_source(tmp_path, value):
    plan = command(tmp_path, value_image=value)
    assert plan.value_image == value
    assert plan.command[4:7] == (value.split(".")[0], "SeedA", "-p")
    for metric in ("mean_cope", "roi_voxel_count"):
        raw = command(tmp_path, value_image=value, metrics=[metric])
        assert "-p" not in raw.command


@pytest.mark.parametrize("options", [
    *({"value_image": value} for value in (
        "stats/cope0", "cope01", "cope１", "../cope2", "stats/../cope2", "/cope2", "stats/zstat2",
        "varcope2", "stats/cope2.nii.gz.bak", " stats/cope2", "stats/cope1;ls",
    )),
    {"output_name": "."}, {"output_name": ".."}, {"output_name": "stats"}, {"output_name": "-p"},
    {"output_name": None}, {"metrics": ["mean_cope", ""]}, {"feat_dir": ""}, {"roi_mask_path": ""},
])
def test_only_supported_command_arguments(tmp_path, options):
    with pytest.raises(ValueError):
        command(tmp_path, **options)


@pytest.mark.parametrize("name", ["cope2", "COPE2.NII", "cope2.hdr.gz", "seed.left", "SEED.LEFT.IMG.ZST"])
@pytest.mark.parametrize("source", ["cope2", "cope2.nii.gz"])
def test_reserved_input_stems_and_suffixes_are_checked_during_planning(tmp_path, name, source):
    mask = tmp_path / "my run.feat" / "seed.left.nii.gz"
    with pytest.raises(ValueError, match="output"):
        command(tmp_path, value_image=source, roi_mask_path=mask, output_name=name)
    # A file in stats/ or an external mask directory has a different lookup scope.
    command(tmp_path, value_image="stats/" + source, roi_mask_path=tmp_path / mask.name, output_name=name)
    command(tmp_path, value_image=source, roi_mask_path=mask, output_name=name + ".report")


def test_reconstructed_plan_cannot_create_a_competing_image_path(tmp_path):
    plan = command(tmp_path, value_image="cope2")
    plan.feat_dir.mkdir()
    (plan.feat_dir / "cope2.nii.gz").write_bytes(b"image")
    plan.roi_mask_path.write_bytes(b"mask")
    output = plan.feat_dir / "cope2.img"
    altered = replace(
        plan, output_name=output.name, output_dir=output, report_path=output / "report.txt",
        commands=((*plan.command[:5], output.name, *plan.command[6:]),),
    )
    runner = mock.Mock(return_value=0)
    with pytest.raises(ValueError, match="output"):
        execute_featquery_command_plan(altered, runner=runner)
    runner.assert_not_called()


@pytest.mark.parametrize("change", [
    {"commands": (("wrong",),)}, {"commands": ()}, {"report_path": Path("wrong")},
    {"output_dir": Path("wrong")}, {"include_percent_signal_change": 1}, {"value_image": "stats/cope1"},
    {"metrics": ("mean_cope",)},
])
def test_inconsistent_plan_fails_before_dispatch(plan, change):
    runner = mock.Mock(return_value=0)
    with pytest.raises(ValueError):
        execute_featquery_command_plan(replace(plan, **change), runner=runner)
    runner.assert_not_called()


@pytest.mark.parametrize("problem", [
    "missing", "wrong_suffix", "siblings", "mask_alias", "mask_missing", "image_link", "mask_link",
    "old_report", "output_link",
])
def test_missing_ambiguous_or_occupied_paths_fail_before_dispatch(plan, problem):
    image = plan.feat_dir / plan.value_image
    mask = plan.roi_mask_path
    if problem == "missing":
        image.unlink()
    elif problem == "wrong_suffix":
        image.rename(image.with_suffix(""))
    elif problem == "siblings":
        image.with_suffix("").hardlink_to(image)
    elif problem == "mask_alias":
        mask.unlink()
        mask.hardlink_to(image)
    elif problem == "mask_missing":
        mask.unlink()
    elif problem == "image_link":
        image.unlink()
        image.symlink_to(mask)
    elif problem == "mask_link":
        mask.unlink()
        mask.symlink_to(image)
    elif problem == "old_report":
        write_report(plan)
    else:
        plan.output_dir.symlink_to(plan.feat_dir / "missing")
    runner = mock.Mock(return_value=0)
    with pytest.raises((OSError, ValueError)):
        execute_featquery_command_plan(plan, runner=runner)
    runner.assert_not_called()


@pytest.mark.parametrize("outcome", [
    None, {}, False, 0.0, "0", 2, {"returncode": False}, {"returncode": 0, "args": ["other"]},
    SimpleNamespace(returncode=0, argv=["other"]),
])
def test_report_alone_does_not_prove_process_success(plan, outcome):
    def run(argv):
        write_report(plan)
        return outcome

    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        execute_featquery_command_plan(plan, runner=run)


@pytest.mark.parametrize("sibling", ["stats/cope2.img", "stats/cope2.hdr.gz", "stats/cope2.nii.bz2", "mask.img.zst"])
def test_fsl_image_siblings_prevent_execution(plan, sibling):
    path = plan.feat_dir / sibling if sibling.startswith("stats") else plan.roi_mask_path.with_name("seed mask.img.zst")
    path.write_bytes(b"competing image")
    runner = mock.Mock(return_value=0)
    with pytest.raises(ValueError):
        execute_featquery_command_plan(plan, runner=runner)
    runner.assert_not_called()


@pytest.mark.parametrize("ending", [".img", ".hdr.gz", ".nii.bz2", ".nii.zst", ""])
def test_mask_operand_cannot_hide_a_second_file_behind_a_suffix(tmp_path, plan, ending):
    mask = tmp_path / ("seed" + ending)
    if ending in ("", ".img"):
        mask.write_bytes(b"unexpected operand")
    if ending == ".img":
        mask.with_suffix(".hdr").write_bytes(b"header")
    Path(f"{mask}.nii.gz").write_bytes(b"different mask")
    runner = mock.Mock(return_value=0)
    with pytest.raises(ValueError):
        execute_featquery_command_plan(command(tmp_path, roi_mask_path=mask), runner=runner)
    runner.assert_not_called()


def test_dotted_unambiguous_mask_stem(tmp_path, plan):
    mask = tmp_path / "seed.left"
    Path(f"{mask}.nii.gz").write_bytes(b"left")
    selected = command(tmp_path, roi_mask_path=mask)

    def run(argv):
        write_report(selected)
        return 0

    assert execute_featquery_command_plan(selected, runner=run) == selected.report_path


def test_default_runner_returns_and_checks_actual_completion(plan):
    (plan.feat_dir / "stats" / "cope2.json").write_text("{}")
    def run(argv, **kwargs):
        write_report(plan)
        return subprocess.CompletedProcess(argv, 0)

    with mock.patch("research_platform.neuro.fsl.featquery.subprocess.run", side_effect=run):
        assert execute_featquery_command_plan(plan) == plan.report_path


@pytest.mark.parametrize("report", [
    "", "garbage", ROW + "\n" + ROW, ROW.replace("cope2", "cope3"), ROW[2:], ROW.replace("cope2", "cope2.nii"),
    "Mean cope: 1", "Mean PSC: 1\nMean cope: 2", ROW.rsplit(" ", 3)[0], "linked", "hardlinked", "linked_dir",
])
def test_only_a_fresh_regular_matching_report_proves_success(plan, report):
    def run(argv):
        if report in {"linked", "hardlinked", "linked_dir"}:
            other = plan.feat_dir / "other"
            other.mkdir()
            target = other / "report.txt"
            target.write_text(ROW)
            if report == "linked_dir":
                plan.output_dir.symlink_to(other)
            else:
                plan.output_dir.mkdir()
                if report == "linked":
                    plan.report_path.symlink_to(target)
                else:
                    plan.report_path.hardlink_to(target)
        else:
            write_report(plan, report)
        return 0

    with pytest.raises((ValueError, OSError)):
        execute_featquery_command_plan(plan, runner=run)


def test_preserves_coordinates_exact_count_and_summary_evidence():
    report = parse_featquery_report_text(ROW.replace("42", "20000000000000001"))
    assert report.max_voxel_coordinate == (1, 2, 3)
    assert report.max_mm_coordinate is None
    assert report.roi_voxel_count == 20000000000000001
    assert report.mean_cope == 1.25 and report.median_cope == 1
    assert report.all_intensities_zero is False
    assert parse_featquery_report_text(ROW[2:]).usable
    assert parse_featquery_report_text(ROW.rsplit(" ", 3)[0]).usable


@pytest.mark.parametrize("metric", ["percent_signal_change", "mean_cope", "roi_voxel_count"])
@pytest.mark.parametrize("suffix", ["", ".nii", ".nii.gz"])
def test_realized_input_spelling_and_single_image_command(tmp_path, metric, suffix):
    plan = command(tmp_path, value_image="cope2" + suffix, metrics=[metric])
    plan.feat_dir.mkdir()
    plan.roi_mask_path.write_bytes(b"mask")
    (plan.feat_dir / ("cope2" + (suffix or ".nii.gz"))).write_bytes(b"image")

    def run(argv):
        assert argv[4] == ("cope2" if metric == "percent_signal_change" else plan.value_image)
        write_report(plan, ROW.replace("stats/cope2", argv[4]))
        return {"returncode": 0, "argv": list(argv)}

    assert execute_featquery_command_plan(plan, runner=run) == plan.report_path


@pytest.mark.parametrize("separator", [":", "=", "  ", "\t"])
def test_labels_preserve_signed_values_with_and_without_spacing(separator):
    report = parse_featquery_report_text(
        f"Mean PSC{separator}-1.25\nMean COPE{separator}-3.5\nMaximum cope{separator}-2"
    )
    assert report.usable
    assert report.mean_psc == -1.25 and report.mean_cope == -3.5


@pytest.mark.parametrize("label", ["Mean", "Median"])
@pytest.mark.parametrize("reverse", [False, True])
def test_labelled_cope_summary_cannot_exceed_exact_maximum(label, reverse):
    lines = [f"{label} cope: 1.00000000000000001", "Max COPE: 1"]
    report = parse_featquery_report_text("\n".join(reversed(lines) if reverse else lines))
    assert not report.usable
    assert report.mean_cope is None and report.median_cope is None


def test_voxel_indices_are_nonnegative_exact_integers_but_mm_can_be_signed():
    prefix = ROW.rsplit(" ", 3)[0]
    valid = parse_featquery_report_text(f"{prefix} 1.0 2.00 3 -2.5 0 3")
    assert valid.usable and valid.max_voxel_coordinate == (1, 2, 3)
    assert valid.max_mm_coordinate == (-2.5, 0, 3)
    for x in ("-1", "1.00000000000000001"):
        assert not parse_featquery_report_text(f"{prefix} {x} 2 3").usable


def test_preserves_zero_as_evidence_without_returning_usable_psc():
    report = parse_featquery_report_text("1 stats/cope2 0 0 0 0 0 0 0 0 1 2 3", required_metrics=["percent_signal_change"])
    assert report.roi_voxel_count == 0
    assert not report.usable
    assert report.all_intensities_zero is True


@pytest.mark.parametrize("row", [
    ROW + suffix for suffix in (" 1", " 1 2", " 1 2 3 4", " 1 2 3abc", "\n" + ROW)
] + [
    ROW.replace("1 stats", "2 stats"), ROW.replace("cope2", "varcope2"),
    ROW.replace("42", "42.1"), ROW.replace("42", "-1"), ROW.replace("1.5", "-1"),
    ROW.replace("1.25", "4"), ROW.replace("-2", "-4"), ROW.replace("1.25", "−1.25"),
    ROW.replace("1.25", "1e-999"), ROW.replace("1.25", "1e999"), ROW[:-2],
])
def test_malformed_positional_evidence_is_unusable(row):
    report = parse_featquery_report_text(row, required_metrics=["mean_cope"])
    assert not report.usable
    assert report.mean_cope is None


@pytest.mark.parametrize("line", [
    "Unable to determine Mean PSC: 1", "Stddev PSC: 1", "Mean varcope: 1", "Mean: 1\nMean: 1",
    "Mean PSC: 1\nMean PSC: 1.0000000000002", "Mean PSC  −1", "Mean PSC\t-1\t2",
    "Mean PSC -1   2", "Mean PSC: 1x", "Mean PSC: 1e-500", "Voxels = 1.1",
    "Mean PSC: 1\nVoxels: −2", "Mean PSC: 1\nMean PSC: ?", "Mean PSC\tVoxels\n1\t2",
])
def test_ambiguous_and_unsupported_labels_cannot_yield_a_mean(line):
    report = parse_featquery_report_text(line)
    assert not report.usable
    assert report.mean_cope is None and report.mean_psc is None
