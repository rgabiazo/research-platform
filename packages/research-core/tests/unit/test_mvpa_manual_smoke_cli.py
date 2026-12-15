from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

np = pytest.importorskip("numpy")
nib = pytest.importorskip("nibabel")

CORE_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
HPC_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-hpc"
NEURO_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-neuro"
ANALYSIS_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-analysis"
sys.path.insert(0, str(CORE_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(HPC_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(NEURO_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(ANALYSIS_PACKAGE_ROOT / "src"))

from research_platform.core.cli import main


def test_manual_crossnobis_smoke_cli_is_read_only_by_default(tmp_path: Path) -> None:
    mask_path = _write_image(tmp_path / "roi.nii.gz", np.ones((2, 1, 1), dtype=np.uint8))
    run1 = _write_feat_run(tmp_path / "run1.feat", pair_values=[1.0, -1.0], item_values=[0.0, 0.0])
    run2 = _write_feat_run(tmp_path / "run2.feat", pair_values=[1.0, -1.0], item_values=[0.0, 0.0])
    event_args = _write_event_args(tmp_path, runs=("01", "02"))
    before = _file_snapshot(tmp_path)

    code, payload = _run_smoke(
        [
            "--subject",
            "sub-001",
            "--roi-mask",
            mask_path.as_posix(),
            "--roi-label",
            "SeedA",
            "--phase",
            "encoding",
            "--condition-a",
            "pair_enc_hit",
            "--condition-b",
            "item_enc_hit",
            "--feat-run",
            f"01={run1}",
            "--feat-run",
            f"02={run2}",
            *event_args,
        ]
    )
    after = _file_snapshot(tmp_path)

    assert code == 0
    assert payload["status"] == "ok"
    assert payload["crossnobis"] == pytest.approx(1.0)
    assert payload["n_valid_runs"] == 2
    assert payload["valid_runs"] == ["01", "02"]
    assert payload["n_voxels_used"] == 2
    assert payload["sigma_pooling_source_runs"] == ["01", "02"]
    assert after == before


def test_manual_crossnobis_smoke_cli_reference_comparison_reports_pass_and_fail(tmp_path: Path, capsys) -> None:
    mask_path = _write_image(tmp_path / "roi.nii.gz", np.ones((2, 1, 1), dtype=np.uint8))
    run1 = _write_feat_run(tmp_path / "run1.feat", pair_values=[1.0, -1.0], item_values=[0.0, 0.0])
    run2 = _write_feat_run(tmp_path / "run2.feat", pair_values=[1.0, -1.0], item_values=[0.0, 0.0])
    event_args = _write_event_args(tmp_path, runs=("01", "02"))
    pass_ref = tmp_path / "reference-pass.tsv"
    pass_ref.write_text("subject_id\troi_label\tphase\tcrossnobis\nsub-001\tSeedA\tencoding\t1.0\n", encoding="utf-8")
    fail_ref = tmp_path / "reference-fail.tsv"
    fail_ref.write_text("subject_id\troi_label\tphase\tcrossnobis\nsub-001\tSeedA\tencoding\t2.0\n", encoding="utf-8")

    base_args = [
        "--subject",
        "sub-001",
        "--roi-mask",
        mask_path.as_posix(),
        "--roi-label",
        "SeedA",
        "--phase",
        "encoding",
        "--condition-a",
        "pair_enc_hit",
        "--condition-b",
        "item_enc_hit",
        "--feat-run",
        f"01={run1}",
        "--feat-run",
        f"02={run2}",
        *event_args,
    ]
    pass_code, pass_payload = _run_smoke([*base_args, "--reference-tsv", pass_ref.as_posix()])
    assert not capsys.readouterr().err
    fail_code, fail_payload = _run_smoke([*base_args, "--reference-tsv", fail_ref.as_posix()])

    assert pass_code == 0
    assert pass_payload["reference_comparison"]["computed_crossnobis"] == pytest.approx(1.0)
    assert pass_payload["reference_comparison"]["reference_crossnobis"] == pytest.approx(1.0)
    assert pass_payload["reference_comparison"]["absolute_difference"] == pytest.approx(0.0)
    assert pass_payload["reference_comparison"]["passed"] is True
    assert fail_code == 0
    assert fail_payload["status"] == "ok"
    assert fail_payload["reference_comparison"]["status"] == "failed"
    assert fail_payload["reference_comparison"]["reference_crossnobis"] == pytest.approx(2.0)
    assert fail_payload["reference_comparison"]["passed"] is False
    assert "warning:" in capsys.readouterr().err

    custom = tmp_path / "reference data.tsv"
    custom.write_text("distance\tarea\tvisit\tperson\tcrossnobis\n1\tSeedA\tencoding\t001\t2\n")
    out = tmp_path / "comparison.json"
    code, report = _run_smoke([
        *base_args, "--reference-tsv", str(custom), "--reference-column", "distance",
        "--reference-roi-column", "area", "--reference-phase-column", "visit",
        "--reference-subject-column", "person", "--tolerance", "5e-324", "--output", str(out),
    ])
    assert code == 0 and report["reference_comparison"]["passed"]
    assert report["reference_comparison"]["tolerance"] > 0
    assert json.loads(out.read_text())["reference_comparison"]["reference_column"] == "distance"


def test_reference_flags_and_invalid_numbers_do_not_save_json(tmp_path, capsys):
    mask = _write_image(tmp_path / "roi.nii.gz", np.ones((2, 1, 1), dtype=np.uint8))
    args = ["analysis", "mvpa", "smoke-manual-crossnobis", "--subject", "sub-001", "--roi-label", "seed",
            "--roi-mask", str(mask), "--condition-a", "pair_enc_hit", "--condition-b", "item_enc_hit",
            *_write_event_args(tmp_path, runs=("01", "02"))]
    for run in ("01", "02"):
        feat = _write_feat_run(tmp_path / run, pair_values=[1, -1], item_values=[0, 0])
        args.extend(["--feat-run", f"{run}={feat}"])
    reference = tmp_path / "target.tsv"
    reference.write_text("subject_id\troi_label\tcrossnobis\n001\tseed\t1\n")
    for option in ("--reference-column", "--reference-phase-column", "--tolerance"):
        assert main([*args, option, "0"]) == 1
        assert "--reference-tsv" in capsys.readouterr().err
    out = tmp_path / "result.json"
    for value in ("-1", "inf", "nan", "1e-700", "1e700"):
        assert main([*args, "--reference-tsv", str(reference), "--tolerance", value, "--output", str(out)]) == 1
        assert "tolerance" in capsys.readouterr().err.lower()
        assert not out.exists()
    reference.write_text("subject_id\troi_label\tcrossnobis\n1\tseed\t1\n")
    assert main([*args, "--reference-tsv", str(reference), "--output", str(out)]) == 1
    assert "reference" in capsys.readouterr().err.lower()
    assert not out.exists()


def test_standalone_smoke_handles_relative_feat_paths_and_invalid_inputs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    mask = _write_image(Path("roi.nii.gz"), np.ones((2, 1, 1), dtype=np.uint8))
    args = ["analysis", "mvpa", "smoke-manual-crossnobis", "--subject", "test",
            "--roi-mask", str(mask), "--condition-a", "pair_enc_hit", "--condition-b", "item_enc_hit",
            "--event-pattern", "{feat_dir}/{condition}.txt"]
    for run in ("01", "02"):
        path = _write_feat_run(Path(f"run {run}.feat"), pair_values=[1, -1], item_values=[0, 0])
        args.extend(["--feat-run", f"{run}={path}"])
        for condition in ("pair_enc_hit", "item_enc_hit"):
            (path / f"{condition}.txt").write_text("-1 0 -2\n")
    with patch("research_platform.core.cli.load_local_hpc_env_defaults") as defaults:
        assert main(args) == 0
        defaults.assert_not_called()
    assert json.loads(capsys.readouterr().out)["valid_runs"] == ["01", "02"]
    result = Path("summary.json")
    assert main([*args, "--output", str(result), "--min-events", "0"]) == 0
    saved = result.read_bytes()
    assert json.loads(saved)["min_events"] == 0
    assert main([*args, "--output", str(result), "--min-events", "3"]) == 1
    assert "new output file" in capsys.readouterr().err
    assert result.read_bytes() == saved
    for flag, value in (("--subject", "other"), ("--event-pattern", "alternate"),
                        ("--tolerance", "1"), ("--output", "new.json")):
        with pytest.raises(SystemExit):
            main([*args, flag, value, flag, value])
        assert "only once" in capsys.readouterr().err
    for prefix in ("Run-", "run-RUN-"):
        changed = [f"{prefix}{item}" if item.startswith("01=") else item for item in args]
        assert main(changed) == 1
        assert "run-" in capsys.readouterr().err
    for extra in (["--feat-run", "01=run 01.feat"], ["--feat-run", "run-01=run 01.feat"],
                  ["--event-file", "99:item_enc_hit:missing.txt"],
                  ["--design-file", "01=one", "--design-file", "01=two"],
                  ["--event-file", "02:item_enc_hit:a", "--event-file", "02:item_enc_hit:b"]):
        assert main([*args, *extra]) == 1
        assert "error:" in capsys.readouterr().err
    pe = Path("run 02.feat/stats/pe1.nii.gz")
    pe.write_bytes(b"not an image")
    assert main(args) == 1
    assert pe.name in capsys.readouterr().err


def _run_smoke(args: list[str]) -> tuple[int, dict[str, object]]:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = main(["analysis", "mvpa", "smoke-manual-crossnobis", *args])
    return code, json.loads(buffer.getvalue())


def _write_feat_run(path: Path, *, pair_values: list[float], item_values: list[float]) -> Path:
    stats = path / "stats"
    stats.mkdir(parents=True, exist_ok=True)
    (path / "design.fsf").write_text(
        "\n".join(
            [
                'set fmri(evtitle1) "pair_enc_hit"',
                "set fmri(deriv_yn1) 1",
                'set fmri(evtitle2) "item_enc_hit"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _write_image(stats / "pe1.nii.gz", np.asarray(pair_values, dtype=float).reshape((2, 1, 1)))
    _write_image(stats / "pe3.nii.gz", np.asarray(item_values, dtype=float).reshape((2, 1, 1)))
    _write_image(stats / "sigmasquareds.nii.gz", np.ones((2, 1, 1), dtype=float))
    return path


def _write_event_args(tmp_path: Path, *, runs: tuple[str, ...]) -> list[str]:
    args: list[str] = []
    for run_id in runs:
        for condition in ("pair_enc_hit", "item_enc_hit"):
            path = tmp_path / f"run-{run_id}_{condition}.txt"
            path.write_text("0 1 1\n2 1 1\n", encoding="utf-8")
            args.extend(["--event-file", f"{run_id}:{condition}:{path}"])
    return args


def _write_image(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(data), np.eye(4)), path)
    return path


def _file_snapshot(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())
