from __future__ import annotations

from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
from typing import Callable
from unittest import mock

import pytest


CORE_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
HPC_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-hpc"
sys.path.insert(0, str(CORE_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(HPC_PACKAGE_ROOT / "src"))

from research_platform.core import cli as core_cli
from research_platform.core.cli import main
from research_platform.core.config import load_yaml, write_yaml
from research_platform.core.run_lifecycle import ExecutionClaim, build_plan_identity
import research_platform.core.tabular_output_transaction as transaction


def _write_workspace(root: Path) -> tuple[Path, Path, Path]:
    project_root = root / "project" / "test-tabular"
    feature_root = (
        root
        / "datasets"
        / "ds-tabular"
        / "derivatives"
        / "features"
        / "test-tabular"
    )
    batch_path = project_root / "manifests" / "batches" / "default.tsv"
    for path in (
        project_root / "config",
        project_root / "config" / "analysis",
        batch_path.parent,
        root / "ops" / "sync" / "rsync",
        root / "ops" / "slurm" / "job_templates",
        root / "packages" / "research-core",
        root / "packages" / "research-hpc",
        root / "packages" / "research-analysis",
        root / "packages" / "research-ml",
        feature_root,
    ):
        path.mkdir(parents=True, exist_ok=True)

    write_yaml(
        root / "WORKSPACE.yaml",
        {
            "paths": {
                "artifacts_root": "./artifacts",
                "datasets_root": "./datasets",
                "ops_root": "./ops",
            },
            "repos": {
                "project_root": "./project",
                "pipelines_root": "./pipelines",
            },
            "projects": {"default": "test-tabular"},
        },
    )
    write_yaml(project_root / "project.yaml", {"name": "test-tabular", "version": "0.1.0"})
    write_yaml(
        project_root / "config" / "dataset.yaml",
        {
            "dataset": {
                "primary": "ds-tabular",
                "canonical_dataset": "ds-tabular",
                "canonical_features_root": "derivatives/features",
            }
        },
    )
    write_yaml(
        project_root / "config" / "compute.yaml",
        {
            "compute": {
                "default_profile": "local",
                "local": {"jobs": 1},
                "slurm": {
                    "ssh_host": "${RP_HPC_HOST:-}",
                    "remote_workspace_root": "${RP_REMOTE_WORKSPACE_ROOT:-}",
                    "remote_artifacts_root": "${RP_REMOTE_ARTIFACTS_ROOT:-}",
                    "cpus": 1,
                    "mem": "4G",
                    "time": "00:30:00",
                },
            }
        },
    )
    write_yaml(
        project_root / "config" / "preprocessing.yaml",
        {"preprocessing": {
            "slice": "tabular", "default_batch": "default", "objective": "independent_rows", "unit_column": "record_id",
        }},
    )
    write_yaml(
        project_root / "config" / "models.yaml",
        {
            "models": {
                "default": {
                    "kind": "logistic_regression",
                    "feature_columns": ["feature_a"],
                    "learning_rate": 0.2,
                    "iterations": 25,
                }
            }
        },
    )
    write_yaml(
        project_root / "config" / "analysis" / "feature-correlation.yaml",
        {
            "analysis": {
                "kind": "correlation",
                "input_table": (
                    "datasets/ds-tabular/derivatives/features/"
                    "test-tabular/toy_features.tsv"
                ),
                "x": "feature_a",
                "y": "binary_target",
                "method": "pearson",
            }
        },
    )
    batch_path.write_text(
        "feature_table\ttarget_column\n"
        "test-tabular/toy_features.tsv\tbinary_target\n",
        encoding="utf-8",
        newline="\n",
    )
    table_path = feature_root / "toy_features.tsv"
    table_path.write_text(
        "record_id\tfeature_a\tbinary_target\n"
        "record-001\t1\t0\n"
        "record-002\t2\t1\n"
        "record-003\t3\t0\n"
        "record-004\t4\t1\n",
        encoding="utf-8",
        newline="\n",
    )
    for name in ("exclude.txt", "exclude.common.txt", "exclude.tabular-ml.txt"):
        (root / "ops" / "sync" / "rsync" / name).write_text("", encoding="utf-8")
    (root / "ops" / "slurm" / "job_templates" / "sbatch.job.sh").write_text(
        "\n".join(
            (
                "#!/usr/bin/env bash",
                "#SBATCH --job-name={{ job_name }}",
                "#SBATCH --cpus-per-task={{ cpus }}",
                "#SBATCH --mem={{ mem }}",
                "#SBATCH --time={{ time }}",
                "#SBATCH --output={{ log_out }}",
                "#SBATCH --error={{ log_err }}",
                "",
                "{{ command }}",
            )
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for package_name in (
        "research-analysis",
        "research-core",
        "research-hpc",
        "research-ml",
    ):
        (root / "packages" / package_name / "src").symlink_to(
            WORKSPACE_ROOT / "packages" / package_name / "src",
            target_is_directory=True,
        )
    return project_root, batch_path, table_path


def _run_cli(args: list[str], *, workspace_root: Path, artifact_root: Path) -> tuple[int, str]:
    output = io.StringIO()
    environment = {
        "RESEARCH_PLATFORM_ROOT": str(workspace_root),
        "ARTIFACTS_ROOT": str(artifact_root),
        "RP_HPC_HOST": "example-hpc",
        "RP_REMOTE_WORKSPACE_ROOT": "remote/workspace",
        "RP_REMOTE_ARTIFACTS_ROOT": "remote/workspace/artifacts",
    }
    with mock.patch.dict(os.environ, environment, clear=False), redirect_stdout(output):
        try:
            result = main(args)
        except SystemExit as exc:
            if isinstance(exc.code, int):
                result = exc.code
            else:
                result = 1
                if exc.code:
                    print(exc.code)
    return int(result), output.getvalue()


def _preprocess_args(run_id: str, *, execute: bool) -> list[str]:
    args = [
        "run",
        "local" if execute else "plan",
        "preprocess",
        "tabular",
        "--project",
        "test-tabular",
        "--run-id",
        run_id,
    ]
    if execute:
        args.append("--execute")
    return args


def _write_mock_outputs(kwargs: dict[str, object]) -> Path:
    environment = kwargs.get("env")
    assert isinstance(environment, dict)
    output_root = Path(str(environment["RP_TABULAR_OUTPUT_ROOT"]))
    run_root = output_root.parent
    manifest = load_yaml(run_root / "run-manifest.yaml")
    workflow = manifest["workflow"]

    def write_json(name: str, value: dict[str, object]) -> None:
        (output_root / name).write_text(
            json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    if workflow == {"action": "evaluate", "target": "model"}:
        from research_platform.analysis.prediction import evaluate_partition_model

        source = run_root.parent / manifest["input_run"]["run_id"] / "outputs"
        with (source / "features.tsv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        report = evaluate_partition_model(
            rows=rows, table_path=source / "features.tsv", task="classification",
            target_column=manifest["predictor_contract"]["target_column"],
            split_manifest=json.loads((source / "split.json").read_bytes()),
            model=json.loads((source / "model.json").read_bytes()),
        )
        write_json("evaluation.json", report)
        return output_root

    source_reference = manifest["dataset"]["feature_table"]
    source_path = Path(str(kwargs["cwd"])) / source_reference
    with source_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        assert reader.fieldnames is not None
        source_columns = list(reader.fieldnames)
        source_rows = [dict(row) for row in reader]
    predictor = manifest["predictor_contract"]
    features = list(predictor["feature_columns"])
    target = str(predictor["target_column"])
    from research_platform.analysis.prep import apply_standardization_plan, fit_standardization_plan
    from research_platform.analysis.splits import create_split_manifest

    settings = manifest["settings"]["preprocessing"]
    split = create_split_manifest(
        rows=source_rows, target_column=target, table_path=source_reference,
        seed=settings["split_seed"], test_fraction=settings["test_fraction"],
        objective=settings["objective"], unit_column=settings["unit_column"],
    )
    plan = fit_standardization_plan(
        rows=source_rows, target_column=target, table_path=source_reference,
        feature_columns=features, split_manifest=split,
    )
    columns, prepared = apply_standardization_plan(
        rows=source_rows, fieldnames=source_columns, plan=plan, split_manifest=split,
    )
    write_json("split.json", split)
    write_json("prep.json", plan)
    with (output_root / "features.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(prepared)
    if workflow == {"action": "train", "target": "model"}:
        from research_platform.analysis.prediction import fit_partition_model

        settings = manifest["settings"]["model"]
        model = fit_partition_model(
            rows=prepared, split_manifest=split, plan=plan, target_column=target, feature_columns=features,
            kind=manifest["tool"]["model"], table_path="outputs/features.tsv",
            learning_rate=settings.get("learning_rate", 0.2), iterations=settings.get("iterations", 350),
        )
        write_json("model.json", model)
    return output_root


def _mocked_success(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[list[str]]:
    _write_mock_outputs(kwargs)
    return subprocess.CompletedProcess(command, 0)


def _plan_and_execute_train(*, workspace_root: Path, artifact_root: Path, run_id: str) -> Path:
    plan = [
        "run",
        "plan",
        "train",
        "model",
        "--project",
        "test-tabular",
        "--run-id",
        run_id,
    ]
    execute = [
        "run",
        "local",
        "train",
        "model",
        "--project",
        "test-tabular",
        "--run-id",
        run_id,
        "--execute",
    ]
    assert _run_cli(plan, workspace_root=workspace_root, artifact_root=artifact_root)[0] == 0
    with mock.patch("research_platform.core.cli.shutil.which", return_value="/bin/bash"), mock.patch(
        "research_platform.core.cli.subprocess.run", side_effect=_mocked_success
    ):
        assert _run_cli(execute, workspace_root=workspace_root, artifact_root=artifact_root)[0] == 0
    return artifact_root / "runs" / run_id


@pytest.mark.parametrize("missing", ["objective", "unit_column"])
def test_missing_split_design_points_to_project_config(tmp_path: Path, missing: str) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    project, _, _ = _write_workspace(workspace)
    path = project / "config" / "preprocessing.yaml"
    doc = load_yaml(path)
    del doc["preprocessing"][missing]
    write_yaml(path, doc)
    code, output = _run_cli(
        _preprocess_args("review", execute=False), workspace_root=workspace, artifact_root=artifacts,
    )
    assert code != 0 and "config/preprocessing.yaml" in output and missing in output
    assert not (artifacts / "runs" / "review").exists()


@pytest.mark.parametrize("mode", ["plan", "local"])
@pytest.mark.parametrize("defect", [
    "duplicate_header", "width", "malformed", "underflow", "infinite", "third_class", "rare_class",
    "blank_target", "test_fraction", "split_seed", "group_by", "standardize", "imputation", "splti_seed",
])
def test_invalid_inputs_stop_before_preprocessing_or_training_plans(tmp_path: Path, mode: str, defect: str) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    project, _, table = _write_workspace(workspace)
    if defect in {"test_fraction", "split_seed", "group_by", "standardize", "imputation", "splti_seed"}:
        path = project / "config" / "preprocessing.yaml"
        doc = load_yaml(path)
        doc["preprocessing"][defect] = False if defect == "standardize" else 1.0
        write_yaml(path, doc)
    else:
        original = table.read_bytes()
        replacement = {
            "duplicate_header": original.replace(b"record_id", b"feature_a"),
            "width": original.replace(b"record-001", b"r\t1"),
            "malformed": original + b'"bad',
            "underflow": original.replace(b"\t4\t", b"\t1e-900\t"),
            "infinite": original.replace(b"\t4\t", b"\tinf\t"),
            "third_class": original.replace(b"\t4\t1", b"\t4\t2"),
            "rare_class": original.replace(b"\t4\t1", b"\t4\t0"),
            "blank_target": original.replace(b"\t4\t1", b"\t4\t"),
        }
        table.write_bytes(replacement[defect])
    for action, target in (("preprocess", "tabular"), ("train", "model")):
        args = ["run", mode, action, target, "--project", "test-tabular", "--run-id", action]
        if mode == "local":
            args.append("--dry-run")
        code, output = _run_cli(args, workspace_root=workspace, artifact_root=artifacts)
        assert code != 0 and "error" in output, output
        assert not (artifacts / "runs" / action).exists()


@pytest.mark.parametrize("key,value,diagnostic", [
    ("learning_rate", 0, "positive"), ("learning_rate", True, "finite"),
    ("learning_rate", "1e-5", "unquoted decimal"), ("learning_rate", ".25", "unquoted decimal"),
    ("iterations", True, "integer"), ("iterations", -1, "positive"), ("iterations", 1.0, "integer"),
    ("positive_label", None, "text"), ("positive_label", 1, "text"), ("positive_label", False, "text"),
    ("positive_label", "other", "exact"),
])
def test_training_settings_checked_before_planning(tmp_path: Path, key: str, value: object, diagnostic: str) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    project, _, _ = _write_workspace(workspace)
    path = project / "config" / "models.yaml"
    config = load_yaml(path)
    config["models"]["default"][key] = value
    write_yaml(path, config)
    options = dict(workspace_root=workspace, artifact_root=artifacts)
    code, output = _run_cli(
        ["run", "local", "train", "model", "--project", "test-tabular", "--run-id", "train", "--dry-run"],
        **options,
    )
    assert code != 0 and diagnostic in output, output
    assert not (artifacts / "runs" / "train").exists()
    assert _run_cli(_preprocess_args("preprocess", execute=False), **options)[0] == 0


def test_planning_reports_missing_analysis_before_creating_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    _write_workspace(workspace)
    monkeypatch.setitem(sys.modules, "research_platform.analysis.prediction", None)
    code, output = _run_cli(
        _preprocess_args("review", execute=False), workspace_root=workspace, artifact_root=artifacts,
    )
    assert code != 0 and "Install research-analysis" in output
    assert not (artifacts / "runs" / "review").exists()


def test_plan_hashes_the_same_bytes_it_validates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    _, _, table = _write_workspace(workspace)
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    validate = core_cli._resolve_tabular_predictor_contract

    def replace_after_validation(*args, **kwargs):
        result = validate(*args, **kwargs)
        table.write_bytes(b"invalid\n")
        return result

    monkeypatch.setattr(core_cli, "_resolve_tabular_predictor_contract", replace_after_validation)
    code, output = _run_cli(
        _preprocess_args("review", execute=False), workspace_root=workspace, artifact_root=artifacts,
    )
    assert code == 0, output
    plan = load_yaml(artifacts / "runs" / "review" / "run-manifest.yaml")
    assert plan["source_digests"]["input_table_sha256"] == digest
    for command in plan["plan"]["commands"]:
        assert command[command.index("--expected-table-sha256") + 1] == digest


@pytest.mark.parametrize("column,value", [
    ("record_id", "NaN"), ("record_id", '{"x":NaN}'), ("binary_target", "Inf"),
    ("binary_target", "[1e-900]"),
])
def test_plans_reject_cells_that_cannot_be_copied_to_tsv(tmp_path: Path, column: str, value: str) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    project, _, table = _write_workspace(workspace)
    path = project / "config" / "models.yaml"
    config = load_yaml(path)
    config["models"]["default"]["positive_label"] = "1"
    write_yaml(path, config)
    with table.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    for row in rows:
        if row["binary_target"] == "0":
            row[column] = value
            if column == "record_id":
                break
    with table.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    for action, target in (("preprocess", "tabular"), ("train", "model")):
        code, output = _run_cli(
            ["run", "plan", action, target, "--project", "test-tabular", "--run-id", action],
            workspace_root=workspace, artifact_root=artifacts,
        )
        assert code != 0 and column in output, output
        assert not (artifacts / "runs" / action).exists()


def test_option_like_column_names_survive_real_training_and_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    project, batch, table = _write_workspace(workspace)
    path = project / "config" / "models.yaml"
    config = load_yaml(path)
    columns = ["-x", "plain", "--foo"]
    config["models"]["default"]["feature_columns"] = columns
    write_yaml(path, config)
    batch.write_bytes(batch.read_bytes().replace(b"binary_target", b"--target"))
    path = project / "config" / "preprocessing.yaml"
    config = load_yaml(path)
    config["preprocessing"]["unit_column"] = "--id"
    write_yaml(path, config)
    table.write_bytes(b"--id\tplain\t--foo\t-x\t--target\na\t1\t3\t0\t0\nb\t2\t4\t1\t1\nc\t3\t2\t2\t0\nd\t4\t1\t3\t1\n")
    for action, inputs in (("train", []), ("evaluate", ["--input-run", "train"])):
        args = [action, "model", "--project", "test-tabular", "--run-id", action, *inputs]
        for command in (["run", "plan", *args], ["run", "local", *args, "--execute"]):
            code, output = _run_cli(command, workspace_root=workspace, artifact_root=artifacts)
            assert code == 0, output
    report = json.loads((artifacts / "runs" / "evaluate" / "outputs" / "evaluation.json").read_bytes())
    assert report["target_column"] == "--target"
    assert report["feature_columns"] == columns


def test_project_training_and_evaluation_keep_the_reviewed_positive_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    project, _, table = _write_workspace(workspace)
    positive = "--group d'été"
    table.write_text(
        "record_id\tfeature_a\tbinary_target\n"
        f"a\t1\tcontrol\nb\t2\t{positive}\nc\t3\tcontrol\nd\t4\t{positive}\n",
        encoding="utf-8",
    )
    options = dict(workspace_root=workspace, artifact_root=artifacts)
    train = ["train", "model", "--project", "test-tabular", "--run-id", "training"]
    code, output = _run_cli(["run", "plan", *train], **options)
    assert code != 0 and "positive_label" in output, output
    path = project / "config" / "models.yaml"
    config = load_yaml(path)
    config["models"]["default"]["positive_label"] = positive
    write_yaml(path, config)
    for args in (["run", "plan", *train], ["run", "local", *train, "--execute"]):
        code, output = _run_cli(args, **options)
        assert code == 0, output
    source = artifacts / "runs" / "training"
    plan = load_yaml(source / "run-manifest.yaml")
    assert plan["settings"]["model"]["positive_label"] == positive
    assert f"--positive-label={positive}" in plan["plan"]["commands"][-1]
    config["models"]["default"]["positive_label"] = "control"
    write_yaml(path, config)
    settings = project / "config" / "preprocessing.yaml"
    changed = load_yaml(settings)
    changed["preprocessing"].update(split_seed=139, test_fraction=0.375, objective="new_groups", unit_column="other")
    write_yaml(settings, changed)
    code, output = _run_cli(
        ["run", "local", "evaluate", "model", "--project", "test-tabular",
         "--run-id", "score", "--input-run", "training", "--execute"], **options,
    )
    assert code == 0, output
    report = json.loads((artifacts / "runs" / "score" / "outputs" / "evaluation.json").read_bytes())
    recorded = load_yaml(artifacts / "runs" / "score" / "run-manifest.yaml")
    assert recorded["settings"]["preprocessing"] == plan["settings"]["preprocessing"]
    assert report["objective"] == "independent_rows" and report["unit_column"] == "record_id"
    assert (report["positive_label"], report["negative_label"]) == (positive, "control")
    assert [item["actual"] for item in report["predictions"]] == [0, 1]


def test_small_decimal_learning_rate_survives_training_plan_and_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    project, _, _ = _write_workspace(workspace)
    settings = project / "config" / "models.yaml"
    settings.write_text(
        settings.read_text(encoding="utf-8").replace("learning_rate: 0.2", "learning_rate: 0.00001"),
        encoding="utf-8",
    )
    run = artifacts / "runs" / "small-rate"
    args = ["train", "model", "--project", "test-tabular", "--run-id", run.name]
    for command in (["run", "plan", *args], ["run", "local", *args, "--execute"]):
        code, output = _run_cli(command, workspace_root=workspace, artifact_root=artifacts)
        assert code == 0, output
    manifest = load_yaml(run / "run-manifest.yaml")
    model = json.loads((run / "outputs" / "model.json").read_bytes())
    assert manifest["settings"]["model"]["positive_label"] == model["positive_label"] == "1"
    assert manifest["settings"]["model"]["learning_rate"] == model["learning_rate"] == 0.00001
    assert load_yaml(run / "status.yaml")["state"] == "succeeded"


def test_each_command_reparses_features_once_and_rechecks_every_read(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    _write_workspace(workspace)
    options = dict(workspace_root=workspace, artifact_root=artifacts)
    evaluation = ["evaluate", "model", "--project", "test-tabular", "--input-run", "training", "--run-id", "evaluation"]
    with (
        mock.patch.object(transaction, "_validate_tsv_bytes", wraps=transaction._validate_tsv_bytes) as parse,
        mock.patch.object(transaction, "read_owned_regular_file", wraps=transaction.read_owned_regular_file) as read,
        mock.patch.object(core_cli.shutil, "which", return_value="/bin/bash"),
        mock.patch.object(core_cli.subprocess, "run", side_effect=_mocked_success),
    ):
        training = _plan_and_execute_train(run_id="training", **options)
        assert parse.call_count == 1
        assert _run_cli(["run", "plan", *evaluation], **options)[0] == 0
        assert parse.call_count == 2
        code, output = _run_cli(["run", "local", *evaluation, "--execute"], **options)
        assert code == 0, output
        assert parse.call_count == 3
    reads = [call for call in read.call_args_list if call.args[1] == "features.tsv"]
    assert len(reads) == 16
    assert all(call.kwargs["expected_root_identity"] for call in reads)
    for run in (training, artifacts / "runs" / "evaluation"):
        status = load_yaml(run / "status.yaml")
        assert status["state"] == "succeeded"
        receipt = (run / "outputs" / "transaction-manifest.json").read_bytes()
        assert status["transaction_manifest_sha256"] == hashlib.sha256(receipt).hexdigest()


@pytest.mark.parametrize("quiet", [False, True])
def test_local_success_reports_only_final_paths_after_claim_release(tmp_path: Path, quiet: bool) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    _write_workspace(workspace)
    run = artifacts / "runs" / "local-result"
    plan = core_cli._plan_tabular_run

    def request(*args, **kwargs):
        return plan(*args, **kwargs, quiet=quiet)

    with (
        mock.patch.object(core_cli, "_plan_tabular_run", side_effect=request),
        mock.patch.object(core_cli.shutil, "which", return_value="/bin/bash"),
        mock.patch.object(core_cli.subprocess, "run", side_effect=_mocked_success) as process,
    ):
        code, output = _run_cli(
            _preprocess_args(run.name, execute=True), workspace_root=workspace, artifact_root=artifacts,
        )
    assert code == 0, output
    assert process.call_args.kwargs.get("stdout") == subprocess.DEVNULL
    assert process.call_args.kwargs.get("stderr") is None
    assert not (run.parent / f".{run.name}.claim").exists()
    if quiet:
        assert output == ""
    else:
        result = json.loads(output)
        assert ".staging" not in output
        assert result["transaction_manifest"] == str(run / "outputs" / "transaction-manifest.json")
        assert result["outputs"] == {
            "features_table": str(run / "outputs" / "features.tsv"),
            "prep_plan": str(run / "outputs" / "prep.json"),
            "split_manifest": str(run / "outputs" / "split.json"),
        }
        assert all(Path(path).is_file() for path in result["outputs"].values())


@pytest.mark.parametrize("change", ["file", "receipt", "extra", "directory"])
def test_changed_promotion_keeps_the_claim_and_recovery_evidence(tmp_path: Path, change: str) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    _write_workspace(workspace)
    run = artifacts / "runs" / "changed-promotion"
    promote = core_cli.promote_tabular_staging_no_replace

    def promote_then_change(staging, final: Path) -> Path:
        promote(staging, final)
        if change == "directory":
            original = final.rename(tmp_path / "original")
            final.mkdir()
            for path in original.iterdir():
                (final / path.name).write_bytes(path.read_bytes())
        elif change == "extra":
            (final / "extra.txt").touch()
        else:
            path = final / ("prep.json" if change == "file" else "transaction-manifest.json")
            path.write_bytes(path.read_bytes() + b"\n")
        return final

    with (
        mock.patch.object(core_cli.shutil, "which", return_value="/bin/bash"),
        mock.patch.object(core_cli.subprocess, "run", side_effect=_mocked_success),
        mock.patch.object(core_cli, "promote_tabular_staging_no_replace", side_effect=promote_then_change),
    ):
        code, output = _run_cli(
            _preprocess_args(run.name, execute=True), workspace_root=workspace, artifact_root=artifacts,
        )
    assert code == 1, output
    result = json.loads(output)
    assert result["recovery_path"] == str(run / "outputs")
    assert (run / "outputs" / "transaction-manifest.json").is_file()
    assert (run.parent / f".{run.name}.claim").is_dir()
    assert load_yaml(run / "status.yaml")["state"] == "running"


@pytest.mark.parametrize("change", ["missing_digest", "receipt", "model", "table", "empty_table"])
@pytest.mark.parametrize("mode", ["plan", "local"])
def test_evaluation_requires_original_training_receipt_and_table(tmp_path: Path, mode: str, change: str) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    _, _, table = _write_workspace(workspace)
    source = _plan_and_execute_train(workspace_root=workspace, artifact_root=artifacts, run_id="source")
    receipt = source / "outputs" / "transaction-manifest.json"
    if change == "missing_digest":
        status = load_yaml(source / "status.yaml")
        status.pop("transaction_manifest_sha256", None)
        write_yaml(source / "status.yaml", status)
    elif change == "receipt":
        receipt.write_bytes(receipt.read_bytes() + b"\n")
    elif change == "model":
        model = source / "outputs" / "model.json"
        data = model.read_bytes() + b"\n"
        model.write_bytes(data)
        manifest = json.loads(receipt.read_bytes())
        record = next(item for item in manifest["outputs"] if item["logical_name"] == "model")
        record.update(byte_size=len(data), sha256=hashlib.sha256(data).hexdigest())
        receipt.write_text(json.dumps(manifest), encoding="utf-8")
    else:
        table.write_bytes(table.read_bytes().replace(b"record-001", b"record-005") if change == "table" else b"")
    args = ["run", mode, "evaluate", "model", "--project", "test-tabular",
            "--input-run", source.name, "--run-id", "evaluation"]
    if mode == "local":
        args.append("--execute")
    with mock.patch.object(core_cli.subprocess, "run", side_effect=_mocked_success) as process:
        code, output = _run_cli(args, workspace_root=workspace, artifact_root=artifacts)
    assert code != 0, output
    assert "training" in output.lower()
    process.assert_not_called()
    assert not (source.parent / "evaluation").exists()
    assert not (source.parent / ".evaluation.claim").exists()


@pytest.mark.parametrize("number", ["1e-900", "-4.2E-900", "1e900"])
def test_analysis_report_reader_rejects_unrepresentable_numbers(number: str) -> None:
    with pytest.raises(transaction.TabularOutputTransactionError, match="JSON"):
        core_cli._transaction_json_bytes(f'{{"r":{number}}}'.encode(), label="report.json")


@pytest.mark.parametrize("filename,payload", [
    ("features.tsv", b'value\n"unclosed'),
    ("prep.json", b'{"value":1e-900}'),
])
def test_invalid_staged_output_fails_without_publication(tmp_path: Path, filename: str, payload: bytes) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    _write_workspace(workspace)
    run = artifacts / "runs" / "invalid-output"

    def stage(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[list[str]]:
        (_write_mock_outputs(kwargs) / filename).write_bytes(payload)
        return subprocess.CompletedProcess(command, 0)

    with mock.patch.object(core_cli.shutil, "which", return_value="/bin/bash"), mock.patch.object(
        core_cli.subprocess, "run", side_effect=stage,
    ):
        code, output = _run_cli(
            _preprocess_args(run.name, execute=True), workspace_root=workspace, artifact_root=artifacts,
        )
    assert code != 0
    assert filename.split(".")[-1].upper() in output
    assert load_yaml(run / "status.yaml")["state"] == "failed"
    assert not (run / "outputs").exists()
    assert not tuple(run.glob(".outputs.*.staging"))
    assert not (run.parent / f".{run.name}.claim").exists()


def _reattest_source_run(run_root: Path, mutate: Callable[[dict[str, object]], None]) -> None:
    manifest = load_yaml(run_root / "run-manifest.yaml")
    mutate(manifest)
    manifest["plan_identity"] = build_plan_identity(
        manifest,
        execute_script=(run_root / "execute.sh").read_bytes(),
    )
    write_yaml(run_root / "run-manifest.yaml", manifest)
    receipt_path = run_root / "outputs" / "transaction-manifest.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["plan_identity"] = {
        "schema_version": manifest["plan_identity"]["schema_version"],
        "sha256": manifest["plan_identity"]["sha256"],
    }
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=True, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    status = load_yaml(run_root / "status.yaml")
    status["transaction_manifest_sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    write_yaml(run_root / "status.yaml", status)


def test_staged_scientific_output_hard_link_is_rejected_without_touching_source(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside.json"
    outside_bytes = b'{"value":1}\n'
    outside.write_bytes(outside_bytes)
    run_root = tmp_path / "run"
    run_root.mkdir()
    staging = transaction.create_owned_staging(run_root)
    os.link(outside, staging.path / "result.json")

    with pytest.raises(
        transaction.TabularOutputTransactionError,
        match="hard-linked files",
    ):
        transaction.validate_staged_outputs(
            staging,
            (transaction.OutputSpec("result", "result.json", "json"),),
        )

    assert outside.read_bytes() == outside_bytes
    assert outside.stat().st_nlink == 2


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("point,change", [
    ("running", "status"), ("running", "script"), ("running", "job"),
    ("running", "lost rename"), ("running", "interrupted rename"),
    ("succeeded", "temporary"), ("succeeded", "temporary link"),
    ("succeeded", "features"), ("succeeded", "receipt"), ("succeeded", "table"),
    ("succeeded", "manifest"), ("succeeded", "status"), ("succeeded", "job"),
    ("succeeded", "claim"), ("succeeded", "logs"),
    ("directory", "status"), ("directory", "job"), ("directory", "features"),
    ("directory", "table"), ("directory", "claim"),
    ("failed", "status"), ("failed", "interrupted rename"), ("interrupt", "status"),
])
def test_local_status_handoff(tmp_path, monkeypatch, previous, point, change):
    _, _, table = _write_workspace(tmp_path)
    options = dict(workspace_root=tmp_path, artifact_root=tmp_path / "artifacts")
    root = tmp_path / "artifacts/runs/check"
    status = root / "status.yaml"
    claim = root.parent / ".check.claim"
    if previous:
        assert _run_cli(_preprocess_args(root.name, execute=False), **options)[0] == 0
    fired = False
    sync, replace = os.fsync, os.replace

    def after_sync(fd):
        nonlocal fired
        sync(fd)
        if fired or not status.exists() or "rename" in change:
            return
        if point == "directory":
            if not os.path.samestat(os.fstat(fd), root.stat()) or load_yaml(status)["state"] != "succeeded":
                return
        else:
            staged = next(root.glob(".status.*.tmp"), None)
            expected = "failed" if point == "interrupt" else point
            if staged is None or load_yaml(staged)["state"] != expected:
                return
        fired = True
        if change == "temporary":
            staged.write_bytes(staged.read_bytes().replace(b"succeeded", b"submitted"))
        elif change == "temporary link":
            staged.unlink()
            staged.symlink_to(status)
        elif change == "claim":
            (claim / "other").touch()
        elif change == "logs":
            (root / "logs" / "other").touch()
        elif change == "script":
            script = root / "execute.sh"
            copy = tmp_path / "copy"
            copy.write_bytes(script.read_bytes())
            copy.replace(script)
        else:
            path = {
                "status": status, "job": root.parent / ".check.job", "manifest": root / "run-manifest.yaml",
                "features": root / "outputs/features.tsv", "receipt": root / "outputs/transaction-manifest.json",
                "table": table,
            }[change]
            path.write_text("foreign")

    def after_replace(src, dest):
        nonlocal fired
        replace(src, dest)
        if dest == status and not fired and "rename" in change and load_yaml(status)["state"] == point:
            fired = True
            if change == "interrupted rename":
                raise KeyboardInterrupt
            raise OSError("lost acknowledgement")

    def launch(command, **kwargs):
        if point == "interrupt":
            raise KeyboardInterrupt
        if point == "failed":
            return subprocess.CompletedProcess(command, 7)
        return _mocked_success(command, **kwargs)

    monkeypatch.setattr(os, "fsync", after_sync)
    monkeypatch.setattr(os, "replace", after_replace)
    monkeypatch.setattr(core_cli.shutil, "which", lambda _: "/bin/bash")
    with mock.patch.object(core_cli.subprocess, "run", side_effect=launch) as process:
        code, output = _run_cli(_preprocess_args(root.name, execute=True), **options)
    assert fired
    assert code == (130 if point == "interrupt" or change == "interrupted rename" else 1), output
    if point == "running":
        process.assert_not_called()
    if change == "status":
        assert status.read_text() == "foreign"
    elif point == "failed" and "rename" in change:
        assert load_yaml(status)["state"] == "failed"
    elif point != "directory":
        assert load_yaml(status)["state"] in {"planned", "running"}
    if change == "temporary link":
        assert next(root.glob(".status.*.tmp")).is_symlink()
    if point != "running" or "rename" in change:
        assert claim.is_dir() and str(claim) in output


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("state", ["running", "failed", "succeeded", "interrupted"])
@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_unverified_status_temporary_is_closed_and_preserved(tmp_path, monkeypatch, previous, state, failure):
    monkeypatch.setattr(core_cli, "_load_default_hpc_settings", lambda: None)
    monkeypatch.setattr(core_cli, "apply_hpc_target_defaults", lambda **kwargs: None)
    monkeypatch.setattr("research_platform.core.config.apply_hpc_target_defaults", lambda **kwargs: None)
    monkeypatch.setattr(subprocess, "Popen", mock.Mock(side_effect=AssertionError))
    _write_workspace(tmp_path)
    options = dict(workspace_root=tmp_path, artifact_root=tmp_path / "artifacts")
    root = tmp_path / "artifacts/runs/check"
    if previous:
        assert _run_cli(_preprocess_args(root.name, execute=False), **options)[0] == 0
    fstat = os.fstat
    interrupted = []

    def inspect(fd):
        info = fstat(fd)
        path = next(root.glob(".status.*.tmp"), None)
        if path and not interrupted and os.path.samestat(info, path.lstat()):
            if (state == "running") == (load_yaml(root / "status.yaml")["state"] == "planned"):
                interrupted.append((fd, path))
                raise failure("cannot inspect status")
        return info

    def launch(command, **kwargs):
        if state == "interrupted":
            raise KeyboardInterrupt
        if state == "failed":
            return subprocess.CompletedProcess(command, 7)
        return _mocked_success(command, **kwargs)

    monkeypatch.setattr(os, "fstat", inspect)
    monkeypatch.setattr(core_cli.shutil, "which", lambda _: "/bin/bash")
    with mock.patch.object(core_cli.subprocess, "run", side_effect=launch) as process:
        code, output = _run_cli(_preprocess_args(root.name, execute=True), **options)
    [(fd, path)] = interrupted
    try:
        fstat(fd)
    except OSError:
        pass
    else:
        os.close(fd)
        pytest.fail("The status temporary descriptor was left open")
    assert code == (130 if failure is KeyboardInterrupt or state == "interrupted" else 1), output
    assert process.call_count == int(state != "running")
    recovery = json.loads(output)
    assert path.read_bytes() == b""
    if state in ("succeeded", "interrupted"):
        assert str(path) in recovery["recovery_paths"]
    else:
        assert str(path) == recovery["recovery_path"]
    assert (root.parent / ".check.claim").is_dir()
    assert (root / "outputs").exists() == (state == "succeeded")
    assert load_yaml(root / "status.yaml")["state"] == ("planned" if state == "running" else "running")


@pytest.mark.parametrize("defect", ["job", "attempt", "extra", "timestamp", "malformed", "linked"])
def test_planned_status_rejects_conflicting_local_controls(tmp_path, defect):
    _write_workspace(tmp_path)
    options = dict(workspace_root=tmp_path, artifact_root=tmp_path / "artifacts")
    root = tmp_path / "artifacts/runs/check"
    assert _run_cli(_preprocess_args(root.name, execute=False), **options)[0] == 0
    status = root / "status.yaml"
    if defect == "attempt":
        (root.parent / ".check.job").symlink_to("missing")
    elif defect == "linked":
        os.link(status, tmp_path / "other")
    else:
        changed = {
            "job": {"job_id": "819"}, "extra": {"transaction_manifest_sha256": "a" * 64},
            "timestamp": {"last_updated": " "}, "malformed": {"last_updated": "unknown"},
        }
        write_yaml(status, load_yaml(status) | changed[defect])
    previous = status.read_bytes()
    with mock.patch.object(core_cli.subprocess, "run", side_effect=_mocked_success) as process:
        assert _run_cli(_preprocess_args(root.name, execute=True), **options)[0] == 1
    process.assert_not_called()
    assert status.read_bytes() == previous
    assert not (root.parent / ".check.claim").exists()


@pytest.mark.parametrize("point", ["child", "temporary", "return"])
@pytest.mark.parametrize("change", ["claim", "job", "status.yaml", "outputs/model.json"])
def test_evaluation_status_still_requires_training_evidence(tmp_path, monkeypatch, point, change):
    _write_workspace(tmp_path)
    options = dict(workspace_root=tmp_path, artifact_root=tmp_path / "artifacts")
    training = _plan_and_execute_train(run_id="training", **options)
    root = training.parent / "evaluation"
    sync, write = os.fsync, core_cli._write_tabular_terminal_status

    def change_training():
        if change in ("claim", "job"):
            (training.parent / f".training.{change}").mkdir()
        else:
            (training / change).write_text("foreign")

    def after_child(command, **kwargs):
        reply = _mocked_success(command, **kwargs)
        if point == "child":
            change_training()
        return reply

    def after_sync(fd):
        sync(fd)
        if point == "temporary" and (root / "outputs").exists() and next(root.glob(".status.*.tmp"), None):
            change_training()

    def after_write(**kwargs):
        write(**kwargs)
        if point == "return" and kwargs["state"] == "succeeded":
            change_training()

    monkeypatch.setattr(os, "fsync", after_sync)
    monkeypatch.setattr(core_cli, "_write_tabular_terminal_status", after_write)
    monkeypatch.setattr(core_cli.shutil, "which", lambda _: "/bin/bash")
    with mock.patch.object(core_cli.subprocess, "run", side_effect=after_child):
        code, output = _run_cli([
            "run", "local", "evaluate", "model", "--project", "test-tabular", "--input-run", "training",
            "--run-id", "evaluation", "--execute",
        ], **options)
    assert code == 1, output
    assert load_yaml(root / "status.yaml")["state"] == {
        "child": "failed", "temporary": "running", "return": "succeeded",
    }[point]
    assert (root.parent / ".evaluation.claim").is_dir() == (point != "child")
    assert (root / "outputs").exists() == (point != "child")
    if point != "child":
        assert "recovery" in output


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("boundary", ["running", "launch", "promotion"])
def test_local_status_change_during_source_check(tmp_path, monkeypatch, previous, boundary):
    _write_workspace(tmp_path)
    options = dict(workspace_root=tmp_path, artifact_root=tmp_path / "artifacts")
    root = tmp_path / "artifacts/runs/check"
    status = root / "status.yaml"
    if previous:
        assert _run_cli(_preprocess_args(root.name, execute=False), **options)[0] == 0
    check = core_cli._revalidate_tabular_source_inputs

    def check_then_change(**kwargs):
        check(**kwargs)
        if not (root.parent / ".check.claim").exists():
            return
        staging = next(root.glob(".outputs.*.staging"), None)
        if (boundary == "running" and not staging) or (
            staging and (boundary == "launch" or (staging / "transaction-manifest.json").exists())
        ):
            status.write_bytes(b"foreign")

    monkeypatch.setattr(core_cli, "_revalidate_tabular_source_inputs", check_then_change)
    monkeypatch.setattr(core_cli.shutil, "which", lambda _: "/bin/bash")
    with mock.patch.object(core_cli.subprocess, "run", side_effect=_mocked_success) as process:
        code, output = _run_cli(_preprocess_args(root.name, execute=True), **options)
    assert code == 1, output
    assert process.call_count == int(boundary == "promotion")
    assert status.read_bytes() == b"foreign"
    assert not (root / "outputs").exists()


@pytest.mark.parametrize("defect", ["bool", "float", "missing", "wrong", "mutated", "environment", "timeout", "signal"])
def test_invalid_local_process_result_cannot_commit(tmp_path, defect):
    _write_workspace(tmp_path)
    root = tmp_path / "artifacts/runs/check"

    def launch(command, **kwargs):
        _write_mock_outputs(kwargs)
        args = command.copy()
        if defect == "missing":
            return None
        if defect == "timeout":
            raise subprocess.TimeoutExpired(command, 1)
        if defect == "environment":
            kwargs["env"].pop("RP_TABULAR_OUTPUT_ROOT")
        if defect == "mutated":
            command.clear()
        if defect == "wrong":
            args.clear()
        return subprocess.CompletedProcess(args, {"bool": False, "float": 0.0, "signal": -9}.get(defect, 0))

    with mock.patch.object(core_cli.subprocess, "run", side_effect=launch), mock.patch.object(
        core_cli.shutil, "which", return_value="/bin/bash",
    ):
        code, output = _run_cli(
            _preprocess_args(root.name, execute=True), workspace_root=tmp_path, artifact_root=tmp_path / "artifacts",
        )
    assert code == 1 and output
    assert load_yaml(root / "status.yaml")["state"] == "failed"
    assert not (root / "outputs").exists() and not list(root.glob(".outputs.*.staging"))
    assert not (root.parent / ".check.claim").exists()


def test_running_status_parent_fsync_failure_retains_claim_and_reports_uncertainty(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _write_workspace(workspace_root)
    run_id = "running-status-uncertain"
    assert _run_cli(
        _preprocess_args(run_id, execute=False),
        workspace_root=workspace_root,
        artifact_root=artifact_root,
    )[0] == 0
    original_writer = core_cli._write_tabular_status_atomic
    original_fsync = os.fsync

    def status_writer(*, status: dict[str, object], **kwargs) -> None:
        if status.get("state") != "running":
            original_writer(status=status, **kwargs)
            return

        def fail_directory_sync(descriptor: int) -> None:
            if stat.S_ISDIR(os.fstat(descriptor).st_mode):
                raise OSError("injected parent fsync failure")
            original_fsync(descriptor)

        with mock.patch.object(core_cli.os, "fsync", side_effect=fail_directory_sync):
            original_writer(status=status, **kwargs)

    with mock.patch.object(core_cli, "_write_tabular_status_atomic", side_effect=status_writer), mock.patch(
        "research_platform.core.cli.subprocess.run",
        side_effect=AssertionError("uncertain running status must prevent launch"),
    ) as process_mock:
        code, output = _run_cli(
            _preprocess_args(run_id, execute=True),
            workspace_root=workspace_root,
            artifact_root=artifact_root,
        )

    claim = artifact_root / "runs" / f".{run_id}.claim"
    assert code != 0
    assert "uncertain" in output.lower()
    assert claim.is_dir()
    assert not (artifact_root / "runs" / run_id / "outputs").exists()
    process_mock.assert_not_called()


def test_status_replace_and_owned_temporary_cleanup_failure_reports_exact_recovery_path(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _write_workspace(workspace_root)
    run_id = "status-temporary-recovery"
    assert _run_cli(
        _preprocess_args(run_id, execute=False),
        workspace_root=workspace_root,
        artifact_root=artifact_root,
    )[0] == 0
    run_root = artifact_root / "runs" / run_id
    original_unlink = Path.unlink

    def reject_owned_status_temporary(path: Path, *args: object, **kwargs: object) -> None:
        if (
            path.parent == run_root
            and path.name.startswith(".status.")
            and path.name.endswith(".tmp")
        ):
            raise OSError("injected owned status-temporary cleanup failure")
        original_unlink(path, *args, **kwargs)

    with mock.patch.object(
        core_cli.os,
        "replace",
        side_effect=OSError("injected status replacement failure"),
    ), mock.patch.object(
        Path,
        "unlink",
        new=reject_owned_status_temporary,
    ), mock.patch(
        "research_platform.core.cli.subprocess.run",
        side_effect=AssertionError("uncertain status temporary must prevent launch"),
    ) as process_mock:
        code, output = _run_cli(
            _preprocess_args(run_id, execute=True),
            workspace_root=workspace_root,
            artifact_root=artifact_root,
        )

    temporary_paths = tuple(run_root.glob(".status.*.tmp"))
    assert code != 0
    assert len(temporary_paths) == 1
    assert str(temporary_paths[0]) in output
    assert "recovery" in output.lower()
    assert load_yaml(run_root / "status.yaml")["state"] == "planned"
    assert (artifact_root / "runs" / f".{run_id}.claim").is_dir()
    assert not (run_root / "outputs").exists()
    assert not tuple(run_root.glob(".outputs.*.staging"))
    process_mock.assert_not_called()


def test_success_status_parent_fsync_failure_retains_claim_and_reports_uncertainty(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _write_workspace(workspace_root)
    run_id = "success-status-uncertain"
    assert _run_cli(
        _preprocess_args(run_id, execute=False),
        workspace_root=workspace_root,
        artifact_root=artifact_root,
    )[0] == 0
    original_writer = core_cli._write_tabular_status_atomic
    original_fsync = os.fsync

    def status_writer(*, status: dict[str, object], **kwargs) -> None:
        if status.get("state") != "succeeded":
            original_writer(status=status, **kwargs)
            return

        def fail_directory_sync(descriptor: int) -> None:
            if stat.S_ISDIR(os.fstat(descriptor).st_mode):
                raise OSError("injected parent fsync failure")
            original_fsync(descriptor)

        with mock.patch.object(core_cli.os, "fsync", side_effect=fail_directory_sync):
            original_writer(status=status, **kwargs)

    with mock.patch.object(core_cli, "_write_tabular_status_atomic", side_effect=status_writer), mock.patch(
        "research_platform.core.cli.shutil.which", return_value="/bin/bash"
    ), mock.patch("research_platform.core.cli.subprocess.run", side_effect=_mocked_success):
        code, output = _run_cli(
            _preprocess_args(run_id, execute=True),
            workspace_root=workspace_root,
            artifact_root=artifact_root,
        )

    run_root = artifact_root / "runs" / run_id
    assert code != 0
    assert "uncertain" in output.lower()
    assert (artifact_root / "runs" / f".{run_id}.claim").is_dir()
    assert (run_root / "outputs" / "transaction-manifest.json").is_file()


def test_post_rename_parent_close_failure_preserves_committed_outputs_and_claim(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _write_workspace(workspace_root)
    run_id = "promotion-parent-close-uncertain"
    assert _run_cli(
        _preprocess_args(run_id, execute=False),
        workspace_root=workspace_root,
        artifact_root=artifact_root,
    )[0] == 0
    run_root = artifact_root / "runs" / run_id
    final_root = run_root / "outputs"
    original_rename = transaction._atomic_no_replace_directory
    original_close = os.close
    rename_completed = False
    close_failure_injected = False

    def rename_then_mark(source: Path, destination: Path) -> None:
        nonlocal rename_completed
        original_rename(source, destination)
        rename_completed = True

    def fail_first_directory_close_after_rename(descriptor: int) -> None:
        nonlocal close_failure_injected
        is_directory = stat.S_ISDIR(os.fstat(descriptor).st_mode)
        if rename_completed and is_directory and not close_failure_injected:
            close_failure_injected = True
            original_close(descriptor)
            raise OSError("injected post-rename parent descriptor close failure")
        original_close(descriptor)

    with mock.patch.object(
        transaction,
        "_atomic_no_replace_directory",
        side_effect=rename_then_mark,
    ), mock.patch.object(
        transaction.os,
        "close",
        side_effect=fail_first_directory_close_after_rename,
    ), mock.patch(
        "research_platform.core.cli.shutil.which",
        return_value="/bin/bash",
    ), mock.patch(
        "research_platform.core.cli.subprocess.run",
        side_effect=_mocked_success,
    ) as process_mock:
        code, output = _run_cli(
            _preprocess_args(run_id, execute=True),
            workspace_root=workspace_root,
            artifact_root=artifact_root,
        )

    assert close_failure_injected
    assert code != 0
    assert "committed or uncertain" in output.lower()
    assert str(final_root) in output
    assert load_yaml(run_root / "status.yaml")["state"] == "running"
    assert (artifact_root / "runs" / f".{run_id}.claim").is_dir()
    assert {path.name for path in final_root.iterdir()} == {
        "split.json",
        "prep.json",
        "features.tsv",
        "transaction-manifest.json",
    }
    assert not tuple(run_root.glob(".outputs.*.staging"))
    process_mock.assert_called_once()


def test_source_is_revalidated_immediately_before_subprocess(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _, _, table_path = _write_workspace(workspace_root)
    run_id = "source-before-launch"
    assert _run_cli(
        _preprocess_args(run_id, execute=False),
        workspace_root=workspace_root,
        artifact_root=artifact_root,
    )[0] == 0

    def mutate_during_lookup(_: str) -> str:
        table_path.write_bytes(table_path.read_bytes() + b"record-005\t5\t0\n")
        return "/bin/bash"

    with mock.patch("research_platform.core.cli.shutil.which", side_effect=mutate_during_lookup), mock.patch(
        "research_platform.core.cli.subprocess.run",
        side_effect=AssertionError("source drift immediately before launch must prevent execution"),
    ) as process_mock:
        code, output = _run_cli(
            _preprocess_args(run_id, execute=True),
            workspace_root=workspace_root,
            artifact_root=artifact_root,
        )

    run_root = artifact_root / "runs" / run_id
    assert code != 0
    assert "changed after planning" in output.lower()
    assert load_yaml(run_root / "status.yaml")["state"] == "failed"
    assert not (run_root / "outputs").exists()
    assert not tuple(run_root.glob(".outputs.*.staging"))
    process_mock.assert_not_called()


def test_replaced_reviewed_script_cannot_supply_unreviewed_execution_bytes(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _write_workspace(workspace_root)
    run_id = "reviewed-script-replaced"
    assert _run_cli(
        _preprocess_args(run_id, execute=False),
        workspace_root=workspace_root,
        artifact_root=artifact_root,
    )[0] == 0
    acquire = core_cli.acquire_execution_claim
    replaced = False

    def claim_then_replace(*args):
        nonlocal replaced
        result = acquire(*args)
        replaced = True
        run_root = artifact_root / "runs" / run_id
        replacement = run_root / ".unreviewed-execute.sh"
        replacement.write_bytes(b"#!/usr/bin/env bash\nexit 77\n")
        os.replace(replacement, run_root / "execute.sh")
        return result

    with mock.patch.object(core_cli, "acquire_execution_claim", side_effect=claim_then_replace), mock.patch(
        "research_platform.core.cli.shutil.which", return_value="/bin/bash"
    ), mock.patch(
        "research_platform.core.cli.subprocess.run",
        side_effect=AssertionError("unreviewed script bytes must never be launched"),
    ) as process_mock:
        code, output = _run_cli(
            _preprocess_args(run_id, execute=True),
            workspace_root=workspace_root,
            artifact_root=artifact_root,
        )

    assert replaced
    assert code != 0
    assert "reviewed" in output.lower() or "script" in output.lower()
    assert not (artifact_root / "runs" / run_id / "outputs").exists()
    process_mock.assert_not_called()


def test_unreviewed_split_strategy_is_rejected_without_output_or_claim_residue(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _write_workspace(workspace_root)
    run_id = "wrong-split-strategy"
    assert _run_cli(
        _preprocess_args(run_id, execute=False),
        workspace_root=workspace_root,
        artifact_root=artifact_root,
    )[0] == 0

    def write_unreviewed_split(
        command: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[list[str]]:
        output_root = _write_mock_outputs(kwargs)
        split_path = output_root / "split.json"
        split = json.loads(split_path.read_text(encoding="utf-8"))
        split["split_strategy"] = "random"
        split_path.write_text(
            json.dumps(split, ensure_ascii=True, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return subprocess.CompletedProcess(command, 0)

    with mock.patch(
        "research_platform.core.cli.shutil.which",
        return_value="/bin/bash",
    ), mock.patch(
        "research_platform.core.cli.subprocess.run",
        side_effect=write_unreviewed_split,
    ) as process_mock:
        code, output = _run_cli(
            _preprocess_args(run_id, execute=True),
            workspace_root=workspace_root,
            artifact_root=artifact_root,
        )

    run_root = artifact_root / "runs" / run_id
    assert code != 0
    assert "split output conflicts" in output.lower()
    assert load_yaml(run_root / "status.yaml")["state"] == "failed"
    assert not (run_root / "outputs").exists()
    assert not tuple(run_root.glob(".outputs.*.staging"))
    assert not (artifact_root / "runs" / f".{run_id}.claim").exists()
    process_mock.assert_called_once()


@pytest.mark.parametrize("mutation", ["none", "stats", "feature"])
def test_publication_preserves_quoted_text_and_rejects_wrong_preparation(tmp_path: Path, mutation: str) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _, _, table_path = _write_workspace(workspace_root)
    with table_path.open(encoding="utf-8", newline="") as stream:
        source = list(csv.reader(stream, delimiter="\t"))
    with table_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow([*source[0], "note"])
        writer.writerow([*source[1], "record\né\u2028\u0085"])
        writer.writerows([*row, ""] for row in source[2:])
    run_id = f"prepared-{mutation}"

    def stage(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[list[str]]:
        root = _write_mock_outputs(kwargs)
        if mutation == "stats":
            path = root / "prep.json"
            plan = json.loads(path.read_text(encoding="utf-8"))
            plan["statistics"]["feature_a"]["mean"] += 0.5
            path.write_text(json.dumps(plan), encoding="utf-8")
        elif mutation == "feature":
            path = root / "features.tsv"
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle, delimiter="\t"))
            rows[1][rows[0].index("feature_a")] = "99"
            with path.open("w", encoding="utf-8", newline="") as handle:
                csv.writer(handle, delimiter="\t").writerows(rows)
        return subprocess.CompletedProcess(command, 0)

    with mock.patch("research_platform.core.cli.shutil.which", return_value="/bin/bash"), mock.patch(
        "research_platform.core.cli.subprocess.run", side_effect=stage
    ) as process:
        code, output = _run_cli(
            _preprocess_args(run_id, execute=True), workspace_root=workspace_root, artifact_root=artifact_root
        )
    process.assert_called_once()
    run = artifact_root / "runs" / run_id
    assert (code == 0) == (mutation == "none"), output
    assert (run / "outputs").exists() == (mutation == "none")
    if mutation == "none":
        with (run / "outputs" / "features.tsv").open(encoding="utf-8", newline="") as stream:
            first = next(csv.DictReader(stream, delimiter="\t"))
        assert first["record_id"] == "record-001"
        assert first["note"] == "record\né\u2028\u0085"
    assert not tuple(run.glob(".outputs.*.staging"))


@pytest.mark.parametrize("mutation_point", ("after_contract", "after_seal"))
def test_source_mutation_around_sealing_prevents_promotion(
    tmp_path: Path,
    mutation_point: str,
) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _, _, table_path = _write_workspace(workspace_root)
    run_id = f"source-{mutation_point}"
    assert _run_cli(
        _preprocess_args(run_id, execute=False),
        workspace_root=workspace_root,
        artifact_root=artifact_root,
    )[0] == 0

    patch_target: str
    original: Callable[..., object]
    if mutation_point == "after_contract":
        patch_target = "_validate_tabular_scientific_contract"
        original = core_cli._validate_tabular_scientific_contract
    else:
        patch_target = "seal_tabular_staged_transaction"
        original = core_cli.seal_tabular_staged_transaction

    def mutate_after(*args: object, **kwargs: object):
        result = original(*args, **kwargs)
        table_path.write_bytes(table_path.read_bytes() + b"record-005\t5\t0\n")
        return result

    with mock.patch.object(core_cli, patch_target, side_effect=mutate_after), mock.patch(
        "research_platform.core.cli.shutil.which", return_value="/bin/bash"
    ), mock.patch("research_platform.core.cli.subprocess.run", side_effect=_mocked_success):
        code, output = _run_cli(
            _preprocess_args(run_id, execute=True),
            workspace_root=workspace_root,
            artifact_root=artifact_root,
        )

    run_root = artifact_root / "runs" / run_id
    assert code != 0
    assert "changed after planning" in output.lower()
    assert load_yaml(run_root / "status.yaml")["state"] == "failed"
    assert not (run_root / "outputs").exists()
    assert not tuple(run_root.glob(".outputs.*.staging"))


def test_source_mutation_after_sealed_validation_is_rechecked_before_promotion(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _, _, table_path = _write_workspace(workspace_root)
    run_id = "source-after-sealed-validation"
    assert _run_cli(
        _preprocess_args(run_id, execute=False),
        workspace_root=workspace_root,
        artifact_root=artifact_root,
    )[0] == 0
    original_validator = core_cli.validate_sealed_tabular_transaction

    def validate_then_mutate(*args: object, **kwargs: object):
        result = original_validator(*args, **kwargs)
        table_path.write_bytes(table_path.read_bytes() + b"record-005\t5\t0\n")
        return result

    with mock.patch.object(
        core_cli,
        "validate_sealed_tabular_transaction",
        side_effect=validate_then_mutate,
    ), mock.patch(
        "research_platform.core.cli.shutil.which",
        return_value="/bin/bash",
    ), mock.patch(
        "research_platform.core.cli.subprocess.run",
        side_effect=_mocked_success,
    ) as process_mock:
        code, output = _run_cli(
            _preprocess_args(run_id, execute=True),
            workspace_root=workspace_root,
            artifact_root=artifact_root,
        )

    run_root = artifact_root / "runs" / run_id
    assert code != 0
    assert "changed after planning" in output.lower()
    assert load_yaml(run_root / "status.yaml")["state"] == "failed"
    assert not (run_root / "outputs").exists()
    assert not tuple(run_root.glob(".outputs.*.staging"))
    assert not (artifact_root / "runs" / f".{run_id}.claim").exists()
    process_mock.assert_called_once()


def test_staging_creation_cleanup_failure_reports_recovery_path_and_retains_claim(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _write_workspace(workspace_root)
    run_id = "staging-create-recovery"
    assert _run_cli(
        _preprocess_args(run_id, execute=False),
        workspace_root=workspace_root,
        artifact_root=artifact_root,
    )[0] == 0

    with mock.patch.object(
        transaction,
        "_fsync_directory",
        side_effect=OSError("injected staging parent sync failure"),
    ), mock.patch.object(
        transaction.shutil,
        "rmtree",
        side_effect=OSError("injected staging cleanup failure"),
    ), mock.patch(
        "research_platform.core.cli.subprocess.run",
        side_effect=AssertionError("failed staging creation must prevent launch"),
    ) as process_mock:
        code, output = _run_cli(
            _preprocess_args(run_id, execute=True),
            workspace_root=workspace_root,
            artifact_root=artifact_root,
        )

    run_root = artifact_root / "runs" / run_id
    residue = tuple(run_root.glob(".outputs.*.staging"))
    assert code != 0
    assert len(residue) == 1
    assert str(residue[0]) in output
    assert "recovery" in output.lower()
    assert (artifact_root / "runs" / f".{run_id}.claim").is_dir()
    assert not (run_root / "outputs").exists()
    process_mock.assert_not_called()


@pytest.mark.parametrize("point", [
    "rename", "parent_flush", "promotion_return", "final_check", "status_replace", "status_return",
    "before_release", "removed", "released",
])
def test_interrupt_after_rename_preserves_status_and_reports_existing_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str,
) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    _write_workspace(workspace)
    run = artifacts / "runs" / "interrupted"
    claim = run.parent / f".{run.name}.claim"
    outputs = run / "outputs"

    def interrupt_after(owner, name, condition):
        original = getattr(owner, name)

        def interrupted(*args, **kwargs):
            result = original(*args, **kwargs)
            if condition(*args, **kwargs):
                raise KeyboardInterrupt
            return result

        monkeypatch.setattr(owner, name, interrupted)

    if point == "rename":
        interrupt_after(transaction, "_atomic_no_replace_directory", lambda *_: True)
    elif point == "parent_flush":
        interrupt_after(transaction, "_fsync_directory", lambda path: path == run and outputs.exists())
    elif point == "promotion_return":
        interrupt_after(core_cli, "promote_tabular_staging_no_replace", lambda *_: True)
    elif point == "final_check":
        interrupt_after(core_cli, "validate_sealed_tabular_transaction", lambda stage, **_: stage.path == outputs)
    elif point == "status_replace":
        interrupt_after(os, "replace", lambda _, dest: dest == run / "status.yaml" and outputs.exists())
    elif point == "status_return":
        interrupt_after(core_cli, "_write_tabular_terminal_status", lambda **kw: kw["state"] == "succeeded")
    elif point == "before_release":
        monkeypatch.setattr(ExecutionClaim, "release", mock.Mock(side_effect=KeyboardInterrupt))
    elif point == "removed":
        interrupt_after(Path, "rmdir", lambda path: path == claim)
    else:
        interrupt_after(ExecutionClaim, "release", lambda *_: True)

    with mock.patch.object(core_cli.shutil, "which", return_value="/bin/bash"), mock.patch.object(
        core_cli.subprocess, "run", side_effect=_mocked_success,
    ):
        code, output = _run_cli(
            _preprocess_args(run.name, execute=True), workspace_root=workspace, artifact_root=artifacts,
        )

    assert code == 130, output
    status = load_yaml(run / "status.yaml")
    if point in {"rename", "parent_flush", "promotion_return", "final_check"}:
        assert status["state"] == "running"
    else:
        assert status["state"] == "succeeded"
        digest = hashlib.sha256((outputs / "transaction-manifest.json").read_bytes()).hexdigest()
        assert status["transaction_manifest_sha256"] == digest
    assert claim.is_dir() == (point not in {"removed", "released"})
    assert str(outputs) in output
    assert (str(claim) in output) == claim.is_dir()
    assert ".staging" not in output
    assert "last confirmed durable state" not in output


@pytest.mark.parametrize("failure,expected_code", [(BrokenPipeError, 1), (KeyboardInterrupt, 130)])
def test_result_delivery_failure_does_not_change_committed_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    failure: type[BaseException], expected_code: int,
) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    _write_workspace(workspace)
    run = artifacts / "runs" / "undelivered"
    writes = 0

    def fail_delivery(*args, **kwargs):
        nonlocal writes
        if kwargs.get("file") is sys.stderr:
            return print(*args, **kwargs)
        writes += 1
        if writes == 1:
            raise failure

    monkeypatch.setattr(core_cli, "print", fail_delivery, raising=False)
    with mock.patch.object(core_cli.shutil, "which", return_value="/bin/bash"), mock.patch.object(
        core_cli.subprocess, "run", side_effect=_mocked_success,
    ):
        code, output = _run_cli(
            _preprocess_args(run.name, execute=True), workspace_root=workspace, artifact_root=artifacts,
        )
    assert code == expected_code
    assert writes == 1 and output == ""
    assert str(run / "outputs") in capsys.readouterr().err
    assert not (run.parent / f".{run.name}.claim").exists()
    status = load_yaml(run / "status.yaml")
    assert status["state"] == "succeeded"
    receipt = (run / "outputs" / "transaction-manifest.json").read_bytes()
    assert status["transaction_manifest_sha256"] == hashlib.sha256(receipt).hexdigest()


@pytest.mark.parametrize(
    "interrupt_target",
    ("_validate_tabular_scientific_contract", "seal_tabular_staged_transaction"),
)
def test_keyboard_interrupt_outside_subprocess_retains_claim_and_staging(
    tmp_path: Path,
    interrupt_target: str,
) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _write_workspace(workspace_root)
    run_id = f"interrupt-{interrupt_target.removeprefix('_')[:24]}"
    assert _run_cli(
        _preprocess_args(run_id, execute=False),
        workspace_root=workspace_root,
        artifact_root=artifact_root,
    )[0] == 0

    with mock.patch.object(core_cli, interrupt_target, side_effect=KeyboardInterrupt), mock.patch(
        "research_platform.core.cli.shutil.which", return_value="/bin/bash"
    ), mock.patch("research_platform.core.cli.subprocess.run", side_effect=_mocked_success):
        code, output = _run_cli(
            _preprocess_args(run_id, execute=True),
            workspace_root=workspace_root,
            artifact_root=artifact_root,
        )

    run_root = artifact_root / "runs" / run_id
    residue = tuple(run_root.glob(".outputs.*.staging"))
    assert code == 130
    assert "recovery" in output.lower()
    assert len(residue) == 1
    assert str(residue[0]) in output
    assert (artifact_root / "runs" / f".{run_id}.claim").is_dir()
    assert not (run_root / "outputs").exists()


@pytest.mark.parametrize(
    "case",
    ("project_root", "batch_path", "batch_digest", "selected_row"),
)
def test_evaluation_requires_exact_project_and_batch_source_identity(
    tmp_path: Path,
    case: str,
) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    project_root, batch_path, _ = _write_workspace(workspace_root)
    source_root = _plan_and_execute_train(
        workspace_root=workspace_root,
        artifact_root=artifact_root,
        run_id=f"source-{case}",
    )

    if case == "batch_path":
        alternate = project_root / "manifests" / "alternate" / "default.tsv"
        alternate.parent.mkdir(parents=True)
        alternate.write_bytes(batch_path.read_bytes())

    def mutate(manifest: dict[str, object]) -> None:
        if case == "project_root":
            manifest["project"]["root"] = "project/other-tabular"  # type: ignore[index]
        elif case == "batch_path":
            manifest["batch"]["path"] = "project/test-tabular/manifests/alternate/default.tsv"  # type: ignore[index]
        elif case == "batch_digest":
            manifest["source_digests"]["batch_sha256"] = "0" * 64  # type: ignore[index]
        else:
            manifest["batch"]["selected_row"] = {  # type: ignore[index]
                "feature_table": "test-tabular/other.tsv",
                "target_column": "binary_target",
            }

    _reattest_source_run(source_root, mutate)
    evaluation_id = f"evaluate-{case}"
    args = [
        "run",
        "plan",
        "evaluate",
        "model",
        "--project",
        "test-tabular",
        "--input-run",
        f"source-{case}",
        "--run-id",
        evaluation_id,
    ]
    with mock.patch(
        "research_platform.core.cli.subprocess.run",
        side_effect=AssertionError("invalid upstream identity must not launch"),
    ) as process_mock:
        code, output = _run_cli(args, workspace_root=workspace_root, artifact_root=artifact_root)

    assert code != 0
    assert "input" in output.lower() or "training" in output.lower()
    assert not (artifact_root / "runs" / evaluation_id).exists()
    process_mock.assert_not_called()


@pytest.mark.parametrize("race_entry", ("claim", "staging"))
def test_evaluation_planning_rejects_source_recovery_race_after_transaction_validation(
    tmp_path: Path,
    race_entry: str,
) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _write_workspace(workspace_root)
    source_id = f"source-race-{race_entry}"
    source_root = _plan_and_execute_train(
        workspace_root=workspace_root,
        artifact_root=artifact_root,
        run_id=source_id,
    )
    evaluation_id = f"evaluate-race-{race_entry}"
    original_validator = core_cli.validate_committed_tabular_transaction
    injected_path: Path | None = None

    def validate_then_inject(*args: object, **kwargs: object):
        nonlocal injected_path
        result = original_validator(*args, **kwargs)
        if injected_path is None:
            if race_entry == "claim":
                injected_path = artifact_root / "runs" / f".{source_id}.claim"
            else:
                injected_path = source_root / ".outputs.race.staging"
            injected_path.mkdir()
        return result

    with mock.patch.object(
        core_cli,
        "validate_committed_tabular_transaction",
        side_effect=validate_then_inject,
    ), mock.patch(
        "research_platform.core.cli.subprocess.run",
        side_effect=AssertionError("a raced source recovery entry must prevent evaluation planning"),
    ) as process_mock:
        code, output = _run_cli(
            [
                "run",
                "plan",
                "evaluate",
                "model",
                "--project",
                "test-tabular",
                "--input-run",
                source_id,
                "--run-id",
                evaluation_id,
            ],
            workspace_root=workspace_root,
            artifact_root=artifact_root,
        )

    assert code != 0
    assert injected_path is not None and injected_path.is_dir()
    assert race_entry in output.lower() or "recovery" in output.lower()
    assert not (artifact_root / "runs" / evaluation_id).exists()
    process_mock.assert_not_called()


def _plan_slurm_evaluation(options):
    return _run_cli(
        ["run", "slurm", "evaluate", "model", "--project", "test-tabular", "--input-run", "training",
         "--run-id", "evaluate"], **options,
    )


@pytest.mark.parametrize("mode", ["plan", "local", "slurm"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_unchanged_training_plan_can_supply_evaluation(tmp_path, mode, dry_run):
    _write_workspace(tmp_path)
    options = dict(workspace_root=tmp_path, artifact_root=tmp_path / "artifacts")
    train = ["train", "model", "--project", "test-tabular", "--run-id", "training"]
    with mock.patch.object(core_cli.shutil, "which", return_value="/bin/bash"), mock.patch.object(
        core_cli.subprocess, "run", side_effect=_mocked_success,
    ) as process:
        code, output = _run_cli(["run", mode, *train] + (["--dry-run"] if dry_run else []), **options)
        assert code == 0, output
        if mode != "slurm":
            code, output = _run_cli(["run", "local", *train, "--execute"], **options)
            assert code == 0, output
        code, output = _plan_slurm_evaluation(options)
        assert code == 0, output
        assert process.call_count == int(mode != "slurm")


def _training_for_evaluation(tmp_path, source):
    root = tmp_path / "workspace"
    artifacts = root / "artifacts"
    _, batch, table = _write_workspace(root)
    options = dict(workspace_root=root, artifact_root=artifacts)
    training = artifacts / "runs/training"
    if source == "local":
        _plan_and_execute_train(**options, run_id="training")
    else:
        code, message = _run_cli(
            ["run", "slurm", "train", "model", "--project", "test-tabular", "--run-id", "training"], **options,
        )
        assert code == 0, message
    return training, batch, table, options


@pytest.mark.parametrize("source", ["local", "slurm"])
@pytest.mark.parametrize("change", [
    "claim", "status.yaml", "run-manifest.yaml", "execute.sh", "root", "table", "batch", "inventory", "output",
    "hardlink", "attempt",
])
@pytest.mark.parametrize("phase", ["validation", "evaluation"])
def test_evaluation_rechecks_training_evidence_after_validation(tmp_path, monkeypatch, source, change, phase):
    training, batch, table, options = _training_for_evaluation(tmp_path, source)
    if change == "hardlink":
        alias = tmp_path / "linked-table"
        alias.hardlink_to(table)
    method = "_render_tabular_plan"
    if phase == "validation" and source == "local":
        method = "validate_committed_tabular_transaction"
    original = getattr(core_cli, method)
    changed = False

    def change_during_check(*args, **kwargs):
        nonlocal changed
        result = original(*args, **kwargs)
        if changed or (phase == "evaluation" and kwargs.get("run_action") != "evaluate"):
            return result
        changed = True
        if change == "claim":
            (training.parent / ".training.claim").mkdir()
        elif change == "attempt":
            (training.parent / ".training.job").mkdir()
        elif change == "root":
            training.rename(training.parent / "moved")
            training.mkdir()
        elif change == "status.yaml":
            write_yaml(training / change, dict(load_yaml(training / change), state="failed"))
        elif change == "inventory":
            (training / "outputs/extra").touch()
        elif change == "hardlink":
            alias.write_bytes(alias.read_bytes() + b"\n")
        elif change in {"table", "batch"}:
            (table if change == "table" else batch).unlink()
        else:
            output = "outputs/model.json" if source == "local" else "submit.sbatch"
            path = training / (output if change == "output" else change)
            path.write_bytes(path.read_bytes() + b"\n")
        return result

    monkeypatch.setattr(core_cli, method, change_during_check)
    code, message = _plan_slurm_evaluation(options)
    assert changed and code != 0, message
    assert not (training.parent / "evaluate").exists()


@pytest.mark.parametrize(("source", "change"), [
    *((source, change) for source in ("local", "slurm")
      for change in ("job", "last_updated", "timestamp", "timezone", "extra", "submission_identity",
                     "attempt", "broken", "run-manifest.yaml", "status.yaml", "execute.sh")),
    ("local", "project"), ("local", "batch"), ("local", "omit"), ("local", "false"), ("local", "string"),
    ("slurm", "receipt"), ("slurm", "submit.sbatch"),
])
def test_evaluation_refuses_contradictory_or_linked_training_controls(tmp_path, source, change):
    training, _, _, options = _training_for_evaluation(tmp_path, source)
    status = training / "status.yaml"
    if change == "job":
        write_yaml(status, dict(load_yaml(status), job_id="7"))
    elif change == "last_updated":
        write_yaml(status, dict(load_yaml(status), last_updated=" "))
    elif change in {"timestamp", "timezone"}:
        value = "invalid-time" if change == "timestamp" else "2020-01-01T00:00:00"
        write_yaml(status, dict(load_yaml(status), last_updated=value))
    elif change == "extra":
        write_yaml(status, dict(load_yaml(status), scheduler_state="failed"))
    elif change == "attempt":
        (training.parent / ".training.job").mkdir()
    elif change == "broken":
        (training.parent / ".training.job").symlink_to("absent")
    elif change in {"submission_identity", "omit", "false", "string"}:
        path = training / "run-manifest.yaml"
        manifest = core_cli.parse_yaml(path.read_text(), resolve_env=False)
        if change == "submission_identity":
            manifest[change] = {}
        elif change == "omit":
            manifest["execution"].pop("dry_run")
        else:
            manifest["execution"]["dry_run"] = False if change == "false" else "yes"
        write_yaml(path, manifest)
    elif change == "receipt":
        write_yaml(status, dict(load_yaml(status), transaction_manifest_sha256="a" * 64))
    elif change in ("project", "batch"):
        path = training / "run-manifest.yaml"
        write_yaml(path, {**load_yaml(path), change: None})
    else:
        (tmp_path / "linked").hardlink_to(training / change)
    code, message = _plan_slurm_evaluation(options)
    assert code != 0, message
    assert not (training.parent / "evaluate").exists()


@pytest.mark.parametrize("source", ["local", "slurm"])
def test_evaluation_accepts_unchanged_hardlinked_raw_inputs(tmp_path, source):
    _, batch, table, options = _training_for_evaluation(tmp_path, source)
    (tmp_path / "batch").hardlink_to(batch)
    (tmp_path / "table").hardlink_to(table)
    code, message = _plan_slurm_evaluation(options)
    assert code == 0, message


def test_slurm_evaluation_pins_locally_committed_training_outputs(tmp_path: Path) -> None:
    from contextlib import chdir
    from research_platform.analysis.cli import main as analyze

    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _write_workspace(workspace_root)
    source_id = "source-for-slurm"
    train_root = _plan_and_execute_train(
        workspace_root=workspace_root,
        artifact_root=artifact_root,
        run_id=source_id,
    )
    run_id = "slurm-evaluation-plan"
    code, _ = _run_cli(
        [
            "run",
            "slurm",
            "evaluate",
            "model",
            "--project",
            "test-tabular",
            "--input-run",
            source_id,
            "--run-id",
            run_id,
        ],
        workspace_root=workspace_root,
        artifact_root=artifact_root,
    )

    assert code == 0
    run_root = artifact_root / "runs" / run_id
    manifest = load_yaml(run_root / "run-manifest.yaml")
    reviewed_script = (run_root / "execute.sh").read_text(encoding="utf-8")
    assert manifest["execution"]["mode"] == "slurm"
    assert "output_transaction" not in manifest
    assert (run_root / "outputs").is_dir()
    assert not any((run_root / "outputs").iterdir())
    assert "model evaluate" in reviewed_script
    assert str(workspace_root) not in reviewed_script
    assert manifest["input_run"]["transaction_manifest_sha256"] == load_yaml(
        train_root / "status.yaml"
    )["transaction_manifest_sha256"]
    command = manifest["plan"]["commands"][0][3:]
    with chdir(workspace_root):
        for name, filename in (("table", "features.tsv"), ("split", "split.json"), ("model", "model.json")):
            value = (train_root / "outputs" / filename).read_bytes()
            path = Path(command[command.index(f"--{name}") + 1])
            assert path == Path("remote/workspace/artifacts/runs") / source_id / "outputs" / filename
            assert f"--expected-{name}-sha256 {hashlib.sha256(value).hexdigest()}" in reviewed_script
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
        model = Path(command[command.index("--model") + 1])
        original = model.read_bytes()
        model.write_text(json.dumps(dict(json.loads(original), table_path="other-run/features.tsv")))
        assert analyze(command) == 1
        assert not Path(command[command.index("--output") + 1]).exists()
        model.write_bytes(original)
        assert analyze(command) == 0


def _statistics_command(root, *, mode="local", name="stats"):
    args = ["run", mode, "analysis", "tabular", "--project", "test-tabular",
            "--analysis", name, "--run-id", name]
    if mode == "local":
        args.append("--execute")
    return _run_cli(args, workspace_root=root, artifact_root=root / "artifacts")


@pytest.mark.parametrize("mode", ["plan", "local", "slurm"])
def test_statistics_managed_run_rendering(tmp_path: Path, mode: str) -> None:
    workspace = tmp_path.resolve() / "workspace with spaces"
    artifacts = workspace / "artifacts"
    _, _, table = _write_workspace(workspace)
    bootstrap = workspace / "ops/envs/dev/bootstrap.sh"
    bootstrap.parent.mkdir(parents=True)
    bootstrap.write_text("#!/usr/bin/env bash\ntrue\n", encoding="utf-8")
    run_id = "reviewed-correlation"
    args = ["run", mode, "analysis", "tabular", "--project", "test-tabular",
            "--analysis", "feature-correlation", "--run-id", run_id]
    if mode == "local":
        args.append("--dry-run")
    with mock.patch.object(core_cli.subprocess, "run") as process:
        code, output = _run_cli(args, workspace_root=workspace, artifact_root=artifacts)
    process.assert_not_called()
    assert code == 0, output

    remote = mode == "slurm"
    run = artifacts / "runs" / run_id
    local_ref = f"artifacts/runs/{run_id}"
    run_ref = f"remote/workspace/{local_ref}" if remote else local_ref
    report_ref = f"{run_ref}/outputs/feature-correlation.json"
    planned_report = report_ref if remote else "${RP_TABULAR_OUTPUT_ROOT}/feature-correlation.json"
    table_ref = table.relative_to(workspace).as_posix()
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    stats_command = [
        "python3", "-m", "research_platform.analysis.cli", "stats", "correlation",
        "--table", table_ref, "--x", "feature_a", "--y", "binary_target", "--method", "pearson",
        "--output", planned_report, "--expected-table-sha256", digest,
    ]
    command = ["bash", f"{run_ref}/execute.sh"]
    assert json.loads(output) == {"run_id": run_id, "manifest": str(run / "run-manifest.yaml"), "command": command}
    manifest = load_yaml(run / "run-manifest.yaml", resolve_env=False)
    assert manifest["workflow"] == {"action": "analysis", "target": "tabular"}
    assert manifest["plan"] == {"commands": [stats_command]}
    assert manifest["source_digests"] == {"input_table_sha256": digest}
    assert manifest["outputs"] == {"analysis_report": report_ref}
    assert manifest["execution"] == {
        "mode": mode, "dry_run": not remote, "cwd": ".", "command": command,
        "work_dir": f"{run_ref}/work", "output_dir": f"{run_ref}/outputs",
        "log_dir": f"{run_ref}/logs", "status_path": f"{run_ref}/status.yaml",
    }
    assert manifest["resources"] == {
        "cpus": 1, "ram_gb": 4, "threads": 1, "n_jobs": 1,
        "workload": "tabular_analysis", "preset": "legacy",
    }
    assert load_yaml(run / "status.yaml")["state"] == "planned"
    quoted_report = planned_report if remote else f'"{planned_report}"'
    shell_command = " ".join(quoted_report if part == planned_report else part for part in stats_command)
    assert (run / "execute.sh").read_text(encoding="utf-8") == (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        f"cd {shlex.quote('remote/workspace' if remote else str(workspace))}\n"
        'export PYTHONPATH="packages/research-analysis/src:packages/research-ml/src:'
        'packages/research-utils/src:${PYTHONPATH:-}"\n\n'
        f"{shell_command}\n"
    )
    if remote:
        assert "output_transaction" not in manifest
        assert manifest["hpc"]["remote_run_root"] == run_ref
        assert len(manifest["hpc"]["commands_sha256"]) == 64
        assert manifest["slurm"]["script_path"] == f"{local_ref}/submit.sbatch"
        job_command = manifest["slurm"]["jobspec"]["command"]
        assert job_command.startswith("cd remote/workspace; if [ -f .venv/bin/activate ]")
        assert "bash ops/envs/dev/bootstrap.sh" in job_command
        assert "; source .venv/bin/activate; command -v bash >/dev/null 2>&1" in job_command
        assert job_command.endswith(f"; bash {run_ref}/execute.sh")
        assert (run / "submit.sbatch").read_text(encoding="utf-8") == (
            "#!/usr/bin/env bash\n"
            f"#SBATCH --job-name=analysis-tabular-{run_id}\n"
            "#SBATCH --cpus-per-task=1\n#SBATCH --mem=4G\n#SBATCH --time=00:30:00\n"
            f"#SBATCH --output={run_ref}/logs/slurm.out\n#SBATCH --error={run_ref}/logs/slurm.err\n\n"
            f"{job_command}\n"
        )
        assert not list((run / "outputs").iterdir())
    else:
        assert manifest["output_transaction"]["outputs"] == [
            {"logical_name": "analysis_report", "relative_path": "feature-correlation.json", "content_type": "json"},
        ]
        assert "slurm" not in manifest
        assert not (run / "submit.sbatch").exists()
        assert not (run / "outputs").exists()


def test_statistics_managed_run_invalid_resources(tmp_path: Path) -> None:
    project, _, _ = _write_workspace(tmp_path)
    compute_path = project / "config/compute.yaml"
    compute = load_yaml(compute_path, resolve_env=False)
    compute["compute"]["slurm"]["mem"] = "invalid"
    write_yaml(compute_path, compute)
    with mock.patch.object(core_cli.subprocess, "run") as process:
        code, output = _statistics_command(tmp_path, mode="slurm", name="feature-correlation")
    process.assert_not_called()
    assert code != 0
    assert "Unsupported RAM value: invalid" in output
    assert not (tmp_path / "artifacts/runs/feature-correlation").exists()


@pytest.mark.parametrize("settings", [
    {"kind": "correlation", "x": "feature_a", "y": "unknown"},
    {"kind": "correlation", "x": "feature_a", "y": "binary_target", "method": None},
    {"kind": "correlation", "x": "feature_a", "y": "binary_target", "mehtod": "spearman"},
    {"kind": "summary_table", "columns": ["feature_a", "feature_a"]},
    {"kind": "summary_table", "columns": ["feature_a", " "]},
    {"kind": "summary_table", "columns": "feature_a,binary_target"},
    {"kind": "linear_model", "outcome": "feature_a", "predictors": ["feature_a"]},
    {"kind": "anova", "outcome": "feature_a", "predictors": ["binary_target", "record_id"]},
    {"kind": "anova", "outcome": "feature_a", "group": "record_id", "predictors": ["binary_target"]},
    {"kind": "anova", "outcome": "feature_a", "group": "feature_a"},
    {"kind": "grouped_summary", "outcome": "feature_a", "group": "record_id", "predictors": []},
    {"kind": "mixed_effects", "outcome": "feature_a", "group": "record_id"},
])
def test_statistics_plan_requires_unambiguous_settings(tmp_path, settings):
    project, _, table = _write_workspace(tmp_path)
    write_yaml(project / "config/analysis/stats.yaml", {"analysis": dict(settings, input_table=str(table))})
    code, message = _statistics_command(tmp_path, mode="plan")
    assert code and message
    if settings["kind"] == "mixed_effects":
        assert "grouped_summary" in message
    assert not (tmp_path / "artifacts/runs/stats").exists()


@pytest.mark.parametrize("mode", ["plan", "local", "submit"])
@pytest.mark.parametrize("path", ["a.tsv ", " a.tsv", "", 7])
def test_statistics_rejects_padded_and_nontext_paths_before_effects(tmp_path, path, mode):
    project, _, table = _write_workspace(tmp_path)
    (tmp_path / "a.tsv").write_bytes(table.read_bytes())
    (tmp_path / "a.tsv ").write_text("feature_a\n-9\n")
    config = {"kind": "summary_table", "columns": ["feature_a"], "input_table": path}
    write_yaml(project / "config/analysis/stats.yaml", {"analysis": config})
    with mock.patch.object(core_cli.subprocess, "run", return_value=subprocess.CompletedProcess([], 1)) as run:
        code, message = _statistics_command(tmp_path, mode=mode)
    assert code and "input_table" in message
    run.assert_not_called()
    assert not (tmp_path / "artifacts/runs/stats").exists()


@pytest.mark.parametrize("mode", ["slurm", "submit"])
def test_statistics_remote_plans_check_header_before_staging(tmp_path, mode):
    project, _, table = _write_workspace(tmp_path)
    config = {"kind": "summary_table", "columns": ["absent"], "input_table": str(table.relative_to(tmp_path))}
    write_yaml(project / "config/analysis/stats.yaml", {"analysis": config})
    code, message = _statistics_command(tmp_path, mode=mode)
    assert code and "absent" in message
    assert not (tmp_path / "artifacts/runs/stats").exists()


@pytest.mark.parametrize("settings, mutation", [
    ({"kind": "summary_table", "columns": ["μ", "-sensor", "a,b"]}, None),
    ({"kind": "summary_table", "columns": ["μ", "-sensor", "a,b"]}, "order"),
    ({"kind": "summary_table", "columns": ["μ"]}, "count"),
    ({"kind": "correlation", "x": "-sensor", "y": " x "}, None),
    ({"kind": "correlation", "x": "-sensor", "y": " x "}, "r"),
    ({"kind": "linear_model", "outcome": " x ", "predictors": ["-sensor"]}, "slope"),
    ({"kind": "grouped_summary", "outcome": "two words", "group": "a,b"}, None),
    ({"kind": "grouped_summary", "outcome": "two words", "group": "a,b"}, "mean"),
    ({"kind": "anova", "outcome": "two words", "predictors": ["a,b"]}, "f"),
])
def test_statistics_replay_checks_results_against_input(tmp_path, settings, mutation):
    from contextlib import chdir
    from research_platform.analysis.cli import main as analyze

    project, _, _ = _write_workspace(tmp_path)
    table = tmp_path / "study example.csv"
    table.write_text('μ,-sensor,"a,b",x, x ,two words\n1,2,007,3,1,1\n2,3,007,2,2,2\n3,4,7,1,3,5\n')
    config = dict(settings, input_table=table.name)
    write_yaml(project / "config/analysis/stats.yaml", {"analysis": config})
    run = tmp_path / "artifacts/runs/stats"

    def stage(command, **kwargs):
        manifest = load_yaml(run / "run-manifest.yaml")
        argv = manifest["plan"]["commands"][0][3:]
        path = Path(kwargs["env"]["RP_TABULAR_OUTPUT_ROOT"]) / "stats.json"
        argv[argv.index("--output") + 1] = str(path)
        with chdir(tmp_path), redirect_stdout(io.StringIO()):
            assert analyze(argv) == 0
        report = json.loads(path.read_text())
        if mutation == "order":
            report["columns"].reverse()
        elif mutation == "count":
            report["summaries"]["μ"]["n"] = 3.0
        elif mutation == "slope":
            report["coefficients"]["-sensor"] = -4.0
        elif mutation == "mean":
            report["groups"]["007"]["mean"] = 1.75
        elif mutation:
            report[mutation] = 0.25
        # JSON object order carries no scientific meaning.
        path.write_text(json.dumps(report, sort_keys=True))
        return subprocess.CompletedProcess(command, 0)

    with mock.patch.object(core_cli.shutil, "which", return_value="/bin/bash"), mock.patch.object(
        core_cli.subprocess, "run", side_effect=stage,
    ):
        code, message = _statistics_command(tmp_path)
    if mutation:
        assert code and "reviewed" in message
        assert load_yaml(run / "status.yaml")["state"] == "failed"
        assert not (run / "outputs").exists()
        return
    assert code == 0, message
    report = json.loads((run / "outputs/stats.json").read_text())
    if settings["kind"] == "correlation":
        assert report["r"] == pytest.approx(1)
        assert report["method"] == "pearson"
    elif settings["kind"] == "summary_table":
        assert report["columns"] == settings["columns"]
        assert report["summaries"]["μ"]["mean"] == 2
    else:
        assert report["groups"]["7"]["std"] is None
        assert report["groups"]["007"]["mean"] == 1.5


@pytest.mark.parametrize("answers, valid", [
    (["measure.tsv ", "stats", "correlation", "", "x", "y"], False),
    (["measure.tsv", "stats", "correlation", "", "x", ""], False),
    (["measure.tsv", "stats", "correlation", "", " x ", "y"], True),
    (["measure.tsv", "-sample", "correlation", "", "x", "y"], True),
    (["measure.tsv", "--help", "correlation", "", "x", "y"], True),
    (["measure.tsv", "transaction-manifest", "correlation", "", "x", "y"], False),
    (["measure.tsv", "Transaction-Manifest", "correlation", "", "x", "y"], False),
    (["measure.tsv", "TRANSACTION-MANIFEST", "correlation", "", "x", "y"], False),
    (["measure.tsv", "transaction-manifest-next", "correlation", "", "x", "y"], True),
    (["measure.tsv", "stats", "grouped_summary", "y", ""], False),
    (["measure.tsv", "stats", "grouped_summary", "y", "x"], True),
])
def test_statistics_onboarding_validates_before_writing(tmp_path, answers, valid):
    _write_workspace(tmp_path)
    (tmp_path / "measure.tsv").write_text(" x \tx\ty\n1\t3\t1\n2\t2\t2\n3\t1\t3\n")
    project = tmp_path / "project/synthetic"
    with mock.patch("builtins.input", side_effect=["tabular", "synthetic", *answers]), mock.patch.object(
        core_cli, "_load_default_hpc_settings",
    ) as defaults:
        code, output = _run_cli(["onboard", "analysis"], workspace_root=tmp_path, artifact_root=tmp_path / "artifacts")
    defaults.assert_not_called()
    if not valid:
        assert code and not project.exists()
        return
    assert code == 0 and "rp run plan analysis tabular" in output
    config = load_yaml(project / f"config/analysis/{answers[1]}.yaml")["analysis"]
    assert config.get("x", config.get("group")) == answers[-2 if "correlation" in answers else -1]
    code, message = _run_cli(
        output.splitlines()[-1].split()[1:], workspace_root=tmp_path, artifact_root=tmp_path / "artifacts",
    )
    assert code == 0, message


@pytest.mark.parametrize("name", ["transaction-manifest", "Transaction-Manifest", "TRANSACTION-MANIFEST"])
def test_statistics_plan_rejects_reserved_name_before_spec_lookup(tmp_path, name):
    _write_workspace(tmp_path)
    code, message = _statistics_command(tmp_path, mode="plan", name=name)
    assert code and "reserved" in message and name in message
    assert not (tmp_path / "artifacts/runs" / name).exists()


@pytest.mark.parametrize("case", ["misplaced", "absent", "empty", "padded", "column", "value", "fallback"])
def test_statistics_settings_expand_only_explicit_input_paths(tmp_path, monkeypatch, case):
    project, _, table = _write_workspace(tmp_path)
    (tmp_path / "input.tsv").write_bytes(table.read_bytes())
    (tmp_path / "input .tsv").write_bytes(table.read_bytes())
    monkeypatch.delenv("EXAMPLE_PATH", raising=False)
    config = {"kind": "correlation", "x": "feature_a", "y": "binary_target", "input_table": "input.tsv"}
    document = {"analysis": config}
    if case == "misplaced":
        document["method"] = "spearman"
    elif case == "column":
        monkeypatch.setenv("EXAMPLE_PATH", "feature_a")
        config["x"] = "${EXAMPLE_PATH}"
    elif case == "fallback":
        config["input_table"] = "${EXAMPLE_PATH:-input.tsv}"
    elif case == "value":
        monkeypatch.setenv("EXAMPLE_PATH", "input.tsv")
        config["input_table"] = "${EXAMPLE_PATH}"
    else:
        if case in ("empty", "padded"):
            monkeypatch.setenv("EXAMPLE_PATH", "" if case == "empty" else " ")
        config["input_table"] = "input${EXAMPLE_PATH}.tsv"
    write_yaml(project / "config/analysis/stats.yaml", document)
    code, message = _statistics_command(tmp_path, mode="plan")
    if case in ("value", "fallback"):
        assert code == 0, message
        manifest = load_yaml(tmp_path / "artifacts/runs/stats/run-manifest.yaml")
        assert manifest["analysis"]["config"]["input_table"] == "input.tsv"
    else:
        assert code and message
        assert not (tmp_path / "artifacts/runs/stats").exists()



def test_oversized_integer_correlation_fails_without_publication(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    _, _, table = _write_workspace(workspace)
    run = artifacts / "runs" / "invalid-correlation"

    def stage(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[list[str]]:
        environment = kwargs["env"]
        assert isinstance(environment, dict)
        path = Path(environment["RP_TABULAR_OUTPUT_ROOT"]) / "feature-correlation.json"
        report = {
            "kind": "correlation", "method": "pearson", "n": 4, "r": 10**400,
            "table": table.relative_to(workspace).as_posix(), "x": "feature_a", "y": "binary_target",
        }
        path.write_text(json.dumps(report), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    with mock.patch.object(core_cli.shutil, "which", return_value="/bin/bash"), mock.patch.object(
        core_cli.subprocess, "run", side_effect=stage,
    ):
        code, output = _run_cli(
            ["run", "local", "analysis", "tabular", "--project", "test-tabular",
             "--analysis", "feature-correlation", "--run-id", run.name, "--execute"],
            workspace_root=workspace, artifact_root=artifacts,
        )
    assert code != 0
    assert "Statistics report differs from the reviewed table or settings" in output
    assert load_yaml(run / "status.yaml")["state"] == "failed"
    assert not (run / "outputs").exists()
    assert not tuple(run.glob(".outputs.*.staging"))
    assert not (run.parent / f".{run.name}.claim").exists()


def test_real_local_configured_analysis_commits_one_attested_report(
    tmp_path: Path, capfd: pytest.CaptureFixture[str],
) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _write_workspace(workspace_root)
    run_id = "real-feature-correlation"

    code, output = _run_cli(
        [
            "run",
            "local",
            "analysis",
            "tabular",
            "--project",
            "test-tabular",
            "--analysis",
            "feature-correlation",
            "--run-id",
            run_id,
            "--execute",
        ],
        workspace_root=workspace_root,
        artifact_root=artifact_root,
    )

    run_root = artifact_root / "runs" / run_id
    output_root = run_root / "outputs"
    assert code == 0, output
    assert capfd.readouterr().out == ""
    assert json.loads(output)["outputs"] == {"analysis_report": str(output_root / "feature-correlation.json")}
    assert {path.name for path in output_root.iterdir()} == {
        "feature-correlation.json",
        "transaction-manifest.json",
    }
    report = json.loads((output_root / "feature-correlation.json").read_text(encoding="utf-8"))
    receipt_bytes = (output_root / "transaction-manifest.json").read_bytes()
    receipt = json.loads(receipt_bytes)
    record = receipt["outputs"][0]
    report_bytes = (output_root / record["relative_path"]).read_bytes()
    assert report == {
        "kind": "correlation",
        "method": "pearson",
        "n": 4,
        "n_total": 4,
        "n_used": 4,
        "participant_count": None,
        "repeated_observation_count": None,
        "weighting": "observation",
        "independence_assessed": False,
        "warnings": ["Counts refer to observations. No unit identifier was declared, so repeats and independence are unknown."],
        "r": pytest.approx(0.4472135954999579),
        "table": "datasets/ds-tabular/derivatives/features/test-tabular/toy_features.tsv",
        "x": "feature_a",
        "y": "binary_target",
    }
    assert record["byte_size"] == len(report_bytes)
    assert record["sha256"] == hashlib.sha256(report_bytes).hexdigest()
    assert load_yaml(run_root / "status.yaml")["state"] == "succeeded"
    assert not tuple(run_root.glob(".outputs.*.staging"))


def test_stable_control_file_read_rejects_fifo_without_blocking(tmp_path: Path) -> None:
    fifo = tmp_path / "status.yaml"
    os.mkfifo(fifo)

    with pytest.raises(core_cli.RunLifecycleError, match="not a regular file"):
        core_cli._stable_regular_file_bytes(fifo, label="Run status")


@pytest.mark.parametrize("mutation", ["weight", "accuracy", "boolean", "iterations", "duplicate", "path"])
def test_training_rejects_altered_models_even_after_rehashing(tmp_path: Path, mutation: str) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    _write_workspace(workspace_root)
    run_id = f"model-{mutation}"

    def stage(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[list[str]]:
        path = _write_mock_outputs(kwargs) / "model.json"
        model = json.loads(path.read_bytes())
        if mutation == "weight":
            model["weights"]["feature_a"] += 0.01
        elif mutation == "accuracy":
            model["training_metrics"]["accuracy"] = 0.125
        elif mutation == "boolean":
            model["training_metrics"]["accuracy"] = True
        elif mutation == "iterations":
            model["iterations"] = float(model["iterations"])
        elif mutation == "path":
            model["table_path"] = "other.tsv"
        fields = {k: v for k, v in model.items() if k not in ("table_path", "model_sha256")}
        text = json.dumps(fields, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        model["model_sha256"] = hashlib.sha256(f"research-platform:tabular-model:v1\n{text}\n".encode()).hexdigest()
        payload = json.dumps(model)
        if mutation == "duplicate":
            payload = '{"iterations": 1, ' + payload[1:]
        path.write_text(payload, encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    with mock.patch("research_platform.core.cli.shutil.which", return_value="/bin/bash"), mock.patch(
        "research_platform.core.cli.subprocess.run", side_effect=stage
    ) as process:
        code, output = _run_cli(
            ["run", "local", "train", "model", "--project", "test-tabular", "--run-id", run_id, "--execute"],
            workspace_root=workspace_root, artifact_root=artifact_root,
        )
    process.assert_called_once()
    run = artifact_root / "runs" / run_id
    assert code != 0 and "model" in output.lower(), output
    assert load_yaml(run / "status.yaml")["state"] == "failed"
    assert not (run / "outputs").exists()
    assert not tuple(run.glob(".outputs.*.staging"))
    assert not (run.parent / f".{run_id}.claim").exists()


@pytest.mark.parametrize("mode", ["plan", "local", "slurm"])
@pytest.mark.parametrize("setting", ["alpha", "n_estimators", "max_iter", "objective", "lr", "random_state", "l1_ratio"])
def test_tabular_training_rejects_unused_model_settings_before_planning(
    tmp_path: Path, mode: str, setting: str,
) -> None:
    workspace_root = tmp_path / "workspace"
    artifact_root = workspace_root / "artifacts"
    project_root, _, _ = _write_workspace(workspace_root)
    path = project_root / "config" / "models.yaml"
    config = load_yaml(path)
    config["models"]["default"][setting] = 1
    write_yaml(path, config)
    run_id = "unused-setting"
    args = ["run", mode, "train", "model", "--project", "test-tabular", "--run-id", run_id]
    if mode == "local":
        args.append("--execute")
    with mock.patch("research_platform.core.cli.subprocess.run", side_effect=_mocked_success) as process:
        code, output = _run_cli(args, workspace_root=workspace_root, artifact_root=artifact_root)
    assert code != 0 and "models.default" in output and setting in output, output
    process.assert_not_called()
    assert not (artifact_root / "runs" / run_id).exists()


@pytest.mark.parametrize("change", [
    "none", "probability", "predicted", "boolean", "index", "metrics", "confusion", "perfect", "extra",
    "model_sha256", "input_table_sha256", "plan_sha256", "split_sha256", "path",
    "split.json", "features.tsv", "model.json", "transaction",
])
def test_publication_reproduces_evaluation_from_reviewed_bytes(
    tmp_path: Path, change: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    _write_workspace(workspace)
    source = _plan_and_execute_train(workspace_root=workspace, artifact_root=artifacts, run_id="training") / "outputs"

    def unexpected_fit(**kwargs: object) -> None:
        pytest.fail("Evaluation must use the saved model without refitting.")

    monkeypatch.setattr("research_platform.analysis.prediction.fit_partition_model", unexpected_fit)
    run = artifacts / "runs" / "evaluation"
    read = core_cli._stable_regular_file_bytes
    load = core_cli._load_tabular_input_run

    def changed_read(path: Path, *, label: str) -> bytes:
        data = read(path, label=label)
        if path == source / change:
            # Only the scientific check sees these equivalent but differently encoded bytes.
            return data.replace(b"\r\n", b"\n") if change == "features.tsv" else data + b"\n"
        return data

    def changed_transaction(context, run_id, *, tsv_memo):
        current = load(context, run_id, tsv_memo=tsv_memo)
        monkeypatch.setattr(core_cli, "_load_tabular_input_run", load)
        current["transaction_manifest_sha256"] = "f" * 64
        return current

    def stage(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[list[str]]:
        path = _write_mock_outputs(kwargs) / "evaluation.json"
        report = json.loads(path.read_bytes())
        first = report["predictions"][0]
        if change == "probability":
            first["probability"] = 0.4
        elif change == "predicted":
            first["predicted"] = 1 - first["predicted"]
        elif change == "boolean":
            first["actual"] = bool(first["actual"])
        elif change == "index":
            for i, prediction in enumerate(report["predictions"]):
                prediction["row_number"] = i
        elif change == "metrics":
            report["metrics"]["log_loss"] += 0.01
        elif change == "confusion":
            report["confusion_matrix"] = {"tp": 2, "tn": 0, "fp": 0, "fn": 0}
        elif change == "perfect":
            for prediction in report["predictions"]:
                prediction.update(predicted=prediction["actual"], probability=0.75 if prediction["actual"] else 0.25)
            report["metrics"].update(accuracy=1.0, precision=1.0, recall=1.0, log_loss=0.2876820724517809)
            report["confusion_matrix"] = {"tp": 1, "tn": 1, "fp": 0, "fn": 0}
        elif change == "extra":
            report["extra"] = 1
        elif change.endswith("_sha256"):
            report[change] = "0" * 64
        elif change == "path":
            report["table_path"] = "other.tsv"
        elif change == "transaction":
            monkeypatch.setattr(core_cli, "_load_tabular_input_run", changed_transaction)
        elif change != "none":
            monkeypatch.setattr(core_cli, "_stable_regular_file_bytes", changed_read)
        path.write_text(json.dumps(report), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    with mock.patch("research_platform.core.cli.shutil.which", return_value="/bin/bash"), mock.patch(
        "research_platform.core.cli.subprocess.run", side_effect=stage
    ) as process:
        code, output = _run_cli(
            ["run", "local", "evaluate", "model", "--project", "test-tabular",
             "--input-run", "training", "--run-id", run.name, "--execute"],
            workspace_root=workspace, artifact_root=artifacts,
        )
    process.assert_called_once()
    assert (code == 0) == (change == "none"), output
    assert (run / "outputs").exists() == (change == "none")
    if change == "none":
        report = json.loads((run / "outputs" / "evaluation.json").read_bytes())
        split = json.loads((source / "split.json").read_bytes())
        assert [p["row_number"] for p in report["predictions"]] == split["test_rows"]
    else:
        assert "evaluation" in output.lower()
        assert load_yaml(run / "status.yaml")["state"] == "failed"
    assert not tuple(run.glob(".outputs.*.staging"))
    assert not (run.parent / f".{run.name}.claim").exists()


def test_local_tabular_execution_has_no_implicit_deadline(tmp_path):
    with mock.patch.object(core_cli.subprocess, "run", wraps=subprocess.run) as child:
        core_cli._launch_tabular_command("/bin/bash", script=b"exit 0\n", cwd=tmp_path, staging=tmp_path)
    assert child.call_args.kwargs.get("timeout") is None
