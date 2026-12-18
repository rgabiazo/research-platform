from __future__ import annotations

import csv
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

CORE_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
HPC_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-hpc"
NEURO_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-neuro"
SLURM_ROOTS = {"RP_REMOTE_WORKSPACE_ROOT": "/remote/workspace", "RP_REMOTE_ARTIFACTS_ROOT": "/remote/workspace/artifacts"}
PUBLIC_PROJECT_OVERLAYS = (
    "project-example",
    "project-pilot-bids",
    "project-pilot-tabular",
    "project-template",
)
TABULAR_PREDICTOR_COLUMNS = [
    "feature_a",
    "feature_b",
    "feature_c",
    "measure_x",
    "measure_y",
    "feature_d",
]
sys.path.insert(0, str(CORE_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(HPC_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(NEURO_PACKAGE_ROOT / "src"))

from research_platform.core import _run_planning, cli as core_cli
from research_platform.core.bids_run import _snakemake_core_args, _snakemake_resource_args, rule_runtime
from research_platform.core.cli import (
    _compute_notebook_bootstrap_stamp,
    _merge_scaffold_runtime_compute_defaults,
    main,
)
from research_platform.core.manifests import read_manifest_table
from research_platform.core.config import (
    dump_yaml,
    load_project_bundle,
    load_yaml,
    parse_yaml,
    resolve_workspace_hpc_runtime_default,
    validate_tabular_feature_columns,
    validate_project_bundle,
    write_yaml,
)


def _successful_submit(plan, job="123"):
    return {"command": plan["submit_command"], "returncode": 0, "stdout": job + "\n", "stderr": "",
            "ok": True, "job_id": job, "cluster": ""}


def _successful_stage(plan):
    commands = [*plan["prepare_commands"], *(entry["command"] for entry in plan["push_commands"])]
    return {"ok": True, "returncode": 0, "commands": [{"command": argv, "returncode": 0} for argv in commands]}


def _analysis_cli_commands(script_text: str) -> list[list[str]]:
    return [
        shlex.split(line)
        for line in script_text.splitlines()
        if "research_platform.analysis.cli" in line
    ]


def _command_option_values(command: list[str], option: str) -> list[str]:
    if option not in command:
        return []
    start = command.index(option) + 1
    values: list[str] = []
    for value in command[start:]:
        if value.startswith("--"):
            break
        values.append(value)
    return values


def _filesystem_snapshot(root: Path) -> dict[str, tuple[object, ...]]:
    """Return a deterministic, symlink-safe snapshot without mutating *root*."""

    if not os.path.lexists(root):
        return {}
    snapshot: dict[str, tuple[object, ...]] = {}

    def visit(path: Path, relative: str) -> None:
        metadata = path.lstat()
        permissions = stat.S_IMODE(metadata.st_mode)
        if stat.S_ISLNK(metadata.st_mode):
            snapshot[relative] = ("symlink", permissions, os.readlink(path))
            return
        if stat.S_ISDIR(metadata.st_mode):
            snapshot[relative] = ("directory", permissions)
            for child in sorted(path.iterdir(), key=lambda item: item.name):
                child_relative = child.name if relative == "." else f"{relative}/{child.name}"
                visit(child, child_relative)
            return
        if stat.S_ISREG(metadata.st_mode):
            snapshot[relative] = (
                "file",
                permissions,
                metadata.st_size,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            return
        snapshot[relative] = ("special", permissions, stat.S_IFMT(metadata.st_mode))

    visit(root, ".")
    return snapshot


def _write_mock_tabular_scientific_outputs(execution_kwargs: object) -> Path:
    """Materialize a deterministic, structurally valid mocked tabular run."""

    if not isinstance(execution_kwargs, dict):
        raise AssertionError("transactional tabular execution must pass keyword arguments")
    environment = execution_kwargs.get("env")
    if not isinstance(environment, dict):
        raise AssertionError("transactional tabular execution must pass an environment")
    raw_output_root = environment.get("RP_TABULAR_OUTPUT_ROOT")
    if not isinstance(raw_output_root, str) or not raw_output_root:
        raise AssertionError("transactional tabular execution must set RP_TABULAR_OUTPUT_ROOT")
    output_root = Path(raw_output_root)
    run_root = output_root.parent
    manifest = load_yaml(run_root / "run-manifest.yaml")
    workflow = manifest["workflow"]

    def write_json(relative_path: str, value: dict[str, object]) -> None:
        (output_root / relative_path).write_text(
            json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    if workflow == {"action": "analysis", "target": "tabular"}:
        analysis = manifest["analysis"]
        config = analysis["config"]
        from research_platform.analysis.statistics import statistics_report

        source = Path(execution_kwargs["cwd"]) / config["input_table"]
        report = statistics_report(source.read_bytes(), config)
        write_json(
            f"{analysis['name']}.json",
            report,
        )
        return run_root

    predictor = manifest["predictor_contract"]
    target = predictor["target_column"]
    features = list(predictor["feature_columns"])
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
        return run_root

    workspace_root = Path(str(execution_kwargs.get("cwd")))
    source_reference = manifest["dataset"]["feature_table"]
    source_path = Path(source_reference)
    if not source_path.is_absolute():
        source_path = workspace_root / source_path
    delimiter = "," if source_path.suffix.casefold() == ".csv" else "\t"
    with source_path.open("r", encoding="utf-8", newline="") as handle:
        source_reader = csv.DictReader(handle, delimiter=delimiter)
        if source_reader.fieldnames is None:
            raise AssertionError("mocked tabular source must contain a header")
        source_columns = list(source_reader.fieldnames)
        source_rows = [dict(row) for row in source_reader]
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
    return run_root


class YamlConfigurationTests(unittest.TestCase):
    def test_duplicate_keys_fail_within_each_mapping(self) -> None:
        for text in (
            "engine: first\nengine: first",
            "parent:\n  value:\n  # comment\n  value : other",
            "pairs:\n  -\n    left: first\n    left: second",
            "threshold_sweeps: []\nthreshold_sweeps:\n  -\n    min_events: 1",
            '{"id":"first","id":"second"}',
            r'[{"pairs":[{"left":"first","l\u0065ft":"second"}]}]',
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "Duplicate"):
                parse_yaml(text, resolve_env=False)

    def test_nonfinite_and_underflowed_numbers_fail(self) -> None:
        documents = [f'[{{"value":{token}}}]' for token in ("Infinity", "-Infinity", "NaN", "1e500", "-1e-500")]
        documents.extend([
            "value: " + "9" * 500 + ".0",
            "values:\n  - 0." + "0" * 500 + "1",
            "value: -0." + "0" * 500 + "\u0661",
        ])
        for text in documents:
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "number"):
                parse_yaml(text)

    def test_sibling_keys_and_representable_numbers_survive_loading(self) -> None:
        small = "0." + "0" * 323 + "5"
        documents = (
            f'rows:\n  -\n    id: 9007199254740993\n    value: {small}'
            '\n  -\n    id: "${LABEL}"\n    value: -0.0\nquoted: "NaN"',
            '{"rows":[{"id":9007199254740993,"value":5e-324},{"id":"${LABEL}","value":-0e-500}],"quoted":"NaN"}',
        )
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, {"LABEL": "second"}, clear=True):
            path = Path(directory) / "settings.yaml"
            for text in documents:
                path.write_text(text, encoding="utf-8")
                document = load_yaml(path)
                self.assertEqual(document["rows"][0], {"id": 9007199254740993, "value": 5e-324})
                self.assertIs(type(document["rows"][0]["id"]), int)
                self.assertEqual(document["rows"][1], {"id": "second", "value": 0.0})
                self.assertEqual(document["quoted"], "NaN")
                self.assertEqual(load_yaml(path, resolve_env=False)["rows"][1]["id"], "${LABEL}")
        self.assertEqual(parse_yaml("value: 1e-500"), {"value": "1e-500"})

    def test_duplicate_configuration_at_startup_does_not_expose_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_yaml(root / "WORKSPACE.yaml", {})
            path = root / "defaults.yaml"
            path.write_text("targets: {}\ntargets: hidden-value\n", encoding="utf-8")
            env = {"RESEARCH_PLATFORM_ROOT": directory, "RP_HPC_TARGETS_CONFIG": str(path)}
            with mock.patch.dict(os.environ, env, clear=True), self.assertRaises(SystemExit) as error:
                main(["analysis", "mvpa", "list", "--project", "sample"])
            message = json.loads(str(error.exception))["error"]
            self.assertIn("Duplicate", message)
            self.assertNotIn("hidden-value", message)
            self.assertNotIn(directory, message)


class CoreCliTests(unittest.TestCase):
    def _run_cli(self, args: list[str], artifact_root: Path, extra_env: dict[str, str] | None = None) -> tuple[int, str]:
        env = {
            "RESEARCH_PLATFORM_ROOT": str(WORKSPACE_ROOT),
            "ARTIFACTS_ROOT": str(artifact_root),
            "RP_HPC_HOST": "example-hpc",
            "RP_REMOTE_WORKSPACE_ROOT": "remote/workspace",
            "RP_REMOTE_ARTIFACTS_ROOT": "remote/workspace/artifacts",
        }
        unset_keys: list[str] = []
        if extra_env:
            for key, value in extra_env.items():
                if value is None:
                    env.pop(key, None)
                    unset_keys.append(key)
                    continue
                env[key] = value
        buffer = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False):
            for key in unset_keys:
                os.environ.pop(key, None)
            with redirect_stdout(buffer):
                exit_code = main(args)
        return exit_code, buffer.getvalue()

    def _run_cli_for_workspace(
        self,
        args: list[str],
        *,
        workspace_root: Path,
        artifact_root: Path,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[int, str]:
        env = {
            "RESEARCH_PLATFORM_ROOT": str(workspace_root),
            "ARTIFACTS_ROOT": str(artifact_root),
            "RP_HPC_HOST": "example-hpc",
            "RP_REMOTE_WORKSPACE_ROOT": "remote/workspace",
            "RP_REMOTE_ARTIFACTS_ROOT": "remote/workspace/artifacts",
        }
        unset_keys: list[str] = []
        if extra_env:
            for key, value in extra_env.items():
                if value is None:
                    env.pop(key, None)
                    unset_keys.append(key)
                    continue
                env[key] = value
        buffer = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False):
            for key in unset_keys:
                os.environ.pop(key, None)
            with redirect_stdout(buffer):
                exit_code = main(args)
        return exit_code, buffer.getvalue()

    def _run_cli_system_exit_for_workspace(
        self,
        args: list[str],
        *,
        workspace_root: Path,
        artifact_root: Path,
        extra_env: dict[str, str] | None = None,
    ) -> str:
        env = {
            "RESEARCH_PLATFORM_ROOT": str(workspace_root),
            "ARTIFACTS_ROOT": str(artifact_root),
            "RP_HPC_HOST": "example-hpc",
            "RP_REMOTE_WORKSPACE_ROOT": "remote/workspace",
            "RP_REMOTE_ARTIFACTS_ROOT": "remote/workspace/artifacts",
        }
        unset_keys: list[str] = []
        if extra_env:
            for key, value in extra_env.items():
                if value is None:
                    env.pop(key, None)
                    unset_keys.append(key)
                    continue
                env[key] = value
        with mock.patch.dict(os.environ, env, clear=False):
            for key in unset_keys:
                os.environ.pop(key, None)
            with self.assertRaises(SystemExit) as exc_info:
                main(args)
        return str(exc_info.exception)

    def _run_cli_failure_for_workspace(
        self,
        args: list[str],
        *,
        workspace_root: Path,
        artifact_root: Path,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[object, str]:
        env = {
            "RESEARCH_PLATFORM_ROOT": str(workspace_root),
            "ARTIFACTS_ROOT": str(artifact_root),
            "RP_HPC_HOST": "example-hpc",
            "RP_REMOTE_WORKSPACE_ROOT": "remote/workspace",
            "RP_REMOTE_ARTIFACTS_ROOT": "remote/workspace/artifacts",
        }
        if extra_env:
            env.update(extra_env)
        buffer = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False), redirect_stdout(buffer):
            with self.assertRaises(SystemExit) as exc_info:
                main(args)
        code = exc_info.exception.code
        if isinstance(code, str):
            return 1, code + buffer.getvalue()
        return code, buffer.getvalue()

    def _execute_mocked_tabular_success(
        self,
        args: list[str],
        *,
        artifact_root: Path,
        workspace_root: Path = WORKSPACE_ROOT,
    ) -> tuple[int, str]:
        def fake_run(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[list[str]]:
            _write_mock_tabular_scientific_outputs(kwargs)
            return subprocess.CompletedProcess(command, 0)

        with mock.patch("research_platform.core.cli.shutil.which", return_value="/bin/bash"):
            with mock.patch("research_platform.core.cli.subprocess.run", side_effect=fake_run):
                return self._run_cli_for_workspace(
                    args,
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                )

    def _write_ssh_profile_config(self, root: Path) -> Path:
        config_path = root / "ssh-profiles.yaml"
        write_yaml(
            config_path,
            {
                "profiles": {
                    "interactive-login": {
                        "host": "cluster.example",
                        "user": "alice",
                    },
                    "robot-login": {
                        "host": "cluster.example",
                        "user": "robot",
                    },
                }
            },
        )
        return config_path

    def _write_bids_init_workspace(self, workspace_root: Path, *, workspace_hpc: dict[str, object] | None = None) -> None:
        pipeline_root = workspace_root / "pipelines" / "preprocess-bids"
        for path in (
            pipeline_root / "config",
            pipeline_root / "profiles" / "local",
            pipeline_root / "profiles" / "slurm",
            workspace_root / "ops" / "sync" / "rsync",
        ):
            path.mkdir(parents=True, exist_ok=True)
        (workspace_root / "ops/sync/rsync/exclude.txt").write_text(".git/\n")
        (workspace_root / "ops/sync/rsync/exclude.common.txt").write_text("tests/\n")

        workspace_config: dict[str, object] = {
            "paths": {
                "artifacts_root": "./artifacts",
                "datasets_root": "./datasets",
                "ops_root": "./ops",
            },
            "repos": {
                "project_root": "./project",
                "pipelines_root": "./pipelines",
            },
            "projects": {"default": "project-default"},
        }
        if workspace_hpc is not None:
            workspace_config["hpc"] = workspace_hpc
        write_yaml(workspace_root / "WORKSPACE.yaml", workspace_config)
        write_yaml(
            pipeline_root / "config" / "defaults.yaml",
            {
                "workflow": {
                    "default_target": "fmripost_aroma",
                    "rule_name": "fmripost_aroma",
                    "execution_rule_name": "fmripost_aroma_unit",
                },
                "planner": {
                    "outputs": {
                        "runtime_plan_filename": "fmripost-aroma-plan.json",
                        "command_script_filename": "run-fmripost-aroma.sh",
                        "completion_marker_filename": "fmripost-aroma-complete.txt",
                        "output_data_dirname": "fmripost_aroma",
                    }
                },
            },
        )
        write_yaml(pipeline_root / "profiles" / "local" / "config.yaml", {"profile": {"name": "local"}})
        write_yaml(pipeline_root / "profiles" / "slurm" / "config.yaml", {"profile": {"name": "slurm"}})

    def _write_tabular_init_workspace(self, workspace_root: Path, *, workspace_hpc: dict[str, object] | None = None) -> None:
        workspace_config: dict[str, object] = {
            "paths": {
                "artifacts_root": "./artifacts",
                "datasets_root": "./datasets",
                "ops_root": "./ops",
            },
            "repos": {
                "project_root": "./project",
                "pipelines_root": "./pipelines",
            },
            "projects": {"default": "project-default"},
        }
        if workspace_hpc is not None:
            workspace_config["hpc"] = workspace_hpc
        write_yaml(workspace_root / "WORKSPACE.yaml", workspace_config)

    def _write_bids_validation_fixture(self, workspace_root: Path, *, derivative_name: str) -> dict[str, object]:
        project_root = workspace_root / "project" / "test-bids"
        dataset_root = workspace_root / "datasets" / "ds-bids-fixture"
        pipeline_root = workspace_root / "pipelines" / "preprocess-bids"

        (project_root / "manifests" / "batches").mkdir(parents=True, exist_ok=True)
        (dataset_root / "derivatives" / derivative_name).mkdir(parents=True, exist_ok=True)
        (pipeline_root / "profiles" / "local").mkdir(parents=True, exist_ok=True)
        (pipeline_root / "profiles" / "slurm").mkdir(parents=True, exist_ok=True)

        write_yaml(
            pipeline_root / "config" / "defaults.yaml",
            {
                "workflow": {
                    "default_target": "fmripost_aroma",
                    "rule_name": "fmripost_aroma",
                    "execution_rule_name": "fmripost_aroma_unit",
                },
                "planner": {
                    "outputs": {
                        "runtime_plan_filename": "fmripost-aroma-plan.json",
                        "command_script_filename": "run-fmripost-aroma.sh",
                        "completion_marker_filename": "fmripost-aroma-complete.txt",
                        "output_data_dirname": "fmripost_aroma",
                    }
                },
            },
        )
        write_yaml(pipeline_root / "profiles" / "local" / "config.yaml", {"profile": {"name": "local"}})
        write_yaml(pipeline_root / "profiles" / "slurm" / "config.yaml", {"profile": {"name": "slurm"}})
        (project_root / "manifests" / "batches" / "fmripost_aroma_subject_sessions.tsv").write_text(
            "subject_id\tsession_id\nsub-001\tses-01\n",
            encoding="utf-8",
        )

        return {
            "workspace": {
                "paths": {
                    "artifacts_root": "./artifacts",
                    "datasets_root": "./datasets",
                    "ops_root": "./ops",
                },
                "repos": {
                    "project_root": "./project",
                    "pipelines_root": "./pipelines",
                },
            },
            "project_root": project_root,
            "project": {"name": "test-bids"},
            "dataset": {
                "dataset": {
                    "primary": "ds-bids-fixture",
                    "input_derivative": derivative_name,
                }
            },
            "compute": {"compute": {"default_profile": "local"}},
            "preprocessing": {
                "preprocessing": {
                    "slice": "bids",
                    "pipeline": "preprocess-bids",
                    "tool": "fmripost_aroma",
                    "tool_adapter": "research_platform.neuro.fmripost_aroma.adapter:FmripostAromaAdapter",
                    "input_derivative": derivative_name,
                    "default_batch": "fmripost_aroma_subject_sessions",
                    "local_profile": "local",
                    "slurm_profile": "slurm",
                    "tool_options": {"denoising_method": "nonaggr", "dummy_scans": 0, "low_mem": False},
                    "publish_back": {"default_policy": "never"},
                }
            },
            "models": {},
        }

    def _write_bids_discovery_workspace(self, workspace_root: Path) -> Path:
        project_root = workspace_root / "project" / "test-bids"
        dataset_root = workspace_root / "datasets" / "ds-bids-fixture"
        derivative_root = dataset_root / "derivatives" / "deepprep-bold" / "sub-001" / "ses-01" / "func"
        pipeline_root = workspace_root / "pipelines" / "preprocess-bids"
        for path in (
            project_root / "config",
            project_root / "manifests" / "batches",
            pipeline_root / "config",
            pipeline_root / "profiles" / "local",
            pipeline_root / "profiles" / "slurm",
            derivative_root,
            workspace_root / "ops" / "sync" / "rsync",
            workspace_root / "ops" / "slurm" / "job_templates",
        ):
            path.mkdir(parents=True, exist_ok=True)

        write_yaml(
            workspace_root / "WORKSPACE.yaml",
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
                "projects": {"default": "test-bids"},
            },
        )
        write_yaml(project_root / "project.yaml", {"name": "test-bids", "version": "0.1.0"})
        write_yaml(
            project_root / "config" / "dataset.yaml",
            {"dataset": {"primary": "ds-bids-fixture", "input_derivative": "deepprep-bold"}},
        )
        write_yaml(
            project_root / "config" / "compute.yaml",
            {
                "compute": {
                    "default_profile": "local",
                    "slurm": {
                        "cpus": 4,
                        "mem": "16G",
                        "time": "02:00:00",
                        "ssh_host": "${RP_HPC_HOST:-}",
                        "remote_workspace_root": "${RP_REMOTE_WORKSPACE_ROOT:-}",
                        "remote_artifacts_root": "${RP_REMOTE_ARTIFACTS_ROOT:-}",
                    },
                }
            },
        )
        write_yaml(
            project_root / "config" / "preprocessing.yaml",
            {
                "preprocessing": {
                    "slice": "bids",
                    "pipeline": "preprocess-bids",
                    "tool": "fmripost_aroma",
                    "tool_adapter": "research_platform.neuro.fmripost_aroma.adapter:FmripostAromaAdapter",
                    "input_derivative": "deepprep-bold",
                    "default_batch": "discovered_batch",
                    "local_profile": "local",
                    "slurm_profile": "slurm",
                    "tool_options": {"denoising_method": "nonaggr", "dummy_scans": 0, "low_mem": False},
                    "publish_back": {"default_policy": "never"},
                }
            },
        )
        write_yaml(
            pipeline_root / "config" / "defaults.yaml",
            {
                "workflow": {
                    "default_target": "fmripost_aroma",
                    "rule_name": "fmripost_aroma",
                    "execution_rule_name": "fmripost_aroma_unit",
                },
                "planner": {
                    "outputs": {
                        "runtime_plan_filename": "fmripost-aroma-plan.json",
                        "command_script_filename": "run-fmripost-aroma.sh",
                        "completion_marker_filename": "fmripost-aroma-complete.txt",
                        "output_data_dirname": "fmripost_aroma",
                    }
                },
            },
        )
        write_yaml(pipeline_root / "profiles" / "local" / "config.yaml", {"profile": {"name": "local"}})
        write_yaml(pipeline_root / "profiles" / "slurm" / "config.yaml", {"profile": {"name": "slurm"}})
        (workspace_root / "ops" / "sync" / "rsync" / "exclude.txt").write_text("", encoding="utf-8")
        (workspace_root / "ops/sync/rsync/exclude.common.txt").write_text("tests/\n")
        (workspace_root / "ops/sync/rsync/exclude.neuro-bids.txt").write_text("derivatives/\n")
        (workspace_root / "ops" / "slurm" / "job_templates" / "sbatch.job.sh").write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "#SBATCH --job-name={{ job_name }}",
                    "#SBATCH --cpus-per-task={{ cpus }}",
                    "#SBATCH --mem={{ mem }}",
                    "#SBATCH --time={{ time }}",
                    "#SBATCH --output={{ log_out }}",
                    "#SBATCH --error={{ log_err }}",
                    "",
                    "{{ command }}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (
            derivative_root / "sub-001_ses-01_task-rest_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"
        ).write_text("", encoding="utf-8")
        return project_root

    def _write_tabular_slurm_workspace(self, workspace_root: Path) -> Path:
        project_root = workspace_root / "project" / "test-tabular"
        feature_root = workspace_root / "datasets" / "ds-tabular" / "derivatives" / "features" / "test-tabular"
        utils_root = workspace_root / "packages" / "research-utils"
        utils_module = utils_root / "src" / "research_platform" / "utils"
        for path in (
            project_root / "config",
            project_root / "manifests" / "batches",
            workspace_root / "ops" / "sync" / "rsync",
            workspace_root / "ops" / "slurm" / "job_templates",
            workspace_root / "packages" / "research-core",
            workspace_root / "packages" / "research-hpc",
            workspace_root / "packages" / "research-analysis",
            workspace_root / "packages" / "research-ml",
            utils_module,
            feature_root,
        ):
            path.mkdir(parents=True, exist_ok=True)
        (utils_root / "pyproject.toml").write_text('[project]\nname = "research-utils"\n', encoding="utf-8")
        (utils_module / "__init__.py").touch()

        write_yaml(
            workspace_root / "WORKSPACE.yaml",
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
            {
                "preprocessing": {
                    "slice": "tabular",
                    "objective": "independent_rows",
                    "unit_column": "record_id",
                    "default_batch": "default",
                }
            },
        )
        write_yaml(
            project_root / "config" / "models.yaml",
            {
                "models": {
                    "default": {
                        "kind": "logistic_regression",
                        "feature_columns": ["feature_a"],
                    }
                }
            },
        )
        (project_root / "manifests" / "batches" / "default.tsv").write_text(
            "feature_table\ttarget_column\n"
            "test-tabular/toy_features.tsv\tbinary_target\n",
            encoding="utf-8",
        )
        (feature_root / "toy_features.tsv").write_text(
            "text\trecord_id\tfeature_a\tbinary_target\n"
            "text\trecord-001\t1\t0\n"
            "text\trecord-002\t2\t1\n"
            "text\trecord-003\t3\t0\n"
            "text\trecord-004\t4\t1\n",
            encoding="utf-8",
        )
        (workspace_root / "ops" / "sync" / "rsync" / "exclude.txt").write_text("", encoding="utf-8")
        (workspace_root / "ops" / "sync" / "rsync" / "exclude.common.txt").write_text("", encoding="utf-8")
        (workspace_root / "ops" / "sync" / "rsync" / "exclude.tabular-ml.txt").write_text("", encoding="utf-8")
        (workspace_root / "ops" / "slurm" / "job_templates" / "sbatch.job.sh").write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "#SBATCH --job-name={{ job_name }}",
                    "#SBATCH --cpus-per-task={{ cpus }}",
                    "#SBATCH --mem={{ mem }}",
                    "#SBATCH --time={{ time }}",
                    "#SBATCH --output={{ log_out }}",
                    "#SBATCH --error={{ log_err }}",
                    "",
                    "{{ command }}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        return project_root

    def test_public_tabular_runs_reject_ambiguous_multirow_batches_before_side_effects(self) -> None:
        command_cases = (
            ("preprocess-plan", ["run", "plan", "preprocess", "tabular"]),
            ("preprocess-local-dry", ["run", "local", "preprocess", "tabular", "--dry-run"]),
            ("preprocess-local-execute", ["run", "local", "preprocess", "tabular", "--execute"]),
            ("preprocess-slurm", ["run", "slurm", "preprocess", "tabular"]),
            ("train-plan", ["run", "plan", "train", "model"]),
            ("train-local-dry", ["run", "local", "train", "model", "--dry-run"]),
            ("train-local-execute", ["run", "local", "train", "model", "--execute"]),
            ("train-slurm", ["run", "slurm", "train", "model"]),
            (
                "evaluate-plan",
                ["run", "plan", "evaluate", "model", "--input-run", "must-not-be-loaded"],
            ),
            (
                "evaluate-local-dry",
                ["run", "local", "evaluate", "model", "--input-run", "must-not-be-loaded", "--dry-run"],
            ),
            (
                "evaluate-local-execute",
                ["run", "local", "evaluate", "model", "--input-run", "must-not-be-loaded", "--execute"],
            ),
            (
                "evaluate-slurm",
                ["run", "slurm", "evaluate", "model", "--input-run", "must-not-be-loaded"],
            ),
        )

        for case_name, command in command_cases:
            with self.subTest(case=case_name), tempfile.TemporaryDirectory() as tmp_dir:
                workspace_root = Path(tmp_dir)
                artifact_root = workspace_root / "artifacts"
                project_root = self._write_tabular_slurm_workspace(workspace_root)
                batch_path = project_root / "manifests" / "batches" / "ambiguous.tsv"
                batch_path.write_text(
                    "feature_table\ttarget_column\n"
                    "test-tabular/toy_features.tsv\tbinary_target\n"
                    "test-tabular/toy_features.tsv\tbinary_target\n",
                    encoding="utf-8",
                    newline="\n",
                )
                run_id = f"ambiguous-{case_name}"
                full_command = [
                    *command,
                    "--project",
                    "test-tabular",
                    "--batch",
                    "ambiguous",
                    "--run-id",
                    run_id,
                ]

                with (
                    mock.patch.object(core_cli, "_run_paths") as run_paths_mock,
                    mock.patch.object(core_cli, "acquire_execution_claim") as claim_mock,
                    mock.patch.object(core_cli, "_load_tabular_input_run") as local_input_mock,
                    mock.patch.object(core_cli, "_load_slurm_tabular_input_run") as slurm_input_mock,
                    mock.patch.object(core_cli.subprocess, "run") as subprocess_mock,
                    mock.patch.object(core_cli, "execute_stage_plan") as stage_mock,
                    mock.patch.object(core_cli, "execute_submit_plan") as submit_mock,
                ):
                    error = self._run_cli_system_exit_for_workspace(
                        full_command,
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                    )

                payload = json.loads(error)
                message = payload["error"]
                self.assertIn("ambiguous", message)
                self.assertIn("2 data rows", message)
                self.assertIn("exactly one data row", message)
                self.assertIn("implicit row selection", message)
                self.assertIn("Cartesian expansion", message)
                self.assertIn("named one-row batch", message)
                self.assertIn("--batch", message)
                self.assertNotIn("Traceback", error)
                run_paths_mock.assert_not_called()
                claim_mock.assert_not_called()
                local_input_mock.assert_not_called()
                slurm_input_mock.assert_not_called()
                subprocess_mock.assert_not_called()
                stage_mock.assert_not_called()
                submit_mock.assert_not_called()
                self.assertFalse(os.path.lexists(artifact_root / "runs" / run_id))
                self.assertFalse(os.path.lexists(artifact_root / "runs" / f".{run_id}.claim"))

    def test_public_tabular_empty_batch_retains_existing_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_tabular_slurm_workspace(workspace_root)
            batch_path = project_root / "manifests" / "batches" / "empty.tsv"
            batch_path.write_text(
                "feature_table\ttarget_column\n",
                encoding="utf-8",
                newline="\n",
            )

            with (
                mock.patch.object(core_cli, "_run_paths") as run_paths_mock,
                mock.patch.object(core_cli.subprocess, "run") as subprocess_mock,
            ):
                error = self._run_cli_system_exit_for_workspace(
                    [
                        "run",
                        "plan",
                        "preprocess",
                        "tabular",
                        "--project",
                        "test-tabular",
                        "--batch",
                        "empty",
                        "--run-id",
                        "empty-batch",
                    ],
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                )

            self.assertIn("Batch manifest is empty:", error)
            self.assertNotIn("exactly one data row", error)
            run_paths_mock.assert_not_called()
            subprocess_mock.assert_not_called()
            self.assertFalse(os.path.lexists(artifact_root / "runs" / "empty-batch"))

    def test_config_validate_succeeds_for_pilot_project(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            exit_code, output = self._run_cli(["config", "validate"], Path(tmp_dir) / "artifacts")

        self.assertEqual(exit_code, 0)
        self.assertTrue(json.loads(output)["valid"])

    def test_tabular_feature_column_config_is_ordered_and_fail_closed(self) -> None:
        self.assertEqual(
            validate_tabular_feature_columns(["feature_b", "feature_a"]),
            ["feature_b", "feature_a"],
        )

        invalid_values = (
            None,
            "feature_a",
            [],
            [""],
            ["   "],
            ["feature_a", 1],
            ["feature_a", "feature_a"],
            ["split_set"],
        )
        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_tabular_feature_columns(value)

    def test_tabular_project_validation_rejects_missing_feature_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            self._write_tabular_slurm_workspace(workspace_root)
            models_path = workspace_root / "project" / "test-tabular" / "config" / "models.yaml"
            models_document = load_yaml(models_path)
            del models_document["models"]["default"]["feature_columns"]
            write_yaml(models_path, models_document)

            bundle = load_project_bundle("test-tabular", workspace_root)
            errors = validate_project_bundle(bundle, root=workspace_root)

        self.assertIn(
            "config/models.yaml models.default.feature_columns must be an ordered, nonempty YAML sequence of strings.",
            errors,
        )

    def test_all_indexed_public_project_overlays_validate(self) -> None:
        result = subprocess.run(
            ["git", "ls-files", "-z", "--", "project"],
            cwd=WORKSPACE_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        indexed_overlays = sorted(
            {
                parts[1]
                for path in result.stdout.split("\0")
                if path and len(parts := Path(path).parts) > 1
            }
        )

        self.assertEqual(indexed_overlays, list(PUBLIC_PROJECT_OVERLAYS))
        for project_name in PUBLIC_PROJECT_OVERLAYS:
            with self.subTest(project=project_name):
                bundle = load_project_bundle(project_name, WORKSPACE_ROOT)
                self.assertEqual(validate_project_bundle(bundle, root=WORKSPACE_ROOT), [])
                if project_name != "project-pilot-bids":
                    self.assertEqual(
                        bundle["models"]["models"]["default"]["feature_columns"],
                        TABULAR_PREDICTOR_COLUMNS,
                    )

    def test_validate_project_bundle_accepts_deepprep_bold_for_fmripost_aroma(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            bundle = self._write_bids_validation_fixture(workspace_root, derivative_name="deepprep-bold")

            errors = validate_project_bundle(bundle, root=workspace_root)

        self.assertEqual(errors, [])

    def test_validate_project_bundle_accepts_fmriprep_for_fmripost_aroma(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            bundle = self._write_bids_validation_fixture(workspace_root, derivative_name="fmriprep")

            errors = validate_project_bundle(bundle, root=workspace_root)

        self.assertEqual(errors, [])

    def test_public_pilot_feat_batch_keeps_preprocessing_subject_sessions(self):
        project = WORKSPACE_ROOT / "project/project-pilot-bids"
        analysis = load_yaml(project / "config/analysis.yaml", resolve_env=False)["analysis"]
        name = analysis["stages"]["first_level"]["default_batch"]
        batches = project / "manifests/batches"
        feat = core_cli._read_analysis_table(batches / f"{name}.tsv")
        preprocess = read_manifest_table(batches / "fmripost_aroma_subject_sessions.tsv")
        self.assertEqual(preprocess.columns, ("subject_id", "session_id"))
        self.assertEqual(feat.rows, tuple(row | {"task_id": "task-study", "run_id": "run-01"} for row in preprocess.rows))

    def test_batch_show_reads_tsv_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            exit_code, output = self._run_cli(["batch", "show"], Path(tmp_dir) / "artifacts")

        payload = json.loads(output)
        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["name"], "fmripost_aroma_subject_sessions")
        self.assertEqual(payload["row_count"], 2)
        self.assertEqual(payload["columns"], ["subject_id", "session_id"])
        self.assertEqual(
            payload["rows"],
            [
                {"subject_id": "sub-001", "session_id": "ses-01"},
                {"subject_id": "sub-002", "session_id": "ses-01"},
            ],
        )

    def _bids_submission_fixture(self):
        self.enterContext(mock.patch.dict(os.environ, {}, clear=True))
        self.enterContext(mock.patch("shutil.which", return_value=None))
        for target in ("subprocess.run", "subprocess.Popen", "research_platform.core.cli.execute_stage_plan",
                       "research_platform.core.cli.execute_submit_plan"):
            self.enterContext(mock.patch(target, side_effect=AssertionError))
        workspace = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        project = self._write_bids_discovery_workspace(workspace)
        batch = project / "manifests/batches/discovered_batch.tsv"
        batch.write_text("subject_id\tsession_id\nsub-001\tses-01\nsub-002\tses-01\n")

        def cli(mode, run_id, *options, roots=SLURM_ROOTS):
            return self._run_cli_for_workspace(
                ["run", mode, "preprocess", "bids", "--run-id", run_id, *options],
                workspace_root=workspace, artifact_root=workspace / "artifacts", extra_env=roots,
            )

        return workspace / "artifacts/runs", batch, cli

    def _bids_profile_fixture(self, *, deep=True, target_default=None):
        self.enterContext(mock.patch.object(core_cli, "_load_default_hpc_settings", return_value=None))
        for module in ("cli", "config"):
            target = f"research_platform.core.{module}.apply_hpc_target_defaults"
            self.enterContext(mock.patch(target, return_value=target_default))
        runs, batch, cli = self._bids_submission_fixture()
        config = batch.parents[2] / "config"
        prep = load_yaml(config / "preprocessing.yaml")
        if deep:
            dataset = load_yaml(config / "dataset.yaml", resolve_env=False)
            del dataset["dataset"]["input_derivative"]
            write_yaml(config / "dataset.yaml", dataset)
            prep["preprocessing"].update(
                tool="deepprep", tool_adapter="research_platform.neuro.deepprep.adapter:DeepPrepAdapter",
                inputs={"fs_license_file": "example"}, tool_options={}, runtime_profile="custom",
            )
            batch.write_text("subject_id\ttask_id\nsub-001\ttask-rest\n")
            write_yaml(config / "preprocessing.yaml", prep)
        compute = load_yaml(config / "compute.yaml", resolve_env=False)["compute"]
        compute["slurm"]["environment"] = {"TMPDIR": "/host/tmp", "LAB_CACHE": "/host/cache"}
        return runs, config / "compute.yaml", compute, cli

    def test_initial_controls_for_fresh_plans_and_owned_submit_previews(self):
        bids, _, _, preprocess = self._bids_profile_fixture(deep=False)
        tabular, _, _, submit = self._tabular_submit_fixture()
        for mode in ("plan", "local", "slurm", "submit"):
            with self.subTest(mode=mode):
                self.assertEqual(preprocess(mode, mode)[0], 0)
                if mode == "submit":
                    self.assertEqual(submit(mode)[0], 0)
                else:
                    code, _ = self._run_cli_for_workspace(
                        ["run", mode, "analysis", "tabular", "--analysis", "summary", "--run-id", mode],
                        workspace_root=tabular.parents[1], artifact_root=tabular.parent, extra_env=SLURM_ROOTS,
                    )
                    self.assertEqual(code, 0)
                for runs in (bids, tabular):
                    run = runs / mode
                    self.assertFalse((runs / f".{mode}.claim").exists())
                    self.assertEqual(load_yaml(run / "status.yaml")["state"], "planned")
                    self.assertEqual(stat.S_IMODE((run / "run-manifest.yaml").stat().st_mode), 0o600)
                    self.assertEqual((run / "submit.sbatch").exists(), mode in ("slurm", "submit"))
                self.assertEqual(stat.S_IMODE((tabular / mode / "execute.sh").stat().st_mode), 0o700)

    def test_initial_controls_refuse_occupied_files_changed_roots_or_claims(self):
        bids, _, _, preprocess = self._bids_profile_fixture(deep=False)
        tabular, _, _, submit = self._tabular_submit_fixture()
        mkdir = Path.mkdir
        for kind, runs in (("bids", bids), ("tabular", tabular)):
            for mode in ("slurm", "submit"):
                files = ["run-manifest.yaml", "status.yaml", "submit.sbatch"]
                if kind == "tabular":
                    files.append("execute.sh")
                cases = [(name, form) for name in files for form in ("existing", "link", "hard", "broken")]
                cases.extend([("root", "replaced"), ("root", "redirected"), ("claim", "changed")])
                if mode == "submit":
                    cases.extend([("claim", "missing"), ("claim", "filled")])
                for index, (name, form) in enumerate(cases):
                    run = runs / f"{mode}-{index}"
                    sentinel = runs.parent / f"sentinel-{run.name}"
                    sentinel.parent.mkdir(exist_ok=True)
                    sentinel.write_bytes(b"preserve")
                    sentinel.chmod(0o600)
                    inserted = []

                    def inject(path, *args, **kwargs):
                        mkdir(path, *args, **kwargs)
                        if path != run / "logs":
                            return
                        inserted.append(name)
                        if name == "root":
                            run.rename(run.with_suffix(".original"))
                            if form == "redirected":
                                run.symlink_to(run.with_suffix(".original"), target_is_directory=True)
                            else:
                                mkdir(run)
                        elif name == "claim":
                            claim = runs / f".{run.name}.claim"
                            if form == "filled":
                                (claim / "keep").touch()
                            else:
                                if mode == "submit":
                                    claim.rename(run.with_suffix(".previous"))
                                if form != "missing":
                                    mkdir(claim)
                        elif form == "existing":
                            (run / name).write_bytes(b"preserve")
                        elif form == "hard":
                            (run / name).hardlink_to(sentinel)
                        else:
                            (run / name).symlink_to(sentinel if form == "link" else run / "absent")

                    with self.subTest(kind=kind, mode=mode, name=name, form=form), mock.patch.object(Path, "mkdir", inject):
                        with self.assertRaises(SystemExit):
                            if kind == "bids":
                                preprocess(mode, run.name)
                            elif mode == "submit":
                                submit(run.name)
                            else:
                                self._run_cli_for_workspace(
                                    ["run", mode, "analysis", "tabular", "--analysis", "summary", "--run-id", run.name],
                                    workspace_root=runs.parents[1], artifact_root=runs.parent, extra_env=SLURM_ROOTS,
                                )
                        self.assertEqual(inserted, [name])
                        self.assertEqual(sentinel.read_bytes(), b"preserve")
                        self.assertEqual(stat.S_IMODE(sentinel.stat().st_mode), 0o600)
                        self.assertFalse((run / "absent").exists())
                        if name in files and form != "broken":
                            self.assertEqual((run / name).read_bytes(), b"preserve")
                        for control in set(files) - {name}:
                            self.assertFalse((run / control).exists())

    def test_initial_controls_preserve_prior_submission_evidence(self):
        bids, _, _, preprocess = self._bids_profile_fixture(deep=False)
        tabular, _, _, _ = self._tabular_submit_fixture()
        for runs in (bids, tabular):
            runs.mkdir(parents=True, exist_ok=True)
            for case in ("empty", "broken", "intent"):
                job = runs / f".{case}.job"
                if case == "broken":
                    job.symlink_to(runs / "absent")
                else:
                    job.mkdir()
                    if case == "intent":
                        (job / "intent").write_bytes(b"preserve")
                with self.subTest(bids=runs == bids, case=case):
                    with self.assertRaisesRegex(SystemExit, "submission attempt already exists"):
                        if runs == bids:
                            preprocess("local", case, "--execute")
                        else:
                            self._run_cli_for_workspace(
                                ["run", "plan", "preprocess", "tabular", "--run-id", case],
                                workspace_root=runs.parents[1], artifact_root=runs.parent,
                            )
                    self.assertFalse((runs / case).exists())
                    self.assertTrue(job.is_symlink() if case == "broken" else job.is_dir())
                    if case == "intent":
                        self.assertEqual((job / "intent").read_bytes(), b"preserve")

    def test_initial_controls_retain_claim_if_status_link_may_have_succeeded(self):
        self._bids_profile_fixture(deep=False)
        runs, _, _, _ = self._tabular_submit_fixture()
        link, unlink, lstat = os.link, Path.unlink, os.lstat
        for case in ("existing", "before", "linked", "unknown", "cleanup", "cleaned"):
            status = runs / case / "status.yaml"
            claim = runs / f".{case}.claim"
            lost = False

            def publish(src, dst, **kwargs):
                nonlocal lost
                if case == "existing" and dst == status.with_name("run-manifest.yaml"):
                    status.write_bytes(b"preserve")
                if dst == status and case == "before":
                    raise OSError("link unavailable")
                link(src, dst, **kwargs)
                if dst == status and case in ("linked", "unknown"):
                    lost = True
                    raise OSError("lost link response")

            def inspect(path, **kwargs):
                if case == "unknown" and lost and path == status:
                    raise OSError("status unavailable")
                return lstat(path, **kwargs)

            def cleanup(path, **kwargs):
                if status.exists() and path.samefile(status):
                    if case == "cleanup":
                        raise OSError("cleanup unavailable")
                    if case == "cleaned":
                        unlink(path, **kwargs)
                        raise OSError("lost cleanup response")
                unlink(path, **kwargs)

            with (
                self.subTest(case=case),
                mock.patch("os.link", side_effect=publish),
                mock.patch("os.lstat", inspect),
                mock.patch.object(Path, "unlink", cleanup),
                mock.patch.object(core_cli, "tabular_atomic_no_replace_support_error", return_value=None),
            ):
                def execute():
                    return self._run_cli_for_workspace(
                        ["run", "local", "preprocess", "tabular", "--run-id", case, "--execute"],
                        workspace_root=runs.parents[1], artifact_root=runs.parent,
                    )

                if case == "existing":
                    with self.assertRaisesRegex(SystemExit, "status.yaml already exists"):
                        execute()
                    self.assertFalse(claim.exists())
                    self.assertEqual(status.read_bytes(), b"preserve")
                elif case == "before":
                    with self.assertRaisesRegex(SystemExit, "link unavailable"):
                        execute()
                    self.assertFalse(claim.exists())
                    self.assertFalse(status.exists())
                else:
                    code, output = execute()
                    self.assertNotEqual(code, 0)
                    recovery = json.loads(output)
                    self.assertIn("recovery", recovery["error"])
                    self.assertEqual(recovery["claim"], str(claim))
                    self.assertEqual(recovery["recovery_path"], str(status))
                    self.assertTrue(claim.is_dir())
                    self.assertEqual(load_yaml(status)["state"], "planned")
                    self.assertEqual(status.stat().st_nlink, 2 if case == "cleanup" else 1)

    def test_initial_controls_interrupted_preview_and_execution(self):
        _, _, _, preprocess = self._bids_profile_fixture(deep=False)
        runs, _, _, _ = self._tabular_submit_fixture()
        for case in ("bids", "tabular", "execute"):
            with (
                self.subTest(case=case),
                mock.patch("os.fsync", side_effect=KeyboardInterrupt),
                mock.patch.object(core_cli, "tabular_atomic_no_replace_support_error", return_value=None),
            ):
                try:
                    if case == "execute":
                        code, output = self._run_cli_for_workspace(
                            ["run", "local", "preprocess", "tabular", "--run-id", case, "--execute"],
                            workspace_root=runs.parents[1], artifact_root=runs.parent,
                        )
                        self.assertEqual(code, 130)
                        self.assertIn("interrupted", output)
                        self.assertTrue((runs / ".execute.claim").is_dir())
                    else:
                        with self.assertRaisesRegex(SystemExit, "interrupted"):
                            if case == "bids":
                                preprocess("plan", case)
                            else:
                                self._run_cli_for_workspace(
                                    ["run", "plan", "preprocess", "tabular", "--run-id", case],
                                    workspace_root=runs.parents[1], artifact_root=runs.parent,
                                )
                except KeyboardInterrupt:
                    self.fail("raw interrupt escaped the CLI")

    def test_initial_controls_rechecked_after_directory_sync_before_execution(self):
        bids, _, _, preprocess = self._bids_profile_fixture(deep=False)
        tabular, _, _, _ = self._tabular_submit_fixture()
        sync = os.fsync
        for runs in (bids, tabular):
            for case in ("sync", "status", "script", "work", "claim", "job"):
                if runs == bids and case == "script":
                    continue
                run = runs / case
                status = run / "status.yaml"
                claim = runs / f".{case}.claim"
                injected = []

                def change(fd):
                    sync(fd)
                    if not status.exists() or not stat.S_ISDIR(os.fstat(fd).st_mode):
                        return
                    injected.append(case)
                    if case == "sync":
                        raise OSError("directory sync failure")
                    if case == "status":
                        status.write_text("job_id: '803'\n")
                    elif case == "script":
                        (run / "execute.sh").write_bytes(b"changed")
                    elif case == "job":
                        (runs / f".{case}.job").mkdir()
                    elif case == "work":
                        (run / "work").rename(run / "prior")
                        (run / "work").mkdir()
                    else:
                        if runs == tabular:
                            claim.rename(run.with_suffix(".prior"))
                        claim.mkdir()

                with (
                    self.subTest(kind="bids" if runs == bids else "tabular", case=case),
                    mock.patch("os.fsync", side_effect=change),
                    mock.patch.object(core_cli, "tabular_atomic_no_replace_support_error", return_value=None),
                    mock.patch("subprocess.run", side_effect=AssertionError("unexpected launch")) as launch,
                ):
                    if runs == bids:
                        with self.assertRaises(SystemExit):
                            preprocess("local", case, "--execute")
                    else:
                        code, output = self._run_cli_for_workspace(
                            ["run", "local", "preprocess", "tabular", "--run-id", case, "--execute"],
                            workspace_root=runs.parents[1], artifact_root=runs.parent,
                        )
                        self.assertNotEqual(code, 0)
                        recovery = json.loads(output)
                        self.assertIn("recovery", recovery["error"])
                        self.assertEqual(recovery["claim"], str(claim))
                        self.assertEqual(recovery["recovery_path"], str(status))
                        self.assertTrue(claim.is_dir())
                    self.assertEqual(injected, [case])
                    launch.assert_not_called()
                    if case == "status":
                        self.assertEqual(status.read_text(), "job_id: '803'\n")

    def test_bids_walltime_matches_controller_and_unit(self):
        runs, path, compute, cli = self._bids_profile_fixture(deep=False)
        for i, (value, expected) in enumerate((
            (None, None), (65, "65m"), ("00:30", "1m"), ("90:00", "90m"), ("01:04:01", "65m"),
            ("1-03", "27h"), ("1-03:10", "1630m"), ("2-00:00:00", "2d"), ("1-03:00:59", "1621m"),
            ("00:61:60", "62m"), ("596523:14:07", "35791395m"),
        )):
            with self.subTest(value=value):
                if value is None:
                    compute["slurm"].pop("time")
                else:
                    compute["slurm"]["time"] = value
                write_yaml(path, {"compute": compute})
                run = runs / f"duration-{i}"
                self.assertEqual(cli("slurm", run.name)[0], 0)
                manifest = load_yaml(run / "run-manifest.yaml", resolve_env=False)
                script = (run / "submit.sbatch").read_text()
                self.assertIn(f"#SBATCH --time={value or '02:00:00'}\n", script)
                rule = manifest["tool"]["runtime_metadata"]["execution_rule_name"]
                overrides = [arg for arg in manifest["execution"]["command"] if ":runtime=" in arg]
                self.assertEqual(overrides, [f"{rule}:runtime={expected}"] if expected else [])

    def test_bids_walltime_rejects_invalid_requests_before_writes(self):
        runs, path, compute, cli = self._bids_profile_fixture(deep=False)
        for i, value in enumerate((
            0, "00:00", "0-00", "2h", "-1", "UNLIMITED", "1:2:3:4", "1-", "1::1",
            True, 1.5, None, "", " 10", "10 ", "20\n", "٣٠", "596523:14:08", "9" * 5000,
        )):
            with self.subTest(value=str(value)[:20]):
                compute["slurm"]["time"] = value
                path.write_text(json.dumps({"compute": compute}))
                with self.assertRaisesRegex(SystemExit, "slurm.time"):
                    cli("slurm", f"invalid-{i}", "--subject-id", "001")
                self.assertFalse(runs.exists())
        compute["slurm"]["time"] = "0:00"
        write_yaml(path, {"compute": compute})
        for options in ((), ("--discover", "--batch", "new")):
            with self.assertRaisesRegex(SystemExit, "slurm.time"):
                cli("submit", "invalid", *options)
        self.assertFalse((path.parents[1] / "manifests/batches/new.tsv").exists())
        self.assertFalse(runs.exists())
        self.assertEqual(cli("local", "local")[0], 0)

    def test_bids_walltime_requires_one_active_template_directive(self):
        runs, _, _, cli = self._bids_profile_fixture(deep=False)
        template = runs.parents[1] / "ops/slurm/job_templates/sbatch.job.sh"
        correct = "#SBATCH --time={{ time }}"
        for i, header in enumerate((
            "", "#SBATCH --time=0", "#SBATCH --time=05:00:00", "# " + correct, " " + correct,
            "setup\n" + correct, "#SBATCH --time {{ time }}", "#SBATCH -t {{ time }}",
            correct + "\n" + correct, correct + "\n#SBATCH -t0", correct + "\n#SLURM --time=0",
            correct + "\n#SBATCH --nodes=2 --time 0", "#SBATCH --nodes=2 --time={{ time }}",
        )):
            with self.subTest(header=header):
                template.write_text("#!/bin/sh\n" + header + "\n{{ command }}\n")
                run = runs / f"bad-{i}"
                with self.assertRaisesRegex(SystemExit, "--time"):
                    cli("slurm", run.name)
                self.assertFalse((run / "run-manifest.yaml").exists())
                self.assertFalse((run / "submit.sbatch").exists())
        template.write_text("#!/bin/sh\r\n# comment\r\n\t\r\n#SBATCH\t--time={{ time }}  \r\n{{ command }}\r\n")
        self.assertEqual(cli("submit", "good")[0], 0)

    def test_bids_walltime_rejects_inconsistent_legacy_templates_before_transfer(self):
        runs, _, _, cli = self._bids_profile_fixture(deep=False)
        for mode in ("stage", "submit"):
            run = runs / mode
            self.assertEqual(cli("slurm", mode)[0], 0)
            script = run / "submit.sbatch"
            script.write_bytes(script.read_bytes().replace(b"#SBATCH --time=02:00:00", b"#SBATCH --time=0"))
            manifest = load_yaml(run / "run-manifest.yaml", resolve_env=False)
            manifest["plan_identity"] = core_cli.build_plan_identity(
                manifest, execute_script=None, slurm_script=script.read_bytes(),
            )
            write_yaml(run / "run-manifest.yaml", manifest)
            with self.subTest(mode=mode), self.assertRaisesRegex(SystemExit, "--time"):
                if mode == "stage":
                    self._run_cli_for_workspace(
                        ["hpc", "stage", "--run-id", mode, "--execute"],
                        workspace_root=runs.parents[1], artifact_root=runs.parent, extra_env=SLURM_ROOTS,
                    )
                else:
                    cli("submit", mode, "--execute")
            self.assertFalse((run / "hpc").exists())

    def test_bids_walltime_rechecks_saved_requests_before_transfer(self):
        runs, path, compute, cli = self._bids_profile_fixture()
        compute["slurm"]["time"] = "90:00"
        write_yaml(path, {"compute": compute})
        self.assertEqual(cli("slurm", "review")[0], 0)
        run = runs / "review"
        manifest = load_yaml(run / "run-manifest.yaml", resolve_env=False)
        command = manifest["execution"]["command"]
        self.assertIn(":runtime=90m", command[-3])
        command[-3] = command[-3].replace("90m", "90h")
        manifest["plan_identity"] = core_cli.build_plan_identity(
            manifest, execute_script=None, slurm_script=(run / "submit.sbatch").read_bytes(),
        )
        write_yaml(run / "run-manifest.yaml", manifest)
        with self.assertRaisesRegex(SystemExit, "slurm.time"):
            cli("submit", "review", "--execute")
        self.assertFalse((run / "hpc").exists())

    def test_bids_profile_preserves_job_settings_in_slurm_and_preparation(self):
        runs, path, compute, cli = self._bids_profile_fixture()
        block = {
            "execution_backend": "apptainer", "environment": {"TMPDIR": "/tool/tmp", "LABEL": "inside"},
            "modules": "apptainer", "pre_activate_commands": "export SITE=ready",
            "prepare_directories": ["/host/prepare"],
        }
        compute["tool_profiles"] = {"custom": {"slurm": block}}
        write_yaml(path, {"compute": compute})
        self.assertEqual(cli("slurm", "profile")[0], 0)
        plan = load_yaml(runs / "profile/run-manifest.yaml")
        self.assertEqual(plan["tool"]["runtime_profile"], {"name": "custom", "config": {"slurm": block}})
        scripts = [(runs / "profile/submit.sbatch").read_text()]
        profile = mock.Mock(role="login")
        profile.name = "site"
        with (
            mock.patch.object(core_cli, "_load_hpc_profile", return_value=(profile, Path("example.yaml"), "login")),
            mock.patch.object(core_cli, "build_ssh_command", return_value=["ssh", "site"]) as ssh,
        ):
            for command in (["container", "prepare"], ["prepare-container"]):
                self.assertEqual(self._run_cli_for_workspace(
                    ["hpc", *command, "--project", "test-bids"], workspace_root=runs.parents[1],
                    artifact_root=runs.parent, extra_env=SLURM_ROOTS,
                )[0], 0)
                scripts.append(ssh.call_args.kwargs["remote_command"])
        for index, script in enumerate(scripts):
            with self.subTest(index=index):
                for fragment in ("/host/tmp", "/host/cache", "module load apptainer", "export SITE=ready", "/host/prepare"):
                    self.assertIn(fragment, script)
                self.assertNotIn("/tool/tmp", script)
                self.assertNotIn("LABEL=", script)

    def test_bids_profile_invalid_declarations_fail_before_render(self):
        runs, path, compute, cli = self._bids_profile_fixture()
        invalid = [
            [], {"other": {}}, {"custom": []}, {"custom": {"slurm": []}}, {"custom": {"local": None}},
            {"custom": {"slurm": {"container": {"enabled": False}}}},
            {"custom": {"slurm": {"execution_backend": None}}},
            {"custom": {"slurm": {"execution_backend": " "}}},
            {"custom": {"slurm": {"environment": {"NXF_HOME": "/other"}}}},
            {"custom": {"slurm": {"nextflow": None}}},
            {"custom": {"slurm": {"nextflow": {"container_home": "/other"}}}},
            {"custom": {"slurm": {"nextflow": {"enabled": "maybe"}}}},
        ]
        invalid.extend({"custom": {"slurm": {"environment": env}}} for env in (
            [], {"": "val"}, {"K": ""}, {"K": "a", " K": "b"}, {" K ": "x"}, {"K": []}, {"A B": "x"}, {"K": "x,y"},
        ))
        invalid.extend({"custom": {"slurm": {key: value}}} for key, value in (
            ("modules", [""]), ("modules", {"site": True}), ("modules", [42]),
            ("pre_activate_commands", False), ("pre_activate_commands", ["cmd", None]),
            ("prepare_directories", "/scratch"), ("prepare_directories", [False]),
        ))
        for index, profiles in enumerate(invalid):
            # JSON preserves padded keys verbatim for the configuration reader.
            path.write_text(json.dumps({"compute": compute | {"tool_profiles": profiles}}))
            with self.subTest(profiles=profiles):
                with self.assertRaisesRegex(SystemExit, "tool_profiles|environment") as error:
                    cli("slurm", f"invalid-{index}")
                self.assertNotIn("input_derivative", str(error.exception))
        self.assertFalse(runs.exists())
        write_yaml(path, {"compute": compute | {"tool_profiles": {"custom": {"local": {}}}}})
        self.assertEqual(cli("plan", "local")[0], 0)
        block = {"nextflow": {"enabled": False}, "environment": {"NXF_HOME": "/other"}}
        write_yaml(path, {"compute": compute | {"tool_profiles": {"custom": {"slurm": block}}}})
        self.assertEqual(cli("slurm", "disabled")[0], 0)

    def test_bids_profile_host_names_cannot_alias(self):
        _, path, compute, cli = self._bids_profile_fixture()
        for index, settings in enumerate(({" TMPDIR ": "x"}, {"TMPDIR": "a", " TMPDIR ": "b"})):
            compute["slurm"]["environment"] = settings
            path.write_text(json.dumps({"compute": compute}))
            with self.subTest(settings=settings), self.assertRaisesRegex(SystemExit, "environment"):
                cli("slurm", f"bad-{index}")

    def test_bids_profile_target_preserves_invalid_overrides_for_validation(self):
        target = {"name": "example", "slurm": {"environment": {"TMPDIR": "/site", "SITE": "ready"}}}
        runs, path, compute, cli = self._bids_profile_fixture(target_default=target)
        invalid = ({"TMPDIR": "/first", " TMPDIR ": "/second"}, {"TMPDIR": ""}, {"TMPDIR": []})
        for index, settings in enumerate(invalid):
            compute["slurm"]["environment"] = settings
            path.write_text(json.dumps({"compute": compute}))
            with self.subTest(settings=settings), self.assertRaisesRegex(SystemExit, "environment"):
                cli("slurm", f"bad-{index}")
        compute["slurm"]["environment"] = {"TMPDIR": "/project"}
        write_yaml(path, {"compute": compute})
        self.assertEqual(cli("slurm", "override")[0], 0)
        script = (runs / "override/submit.sbatch").read_text()
        self.assertIn('export TMPDIR="/project"', script)
        self.assertIn('export SITE="ready"', script)

    def test_bids_profile_aroma_requires_host_settings_in_compute(self):
        runs, path, compute, cli = self._bids_profile_fixture(deep=False)
        compute["tool_profiles"] = {"other": {"slurm": {"environment": {"NOTE": "unrelated"}}}}
        write_yaml(path, {"compute": compute})
        self.assertEqual(cli("slurm", "unrelated")[0], 0)
        self.assertNotIn("NOTE=", (runs / "unrelated/submit.sbatch").read_text())
        setup = {"modules": ["apptainer"], "pre_activate_commands": ["export SITE=ready"]}
        compute["tool_profiles"]["fmripost_aroma"] = {"slurm": setup}
        write_yaml(path, {"compute": compute})
        self.assertEqual(cli("slurm", "setup")[0], 0)
        script = (runs / "setup/submit.sbatch").read_text()
        self.assertIn("module load apptainer", script)
        self.assertIn("export SITE=ready", script)
        compute["tool_profiles"]["fmripost_aroma"] = {"slurm": {"environment": {"LABEL": "inside"}}}
        write_yaml(path, {"compute": compute})
        with self.assertRaisesRegex(SystemExit, "compute.slurm.environment"):
            cli("slurm", "unsupported")
        for key, value in (
            ("execution_backend", "singularity"), ("image", "demo.sif"),
            ("container", {"enabled": False}), ("nextflow", {"enabled": True}),
        ):
            compute["tool_profiles"]["fmripost_aroma"] = {"slurm": {key: value}}
            write_yaml(path, {"compute": compute})
            with self.subTest(key=key), self.assertRaisesRegex(SystemExit, "RP_FMRIPOST_AROMA"):
                cli("slurm", f"unsupported-{key}")

    def test_bids_requires_a_profile_before_planning_or_discovery(self):
        runs, batch, cli = self._bids_submission_fixture()
        for mode, extra in (
            ("slurm", ()), ("submit", ()), ("submit", ("--execute",)),
            ("submit", ("--discover", "--batch", "new")),
        ):
            for options in (("--role=robot",), ("--config", "unused.yaml"), ("--config=unused.yaml", "--role=login")):
                with self.subTest(mode=mode, extra=extra, options=options):
                    with self.assertRaisesRegex(SystemExit, "--profile"):
                        cli(mode, "fresh", *options, *extra)
                    self.assertFalse(runs.exists())
                    self.assertFalse(batch.with_name("new.tsv").exists())

    def test_bids_submission_checks_transfer_target_before_discovery(self):
        runs, batch, cli = self._bids_submission_fixture()
        config = runs.parents[1] / "site.yaml"
        write_yaml(config, {"profiles": {"site": {"host": "site:node", "user": "analyst"}}})
        for name, env in (("plain", {"RP_HPC_HOST": "site.example:22"}),
                          ("profile", {"RP_HPC_PROFILE": "site", "RP_SSH_CONFIG": "site.yaml"})):
            with self.subTest(name=name):
                with self.assertRaisesRegex(SystemExit, "SSH alias"):
                    cli("submit", name, "--discover", "--batch", name, roots=SLURM_ROOTS | env)
                self.assertFalse(batch.with_name(f"{name}.tsv").exists())
                self.assertFalse((runs / name).exists())
        for field, value in (("host", True), ("port", 22.9)):
            write_yaml(config, {"profiles": {"site": {"host": "site", field: value}}})
            with self.subTest(field=field):
                with self.assertRaisesRegex(SystemExit, field):
                    cli("submit", field, "--discover", "--batch", field, "--profile", "site", "--config", str(config))
                self.assertFalse(batch.with_name(f"{field}.tsv").exists())
                self.assertFalse((runs / field).exists())

    def test_bids_submission_rejects_invalid_profiles_before_any_run_or_discovery_writes(self):
        runs, batch, cli = self._bids_submission_fixture()
        config = runs.parents[1] / "site.yaml"
        env = SLURM_ROOTS | {"RP_HPC_PROFILE": "site", "RP_SSH_CONFIG": "site.yaml"}
        for case, extra_key in (("missing", None), ("duplicate", "host"), ("quoted", "'host'")):
            if extra_key:
                config.write_text(f"profiles:\n  site:\n    host: one.example\n    {extra_key}: two.example\n")
            for mode in ("slurm", "submit", "discover"):
                with self.subTest(case=case, mode=mode):
                    run_id = f"{case}-{mode}"
                    with self.assertRaisesRegex(SystemExit, "SSH profile config|YAML line"):
                        if mode == "discover":
                            cli("submit", run_id, "--discover", "--batch", run_id, roots=env)
                        else:
                            cli(mode, run_id, "--subject-id", "001", "--profile", "site", "--config", str(config))
                    self.assertFalse(batch.with_name(f"{run_id}.tsv").exists())
                    self.assertFalse(runs.exists())
        for mode in ("plan", "local"):
            self.assertEqual(cli(mode, mode, roots=env)[0], 0)
        self.assertEqual(cli("slurm", "offline", roots=SLURM_ROOTS | {"RP_HPC_HOST": ""})[0], 0)
        write_yaml(config, {"profiles": {"site": {"host": "cluster.example"}}})
        code, _ = cli("submit", "ready", "--discover", "--batch", "ready", roots=env | {"RP_HPC_HOST": ""})
        self.assertEqual(code, 0)
        self.assertTrue(batch.with_name("ready.tsv").is_file())

    def test_new_submission_requires_a_target_before_writing(self):
        env = SLURM_ROOTS | {"RP_HPC_HOST": ""}
        runs, batch, cli = self._bids_submission_fixture()
        for name, extra in (("existing", ()), ("discover", ("--batch", "new", "--discover"))):
            with self.subTest(name=name):
                with self.assertRaisesRegex(SystemExit, "SSH host or profile"):
                    cli("submit", name, *extra, roots=env)
                self.assertFalse(batch.with_name("new.tsv").exists())
                self.assertFalse(runs.exists())
        runs, _, _, submit = self._tabular_submit_fixture()
        with self.assertRaisesRegex(SystemExit, "SSH host or profile"):
            submit("missing", roots=env)
        self.assertFalse(runs.exists())

    def test_bids_submission_preprocessing_rejects_unreviewed_inputs(self):
        runs, batch, cli = self._bids_submission_fixture()
        for name in ("unfiltered", "dry", "relative", "residue", "linked", "script", "legacy"):
            with self.subTest(name=name):
                cli("slurm", name, *(["--dry-run"] if name == "dry" else []), roots={} if name == "relative" else SLURM_ROOTS)
                run = runs / name
                original = batch.read_bytes()
                if name == "unfiltered":
                    batch.write_bytes(original.replace(b"sub-001", b"sub-003"))
                elif name == "residue":
                    (run / "hpc").mkdir()
                elif name == "linked":
                    (run / "hpc").symlink_to(runs)
                elif name == "script":
                    os.link(run / "submit.sbatch", runs / "copy")
                elif name == "legacy":
                    manifest = load_yaml(run / "run-manifest.yaml")
                    manifest.pop("plan_identity")
                    write_yaml(run / "run-manifest.yaml", manifest)
                with self.assertRaises(SystemExit):
                    cli("submit", name, "--execute")
                batch.write_bytes(original)
                self.assertFalse((run / "hpc/stage").exists())
                self.assertFalse((runs / f".{name}.claim").exists())

    def test_bids_submission_preprocessing_claim_and_status_rechecked(self):
        runs, _, cli = self._bids_submission_fixture()
        for name in ("claim", "job", "failure", "root", "success"):
            with self.subTest(name=name):
                cli("slurm", name, "--subject-id", "001")
                run = runs / name
                claim = runs / f".{name}.claim"

                def transfer(plan):
                    self.assertTrue(claim.is_dir())
                    if name == "claim":
                        claim.rename(runs / "original-claim")
                        claim.mkdir()
                    if name in ("job", "failure"):
                        status = load_yaml(run / "status.yaml")
                        write_yaml(run / "status.yaml", status | {"job_id": "456"})
                    if name == "root":
                        run.rename(runs / "original-root")
                        shutil.copytree(runs / "original-root", run)
                    return _successful_stage(plan) | {"ok": name != "failure"}

                with mock.patch("research_platform.core.cli.execute_stage_plan", side_effect=transfer) as stage:
                    if name == "success":
                        with mock.patch("research_platform.core.cli.execute_submit_plan", side_effect=_successful_submit) as submit:
                            self.assertEqual(cli("submit", name, "--subject-id", "sub-001", "--execute")[0], 0)
                            submit.assert_called_once()
                    else:
                        with self.assertRaises(SystemExit):
                            cli("submit", name, "--execute")
                stage.assert_called_once()
                self.assertEqual(claim.exists(), name == "claim")
                if name in ("job", "failure"):
                    self.assertEqual(load_yaml(run / "status.yaml")["job_id"], "456")

    def test_bids_submission_parses_once_and_rechecks_unfiltered_bytes_after_transfer(self):
        runs, batch, cli = self._bids_submission_fixture()
        cli("submit", "changed")

        def edit_batch(plan):
            batch.write_bytes(batch.read_bytes().replace(b"sub-001", b"sub-003"))
            return _successful_stage(plan)

        with (
            mock.patch.object(core_cli.bids_batches, "read_runtime_table", wraps=core_cli.bids_batches.read_runtime_table) as read,
            mock.patch.object(core_cli, "execute_stage_plan", side_effect=edit_batch),
        ):
            with self.assertRaisesRegex(SystemExit, "digest changed"):
                cli("submit", "changed", "--execute")
            read.assert_called_once()
        self.assertEqual(load_yaml(runs / "changed/status.yaml")["state"], "planned")

    def test_bids_submission_rechecks_status_after_verifying_reviewed_files(self):
        runs, _, cli = self._bids_submission_fixture()
        verify = core_cli._verify_reviewed_submission_identity
        for timing in ("before", "after"):
            path = runs / timing / "status.yaml"

            def record_job(**kwargs):
                verify(**kwargs)
                if stage.called == (timing == "after"):
                    write_yaml(path, load_yaml(path) | {"job_id": "456", "state": "submitted"})

            with (
                self.subTest(timing=timing),
                mock.patch.object(core_cli, "execute_stage_plan", side_effect=_successful_stage) as stage,
                mock.patch.object(core_cli, "_verify_reviewed_submission_identity", side_effect=record_job),
            ):
                with self.assertRaises(SystemExit):
                    cli("submit", timing, "--execute")
                self.assertEqual(stage.call_count, int(timing == "after"))
                self.assertEqual(load_yaml(path)["job_id"], "456")

    def test_bids_submission_rechecks_scripts_after_writing_staged_status(self):
        _, _, cli = self._bids_submission_fixture()
        write = core_cli.write_status
        for location in ("local", "staged"):
            def edit_script(run, status):
                write(run, status)
                if status["state"] == "staged":
                    base = run if location == "local" else run / "hpc/stage"
                    (base / "submit.sbatch").write_bytes(b"changed")

            with (
                self.subTest(location=location),
                mock.patch.object(core_cli, "execute_stage_plan", side_effect=_successful_stage),
                mock.patch.object(core_cli, "write_status", side_effect=edit_script),
                self.assertRaises(SystemExit),
            ):
                cli("submit", location, "--execute")

    def test_bids_submission_rejects_unsafe_remote_roots(self):
        _, _, cli = self._bids_submission_fixture()
        for index, path in enumerate(("/", "/remote/with space", "/remote/with$variable", "/remote/a;b")):
            with self.subTest(path=path), self.assertRaisesRegex(SystemExit, "remote_workspace_root"):
                cli("submit", f"invalid-{index}", "--execute", roots=SLURM_ROOTS | {"RP_REMOTE_WORKSPACE_ROOT": path})

    def test_bids_submission_rejects_another_valid_plan_during_claim(self):
        runs, _, cli = self._bids_submission_fixture()
        cli("slurm", "swap")
        root = runs / "swap"
        acquire = core_cli.acquire_execution_claim

        def replace_plan(*args):
            claim = acquire(*args)
            manifest = load_yaml(root / "run-manifest.yaml", resolve_env=False)
            manifest["tool"]["name"] = "different"
            manifest["plan_identity"] = core_cli.build_plan_identity(
                manifest, execute_script=None, slurm_script=(root / "submit.sbatch").read_bytes(),
            )
            write_yaml(root / "run-manifest.yaml", manifest)
            return claim

        with mock.patch.object(core_cli, "acquire_execution_claim", side_effect=replace_plan):
            with self.assertRaisesRegex(SystemExit, "run-manifest.yaml changed"):
                cli("submit", "swap", "--execute")
        self.assertFalse((root / "hpc").exists())
        self.assertFalse((runs / ".swap.claim").exists())

    def test_bids_submission_reports_failure_to_persist_stage_error(self):
        runs, _, cli = self._bids_submission_fixture()
        cli("submit", "review")
        with (
            mock.patch.object(core_cli, "execute_stage_plan", side_effect=OSError("transfer failed")),
            mock.patch.object(core_cli, "write_status", side_effect=OSError("disk full")),
            self.assertRaisesRegex(SystemExit, "could not persist stage-failed"),
        ):
            cli("submit", "review", "--execute")
        self.assertFalse((runs / ".review.claim").exists())
        self.assertEqual(load_yaml(runs / "review/status.yaml")["state"], "planned")

    def test_bids_submission_checks_profile_at_review_and_after_transfer(self):
        runs, _, cli = self._bids_submission_fixture()
        config = runs.parents[1] / "synthetic.yaml"
        for mode in ("slurm", "submit"):
            for timing in ("before", "during"):
                name = f"{mode}-{timing}"
                profile = {"host": "cluster.example", "user": "researcher", "port": 2222}
                write_yaml(config, {"profiles": {"site": profile}})
                cli(mode, name, "--profile", "site", "--config", str(config))

                def change_port(plan=None):
                    write_yaml(config, {"profiles": {"site": profile | {"port": 2223}}})
                    if plan:
                        return _successful_stage(plan)

                if timing == "before":
                    change_port()
                with (
                    self.subTest(mode=mode, timing=timing),
                    mock.patch("research_platform.core.cli.execute_stage_plan", side_effect=change_port) as stage,
                    self.assertRaises(SystemExit),
                ):
                    cli("submit", name, "--execute")
                self.assertEqual(stage.call_count, int(timing == "during"))
                self.assertFalse((runs / f".{name}.claim").exists())

    def test_slurm_preprocessing_batch_tracks_staged_input_outside_workspace(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        workspace = root / "workspace"
        artifacts = root / "local-output"
        project = self._write_bids_discovery_workspace(workspace)
        settings = load_yaml(workspace / "WORKSPACE.yaml")
        settings["paths"]["artifacts_root"] = str(artifacts)
        write_yaml(workspace / "WORKSPACE.yaml", settings)
        source = project / "manifests/batches/discovered_batch.tsv"
        source.write_text("subject_id\tsession_id\nsub-001\tses-01\nsub-002\tses-01\n")
        self.enterContext(mock.patch.dict(os.environ, {}, clear=True))
        self.enterContext(mock.patch("shutil.which", return_value=None))
        for target in ("subprocess.run", "subprocess.Popen", "research_platform.core.cli.execute_stage_plan",
                       "research_platform.core.cli.execute_submit_plan"):
            self.enterContext(mock.patch(target, side_effect=AssertionError))
        for run_id, filters in (("all", []), ("one", ["--subject-id", "001"])):
            run = artifacts / "runs" / run_id
            remote = root / "remote-output/runs" / run_id
            shadow = remote / "inputs/discovered_batch-filtered.tsv"
            shadow.parent.mkdir(parents=True)
            shadow.write_text("different rows\n")
            code, _ = self._run_cli_for_workspace(
                ["run", "submit", "preprocess", "bids", "--run-id", run_id, *filters],
                workspace_root=workspace, artifact_root=artifacts,
                extra_env={"RP_REMOTE_WORKSPACE_ROOT": "/cluster/work", "RP_REMOTE_ARTIFACTS_ROOT": str(root / "remote-output")},
            )
            self.assertEqual(code, 0)
            saved = load_yaml(run / "run-manifest.yaml")
            stage = run / "hpc/stage"
            self.assertIn("submission_identity", saved)
            saved.pop("submission_identity")
            self.assertEqual((stage / "run-manifest.yaml").read_bytes(), dump_yaml(saved).encode())
            expected = str(shadow) if filters else str(source.relative_to(workspace))
            self.assertEqual(saved["batch"]["path"], expected)
            self.assertIn(f"batch_manifest={expected}", saved["execution"]["command"])
            if filters:
                local = run / "inputs" / shadow.name
                self.assertEqual(saved["batch"]["local_path"], str(local))
                staged = (stage / "inputs" / shadow.name).read_bytes()
                self.assertEqual(staged, local.read_bytes())
                self.assertIn(b"sub-001\tses-01", staged)
                self.assertNotIn(b"sub-002", staged)
                self.assertEqual(hashlib.sha256(staged).hexdigest(), saved["batch"]["source_sha256"])
            else:
                self.assertNotIn("local_path", saved["batch"])
                self.assertFalse((stage / "inputs").exists())
            self.assertEqual(shadow.read_text(), "different rows\n")

    def _preprocessing_selection_fixture(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        project = self._write_bids_discovery_workspace(root)
        batch = project / "manifests/batches/discovered_batch.tsv"
        config = project / "config/preprocessing.yaml"
        dataset = config.with_name("dataset.yaml")
        document = load_yaml(dataset)
        document["dataset"]["remote_input_derivative_root"] = "/remote/inputs"
        write_yaml(dataset, document)
        self.enterContext(mock.patch.dict(os.environ, {}, clear=True))
        self.enterContext(mock.patch("shutil.which", return_value=None))
        for target in ("subprocess.run", "subprocess.Popen", "research_platform.core.cli.execute_stage_plan",
                       "research_platform.core.cli.execute_submit_plan"):
            self.enterContext(mock.patch(target, side_effect=AssertionError))
        verify = self.enterContext(mock.patch.object(core_cli, "verify_remote_paths"))
        verify.side_effect = lambda **kwargs: {
            "paths": [{"path": path, "exists": True} for path in kwargs["paths"]], "returncode": 0
        }
        self.enterContext(mock.patch.object(core_cli, "_load_hpc_profile", return_value=(mock.Mock(), root, "login")))
        actions = self.enterContext(mock.patch.object(core_cli, "_build_sync_plan_actions", return_value=[]))
        derivative = root / "datasets/ds-bids-fixture/derivatives/deepprep-bold"
        rows = ["subject_id\tsession_id\ttask_id\trun_id\tlabel"]
        for subject in ("sub-001", "sub-002"):
            func = derivative / subject / "ses-01/func"
            func.mkdir(parents=True, exist_ok=True)
            for task in ("task-rest", "task-other"):
                for run in ("run-01", "run-02"):
                    base = f"{subject}_ses-01_{task}_{run}"
                    (func / f"{base}_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz").touch()
                    rows.append(f"{subject}\tses-01\t{task}\t{run}\t  keep  ")
        batch.write_text("\n".join(rows) + "\n")

        def cli(*args):
            return self._run_cli_for_workspace([*args, "--project", project.name], workspace_root=root, artifact_root=root / "artifacts")

        return root, cli, config, batch, verify, actions

    def test_aroma_multiselect_scopes_derivative_validation_before_discovery(self):
        root, cli, _, batch, _, _ = self._preprocessing_selection_fixture()
        func = root / "datasets/ds-bids-fixture/derivatives/deepprep-bold/sub-003/ses-01/func"
        func.mkdir(parents=True, exist_ok=True)
        (func / "sub-003_ses-01_task-rest_echo-1_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz").touch()
        code, _ = cli("batch", "discover", "bids", "--batch", "ok", "--subject-id", "001", "002")
        self.assertEqual(code, 0)
        self.assertNotIn("003", batch.with_name("ok.tsv").read_text())
        with self.assertRaisesRegex(SystemExit, "echo"):
            cli("batch", "discover", "bids", "--batch", "bad", "--subject-id", "001", "003")
        self.assertFalse(batch.with_name("bad.tsv").exists())

    def test_explicit_aroma_verification_requires_every_selected_derivative(self):
        _, cli, _, batch, verify, actions = self._preprocessing_selection_fixture()
        with batch.open("a") as stream:
            stream.write("sub-001\tses-01\ttask-rest\trun-99\tmissing\n")
        for command in (
            ("verify", "data", "--subject-id", "001"),
            ("verify", "data", "--batch", batch.stem),
            ("sync", "data", "--selected-only", "--batch", batch.stem),
        ):
            with self.subTest(command=command), self.assertRaisesRegex(SystemExit, "Unresolved"):
                cli("hpc", *command)
        verify.assert_not_called()
        actions.assert_not_called()

    def test_preprocessing_prefix_never_aliases_another_subject(self):
        root, cli, _, batch, verify, _ = self._preprocessing_selection_fixture()
        original = batch.read_text()
        for i, subjects in enumerate((("001", "sub-sub-001"), ("sub-sub-001",))):
            if i:
                batch.write_text(original + "sub-sub-001\tses-01\ttask-rest\trun-01\tother\n")
            for command in (
                ("run", "plan", "preprocess", "bids", "--run-id", f"wrong-{i}"),
                ("hpc", "verify", "data"),
                ("batch", "discover", "bids", "--batch", f"direct-{i}"),
                ("run", "submit", "preprocess", "bids", "--discover", "--batch", f"auto-{i}", "--run-id", f"auto-{i}"),
            ):
                with self.subTest(subjects=subjects, command=command), self.assertRaisesRegex(SystemExit, "subject_id"):
                    cli(*command, "--subject-id", *subjects)
            with self.subTest(subjects=subjects):
                self.assertFalse((root / f"artifacts/runs/wrong-{i}/run-manifest.yaml").exists())
                self.assertFalse(batch.with_name(f"direct-{i}.tsv").exists())
                self.assertFalse(batch.with_name(f"auto-{i}.tsv").exists())
        verify.assert_not_called()

    def test_preprocessing_prefix_checked_with_empty_compact_schema(self):
        root, cli, _, batch, _, _ = self._preprocessing_selection_fixture()
        header = "subject_id\tsession_id\ttask_id\trun_id\n"
        values = ("sub-001", "ses-01", "task-rest", "run-02")
        with mock.patch(
            "research_platform.neuro.fmripost_aroma.adapter.FmripostAromaAdapter.compact_batch_columns",
            return_value=(),
        ):
            for index, key in enumerate(header.strip().split("\t")):
                row = list(values)
                row[index] = row[index].partition("-")[0] + "-"
                batch.write_text(header + "\t".join(row) + "\n")
                with self.subTest(field=key):
                    with self.assertRaisesRegex(SystemExit, key):
                        cli("run", "plan", "preprocess", "bids", "--run-id", key)
                    self.assertFalse((root / "artifacts/runs" / key / "run-manifest.yaml").exists())
            batch.write_text(header + "\t".join(values) + "\n")
            self.assertEqual(cli("run", "plan", "preprocess", "bids", "--run-id", "valid")[0], 0)

    def test_preprocessing_prefix_rejected_on_inactive_fields_and_discovered_rows(self):
        _, cli, config, batch, verify, _ = self._preprocessing_selection_fixture()
        original = batch.read_text()
        batch.write_text(original.replace("ses-01", "ses-"))
        with self.assertRaisesRegex(SystemExit, "session_id"):
            cli("run", "plan", "preprocess", "bids", "--run-id", "empty-session")
        batch.write_text(original)
        with mock.patch(
            "research_platform.neuro.fmripost_aroma.adapter.FmripostAromaAdapter.discover_batch_rows",
            return_value=[{"subject_id": "001", "task_id": "task-task-rest"}],
        ), self.assertRaisesRegex(SystemExit, "task_id"):
            cli("batch", "discover", "bids", "--batch", "invalid-prefix")
        self.assertFalse(batch.with_name("invalid-prefix.tsv").exists())
        with mock.patch(
            "research_platform.neuro.fmripost_aroma.adapter.FmripostAromaAdapter.discover_batch_rows",
            return_value=[{"subject_id": "001"}, {"subject_id": "002", "session_id": "ses-"}],
        ), self.assertRaisesRegex(SystemExit, "session_id"):
            cli("batch", "discover", "bids", "--batch", "invalid-other", "--subject-id", "001")
        settings = load_yaml(config)
        settings["preprocessing"]["session_id"] = "ses-ses-01"
        write_yaml(config, settings)
        with self.assertRaisesRegex(SystemExit, "session_id"):
            cli("hpc", "verify", "data")
        verify.assert_not_called()

    def test_preprocessing_selection_defaults_and_overrides_across_routes(self):
        root, cli, config, batch, verify, actions = self._preprocessing_selection_fixture()
        original = batch.read_bytes()
        dataset = config.with_name("dataset.yaml")
        document = load_yaml(dataset)
        document["dataset"].update(task_label="other", run_id="02")
        write_yaml(dataset, document)
        document = load_yaml(config)
        document["preprocessing"].update(task="rest", task_label="task-rest", subject_id="001")
        write_yaml(config, document)
        subjects = ("--subject-id", "001", "--subject-id", "sub-002", "sub-001")
        for mode in ("plan", "slurm", "submit"):
            discovery = ("--discover", "--batch", "auto") if mode == "submit" else ()
            with self.subTest(mode=mode):
                cli("run", mode, "preprocess", "bids", "--run-id", mode, *subjects, *discovery)
                saved = load_yaml(root / "artifacts/runs" / mode / "run-manifest.yaml")
                rendered = saved["batch"]
                self.assertEqual(rendered["row_count"], 2)
                self.assertEqual(rendered["filters"], {
                    "subject_id": ["sub-001", "sub-002"], "task_id": ["task-rest"], "run_id": ["run-02"]
                })
                table = read_manifest_table(root / rendered.get("local_path", rendered["path"]))
                self.assertEqual(table.source_sha256, rendered["source_sha256"])
                self.assertEqual([row["subject_id"] for row in table.rows], ["sub-001", "sub-002"])
                self.assertTrue(all(row["task_id"] == "task-rest" and row["run_id"] == "run-02" for row in table.rows))
                if mode != "submit":
                    self.assertTrue(all(row["label"] == "  keep  " for row in table.rows))
        cli("batch", "discover", "bids", "--batch", "manual", *subjects)
        self.assertEqual(len(read_manifest_table(batch.with_name("manual.tsv")).rows), 2)
        self.assertEqual(batch.with_name("manual.tsv").read_bytes(), batch.with_name("auto.tsv").read_bytes())
        cli("hpc", "verify", "data", *subjects, "--task-id", "other", "--run-id", "01")
        images = [p for p in verify.call_args.kwargs["paths"] if p.endswith(".nii.gz")]
        self.assertEqual(len(images), 2)
        self.assertTrue(all("task-other_run-01" in p for p in images))
        cli("hpc", "sync", "data", "--selected-only", "--batch", batch.stem)
        entries = actions.call_args.kwargs["plan"]["entries"]
        self.assertEqual(len(entries), 1)
        self.assertIn("sub-001_ses-01_task-rest_run-02", entries[0]["source"])
        self.assertEqual(batch.read_bytes(), original)

    def test_preprocessing_selection_rejects_partial_subjects_before_discovery_or_planning(self):
        root, cli, _, batch, verify, _ = self._preprocessing_selection_fixture()
        image = next((root / "datasets").rglob("sub-002_*_task-rest_run-02_*.nii.gz"))
        image.unlink()
        batch.write_text("\n".join(
            line for line in batch.read_text().splitlines() if "sub-002\tses-01\ttask-rest\trun-02" not in line
        ) + "\n")
        for operation, command, run_flag in (
            ("direct", ("batch", "discover", "bids", "--batch", "direct"), "--run-id"),
            ("submit", ("run", "submit", "preprocess", "bids", "--discover", "--batch", "submit", "--run-id", "submit"), "--row-run-id"),
            ("plan", ("run", "plan", "preprocess", "bids", "--run-id", "plan"), "--row-run-id"),
            ("verify", ("hpc", "verify", "data"), "--run-id"),
        ):
            with self.subTest(operation=operation), self.assertRaisesRegex(SystemExit, "002"):
                cli(*command, "--task-id", "rest", run_flag, "02", "--subject-id", "001", "002")
        for name in ("direct", "submit"):
            self.assertFalse(batch.with_name(name + ".tsv").exists())
        self.assertFalse((root / "artifacts/runs/plan/run-manifest.yaml").exists())
        verify.assert_not_called()

    def test_preprocessing_selection_compact_narrows_both_plan_and_verify(self):
        root, cli, _, batch, verify, _ = self._preprocessing_selection_fixture()
        batch.write_text("subject_id\tsession_id\nsub-001\tses-01\nsub-002\tses-01\n")
        original = batch.read_bytes()
        cli("run", "plan", "preprocess", "bids", "--run-id", "compact", "--task-id", "rest", "--row-run-id", "02")
        saved = load_yaml(root / "artifacts/runs/compact/run-manifest.yaml")
        rendered = read_manifest_table(root / saved["batch"]["path"])
        self.assertEqual(len(rendered.rows), 2)
        self.assertTrue(all(row["task_id"] == "task-rest" and row["run_id"] == "run-02" for row in rendered.rows))
        self.assertEqual(batch.read_bytes(), original)
        cli("hpc", "verify", "data", "--task-id", "rest", "--run-id", "02")
        images = [p for p in verify.call_args.kwargs["paths"] if p.endswith(".nii.gz")]
        self.assertEqual(len(images), 2)
        self.assertTrue(all("task-rest_run-02" in p for p in images))

    def test_preprocessing_selection_submit_rejects_conflicts_before_publication(self):
        root, cli, _, batch, _, _ = self._preprocessing_selection_fixture()
        for i, args in enumerate((
            ("--subject-id", "001", "--subject-id", "sub-"), ("--task-id", " "), ("--row-run-id", "run-"),
            ("--task-id", "rest", "--task-id", "other"), ("--row-run-id", "01", "--row-run-id", "02"),
        )):
            name = f"bad-submit-{i}"
            with self.subTest(args=args):
                with self.assertRaises(SystemExit):
                    cli("run", "submit", "preprocess", "bids", "--discover", "--batch", name, "--run-id", name, *args)
                self.assertFalse(batch.with_name(name + ".tsv").exists())
                self.assertFalse((root / "artifacts/runs" / name / "run-manifest.yaml").exists())
        cli("run", "submit", "preprocess", "bids", "--discover", "--batch", "aliases", "--run-id", "ok",
            "--task-id", "rest", "--task-id", "task-rest", "--row-run-id", "02", "--row-run-id", "run-02")
        self.assertEqual(len(read_manifest_table(batch.with_name("aliases.tsv")).rows), 2)

    def test_preprocessing_selection_rejects_ambiguous_and_malformed_requests(self):
        _, cli, config, batch, verify, _ = self._preprocessing_selection_fixture()
        for i, args in enumerate((
            ("--subject-id", "001", "099"), ("--subject-id", "001", "sub-"), ("--subject-id", ""),
            ("--task-id", "rest", "--task-id", "other"), ("--run-id", "01", "--run-id", "02"),
        )):
            name = f"bad-{i}"
            with self.subTest(args=args):
                with self.assertRaises(SystemExit):
                    cli("batch", "discover", "bids", "--batch", name, *args)
                self.assertFalse(batch.with_name(name + ".tsv").exists())
        original = load_yaml(config)
        for settings in ({"task": "rest", "task_label": "other"}, {"task_id": {"nested": "study"}}, {"session_id": "02"}):
            write_yaml(config, {"preprocessing": original["preprocessing"] | settings})
            with self.subTest(settings=settings), self.assertRaises(SystemExit):
                cli("hpc", "verify", "data")
        write_yaml(config, original)
        header = "subject_id\tsession_id\ttask_id\trun_id\n"
        first = "sub-001\tses-01\ttask-rest\trun-01\n"
        for row in (first, "001\t01\trest\t01\n", "sub-001\tses-01\t\trun-01\n", "sub-002\tses-01\t\trun-02\n"):
            batch.write_text(header + first + row)
            with self.subTest(row=row), self.assertRaises(SystemExit):
                cli("hpc", "verify", "data", "--task-id", "rest")
        verify.assert_not_called()

    def test_literal_preprocessing_batch_is_bound_to_the_saved_plan(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        project = self._write_bids_discovery_workspace(root)
        batch = project / "manifests/batches/discovered_batch.tsv"
        self.enterContext(mock.patch.dict(os.environ, {"MOCK_ROW": "changed"}, clear=True))
        self.enterContext(mock.patch("shutil.which", return_value=None))
        self.enterContext(mock.patch("subprocess.run", side_effect=AssertionError))
        header = "subject_id\tsession_id\ttask_id\trun_id"
        for name, text, filters in (
            ("compact", "subject_id\tsession_id\nsub-001\tses-01\n", []),
            ("padded", "session_id\tsubject_id\nses-01\tsub-001\n", ["--subject-id", "001"]),
            ("literal", header + "\tnote\nsub-001\tses-01\t\t\t  ${MOCK_ROW}  \n", ["--subject-id", "001"]),
        ):
            with self.subTest(name=name):
                batch.write_text(text)
                code, _ = self._run_cli_for_workspace(
                    ["run", "plan", "preprocess", "bids", "--run-id", name, *filters],
                    workspace_root=root, artifact_root=root / "artifacts",
                )
                self.assertEqual(code, 0)
                saved = load_yaml(root / "artifacts/runs" / name / "run-manifest.yaml")["batch"]
                rendered = root / saved["path"]
                if filters:
                    self.assertEqual(rendered.read_text(), text if name == "literal" else header + "\nsub-001\tses-01\t\t\n")
                self.assertEqual(saved["row_count"], 1)
                self.assertEqual(saved["source_sha256"], hashlib.sha256(rendered.read_bytes()).hexdigest())

    def test_preprocessing_schema_before_planning(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        project = self._write_bids_discovery_workspace(root)
        batch = project / "manifests/batches/discovered_batch.tsv"
        self.enterContext(mock.patch.dict(os.environ, {}, clear=True))
        self.enterContext(mock.patch("shutil.which", return_value=None))
        self.enterContext(mock.patch("subprocess.run", side_effect=AssertionError))
        for i, text in enumerate((
            "subject_id\tsession_id\ttask_id\trnu_id\nsub-001\tses-01\t\t\n",
            "subject_id\tsession_id\nsub-001\n",
            "subject_id\tsession_id\nsub-001\t${SESSION}\n",
        )):
            batch.write_text(text)
            with self.subTest(text=text), self.assertRaisesRegex(SystemExit, "batch|subject_id"):
                self._run_cli_for_workspace(
                    ["run", "plan", "preprocess", "bids", "--run-id", f"invalid-{i}"],
                    workspace_root=root, artifact_root=root / "artifacts",
                )
            self.assertFalse((root / f"artifacts/runs/invalid-{i}/run-manifest.yaml").exists())

    def test_preprocessing_batch_publication_rejects_linked_and_unsafe_destinations(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        project = self._write_bids_discovery_workspace(root)
        batches = project / "manifests/batches"
        outside = root / "outside.tsv"
        original = b"subject_id\tsession_id\ttask_id\trun_id\n"
        outside.write_bytes(original)
        (batches / "alias.tsv").symlink_to(outside)
        self.enterContext(mock.patch.dict(os.environ, {}, clear=True))
        for target in ("subprocess.run", "subprocess.Popen", "research_platform.core.cli.execute_stage_plan",
                       "research_platform.core.cli.execute_submit_plan"):
            self.enterContext(mock.patch(target, side_effect=AssertionError))
        for command in (
            ["batch", "discover", "bids"],
            ["run", "submit", "preprocess", "bids", "--discover", "--run-id", "conflict"],
        ):
            for name in ("alias", str(root / "outside"), "../outside", ""):
                with self.subTest(command=command, name=name), self.assertRaisesRegex(SystemExit, "batch"):
                    self._run_cli_for_workspace(
                        [*command, "--batch", name], workspace_root=root, artifact_root=root / "artifacts"
                    )
                self.assertEqual(outside.read_bytes(), original)
        self.assertFalse((project / "manifests/outside.tsv").exists())
        self.assertFalse((root / "artifacts/runs/conflict/run-manifest.yaml").exists())

    def test_batch_discover_bids_bootstraps_missing_default_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            project_root = self._write_bids_discovery_workspace(workspace_root)
            buffer = io.StringIO()
            with mock.patch.dict(os.environ, {"RESEARCH_PLATFORM_ROOT": str(workspace_root)}, clear=False):
                with redirect_stdout(buffer):
                    exit_code = main(["batch", "discover", "bids"])
            batch_path = project_root / "manifests" / "batches" / "discovered_batch.tsv"
            batch_text = batch_path.read_text(encoding="utf-8")

        payload = json.loads(buffer.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["batch"], "discovered_batch")
        self.assertEqual(payload["row_count"], 1)
        self.assertEqual(
            batch_text,
            "subject_id\tsession_id\ttask_id\trun_id\nsub-001\tses-01\ttask-rest\trun-01\n",
        )

    def test_project_init_bids_preprocess_scaffolds_valid_project_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_bids_init_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "deepprep-bold"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)

            exit_code, output = self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-preprocess",
                    "--project",
                    "project-new-bids",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "fmripost_aroma",
                    "--task-id",
                    "rest",
                    "--remote-study-root",
                    "/remote/studies/demo",
                    "--remote-derivative-root",
                    "/remote/studies/demo/derivatives/deepprep-bold",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            bundle = load_project_bundle("project-new-bids", workspace_root)
            errors = validate_project_bundle(bundle, root=workspace_root)
            batch_text = (
                workspace_root / "project" / "project-new-bids" / "manifests" / "batches" / "default.tsv"
            ).read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(errors, [])
        self.assertIn("Initialized BIDS preprocessing project: project-new-bids", output)
        self.assertIn("Created files", output)
        self.assertIn("project/project-new-bids/config/preprocessing.yaml", output)
        submit = "rp run submit preprocess bids --project project-new-bids --profile example-profile"
        self.assertIn(f"{submit} --discover --run-id project-new-bids-submit", output)
        self.assertIn(f"{submit} --run-id project-new-bids-submit --execute", output)
        self.assertEqual(batch_text, "subject_id\tsession_id\ttask_id\trun_id\n")
        self.assertEqual(bundle["dataset"]["dataset"]["remote_bids_root"], "/remote/studies/demo")
        self.assertEqual(
            bundle["dataset"]["dataset"]["remote_input_derivative_root"],
            "/remote/studies/demo/derivatives/deepprep-bold",
        )
        self.assertEqual(bundle["preprocessing"]["preprocessing"]["task_id"], "rest")
        self.assertEqual(bundle["compute"]["compute"]["policy"]["default_preset"], "neuro-bids")
        self.assertEqual(bundle["compute"]["compute"]["slurm"]["modules"], ["apptainer/1.3"])
        self.assertNotIn("pre_activate_commands", bundle["compute"]["compute"]["slurm"])

    def test_deepprep_rejects_narrow_rows_before_writing_or_staging(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self._write_bids_init_workspace(root)
        template = root / "ops/slurm/job_templates/sbatch.job.sh"
        template.parent.mkdir(parents=True)
        template.write_text("#!/usr/bin/env bash\n#SBATCH --time={{ time }}\n{{ command }}\n")
        for target in ("subprocess.run", "subprocess.Popen", "research_platform.core.cli.execute_stage_plan"):
            self.enterContext(mock.patch(target, side_effect=AssertionError))
        raw = root / "raw"
        for label in ("001", "002"):
            subject = raw / f"sub-{label}"
            (subject / "anat").mkdir(parents=True)
            (subject / "anat" / f"sub-{label}_T1w.nii.gz").touch()
            for ses in ("01", "02"):
                func = subject / f"ses-{ses}/func"
                func.mkdir(parents=True)
                (func / f"sub-{label}_ses-{ses}_task-study_run-01_bold.nii.gz").touch()
        (raw / "sub-003/func").mkdir(parents=True)
        (raw / "sub-003/func/sub-003_task-study_bold.nii").touch()

        def cli(*args):
            return self._run_cli_for_workspace(
                [*args, "--project", "project-deep"], workspace_root=root, artifact_root=root / "artifacts",
            )

        cli("project", "init", "bids-preprocess", "--study-root", str(raw), "--tool", "deepprep",
            "--task-id", "study", "--remote-study-root", "/remote/study")
        batch = root / "project/project-deep/manifests/batches/deepprep_default.tsv"
        header = batch.read_text()
        batch.write_text(header + "001\t01\tstudy\t01\n")
        for mode in ("plan", "local", "slurm", "submit"):
            with self.subTest(mode=mode), self.assertRaisesRegex(SystemExit, "DeepPrep"):
                cli("run", mode, "preprocess", "bids", "--run-id", mode)
            self.assertFalse((root / "artifacts/runs" / mode).exists())
        with self.assertRaisesRegex(SystemExit, "DeepPrep"):
            cli("batch", "discover", "bids", "--batch", "bad", "--subject-id", "001", "--session-id", "01")
        self.assertFalse(batch.with_name("bad.tsv").exists())
        batch.write_text(header + "001\t\tstudy\t\n")
        with self.assertRaisesRegex(SystemExit, "DeepPrep.*run_id"):
            cli("run", "plan", "preprocess", "bids", "--run-id", "bad", "--row-run-id", "01")
        subjects = ("--subject-id", "001", "--subject-id", "002")
        cli("batch", "discover", "bids", "--batch", "all", *subjects)
        self.assertEqual(batch.with_name("all.tsv").read_text(), header + "sub-001\t\ttask-study\t\nsub-002\t\ttask-study\t\n")
        cli("run", "slurm", "preprocess", "bids", "--batch", "all", "--run-id", "ok", *subjects)
        saved = load_yaml(root / "artifacts/runs/ok/run-manifest.yaml")
        self.assertIn("all", saved["tool"]["scope"])
        context = {"workspace_root": root, "workspace": load_yaml(root / "WORKSPACE.yaml")}
        run = root / "artifacts/runs/ok"
        core_cli.bids_run.check_inputs(context, run, saved, reviewed_batch=None)
        saved["selection"]["run_id"] = "01"
        with self.assertRaisesRegex(ValueError, "DeepPrep.*run_id"):
            core_cli.bids_run.check_inputs(context, run, saved, reviewed_batch=None)

    def test_project_init_bids_preprocess_scaffolds_deepprep_without_derivative_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_bids_init_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            study_root.mkdir(parents=True, exist_ok=True)

            exit_code, output = self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-preprocess",
                    "--project",
                    "project-new-deepprep",
                    "--study-root",
                    str(study_root),
                    "--tool",
                    "deepprep",
                    "--task-id",
                    "exampletask",
                    "--remote-study-root",
                    "/remote/studies/deepprep-demo",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            bundle = load_project_bundle("project-new-deepprep", workspace_root)
            errors = validate_project_bundle(bundle, root=workspace_root)
            preprocessing_text = (
                workspace_root / "project" / "project-new-deepprep" / "config" / "preprocessing.yaml"
            ).read_text(encoding="utf-8")
            compute_text = (
                workspace_root / "project" / "project-new-deepprep" / "config" / "compute.yaml"
            ).read_text(encoding="utf-8")
            batch_text = (
                workspace_root / "project" / "project-new-deepprep" / "manifests" / "batches" / "deepprep_default.tsv"
            ).read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(errors, [])
        self.assertIn("Initialized BIDS preprocessing project: project-new-deepprep", output)
        self.assertEqual(batch_text, "subject_id\tsession_id\ttask_id\trun_id\n")
        dataset_config = bundle["dataset"]["dataset"]
        preprocessing_config = bundle["preprocessing"]["preprocessing"]
        self.assertNotIn("input_derivative", dataset_config)
        self.assertNotIn("input_derivative_root", dataset_config)
        self.assertNotIn("input_derivative", preprocessing_config)
        self.assertEqual(preprocessing_config["tool"], "deepprep")
        self.assertEqual(preprocessing_config["runtime_profile"], "deepprep")
        self.assertEqual(preprocessing_config["slurm_profile"], "local")
        self.assertIn("${FS_LICENSE_FILE:-secrets/freesurfer/license.txt}", preprocessing_text)
        self.assertEqual(preprocessing_config["inputs"]["fs_license_file"], "secrets/freesurfer/license.txt")
        self.assertEqual(preprocessing_config["tool_options"]["bold_task_type"], "exampletask")
        self.assertEqual(preprocessing_config["tool_options"]["bold_surface_spaces"], "fsnative")
        self.assertIn("${RP_DEEPPREP_CONTAINER_IMAGE:-docker://pbfslab/deepprep:25.1.0}", compute_text)
        self.assertIn("XDG_DATA_HOME", compute_text)
        self.assertEqual(
            bundle["compute"]["compute"]["slurm"]["environment"]["XDG_DATA_HOME"],
            "$SCRATCH/.local/share",
        )
        self.assertEqual(
            bundle["compute"]["compute"]["tool_profiles"]["deepprep"]["slurm"]["container"]["image"],
            "docker://pbfslab/deepprep:25.1.0",
        )

    def test_project_init_tabular_model_scaffolds_valid_project_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_tabular_init_workspace(workspace_root)

            exit_code, output = self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "tabular-model",
                    "--project",
                    "project-new-tabular",
                    "--dataset",
                    "ds-tabular-inputs",
                    "--canonical-dataset",
                    "ds-tabular-derived",
                    "--canonical-features-root",
                    "derivatives/features/project-new-tabular",
                    "--batch",
                    "starter",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            validate_exit, validate_output = self._run_cli_for_workspace(
                ["config", "validate", "--project", "project-new-tabular"],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            bundle = load_project_bundle("project-new-tabular", workspace_root)
            errors = validate_project_bundle(bundle, root=workspace_root)
            batch_text = (
                workspace_root / "project" / "project-new-tabular" / "manifests" / "batches" / "starter.tsv"
            ).read_text(encoding="utf-8")
            dataset_root_exists = (workspace_root / "datasets" / "ds-tabular-inputs").is_dir()
            canonical_features_root_exists = (
                workspace_root / "datasets" / "ds-tabular-derived" / "derivatives" / "features" / "project-new-tabular"
            ).is_dir()

        self.assertEqual(exit_code, 0)
        self.assertEqual(validate_exit, 0)
        self.assertTrue(json.loads(validate_output)["valid"])
        self.assertEqual(errors, [])
        self.assertIn("Initialized tabular model project: project-new-tabular", output)
        self.assertIn("objective", output)
        self.assertIn("unit_column", output)
        self.assertIn("feature_columns", output)
        self.assertNotIn("objective", bundle["preprocessing"]["preprocessing"])
        self.assertNotIn("unit_column", bundle["preprocessing"]["preprocessing"])
        self.assertIn("project/project-new-tabular/config/models.yaml", output)
        self.assertIn("datasets/ds-tabular-inputs", output)
        self.assertIn("datasets/ds-tabular-derived/derivatives/features/project-new-tabular", output)
        self.assertIn("rp run plan preprocess tabular --project project-new-tabular --run-id project-new-tabular-preprocess", output)
        self.assertEqual(batch_text, "feature_table\ttarget_column\n")
        self.assertEqual(bundle["dataset"]["dataset"]["primary"], "ds-tabular-inputs")
        self.assertEqual(bundle["dataset"]["dataset"]["canonical_dataset"], "ds-tabular-derived")
        self.assertEqual(
            bundle["dataset"]["dataset"]["canonical_features_root"],
            "derivatives/features/project-new-tabular",
        )
        self.assertEqual(bundle["preprocessing"]["preprocessing"]["default_batch"], "starter")
        self.assertEqual(bundle["models"]["models"]["default"]["kind"], "logistic_regression")
        self.assertEqual(bundle["models"]["models"]["default"]["feature_columns"], ["feature_1", "feature_2"])
        self.assertTrue(dataset_root_exists)
        self.assertTrue(canonical_features_root_exists)

    def test_project_init_name_scaffolds_current_schema_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_tabular_init_workspace(workspace_root)

            exit_code, output = self._run_cli_for_workspace(
                ["project", "init", "project-demo-neutral"],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            validate_exit, validate_output = self._run_cli_for_workspace(
                ["config", "validate", "--project", "project-demo-neutral"],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            project_root = workspace_root / "project" / "project-demo-neutral"
            created_files = sorted(
                path.relative_to(project_root).as_posix()
                for path in project_root.rglob("*")
                if path.is_file()
            )
            bundle = load_project_bundle("project-demo-neutral", workspace_root)

        self.assertEqual(exit_code, 0)
        self.assertEqual(validate_exit, 0)
        self.assertTrue(json.loads(validate_output)["valid"])
        self.assertEqual(
            created_files,
            [
                "config/compute.yaml",
                "config/dataset.yaml",
                "config/models.yaml",
                "config/preprocessing.yaml",
                "manifests/batches/default.tsv",
                "project.yaml",
            ],
        )
        self.assertEqual(bundle["dataset"]["dataset"]["primary"], "project-demo-neutral")
        self.assertEqual(bundle["dataset"]["dataset"]["canonical_dataset"], "project-demo-neutral")
        self.assertEqual(bundle["preprocessing"]["preprocessing"]["default_batch"], "default")
        self.assertEqual(bundle["preprocessing"]["preprocessing"]["slice"], "tabular")
        self.assertEqual(bundle["models"]["models"]["default"]["kind"], "logistic_regression")
        self.assertEqual(bundle["models"]["models"]["default"]["feature_columns"], ["feature_1", "feature_2"])
        self.assertIn("Initialized project overlay: project-demo-neutral", output)
        self.assertIn("rp config validate --project project-demo-neutral", output)

    def test_onboard_preprocess_reuses_bids_preprocess_scaffold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_bids_init_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "deepprep-bold"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)

            answers = [
                "",
                "fmripost_aroma",
                "project-onboard-bids",
                str(study_root),
                str(derivative_root),
                "rest",
                "/remote/studies/demo",
                "/remote/studies/demo/derivatives/deepprep-bold",
            ]
            with mock.patch("builtins.input", side_effect=answers):
                exit_code, output = self._run_cli_for_workspace(
                    ["onboard", "preprocess"],
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                )
            bundle = load_project_bundle("project-onboard-bids", workspace_root)
            errors = validate_project_bundle(bundle, root=workspace_root)

        self.assertEqual(exit_code, 0)
        self.assertEqual(errors, [])
        self.assertIn("Initialized BIDS preprocessing project: project-onboard-bids", output)
        self.assertEqual(bundle["preprocessing"]["preprocessing"]["tool"], "fmripost_aroma")
        self.assertEqual(bundle["preprocessing"]["preprocessing"]["task_id"], "rest")
        self.assertEqual(bundle["dataset"]["dataset"]["remote_bids_root"], "/remote/studies/demo")

    def test_onboard_tabular_reuses_tabular_model_scaffold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_tabular_init_workspace(workspace_root)

            answers = [
                "project-onboard-tabular",
                "ds-tabular-inputs",
                "ds-tabular-derived",
                "derivatives/features/project-onboard-tabular",
                "starter",
            ]
            with mock.patch("builtins.input", side_effect=answers):
                exit_code, output = self._run_cli_for_workspace(
                    ["onboard", "tabular"],
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                )
            bundle = load_project_bundle("project-onboard-tabular", workspace_root)
            errors = validate_project_bundle(bundle, root=workspace_root)

        self.assertEqual(exit_code, 0)
        self.assertEqual(errors, [])
        self.assertIn("Initialized tabular model project: project-onboard-tabular", output)
        self.assertEqual(bundle["dataset"]["dataset"]["primary"], "ds-tabular-inputs")
        self.assertEqual(bundle["preprocessing"]["preprocessing"]["default_batch"], "starter")
        self.assertEqual(bundle["models"]["models"]["default"]["kind"], "logistic_regression")
        self.assertEqual(bundle["models"]["models"]["default"]["feature_columns"], ["feature_1", "feature_2"])

    def test_setup_reports_workflows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            exit_code, output = self._run_cli(["setup"], artifact_root)

        self.assertEqual(exit_code, 0)
        self.assertIn("research-platform setup", output)
        self.assertIn("Available workflows:", output)
        self.assertIn("preprocess", output)
        self.assertIn("analysis", output)
        self.assertIn("tabular", output)
        self.assertIn("Next command: rp onboard", output)

    def test_onboard_menu_lists_beginner_workflows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            exit_code, output = self._run_cli(["onboard"], artifact_root)

        self.assertEqual(exit_code, 0)
        self.assertIn("Available workflows:", output)
        self.assertIn("notebook", output)
        self.assertIn("custom", output)

    def test_run_plan_analysis_tabular_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_tabular_slurm_workspace(workspace_root)
            (project_root / "manifests" / "batches" / "default.tsv").write_text(
                "feature_table\ttarget_column\n"
                "test-tabular/toy_features.tsv\tbinary_target\n"
                "test-tabular/toy_features.tsv\tbinary_target\n",
                encoding="utf-8",
                newline="\n",
            )
            analysis_dir = project_root / "config" / "analysis"
            analysis_dir.mkdir(parents=True, exist_ok=True)
            write_yaml(
                analysis_dir / "feature_correlation.yaml",
                {
                    "analysis": {
                        "kind": "correlation",
                        "input_table": "datasets/ds-tabular/derivatives/features/test-tabular/toy_features.tsv",
                        "method": "pearson",
                        "x": "feature_a",
                        "y": "binary_target",
                    }
                },
            )

            exit_code, _ = self._run_cli_for_workspace(
                [
                    "run",
                    "plan",
                    "analysis",
                    "tabular",
                    "--project",
                    "test-tabular",
                    "--analysis",
                    "feature_correlation",
                    "--run-id",
                    "unit-tabular-analysis",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )

            manifest = load_yaml(artifact_root / "runs" / "unit-tabular-analysis" / "run-manifest.yaml")
        self.assertEqual(exit_code, 0)
        self.assertEqual(manifest["workflow"], {"action": "analysis", "target": "tabular"})
        self.assertEqual(manifest["analysis"]["name"], "feature_correlation")
        self.assertEqual(manifest["tool"]["analysis"], "correlation")
        self.assertEqual(manifest["batch"], {"name": "", "path": "", "row_count": 0, "selected_row": {}})

    def test_resolve_workspace_hpc_runtime_default_returns_normalized_preset(self) -> None:
        preset = resolve_workspace_hpc_runtime_default(
            {
                "hpc": {
                    "runtime_defaults": {
                        "default": "site-default",
                        "catalog": {
                            "site-default": {
                                "slurm": {
                                    "modules": ["StdEnv/2023", "python/3.11", "StdEnv/2023", ""],
                                    "pre_activate_commands": "module load arrow/23.0.1",
                                    "prepare_directories": [
                                        "$APPTAINER_CACHEDIR",
                                        "$APPTAINER_TMPDIR",
                                    ],
                                    "remote_workspace_root": "/remote/workspace",
                                    "remote_artifacts_root": "/remote/scratch/artifacts",
                                }
                            }
                        },
                    }
                }
            }
        )

        self.assertEqual(
            preset,
            {
                "name": "site-default",
                "slurm": {
                    "modules": ["StdEnv/2023", "python/3.11", "StdEnv/2023"],
                    "pre_activate_commands": ["module load arrow/23.0.1"],
                    "prepare_directories": [
                        "$APPTAINER_CACHEDIR",
                        "$APPTAINER_TMPDIR",
                    ],
                    "remote_workspace_root": "/remote/workspace",
                    "remote_artifacts_root": "/remote/scratch/artifacts",
                },
            },
        )

    def test_resolve_workspace_hpc_runtime_default_returns_none_when_default_preset_is_missing(self) -> None:
        preset = resolve_workspace_hpc_runtime_default(
            {
                "hpc": {
                    "runtime_defaults": {
                        "default": "missing-site",
                        "catalog": {
                            "site-default": {
                                "slurm": {
                                    "modules": ["StdEnv/2023"],
                                }
                            }
                        },
                    }
                }
            }
        )

        self.assertIsNone(preset)

    def test_parse_yaml_treats_inline_empty_runtime_collections_as_structured_values(self) -> None:
        workspace_config = parse_yaml(
            "\n".join(
                [
                    "hpc:",
                    "  runtime_defaults:",
                    "    default: site-default",
                    "    catalog:",
                    "      site-default:",
                    "        slurm:",
                    "          modules:",
                    "            - StdEnv/2023",
                    "          pre_activate_commands: []",
                    "          prepare_directories: []",
                    "          metadata: {}",
                    "",
                ]
            )
        )

        slurm = workspace_config["hpc"]["runtime_defaults"]["catalog"]["site-default"]["slurm"]
        self.assertEqual(slurm["modules"], ["StdEnv/2023"])
        self.assertEqual(slurm["pre_activate_commands"], [])
        self.assertEqual(slurm["prepare_directories"], [])
        self.assertEqual(slurm["metadata"], {})

    def test_parse_yaml_accepts_json_style_yaml_documents(self) -> None:
        document = parse_yaml(
            '{"mvpa_set":{"name":"memory_mvpa","outputs":{"runtime_root":{"path":"${RP_MVPA_ROOT:-runtime}"}}}}'
        )

        self.assertEqual(document["mvpa_set"]["name"], "memory_mvpa")
        self.assertEqual(document["mvpa_set"]["outputs"]["runtime_root"]["path"], "runtime")

    def test_project_init_bids_preprocess_preserves_empty_pre_activate_commands_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_bids_init_workspace(
                workspace_root,
                workspace_hpc={
                    "runtime_defaults": {
                        "default": "site-default",
                        "catalog": {
                            "site-default": {
                                "slurm": {
                                    "modules": ["StdEnv/2023", "python/3.11"],
                                    "pre_activate_commands": [],
                                    "prepare_directories": [],
                                }
                            }
                        },
                    }
                },
            )
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "deepprep-bold"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)

            exit_code, _ = self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-preprocess",
                    "--project",
                    "project-new-bids",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "fmripost_aroma",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            compute_path = workspace_root / "project" / "project-new-bids" / "config" / "compute.yaml"
            compute_text = compute_path.read_text(encoding="utf-8")
            compute = load_yaml(compute_path)["compute"]["slurm"]

        self.assertEqual(exit_code, 0)
        self.assertEqual(compute["modules"], ["StdEnv/2023", "python/3.11", "apptainer/1.3"])
        self.assertEqual(compute["pre_activate_commands"], [])
        self.assertEqual(compute["prepare_directories"], [])
        self.assertNotIn('- "[]"', compute_text)

    def test_project_init_bids_preprocess_materializes_workspace_runtime_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_bids_init_workspace(
                workspace_root,
                workspace_hpc={
                    "runtime_defaults": {
                        "default": "site-default",
                        "catalog": {
                            "site-default": {
                                "slurm": {
                                    "modules": ["StdEnv/2023", "python/3.11"],
                                    "pre_activate_commands": [
                                        "module load arrow/23.0.1",
                                        "export RP_CLUSTER=1",
                                    ],
                                    "prepare_directories": [
                                        "$APPTAINER_CACHEDIR",
                                        "$APPTAINER_TMPDIR",
                                    ],
                                    "remote_workspace_root": "/remote/workspace-default",
                                    "remote_artifacts_root": "/remote/scratch/shared-artifacts",
                                }
                            }
                        },
                    }
                },
            )
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "deepprep-bold"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)

            exit_code, _ = self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-preprocess",
                    "--project",
                    "project-new-bids",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "fmripost_aroma",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            compute = load_project_bundle("project-new-bids", workspace_root)["compute"]["compute"]["slurm"]

        self.assertEqual(exit_code, 0)
        self.assertEqual(compute["modules"], ["StdEnv/2023", "python/3.11", "apptainer/1.3"])
        self.assertEqual(
            compute["pre_activate_commands"],
            ["module load arrow/23.0.1", "export RP_CLUSTER=1"],
        )
        self.assertEqual(
            compute["prepare_directories"],
            ["$APPTAINER_CACHEDIR", "$APPTAINER_TMPDIR"],
        )
        self.assertEqual(compute["remote_workspace_root"], "/remote/workspace-default")
        self.assertEqual(compute["remote_artifacts_root"], "/remote/scratch/shared-artifacts")
        self.assertEqual(compute["cpus"], 4)
        self.assertEqual(compute["mem"], "32G")
        self.assertEqual(compute["time"], "12:00:00")

    def test_project_init_tabular_model_materializes_workspace_runtime_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_tabular_init_workspace(
                workspace_root,
                workspace_hpc={
                    "runtime_defaults": {
                        "default": "site-default",
                        "catalog": {
                            "site-default": {
                                "slurm": {
                                    "modules": ["StdEnv/2023", "python/3.11"],
                                    "pre_activate_commands": [
                                        "module load arrow/23.0.1",
                                        "export RP_CLUSTER=1",
                                    ],
                                    "prepare_directories": [
                                        "$APPTAINER_CACHEDIR",
                                        "$APPTAINER_TMPDIR",
                                    ],
                                    "remote_workspace_root": "/remote/workspace-default",
                                    "remote_artifacts_root": "/remote/scratch/shared-artifacts",
                                }
                            }
                        },
                    }
                },
            )

            exit_code, _ = self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "tabular-model",
                    "--project",
                    "project-new-tabular",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            compute = load_project_bundle("project-new-tabular", workspace_root)["compute"]["compute"]["slurm"]

        self.assertEqual(exit_code, 0)
        self.assertEqual(compute["modules"], ["StdEnv/2023", "python/3.11"])
        self.assertEqual(
            compute["pre_activate_commands"],
            ["module load arrow/23.0.1", "export RP_CLUSTER=1"],
        )
        self.assertEqual(
            compute["prepare_directories"],
            ["$APPTAINER_CACHEDIR", "$APPTAINER_TMPDIR"],
        )
        self.assertEqual(compute["remote_workspace_root"], "/remote/workspace-default")
        self.assertEqual(compute["remote_artifacts_root"], "/remote/scratch/shared-artifacts")
        self.assertEqual(compute["cpus"], 2)
        self.assertEqual(compute["mem"], "4G")
        self.assertEqual(compute["time"], "00:30:00")

    def test_merge_scaffold_runtime_compute_defaults_keeps_adapter_scalars_and_dedupes_lists(self) -> None:
        merged = _merge_scaffold_runtime_compute_defaults(
            {
                "slurm": {
                    "cpus": 4,
                    "mem": "16G",
                    "time": "02:00:00",
                    "ssh_host": "${RP_HPC_HOST:-}",
                    "modules": ["python/3.11", "apptainer/1.3"],
                    "environment": {
                        "APPTAINER_CACHEDIR": "$PROJECT/cache",
                    },
                    "pre_activate_commands": [
                        "module load arrow/23.0.1",
                        "export RP_TOOL=1",
                    ],
                    "prepare_directories": [
                        "$APPTAINER_CACHEDIR",
                        "$PROJECT/tool-cache",
                    ],
                }
            },
            {
                "name": "site-default",
                "slurm": {
                    "modules": ["StdEnv/2023", "python/3.11"],
                    "environment": {
                        "APPTAINER_CACHEDIR": "$SCRATCH/apptainer-cache",
                        "APPTAINER_TMPDIR": "$SCRATCH/apptainer-tmp",
                    },
                    "pre_activate_commands": [
                        "module load arrow/23.0.1",
                        "export RP_CLUSTER=1",
                    ],
                    "prepare_directories": [
                        "$APPTAINER_CACHEDIR",
                        "$APPTAINER_TMPDIR",
                    ],
                    "remote_workspace_root": "/remote/workspace-default",
                    "remote_artifacts_root": "/remote/scratch/site-artifacts",
                },
            },
        )

        self.assertEqual(merged["slurm"]["cpus"], 4)
        self.assertEqual(merged["slurm"]["mem"], "16G")
        self.assertEqual(merged["slurm"]["time"], "02:00:00")
        self.assertEqual(merged["slurm"]["ssh_host"], "${RP_HPC_HOST:-}")
        self.assertEqual(
            merged["slurm"]["modules"],
            ["StdEnv/2023", "python/3.11", "apptainer/1.3"],
        )
        self.assertEqual(
            merged["slurm"]["environment"],
            {
                "APPTAINER_CACHEDIR": "$PROJECT/cache",
                "APPTAINER_TMPDIR": "$SCRATCH/apptainer-tmp",
            },
        )
        self.assertEqual(
            merged["slurm"]["pre_activate_commands"],
            [
                "module load arrow/23.0.1",
                "export RP_CLUSTER=1",
                "export RP_TOOL=1",
            ],
        )
        self.assertEqual(
            merged["slurm"]["prepare_directories"],
            [
                "$APPTAINER_CACHEDIR",
                "$APPTAINER_TMPDIR",
                "$PROJECT/tool-cache",
            ],
        )
        self.assertEqual(merged["slurm"]["remote_workspace_root"], "/remote/workspace-default")
        self.assertEqual(merged["slurm"]["remote_artifacts_root"], "/remote/scratch/site-artifacts")

    def test_load_project_bundle_applies_workspace_runtime_defaults_to_existing_structured_project(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            self._write_tabular_slurm_workspace(workspace_root)

            workspace_config = load_yaml(workspace_root / "WORKSPACE.yaml")
            workspace_config["hpc"] = {
                "runtime_defaults": {
                    "default": "site-default",
                    "catalog": {
                        "site-default": {
                            "slurm": {
                                "modules": ["StdEnv/2023", "python/3.11"],
                                "pre_activate_commands": ["module load arrow/23.0.1"],
                                "prepare_directories": ["$APPTAINER_CACHEDIR"],
                                "environment": {"APPTAINER_TMPDIR": "$SCRATCH/apptainer-tmp"},
                                "remote_workspace_root": "/remote/workspace-default",
                                "remote_artifacts_root": "/remote/scratch/shared-artifacts",
                            }
                        }
                    },
                }
            }
            write_yaml(workspace_root / "WORKSPACE.yaml", workspace_config)
            write_yaml(
                workspace_root / "project" / "test-tabular" / "config" / "compute.yaml",
                {
                    "compute": {
                        "default_profile": "local",
                        "local": {"jobs": 1},
                        "slurm": {
                            "cpus": 1,
                            "mem": "4G",
                            "time": "00:30:00",
                        },
                    }
                },
            )

            slurm = load_project_bundle("test-tabular", workspace_root)["compute"]["compute"]["slurm"]

        self.assertEqual(slurm["modules"], ["StdEnv/2023", "python/3.11"])
        self.assertEqual(slurm["pre_activate_commands"], ["module load arrow/23.0.1"])
        self.assertEqual(slurm["prepare_directories"], ["$APPTAINER_CACHEDIR"])
        self.assertEqual(slurm["environment"], {"APPTAINER_TMPDIR": "$SCRATCH/apptainer-tmp"})
        self.assertEqual(slurm["remote_workspace_root"], "/remote/workspace-default")
        self.assertEqual(slurm["remote_artifacts_root"], "/remote/scratch/shared-artifacts")
        self.assertEqual(slurm["cpus"], 1)
        self.assertEqual(slurm["mem"], "4G")
        self.assertEqual(slurm["time"], "00:30:00")

    def test_load_project_bundle_keeps_project_remote_root_overrides_over_workspace_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            self._write_tabular_slurm_workspace(workspace_root)

            workspace_config = load_yaml(workspace_root / "WORKSPACE.yaml")
            workspace_config["hpc"] = {
                "runtime_defaults": {
                    "default": "site-default",
                    "catalog": {
                        "site-default": {
                            "slurm": {
                                "remote_workspace_root": "/remote/workspace-default",
                                "remote_artifacts_root": "/remote/scratch/shared-artifacts",
                            }
                        }
                    },
                }
            }
            write_yaml(workspace_root / "WORKSPACE.yaml", workspace_config)
            write_yaml(
                workspace_root / "project" / "test-tabular" / "config" / "compute.yaml",
                {
                    "compute": {
                        "default_profile": "local",
                        "local": {"jobs": 1},
                        "slurm": {
                            "remote_workspace_root": "/remote/project-specific-workspace",
                            "remote_artifacts_root": "/remote/project-specific-artifacts",
                            "cpus": 1,
                            "mem": "4G",
                            "time": "00:30:00",
                        },
                    }
                },
            )

            slurm = load_project_bundle("test-tabular", workspace_root)["compute"]["compute"]["slurm"]

        self.assertEqual(slurm["remote_workspace_root"], "/remote/project-specific-workspace")
        self.assertEqual(slurm["remote_artifacts_root"], "/remote/project-specific-artifacts")

    def test_load_project_bundle_preserves_compute_when_workspace_runtime_defaults_are_unset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            self._write_tabular_slurm_workspace(workspace_root)
            compute_path = workspace_root / "project" / "test-tabular" / "config" / "compute.yaml"
            expected_compute = {
                "compute": {
                    "default_profile": "local",
                    "local": {"jobs": 1},
                    "slurm": {
                        "cpus": 2,
                        "mem": "8G",
                        "time": "01:00:00",
                    },
                }
            }
            write_yaml(compute_path, expected_compute)

            compute = load_project_bundle("test-tabular", workspace_root)["compute"]

        self.assertEqual(compute, expected_compute)

    def test_validate_project_bundle_rejects_empty_slurm_prepare_directories_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            bundle = self._write_bids_validation_fixture(workspace_root, derivative_name="deepprep-bold")
            bundle["compute"]["compute"] = {
                "default_profile": "slurm",
                "slurm": {
                    "prepare_directories": ["$APPTAINER_CACHEDIR", ""],
                },
            }

            errors = validate_project_bundle(bundle, root=workspace_root)

        self.assertIn(
            "WORKSPACE.yaml config/compute.yaml compute.slurm.prepare_directories[1] must contain a non-empty string.",
            errors,
        )

    def test_project_init_bids_preprocess_rejects_project_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_bids_init_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "deepprep-bold"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)

            error = self._run_cli_system_exit_for_workspace(
                [
                    "project",
                    "init",
                    "bids-preprocess",
                    "--project",
                    "../escape",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "fmripost_aroma",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )

        self.assertEqual(error, "--project must be a simple project name, not a path.")

    def test_project_init_tabular_model_rejects_path_like_dataset_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_tabular_init_workspace(workspace_root)

            dataset_error = self._run_cli_system_exit_for_workspace(
                [
                    "project",
                    "init",
                    "tabular-model",
                    "--project",
                    "project-new-tabular",
                    "--dataset",
                    "../escape",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            canonical_dataset_error = self._run_cli_system_exit_for_workspace(
                [
                    "project",
                    "init",
                    "tabular-model",
                    "--project",
                    "project-new-tabular",
                    "--canonical-dataset",
                    "nested/name",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )

        self.assertEqual(dataset_error, "--dataset must be a simple name, not a path.")
        self.assertEqual(canonical_dataset_error, "--canonical-dataset must be a simple name, not a path.")

    def test_project_init_tabular_model_rejects_path_like_batch_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_tabular_init_workspace(workspace_root)

            error = self._run_cli_system_exit_for_workspace(
                [
                    "project",
                    "init",
                    "tabular-model",
                    "--project",
                    "project-new-tabular",
                    "--batch",
                    "../bad",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )

        self.assertEqual(error, "--batch must be a simple name, not a path.")

    def test_project_init_tabular_model_rejects_invalid_canonical_features_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_tabular_init_workspace(workspace_root)

            absolute_error = self._run_cli_system_exit_for_workspace(
                [
                    "project",
                    "init",
                    "tabular-model",
                    "--project",
                    "project-new-tabular",
                    "--canonical-features-root",
                    "/absolute/path",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            escape_error = self._run_cli_system_exit_for_workspace(
                [
                    "project",
                    "init",
                    "tabular-model",
                    "--project",
                    "project-new-tabular",
                    "--canonical-features-root",
                    "../escape",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )

        self.assertEqual(
            absolute_error,
            "--canonical-features-root must be a relative path under the canonical dataset root.",
        )
        self.assertEqual(
            escape_error,
            "--canonical-features-root must be a relative path under the canonical dataset root.",
        )

    def test_project_init_bids_preprocess_rejects_missing_local_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_bids_init_workspace(workspace_root)

            error = self._run_cli_system_exit_for_workspace(
                [
                    "project",
                    "init",
                    "bids-preprocess",
                    "--project",
                    "project-new-bids",
                    "--study-root",
                    str(workspace_root / "missing-study"),
                    "--derivative-root",
                    str(workspace_root / "missing-derivative"),
                    "--tool",
                    "fmripost_aroma",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )

        self.assertIn("--study-root was not found:", error)

    def test_project_init_bids_preprocess_rejects_nonabsolute_remote_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_bids_init_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "deepprep-bold"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)

            error = self._run_cli_system_exit_for_workspace(
                [
                    "project",
                    "init",
                    "bids-preprocess",
                    "--project",
                    "project-new-bids",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "fmripost_aroma",
                    "--remote-study-root",
                    "relative/remote/root",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )

        self.assertEqual(error, "--remote-study-root must be an absolute remote POSIX path.")

    def test_run_plan_writes_manifest_and_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            exit_code, _ = self._run_cli(
                ["run", "plan", "preprocess", "bids", "--run-id", "unit-plan"],
                artifact_root,
            )
            manifest = load_yaml(artifact_root / "runs" / "unit-plan" / "run-manifest.yaml")
            status = load_yaml(artifact_root / "runs" / "unit-plan" / "status.yaml")
            pipeline_defaults = load_yaml(WORKSPACE_ROOT / "pipelines" / "preprocess-bids" / "config" / "defaults.yaml")

        self.assertEqual(exit_code, 0)
        self.assertEqual(manifest["run_id"], "unit-plan")
        self.assertEqual(manifest["tool"]["name"], "fmripost_aroma")
        self.assertEqual(
            manifest["tool"]["adapter"],
            "research_platform.neuro.fmripost_aroma.adapter:FmripostAromaAdapter",
        )
        self.assertEqual(manifest["dataset"]["derivative_name"], "deepprep-bold")
        self.assertEqual(manifest["execution"]["mode"], "plan")
        self.assertEqual(manifest["batch"]["row_count"], 2)
        self.assertEqual(manifest["resources"]["workload"], "bids_preprocess")
        self.assertNotEqual(manifest["resources"]["preset"], "legacy")
        self.assertIn("--cores", manifest["execution"]["command"])
        self.assertEqual(
            str(manifest["execution"]["command"][manifest["execution"]["command"].index("--cores") + 1]),
            "4",
        )
        self.assertIn("--set-threads", manifest["execution"]["command"])
        self.assertIn("bids_preprocess_unit=4", manifest["execution"]["command"])
        self.assertNotIn("bids_preprocess=4", manifest["execution"]["command"])
        self.assertIn("--set-resources", manifest["execution"]["command"])
        self.assertIn("bids_preprocess_unit:mem_mb=16384", manifest["execution"]["command"])
        self.assertIn("bids_preprocess_unit:cpus_per_task=4", manifest["execution"]["command"])
        self.assertIn("bids_preprocess_unit:runtime=2h", manifest["execution"]["command"])
        self.assertNotIn("bids_preprocess:mem_mb=16384", manifest["execution"]["command"])
        self.assertNotIn("bids_preprocess:cpus_per_task=4", manifest["execution"]["command"])
        self.assertNotIn("bids_preprocess:runtime=02:00:00", manifest["execution"]["command"])
        self.assertEqual(
            manifest["execution"]["command"][-2:],
            ["--", pipeline_defaults["workflow"]["default_target"]],
        )
        self.assertLess(
            manifest["execution"]["command"].index("--set-resources"),
            manifest["execution"]["command"].index("--"),
        )
        self.assertEqual(manifest["execution"]["command"][-1], pipeline_defaults["workflow"]["default_target"])
        self.assertTrue(
            manifest["outputs"]["runtime_plan"].endswith(pipeline_defaults["planner"]["outputs"]["runtime_plan_filename"])
        )
        self.assertTrue(
            manifest["outputs"]["command_script"].endswith(
                pipeline_defaults["planner"]["outputs"]["command_script_filename"]
            )
        )
        self.assertTrue(
            manifest["outputs"]["completion_marker"].endswith(
                pipeline_defaults["planner"]["outputs"]["completion_marker_filename"]
            )
        )
        self.assertEqual(status["state"], "planned")
        self.assertEqual(
            manifest["publish_back"],
            {
                "default_policy": "never",
                "plan_path": str((artifact_root / "runs" / "unit-plan" / "publish-back-plan.yaml").resolve()),
                "items": [
                    {
                        "source": str((artifact_root / "runs" / "unit-plan" / "outputs" / "fmripost_aroma").resolve()),
                        "destination": str((WORKSPACE_ROOT / "datasets" / "ds-bids-example" / "derivatives" / "fmripost_aroma").resolve()),
                    }
                ],
            },
        )

    def test_preprocess_bids_snakefile_exposes_unit_fanout_and_aggregate_marker_contract(self) -> None:
        snakefile_path = WORKSPACE_ROOT / "pipelines" / "preprocess-bids" / "workflow" / "Snakefile"
        snakefile_text = snakefile_path.read_text(encoding="utf-8")

        self.assertIn("checkpoint bids_preprocess_plan:", snakefile_text)
        self.assertIn("rule bids_preprocess_container_prep:", snakefile_text)
        self.assertIn("rule bids_preprocess_unit:", snakefile_text)
        self.assertIn('UNIT_MARKER_PATTERN = str(RUN_OUTPUT_ROOT / "runtime-plan-markers" / TOOL / "{unit_id}.txt")', snakefile_text)
        self.assertIn('CONTAINER_PREP_MARKER = str(RUN_OUTPUT_ROOT / "runtime-plan-markers" / TOOL / "_container-ready.txt")', snakefile_text)
        self.assertIn('CONTAINER_PREP_RUNTIME = "60m"', snakefile_text)
        self.assertIn("CONTAINER_PREP_CPUS_PER_TASK = 2", snakefile_text)
        self.assertIn("mem_mb=CONTAINER_PREP_MEM_MB", snakefile_text)
        self.assertIn("cpus_per_task=CONTAINER_PREP_CPUS_PER_TASK", snakefile_text)
        self.assertIn("container_prep=CONTAINER_PREP_MARKER", snakefile_text)
        self.assertIn("unit_markers=_runtime_unit_markers", snakefile_text)
        self.assertIn("--aggregate-only --marker {params.marker:q}", snakefile_text)

    def test_analysis_bids_snakefile_exposes_container_prep_and_unit_fanout_contract(self) -> None:
        snakefile_path = WORKSPACE_ROOT / "pipelines" / "analysis-bids" / "workflow" / "Snakefile"
        snakefile_text = snakefile_path.read_text(encoding="utf-8")

        self.assertIn("checkpoint bids_analysis_plan:", snakefile_text)
        self.assertIn("rule bids_analysis_container_prep:", snakefile_text)
        self.assertIn("rule bids_analysis_unit:", snakefile_text)
        self.assertIn('UNIT_MARKER_PATTERN = str(RUN_OUTPUT_ROOT / "runtime-plan-markers" / TOOL / "{unit_id}.txt")', snakefile_text)
        self.assertIn('CONTAINER_PREP_MARKER = str(RUN_OUTPUT_ROOT / "runtime-plan-markers" / TOOL / "_container-ready.txt")', snakefile_text)
        self.assertIn('CONTAINER_PREP_RUNTIME = "60m"', snakefile_text)
        self.assertIn("CONTAINER_PREP_CPUS_PER_TASK = 2", snakefile_text)
        self.assertIn("mem_mb=CONTAINER_PREP_MEM_MB", snakefile_text)
        self.assertIn("cpus_per_task=CONTAINER_PREP_CPUS_PER_TASK", snakefile_text)
        self.assertIn("container_prep=CONTAINER_PREP_MARKER", snakefile_text)
        self.assertIn("unit_markers=_runtime_unit_markers", snakefile_text)
        self.assertIn("--aggregate-only --marker {params.marker:q}", snakefile_text)

    def test_bids_snakefiles_quote_arguments_and_always_check_the_aggregate(self):
        for action in ("analysis", "preprocess"):
            text = (WORKSPACE_ROOT / f"pipelines/{action}-bids/workflow/Snakefile").read_text()
            self.assertIn("MANIFEST, RUN_OUTPUT_ROOT = managed_workflow_paths(WORKSPACE_ROOT, config)", text)
            target = text.split(f"rule bids_{action}:", 1)[1].split("\n\n", 1)[0]
            self.assertIn("default_target: True", target)
            self.assertNotIn("output:", target)
            self.assertIn("--aggregate-only", target)
            commands = [line.strip().strip('"') for line in text.splitlines() if line.strip().startswith('"python3 ')]
            self.assertEqual(len(commands), 4)
            path = "/example/a study's spaced & (quoted) path"
            for command in commands:
                expected = []
                for token in command.split():
                    if token.startswith("{"):
                        self.assertTrue(token.endswith(":q}"))
                        command = command.replace(token, shlex.quote(path))
                        token = path
                    expected.append(token)
                self.assertEqual(shlex.split(command), expected)

    def test_run_plan_targets_execution_rule_resources_but_keeps_final_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            exit_code, _ = self._run_cli(
                ["run", "plan", "preprocess", "bids", "--run-id", "unit-plan-fanout-resources"],
                artifact_root,
            )
            manifest = load_yaml(artifact_root / "runs" / "unit-plan-fanout-resources" / "run-manifest.yaml")

        self.assertEqual(exit_code, 0)
        command = manifest["execution"]["command"]
        self.assertIn("bids_preprocess_unit=4", command)
        self.assertIn("bids_preprocess_unit:mem_mb=16384", command)
        self.assertIn("bids_preprocess_unit:cpus_per_task=4", command)
        self.assertIn("bids_preprocess_unit:runtime=2h", command)
        self.assertNotIn("bids_preprocess=4", command)
        self.assertNotIn("bids_preprocess:mem_mb=16384", command)
        self.assertEqual(command[-2:], ["--", "bids_preprocess"])

    def test_bids_task_scoped_plan_records_selection_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            exit_code, _ = self._run_cli(
                ["run", "plan", "preprocess", "bids", "--run-id", "unit-plan-task", "--task-id", "memory"],
                artifact_root,
            )
            manifest = load_yaml(artifact_root / "runs" / "unit-plan-task" / "run-manifest.yaml")

        self.assertEqual(exit_code, 0)
        self.assertEqual(manifest["selection"]["task_id"], "memory")

    def test_run_submit_preprocess_bids_executes_generic_stage_and_submit_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            with mock.patch(
                "research_platform.core.cli.execute_stage_plan",
                side_effect=_successful_stage,
            ) as stage_mock:
                with mock.patch(
                    "research_platform.core.cli.execute_submit_plan",
                    side_effect=lambda plan: _successful_submit(plan, "12345"),
                ) as submit_mock:
                    exit_code, output = self._run_cli(
                        ["run", "submit", "preprocess", "bids", "--run-id", "unit-submit-bids", "--execute"],
                        artifact_root,
                        extra_env={
                            **SLURM_ROOTS,
                            "RP_HPC_PROFILE": "",
                            "RESEARCH_HPC_PROFILE": "",
                            "RP_SSH_CONFIG": "",
                            "RESEARCH_HPC_SSH_CONFIG": "",
                        },
                    )
            status = load_yaml(artifact_root / "runs" / "unit-submit-bids" / "status.yaml")

        self.assertEqual(exit_code, 0)
        self.assertEqual(stage_mock.call_count, 1)
        self.assertEqual(submit_mock.call_count, 1)
        self.assertIn("BIDS submit summary", output)
        self.assertIn("Tool: fmripost_aroma", output)
        self.assertIn(
            "Adapter: research_platform.neuro.fmripost_aroma.adapter:FmripostAromaAdapter",
            output,
        )
        self.assertIn("Run id: unit-submit-bids", output)
        self.assertIn("Stage result: staged", output)
        self.assertIn("Submit result: submitted", output)
        self.assertIn("Submit job id: 12345", output)
        self.assertEqual(status["state"], "submitted")
        self.assertEqual(str(status["job_id"]), "12345")

    def test_run_submit_bids_variants_plan_without_remote_execution(self) -> None:
        cases = (
            (
                ["run", "submit", "preprocess", "bids", "--run-id", "unit-submit-preprocess-plan"],
                "unit-submit-preprocess-plan",
                False,
            ),
            (
                ["run", "submit", "preprocess", "bids", "--run-id", "unit-submit-preprocess-dry", "--dry-run"],
                "unit-submit-preprocess-dry",
                True,
            ),
            (
                ["run", "submit", "analysis", "bids", "--run-id", "unit-submit-analysis-default"],
                "unit-submit-analysis-default",
                False,
            ),
            (
                ["run", "submit", "analysis", "bids", "--run-id", "unit-submit-analysis-plan", "--dry-run"],
                "unit-submit-analysis-plan",
                True,
            ),
        )
        for argv, run_id, expected_dry_run in cases:
            with self.subTest(run_id=run_id):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    artifact_root = Path(tmp_dir) / "artifacts"
                    with mock.patch("research_platform.core.cli.execute_stage_plan") as stage_mock:
                        with mock.patch("research_platform.core.cli.execute_submit_plan") as submit_mock:
                            with mock.patch(
                                "research_platform.core.cli.subprocess.run",
                                side_effect=AssertionError("submission planning must not invoke a subprocess"),
                            ):
                                exit_code, output = self._run_cli(argv, artifact_root)
                    payload = json.loads(output)
                    manifest = load_yaml(artifact_root / "runs" / run_id / "run-manifest.yaml")

                self.assertEqual(exit_code, 0)
                stage_mock.assert_not_called()
                submit_mock.assert_not_called()
                self.assertEqual(payload["mode"], "plan")
                self.assertEqual(payload["dry_run"], expected_dry_run)
                self.assertTrue(payload["stage"]["prepare_commands"])
                self.assertTrue(payload["submission"]["submit_command"])
                self.assertTrue(any(path.endswith("run-manifest.yaml") for path in payload["local_files"]))
                self.assertTrue(any(path.endswith("submit.sbatch") for path in payload["local_files"]))
                self.assertEqual(manifest["execution"]["dry_run"], expected_dry_run)

    def test_tabular_run_selectors_are_unambiguous_and_workflow_specific(self):
        parser = core_cli._build_parser()
        for mode in ("plan", "local", "slurm"):
            for route, selectors in (
                ("train model", ["--batch", "default"]),
                ("preprocess tabular", ["--batch=default"]),
                ("evaluate model", ["--batch", "default", "--input-run=training"]),
                ("analysis tabular", ["--analysis", "summary"]),
            ):
                command = ["run", mode, *route.split(), "--project=test-tabular", "--run-id", "one", *selectors]
                cases = [
                    ["--project", "other"], ["--run-id=one"], ["--task-id", "rest"], ["--row-run-id=02"],
                    ["--batch", "other"],
                ]
                if route == "evaluate model":
                    cases.append(["--input-run", "another"])
                if route == "analysis tabular":
                    cases.append(["--analysis=other"])
                if mode == "slurm":
                    cases.extend([
                        ["--profile=one", "--profile", "other"], ["--config=a", "--config=b"],
                        ["--role", "login", "--role=robot"],
                    ])
                for extra in cases:
                    with self.subTest(command=command, extra=extra), redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit):
                            parser.parse_args([*command, *extra])
        args = parser.parse_args(["run", "plan", "analysis", "tabular", "--analysis=-score"])
        self.assertEqual(args.analysis, "-score")
        args = parser.parse_args([
            "run", "plan", "analysis", "bids", "--task-id", "rest", "--task-id=task-rest",
            "--subject-id", "001", "--subject-id", "002",
        ])
        self.assertEqual(args.subject_id, ["001", "002"])

    def test_run_abbreviations_cannot_authorize_execution(self):
        for mode, route, option in (
            ("submit", ["analysis", "tabular", "--analysis=summary"], "--ex"),
            ("local", ["train", "model"], "--exec"),
            ("submit", ["preprocess", "bids"], "--exec"),
        ):
            with (
                self.subTest(mode=mode, route=route), redirect_stderr(io.StringIO()),
                mock.patch.object(core_cli, "load_local_hpc_env_defaults"),
                mock.patch.object(core_cli, "apply_hpc_target_defaults"),
                mock.patch.object(core_cli, f"_handle_run_{mode}") as dispatch,
            ):
                with self.assertRaises(SystemExit) as error:
                    main(["run", mode, *route, option])
                self.assertEqual(error.exception.code, 2)
                dispatch.assert_not_called()

    def test_submit_help_lists_only_supported_routes(self):
        parser = core_cli._build_parser()
        for route in ([], ["analysis", "tabular"], ["preprocess"]):
            output = io.StringIO()
            with redirect_stdout(output), self.assertRaises(SystemExit) as help_exit:
                parser.parse_args(["run", "submit", *route, "--help"])
            self.assertEqual(help_exit.exception.code, 0)
            text = output.getvalue()
            if not route:
                self.assertIn("rp run slurm", text)
                self.assertNotIn(",train", text)
                self.assertNotIn(",evaluate", text)
            elif route[0] == "analysis":
                self.assertIn("--analysis", text)
                for option in ("--batch", "--task-id", "--row-run-id", "--discover"):
                    self.assertNotIn(option, text)
            else:
                self.assertIn("bids", text)
                self.assertNotIn("tabular", text)
        for route in ("preprocess tabular", "train model", "evaluate model"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                parser.parse_args(["run", "submit", *route.split(), "--help"])
            self.assertEqual(error.exception.code, 2)

    def test_tabular_ignored_or_ambiguous_options_cannot_authorize_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = self._write_tabular_slurm_workspace(root)
            (project / "config/analysis").mkdir()
            write_yaml(project / "config/analysis/summary.yaml", {
                "analysis": {"kind": "summary_table", "columns": ["feature_a"],
                             "input_table": "datasets/ds-tabular/derivatives/features/test-tabular/toy_features.tsv"},
            })
            options = dict(
                workspace_root=root, artifact_root=root / "artifacts",
                extra_env={"RESEARCH_HPC_PROFILE": "", "RP_HPC_PROFILE": ""},
            )
            base = ["run", "submit", "analysis", "tabular", "--analysis=summary", "--run-id", "review"]
            self.assertEqual(self._run_cli_for_workspace(base, **options)[0], 0)
            before = _filesystem_snapshot(root / "artifacts")
            for extra in (
                ["--run-id=other"], ["--analysis", "summary"], ["--batch", "other"], ["--task-id=rest"],
                ["--discover"], ["--project", ""], ["--profile="], ["--config", " "],
                ["--config", "unused.yaml"], ["--role=robot"],
            ):
                with (
                    self.subTest(extra=extra), redirect_stderr(io.StringIO()),
                    mock.patch.object(core_cli, "execute_stage_plan", return_value={"ok": True}) as stage,
                    mock.patch.object(core_cli, "execute_submit_plan", side_effect=_successful_submit) as submit,
                    mock.patch.object(core_cli.subprocess, "run", side_effect=AssertionError("unexpected process")),
                ):
                    for run_id in ("review", "fresh"):
                        with self.assertRaises(SystemExit):
                            self._run_cli_for_workspace([*base[:-1], run_id, "--execute", *extra], **options)
                    stage.assert_not_called()
                    submit.assert_not_called()
                    self.assertEqual(_filesystem_snapshot(root / "artifacts"), before)

    def test_tabular_profile_options_require_a_resolved_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_tabular_slurm_workspace(root)
            options = dict(workspace_root=root, artifact_root=root / "artifacts")
            base = ["run", "slurm", "train", "model", "--run-id", "training"]
            env = {"RP_HPC_PROFILE": "", "RESEARCH_HPC_PROFILE": ""}
            for extra in (["--role=login"], ["--config=custom.yaml"]):
                with self.subTest(extra=extra):
                    error = self._run_cli_system_exit_for_workspace([*base, *extra], extra_env=env, **options)
                    self.assertIn("--profile", error)
                    self.assertFalse((root / "artifacts/runs/training").exists())
            write_yaml(root / "custom.yaml", {"profiles": {"synthetic": {"host": "cluster.example"}}})
            env["RP_HPC_PROFILE"] = "synthetic"
            code, _ = self._run_cli_for_workspace([*base, "--role=robot", "--config=custom.yaml"], extra_env=env, **options)
            self.assertEqual(code, 0)
            plan = load_yaml(root / "artifacts/runs/training/run-manifest.yaml")
            self.assertEqual(plan["hpc"]["connection"], {
                "kind": "ssh-profile", "profile": "synthetic", "role": "robot", "config": "custom.yaml",
            })

    def _tabular_submit_fixture(self):
        self.enterContext(mock.patch.dict(os.environ, {}, clear=True))
        self.enterContext(mock.patch("shutil.which", return_value=None))
        for target in ("subprocess.run", "subprocess.Popen", "research_platform.core.cli.execute_stage_plan",
                       "research_platform.core.cli.execute_submit_plan"):
            self.enterContext(mock.patch(target, side_effect=AssertionError))
        workspace = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        project = self._write_tabular_slurm_workspace(workspace)
        spec = project / "config/analysis/summary.yaml"
        spec.parent.mkdir()
        table = "datasets/ds-tabular/derivatives/features/test-tabular/toy_features.tsv"
        write_yaml(spec, {"analysis": {"kind": "summary_table", "columns": ["feature_a"], "input_table": table}})

        def cli(run_id, *options, roots=SLURM_ROOTS):
            return self._run_cli_for_workspace(
                ["run", "submit", "analysis", "tabular", "--analysis", "summary", "--run-id", run_id, *options],
                workspace_root=workspace, artifact_root=workspace / "artifacts", extra_env=roots,
            )

        return workspace / "artifacts/runs", workspace / table, spec, cli

    def test_tabular_slurm_reviews_commands_only_with_a_configured_target(self):
        runs, _, _, _ = self._tabular_submit_fixture()
        root = runs.parents[1]
        write_yaml(root / "site.yaml", {"profiles": {"site": {"host": "cluster.example"}}})
        routes = [
            ("fit", "train", "model"), ("score", "evaluate", "model"),
            ("prep", "preprocess", "tabular"), ("summary", "analysis", "tabular", "--analysis", "summary"),
        ]
        for target in ("host", "profile", "offline"):
            flags = ["--profile", "site", "--config", "site.yaml"] if target == "profile" else []
            env = {**SLURM_ROOTS, "RP_HPC_HOST": "example-hpc" if target == "host" else ""}
            for name, *route in routes:
                with self.subTest(target=target, name=name):
                    run_id = f"{target}-{name}"
                    if name == "score":
                        route.extend(["--input-run", f"{target}-fit"])
                    code, _ = self._run_cli_for_workspace(
                        ["run", "slurm", *route, "--run-id", run_id, *flags],
                        workspace_root=root, artifact_root=runs.parent, extra_env=env,
                    )
                    self.assertEqual(code, 0)
                    plan = load_yaml(runs / run_id / "run-manifest.yaml")
                    if target == "offline":
                        self.assertNotIn("commands_sha256", plan["hpc"])
                    else:
                        self.assertRegex(plan["hpc"].get("commands_sha256", ""), r"^[0-9a-f]{64}$")

    def test_tabular_slurm_evaluation_reviews_effective_profile_and_transfer_filters(self):
        runs, _, _, _ = self._tabular_submit_fixture()
        root = runs.parents[1]
        options = dict(workspace_root=root, artifact_root=runs.parent, extra_env=SLURM_ROOTS)
        config = root / "site.yaml"
        profile = ["--profile", "site", "--config", str(config)]
        login = {"host": "cluster.example", "user": "researcher", "port": 2222}
        site = {"roles": {"login": login}}
        write_yaml(config, {"profiles": {"site": site}})
        filters = root / "ops/sync/rsync"
        (filters / "exclude.project-overlay.txt").touch()
        train = ["run", "slurm", "train", "model", "--run-id", "fit", *profile]
        self.assertEqual(self._run_cli_for_workspace(train, **options)[0], 0)
        score = ["run", "slurm", "evaluate", "model", "--input-run", "fit", *profile, "--run-id"]
        (filters / "exclude.workspace.txt").write_text("irrelevant\n")
        site["roles"]["robot"] = {"host": "other.example"}
        write_yaml(config, {"profiles": {"site": site, "other": {"host": "unrelated.example"}}})
        self.assertEqual(self._run_cli_for_workspace([*score, "matched"], **options)[0], 0)

        def refused(name):
            error = self._run_cli_system_exit_for_workspace([*score, name], **options)
            self.assertIn("Invalid SLURM training plan", error)
            self.assertFalse((runs / name).exists())

        for name in ("exclude.txt", "exclude.common.txt", "exclude.tabular-ml.txt", "exclude.project-overlay.txt"):
            with self.subTest(policy=name):
                path = filters / name
                path.write_text("changed\n")
                try:
                    refused(name.replace(".", "-"))
                finally:
                    path.write_text("")
        for key, change in (("host", "other.example"), ("user", "other"), ("port", 2223)):
            with self.subTest(key=key):
                write_yaml(config, {"profiles": {"site": {"roles": {"login": {**login, key: change}}}}})
                refused(key)
        with self.subTest(cause="duplicate host"):
            config.write_text(
                "profiles:\n  site:\n    roles:\n      login:\n        host: other.example\n"
                "        host: cluster.example\n        user: researcher\n        port: 2222\n"
            )
            refused("duplicate-host")
        with self.subTest(cause="missing profile"):
            write_yaml(config, {"profiles": {}})
            refused("missing-profile")
        with self.subTest(cause="missing config"):
            config.unlink()
            refused("missing-config")

    def test_tabular_slurm_rechecks_training_commands_during_evaluation_planning(self):
        runs, _, _, _ = self._tabular_submit_fixture()
        root = runs.parents[1]
        config = self._write_ssh_profile_config(root)
        options = dict(workspace_root=root, artifact_root=runs.parent, extra_env=SLURM_ROOTS)
        profile = ["--profile", "interactive-login", "--config", str(config)]
        train = ["run", "slurm", "train", "model", "--run-id", "fit", *profile]
        self.assertEqual(self._run_cli_for_workspace(train, **options)[0], 0)
        policy = root / "ops/sync/rsync/exclude.txt"
        bind = core_cli.remote_run.bind_commands
        profile_text = config.read_text()
        for change in ("persistent", "temporary-host", "temporary-policy", "missing-profile"):
            config.write_text(profile_text)

            def change_at_render(workspace, run, manifest):
                if manifest["workflow"]["action"] != "evaluate":
                    return bind(workspace, run, manifest)
                path = policy if change == "temporary-policy" else config
                original = path.read_text()
                if change == "temporary-policy":
                    path.write_text("changed\n")
                elif change != "missing-profile":
                    path.write_text(original.replace("cluster.example", "other.example"))
                bind(workspace, run, manifest)
                if change.startswith("temporary"):
                    path.write_text(original)
                elif change == "missing-profile":
                    config.unlink()

            with self.subTest(change=change), mock.patch.object(
                core_cli.remote_run, "bind_commands", side_effect=change_at_render,
            ):
                error = self._run_cli_system_exit_for_workspace(
                    ["run", "slurm", "evaluate", "model", "--input-run", "fit", "--run-id", change, *profile],
                    **options,
                )
                self.assertIn("planning evaluation", error)
                if change == "missing-profile":
                    self.assertIn("SSH profile config was not found", error)
                self.assertFalse((runs / change).exists())

    def test_submit_requires_run_id_for_execution(self):
        parser = core_cli._build_parser()
        for route in (("preprocess", "bids"), ("analysis", "bids"), ("analysis", "tabular", "--analysis", "summary")):
            args = ["run", "submit", *route]
            for extra, message in (([], "--run-id"), (["--run-id", "run", "--execute"], "only once")):
                with (
                    self.subTest(route=route, extra=extra),
                    mock.patch.object(core_cli, "_workspace_context", side_effect=AssertionError),
                    self.assertRaisesRegex(SystemExit, message),
                ):
                    request = parser.parse_args([*args, "--execute", *extra])
                    request.handler(request)
            output = io.StringIO()
            with redirect_stderr(output), self.assertRaises(SystemExit):
                parser.parse_args([*args, "--profile", ""])
            self.assertIn("--profile", output.getvalue())
            self.assertNotIn("BIDS label", output.getvalue())

    def test_bids_job_control_follows_one_recorded_allocation_and_profile(self):
        runs, _, submit = self._bids_submission_fixture()
        root = runs / "submitted"
        workspace = runs.parents[1]
        profile = self._write_ssh_profile_config(workspace)
        options = ("--profile", "interactive-login", "--config", str(profile))

        def accepted(plan):
            return _successful_submit(plan, "517") | {"stdout": "517;alpha\n", "cluster": "alpha"}

        with (
            mock.patch.object(core_cli, "execute_stage_plan", side_effect=_successful_stage),
            mock.patch.object(core_cli, "execute_submit_plan", side_effect=accepted),
        ):
            self.assertEqual(submit("submit", root.name, *options, "--execute")[0], 0)

        def control(action, *args):
            return self._run_cli_for_workspace(
                ["hpc", action, "--run-id", root.name, *args], workspace_root=workspace,
                artifact_root=runs.parent, extra_env=SLURM_ROOTS,
            )

        def running(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 0, "517\tRUNNING\tjob\talice\t00:01\tnode\n", "")

        with mock.patch("subprocess.run", side_effect=running) as process:
            for path in (profile, root / "submit.sbatch", root / "hpc/stage-plan.yaml",
                         runs / ".submitted.job/acknowledgement.json", root / "status.yaml"):
                saved = path.read_bytes()
                path.write_bytes(saved.replace(b"cluster.example", b"other.example") if path == profile
                                 else saved.replace(b"517", b"518") if path.name == "status.yaml" else saved + b"\n")
                with self.subTest(path=path):
                    self.assertNotEqual(control("status", "--live", *options)[0], 0)
                    self.assertNotEqual(control("cancel")[0], 0)
                changed = path.read_bytes()
                path.write_bytes(saved)
                if path.name != "status.yaml":
                    before = (root / "status.yaml").read_bytes()
                    with self.subTest(during_sync=path), mock.patch("os.fsync", side_effect=lambda fd: path.write_bytes(changed)):
                        self.assertNotEqual(control("cancel")[0], 0)
                        self.assertEqual((root / "status.yaml").read_bytes(), before)
                        self.assertFalse((runs / ".submitted.claim").exists())
                    path.write_bytes(saved)
            process.assert_not_called()
            self.assertEqual(control("pull")[0], 0)
            for _ in range(2):
                code, output = control("cancel")
                self.assertEqual(code, 0, output)
                self.assertEqual(json.loads(output)["cancel_command"][-1], "scancel -M alpha 517")
            code, output = control("status", "--live")
            self.assertEqual(code, 0, output)
            self.assertIn("-M alpha", process.call_args.args[0][-1])

            def changed(argv, **kwargs):
                profile.write_text(profile.read_text().replace("cluster.example", "other.example"))
                return running(argv)

            process.side_effect = changed
            code, output = control("status", "--live")
            self.assertNotEqual(code, 0)
            self.assertNotIn("RUNNING", output)

            (runs / ".submitted.job").rename(runs / "preserved")
            process.reset_mock()
            self.assertNotEqual(control("cancel")[0], 0)
            self.assertNotEqual(control("status", "--live")[0], 0)
            self.assertIn("warning", json.loads(control("status")[1]))
            process.assert_not_called()

    def test_bids_submission_survives_status_failure_and_blocks_restored_plan(self):
        runs, _, cli = self._bids_submission_fixture()
        name = "known"
        cli("submit", name)
        status = runs / name / "status.yaml"
        planned = status.read_bytes()
        writer = core_cli.write_status

        def write(root, state):
            if state["state"] == "submitted":
                raise OSError("write failed")
            return writer(root, state)

        with (
            mock.patch.object(core_cli, "write_status", side_effect=write),
            mock.patch.object(core_cli, "execute_stage_plan", side_effect=_successful_stage) as stage,
            mock.patch.object(core_cli, "execute_submit_plan", side_effect=lambda p: _successful_submit(p, "517")) as dispatch,
        ):
            code, output = cli("submit", name, "--execute")
            self.assertNotEqual(code, 0)
            self.assertIn("517", output)
            self.assertIn("scheduler", output)
            ack = json.loads((runs / ".known.job/acknowledgement.json").read_bytes())
            self.assertEqual(ack["job_id"], "517")
            status.write_bytes(planned)
            with self.assertRaises(SystemExit):
                cli("submit", name, "--execute")
            stage.assert_called_once()
            dispatch.assert_called_once()

    def test_submit_acknowledgement_must_match_raw_command_and_job(self):
        for workflow in ("preprocess", "tabular"):
            if workflow == "preprocess":
                runs, _, run_cli = self._bids_submission_fixture()

                def cli(name):
                    return run_cli("submit", name, "--execute")
            else:
                runs, _, _, run_cli = self._tabular_submit_fixture()

                def cli(name):
                    return run_cli(name, "--execute")

            for name in ("success", "job", "cluster", "host", "code", "lost", "failure", "duplicate", "empty"):
                def submit(plan):
                    reply = {
                        "command": plan["submit_command"], "returncode": 0, "ok": True,
                        "stdout": "517;site", "stderr": "", "job_id": "517", "cluster": "site",
                    }
                    if name == "host":
                        plan["submit_command"][1] = "different"
                    elif name == "lost":
                        return None
                    elif name == "code":
                        reply["returncode"] = 7
                    elif name == "job":
                        reply["job_id"] = "8877"
                    elif name == "cluster":
                        reply["cluster"] = "other"
                    elif name == "failure":
                        reply["stderr"] = "sbatch: error: Batch job submission failed: Invalid account"
                    elif name == "duplicate":
                        reply["stderr"] = "sbatch: 517;site"
                    elif name == "empty":
                        reply["stderr"] = "sbatch: error: Job script is empty!"
                    return reply

                with (
                    self.subTest(workflow=workflow, name=name),
                    mock.patch.object(core_cli, "execute_stage_plan", side_effect=_successful_stage),
                    mock.patch.object(core_cli, "execute_submit_plan", side_effect=submit) as dispatch,
                ):
                    code, output = cli(name)
                    dispatch.assert_called_once()
                    status = load_yaml(runs / name / "status.yaml")
                    if name == "success":
                        self.assertEqual((code, status["state"], status["job_id"], status["cluster"]), (0, "submitted", "517", "site"))
                    else:
                        self.assertEqual(code, 7 if name == "code" else 1)
                        self.assertEqual((status["state"], status["job_id"]), ("submit-uncertain", ""))
                        self.assertIn("scheduler", output)

    def test_tabular_submit_resolves_absolute_aliases_and_rechecks_target(self):
        _, table, spec, cli = self._tabular_submit_fixture()
        alias = table.with_name("alias.tsv")
        alias.symlink_to(table)
        directory = table.parent.with_name("linked")
        directory.symlink_to(table.parent, target_is_directory=True)
        doc = load_yaml(spec)
        for name, path in (("parent", directory / table.name), ("dotdot", table.parent / ".." / table.parent.name / table.name),
                           ("leaf", alias)):
            doc["analysis"]["input_table"] = str(path)
            write_yaml(spec, doc)
            with self.subTest(name=name):
                self.assertEqual(cli(name)[0], 0)

        def redirect(plan):
            replacement = table.with_name("copy.tsv")
            replacement.write_bytes(table.read_bytes())
            alias.unlink()
            alias.symlink_to(replacement)
            return _successful_stage(plan)

        with mock.patch.object(core_cli, "execute_stage_plan", side_effect=redirect) as stage:
            with self.assertRaises(SystemExit):
                cli("leaf", "--execute")
            stage.assert_called_once()

    def test_tabular_submit_replans_legacy_commands_and_separate_stage(self):
        runs, _, _, cli = self._tabular_submit_fixture()
        cli("old")
        path = runs / "old/run-manifest.yaml"
        manifest = load_yaml(path)
        manifest["hpc"].pop("commands_sha256")
        write_yaml(path, manifest)
        with self.assertRaisesRegex(SystemExit, "reviewed commands"):
            cli("old", "--execute")

        cli("inspected")
        before = _filesystem_snapshot(runs)
        with self.assertRaisesRegex(SystemExit, "rp run submit"):
            self._run_cli_for_workspace(
                ["hpc", "stage", "--run-id", "inspected"],
                workspace_root=runs.parents[1], artifact_root=runs.parent, extra_env=SLURM_ROOTS,
            )
        self.assertEqual(_filesystem_snapshot(runs), before)
        with (
            mock.patch.object(core_cli, "execute_stage_plan", side_effect=_successful_stage),
            mock.patch.object(core_cli, "execute_submit_plan", side_effect=_successful_submit),
        ):
            self.assertEqual(cli("inspected", "--execute")[0], 0)

    def test_separate_stage_checks_managed_plans_before_writing(self):
        runs, table, _, _ = self._tabular_submit_fixture()
        root = runs.parents[1]
        options = dict(workspace_root=root, artifact_root=runs.parent, extra_env=SLURM_ROOTS)
        config = self._write_ssh_profile_config(root)
        profile = ["--profile", "interactive-login", "--config", str(config)]
        for case in ("table", "batch", "script", "identity", "profile", "claim", "extra", "duplicate", "alias"):
            with self.subTest(case=case):
                run = runs / case
                args = ["--run-id", case]
                self._run_cli_for_workspace(["run", "slurm", "train", "model", *args, *profile], **options)
                manifest = load_yaml(run / "run-manifest.yaml")
                if case in ("table", "batch", "script"):
                    path = {"table": table, "batch": root / manifest["batch"]["path"], "script": run / "execute.sh"}[case]
                    path.write_bytes(path.read_bytes() + b"\n")
                elif case == "identity":
                    del manifest["plan_identity"]
                    write_yaml(run / "run-manifest.yaml", manifest)
                elif case == "profile":
                    config.write_text(config.read_text().replace("cluster.example", "other.example"))
                elif case == "claim":
                    run.with_name(f".{case}.claim").mkdir()
                elif case == "extra":
                    (run / "extra").touch()
                elif case == "duplicate":
                    args.extend(["--run-id", case])
                elif case == "alias":
                    args = ["--run-i", case]
                before = _filesystem_snapshot(run)
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    self._run_cli_for_workspace(["hpc", "stage", *args, "--execute"], **options)
                self.assertEqual(before, _filesystem_snapshot(run))
                if case in ("table", "batch"):
                    path.write_bytes(path.read_bytes()[:-1])

    def test_separate_stage_handoff_for_training_evaluation_and_analysis(self):
        from research_platform.hpc.cli import main as hpc_cli

        runs, _, _, _ = self._tabular_submit_fixture()
        workspace = runs.parents[1]
        options = dict(workspace_root=workspace, artifact_root=runs.parent, extra_env=SLURM_ROOTS)
        profile = ["--profile", "interactive-login", "--config", str(self._write_ssh_profile_config(workspace))]
        for name, route in (
            ("fit", ["train", "model"]), ("score", ["evaluate", "model", "--input-run", "fit"]),
            ("stats", ["analysis", "tabular", "--analysis", "summary"]), ("prep", ["preprocess", "tabular"]),
        ):
            self._run_cli_for_workspace(["run", "slurm", *route, "--run-id", name, *profile], **options)

        for name in ("fit", "score", "stats", "prep"):
            run = runs / name
            stage = ["hpc", "stage", "--run-id", name]
            standalone = ["--run-root", str(run), "--execute"]
            with self.subTest(name=name), redirect_stdout(io.StringIO()):
                self.assertNotEqual(hpc_cli(["stage", "--workspace-root", str(workspace), *standalone]), 0)
                self.assertFalse((run / "hpc").exists())
                self.assertEqual(self._run_cli_for_workspace(stage, **options)[0], 0)
                with mock.patch.object(core_cli, "execute_stage_plan", side_effect=_successful_stage) as transfer:
                    self.assertEqual(self._run_cli_for_workspace([*stage, *profile, "--execute"], **options)[0], 0)
                    transfer.assert_called_once()
                with mock.patch("research_platform.hpc.cli.execute_submit_plan", side_effect=_successful_submit) as dispatch:
                    self.assertEqual(hpc_cli(["submit", *standalone]), 0)
                    dispatch.assert_called_once()
                    self.assertEqual(dispatch.call_args.args[0]["submit_command"], transfer.call_args.args[0]["submit_command"])

    def test_bids_submission_checks_the_template_and_legacy_script_before_handoff(self):
        runs, _, cli = self._bids_submission_fixture()
        workspace = runs.parents[1]
        template = workspace / "ops/slurm/job_templates/sbatch.job.sh"
        original = template.read_bytes()
        template.write_text("{{ command }}\n{{ command }}\n")
        with self.assertRaisesRegex(SystemExit, "template"):
            cli("slurm", "duplicate")
        template.write_bytes(original)
        for mode in ("stage", "submit"):
            with self.subTest(mode=mode):
                # A previous renderer could review a template with no active workflow.
                legacy = "#!/bin/sh\n#SBATCH --time=02:00:00\ntrue\n"
                with mock.patch.object(_run_planning, "render_slurm_script", return_value=legacy) as renderer:
                    cli("slurm", mode)
                renderer.assert_called_once()
                self.assertEqual((runs / mode / "submit.sbatch").read_text(encoding="utf-8"), legacy)
                with self.assertRaisesRegex(SystemExit, "template"):
                    if mode == "stage":
                        self._run_cli_for_workspace(
                            ["hpc", "stage", "--run-id", mode, "--execute"],
                            workspace_root=workspace, artifact_root=runs.parent, extra_env=SLURM_ROOTS,
                        )
                    else:
                        cli("submit", mode, "--execute")
                self.assertFalse((runs / mode / "hpc").exists())

    def test_separate_stage_preprocessing_preserves_the_reviewed_batch(self):
        from research_platform.hpc.cli import main as hpc_cli

        runs, source, cli = self._bids_submission_fixture()
        options = dict(workspace_root=runs.parents[1], artifact_root=runs.parent, extra_env=SLURM_ROOTS)
        for name, filters in (("all", []), ("selected", ["--subject-id", "001"])):
            run = runs / name
            cli("slurm", name, *filters)
            stage = ["hpc", "stage", "--run-id", name]
            local = run / "inputs/discovered_batch-filtered.tsv" if filters else source
            original = local.read_bytes()
            self.assertEqual(self._run_cli_for_workspace(stage, **options)[0], 0)
            local.write_bytes(original.replace(b"001", b"005"))
            with self.assertRaises(SystemExit):
                self._run_cli_for_workspace([*stage, "--execute"], **options)
            local.write_bytes(original)
            with mock.patch.object(core_cli, "execute_stage_plan", side_effect=_successful_stage) as transfer:
                self.assertEqual(self._run_cli_for_workspace([*stage, "--execute"], **options)[0], 0)
                push = transfer.call_args.args[0]["push_command"]
                self.assertEqual(any("/./inputs/" in item for item in push), bool(filters))
            with mock.patch("research_platform.hpc.cli.execute_submit_plan", side_effect=_successful_submit), redirect_stdout(io.StringIO()):
                self.assertEqual(hpc_cli(["submit", "--run-root", str(run), "--execute"]), 0)

    def test_separate_stage_never_recurses_into_a_replaced_feature_table(self):
        from research_platform.hpc.remote import execute_stage_plan

        runs, table, _, _ = self._tabular_submit_fixture()
        options = dict(workspace_root=runs.parents[1], artifact_root=runs.parent, extra_env=SLURM_ROOTS)
        self._run_cli_for_workspace(["run", "slurm", "train", "model", "--run-id", "fit"], **options)

        def switch_table(argv, **kwargs):
            if argv[0] == "ssh":
                table.unlink()
                table.mkdir()
                (table / "unreviewed").touch()
            return subprocess.CompletedProcess(argv, 0)

        with (
            mock.patch.object(core_cli, "execute_stage_plan", side_effect=execute_stage_plan),
            mock.patch("subprocess.run", side_effect=switch_table) as child,
        ):
            code, output = self._run_cli_for_workspace(["hpc", "stage", "--run-id", "fit", "--execute"], **options)
        self.assertFalse(any(str(table) in call.args[0] for call in child.call_args_list))
        self.assertNotEqual(code, 0)
        self.assertIn(str(table), json.loads(output)["execution"]["error"])
        self.assertEqual(load_yaml(runs / "fit/status.yaml")["state"], "stage-failed")

    def test_separate_stage_keeps_alternate_profile_inspection_read_only(self):
        runs, _, cli = self._bids_submission_fixture()
        workspace = runs.parents[1]
        config = self._write_ssh_profile_config(workspace)
        for target in ("example-hpc", ""):
            name = target or "offline"
            cli("slurm", name, "--subject-id", "001", roots=SLURM_ROOTS | {"RP_HPC_HOST": target})
            args = ["hpc", "stage", "--run-id", name, "--profile", "robot-login", "--config", str(config)]
            options = dict(workspace_root=workspace, artifact_root=runs.parent, extra_env=SLURM_ROOTS)
            before = _filesystem_snapshot(runs)
            code, output = self._run_cli_for_workspace(args, **options)
            self.assertEqual(code, 0)
            self.assertIn("robot@cluster.example", output)
            self.assertIn("replan", output.lower())
            with self.assertRaises(SystemExit):
                self._run_cli_for_workspace([*args, "--execute"], **options)
            self.assertEqual(before, _filesystem_snapshot(runs))

    def test_managed_run_transfer_lists_only_reviewed_files_and_preserves_scope_filters(self):
        for bids in (False, True):
            if bids:
                runs, _, cli = self._bids_submission_fixture()
            else:
                runs, _, _, cli = self._tabular_submit_fixture()
            workspace = runs.parents[1]
            policy = workspace / "ops/sync/rsync/exclude.txt"
            policy.write_text("submit.sbatch\ninputs/\n")
            config = workspace / "test.yaml"
            write_yaml(config, {"profiles": {"site": {"host": "cluster.example", "user": "researcher", "port": 2222}}})
            for profile in (False, True):
                options = ("--profile", "site", "--config", str(config)) if profile else ()
                with self.subTest(bids=bids, profile=profile):
                    name = f"reviewed-{profile}"
                    args = ("submit", name, "--subject-id", "001") if bids else (name,)
                    _, output = cli(*args, *options)
                    report = json.loads(output)["stage"]
                    prepare, = report["prepare_commands"]
                    parent = "/remote/workspace/artifacts/runs"
                    marker = "/remote/workspace/.rp-workspace-in-use"
                    self.assertTrue(prepare[-1].startswith(
                        f"test ! -e {marker} && test ! -L {marker} && "
                        f"mkdir -p {parent} && mkdir {parent}/{name} && mkdir -p /remote/workspace && mkdir {marker} && "
                    ))
                    reviewed = {item["path"]: item["sha256"] for item in report["exclude_policies"]}
                    self.assertEqual(reviewed[str(policy)], hashlib.sha256(policy.read_bytes()).hexdigest())
                    bundle, *shared = report["push_commands"]
                    self.assertEqual(bundle["exclude_files"], [])
                    command = bundle["command"]
                    self.assertNotIn("--exclude-from", command)
                    self.assertIn("--relative", command)
                    self.assertGreater(command.index("--no-recursive"), command.index("-az"))
                    self.assertEqual("-e" in command, profile)
                    files = {"submit.sbatch", "run-manifest.yaml",
                             "inputs/discovered_batch-filtered.tsv" if bids else "execute.sh"}
                    self.assertEqual(set(command[command.index("--") + 1:-1]), {f"{report['stage_dir']}/./{f}" for f in files})
                    self.assertTrue(shared)
                    for push in shared:
                        filters = [push["command"][i + 1] for i, arg in enumerate(push["command"]) if arg == "--exclude-from"]
                        self.assertEqual(filters, [str(workspace / f) for f in push["exclude_files"]])
                    self.assertIn(str(policy), shared[0]["command"])

    def test_bids_submission_checks_each_entry_against_declared_filters(self):
        from research_platform.core import provision

        runs, _, cli = self._bids_submission_fixture()
        directory = runs.parents[1] / "ops/sync/rsync"
        (directory / "exclude.common.txt").write_text("private/\n")
        original = provision.exclude_file_paths
        for kind, missing in (("project-overlay", "exclude.txt"), ("common", "exclude.txt"),
                              ("common", "exclude.common.txt"), ("neuro-bids", "exclude.txt")):
            def transient(root, *names):
                files = original(root, *names)
                if f"ops/sync/rsync/exclude.{kind}.txt" in names:
                    return [path for path in files if Path(path).name != missing]
                return files

            with (
                self.subTest(kind=kind, missing=missing),
                mock.patch.object(provision, "exclude_file_paths", side_effect=transient),
                mock.patch.object(core_cli, "execute_stage_plan", side_effect=_successful_stage) as stage,
                mock.patch.object(core_cli, "execute_submit_plan", side_effect=_successful_submit) as submit,
            ):
                with self.assertRaisesRegex(SystemExit, "exclusion"):
                    cli("submit", f"{kind}-{missing}", "--execute")
                stage.assert_not_called()
                submit.assert_not_called()

    def test_tabular_submit_rechecks_actual_host_and_profile_filter_arguments(self):
        from research_platform.hpc import sync, transfers

        runs, _, _, cli = self._tabular_submit_fixture()
        config = runs.parents[1] / "site.yaml"
        write_yaml(config, {"profiles": {"site": {"host": "cluster.example", "user": "researcher"}}})
        for builder, flags in ((sync, ()), (transfers, ("--profile", "site", "--config", str(config)))):
            original = builder._normalize_exclude_files

            def omit_global(**kwargs):
                return [path for path in original(**kwargs) if Path(path).name != "exclude.txt"]

            with (
                self.subTest(builder=builder.__name__),
                mock.patch.object(builder, "_normalize_exclude_files", side_effect=omit_global),
                mock.patch.object(core_cli, "execute_stage_plan", side_effect=_successful_stage) as stage,
                mock.patch.object(core_cli, "execute_submit_plan", side_effect=_successful_submit) as submit,
            ):
                with self.assertRaisesRegex(SystemExit, "exclusion"):
                    cli(f"argv-{len(flags)}", *flags, "--execute")
                stage.assert_not_called()
                submit.assert_not_called()

    def test_bids_submission_checks_only_applicable_new_filters(self):
        runs, _, cli = self._bids_submission_fixture()
        policies = runs.parents[1] / "ops/sync/rsync"
        for name in ("exclude.project-overlay.txt", "exclude.workspace.txt", "exclude.tabular-ml.txt"):
            cli("submit", name)
            (policies / name).write_text("*.tsv\n")
            with (
                self.subTest(name=name),
                mock.patch.object(core_cli, "execute_stage_plan", side_effect=_successful_stage) as stage,
                mock.patch.object(core_cli, "execute_submit_plan", side_effect=_successful_submit),
            ):
                if name == "exclude.project-overlay.txt":
                    with self.assertRaises(SystemExit):
                        cli("submit", name, "--execute")
                    stage.assert_not_called()
                else:
                    self.assertEqual(cli("submit", name, "--execute")[0], 0)
                    stage.assert_called_once()
            (policies / name).unlink()

    def test_bids_submission_rechecks_policy_before_and_after_transfer(self):
        runs, _, cli = self._bids_submission_fixture()
        policy = runs.parents[1] / "ops/sync/rsync/exclude.txt"
        write_status = core_cli.write_status
        for timing in ("before", "during", "staged"):
            policy.write_text("old\n")
            cli("submit", timing)

            def change():
                policy.write_text("new\n")

            def transfer(plan):
                if timing == "during":
                    change()
                return _successful_stage(plan)

            def write(root, status):
                write_status(root, status)
                if timing == "staged" and status["state"] == "staged":
                    change()

            if timing == "before":
                change()
            with (
                self.subTest(timing=timing),
                mock.patch.object(core_cli, "execute_stage_plan", side_effect=transfer) as stage,
                mock.patch.object(core_cli, "write_status", side_effect=write),
                mock.patch.object(core_cli, "execute_submit_plan", side_effect=_successful_submit) as submit,
            ):
                with self.assertRaises(SystemExit):
                    cli("submit", timing, "--execute")
                self.assertEqual(stage.call_count, int(timing != "before"))
                submit.assert_not_called()

    def test_tabular_submit_stops_before_shared_push_when_policy_changes_at_prepare(self):
        from research_platform.hpc.remote import execute_stage_plan

        runs, _, _, cli = self._tabular_submit_fixture()
        policy = runs.parents[1] / "ops/sync/rsync/exclude.txt"

        def prepare(argv, **kwargs):
            if argv[0] == "ssh":
                policy.write_text("*.tsv\n")
            return subprocess.CompletedProcess(argv, 0)

        with (
            mock.patch.object(core_cli, "execute_stage_plan", wraps=execute_stage_plan),
            mock.patch("subprocess.run", side_effect=prepare) as child,
            mock.patch.object(core_cli, "execute_submit_plan", side_effect=_successful_submit) as submit,
        ):
            self.assertEqual(cli("changed", "--execute")[0], 1)
            self.assertTrue(child.called)
            self.assertFalse(any("--exclude-from" in call.args[0] for call in child.call_args_list))
            submit.assert_not_called()
            self.assertEqual(load_yaml(runs / "changed/status.yaml")["state"], "stage-failed")

    def test_tabular_submit_rejects_changed_or_unsafe_scope_filters(self):
        runs, _, _, cli = self._tabular_submit_fixture()
        policy = runs.parents[1] / "ops/sync/rsync/exclude.common.txt"
        other = policy.with_name("exclude.txt")
        for kind in ("missing", "changed", "symlink", "hardlink", "directory"):
            policy.write_bytes(b"")
            cli(kind)
            policy.unlink()
            if kind == "changed":
                policy.write_text("*.py\n")
            elif kind == "symlink":
                policy.symlink_to(other)
            elif kind == "hardlink":
                policy.hardlink_to(other)
            elif kind == "directory":
                policy.mkdir()
            with self.subTest(kind=kind):
                if kind in ("symlink", "hardlink", "directory"):
                    with self.assertRaises(SystemExit):
                        cli("fresh-" + kind)
                with self.assertRaises(SystemExit):
                    cli(kind, "--execute")
            if kind == "directory":
                policy.rmdir()
            else:
                policy.unlink(missing_ok=True)

    def test_tabular_submit_rejects_overlapping_remote_pushes_before_ssh(self):
        runs, _, _, cli = self._tabular_submit_fixture()
        for index, roots in enumerate((
            {"RP_REMOTE_ARTIFACTS_ROOT": "/remote/workspace/ops"},
            {"RP_REMOTE_WORKSPACE_ROOT": "/remote/workspace/artifacts/runs/demo1"},
            {"RP_REMOTE_WORKSPACE_ROOT": "/remote/workspace/artifacts/runs/demo2/nested"},
        )):
            name = f"demo{index}"
            settings = SLURM_ROOTS | roots
            with self.subTest(name=name), self.assertRaisesRegex(SystemExit, "overlap"):
                cli(name, "--execute", roots=settings)
            self.assertFalse((runs / f".{name}.claim").exists())

    def test_tabular_submit_reconciles_remote_stage_failure(self):
        runs, _, _, cli = self._tabular_submit_fixture()
        with mock.patch.object(core_cli, "execute_stage_plan", side_effect=OSError("no reply")):
            code, output = cli("lost", "--execute")
        self.assertEqual(code, 1)
        self.assertIn("/remote/workspace/artifacts/runs/lost", output)
        self.assertIn("inspect", output.lower())
        self.assertEqual(load_yaml(runs / "lost/status.yaml")["state"], "stage-failed")

    def test_bids_submission_standalone_stage_rejects_peer_log_directory(self):
        runs, _, cli = self._bids_submission_fixture()
        cli("slurm", "unit")
        path = runs / "unit/run-manifest.yaml"
        manifest = load_yaml(path)
        manifest["slurm"]["jobspec"]["log_err"] = "/remote/workspace/artifacts/runs/peer/logs/slurm-%j.err"
        write_yaml(path, manifest)
        with self.assertRaisesRegex(SystemExit, "log_err"):
            self._run_cli_for_workspace(
                ["hpc", "stage", "--run-id", "unit", "--execute"],
                workspace_root=runs.parents[1], artifact_root=runs.parent, extra_env=SLURM_ROOTS,
            )

    def test_bids_submission_standalone_stage_requires_disjoint_targets(self):
        runs, _, cli = self._bids_submission_fixture()
        roots = SLURM_ROOTS | {"RP_REMOTE_ARTIFACTS_ROOT": "/remote/workspace/ops"}
        cli("slurm", "collision", roots=roots)
        with self.assertRaisesRegex(SystemExit, "overlap"):
            self._run_cli_for_workspace(
                ["hpc", "stage", "--run-id", "collision", "--execute"],
                workspace_root=runs.parents[1], artifact_root=runs.parent, extra_env=roots,
            )

    def test_tabular_submit_checks_staging_before_and_after_status_write(self):
        runs, table, spec, cli = self._tabular_submit_fixture()
        original_table, original_spec = table.read_bytes(), spec.read_bytes()
        write_status = core_cli.write_status
        for reuse in (False, True):
            for timing in ("transfer", "staged"):
                for item in ("input", "same-bytes", "spec", "execute.sh", "hpc/stage/run-manifest.yaml", "hpc/stage/execute.sh",
                             "hpc/stage-plan.yaml", "status", "root", "extra", "claim"):
                    name = f"test-{reuse}-{timing}-{item.replace('/', '-')}"
                    root = runs / name
                    claim = runs / f".{name}.claim"
                    table.write_bytes(original_table)
                    spec.write_bytes(original_spec)
                    if reuse:
                        cli(name)

                    def edit():
                        if item == "input":
                            table.write_bytes(table.read_bytes() + b"\n")
                        elif item == "same-bytes":
                            temp = table.with_suffix(".new")
                            temp.write_bytes(original_table)
                            temp.replace(table)
                        elif item == "spec":
                            doc = load_yaml(spec)
                            doc["analysis"]["columns"].append("binary_target")
                            write_yaml(spec, doc)
                        elif item == "status":
                            status = load_yaml(root / "status.yaml")
                            write_yaml(root / "status.yaml", status | {"job_id": "55"})
                        elif item == "root":
                            previous = runs / f"{name}-original"
                            root.rename(previous)
                            shutil.copytree(previous, root)
                        elif item == "extra":
                            (root / "hpc/stage/extra").mkdir()
                        elif item == "claim":
                            claim.rename(runs / f"{name}-original-claim")
                            claim.mkdir()
                        else:
                            (root / item).write_bytes(b"changed")

                    def transfer(plan):
                        if timing == "transfer":
                            edit()
                        return _successful_stage(plan)

                    def write(directory, status):
                        write_status(directory, status)
                        if timing == "staged" and status["state"] == "staged":
                            edit()

                    with (
                        self.subTest(reuse=reuse, timing=timing, item=item),
                        mock.patch.object(core_cli, "write_status", side_effect=write),
                        mock.patch.object(core_cli, "execute_stage_plan", side_effect=transfer) as stage,
                        mock.patch.object(core_cli, "execute_submit_plan", side_effect=_successful_submit) as submit,
                    ):
                        with self.assertRaises(SystemExit):
                            cli(name, "--execute")
                        stage.assert_called_once()
                        submit.assert_not_called()
                        self.assertEqual(claim.exists(), item == "claim")
                        if item == "status":
                            self.assertEqual(load_yaml(root / "status.yaml")["job_id"], "55")

    def test_tabular_submit_rejects_bad_transfer_and_releases_claim(self):
        runs, _, _, cli = self._tabular_submit_fixture()
        faults = ("missing", "reordered", "invalid", "oserror", False, 7, 256, -1,
                  "error", "skipped", "step-error", "step-skipped", "scope", "label")
        for index, fault in enumerate(faults):
            name = f"failed-{index}"

            def transfer(plan):
                if fault == "oserror":
                    raise OSError("transfer failed")
                result = _successful_stage(plan)
                if fault == "missing":
                    result["commands"].pop()
                elif fault == "reordered":
                    result["commands"].reverse()
                elif fault == "invalid":
                    result["commands"][0]["returncode"] = False
                elif fault in ("scope", "label"):
                    result["commands"][1][fault] = "unreviewed"
                elif fault in ("error", "step-error"):
                    target = result if fault == "error" else result["commands"][0]
                    target["error"] = "transfer failed"
                elif fault in ("skipped", "step-skipped"):
                    target = result if fault == "skipped" else result["commands"][-1]
                    target["executed"] = False
                else:
                    result["returncode"] = fault
                return result

            with (
                self.subTest(fault=fault),
                mock.patch.object(core_cli, "execute_stage_plan", side_effect=transfer),
                mock.patch.object(core_cli, "execute_submit_plan", side_effect=_successful_submit) as submit,
            ):
                self.assertEqual(cli(name, "--execute")[0], 7 if fault == 7 else 1)
                submit.assert_not_called()
                self.assertFalse((runs / f".{name}.claim").exists())
                self.assertEqual(load_yaml(runs / name / "status.yaml")["state"], "stage-failed")

    def test_tabular_submit_incomplete_stage_child_response_prevents_retry(self):
        from research_platform.hpc.remote import execute_stage_plan

        runs, _, _, cli = self._tabular_submit_fixture()
        replies = (None, object(), mock.Mock(returncode=b"0"), mock.Mock(returncode="0"),
                   subprocess.CompletedProcess(["other"], 0))
        for step in (0, 1):
            for index, reply in enumerate(replies):
                name = f"child-{step}-{index}"
                def respond(argv, **kwargs):
                    if child.call_count == step + 1:
                        return reply
                    return subprocess.CompletedProcess(argv, 0)

                with (
                    self.subTest(step=step, index=index),
                    mock.patch.object(core_cli, "execute_stage_plan", wraps=execute_stage_plan) as stage,
                    mock.patch("subprocess.run", side_effect=respond) as child,
                ):
                    self.assertEqual(cli(name, "--execute")[0], 1)
                    self.assertEqual(load_yaml(runs / name / "status.yaml")["state"], "stage-failed")
                    self.assertFalse((runs / f".{name}.claim").exists())
                    with self.assertRaises(SystemExit):
                        cli(name, "--execute")
                    stage.assert_called_once()
                    self.assertEqual(child.call_count, step + 1)

    def test_tabular_submit_status_and_remote_roots_before_transfer(self):
        runs, _, _, cli = self._tabular_submit_fixture()
        for key in SLURM_ROOTS:
            for index, value in enumerate(("/", "relative/path", "/remote/../bad", "/path with spaces")):
                name = f"root-{key}-{index}"
                with self.subTest(key=key, value=value), self.assertRaisesRegex(SystemExit, "absolute POSIX"):
                    cli(name, "--execute", roots=SLURM_ROOTS | {key: value})
        for name, patch in (("job", {"job_id": "0"}), ("time", {"last_updated": ""}),
                            ("extra", {"submission": {"job_id": "55"}}), ("alias", {})):
            cli(name)
            status = runs / name / "status.yaml"
            write_yaml(status, load_yaml(status) | patch)
            other = runs / f"{name}.copy"
            if name == "alias":
                other.hardlink_to(status)
            original = status.read_bytes()
            with self.subTest(name=name), self.assertRaises(SystemExit):
                cli(name, "--execute")
            self.assertEqual(status.read_bytes(), original)

    def test_tabular_submit_uses_reviewed_table_and_commands(self):
        runs, table, spec, cli = self._tabular_submit_fixture()
        table.with_suffix(".alias").hardlink_to(table)
        digest = hashlib.sha256(table.read_bytes()).hexdigest()
        for reuse in (False, True):
            name = f"checked-{reuse}"
            run = runs / name
            claim = runs / f".{name}.claim"

            def stage(plan):
                self.assertTrue(claim.is_dir())
                command, = _analysis_cli_commands((run / "hpc/stage/execute.sh").read_text())
                self.assertEqual(command[command.index("--expected-table-sha256") + 1], digest)
                return _successful_stage(plan)

            if reuse:
                cli(name)
                (spec.parents[2] / "manifests/batches/default.tsv").unlink()
            read = core_cli.remote_run.ReviewedTable.read
            with (
                self.subTest(reuse=reuse),
                mock.patch.object(core_cli.remote_run.ReviewedTable, "read", wraps=read) as hashed,
                mock.patch.object(core_cli, "execute_stage_plan", side_effect=stage) as staged,
                mock.patch.object(core_cli, "execute_submit_plan", side_effect=_successful_submit) as submit,
            ):
                self.assertEqual(cli(name, "--execute")[0], 0)
                hashed.assert_called_once_with(table)
                staged.assert_called_once()
                submit.assert_called_once_with({"run_id": name, "submit_command": staged.call_args.args[0]["submit_command"]})
                self.assertFalse(claim.exists())

    def test_tabular_submit_rejects_table_replacement_before_reviewed_hash(self):
        from research_platform.analysis import statistics

        runs, table, _, cli = self._tabular_submit_fixture()
        original = table.read_bytes()
        read = core_cli.remote_run.ReviewedTable.read
        for name, content in (("same-bytes", original), ("different-bytes", original.replace(b"\t1\t0\n", b"\t8\t0\n"))):
            table.write_bytes(original)
            before = _filesystem_snapshot(runs.parent)
            inode = table.stat().st_ino
            reviewed = []

            def replace_and_read(path):
                planned.assert_called_once()
                self.assertEqual(planned.call_args.args[0], original)
                self.assertEqual(path, table)
                replacement = table.with_suffix(".new")
                replacement.write_bytes(content)
                replacement.replace(table)
                self.assertNotEqual(table.stat().st_ino, inode)
                result = read(path)
                reviewed.append(result)
                return result

            with (
                self.subTest(name=name),
                mock.patch.object(statistics, "plan_statistics", wraps=statistics.plan_statistics) as planned,
                mock.patch.object(core_cli.remote_run.ReviewedTable, "read", side_effect=replace_and_read) as hashed,
                mock.patch.object(core_cli, "acquire_execution_claim", side_effect=AssertionError) as claim,
                mock.patch.object(core_cli, "execute_stage_plan", side_effect=AssertionError) as staged,
                mock.patch.object(core_cli, "execute_submit_plan", side_effect=AssertionError) as submit,
            ):
                with self.assertRaisesRegex(SystemExit, "The input table changed during submission review"):
                    cli(name, "--execute")
                hashed.assert_called_once_with(table)
                self.assertEqual(len(reviewed), 1)
                self.assertEqual(reviewed[0].digest, hashlib.sha256(content).hexdigest())
                claim.assert_not_called()
                staged.assert_not_called()
                submit.assert_not_called()
                self.assertEqual(_filesystem_snapshot(runs.parent), before)

    def test_tabular_submit_rejects_table_replacement_after_successful_stage(self):
        from research_platform.hpc.remote import execute_stage_plan, transfer_succeeded

        runs, table, _, cli = self._tabular_submit_fixture()
        original = table.read_bytes()
        for name, content in (("same-bytes", original), ("different-bytes", original.replace(b"\t1\t0\n", b"\t8\t0\n"))):
            table.write_bytes(original)
            run = runs / name
            inode = table.stat().st_ino

            def transfer(plan):
                result = execute_stage_plan(plan)
                self.assertTrue(transfer_succeeded(plan, result))
                replacement = table.with_suffix(".new")
                replacement.write_bytes(content)
                replacement.replace(table)
                self.assertNotEqual(table.stat().st_ino, inode)
                return result

            with (
                self.subTest(name=name),
                mock.patch("subprocess.run", side_effect=lambda argv, **_: subprocess.CompletedProcess(argv, 0)) as child,
                mock.patch.object(core_cli, "execute_stage_plan", side_effect=transfer) as stage,
                mock.patch.object(core_cli, "execute_submit_plan", side_effect=AssertionError) as submit,
            ):
                with self.assertRaisesRegex(SystemExit, "Reviewed input table changed.*Choose a new run id"):
                    cli(name, "--execute")
                stage.assert_called_once()
                plan = stage.call_args.args[0]
                self.assertEqual(
                    [call.args[0] for call in child.call_args_list],
                    [*plan["prepare_commands"], *(entry["command"] for entry in plan["push_commands"])],
                )
                submit.assert_not_called()
                status = load_yaml(run / "status.yaml")
                self.assertEqual((status["state"], status["job_id"]), ("planned", ""))
                self.assertTrue((run / "hpc/stage-plan.yaml").is_file())
                self.assertFalse((runs / f".{name}.claim").exists())
                self.assertFalse((runs / f".{name}.job").exists())

    def test_tabular_submit_rejects_unreviewed_stage_or_job(self):
        runs, _, _, cli = self._tabular_submit_fixture()
        for name in ("dry", "stage-link", "changed-host"):
            cli(name, *(["--dry-run"] if name == "dry" else []))
            if name == "stage-link":
                (runs / "alias").hardlink_to(runs / name / "hpc/stage/execute.sh")
            roots = SLURM_ROOTS | {"RP_HPC_HOST": "other.example"} if name == "changed-host" else SLURM_ROOTS
            with self.subTest(name=name), self.assertRaises(SystemExit):
                cli(name, "--execute", roots=roots)

    def test_tabular_submit_rejects_split_connection_during_render(self):
        _, _, _, cli = self._tabular_submit_fixture()
        build = core_cli.build_submit_plan

        def change_host(**kwargs):
            plan = build(**kwargs)
            plan["submit_command"][1] = "unreviewed.example"
            return plan

        with mock.patch.object(core_cli, "build_submit_plan", side_effect=change_host):
            with self.assertRaisesRegex(SystemExit, "connection or reviewed commands changed"):
                cli("split", "--execute")

    def test_tabular_submit_checks_current_profile_and_claim(self):
        runs, _, _, cli = self._tabular_submit_fixture()
        profile = {"host": "cluster.example", "user": "researcher", "port": 2222}
        config = runs.parents[1] / "synthetic.yaml"
        options = ("--profile", "site", "--config", str(config))
        for timing in ("before", "during", "unchanged"):
            write_yaml(config, {"profiles": {"site": profile}})
            cli(timing, *options)

            def change_port(plan=None):
                if timing != "unchanged":
                    write_yaml(config, {"profiles": {"site": profile | {"port": 2223}}})
                if plan:
                    return _successful_stage(plan)

            if timing == "before":
                change_port()
            with (
                self.subTest(timing=timing),
                mock.patch.object(core_cli, "execute_stage_plan", side_effect=change_port) as stage,
                mock.patch.object(core_cli, "execute_submit_plan", side_effect=_successful_submit) as submit,
            ):
                if timing == "unchanged":
                    self.assertEqual(cli(timing, *options, "--execute")[0], 0)
                    submit.assert_called_once()
                else:
                    with self.assertRaises(SystemExit):
                        cli(timing, *options, "--execute")
                    submit.assert_not_called()
                self.assertEqual(stage.call_count, int(timing != "before"))
                self.assertFalse((runs / f".{timing}.claim").exists())

    def test_run_submit_tabular_analysis_defaults_to_plan_without_remote_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_tabular_slurm_workspace(workspace_root)
            analysis_dir = project_root / "config" / "analysis"
            analysis_dir.mkdir(parents=True, exist_ok=True)
            write_yaml(
                analysis_dir / "feature_correlation.yaml",
                {
                    "analysis": {
                        "kind": "correlation",
                        "input_table": "datasets/ds-tabular/derivatives/features/test-tabular/toy_features.tsv",
                        "method": "pearson",
                        "x": "feature_a",
                        "y": "binary_target",
                    }
                },
            )
            cases = (
                ("unit-submit-tabular-default", [], False),
                ("unit-submit-tabular-dry", ["--dry-run"], True),
            )
            for run_id, mode_args, expected_dry_run in cases:
                with self.subTest(run_id=run_id):
                    with mock.patch("research_platform.core.cli.execute_stage_plan") as stage_mock:
                        with mock.patch("research_platform.core.cli.execute_submit_plan") as submit_mock:
                            with mock.patch(
                                "research_platform.core.cli.subprocess.run",
                                side_effect=AssertionError("submission planning must not invoke a subprocess"),
                            ):
                                exit_code, output = self._run_cli_for_workspace(
                                    [
                                        "run",
                                        "submit",
                                        "analysis",
                                        "tabular",
                                        "--project",
                                        "test-tabular",
                                        "--analysis",
                                        "feature_correlation",
                                        "--run-id",
                                        run_id,
                                        *mode_args,
                                    ],
                                    workspace_root=workspace_root,
                                    artifact_root=artifact_root,
                                )
                    payload = json.loads(output)

                    self.assertEqual(exit_code, 0)
                    stage_mock.assert_not_called()
                    submit_mock.assert_not_called()
                    self.assertEqual(payload["mode"], "plan")
                    self.assertEqual(payload["dry_run"], expected_dry_run)
                    self.assertTrue(payload["stage"]["push_commands"])
                    self.assertTrue(payload["submission"]["submit_command"])

    def test_run_submit_analysis_variants_execute_each_remote_boundary_once(self) -> None:
        def submit_result(plan):
            return _successful_submit(plan, "24680")

        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            with mock.patch("research_platform.core.cli.execute_stage_plan", side_effect=_successful_stage) as stage_mock:
                with mock.patch("research_platform.core.cli.execute_submit_plan", side_effect=submit_result) as submit_mock:
                    exit_code, _ = self._run_cli(
                        ["run", "submit", "analysis", "bids", "--run-id", "unit-submit-analysis-execute", "--execute"],
                        artifact_root,
                        extra_env=SLURM_ROOTS,
                    )

            self.assertEqual(exit_code, 0)
            stage_mock.assert_called_once()
            submit_mock.assert_called_once()

        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_tabular_slurm_workspace(workspace_root)
            analysis_dir = project_root / "config" / "analysis"
            analysis_dir.mkdir(parents=True, exist_ok=True)
            write_yaml(
                analysis_dir / "feature_correlation.yaml",
                {
                    "analysis": {
                        "kind": "correlation",
                        "input_table": "datasets/ds-tabular/derivatives/features/test-tabular/toy_features.tsv",
                        "method": "pearson",
                        "x": "feature_a",
                        "y": "binary_target",
                    }
                },
            )
            with mock.patch("research_platform.core.cli.execute_stage_plan", side_effect=_successful_stage) as stage_mock:
                with mock.patch("research_platform.core.cli.execute_submit_plan", side_effect=submit_result) as submit_mock:
                    exit_code, _ = self._run_cli_for_workspace(
                        [
                            "run",
                            "submit",
                            "analysis",
                            "tabular",
                            "--project",
                            "test-tabular",
                            "--analysis",
                            "feature_correlation",
                            "--run-id",
                            "unit-submit-tabular-execute",
                            "--execute",
                        ],
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                        extra_env=SLURM_ROOTS,
                    )

            self.assertEqual(exit_code, 0)
            stage_mock.assert_called_once()
            submit_mock.assert_called_once()

    def test_run_submit_dry_run_and_execute_are_mutually_exclusive(self) -> None:
        cases = (
            ["run", "submit", "preprocess", "bids", "--dry-run", "--execute"],
            ["run", "local", "preprocess", "bids", "--dry-run", "--execute"],
        )
        for argv in cases:
            with self.subTest(argv=argv):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
                    with self.assertRaises(SystemExit) as exc_info:
                        main(argv)

                self.assertEqual(exc_info.exception.code, 2)
                self.assertIn("not allowed with argument --dry-run", stderr.getvalue())

    def test_run_slurm_preprocess_bids_rejects_policy_slurm_memory_mismatch_before_render(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_bids_discovery_workspace(workspace_root)
            (project_root / "manifests" / "batches" / "discovered_batch.tsv").write_text(
                "subject_id\tsession_id\ttask_id\trun_id\nsub-001\tses-01\ttask-rest\trun-01\n",
                encoding="utf-8",
            )
            compute_path = project_root / "config" / "compute.yaml"
            compute_config = load_yaml(compute_path, resolve_env=False)
            compute_config["compute"]["policy"] = {
                "default_preset": "neuro-bids",
                "presets": {
                    "neuro-bids": {
                        "cpus": 4,
                        "ram_gb": 16,
                        "threads": 1,
                        "n_jobs": 1,
                    }
                },
                "workloads": {
                    "bids_preprocess": {"preset": "neuro-bids"},
                },
            }
            compute_config["compute"]["slurm"]["mem"] = "32G"
            write_yaml(compute_path, compute_config)

            error = self._run_cli_system_exit_for_workspace(
                ["run", "slurm", "preprocess", "bids", "--run-id", "unit-slurm-mem-mismatch"],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            run_root = artifact_root / "runs" / "unit-slurm-mem-mismatch"

        self.assertIn("compute.slurm.mem", error)
        self.assertIn("compute.policy.presets.neuro-bids.ram_gb", error)
        self.assertIn("32G", error)
        self.assertIn("ram_gb=16", error)
        self.assertFalse((run_root / "submit.sbatch").exists())
        self.assertFalse((run_root / "run-manifest.yaml").exists())

    def test_run_submit_preprocess_bids_rejects_policy_slurm_memory_mismatch_before_stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_bids_discovery_workspace(workspace_root)
            (project_root / "manifests" / "batches" / "discovered_batch.tsv").write_text(
                "subject_id\tsession_id\ttask_id\trun_id\nsub-001\tses-01\ttask-rest\trun-01\n",
                encoding="utf-8",
            )
            compute_path = project_root / "config" / "compute.yaml"
            compute_config = load_yaml(compute_path, resolve_env=False)
            compute_config["compute"]["policy"] = {
                "default_preset": "neuro-bids",
                "presets": {
                    "neuro-bids": {
                        "cpus": 4,
                        "ram_gb": 16,
                        "threads": 1,
                        "n_jobs": 1,
                    }
                },
                "workloads": {
                    "bids_preprocess": {"preset": "neuro-bids"},
                },
            }
            compute_config["compute"]["slurm"]["mem"] = "32G"
            write_yaml(compute_path, compute_config)

            with mock.patch("research_platform.core.cli.execute_stage_plan") as stage_mock:
                with mock.patch("research_platform.core.cli.execute_submit_plan") as submit_mock:
                    error = self._run_cli_system_exit_for_workspace(
                        ["run", "submit", "preprocess", "bids", "--run-id", "unit-submit-mem-mismatch", "--execute"],
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                    )
            run_root = artifact_root / "runs" / "unit-submit-mem-mismatch"

        self.assertIn("compute.slurm.mem", error)
        self.assertIn("compute.policy.presets.neuro-bids.ram_gb", error)
        self.assertEqual(stage_mock.call_count, 0)
        self.assertEqual(submit_mock.call_count, 0)
        self.assertFalse((run_root / "submit.sbatch").exists())
        self.assertFalse((run_root / "run-manifest.yaml").exists())

    def test_run_submit_preprocess_bids_discover_bootstraps_batch_and_reports_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_bids_discovery_workspace(workspace_root)
            with mock.patch(
                "research_platform.core.cli.execute_stage_plan",
                side_effect=_successful_stage,
            ) as stage_mock:
                with mock.patch(
                    "research_platform.core.cli.execute_submit_plan",
                    side_effect=lambda plan: _successful_submit(plan, "98765"),
                ) as submit_mock:
                    exit_code, output = self._run_cli_for_workspace(
                        [
                            "run",
                            "submit",
                            "preprocess",
                            "bids",
                            "--discover",
                            "--run-id",
                            "unit-submit-discover",
                            "--execute",
                        ],
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                        extra_env=SLURM_ROOTS,
                    )
            batch_text = (project_root / "manifests" / "batches" / "discovered_batch.tsv").read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(stage_mock.call_count, 1)
        self.assertEqual(submit_mock.call_count, 1)
        self.assertEqual(
            batch_text,
            "subject_id\tsession_id\ttask_id\trun_id\nsub-001\tses-01\ttask-rest\trun-01\n",
        )
        self.assertIn("Batch: project/test-bids/manifests/batches/discovered_batch.tsv", output)
        self.assertIn("Discovered rows: 1", output)
        self.assertIn("Run id: unit-submit-discover", output)
        self.assertIn("Submit job id: 98765", output)

    def test_run_submit_preprocess_bids_discover_plan_reports_external_batch_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_bids_discovery_workspace(workspace_root)
            batch_path = project_root / "manifests" / "batches" / "discovered_batch.tsv"
            with mock.patch("research_platform.core.cli.execute_stage_plan") as stage_mock:
                with mock.patch("research_platform.core.cli.execute_submit_plan") as submit_mock:
                    exit_code, output = self._run_cli_for_workspace(
                        [
                            "run",
                            "submit",
                            "preprocess",
                            "bids",
                            "--discover",
                            "--run-id",
                            "unit-submit-discover-plan",
                        ],
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                    )
            payload = json.loads(output)

        self.assertEqual(exit_code, 0)
        stage_mock.assert_not_called()
        submit_mock.assert_not_called()
        self.assertIn(str(batch_path.resolve()), payload["local_files"])

    def test_run_submit_preprocess_bids_stages_submit_script_with_shebang_at_byte_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_bids_discovery_workspace(workspace_root)
            (project_root / "manifests" / "batches" / "discovered_batch.tsv").write_text(
                "subject_id\tsession_id\ttask_id\trun_id\nsub-001\tses-01\ttask-rest\trun-01\n",
                encoding="utf-8",
            )
            (workspace_root / "ops" / "slurm" / "job_templates" / "sbatch.job.sh").write_text(
                (
                    "\ufeff\r\n#!/usr/bin/env bash\r\n"
                    "#SBATCH --job-name={{ job_name }}\r\n"
                    "#SBATCH --cpus-per-task={{ cpus }}\r\n"
                    "#SBATCH --mem={{ mem }}\r\n"
                    "#SBATCH --time={{ time }}\r\n"
                    "#SBATCH --output={{ log_out }}\r\n"
                    "#SBATCH --error={{ log_err }}\r\n"
                    "\r\n"
                    "{{ command }}\r\n"
                ),
                encoding="utf-8",
            )
            with mock.patch(
                "research_platform.core.cli.execute_stage_plan",
                side_effect=_successful_stage,
            ):
                with mock.patch(
                    "research_platform.core.cli.execute_submit_plan",
                    side_effect=lambda plan: _successful_submit(plan, "24680"),
                ):
                    exit_code, _ = self._run_cli_for_workspace(
                        ["run", "submit", "preprocess", "bids", "--run-id", "unit-submit-shebang", "--execute"],
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                        extra_env=SLURM_ROOTS,
                    )

            local_submit_script = artifact_root / "runs" / "unit-submit-shebang" / "submit.sbatch"
            staged_submit_script = artifact_root / "runs" / "unit-submit-shebang" / "hpc" / "stage" / "submit.sbatch"
            local_script_bytes = local_submit_script.read_bytes()
            local_script_text = local_submit_script.read_text(encoding="utf-8")
            staged_script_bytes = staged_submit_script.read_bytes()
            staged_script_text = staged_submit_script.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertTrue(local_script_bytes.startswith(b"#!"))
        self.assertEqual(local_script_text.splitlines()[0], "#!/usr/bin/env bash")
        self.assertNotEqual(local_script_text[:1], "\n")
        self.assertNotIn("\r", local_script_text)
        self.assertTrue(staged_script_bytes.startswith(b"#!"))
        self.assertEqual(staged_script_text.splitlines()[0], "#!/usr/bin/env bash")
        self.assertNotEqual(staged_script_text[:1], "\n")
        self.assertNotIn("\r", staged_script_text)

    def test_run_submit_preprocess_bids_writes_shared_slurm_setup_and_guard_before_snakemake(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_bids_discovery_workspace(workspace_root)
            (project_root / "manifests" / "batches" / "discovered_batch.tsv").write_text(
                "subject_id\tsession_id\ttask_id\trun_id\nsub-001\tses-01\ttask-rest\trun-01\n",
                encoding="utf-8",
            )
            bootstrap_script = workspace_root / "ops" / "envs" / "dev" / "bootstrap.sh"
            bootstrap_script.parent.mkdir(parents=True, exist_ok=True)
            bootstrap_script.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            compute_path = project_root / "config" / "compute.yaml"
            compute_config = load_yaml(compute_path, resolve_env=False)
            compute_config["compute"]["slurm"]["modules"] = ["StdEnv/2023", "python/3.11"]
            compute_config["compute"]["slurm"]["pre_activate_commands"] = [
                "module load arrow/23.0.1",
                "export RP_CLUSTER=1",
            ]
            compute_config["compute"]["slurm"]["environment"] = {
                "APPTAINER_CACHEDIR": "$SCRATCH/apptainer-cache",
                "APPTAINER_TMPDIR": "$SCRATCH/apptainer-tmp",
            }
            compute_config["compute"]["slurm"]["prepare_directories"] = [
                "$APPTAINER_CACHEDIR",
                "$APPTAINER_TMPDIR",
            ]
            write_yaml(compute_path, compute_config)
            with mock.patch(
                "research_platform.core.cli.execute_stage_plan",
                side_effect=_successful_stage,
            ):
                with mock.patch(
                    "research_platform.core.cli.execute_submit_plan",
                    side_effect=lambda plan: _successful_submit(plan, "24680"),
                ):
                    exit_code, _ = self._run_cli_for_workspace(
                        ["run", "submit", "preprocess", "bids", "--run-id", "unit-submit-setup", "--execute"],
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                        extra_env=SLURM_ROOTS,
                    )

            submit_script = artifact_root / "runs" / "unit-submit-setup" / "submit.sbatch"
            script_text = submit_script.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertIn("cd /remote/workspace", script_text)
        self.assertIn("module load StdEnv/2023 python/3.11", script_text)
        self.assertIn("module load arrow/23.0.1", script_text)
        self.assertIn('export APPTAINER_CACHEDIR="$SCRATCH/apptainer-cache"', script_text)
        self.assertIn('export APPTAINER_TMPDIR="$SCRATCH/apptainer-tmp"', script_text)
        self.assertIn("export RP_CLUSTER=1", script_text)
        self.assertIn('mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"', script_text)
        self.assertIn("bash ops/envs/dev/bootstrap.sh", script_text)
        self.assertIn("source .venv/bin/activate", script_text)
        self.assertIn("command -v snakemake >/dev/null 2>&1", script_text)
        self.assertIn("snakemake", script_text)
        self.assertIn(
            "--cores 4 --set-threads fmripost_aroma_unit=4 --set-resources fmripost_aroma_unit:mem_mb=16384 fmripost_aroma_unit:cpus_per_task=4 fmripost_aroma_unit:runtime=2h -- fmripost_aroma",
            script_text,
        )
        self.assertNotIn("--set-threads fmripost_aroma=4", script_text)
        self.assertNotIn("fmripost_aroma:mem_mb=16384", script_text)
        self.assertLess(script_text.index("cd /remote/workspace"), script_text.index("module load StdEnv/2023 python/3.11"))
        self.assertLess(
            script_text.index("module load StdEnv/2023 python/3.11"),
            script_text.index("module load arrow/23.0.1"),
        )
        self.assertLess(script_text.index('export APPTAINER_CACHEDIR="$SCRATCH/apptainer-cache"'), script_text.index("module load arrow/23.0.1"))
        self.assertLess(script_text.index("module load arrow/23.0.1"), script_text.index("bash ops/envs/dev/bootstrap.sh"))
        self.assertLess(script_text.index("export RP_CLUSTER=1"), script_text.index("bash ops/envs/dev/bootstrap.sh"))
        self.assertLess(script_text.index("export RP_CLUSTER=1"), script_text.index('mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"'))
        self.assertLess(script_text.index('mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"'), script_text.index("bash ops/envs/dev/bootstrap.sh"))
        self.assertLess(script_text.index("bash ops/envs/dev/bootstrap.sh"), script_text.index("source .venv/bin/activate"))
        self.assertLess(script_text.index("source .venv/bin/activate"), script_text.index("command -v snakemake"))
        self.assertLess(script_text.index("command -v snakemake"), script_text.index("snakemake"))
        self.assertLess(script_text.index("source .venv/bin/activate"), script_text.index("snakemake"))

    def test_bootstrap_requirements_include_snakemake_slurm_executor_plugin(self) -> None:
        requirements_path = WORKSPACE_ROOT / "ops" / "envs" / "dev" / "requirements-notebook.txt"
        requirement_lines = {
            line.strip()
            for line in requirements_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }

        self.assertIn("snakemake-executor-plugin-slurm", requirement_lines)

    def test_hpc_bootstrap_requirements_include_snakemake_slurm_executor_plugin(self) -> None:
        requirements_path = WORKSPACE_ROOT / "ops" / "envs" / "hpc" / "requirements-runtime.txt"
        requirement_lines = {
            line.strip()
            for line in requirements_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }

        self.assertIn("snakemake", requirement_lines)
        self.assertIn("snakemake-executor-plugin-slurm", requirement_lines)

    def test_compute_notebook_bootstrap_stamp_changes_when_bootstrap_dependency_inputs_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            (workspace_root / "ops" / "envs" / "dev").mkdir(parents=True, exist_ok=True)
            (workspace_root / "ops" / "envs" / "hpc").mkdir(parents=True, exist_ok=True)
            (workspace_root / "ops" / "scripts").mkdir(parents=True, exist_ok=True)
            (workspace_root / "packages").mkdir(parents=True, exist_ok=True)

            bootstrap_path = workspace_root / "ops" / "envs" / "dev" / "bootstrap.sh"
            requirements_path = workspace_root / "ops" / "envs" / "dev" / "requirements-notebook.txt"
            hpc_requirements_path = workspace_root / "ops" / "envs" / "hpc" / "requirements-runtime.txt"
            detect_profile_path = workspace_root / "ops" / "scripts" / "detect_execution_profile.sh"

            bootstrap_path.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            requirements_path.write_text("snakemake\n", encoding="utf-8")
            hpc_requirements_path.write_text("snakemake\n", encoding="utf-8")
            detect_profile_path.write_text("#!/usr/bin/env bash\necho local\n", encoding="utf-8")

            baseline_stamp = _compute_notebook_bootstrap_stamp(workspace_root)

            requirements_path.write_text("snakemake\nsnakemake-executor-plugin-slurm\n", encoding="utf-8")
            requirements_stamp = _compute_notebook_bootstrap_stamp(workspace_root)

            hpc_requirements_path.write_text("snakemake\nsnakemake-executor-plugin-slurm\n", encoding="utf-8")
            hpc_requirements_stamp = _compute_notebook_bootstrap_stamp(workspace_root)

            detect_profile_path.write_text("#!/usr/bin/env bash\necho cluster-a\n", encoding="utf-8")
            detect_profile_stamp = _compute_notebook_bootstrap_stamp(workspace_root)

        self.assertNotEqual(baseline_stamp, requirements_stamp)
        self.assertNotEqual(requirements_stamp, hpc_requirements_stamp)
        self.assertNotEqual(hpc_requirements_stamp, detect_profile_stamp)

    def test_snakemake_resource_args_leave_runtime_unset_when_no_slurm_time_is_available(self) -> None:
        resource_args = _snakemake_resource_args(
            rule_name="fmripost_aroma",
            resources={"cpus": 4, "ram_gb": 16},
            runtime=rule_runtime({}, mode="slurm"),
        )

        self.assertEqual(
            resource_args,
            [
                "--set-threads",
                "fmripost_aroma=4",
                "--set-resources",
                "fmripost_aroma:mem_mb=16384",
                "fmripost_aroma:cpus_per_task=4",
            ],
        )

    def test_snakemake_core_args_use_resolved_resource_cpus(self) -> None:
        self.assertEqual(_snakemake_core_args(resources={"cpus": 4}), ["--cores", "4"])

    def test_snakemake_core_args_use_threads_times_n_jobs_when_declared(self) -> None:
        self.assertEqual(
            _snakemake_core_args(resources={"cpus": 4, "threads": 4, "n_jobs": 10}),
            ["--cores", "40"],
        )

    def test_snakemake_resource_args_use_threads_for_rule_and_cpus_for_slurm_task(self) -> None:
        resource_args = _snakemake_resource_args(
            rule_name="deepprep_unit",
            resources={"cpus": 4, "threads": 2, "n_jobs": 10, "ram_gb": 32},
            runtime=rule_runtime({"slurm": {"time": "24:00:00"}}, mode="slurm"),
        )

        self.assertEqual(
            resource_args,
            [
                "--set-threads",
                "deepprep_unit=2",
                "--set-resources",
                "deepprep_unit:mem_mb=32768",
                "deepprep_unit:cpus_per_task=4",
                "deepprep_unit:runtime=24h",
            ],
        )

    def test_snakemake_resource_args_convert_slurm_walltime_to_snakemake_duration(self) -> None:
        resource_args = _snakemake_resource_args(
            rule_name="fmripost_aroma",
            resources={"cpus": 4, "ram_gb": 16},
            runtime=rule_runtime({"slurm": {"time": "08:00:00"}}, mode="slurm"),
        )

        self.assertEqual(
            resource_args,
            [
                "--set-threads",
                "fmripost_aroma=4",
                "--set-resources",
                "fmripost_aroma:mem_mb=16384",
                "fmripost_aroma:cpus_per_task=4",
                "fmripost_aroma:runtime=8h",
            ],
        )

    def test_run_slurm_preprocess_bids_records_profile_connection_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            ssh_config = self._write_ssh_profile_config(Path(tmp_dir))
            exit_code, _ = self._run_cli(
                ["run", "slurm", "preprocess", "bids", "--run-id", "unit-slurm-profile"],
                artifact_root,
                extra_env={
                    "RP_HPC_HOST": None,
                    "RP_HPC_PROFILE": "interactive-login",
                    "RP_SSH_CONFIG": str(ssh_config),
                    "RESEARCH_HPC_PROFILE": "",
                    "RESEARCH_HPC_ROLE": "",
                    "RESEARCH_HPC_SSH_CONFIG": str(ssh_config),
                },
            )
            manifest = load_yaml(artifact_root / "runs" / "unit-slurm-profile" / "run-manifest.yaml")

        self.assertEqual(exit_code, 0)
        self.assertEqual(manifest["hpc"]["connection"]["profile"], "interactive-login")
        self.assertEqual(manifest["hpc"]["connection"]["role"], "login")
        self.assertEqual(manifest["hpc"]["connection"]["config"], str(ssh_config))

    def test_hpc_stage_and_pull_render_non_empty_commands_from_profile_defaults(self) -> None:
        original_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_bids_discovery_workspace(workspace_root)
            (project_root / "manifests" / "batches" / "discovered_batch.tsv").write_text(
                "subject_id\tsession_id\ttask_id\trun_id\nsub-001\tses-01\ttask-rest\trun-01\n",
                encoding="utf-8",
            )
            ssh_config = workspace_root / "secrets" / "hpc" / "ssh-profiles.yaml"
            ssh_config.parent.mkdir(parents=True, exist_ok=True)
            write_yaml(
                ssh_config,
                {
                    "profiles": {
                        "interactive-login": {
                            "host": "cluster.example",
                            "user": "alice",
                        }
                    }
                },
            )
            os.chdir(project_root / "config")
            try:
                run_exit, _ = self._run_cli_for_workspace(
                    ["run", "slurm", "preprocess", "bids", "--run-id", "unit-stage-profile"],
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                    extra_env={
                        "RESEARCH_PLATFORM_ROOT": None,
                        "RP_HPC_HOST": None,
                        "RP_HPC_PROFILE": "interactive-login",
                        "RP_SSH_CONFIG": "secrets/hpc/ssh-profiles.yaml",
                        "RESEARCH_HPC_SSH_CONFIG": "secrets/hpc/ssh-profiles.yaml",
                    },
                )
                stage_exit, stage_output = self._run_cli_for_workspace(
                    ["hpc", "stage", "--run-id", "unit-stage-profile"],
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                    extra_env={
                        "RESEARCH_PLATFORM_ROOT": None,
                        "RP_HPC_HOST": None,
                        "RP_HPC_PROFILE": "interactive-login",
                        "RP_SSH_CONFIG": "secrets/hpc/ssh-profiles.yaml",
                        "RESEARCH_HPC_SSH_CONFIG": "secrets/hpc/ssh-profiles.yaml",
                    },
                )
                pull_exit, pull_output = self._run_cli_for_workspace(
                    ["hpc", "pull", "--run-id", "unit-stage-profile"],
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                    extra_env={
                        "RESEARCH_PLATFORM_ROOT": None,
                        "RP_HPC_HOST": None,
                        "RP_HPC_PROFILE": "interactive-login",
                        "RP_SSH_CONFIG": "secrets/hpc/ssh-profiles.yaml",
                        "RESEARCH_HPC_SSH_CONFIG": "secrets/hpc/ssh-profiles.yaml",
                    },
                )
            finally:
                os.chdir(original_cwd)

        stage_payload = json.loads(stage_output)
        pull_payload = json.loads(pull_output)
        self.assertEqual(run_exit, 0)
        self.assertEqual(stage_exit, 0)
        self.assertEqual(pull_exit, 0)
        self.assertEqual(stage_payload["connection"]["profile"], "interactive-login")
        self.assertEqual(stage_payload["connection"]["config"], str(ssh_config.resolve()))
        self.assertTrue(stage_payload["prepare_commands"])
        self.assertTrue(stage_payload["push_command"])
        self.assertTrue(stage_payload["submit_command"])
        self.assertEqual(pull_payload["connection"]["profile"], "interactive-login")
        self.assertEqual(pull_payload["connection"]["config"], str(ssh_config.resolve()))
        self.assertTrue(pull_payload["pull_command"])
        self.assertTrue(pull_payload["progress"])
        self.assertIn("--progress", pull_payload["pull_command"])

    def test_hpc_pull_supports_subpath_and_destination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            destination = Path(tmp_dir) / "exports" / "fmripost_aroma"
            self._write_bids_init_workspace(workspace_root)
            run_root = artifact_root / "runs" / "unit-pull-subpath"
            run_root.mkdir(parents=True, exist_ok=True)
            write_yaml(
                run_root / "run-manifest.yaml",
                {
                    "run_id": "unit-pull-subpath",
                    "hpc": {
                        "ssh_host": "example-hpc",
                        "remote_run_root": "remote/workspace/artifacts/runs/unit-pull-subpath",
                    },
                },
            )
            write_yaml(run_root / "status.yaml", {"run_id": "unit-pull-subpath", "state": "planned"})

            exit_code, output = self._run_cli_for_workspace(
                [
                    "hpc",
                    "pull",
                    "--run-id",
                    "unit-pull-subpath",
                    "--subpath",
                    "outputs/fmripost_aroma",
                    "--destination",
                    str(destination),
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            self.assertEqual(load_yaml(run_root / "status.yaml")["state"], "planned")
            self.assertFalse((run_root / "hpc" / "pull-plan.yaml").exists())

        payload = json.loads(output)
        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["subpath"], "outputs/fmripost_aroma")
        self.assertEqual(payload["remote_source"], "remote/workspace/artifacts/runs/unit-pull-subpath/outputs/fmripost_aroma")
        self.assertEqual(payload["destination"], str(destination.resolve()))
        self.assertTrue(payload["progress"])
        self.assertIn("--progress", payload["pull_command"])

    def test_hpc_pull_rejects_invalid_subpath(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            self._write_bids_init_workspace(workspace_root)
            run_root = artifact_root / "runs" / "unit-invalid-subpath"
            run_root.mkdir(parents=True, exist_ok=True)
            write_yaml(
                run_root / "run-manifest.yaml",
                {
                    "run_id": "unit-invalid-subpath",
                    "hpc": {
                        "ssh_host": "example-hpc",
                        "remote_run_root": "remote/workspace/artifacts/runs/unit-invalid-subpath",
                    },
                },
            )
            write_yaml(run_root / "status.yaml", {"run_id": "unit-invalid-subpath", "state": "planned"})

            message = self._run_cli_system_exit_for_workspace(
                ["hpc", "pull", "--run-id", "unit-invalid-subpath", "--subpath", "../outputs"],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )

        self.assertIn("Pull subpath", message)

    def test_run_submit_preprocess_bids_uses_profile_path_without_rp_hpc_host(self) -> None:
        original_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_bids_discovery_workspace(workspace_root)
            (project_root / "manifests" / "batches" / "discovered_batch.tsv").write_text(
                "subject_id\tsession_id\ttask_id\trun_id\nsub-001\tses-01\ttask-rest\trun-01\n",
                encoding="utf-8",
            )
            ssh_config = workspace_root / "secrets" / "hpc" / "ssh-profiles.yaml"
            ssh_config.parent.mkdir(parents=True, exist_ok=True)
            write_yaml(
                ssh_config,
                {
                    "profiles": {
                        "interactive-login": {
                            "host": "cluster.example",
                            "user": "alice",
                        }
                    }
                },
            )
            with mock.patch(
                "research_platform.core.cli.execute_stage_plan",
                side_effect=_successful_stage,
            ) as stage_mock:
                with mock.patch(
                    "research_platform.core.cli.execute_submit_plan",
                    side_effect=lambda plan: _successful_submit(plan, "54321"),
                ) as submit_mock:
                    os.chdir(project_root / "config")
                    try:
                        exit_code, output = self._run_cli_for_workspace(
                            ["run", "submit", "preprocess", "bids", "--run-id", "unit-submit-profile", "--execute"],
                            workspace_root=workspace_root,
                            artifact_root=artifact_root,
                            extra_env={
                                **SLURM_ROOTS,
                                "RESEARCH_PLATFORM_ROOT": None,
                                "RP_HPC_HOST": None,
                                "RP_HPC_PROFILE": "interactive-login",
                                "RP_SSH_CONFIG": "secrets/hpc/ssh-profiles.yaml",
                                "RESEARCH_HPC_SSH_CONFIG": "secrets/hpc/ssh-profiles.yaml",
                            },
                        )
                    finally:
                        os.chdir(original_cwd)
            stage_plan = load_yaml(artifact_root / "runs" / "unit-submit-profile" / "hpc" / "stage-plan.yaml")

        self.assertEqual(exit_code, 0)
        self.assertEqual(stage_mock.call_count, 1)
        self.assertEqual(submit_mock.call_count, 1)
        self.assertEqual(stage_plan["connection"]["profile"], "interactive-login")
        self.assertEqual(stage_plan["connection"]["config"], str(ssh_config.resolve()))
        prepare_command = stage_plan["prepare_commands"][0][-1]
        self.assertIn("remote/workspace/artifacts/runs/unit-submit-profile/logs", prepare_command)
        self.assertIn("remote/workspace/artifacts/runs/unit-submit-profile/work", prepare_command)
        self.assertIn("remote/workspace/artifacts/runs/unit-submit-profile/outputs", prepare_command)
        self.assertIn("Submit job id: 54321", output)

    def test_hpc_stage_reports_clean_error_when_saved_profile_config_is_missing(self) -> None:
        original_cwd = Path.cwd()
        self.enterContext(mock.patch.dict(os.environ, {}, clear=True))
        self.enterContext(mock.patch("shutil.which", return_value=None))
        for target in ("subprocess.run", "subprocess.Popen", "research_platform.core.cli.execute_stage_plan",
                       "research_platform.core.cli.execute_submit_plan"):
            self.enterContext(mock.patch(target, side_effect=AssertionError))
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_bids_discovery_workspace(workspace_root)
            (project_root / "manifests" / "batches" / "discovered_batch.tsv").write_text(
                "subject_id\tsession_id\ttask_id\trun_id\nsub-001\tses-01\ttask-rest\trun-01\n",
                encoding="utf-8",
            )
            config = workspace_root / "synthetic-profile.yaml"
            write_yaml(config, {"profiles": {"interactive-login": {"host": "cluster.example", "user": "researcher"}}})
            os.chdir(project_root / "config")
            try:
                run_exit, _ = self._run_cli_for_workspace(
                    ["run", "slurm", "preprocess", "bids", "--run-id", "unit-stage-missing-config"],
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                    extra_env={
                        "RESEARCH_PLATFORM_ROOT": None,
                        "RP_HPC_HOST": None,
                        "RP_HPC_PROFILE": "interactive-login",
                        "RP_SSH_CONFIG": config.name,
                        "RESEARCH_HPC_SSH_CONFIG": config.name,
                    },
                )
                config.unlink()
                message = self._run_cli_system_exit_for_workspace(
                    ["hpc", "stage", "--run-id", "unit-stage-missing-config"],
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                    extra_env={
                        "RESEARCH_PLATFORM_ROOT": None,
                        "RP_HPC_HOST": None,
                        "RP_HPC_PROFILE": "interactive-login",
                        "RP_SSH_CONFIG": config.name,
                        "RESEARCH_HPC_SSH_CONFIG": config.name,
                    },
                )
            finally:
                os.chdir(original_cwd)

        self.assertEqual(run_exit, 0)
        self.assertIn("SSH profile config was not found:", message)
        self.assertIn(str(config.resolve()), message)

    def test_cli_reports_clean_error_when_workspace_root_cannot_be_discovered(self) -> None:
        original_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp_dir:
            outside_root = Path(tmp_dir) / "outside"
            outside_root.mkdir(parents=True, exist_ok=True)
            os.chdir(outside_root)
            try:
                message = self._run_cli_system_exit_for_workspace(
                    ["config", "show"],
                    workspace_root=outside_root,
                    artifact_root=outside_root / "artifacts",
                    extra_env={"RESEARCH_PLATFORM_ROOT": None},
                )
            finally:
                os.chdir(original_cwd)

        self.assertIn("Could not find WORKSPACE.yaml", message)
        self.assertNotIn("Traceback", message)

    def test_config_command_reports_missing_project_overlay_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            self._write_tabular_init_workspace(workspace_root)
            message = self._run_cli_system_exit_for_workspace(
                ["config", "show", "--project", "project-missing-neutral"],
                workspace_root=workspace_root,
                artifact_root=workspace_root / "artifacts",
            )

        self.assertIn("Project overlay 'project-missing-neutral' was not found", message)
        self.assertIn("project/project-missing-neutral", message)
        self.assertIn("Expected a project overlay under project/", message)
        self.assertIn("rp project init project-missing-neutral", message)
        self.assertNotIn("Traceback", message)

    def test_hpc_command_reports_missing_project_overlay_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            self._write_tabular_init_workspace(workspace_root)
            message = self._run_cli_system_exit_for_workspace(
                ["hpc", "doctor", "--project", "project-missing-neutral"],
                workspace_root=workspace_root,
                artifact_root=workspace_root / "artifacts",
            )

        self.assertIn("Project overlay 'project-missing-neutral' was not found", message)
        self.assertIn("project/project-missing-neutral", message)
        self.assertIn("rp project init project-missing-neutral", message)
        self.assertNotIn("Traceback", message)

    def test_analysis_roi_command_reports_missing_project_overlay_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            self._write_tabular_init_workspace(workspace_root)
            message = self._run_cli_system_exit_for_workspace(
                ["analysis", "roi", "list", "--project", "project-missing-neutral"],
                workspace_root=workspace_root,
                artifact_root=workspace_root / "artifacts",
            )

        self.assertIn("Project overlay 'project-missing-neutral' was not found", message)
        self.assertIn("project/project-missing-neutral", message)
        self.assertIn("rp project init project-missing-neutral", message)
        self.assertNotIn("Traceback", message)

    def test_hpc_stage_reports_clean_error_when_profile_and_host_are_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            run_exit, _ = self._run_cli(
                ["run", "slurm", "preprocess", "bids", "--run-id", "unit-stage-missing-connection"],
                artifact_root,
                extra_env={
                    "RP_HPC_HOST": None,
                    "RP_HPC_PROFILE": "",
                    "RESEARCH_HPC_PROFILE": "",
                    "RP_SSH_CONFIG": "",
                    "RESEARCH_HPC_SSH_CONFIG": "",
                },
            )
            message = self._run_cli_system_exit_for_workspace(
                ["hpc", "stage", "--run-id", "unit-stage-missing-connection"],
                workspace_root=WORKSPACE_ROOT,
                artifact_root=artifact_root,
                extra_env={
                    "RP_HPC_HOST": None,
                    "RP_HPC_PROFILE": "",
                    "RESEARCH_HPC_PROFILE": "",
                    "RP_SSH_CONFIG": "",
                    "RESEARCH_HPC_SSH_CONFIG": "",
                },
            )

        self.assertEqual(run_exit, 0)
        self.assertIn("HPC connection is not configured.", message)

    def test_publish_back_plan_command_writes_run_local_plan_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            run_exit, _ = self._run_cli(
                ["run", "plan", "preprocess", "bids", "--run-id", "unit-publish-back-empty"],
                artifact_root,
            )
            plan_exit, plan_output = self._run_cli(
                ["publish-back", "plan", "--run-id", "unit-publish-back-empty"],
                artifact_root,
            )
            plan_payload = json.loads(plan_output)
            plan = load_yaml(artifact_root / "runs" / "unit-publish-back-empty" / "publish-back-plan.yaml")

        self.assertEqual(run_exit, 0)
        self.assertEqual(plan_exit, 0)
        self.assertEqual(
            plan_payload["plan"],
            str((artifact_root / "runs" / "unit-publish-back-empty" / "publish-back-plan.yaml").resolve()),
        )
        self.assertEqual(plan["run_id"], "unit-publish-back-empty")
        self.assertEqual(plan["default_policy"], "never")
        self.assertEqual(plan["summary"], {"total_items": 1, "actionable_items": 0})
        self.assertEqual(plan["items"][0]["action"], "skip")
        self.assertEqual(plan["items"][0]["reason"], "source missing")

    def test_publish_back_plan_command_plans_if_absent_and_overwrite_actions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            run_exit, _ = self._run_cli(
                ["run", "plan", "preprocess", "bids", "--run-id", "unit-publish-back-actions"],
                artifact_root,
            )
            run_root = artifact_root / "runs" / "unit-publish-back-actions"
            source_a = run_root / "outputs" / "report-a.txt"
            source_b = run_root / "outputs" / "report-b.txt"
            destination_a = Path(tmp_dir) / "canonical" / "report-a.txt"
            destination_b = Path(tmp_dir) / "canonical" / "report-b.txt"
            source_a.write_text("artifact-a", encoding="utf-8")
            source_b.write_text("artifact-b", encoding="utf-8")
            destination_b.parent.mkdir(parents=True, exist_ok=True)
            destination_b.write_text("canonical-b", encoding="utf-8")

            manifest_path = run_root / "run-manifest.yaml"
            manifest = load_yaml(manifest_path)
            manifest["publish_back"]["default_policy"] = "if_absent"
            manifest["publish_back"]["items"] = [
                {
                    "source": str(source_a.resolve()),
                    "destination": str(destination_a),
                },
                {
                    "source": str(source_b.resolve()),
                    "destination": str(destination_b),
                    "policy": "overwrite",
                },
            ]
            write_yaml(manifest_path, manifest)

            plan_exit, _ = self._run_cli(
                ["publish-back", "plan", "--run-id", "unit-publish-back-actions"],
                artifact_root,
            )
            plan = load_yaml(run_root / "publish-back-plan.yaml")

        self.assertEqual(run_exit, 0)
        self.assertEqual(plan_exit, 0)
        self.assertEqual([item["policy"] for item in plan["items"]], ["if_absent", "overwrite"])
        self.assertEqual([item["action"] for item in plan["items"]], ["copy", "overwrite"])
        self.assertEqual(plan["summary"], {"total_items": 2, "actionable_items": 2})

    def test_slurm_run_supports_stage_pull_and_cancel_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            exit_code, _ = self._run_cli(
                ["run", "slurm", "preprocess", "bids", "--run-id", "unit-slurm"],
                artifact_root,
                extra_env={
                    "RP_HPC_PROFILE": "",
                    "RESEARCH_HPC_PROFILE": "",
                    "RP_SSH_CONFIG": "",
                    "RESEARCH_HPC_SSH_CONFIG": "",
                },
            )
            manifest = load_yaml(artifact_root / "runs" / "unit-slurm" / "run-manifest.yaml")
            self.assertEqual(exit_code, 0)
            submit_script = artifact_root / "runs" / "unit-slurm" / "submit.sbatch"
            self.assertTrue(submit_script.exists())
            submit_text = submit_script.read_text(encoding="utf-8")

            stage_exit, stage_output = self._run_cli(["hpc", "stage", "--run-id", "unit-slurm"], artifact_root)
            bootstrap_exit, bootstrap_output = self._run_cli(["hpc", "bootstrap", "--run-id", "unit-slurm"], artifact_root)
            pull_exit, pull_output = self._run_cli(["hpc", "pull", "--run-id", "unit-slurm"], artifact_root)
            cancel_exit, cancel_output = self._run_cli(["hpc", "cancel", "--run-id", "unit-slurm"], artifact_root)
            status_payload = load_yaml(artifact_root / "runs" / "unit-slurm" / "status.yaml")
            stage_payload = json.loads(stage_output)
            bootstrap_payload = json.loads(bootstrap_output)
            pull_payload = json.loads(pull_output)
            cancel_payload = json.loads(cancel_output)
            status_path = str((artifact_root / "runs" / "unit-slurm" / "status.yaml").resolve())

        self.assertEqual(stage_exit, 0)
        self.assertNotIn(str(artifact_root), " ".join(manifest["execution"]["command"]))
        self.assertNotIn(str(artifact_root), submit_text)
        self.assertIn("remote/workspace/artifacts/runs/unit-slurm/work", " ".join(manifest["execution"]["command"]))
        self.assertIn("remote/workspace/artifacts/runs/unit-slurm/outputs", " ".join(manifest["execution"]["command"]))
        self.assertEqual(manifest["resources"]["workload"], "bids_preprocess")
        self.assertNotEqual(manifest["resources"]["preset"], "legacy")
        self.assertEqual(manifest["slurm"]["jobspec"]["cpus"], 4)
        self.assertEqual(manifest["slurm"]["jobspec"]["mem"], "16G")
        self.assertIn("rsync", " ".join(json.loads(stage_output)["push_command"]))
        self.assertGreaterEqual(len(json.loads(stage_output)["push_commands"]), 3)
        self.assertEqual(bootstrap_exit, 0)
        self.assertEqual(pull_exit, 0)
        self.assertIn("rsync", " ".join(json.loads(pull_output)["pull_command"]))
        self.assertEqual(cancel_exit, 0)
        self.assertEqual(json.loads(cancel_output)["cancel_command"], [])
        self.assertIn(status_path, stage_payload["local_files_written"])
        self.assertIn(status_path, bootstrap_payload["local_files_written"])
        self.assertEqual(pull_payload["local_files_written"], [])
        self.assertEqual(cancel_payload["local_files_written"], [status_path])
        self.assertEqual(status_payload["state"], "cancel-requested")

    def test_bids_slurm_uses_remote_artifacts_root_for_remote_run_paths_and_stage_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_bids_discovery_workspace(workspace_root)
            (project_root / "manifests" / "batches" / "discovered_batch.tsv").write_text(
                "subject_id\tsession_id\ttask_id\trun_id\nsub-001\tses-01\ttask-rest\trun-01\n",
                encoding="utf-8",
            )

            plan_exit, _ = self._run_cli_for_workspace(
                ["run", "slurm", "preprocess", "bids", "--run-id", "unit-bids-remote-artifacts"],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
                extra_env={
                    "RP_REMOTE_WORKSPACE_ROOT": "/remote/workspace",
                    "RP_REMOTE_ARTIFACTS_ROOT": "/remote/scratch/shared-artifacts",
                    "RP_HPC_PROFILE": "",
                    "RESEARCH_HPC_PROFILE": "",
                    "RP_SSH_CONFIG": "",
                    "RESEARCH_HPC_SSH_CONFIG": "",
                },
            )
            manifest = load_yaml(artifact_root / "runs" / "unit-bids-remote-artifacts" / "run-manifest.yaml")

            stage_exit, _ = self._run_cli_for_workspace(
                ["hpc", "stage", "--run-id", "unit-bids-remote-artifacts"],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
                extra_env={
                    "RP_REMOTE_WORKSPACE_ROOT": "/remote/workspace",
                    "RP_REMOTE_ARTIFACTS_ROOT": "/remote/scratch/shared-artifacts",
                    "RP_HPC_PROFILE": "",
                    "RESEARCH_HPC_PROFILE": "",
                    "RP_SSH_CONFIG": "",
                    "RESEARCH_HPC_SSH_CONFIG": "",
                },
            )
            stage_plan = load_yaml(artifact_root / "runs" / "unit-bids-remote-artifacts" / "hpc" / "stage-plan.yaml")

        self.assertEqual(plan_exit, 0)
        self.assertEqual(stage_exit, 0)
        self.assertEqual(manifest["hpc"]["remote_run_root"], "/remote/scratch/shared-artifacts/runs/unit-bids-remote-artifacts")
        self.assertEqual(manifest["execution"]["work_dir"], "/remote/scratch/shared-artifacts/runs/unit-bids-remote-artifacts/work")
        self.assertEqual(manifest["execution"]["output_dir"], "/remote/scratch/shared-artifacts/runs/unit-bids-remote-artifacts/outputs")
        self.assertEqual(manifest["execution"]["log_dir"], "/remote/scratch/shared-artifacts/runs/unit-bids-remote-artifacts/logs")
        self.assertEqual(manifest["execution"]["status_path"], "/remote/scratch/shared-artifacts/runs/unit-bids-remote-artifacts/status.yaml")
        self.assertEqual(manifest["slurm"]["jobspec"]["log_out"], "/remote/scratch/shared-artifacts/runs/unit-bids-remote-artifacts/logs/slurm.out")
        self.assertEqual(manifest["slurm"]["jobspec"]["log_err"], "/remote/scratch/shared-artifacts/runs/unit-bids-remote-artifacts/logs/slurm.err")
        prepare_command = " ".join(stage_plan["prepare_commands"][0])
        self.assertIn("/remote/scratch/shared-artifacts/runs/unit-bids-remote-artifacts", prepare_command)
        self.assertIn("/remote/scratch/shared-artifacts/runs/unit-bids-remote-artifacts/work", prepare_command)
        self.assertIn("/remote/scratch/shared-artifacts/runs/unit-bids-remote-artifacts/outputs", prepare_command)
        self.assertIn("/remote/scratch/shared-artifacts/runs/unit-bids-remote-artifacts/logs", prepare_command)

    def test_config_validate_succeeds_for_tabular_project(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            exit_code, output = self._run_cli(
                ["config", "validate", "--project", "project-pilot-tabular"],
                Path(tmp_dir) / "artifacts",
            )

        self.assertEqual(exit_code, 0)
        self.assertTrue(json.loads(output)["valid"])

    def test_tabular_run_plan_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            exit_code, _ = self._run_cli(
                ["run", "plan", "preprocess", "tabular", "--project", "project-pilot-tabular", "--run-id", "unit-tabular-plan"],
                artifact_root,
            )
            manifest = load_yaml(artifact_root / "runs" / "unit-tabular-plan" / "run-manifest.yaml")

        self.assertEqual(exit_code, 0)
        self.assertEqual(manifest["slice"], "tabular")
        self.assertEqual(manifest["workflow"]["action"], "preprocess")
        self.assertEqual(manifest["workflow"]["target"], "tabular")
        self.assertEqual(
            manifest["dataset"]["feature_table"],
            "datasets/ds-derivatives-example/derivatives/features/project-pilot-tabular/toy_features.tsv",
        )
        self.assertEqual(manifest["resources"]["workload"], "tabular_preprocess")
        self.assertNotEqual(manifest["resources"]["preset"], "legacy")
        self.assertEqual(
            manifest["predictor_contract"],
            {
                "target_column": "binary_target",
                "feature_columns": TABULAR_PREDICTOR_COLUMNS,
                "feature_count": 6,
            },
        )
        self.assertEqual(sorted(manifest["outputs"]), ["features_table", "prep_plan", "split_manifest"])

    def test_tabular_predictor_contract_failures_create_no_run_tree(self) -> None:
        invalid_contracts = (
            ("missing", None, "ordered, nonempty YAML sequence"),
            ("non-list", "feature_a", "ordered, nonempty YAML sequence"),
            ("empty", [], "at least one predictor"),
            ("blank", [""], "nonblank string"),
            ("non-string", [1], "nonblank string"),
            ("duplicate", ["feature_a", "feature_a"], "duplicate predictor"),
            ("target", ["binary_target"], "selected target_column"),
            ("reserved", ["split_set"], "reserved generated column"),
            ("unknown", ["missing_feature"], "Unknown feature columns"),
            ("unit", ["record_id"], "unit_column"),
            ("nonnumeric", ["text"], "must be numeric"),
        )
        for case_name, feature_columns, expected_message in invalid_contracts:
            with self.subTest(case=case_name), tempfile.TemporaryDirectory() as tmp_dir:
                workspace_root = Path(tmp_dir)
                artifact_root = workspace_root / "artifacts"
                self._write_tabular_slurm_workspace(workspace_root)
                models_path = workspace_root / "project" / "test-tabular" / "config" / "models.yaml"
                models_document = load_yaml(models_path)
                if feature_columns is None:
                    del models_document["models"]["default"]["feature_columns"]
                else:
                    models_document["models"]["default"]["feature_columns"] = feature_columns
                write_yaml(models_path, models_document)
                for action, target in (("preprocess", "tabular"), ("train", "model")):
                    with self.subTest(case=case_name, action=action):
                        run_id = f"invalid-predictors-{case_name}-{action}"
                        message = self._run_cli_system_exit_for_workspace(
                            [
                                "run",
                                "plan",
                                action,
                                target,
                                "--project",
                                "test-tabular",
                                "--run-id",
                                run_id,
                            ],
                            workspace_root=workspace_root,
                            artifact_root=artifact_root,
                            extra_env={
                                "RP_REMOTE_WORKSPACE_ROOT": "/remote/workspace",
                                "RP_REMOTE_ARTIFACTS_ROOT": "/remote/artifacts",
                            },
                        )

                        self.assertIn(expected_message, message)
                        self.assertNotIn("Traceback", message)
                        self.assertFalse((artifact_root / "runs" / run_id).exists())

    def test_tabular_stage_scripts_enforce_separation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            preprocess_exit, _ = self._run_cli(
                [
                    "run",
                    "local",
                    "preprocess",
                    "tabular",
                    "--project",
                    "project-pilot-tabular",
                    "--run-id",
                    "unit-tabular-preprocess",
                    "--dry-run",
                ],
                artifact_root,
            )
            train_exit, _ = self._run_cli(
                [
                    "run",
                    "local",
                    "train",
                    "model",
                    "--project",
                    "project-pilot-tabular",
                    "--run-id",
                    "unit-tabular-train",
                    "--dry-run",
                ],
                artifact_root,
            )
            train_execute_exit, _ = self._execute_mocked_tabular_success(
                [
                    "run",
                    "local",
                    "train",
                    "model",
                    "--project",
                    "project-pilot-tabular",
                    "--run-id",
                    "unit-tabular-train",
                    "--execute",
                ],
                artifact_root=artifact_root,
            )
            evaluate_exit, _ = self._run_cli(
                [
                    "run",
                    "local",
                    "evaluate",
                    "model",
                    "--project",
                    "project-pilot-tabular",
                    "--run-id",
                    "unit-tabular-evaluate",
                    "--input-run",
                    "unit-tabular-train",
                    "--dry-run",
                ],
                artifact_root,
            )

            preprocess_script = (artifact_root / "runs" / "unit-tabular-preprocess" / "execute.sh").read_text(encoding="utf-8")
            train_script = (artifact_root / "runs" / "unit-tabular-train" / "execute.sh").read_text(encoding="utf-8")
            evaluate_script = (artifact_root / "runs" / "unit-tabular-evaluate" / "execute.sh").read_text(encoding="utf-8")
            preprocess_manifest = load_yaml(artifact_root / "runs" / "unit-tabular-preprocess" / "run-manifest.yaml")
            train_manifest = load_yaml(artifact_root / "runs" / "unit-tabular-train" / "run-manifest.yaml")
            evaluate_manifest = load_yaml(artifact_root / "runs" / "unit-tabular-evaluate" / "run-manifest.yaml")

        self.assertEqual(preprocess_exit, 0)
        self.assertEqual(train_exit, 0)
        self.assertEqual(train_execute_exit, 0)
        self.assertEqual(evaluate_exit, 0)
        self.assertIn("split create", preprocess_script)
        self.assertIn("prep fit", preprocess_script)
        self.assertIn("prep apply", preprocess_script)
        self.assertNotIn("model train", preprocess_script)
        self.assertNotIn("model evaluate", preprocess_script)
        self.assertIn("model train", train_script)
        self.assertNotIn("model evaluate", train_script)
        self.assertIn("model evaluate", evaluate_script)
        self.assertNotIn("split create", evaluate_script)
        self.assertNotIn("prep fit", evaluate_script)
        self.assertNotIn("prep apply", evaluate_script)
        self.assertNotIn("model train", evaluate_script)
        preprocess_commands = _analysis_cli_commands(preprocess_script)
        train_commands = _analysis_cli_commands(train_script)
        evaluate_commands = _analysis_cli_commands(evaluate_script)
        preprocess_by_action = {(command[3], command[4]): command for command in preprocess_commands}
        train_by_action = {(command[3], command[4]): command for command in train_commands}
        self.assertEqual(
            _command_option_values(preprocess_by_action[("prep", "fit")], "--feature-columns"),
            TABULAR_PREDICTOR_COLUMNS,
        )
        self.assertEqual(
            _command_option_values(train_by_action[("prep", "fit")], "--feature-columns"),
            TABULAR_PREDICTOR_COLUMNS,
        )
        self.assertEqual(
            _command_option_values(train_by_action[("model", "train")], "--feature-columns"),
            TABULAR_PREDICTOR_COLUMNS,
        )
        for command in (
            preprocess_by_action[("split", "create")],
            preprocess_by_action[("prep", "apply")],
            train_by_action[("split", "create")],
            train_by_action[("prep", "apply")],
            *evaluate_commands,
        ):
            self.assertNotIn("--feature-columns", command)
        expected_contract = {
            "target_column": "binary_target",
            "feature_columns": TABULAR_PREDICTOR_COLUMNS,
            "feature_count": 6,
        }
        self.assertEqual(preprocess_manifest["predictor_contract"], expected_contract)
        self.assertEqual(train_manifest["predictor_contract"], expected_contract)
        self.assertEqual(evaluate_manifest["predictor_contract"], expected_contract)
        self.assertEqual(evaluate_manifest["input_run"]["run_id"], "unit-tabular-train")
        self.assertEqual(evaluate_manifest["input_run"]["predictor_contract"], expected_contract)
        self.assertEqual(sorted(evaluate_manifest["outputs"]), ["evaluation"])

    def test_tabular_evaluation_uses_source_run_predictor_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_tabular_slurm_workspace(workspace_root)
            train_exit, _ = self._run_cli_for_workspace(
                [
                    "run",
                    "plan",
                    "train",
                    "model",
                    "--project",
                    "test-tabular",
                    "--run-id",
                    "source-train",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            source_manifest = load_yaml(artifact_root / "runs" / "source-train" / "run-manifest.yaml")
            train_execute_exit, _ = self._execute_mocked_tabular_success(
                [
                    "run",
                    "local",
                    "train",
                    "model",
                    "--project",
                    "test-tabular",
                    "--run-id",
                    "source-train",
                    "--execute",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )

            models_path = workspace_root / "project" / "test-tabular" / "config" / "models.yaml"
            models_document = load_yaml(models_path)
            models_document["models"]["default"]["feature_columns"] = ["record_id"]
            write_yaml(models_path, models_document)

            evaluate_exit, _ = self._run_cli_for_workspace(
                [
                    "run",
                    "plan",
                    "evaluate",
                    "model",
                    "--project",
                    "test-tabular",
                    "--run-id",
                    "source-evaluate",
                    "--input-run",
                    "source-train",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            evaluation_manifest = load_yaml(
                artifact_root / "runs" / "source-evaluate" / "run-manifest.yaml"
            )

        self.assertEqual(train_exit, 0)
        self.assertEqual(train_execute_exit, 0)
        self.assertEqual(evaluate_exit, 0)
        self.assertEqual(
            source_manifest["predictor_contract"],
            {
                "target_column": "binary_target",
                "feature_columns": ["feature_a"],
                "feature_count": 1,
            },
        )
        self.assertEqual(evaluation_manifest["predictor_contract"], source_manifest["predictor_contract"])
        self.assertEqual(
            evaluation_manifest["input_run"]["predictor_contract"],
            source_manifest["predictor_contract"],
        )

    def test_tabular_local_evaluate_executes_from_existing_train_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            train_exit, _ = self._run_cli(
                ["run", "local", "train", "model", "--project", "project-pilot-tabular", "--run-id", "unit-tabular-train", "--execute"],
                artifact_root,
            )
            evaluate_exit, _ = self._run_cli(
                [
                    "run",
                    "local",
                    "evaluate",
                    "model",
                    "--project",
                    "project-pilot-tabular",
                    "--run-id",
                    "unit-tabular-local",
                    "--input-run",
                    "unit-tabular-train",
                    "--execute",
                ],
                artifact_root,
            )
            train_run_root = artifact_root / "runs" / "unit-tabular-train"
            train_manifest = load_yaml(train_run_root / "run-manifest.yaml")
            prep_payload = json.loads((train_run_root / "outputs" / "prep.json").read_text(encoding="utf-8"))
            model_payload = json.loads((train_run_root / "outputs" / "model.json").read_text(encoding="utf-8"))
            evaluation_manifest = load_yaml(artifact_root / "runs" / "unit-tabular-local" / "run-manifest.yaml")
            evaluation_payload = json.loads(
                (artifact_root / "runs" / "unit-tabular-local" / "outputs" / "evaluation.json").read_text(
                    encoding="utf-8"
                )
            )
            status = load_yaml(artifact_root / "runs" / "unit-tabular-local" / "status.yaml")

        self.assertEqual(train_exit, 0)
        self.assertEqual(evaluate_exit, 0)
        self.assertEqual(sorted(evaluation_manifest["outputs"]), ["evaluation"])
        self.assertEqual(evaluation_manifest["input_run"]["run_id"], "unit-tabular-train")
        self.assertEqual(prep_payload["feature_columns"], TABULAR_PREDICTOR_COLUMNS)
        self.assertEqual(model_payload["feature_columns"], TABULAR_PREDICTOR_COLUMNS)
        self.assertEqual(evaluation_payload["feature_columns"], TABULAR_PREDICTOR_COLUMNS)
        self.assertEqual(train_manifest["predictor_contract"]["feature_count"], 6)
        self.assertEqual(
            evaluation_manifest["input_run"]["predictor_contract"],
            train_manifest["predictor_contract"],
        )
        self.assertEqual(status["state"], "succeeded")

    def _plan_synthetic_slurm(self, root, run_id, *workflow):
        artifact_root = root / "artifacts"
        status, _ = self._run_cli_for_workspace(
            ["run", "slurm", *workflow, "--project", "test-tabular", "--run-id", run_id],
            workspace_root=root, artifact_root=artifact_root,
            extra_env={"RP_REMOTE_WORKSPACE_ROOT": str(root), "RP_REMOTE_ARTIFACTS_ROOT": str(root / "remote")},
        )
        self.assertEqual(status, 0)
        run = artifact_root / "runs" / run_id
        commands = _analysis_cli_commands((run / "execute.sh").read_text())
        self.assertEqual(commands, load_yaml(run / "run-manifest.yaml")["plan"]["commands"])
        return [command[3:] for command in commands]

    def test_tabular_slurm_raw_readers_check_the_reviewed_source(self):
        from contextlib import chdir
        from research_platform.analysis.cli import main as analyze

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = self._write_tabular_slurm_workspace(root)
            source = Path("datasets/ds-tabular/derivatives/features/test-tabular/toy_features.tsv")
            (project / "config/analysis").mkdir()
            write_yaml(project / "config/analysis/stats.yaml", {
                "analysis": {"kind": "summary_table", "input_table": str(source), "columns": ["feature_a"]},
            })
            stats = self._plan_synthetic_slurm(root, "summary", "analysis", "tabular", "--analysis", "stats")
            prep = self._plan_synthetic_slurm(root, "prep", "preprocess", "tabular")
            train = self._plan_synthetic_slurm(root, "train", "train", "model")
            raw = (root / source).read_bytes()
            (root / source).write_bytes(raw.replace(b"record-001", b"record-011"))
            with chdir(root):
                for command in (stats[0], prep[0], train[0]):
                    with self.subTest(route=command[:2]):
                        self.assertEqual(analyze(command), 1)
                        self.assertFalse(Path(command[command.index("--output") + 1]).exists())
            for command in stats + prep + train[:3]:
                self.assertEqual(command[command.index("--expected-table-sha256") + 1], hashlib.sha256(raw).hexdigest())

    def test_tabular_slurm_generated_training_and_evaluation_use_the_frozen_recipe(self):
        from contextlib import chdir
        from research_platform.analysis.cli import main as analyze

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = self._write_tabular_slurm_workspace(root)
            design, model = project / "config/preprocessing.yaml", project / "config/models.yaml"
            settings = load_yaml(design)
            settings["preprocessing"].update(objective="new_groups", split_seed=9, test_fraction=0.5)
            write_yaml(design, settings)
            predictors = load_yaml(model)
            predictors["models"]["default"].update(positive_label="0", iterations=5, learning_rate=1)
            write_yaml(model, predictors)
            profile = ("--profile", "interactive-login", "--config", str(self._write_ssh_profile_config(root)))
            train = self._plan_synthetic_slurm(root, "fit", "train", "model", *profile)
            settings["preprocessing"]["split_seed"] = 11
            write_yaml(design, settings)
            predictors["models"]["default"].update(positive_label="1", iterations=7)
            write_yaml(model, predictors)
            score, = self._plan_synthetic_slurm(
                root, "score", "evaluate", "model", "--input-run", "fit", *profile,
            )
            with chdir(root):
                for command in train[:3]:
                    self.assertEqual(analyze(command), 0)
                fit = train[-1]
                other = fit.copy()
                other[other.index("--iterations") + 1] = "7"
                self.assertEqual(analyze(other), 1)
                fitted = Path(score[score.index("--model") + 1])
                self.assertFalse(fitted.exists())
                # A valid model fitted with different settings must also fail on the evaluation side.
                pin = other.index("--expected-training-sha256")
                del other[pin:pin + 2]
                self.assertEqual(analyze(other), 0)
                self.assertEqual(analyze(score), 1)
                fitted.unlink()
                self.assertEqual(analyze(fit), 0)
                original = json.loads(fitted.read_text())
                self.assertEqual(original["positive_label"], "0")
                self.assertEqual(original["iterations"], 5)
                fitted.write_text(json.dumps(dict(original, table_path=str(root / "other/features.tsv"))))
                self.assertEqual(analyze(score), 1)
                self.assertFalse(Path(score[score.index("--output") + 1]).exists())
                fitted.write_text(json.dumps(original))
                self.assertEqual(analyze(score), 0)

    def test_tabular_slurm_evaluation_requires_intact_matching_training_plan(self):
        for case in ("table", "batch", "settings", "outputs", "digest", "state", "submit.sbatch",
                     "execute.sh", "claim", "symlink", "workspace", "unreviewed"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._write_tabular_slurm_workspace(root)
                self._plan_synthetic_slurm(root, "fit", "train", "model")
                artifact_root = root / "artifacts"
                run = artifact_root / "runs/fit"
                path = run / "run-manifest.yaml"
                manifest = load_yaml(path)
                if case in ("table", "batch"):
                    source = root / (manifest["dataset"]["feature_table"] if case == "table" else manifest["batch"]["path"])
                    source.write_bytes(source.read_bytes().replace(b"\n", b"\r\n"))
                elif case == "state":
                    write_yaml(run / "status.yaml", {**load_yaml(run / "status.yaml"), "state": "failed"})
                elif case == "claim":
                    core_cli.claim_path(artifact_root, "fit").mkdir(parents=True)
                elif case == "symlink":
                    path.rename(root / "moved.yaml")
                    path.symlink_to(root / "moved.yaml")
                elif case in ("submit.sbatch", "execute.sh"):
                    (run / case).write_text("changed")
                elif case != "workspace":
                    if case == "settings":
                        manifest["settings"]["model"]["iterations"] = 9
                    elif case == "outputs":
                        manifest["outputs"]["model"] = manifest["outputs"]["features_table"]
                    elif case == "unreviewed":
                        del manifest["hpc"]["commands_sha256"]
                    else:
                        del manifest["source_digests"]["input_table_sha256"]
                    # Matching file hashes alone cannot make an inconsistent plan valid.
                    manifest["plan_identity"] = core_cli.build_plan_identity(
                        manifest, (run / "execute.sh").read_bytes(), (run / "submit.sbatch").read_bytes(),
                    )
                    write_yaml(path, manifest)
                error = self._run_cli_system_exit_for_workspace(
                    ["run", "slurm", "evaluate", "model", "--project", "test-tabular",
                     "--run-id", "score", "--input-run", "fit"],
                    workspace_root=root, artifact_root=artifact_root,
                    extra_env={"RP_REMOTE_WORKSPACE_ROOT": str(root / "other" if case == "workspace" else root),
                               "RP_REMOTE_ARTIFACTS_ROOT": str(root / "remote")},
                )
                self.assertIn("fit", error)
                self.assertFalse((artifact_root / "runs/score").exists())

    def test_tabular_slurm_run_writes_submit_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            ssh_config = self._write_ssh_profile_config(Path(tmp_dir))
            exit_code, _ = self._run_cli(
                ["run", "slurm", "train", "model", "--project", "project-pilot-tabular", "--run-id", "unit-tabular-slurm"],
                artifact_root,
                extra_env={
                    "RP_HPC_PROFILE": "interactive-login",
                    "RP_SSH_CONFIG": str(ssh_config),
                    "RESEARCH_HPC_PROFILE": "",
                    "RESEARCH_HPC_ROLE": "",
                    "RESEARCH_HPC_SSH_CONFIG": str(ssh_config),
                },
            )
            run_root = artifact_root / "runs" / "unit-tabular-slurm"
            manifest = load_yaml(run_root / "run-manifest.yaml")
            execute_script = (run_root / "execute.sh").read_text(encoding="utf-8")
            self.assertEqual(exit_code, 0)
            self.assertTrue((run_root / "submit.sbatch").exists())
            self.assertTrue((run_root / "execute.sh").exists())
            self.assertEqual(manifest["hpc"]["connection"]["profile"], "interactive-login")
            commands = _analysis_cli_commands(execute_script)
            commands_by_action = {(command[3], command[4]): command for command in commands}
            self.assertEqual(
                _command_option_values(commands_by_action[("prep", "fit")], "--feature-columns"),
                TABULAR_PREDICTOR_COLUMNS,
            )
            self.assertEqual(
                _command_option_values(commands_by_action[("model", "train")], "--feature-columns"),
                TABULAR_PREDICTOR_COLUMNS,
            )
            self.assertEqual(manifest["predictor_contract"]["feature_columns"], TABULAR_PREDICTOR_COLUMNS)

    def test_tabular_slurm_uses_remote_artifacts_root_and_stages_execute_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            self._write_tabular_slurm_workspace(workspace_root)

            plan_exit, _ = self._run_cli_for_workspace(
                ["run", "slurm", "train", "model", "--project", "test-tabular", "--run-id", "unit-tabular-remote-artifacts"],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
                extra_env={
                    "RP_REMOTE_WORKSPACE_ROOT": "/remote/workspace",
                    "RP_REMOTE_ARTIFACTS_ROOT": "/remote/project/shared-artifacts",
                    "RP_HPC_PROFILE": "",
                    "RESEARCH_HPC_PROFILE": "",
                    "RP_SSH_CONFIG": "",
                    "RESEARCH_HPC_SSH_CONFIG": "",
                },
            )
            manifest = load_yaml(artifact_root / "runs" / "unit-tabular-remote-artifacts" / "run-manifest.yaml")
            submit_script = (artifact_root / "runs" / "unit-tabular-remote-artifacts" / "submit.sbatch").read_text(encoding="utf-8")
            execute_script = (artifact_root / "runs" / "unit-tabular-remote-artifacts" / "execute.sh").read_text(encoding="utf-8")

            stage_exit, _ = self._run_cli_for_workspace(
                ["hpc", "stage", "--run-id", "unit-tabular-remote-artifacts"],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
                extra_env={
                    "RP_REMOTE_WORKSPACE_ROOT": "/remote/workspace",
                    "RP_REMOTE_ARTIFACTS_ROOT": "/remote/project/shared-artifacts",
                    "RP_HPC_PROFILE": "",
                    "RESEARCH_HPC_PROFILE": "",
                    "RP_SSH_CONFIG": "",
                    "RESEARCH_HPC_SSH_CONFIG": "",
                },
            )
            stage_plan = load_yaml(artifact_root / "runs" / "unit-tabular-remote-artifacts" / "hpc" / "stage-plan.yaml")

        self.assertEqual(plan_exit, 0)
        self.assertEqual(stage_exit, 0)
        self.assertEqual(manifest["hpc"]["remote_run_root"], "/remote/project/shared-artifacts/runs/unit-tabular-remote-artifacts")
        self.assertEqual(manifest["execution"]["work_dir"], "/remote/project/shared-artifacts/runs/unit-tabular-remote-artifacts/work")
        self.assertEqual(manifest["execution"]["output_dir"], "/remote/project/shared-artifacts/runs/unit-tabular-remote-artifacts/outputs")
        self.assertEqual(manifest["execution"]["log_dir"], "/remote/project/shared-artifacts/runs/unit-tabular-remote-artifacts/logs")
        self.assertEqual(manifest["execution"]["status_path"], "/remote/project/shared-artifacts/runs/unit-tabular-remote-artifacts/status.yaml")
        self.assertEqual(
            manifest["execution"]["command"],
            ["bash", "/remote/project/shared-artifacts/runs/unit-tabular-remote-artifacts/execute.sh"],
        )
        self.assertIn("bash /remote/project/shared-artifacts/runs/unit-tabular-remote-artifacts/execute.sh", submit_script)
        self.assertIn("cd /remote/workspace", execute_script)
        self.assertIn("packages/research-analysis/src:packages/research-ml/src:packages/research-utils/src", execute_script)
        self.assertIn("/remote/project/shared-artifacts/runs/unit-tabular-remote-artifacts/outputs/model.json", execute_script)
        self.assertIn("datasets/ds-tabular/derivatives/features/test-tabular/toy_features.tsv", execute_script)
        staged_files = stage_plan["staged_files"]
        self.assertTrue(any(path.endswith("/execute.sh") for path in staged_files))
        self.assertEqual(stage_plan["push_commands"][0]["destination"], "/remote/project/shared-artifacts/runs/unit-tabular-remote-artifacts")
        utils_path = "packages/research-utils"
        utils_transfers = [push for push in stage_plan["push_commands"] if push["source"] == utils_path]
        self.assertEqual(len(utils_transfers), 1)
        utils_transfer = utils_transfers[0]
        self.assertEqual(utils_transfer["kind"], "directory")
        self.assertEqual(utils_transfer["destination"], utils_path)
        self.assertTrue(utils_transfer["command"][-1].endswith(f":/remote/workspace/{utils_path}/"))
        prepare_command = " ".join(stage_plan["prepare_commands"][0])
        self.assertIn("/remote/project/shared-artifacts/runs/unit-tabular-remote-artifacts", prepare_command)

    def test_tabular_plan_is_one_shot_and_exact_same_id_execution_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            run_id = "reviewed-preprocess"
            plan_args = [
                "run",
                "plan",
                "preprocess",
                "tabular",
                "--project",
                "project-pilot-tabular",
                "--run-id",
                run_id,
            ]
            execute_args = [
                "run",
                "local",
                "preprocess",
                "tabular",
                "--project",
                "project-pilot-tabular",
                "--run-id",
                run_id,
                "--execute",
            ]
            plan_exit, _ = self._run_cli(plan_args, artifact_root)
            run_root = artifact_root / "runs" / run_id
            claim = artifact_root / "runs" / f".{run_id}.claim"
            manifest = load_yaml(run_root / "run-manifest.yaml")
            status = load_yaml(run_root / "status.yaml")
            original_created_at = manifest["created_at"]
            original_identity = manifest["plan_identity"]

            self.assertEqual(plan_exit, 0)
            self.assertEqual(status["state"], "planned")
            self.assertFalse(claim.exists())
            self.assertEqual(
                original_identity["files"]["execute.sh"]["sha256"],
                hashlib.sha256((run_root / "execute.sh").read_bytes()).hexdigest(),
            )
            self.assertEqual(
                original_identity["schema_version"],
                "research_platform.core.run_plan_identity.v1",
            )
            self.assertEqual(len(original_identity["sha256"]), 64)

            planned_snapshot = _filesystem_snapshot(run_root)
            with mock.patch(
                "research_platform.core.cli.subprocess.run",
                side_effect=AssertionError("a repeated plan must not execute"),
            ) as process_mock:
                code, output = self._run_cli_failure_for_workspace(
                    plan_args,
                    workspace_root=WORKSPACE_ROOT,
                    artifact_root=artifact_root,
                )
            self.assertEqual(code, 1)
            self.assertIn("choose a new run id", output)
            self.assertEqual(_filesystem_snapshot(run_root), planned_snapshot)
            process_mock.assert_not_called()

            observed_states: list[str] = []

            def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[list[str]]:
                observed_states.append(load_yaml(run_root / "status.yaml")["state"])
                _write_mock_tabular_scientific_outputs(kwargs)
                return subprocess.CompletedProcess(command, 0)

            with mock.patch("research_platform.core.cli.shutil.which", return_value="/bin/bash"):
                with mock.patch("research_platform.core.cli.subprocess.run", side_effect=fake_run) as process_mock:
                    execute_exit, _ = self._run_cli(execute_args, artifact_root)

            completed_manifest = load_yaml(run_root / "run-manifest.yaml")
            completed_status = load_yaml(run_root / "status.yaml")
            self.assertEqual(execute_exit, 0)
            self.assertEqual(observed_states, ["running"])
            process_mock.assert_called_once()
            self.assertEqual(completed_status["state"], "succeeded")
            self.assertEqual(completed_manifest["created_at"], original_created_at)
            self.assertEqual(completed_manifest["plan_identity"], original_identity)
            self.assertFalse(claim.exists())

            completed_snapshot = _filesystem_snapshot(run_root)
            with mock.patch(
                "research_platform.core.cli.subprocess.run",
                side_effect=AssertionError("a completed run must not execute twice"),
            ) as process_mock:
                code, output = self._run_cli_failure_for_workspace(
                    execute_args,
                    workspace_root=WORKSPACE_ROOT,
                    artifact_root=artifact_root,
                )
            self.assertEqual(code, 1)
            self.assertIn("choose a new run id", output)
            self.assertEqual(_filesystem_snapshot(run_root), completed_snapshot)
            process_mock.assert_not_called()

            status_snapshot = _filesystem_snapshot(run_root)
            status_exit, status_output = self._run_cli(["hpc", "status", "--run-id", run_id], artifact_root)
            self.assertEqual(status_exit, 0)
            self.assertEqual(json.loads(status_output)["state"], "succeeded")
            self.assertEqual(json.loads(status_output)["run_id"], run_id)
            self.assertEqual(_filesystem_snapshot(run_root), status_snapshot)

    def test_tabular_local_dry_run_can_transition_once_to_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            run_id = "reviewed-local-dry-run"
            base_args = [
                "run",
                "local",
                "preprocess",
                "tabular",
                "--project",
                "project-pilot-tabular",
                "--run-id",
                run_id,
            ]
            dry_exit, _ = self._run_cli([*base_args, "--dry-run"], artifact_root)
            run_root = artifact_root / "runs" / run_id
            original_manifest = load_yaml(run_root / "run-manifest.yaml")

            def fake_run(
                command: list[str],
                **kwargs: object,
            ) -> subprocess.CompletedProcess[list[str]]:
                _write_mock_tabular_scientific_outputs(kwargs)
                return subprocess.CompletedProcess(command, 0)

            with mock.patch("research_platform.core.cli.shutil.which", return_value="/bin/bash"):
                with mock.patch(
                    "research_platform.core.cli.subprocess.run",
                    side_effect=fake_run,
                ) as process_mock:
                    execute_exit, _ = self._run_cli([*base_args, "--execute"], artifact_root)

            self.assertEqual(dry_exit, 0)
            self.assertEqual(execute_exit, 0)
            process_mock.assert_called_once()
            completed_manifest = load_yaml(run_root / "run-manifest.yaml")
            self.assertEqual(completed_manifest["created_at"], original_manifest["created_at"])
            self.assertEqual(completed_manifest["plan_identity"], original_manifest["plan_identity"])
            self.assertEqual(load_yaml(run_root / "status.yaml")["state"], "succeeded")

    def test_tabular_fresh_execution_records_truthful_terminal_states(self) -> None:
        cases = (
            ("success", subprocess.CompletedProcess(["bash", "-s"], 0), 0, "succeeded", False),
            ("nonzero", subprocess.CompletedProcess(["bash", "-s"], 7), 1, "failed", False),
            ("interrupt", KeyboardInterrupt(), 130, "failed", True),
            ("launch-error", OSError("synthetic launch failure"), 1, "failed", False),
        )
        for label, result, expected_exit, expected_state, claim_retained in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp_dir:
                artifact_root = Path(tmp_dir) / "artifacts"
                run_id = f"fresh-{label}"
                args = [
                    "run",
                    "local",
                    "preprocess",
                    "tabular",
                    "--project",
                    "project-pilot-tabular",
                    "--run-id",
                    run_id,
                    "--execute",
                ]
                observed_states: list[str] = []

                def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[list[str]]:
                    observed_states.append(
                        load_yaml(artifact_root / "runs" / run_id / "status.yaml")["state"]
                    )
                    if isinstance(result, BaseException):
                        raise result
                    if result.returncode == 0:
                        _write_mock_tabular_scientific_outputs(kwargs)
                    return result

                with mock.patch("research_platform.core.cli.shutil.which", return_value="/bin/bash"):
                    with mock.patch("research_platform.core.cli.subprocess.run", side_effect=fake_run) as process_mock:
                        exit_code, _ = self._run_cli(args, artifact_root)

                self.assertEqual(exit_code, expected_exit)
                self.assertEqual(observed_states, ["running"])
                process_mock.assert_called_once()
                self.assertEqual(
                    load_yaml(artifact_root / "runs" / run_id / "status.yaml")["state"],
                    expected_state,
                )
                self.assertEqual(
                    (artifact_root / "runs" / f".{run_id}.claim").exists(),
                    claim_retained,
                )

        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            run_id = "fresh-missing-shell"
            args = [
                "run",
                "local",
                "preprocess",
                "tabular",
                "--project",
                "project-pilot-tabular",
                "--run-id",
                run_id,
                "--execute",
            ]
            with mock.patch("research_platform.core.cli.shutil.which", return_value=None):
                with mock.patch(
                    "research_platform.core.cli.subprocess.run",
                    side_effect=AssertionError("a missing executable must fail before launch"),
                ) as process_mock:
                    exit_code, _ = self._run_cli(args, artifact_root)
            self.assertEqual(exit_code, 1)
            process_mock.assert_not_called()
            self.assertEqual(load_yaml(artifact_root / "runs" / run_id / "status.yaml")["state"], "failed")
            self.assertFalse((artifact_root / "runs" / f".{run_id}.claim").exists())

    def test_tabular_terminal_status_write_failure_preserves_recovery_claim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            run_id = "terminal-status-write-failure"
            args = [
                "run",
                "local",
                "preprocess",
                "tabular",
                "--project",
                "project-pilot-tabular",
                "--run-id",
                run_id,
                "--execute",
            ]
            original_write_status = core_cli._write_tabular_terminal_status

            def fail_terminal_status(**kwargs: object) -> None:
                if kwargs["state"] == "running":
                    original_write_status(**kwargs)  # type: ignore[arg-type]
                    return
                raise OSError("synthetic terminal status write failure")

            def fake_run(
                command: list[str],
                **kwargs: object,
            ) -> subprocess.CompletedProcess[list[str]]:
                _write_mock_tabular_scientific_outputs(kwargs)
                return subprocess.CompletedProcess(command, 0)

            with mock.patch("research_platform.core.cli.shutil.which", return_value="/bin/bash"):
                with mock.patch(
                    "research_platform.core.cli.subprocess.run",
                    side_effect=fake_run,
                ) as process_mock:
                    with mock.patch(
                        "research_platform.core.cli._write_tabular_terminal_status",
                        side_effect=fail_terminal_status,
                    ):
                        exit_code, output = self._run_cli(args, artifact_root)

            self.assertEqual(exit_code, 1)
            self.assertIn("success-status persistence failed", output)
            process_mock.assert_called_once()
            run_root = artifact_root / "runs" / run_id
            self.assertEqual(load_yaml(run_root / "status.yaml")["state"], "running")
            self.assertTrue((artifact_root / "runs" / f".{run_id}.claim").is_dir())
            self.assertTrue((run_root / "outputs" / "transaction-manifest.json").is_file())

    def test_tabular_unsafe_run_ids_are_rejected_before_filesystem_writes(self) -> None:
        unsafe_ids = (
            "",
            "   ",
            ".",
            "..",
            "/absolute",
            "nested/path",
            "nested\\path",
            "../escape",
            "escape/../run",
            "bad\x00id",
            "bad\nid",
            ".hidden",
        )
        for run_id in unsafe_ids:
            with self.subTest(run_id=repr(run_id)), tempfile.TemporaryDirectory() as tmp_dir:
                artifact_root = Path(tmp_dir) / "artifacts"
                code, output = self._run_cli_failure_for_workspace(
                    [
                        "run",
                        "plan",
                        "preprocess",
                        "tabular",
                        "--project",
                        "project-pilot-tabular",
                        "--run-id",
                        run_id,
                    ],
                    workspace_root=WORKSPACE_ROOT,
                    artifact_root=artifact_root,
                )
                self.assertEqual(code, 1)
                self.assertIn("Run id", output)
                self.assertNotIn("Traceback", output)
                self.assertFalse((artifact_root / "runs").exists())
                self.assertFalse((Path(tmp_dir) / "escape").exists())

    def test_tabular_root_and_claim_admission_fail_closed_without_mutation(self) -> None:
        for entry_kind in ("file", "symlink", "directory"):
            with self.subTest(entry_kind=entry_kind), tempfile.TemporaryDirectory() as tmp_dir:
                artifact_root = Path(tmp_dir) / "artifacts"
                runs_root = artifact_root / "runs"
                runs_root.mkdir(parents=True)
                run_id = f"foreign-{entry_kind}"
                run_root = runs_root / run_id
                if entry_kind == "file":
                    run_root.write_bytes(b"foreign run sentinel\n")
                elif entry_kind == "symlink":
                    foreign = Path(tmp_dir) / "foreign-target"
                    foreign.mkdir()
                    (foreign / "sentinel").write_bytes(b"do not touch\n")
                    run_root.symlink_to(foreign, target_is_directory=True)
                else:
                    run_root.mkdir()
                    (run_root / "sentinel").write_bytes(b"foreign run sentinel\n")
                before = _filesystem_snapshot(run_root)
                with mock.patch(
                    "research_platform.core.cli.subprocess.run",
                    side_effect=AssertionError("unsafe roots must fail before launch"),
                ) as process_mock:
                    code, output = self._run_cli_failure_for_workspace(
                        [
                            "run",
                            "plan",
                            "preprocess",
                            "tabular",
                            "--project",
                            "project-pilot-tabular",
                            "--run-id",
                            run_id,
                        ],
                        workspace_root=WORKSPACE_ROOT,
                        artifact_root=artifact_root,
                    )
                self.assertEqual(code, 1)
                self.assertIn("choose a new run id", output)
                self.assertEqual(_filesystem_snapshot(run_root), before)
                process_mock.assert_not_called()

        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            runs_root = artifact_root / "runs"
            runs_root.mkdir(parents=True)
            run_id = "foreign-claim"
            claim = runs_root / f".{run_id}.claim"
            claim.mkdir()
            (claim / "owner-sentinel").write_bytes(b"foreign owner\n")
            before = _filesystem_snapshot(claim)
            code, output = self._run_cli_failure_for_workspace(
                [
                    "run",
                    "plan",
                    "preprocess",
                    "tabular",
                    "--project",
                    "project-pilot-tabular",
                    "--run-id",
                    run_id,
                ],
                workspace_root=WORKSPACE_ROOT,
                artifact_root=artifact_root,
            )
            self.assertEqual(code, 1)
            self.assertIn("execution claim", output)
            self.assertEqual(_filesystem_snapshot(claim), before)
            self.assertFalse((runs_root / run_id).exists())

    def test_tabular_state_and_control_file_rejections_preserve_existing_tree(self) -> None:
        rejected_states = (
            "running",
            "failed",
            "succeeded",
            "completed",
            "staged",
            "submitted",
            "stage-failed",
            "submit-failed",
            "cancel-requested",
            "cancelled",
            "unknown-state",
        )
        for state in rejected_states:
            with self.subTest(state=state), tempfile.TemporaryDirectory() as tmp_dir:
                artifact_root = Path(tmp_dir) / "artifacts"
                run_id = f"state-{state}"
                plan_args = [
                    "run",
                    "plan",
                    "preprocess",
                    "tabular",
                    "--project",
                    "project-pilot-tabular",
                    "--run-id",
                    run_id,
                ]
                self._run_cli(plan_args, artifact_root)
                run_root = artifact_root / "runs" / run_id
                status = load_yaml(run_root / "status.yaml")
                status["state"] = state
                write_yaml(run_root / "status.yaml", status)
                before = _filesystem_snapshot(run_root)
                with mock.patch(
                    "research_platform.core.cli.subprocess.run",
                    side_effect=AssertionError("a rejected state must not execute"),
                ) as process_mock:
                    code, output = self._run_cli_failure_for_workspace(
                        [
                            "run",
                            "local",
                            "preprocess",
                            "tabular",
                            "--project",
                            "project-pilot-tabular",
                            "--run-id",
                            run_id,
                            "--execute",
                        ],
                        workspace_root=WORKSPACE_ROOT,
                        artifact_root=artifact_root,
                    )
                self.assertEqual(code, 1)
                self.assertIn("choose a new run id", output)
                self.assertEqual(_filesystem_snapshot(run_root), before)
                process_mock.assert_not_called()

        def change_control_run_id(root: Path, name: str) -> None:
            path = root / name
            document = load_yaml(path)
            document["run_id"] = "different-run"
            write_yaml(path, document)

        control_mutations = (
            ("missing-manifest", lambda root: (root / "run-manifest.yaml").unlink()),
            ("missing-status", lambda root: (root / "status.yaml").unlink()),
            ("malformed-manifest", lambda root: (root / "run-manifest.yaml").write_text("[\n", encoding="utf-8")),
            ("malformed-status", lambda root: (root / "status.yaml").write_text("[\n", encoding="utf-8")),
            ("mismatched-manifest", lambda root: change_control_run_id(root, "run-manifest.yaml")),
            ("mismatched-status", lambda root: change_control_run_id(root, "status.yaml")),
        )
        for label, mutate in control_mutations:
            with self.subTest(control=label), tempfile.TemporaryDirectory() as tmp_dir:
                artifact_root = Path(tmp_dir) / "artifacts"
                run_id = f"controls-{label}"
                self._run_cli(
                    [
                        "run",
                        "plan",
                        "preprocess",
                        "tabular",
                        "--project",
                        "project-pilot-tabular",
                        "--run-id",
                        run_id,
                    ],
                    artifact_root,
                )
                run_root = artifact_root / "runs" / run_id
                mutate(run_root)
                before = _filesystem_snapshot(run_root)
                with mock.patch(
                    "research_platform.core.cli.subprocess.run",
                    side_effect=AssertionError("malformed controls must fail before launch"),
                ) as process_mock:
                    code, output = self._run_cli_failure_for_workspace(
                        [
                            "run",
                            "local",
                            "preprocess",
                            "tabular",
                            "--project",
                            "project-pilot-tabular",
                            "--run-id",
                            run_id,
                            "--execute",
                        ],
                        workspace_root=WORKSPACE_ROOT,
                        artifact_root=artifact_root,
                    )
                self.assertEqual(code, 1)
                self.assertIn("choose a new run id", output)
                self.assertEqual(_filesystem_snapshot(run_root), before)
                process_mock.assert_not_called()

    def test_tabular_unexpected_payload_and_modified_script_are_rejected_without_mutation(self) -> None:
        def add_output_residue(root: Path) -> None:
            (root / "outputs").mkdir()
            (root / "outputs" / "partial.tsv").write_bytes(b"partial\n")

        mutations = (
            ("unexpected", lambda root: (root / "unexpected.txt").write_bytes(b"foreign payload\n")),
            ("output-residue", add_output_residue),
            ("missing-script", lambda root: (root / "execute.sh").unlink()),
            ("script", lambda root: (root / "execute.sh").write_bytes(b"#!/bin/sh\nexit 99\n")),
        )
        for label, mutate in mutations:
            with self.subTest(mutation=label), tempfile.TemporaryDirectory() as tmp_dir:
                artifact_root = Path(tmp_dir) / "artifacts"
                run_id = f"modified-{label}"
                self._run_cli(
                    [
                        "run",
                        "plan",
                        "preprocess",
                        "tabular",
                        "--project",
                        "project-pilot-tabular",
                        "--run-id",
                        run_id,
                    ],
                    artifact_root,
                )
                run_root = artifact_root / "runs" / run_id
                mutate(run_root)
                before = _filesystem_snapshot(run_root)
                with mock.patch(
                    "research_platform.core.cli.subprocess.run",
                    side_effect=AssertionError("mutated plans must fail before launch"),
                ) as process_mock:
                    code, output = self._run_cli_failure_for_workspace(
                        [
                            "run",
                            "local",
                            "preprocess",
                            "tabular",
                            "--project",
                            "project-pilot-tabular",
                            "--run-id",
                            run_id,
                            "--execute",
                        ],
                        workspace_root=WORKSPACE_ROOT,
                        artifact_root=artifact_root,
                    )
                self.assertEqual(code, 1)
                self.assertIn("choose a new run id", output)
                self.assertEqual(_filesystem_snapshot(run_root), before)
                process_mock.assert_not_called()

    def test_tabular_reviewed_identity_rejects_configuration_and_workflow_drift(self) -> None:
        def configure_workspace(workspace_root: Path) -> tuple[Path, Path, Path, Path]:
            project_root = self._write_tabular_slurm_workspace(workspace_root)
            table_path = (
                workspace_root
                / "datasets"
                / "ds-tabular"
                / "derivatives"
                / "features"
                / "test-tabular"
                / "toy_features.tsv"
            )
            table_path.write_text(
                "record_id\tfeature_a\tfeature_b\tbinary_target\talternate_target\n"
                "record-001\t1\t2\t0\t1\n"
                "record-002\t2\t6\t1\t0\n"
                "record-003\t3\t4\t0\t0\n"
                "record-004\t4\t8\t1\t1\n",
                encoding="utf-8",
            )
            return (
                project_root / "config" / "models.yaml",
                project_root / "config" / "preprocessing.yaml",
                project_root / "manifests" / "batches" / "default.tsv",
                table_path,
            )

        def change_predictors(paths: tuple[Path, Path, Path, Path]) -> None:
            document = load_yaml(paths[0])
            document["models"]["default"]["feature_columns"] = ["feature_b"]
            write_yaml(paths[0], document)

        def change_split(paths: tuple[Path, Path, Path, Path]) -> None:
            document = load_yaml(paths[1])
            document["preprocessing"]["split_seed"] = 99
            write_yaml(paths[1], document)

        def change_model(paths: tuple[Path, Path, Path, Path]) -> None:
            document = load_yaml(paths[0])
            document["models"]["default"]["learning_rate"] = 0.125
            write_yaml(paths[0], document)

        def change_batch(paths: tuple[Path, Path, Path, Path]) -> None:
            paths[2].write_text(
                "feature_table\ttarget_column\n"
                "test-tabular/toy_features.tsv\talternate_target\n",
                encoding="utf-8",
            )

        def change_table(paths: tuple[Path, Path, Path, Path]) -> None:
            paths[3].write_bytes(paths[3].read_bytes().replace(b"record-001\t1", b"record-001\t9"))

        drift_cases = (
            ("predictors", "preprocess", "preprocess", change_predictors),
            ("split", "preprocess", "preprocess", change_split),
            ("model", "train", "train", change_model),
            ("batch", "preprocess", "preprocess", change_batch),
            ("input-table", "preprocess", "preprocess", change_table),
            ("workflow", "preprocess", "train", lambda _: None),
        )
        for label, planned_action, requested_action, mutate in drift_cases:
            with self.subTest(drift=label), tempfile.TemporaryDirectory() as tmp_dir:
                workspace_root = Path(tmp_dir) / "workspace"
                artifact_root = workspace_root / "artifacts"
                paths = configure_workspace(workspace_root)
                run_id = f"drift-{label}"
                plan_args = [
                    "run",
                    "plan",
                    planned_action,
                    "tabular" if planned_action == "preprocess" else "model",
                    "--project",
                    "test-tabular",
                    "--run-id",
                    run_id,
                ]
                self._run_cli_for_workspace(
                    plan_args,
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                )
                run_root = artifact_root / "runs" / run_id
                mutate(paths)
                before = _filesystem_snapshot(run_root)
                with mock.patch(
                    "research_platform.core.cli.subprocess.run",
                    side_effect=AssertionError("identity drift must fail before launch"),
                ) as process_mock:
                    code, output = self._run_cli_failure_for_workspace(
                        [
                            "run",
                            "local",
                            requested_action,
                            "tabular" if requested_action == "preprocess" else "model",
                            "--project",
                            "test-tabular",
                            "--run-id",
                            run_id,
                            "--execute",
                        ],
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                    )
                self.assertEqual(code, 1)
                self.assertIn("choose a new run id", output)
                self.assertEqual(_filesystem_snapshot(run_root), before)
                process_mock.assert_not_called()

    def test_tabular_analysis_and_evaluation_input_drift_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_tabular_slurm_workspace(workspace_root)
            analysis_dir = project_root / "config" / "analysis"
            analysis_dir.mkdir(parents=True)
            analysis_path = analysis_dir / "feature_correlation.yaml"
            write_yaml(
                analysis_path,
                {
                    "analysis": {
                        "kind": "correlation",
                        "input_table": "datasets/ds-tabular/derivatives/features/test-tabular/toy_features.tsv",
                        "method": "pearson",
                        "x": "feature_a",
                        "y": "binary_target",
                    }
                },
            )
            run_id = "analysis-drift"
            self._run_cli_for_workspace(
                [
                    "run",
                    "plan",
                    "analysis",
                    "tabular",
                    "--project",
                    "test-tabular",
                    "--analysis",
                    "feature_correlation",
                    "--run-id",
                    run_id,
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            analysis_document = load_yaml(analysis_path)
            analysis_document["analysis"]["method"] = "spearman"
            write_yaml(analysis_path, analysis_document)
            run_root = artifact_root / "runs" / run_id
            before = _filesystem_snapshot(run_root)
            with mock.patch(
                "research_platform.core.cli.subprocess.run",
                side_effect=AssertionError("analysis drift must fail before launch"),
            ) as process_mock:
                code, output = self._run_cli_failure_for_workspace(
                    [
                        "run",
                        "local",
                        "analysis",
                        "tabular",
                        "--project",
                        "test-tabular",
                        "--analysis",
                        "feature_correlation",
                        "--run-id",
                        run_id,
                        "--execute",
                    ],
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                )
            self.assertEqual(code, 1)
            self.assertIn("choose a new run id", output)
            self.assertEqual(_filesystem_snapshot(run_root), before)
            process_mock.assert_not_called()

        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            self._write_tabular_slurm_workspace(workspace_root)
            for source_run in ("source-a", "source-b"):
                self._run_cli_for_workspace(
                    [
                        "run",
                        "plan",
                        "train",
                        "model",
                        "--project",
                        "test-tabular",
                        "--run-id",
                        source_run,
                    ],
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                )
                source_execute_exit, _ = self._execute_mocked_tabular_success(
                    [
                        "run",
                        "local",
                        "train",
                        "model",
                        "--project",
                        "test-tabular",
                        "--run-id",
                        source_run,
                        "--execute",
                    ],
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                )
                self.assertEqual(source_execute_exit, 0)
            run_id = "evaluation-drift"
            self._run_cli_for_workspace(
                [
                    "run",
                    "plan",
                    "evaluate",
                    "model",
                    "--project",
                    "test-tabular",
                    "--input-run",
                    "source-a",
                    "--run-id",
                    run_id,
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            run_root = artifact_root / "runs" / run_id
            before = _filesystem_snapshot(run_root)
            with mock.patch(
                "research_platform.core.cli.subprocess.run",
                side_effect=AssertionError("input-run drift must fail before launch"),
            ) as process_mock:
                code, output = self._run_cli_failure_for_workspace(
                    [
                        "run",
                        "local",
                        "evaluate",
                        "model",
                        "--project",
                        "test-tabular",
                        "--input-run",
                        "source-b",
                        "--run-id",
                        run_id,
                        "--execute",
                    ],
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                )
            self.assertEqual(code, 1)
            self.assertIn("choose a new run id", output)
            self.assertEqual(_filesystem_snapshot(run_root), before)
            process_mock.assert_not_called()

    def test_tabular_train_evaluate_and_analysis_reviewed_plans_execute_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_tabular_slurm_workspace(workspace_root)
            analysis_dir = project_root / "config" / "analysis"
            analysis_dir.mkdir(parents=True)
            write_yaml(
                analysis_dir / "feature_correlation.yaml",
                {
                    "analysis": {
                        "kind": "correlation",
                        "input_table": "datasets/ds-tabular/derivatives/features/test-tabular/toy_features.tsv",
                        "method": "pearson",
                        "x": "feature_a",
                        "y": "binary_target",
                    }
                },
            )
            self._run_cli_for_workspace(
                [
                    "run",
                    "plan",
                    "train",
                    "model",
                    "--project",
                    "test-tabular",
                    "--run-id",
                    "source-train",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            source_execute_exit, _ = self._execute_mocked_tabular_success(
                [
                    "run",
                    "local",
                    "train",
                    "model",
                    "--project",
                    "test-tabular",
                    "--run-id",
                    "source-train",
                    "--execute",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            self.assertEqual(source_execute_exit, 0)
            cases = (
                (
                    "train-reviewed",
                    ["train", "model"],
                    [],
                ),
                (
                    "evaluate-reviewed",
                    ["evaluate", "model"],
                    ["--input-run", "source-train"],
                ),
                (
                    "analysis-reviewed",
                    ["analysis", "tabular"],
                    ["--analysis", "feature_correlation"],
                ),
            )
            for run_id, action_target, extra_args in cases:
                with self.subTest(run_id=run_id):
                    common = [
                        *action_target,
                        "--project",
                        "test-tabular",
                        *extra_args,
                        "--run-id",
                        run_id,
                    ]
                    plan_exit, _ = self._run_cli_for_workspace(
                        ["run", "plan", *common],
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                    )
                    run_root = artifact_root / "runs" / run_id
                    original_manifest = load_yaml(run_root / "run-manifest.yaml")

                    def fake_run(
                        command: list[str],
                        **kwargs: object,
                    ) -> subprocess.CompletedProcess[list[str]]:
                        _write_mock_tabular_scientific_outputs(kwargs)
                        return subprocess.CompletedProcess(command, 0)

                    with mock.patch("research_platform.core.cli.shutil.which", return_value="/bin/bash"):
                        with mock.patch(
                            "research_platform.core.cli.subprocess.run",
                            side_effect=fake_run,
                        ) as process_mock:
                            execute_exit, _ = self._run_cli_for_workspace(
                                ["run", "local", *common, "--execute"],
                                workspace_root=workspace_root,
                                artifact_root=artifact_root,
                            )
                    self.assertEqual(plan_exit, 0)
                    self.assertEqual(execute_exit, 0)
                    process_mock.assert_called_once()
                    self.assertEqual(load_yaml(run_root / "status.yaml")["state"], "succeeded")
                    completed_manifest = load_yaml(run_root / "run-manifest.yaml")
                    self.assertEqual(completed_manifest["plan_identity"], original_manifest["plan_identity"])
                    self.assertEqual(completed_manifest["created_at"], original_manifest["created_at"])

    def test_tabular_execution_claim_allows_exactly_one_concurrent_owner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            run_id = "concurrent-reviewed"
            plan_args = [
                "run",
                "plan",
                "preprocess",
                "tabular",
                "--project",
                "project-pilot-tabular",
                "--run-id",
                run_id,
            ]
            execute_args = [
                "run",
                "local",
                "preprocess",
                "tabular",
                "--project",
                "project-pilot-tabular",
                "--run-id",
                run_id,
                "--execute",
            ]
            self._run_cli(plan_args, artifact_root)
            run_root = artifact_root / "runs" / run_id
            entered = threading.Event()
            release = threading.Event()
            outcomes: list[object] = []
            outcome_lock = threading.Lock()

            def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[list[str]]:
                self.assertEqual(load_yaml(run_root / "status.yaml")["state"], "running")
                entered.set()
                self.assertTrue(release.wait(timeout=10))
                _write_mock_tabular_scientific_outputs(kwargs)
                return subprocess.CompletedProcess(command, 0)

            def worker() -> None:
                try:
                    outcome: object = main(execute_args)
                except SystemExit as exc:
                    outcome = exc.code
                with outcome_lock:
                    outcomes.append(outcome)

            env = {
                "RESEARCH_PLATFORM_ROOT": str(WORKSPACE_ROOT),
                "ARTIFACTS_ROOT": str(artifact_root),
                "RP_HPC_HOST": "example-hpc",
                "RP_REMOTE_WORKSPACE_ROOT": "remote/workspace",
                "RP_REMOTE_ARTIFACTS_ROOT": "remote/workspace/artifacts",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                with mock.patch("research_platform.core.cli.shutil.which", return_value="/bin/bash"):
                    with mock.patch("research_platform.core.cli.subprocess.run", side_effect=fake_run) as process_mock:
                        with mock.patch("builtins.print"):
                            owner = threading.Thread(target=worker)
                            contender = threading.Thread(target=worker)
                            owner.start()
                            self.assertTrue(entered.wait(timeout=10))
                            contender.start()
                            contender.join(timeout=10)
                            self.assertFalse(contender.is_alive())
                            release.set()
                            owner.join(timeout=10)
                            self.assertFalse(owner.is_alive())

            self.assertEqual(process_mock.call_count, 1)
            self.assertEqual(sum(outcome == 0 for outcome in outcomes), 1)
            self.assertEqual(len(outcomes), 2)
            self.assertTrue(any(isinstance(outcome, str) and "execution claim" in outcome for outcome in outcomes))
            self.assertEqual(load_yaml(run_root / "status.yaml")["state"], "succeeded")
            self.assertFalse((artifact_root / "runs" / f".{run_id}.claim").exists())

    def test_tabular_project_drift_and_stale_claim_are_rejected_without_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_tabular_slurm_workspace(workspace_root)
            run_id = "project-drift"
            common = [
                "preprocess",
                "tabular",
                "--project",
                "test-tabular",
                "--run-id",
                run_id,
            ]
            self._run_cli_for_workspace(
                ["run", "plan", *common],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            write_yaml(project_root / "project.yaml", {"name": "changed-project", "version": "0.1.0"})
            run_root = artifact_root / "runs" / run_id
            before = _filesystem_snapshot(run_root)
            with mock.patch(
                "research_platform.core.cli.subprocess.run",
                side_effect=AssertionError("project drift must fail before launch"),
            ) as process_mock:
                code, output = self._run_cli_failure_for_workspace(
                    ["run", "local", *common, "--execute"],
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                )
            self.assertEqual(code, 1)
            self.assertIn("choose a new run id", output)
            self.assertEqual(_filesystem_snapshot(run_root), before)
            process_mock.assert_not_called()

        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            run_id = "stale-claim"
            common = [
                "preprocess",
                "tabular",
                "--project",
                "project-pilot-tabular",
                "--run-id",
                run_id,
            ]
            self._run_cli(["run", "plan", *common], artifact_root)
            run_root = artifact_root / "runs" / run_id
            claim = artifact_root / "runs" / f".{run_id}.claim"
            claim.mkdir()
            (claim / "recovery-evidence").write_bytes(b"foreign stale claim\n")
            root_before = _filesystem_snapshot(run_root)
            claim_before = _filesystem_snapshot(claim)
            with mock.patch(
                "research_platform.core.cli.subprocess.run",
                side_effect=AssertionError("a stale claim must fail before launch"),
            ) as process_mock:
                code, output = self._run_cli_failure_for_workspace(
                    ["run", "local", *common, "--execute"],
                    workspace_root=WORKSPACE_ROOT,
                    artifact_root=artifact_root,
                )
            self.assertEqual(code, 1)
            self.assertIn("execution claim", output)
            self.assertEqual(_filesystem_snapshot(run_root), root_before)
            self.assertEqual(_filesystem_snapshot(claim), claim_before)
            process_mock.assert_not_called()

    def test_tabular_and_bids_workflows_cannot_overwrite_each_other(self) -> None:
        cases = (
            (
                ["run", "plan", "preprocess", "tabular", "--project", "project-pilot-tabular"],
                ["run", "plan", "preprocess", "bids", "--project", "project-pilot-bids"],
            ),
            (
                ["run", "plan", "preprocess", "bids", "--project", "project-pilot-bids"],
                ["run", "plan", "preprocess", "tabular", "--project", "project-pilot-tabular"],
            ),
        )
        for index, (owner_args, contender_args) in enumerate(cases):
            with self.subTest(direction=index), tempfile.TemporaryDirectory() as tmp_dir:
                artifact_root = Path(tmp_dir) / "artifacts"
                run_id = f"shared-owner-{index}"
                owner_exit, _ = self._run_cli([*owner_args, "--run-id", run_id], artifact_root)
                run_root = artifact_root / "runs" / run_id
                before = _filesystem_snapshot(run_root)
                with mock.patch(
                    "research_platform.core.cli.subprocess.run",
                    side_effect=AssertionError("cross-owner reuse must not launch"),
                ) as process_mock:
                    code, output = self._run_cli_failure_for_workspace(
                        [*contender_args, "--run-id", run_id],
                        workspace_root=WORKSPACE_ROOT,
                        artifact_root=artifact_root,
                    )
                self.assertEqual(owner_exit, 0)
                self.assertEqual(code, 1)
                self.assertIn("choose a new run id", output)
                self.assertEqual(_filesystem_snapshot(run_root), before)
                process_mock.assert_not_called()

    def test_tabular_slurm_plans_are_one_shot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            self._write_tabular_slurm_workspace(workspace_root)
            args = [
                "run",
                "slurm",
                "train",
                "model",
                "--project",
                "test-tabular",
                "--run-id",
                "one-shot-slurm",
            ]
            plan_exit, _ = self._run_cli_for_workspace(
                args,
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            run_root = artifact_root / "runs" / "one-shot-slurm"
            before = _filesystem_snapshot(run_root)
            code, output = self._run_cli_failure_for_workspace(
                args,
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            self.assertEqual(plan_exit, 0)
            self.assertEqual(code, 1)
            self.assertIn("choose a new run id", output)
            self.assertEqual(_filesystem_snapshot(run_root), before)

    def test_remote_tabular_analysis_plan_transitions_once_to_mocked_submit(self) -> None:
        def submit_result(plan):
            return _successful_submit(plan, "24680")

        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_tabular_slurm_workspace(workspace_root)
            analysis_dir = project_root / "config" / "analysis"
            analysis_dir.mkdir(parents=True)
            write_yaml(
                analysis_dir / "feature_correlation.yaml",
                {
                    "analysis": {
                        "kind": "correlation",
                        "input_table": "datasets/ds-tabular/derivatives/features/test-tabular/toy_features.tsv",
                        "method": "pearson",
                        "x": "feature_a",
                        "y": "binary_target",
                    }
                },
            )
            args = [
                "run",
                "submit",
                "analysis",
                "tabular",
                "--project",
                "test-tabular",
                "--analysis",
                "feature_correlation",
                "--run-id",
                "remote-reviewed",
            ]
            with mock.patch("research_platform.core.cli.execute_stage_plan") as stage_mock:
                with mock.patch("research_platform.core.cli.execute_submit_plan") as submit_mock:
                    plan_exit, _ = self._run_cli_for_workspace(
                        args,
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                        extra_env=SLURM_ROOTS,
                    )
            stage_mock.assert_not_called()
            submit_mock.assert_not_called()
            run_root = artifact_root / "runs" / "remote-reviewed"
            original_manifest = load_yaml(run_root / "run-manifest.yaml")

            planned_snapshot = _filesystem_snapshot(run_root)
            with mock.patch("research_platform.core.cli.execute_stage_plan") as stage_mock:
                with mock.patch("research_platform.core.cli.execute_submit_plan") as submit_mock:
                    code, output = self._run_cli_failure_for_workspace(
                        args,
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                        extra_env=SLURM_ROOTS,
                    )
            self.assertEqual(code, 1)
            self.assertIn("choose a new run id", output)
            self.assertEqual(_filesystem_snapshot(run_root), planned_snapshot)
            stage_mock.assert_not_called()
            submit_mock.assert_not_called()

            with mock.patch(
                "research_platform.core.cli.execute_stage_plan", side_effect=_successful_stage
            ) as stage_mock:
                with mock.patch(
                    "research_platform.core.cli.execute_submit_plan", side_effect=submit_result
                ) as submit_mock:
                    execute_exit, _ = self._run_cli_for_workspace(
                        [*args, "--execute"],
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                        extra_env=SLURM_ROOTS,
                    )

            self.assertEqual(plan_exit, 0)
            self.assertEqual(execute_exit, 0)
            stage_mock.assert_called_once()
            submit_mock.assert_called_once()
            completed_manifest = load_yaml(run_root / "run-manifest.yaml")
            self.assertEqual(completed_manifest["created_at"], original_manifest["created_at"])
            self.assertEqual(completed_manifest["plan_identity"], original_manifest["plan_identity"])
            status = load_yaml(run_root / "status.yaml")
            self.assertEqual(status["state"], "submitted")
            self.assertEqual(str(status["job_id"]), "24680")
            self.assertFalse((artifact_root / "runs" / ".remote-reviewed.claim").exists())

            before = _filesystem_snapshot(run_root)
            with mock.patch("research_platform.core.cli.execute_stage_plan") as stage_mock:
                with mock.patch("research_platform.core.cli.execute_submit_plan") as submit_mock:
                    code, output = self._run_cli_failure_for_workspace(
                        [*args, "--execute"],
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                        extra_env=SLURM_ROOTS,
                    )
            self.assertEqual(code, 1)
            self.assertIn("choose a new run id", output)
            self.assertEqual(_filesystem_snapshot(run_root), before)
            stage_mock.assert_not_called()
            submit_mock.assert_not_called()

    def test_remote_tabular_analysis_rejects_modified_reviewed_stage_material(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_tabular_slurm_workspace(workspace_root)
            analysis_dir = project_root / "config" / "analysis"
            analysis_dir.mkdir(parents=True)
            write_yaml(
                analysis_dir / "feature_correlation.yaml",
                {
                    "analysis": {
                        "kind": "correlation",
                        "input_table": "datasets/ds-tabular/derivatives/features/test-tabular/toy_features.tsv",
                        "method": "pearson",
                        "x": "feature_a",
                        "y": "binary_target",
                    }
                },
            )
            args = [
                "run",
                "submit",
                "analysis",
                "tabular",
                "--project",
                "test-tabular",
                "--analysis",
                "feature_correlation",
                "--run-id",
                "remote-stage-drift",
            ]
            self._run_cli_for_workspace(
                args,
                workspace_root=workspace_root,
                artifact_root=artifact_root,
                extra_env=SLURM_ROOTS,
            )
            run_root = artifact_root / "runs" / "remote-stage-drift"
            staged_file = next(
                path for path in sorted((run_root / "hpc" / "stage").rglob("*")) if path.is_file()
            )
            staged_file.write_bytes(staged_file.read_bytes() + b"\n# unexpected drift\n")
            before = _filesystem_snapshot(run_root)
            with mock.patch("research_platform.core.cli.execute_stage_plan") as stage_mock:
                with mock.patch("research_platform.core.cli.execute_submit_plan") as submit_mock:
                    code, output = self._run_cli_failure_for_workspace(
                        [*args, "--execute"],
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                        extra_env=SLURM_ROOTS,
                    )
            self.assertEqual(code, 1)
            self.assertIn("choose a new run id", output)
            self.assertEqual(_filesystem_snapshot(run_root), before)
            stage_mock.assert_not_called()
            submit_mock.assert_not_called()

    def test_remote_tabular_analysis_requires_reviewed_submission_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / "workspace"
            artifact_root = workspace_root / "artifacts"
            project_root = self._write_tabular_slurm_workspace(workspace_root)
            analysis_dir = project_root / "config" / "analysis"
            analysis_dir.mkdir(parents=True)
            write_yaml(
                analysis_dir / "feature_correlation.yaml",
                {
                    "analysis": {
                        "kind": "correlation",
                        "input_table": "datasets/ds-tabular/derivatives/features/test-tabular/toy_features.tsv",
                        "method": "pearson",
                        "x": "feature_a",
                        "y": "binary_target",
                    }
                },
            )
            args = [
                "run",
                "submit",
                "analysis",
                "tabular",
                "--project",
                "test-tabular",
                "--analysis",
                "feature_correlation",
                "--run-id",
                "remote-missing-submission-identity",
            ]
            self._run_cli_for_workspace(
                args,
                workspace_root=workspace_root,
                artifact_root=artifact_root,
                extra_env=SLURM_ROOTS,
            )
            run_root = artifact_root / "runs" / "remote-missing-submission-identity"
            manifest = load_yaml(run_root / "run-manifest.yaml")
            manifest.pop("submission_identity")
            write_yaml(run_root / "run-manifest.yaml", manifest)
            before = _filesystem_snapshot(run_root)

            with mock.patch("research_platform.core.cli.execute_stage_plan") as stage_mock:
                with mock.patch("research_platform.core.cli.execute_submit_plan") as submit_mock:
                    code, output = self._run_cli_failure_for_workspace(
                        [*args, "--execute"],
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                        extra_env=SLURM_ROOTS,
                    )

            self.assertEqual(code, 1)
            self.assertIn("reviewed remote submission identity is incomplete", output)
            self.assertEqual(_filesystem_snapshot(run_root), before)
            stage_mock.assert_not_called()
            submit_mock.assert_not_called()

    def test_bids_submit_preserves_existing_plan_to_execute_transition(self) -> None:
        def submit_result(plan):
            return _successful_submit(plan, "13579")

        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_root = Path(tmp_dir) / "artifacts"
            args = [
                "run",
                "submit",
                "preprocess",
                "bids",
                "--project",
                "project-pilot-bids",
                "--run-id",
                "bids-reviewed-submit",
            ]
            with mock.patch("research_platform.core.cli.execute_stage_plan") as stage_mock:
                with mock.patch("research_platform.core.cli.execute_submit_plan") as submit_mock:
                    plan_exit, _ = self._run_cli(args, artifact_root, extra_env=SLURM_ROOTS)
            stage_mock.assert_not_called()
            submit_mock.assert_not_called()
            with mock.patch(
                "research_platform.core.cli.execute_stage_plan", side_effect=_successful_stage
            ) as stage_mock:
                with mock.patch(
                    "research_platform.core.cli.execute_submit_plan", side_effect=submit_result
                ) as submit_mock:
                    execute_exit, _ = self._run_cli([*args, "--execute"], artifact_root, extra_env=SLURM_ROOTS)
            self.assertEqual(plan_exit, 0)
            self.assertEqual(execute_exit, 0)
            stage_mock.assert_called_once()
            submit_mock.assert_called_once()
            status = load_yaml(artifact_root / "runs" / "bids-reviewed-submit" / "status.yaml")
            self.assertEqual(status["state"], "submitted")
            self.assertEqual(str(status["job_id"]), "13579")


if __name__ == "__main__":
    unittest.main()
