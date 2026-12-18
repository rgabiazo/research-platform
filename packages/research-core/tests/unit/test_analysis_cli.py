from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

CORE_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
HPC_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-hpc"
NEURO_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-neuro"
sys.path.insert(0, str(CORE_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(HPC_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(NEURO_PACKAGE_ROOT / "src"))

from research_platform.core import bids_batches
from research_platform.core.cli import main
from research_platform.core.config import (
    dump_yaml,
    load_project_bundle,
    load_yaml,
    resolve_analysis_external_input_root_declarations,
    validate_project_bundle,
    write_yaml,
)
from research_platform.core.paths import run_path, workspace_paths


def _successful_submit(plan, job="123"):
    return {"command": plan["submit_command"], "returncode": 0, "stdout": job + "\n", "stderr": "",
            "ok": True, "job_id": job, "cluster": ""}


def _successful_stage(plan):
    commands = [*plan["prepare_commands"], *(entry["command"] for entry in plan["push_commands"])]
    return {"ok": True, "returncode": 0, "commands": [{"command": argv, "returncode": 0} for argv in commands]}


class AnalysisCliTests(unittest.TestCase):
    def _run_cli_for_workspace(
        self,
        args: list[str],
        *,
        workspace_root: Path,
        artifact_root: Path,
        extra_env: dict[str, str | None] | None = None,
    ) -> tuple[int, str]:
        env = {
            "RESEARCH_PLATFORM_ROOT": str(workspace_root),
            "ARTIFACTS_ROOT": str(artifact_root),
            "RP_HPC_HOST": "example-hpc",
            "RP_REMOTE_WORKSPACE_ROOT": "/remote/workspace",
            "RP_REMOTE_ARTIFACTS_ROOT": "/remote/workspace/artifacts",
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

    def _run_cli_for_workspace_system_exit(
        self,
        args: list[str],
        *,
        workspace_root: Path,
        artifact_root: Path,
        extra_env: dict[str, str | None] | None = None,
    ) -> str:
        env = {
            "RESEARCH_PLATFORM_ROOT": str(workspace_root),
            "ARTIFACTS_ROOT": str(artifact_root),
            "RP_HPC_HOST": "example-hpc",
            "RP_REMOTE_WORKSPACE_ROOT": "/remote/workspace",
            "RP_REMOTE_ARTIFACTS_ROOT": "/remote/workspace/artifacts",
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

    def _write_analysis_workspace(self, workspace_root: Path, *, workspace_hpc: dict[str, object] | None = None) -> None:
        pipeline_root = workspace_root / "pipelines" / "analysis-bids"
        for path in (
            pipeline_root / "config",
            pipeline_root / "profiles" / "local",
            pipeline_root / "profiles" / "slurm",
            workspace_root / "ops" / "sync" / "rsync",
            workspace_root / "ops" / "slurm" / "job_templates",
        ):
            path.mkdir(parents=True, exist_ok=True)
        (workspace_root / "ops/sync/rsync/exclude.txt").write_text(".git/\n")
        (workspace_root / "ops/sync/rsync/exclude.common.txt").write_text("tests/\n")
        (workspace_root / "ops/sync/rsync/exclude.neuro-bids.txt").write_text("derivatives/\n")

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
                    "default_target": "bids_analysis",
                    "rule_name": "bids_analysis",
                    "execution_rule_name": "bids_analysis_unit",
                },
                "planner": {
                    "outputs": {
                        "runtime_plan_filename": "fsl-feat-plan.json",
                        "command_script_filename": "run-fsl-feat.sh",
                        "completion_marker_filename": "fsl-feat-complete.txt",
                        "output_data_dirname": "fsl_feat",
                    }
                },
            },
        )
        write_yaml(pipeline_root / "profiles" / "local" / "config.yaml", {"executor": "local", "jobs": 1})
        write_yaml(pipeline_root / "profiles" / "slurm" / "config.yaml", {"executor": "slurm", "jobs": 10})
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
                    "{{ command }}",
                    "",
                ]
            ),
            encoding="utf-8",
        )

    def _configure_external_analysis_inputs(
        self,
        *,
        project_root: Path,
        ev_env_name: str,
        remote_ev_env_name: str,
    ) -> None:
        analysis_path = project_root / "config" / "analysis.yaml"
        document = load_yaml(analysis_path)
        analysis = document["analysis"]
        analysis["external_input_roots"] = {
            "evs": {
                "local_root": f"${{{ev_env_name}:-}}",
                "remote_root": f"${{{remote_ev_env_name}:-}}",
                "sync_enabled": True,
            },
            "feat_confounds": {
                "local_root": f"${{{ev_env_name}:-}}",
                "remote_root": f"${{{remote_ev_env_name}:-}}",
                "sync_enabled": True,
            },
        }
        analysis["inputs"]["confounds"] = {
            "required": True,
            "root_ref": "feat_confounds",
            "patterns": [
                "{input_root}/{subject_dir}/{session_dir}/func/{bids_base}_desc-confounds_noGSR.txt",
                "{input_root}/{subject_dir}/func/{bids_base}_desc-confounds_noGSR.txt",
            ],
        }
        analysis["inputs"]["evs"] = {
            "required": True,
            "root_ref": "evs",
            "patterns": [
                "{input_root}/{subject_dir}/{session_dir}/func/{bids_base}_desc-{ev_name}_events.txt",
                "{input_root}/{subject_dir}/func/{bids_base}_desc-{ev_name}_events.txt",
            ],
        }
        write_yaml(analysis_path, document)

    def test_project_init_bids_analysis_scaffolds_valid_project(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_analysis_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "fmriprep"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)

            exit_code, output = self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-analysis",
                    "--project",
                    "project-new-analysis",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "feat",
                    "--task-id",
                    "rest",
                    "--remote-study-root",
                    "/remote/studies/demo",
                    "--remote-derivative-root",
                    "/remote/studies/demo/derivatives/fmriprep",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            bundle = load_project_bundle("project-new-analysis", workspace_root)
            errors = validate_project_bundle(bundle, root=workspace_root)
            compute_path = workspace_root / "project" / "project-new-analysis" / "config" / "compute.yaml"
            compute_text = compute_path.read_text(encoding="utf-8")
            compute_bundle = bundle["compute"]["compute"]

        self.assertEqual(exit_code, 0)
        self.assertEqual(errors, [])
        self.assertIn("Initialized BIDS analysis project: project-new-analysis", output)
        self.assertIn(
            "rp run submit analysis bids --project project-new-analysis --stage first_level "
            "--run-id project-new-analysis-submit --execute", output,
        )
        self.assertIn("project/project-new-analysis/config/analysis.yaml", output)
        self.assertIn(
            "project/project-new-analysis/config/analysis/models/task_glm.yaml",
            output,
        )
        self.assertEqual(bundle["dataset"]["dataset"]["remote_bids_root"], "/remote/studies/demo")
        self.assertEqual(
            bundle["dataset"]["dataset"]["remote_input_derivative_root"],
            "/remote/studies/demo/derivatives/fmriprep",
        )
        self.assertEqual(bundle["analysis"]["analysis"]["defaults"]["tool"], "feat")
        self.assertEqual(bundle["analysis"]["analysis"]["stages"]["first_level"]["default_batch"], "feat_first_level")
        self.assertEqual(bundle["analysis"]["analysis"]["stages"]["first_level"]["settings"]["norm"], 0)
        self.assertEqual(
            bundle["analysis"]["analysis"]["stages"]["first_level"]["validation"]["empty_ev_policy"],
            "as_zero",
        )
        self.assertEqual(
            compute_bundle["tool_profiles"]["fsl"]["local"]["environment"]["FSLOUTPUTTYPE"],
            "NIFTI_GZ",
        )
        self.assertEqual(compute_bundle["tool_profiles"]["fsl"]["local"]["execution_backend"], "native")
        self.assertEqual(compute_bundle["tool_profiles"]["fsl"]["slurm"]["execution_backend"], "apptainer")
        self.assertTrue(compute_bundle["tool_profiles"]["fsl"]["slurm"]["container"]["enabled"])
        self.assertNotIn("modules", compute_bundle["tool_profiles"]["fsl"]["slurm"])
        self.assertNotIn("pre_activate_commands", compute_bundle["tool_profiles"]["fsl"]["slurm"])
        self.assertEqual(
            compute_bundle["slurm"]["pre_activate_commands"],
            ['[ -n "$SCRATCH" ] || { echo "ERROR: SCRATCH is not set on the remote node." >&2; exit 1; }'],
        )
        self.assertEqual(
            compute_bundle["slurm"]["prepare_directories"],
            ["$APPTAINER_CACHEDIR", "$APPTAINER_TMPDIR", "$TMPDIR"],
        )
        self.assertEqual(compute_bundle["slurm"]["environment"]["APPTAINER_CACHEDIR"], "$SCRATCH/apptainer-cache")
        self.assertIn("${RP_FSL_CONTAINER_IMAGE:-docker://vnmd/fsl_6.0.7.4:latest}", compute_text)
        self.assertIn("${RP_FSL_CONTAINER_IMAGE_NAME:-fsl_6.0.7.4.sif}", compute_text)
        self.assertIn("${RP_REMOTE_CONTAINER_ROOT:-$SCRATCH/containers/fsl}", compute_text)
        self.assertNotIn(str(study_root), compute_text)
        self.assertNotIn("/remote/studies/demo", compute_text)
        self.assertNotIn("StdEnv/2023", compute_text)

    def test_project_init_bids_analysis_auto_template_generates_fmripost_aroma_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_analysis_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "fmripost_aroma"
            events_root = workspace_root / "external" / "events"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)
            events_root.mkdir(parents=True, exist_ok=True)

            exit_code, output = self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-analysis",
                    "--project",
                    "project-aroma-analysis",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "feat",
                    "--events-root",
                    str(events_root),
                    "--remote-events-root",
                    "/remote/study/derivatives/evs",
                    "--remote-study-root",
                    "/remote/study",
                    "--remote-derivative-root",
                    "/remote/study/derivatives/fmripost_aroma",
                    "--task-id",
                    "exampletask",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            bundle = load_project_bundle("project-aroma-analysis", workspace_root)
            errors = validate_project_bundle(bundle, root=workspace_root)
            analysis = bundle["analysis"]["analysis"]

        self.assertEqual(exit_code, 0)
        self.assertEqual(errors, [])
        self.assertIn("Template: fmripost-aroma-first-level", output)
        self.assertEqual(analysis["scaffold"]["template"], "fmripost-aroma-first-level")
        self.assertEqual(analysis["external_input_roots"]["evs"]["local_root"], str(events_root.resolve()))
        self.assertEqual(analysis["external_input_roots"]["evs"]["remote_root"], "/remote/study/derivatives/evs")
        self.assertEqual(analysis["external_input_roots"]["feat_confounds"]["local_root"], str(events_root.resolve()))
        self.assertEqual(analysis["external_input_roots"]["feat_confounds"]["remote_root"], "/remote/study/derivatives/evs")
        self.assertEqual(analysis["inputs"]["confounds"]["root_ref"], "feat_confounds")
        self.assertTrue(analysis["inputs"]["confounds"]["required"])
        self.assertIn("desc-nonaggrDenoised_bold.nii.gz", "\n".join(analysis["inputs"]["bold"]["patterns"]))
        self.assertIn("desc-confounds_noGSR.txt", "\n".join(analysis["inputs"]["confounds"]["patterns"]))
        self.assertEqual(analysis["stages"]["first_level"]["task_id"], "exampletask")
        self.assertEqual(analysis["stages"]["first_level"]["settings"]["norm"], 1)

    def test_project_init_bids_analysis_explicit_template_requires_events_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_analysis_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "fmriprep"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)

            error = self._run_cli_for_workspace_system_exit(
                [
                    "project",
                    "init",
                    "bids-analysis",
                    "--project",
                    "project-aroma-analysis",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "feat",
                    "--template",
                    "fmripost-aroma-first-level",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )

        self.assertIn("--events-root is required", error)

    def test_project_init_bids_analysis_deepprep_t1w_template_generates_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_analysis_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = study_root / "derivatives" / "DeepPrep" / "BOLD"
            events_root = workspace_root / "external" / "events"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)
            events_root.mkdir(parents=True, exist_ok=True)

            exit_code, output = self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-analysis",
                    "--project",
                    "project-deepprep-t1w-analysis",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "feat",
                    "--template",
                    "deepprep-t1w-first-level",
                    "--events-root",
                    str(events_root),
                    "--remote-events-root",
                    "/remote/study/derivatives/evs",
                    "--remote-study-root",
                    "/remote/study",
                    "--remote-derivative-root",
                    "/remote/study/derivatives/DeepPrep/BOLD",
                    "--task-id",
                    "exampletask",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            bundle = load_project_bundle("project-deepprep-t1w-analysis", workspace_root)
            errors = validate_project_bundle(bundle, root=workspace_root)
            analysis = bundle["analysis"]["analysis"]

        self.assertEqual(exit_code, 0)
        self.assertEqual(errors, [])
        self.assertIn("Template: deepprep-t1w-first-level", output)
        self.assertEqual(analysis["scaffold"]["template"], "deepprep-t1w-first-level")
        self.assertEqual(analysis["external_input_roots"]["feat_confounds"]["local_root"], str(events_root.resolve()))
        self.assertEqual(analysis["inputs"]["confounds"]["root_ref"], "feat_confounds")
        self.assertIn("space-T1w_desc-preproc_bold.nii.gz", "\n".join(analysis["inputs"]["bold"]["patterns"]))
        self.assertIn("desc-confounds_noGSR.txt", "\n".join(analysis["inputs"]["confounds"]["patterns"]))
        self.assertEqual(analysis["stages"]["first_level"]["settings"]["smooth_mm"], 0.0)
        self.assertEqual(analysis["stages"]["first_level"]["settings"]["norm"], 0)

    def test_analysis_design_configure_first_level_updates_generated_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_analysis_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = study_root / "derivatives" / "DeepPrep" / "BOLD"
            events_root = workspace_root / "external" / "events"
            confounds_root = workspace_root / "external" / "confounds"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)
            events_root.mkdir(parents=True, exist_ok=True)
            confounds_root.mkdir(parents=True, exist_ok=True)

            self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-analysis",
                    "--project",
                    "project-design-config",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "feat",
                    "--template",
                    "deepprep-t1w-first-level",
                    "--events-root",
                    str(events_root),
                    "--remote-events-root",
                    "/remote/study/derivatives/evs",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            exit_code, output = self._run_cli_for_workspace(
                [
                    "analysis",
                    "design",
                    "configure",
                    "first-level",
                    "--project",
                    "project-design-config",
                    "--bold-space",
                    "T1w",
                    "--bold-desc",
                    "preproc",
                    "--confounds-root",
                    str(confounds_root),
                    "--remote-confounds-root",
                    "/remote/study/derivatives/confounds",
                    "--confounds-pattern",
                    "desc-confounds_noGSR.txt",
                    "--tr",
                    "1.0",
                    "--hpf",
                    "100",
                    "--smooth-mm",
                    "0",
                    "--norm",
                    "off",
                    "--motion-correction",
                    "off",
                    "--slice-timing",
                    "off",
                    "--bet",
                    "off",
                    "--prewhiten",
                    "on",
                    "--empty-ev-policy",
                    "as_zero",
                    "--output-desc",
                    "ModelA",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            analysis = load_yaml(workspace_root / "project" / "project-design-config" / "config" / "analysis.yaml")[
                "analysis"
            ]

        self.assertEqual(exit_code, 0)
        self.assertIn('"updated": true', output)
        self.assertEqual(analysis["external_input_roots"]["feat_confounds"]["local_root"], str(confounds_root.resolve()))
        self.assertEqual(analysis["external_input_roots"]["feat_confounds"]["remote_root"], "/remote/study/derivatives/confounds")
        self.assertIn("space-T1w_desc-preproc_bold.nii.gz", "\n".join(analysis["inputs"]["bold"]["patterns"]))
        self.assertEqual(
            analysis["inputs"]["confounds"]["patterns"],
            [
                "{input_root}/{subject_dir}/{session_dir}/func/{bids_base}_desc-confounds_noGSR.txt",
                "{input_root}/{subject_dir}/func/{bids_base}_desc-confounds_noGSR.txt",
            ],
        )
        stage = analysis["stages"]["first_level"]
        self.assertTrue(stage["validation"]["require_confounds"])
        self.assertEqual(stage["validation"]["empty_ev_policy"], "as_zero")
        self.assertEqual(stage["settings"]["tr"], 1.0)
        self.assertEqual(stage["settings"]["hpf"], 100.0)
        self.assertEqual(stage["settings"]["smooth_mm"], 0.0)
        self.assertEqual(stage["settings"]["norm"], 0)
        self.assertEqual(stage["settings"]["mc"], 0)
        self.assertEqual(stage["settings"]["slice_timing"], 0)
        self.assertEqual(stage["settings"]["bet"], 0)
        self.assertEqual(stage["settings"]["prewhiten"], 1)
        self.assertEqual(stage["outputs"]["desc"], "ModelA")

    def test_onboard_analysis_reuses_bids_analysis_scaffold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_analysis_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "fmriprep"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)

            answers = [
                "",
                "project-onboard-analysis",
                str(study_root),
                str(derivative_root),
                "feat",
                "rest",
                "/remote/studies/demo",
                "/remote/studies/demo/derivatives/fmriprep",
            ]
            with mock.patch("builtins.input", side_effect=answers):
                exit_code, output = self._run_cli_for_workspace(
                    ["onboard", "analysis"],
                    workspace_root=workspace_root,
                    artifact_root=artifact_root,
                )
            bundle = load_project_bundle("project-onboard-analysis", workspace_root)
            errors = validate_project_bundle(bundle, root=workspace_root)

        self.assertEqual(exit_code, 0)
        self.assertEqual(errors, [])
        self.assertIn("Initialized BIDS analysis project: project-onboard-analysis", output)
        self.assertEqual(bundle["analysis"]["analysis"]["defaults"]["tool"], "feat")
        self.assertEqual(bundle["analysis"]["analysis"]["stages"]["first_level"]["default_batch"], "feat_first_level")
        self.assertEqual(bundle["dataset"]["dataset"]["remote_input_derivative_root"], "/remote/studies/demo/derivatives/fmriprep")

    def test_analysis_external_input_roots_preserve_nested_sync_targets_when_remote_root_is_declared(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            project_root = workspace_root / "project" / "project-analysis"
            ev_root = workspace_root / "external" / "study" / "derivatives" / "evs"
            ev_root.mkdir(parents=True, exist_ok=True)
            analysis_config = {
                "external_input_roots": {
                    "evs": {
                        "local_root": str(ev_root),
                        "remote_root": "${TEST_REMOTE_EV_ROOT:-}",
                        "sync_enabled": True,
                    }
                }
            }

            with mock.patch.dict(
                os.environ,
                {
                    "TEST_REMOTE_EV_ROOT": "/remote/study/derivatives/evs",
                },
                clear=False,
            ):
                resolved, errors = resolve_analysis_external_input_root_declarations(
                    analysis_config,
                    workspace_root=workspace_root,
                    project_root=project_root,
                    require_remote_root=False,
                )

        self.assertEqual(errors, [])
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0]["label"], "evs-root")
        self.assertEqual(resolved[0]["path"], ev_root.resolve())
        self.assertEqual(resolved[0]["remote_root"], "/remote/study/derivatives/evs")
        self.assertTrue(resolved[0]["preserve_nested_sync_target"])

    def test_project_init_bids_analysis_materializes_workspace_runtime_defaults_without_tool_profile_duplication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_analysis_workspace(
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
                                        "$SITE_CACHE",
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
            derivative_root = workspace_root / "external" / "derivatives" / "fmriprep"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)

            exit_code, _ = self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-analysis",
                    "--project",
                    "project-new-analysis",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "feat",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            compute_bundle = load_project_bundle("project-new-analysis", workspace_root)["compute"]["compute"]

        self.assertEqual(exit_code, 0)
        self.assertEqual(compute_bundle["slurm"]["modules"], ["StdEnv/2023", "python/3.11"])
        self.assertEqual(
            compute_bundle["slurm"]["pre_activate_commands"],
            [
                "module load arrow/23.0.1",
                "export RP_CLUSTER=1",
                '[ -n "$SCRATCH" ] || { echo "ERROR: SCRATCH is not set on the remote node." >&2; exit 1; }',
            ],
        )
        self.assertEqual(
            compute_bundle["slurm"]["prepare_directories"],
            ["$SITE_CACHE", "$APPTAINER_CACHEDIR", "$APPTAINER_TMPDIR", "$TMPDIR"],
        )
        self.assertEqual(compute_bundle["slurm"]["remote_workspace_root"], "/remote/workspace-default")
        self.assertEqual(compute_bundle["slurm"]["remote_artifacts_root"], "/remote/scratch/shared-artifacts")
        self.assertNotIn("modules", compute_bundle["tool_profiles"]["fsl"]["slurm"])
        self.assertNotIn("pre_activate_commands", compute_bundle["tool_profiles"]["fsl"]["slurm"])

    def _scope_fixture(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch.dict(os.environ, {}, clear=True))
        self.enterContext(mock.patch("subprocess.run", side_effect=AssertionError("unexpected subprocess")))
        self.enterContext(mock.patch("subprocess.Popen", side_effect=AssertionError("unexpected subprocess")))
        self.enterContext(mock.patch("research_platform.core.cli.execute_stage_plan", side_effect=AssertionError))
        self.enterContext(mock.patch("research_platform.core.cli.execute_submit_plan", side_effect=AssertionError))
        self.enterContext(mock.patch("shutil.which", return_value=None))
        verify = self.enterContext(mock.patch("research_platform.core.cli.verify_remote_paths"))
        verify.side_effect = lambda **kwargs: {
            "paths": [{"path": path, "exists": True} for path in kwargs["paths"]], "returncode": 0
        }
        self._write_analysis_workspace(root)
        project = root / "project" / "project-scope"
        study = root / "study"
        study.mkdir()
        derivative = root / "derivative"
        derivative.mkdir()

        def cli(*args):
            return self._run_cli_for_workspace(
                [*args, "--project", project.name], workspace_root=root, artifact_root=root / "artifacts"
            )

        cli(
            "project", "init", "bids-analysis", "--tool", "feat", "--task-id", "study",
            "--study-root", str(study), "--derivative-root", str(derivative),
            "--remote-study-root", "/remote/study", "--remote-derivative-root", "/remote/derivative",
        )
        config = project / "config" / "analysis.yaml"
        document = load_yaml(config)
        document["analysis"]["stages"]["first_level"]["run_id"] = "02"
        document["analysis"]["inputs"]["evs"]["root"] = str(derivative)
        write_yaml(config, document)
        batch = project / "manifests/batches/feat_first_level.tsv"
        lines = ["subject_id\tsession_id\ttask_id\trun_id\tlabel"]
        for subject in ("007", "009", "010"):
            func = derivative / f"sub-{subject}" / "func"
            func.mkdir(parents=True)
            for task in ("study", "rest"):
                for run in ("01", "02"):
                    base = f"sub-{subject}_task-{task}_run-{run}"
                    (func / f"{base}_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz").touch()
                    for ev in ("condition_a", "condition_b", "button_press"):
                        (func / f"{base}_desc-{ev}_events.txt").write_text("0 1 1\n")
                    lines.append(f"sub-{subject}\t\ttask-{task}\trun-{run}\t  keep  ")
        batch.write_text("\n".join(lines) + "\n")
        return root, cli, verify, batch, config

    def test_first_level_roots_init_rejects_ambiguous_flags_before_writes(self):
        root, _, _, _, _ = self._scope_fixture()
        for index, flags in enumerate((
            ("--task-id", "study", "--task-id", "other"), ("--task-id", "task-"),
            ("--events-root", ""), ("--remote-confounds-root", "/site/motion"),
            ("--remote-events-root", "/site/events"), ("--template", " "),
            ("--events-root", str(root / "study"), "--remote-events-root", "/site/events", "--remote-study-root", "/site/study"),
            ("--confounds-root", str(root / "derivative"), "--remote-confounds-root", "/site/motion",
             "--remote-derivative-root", "/site/derivative"),
            ("--events-root", str(root), "--confounds-root", str(root),
             "--remote-events-root", "/site/events", "--remote-confounds-root", "/site/motion"),
        )):
            project = f"project-new-{index}"
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self._run_cli_for_workspace(
                        ["project", "init", "bids-analysis", "--project", project, "--tool", "feat",
                         "--study-root", str(root / "study"), "--derivative-root", str(root / "derivative"), *flags],
                        workspace_root=root, artifact_root=root / "artifacts",
                    )
                self.assertFalse((root / "project" / project).exists())

    def test_first_level_roots_honor_local_and_remote_confounds_and_timing(self):
        from research_platform.neuro.fsl.feat.runtime import build_runtime_plan
        from research_platform.neuro.fsl.timing import Timing

        root, cli, verify, _, config = self._scope_fixture()
        for subject in ("sub-007", "sub-009"):
            base = f"{subject}_task-study_run-02"
            for folder in ("events", "motion", "derivative"):
                func = root / folder / subject / "func"
                func.mkdir(parents=True, exist_ok=True)
                if folder == "events":
                    for ev in ("condition_a", "condition_b", "button_press"):
                        (func / f"{base}_desc-{ev}_events.txt").write_text("1 2 1\n")
                else:
                    (func / f"{base}_desc-confounds_timeseries.tsv").write_text(
                        ("1\n" if folder == "motion" else "2\n") * 120
                    )
        cli("analysis", "design", "configure", "first-level",
            "--events-root", str(root / "events"), "--remote-events-root", "/site/events",
            "--confounds-root", str(root / "motion"), "--remote-confounds-root", "/site/motion")
        inputs = load_yaml(config)["analysis"]["inputs"]
        subjects = ("--subject-id", "007", "009")
        for mode in ("plan", "slurm"):
            cli("run", mode, "analysis", "bids", "--run-id", mode, *subjects)
        saved = load_yaml(root / "artifacts/runs/plan/run-manifest.yaml")
        with (
            mock.patch("research_platform.neuro.fsl.feat.runtime.resolve_timing", return_value=Timing(120, 2, "header", 2, "s")),
            mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", return_value=(True, "ok")),
        ):
            result = build_runtime_plan(
                manifest=saved, workspace_root=str(root), plan_path=str(root / saved["outputs"]["runtime_plan"]),
                command_script_path=str(root / saved["outputs"]["command_script"]),
            )
        self.assertEqual(len(result["steps"]), 2)
        designs = list((root / "artifacts/runs/plan/outputs/fsf").rglob("*.fsf"))
        self.assertEqual(len(designs), 2)
        for design in designs:
            lines = design.read_text().splitlines()
            self.assertEqual(sum("confoundev_files" in line and str(root / "motion") in line for line in lines), 1)
            self.assertEqual(sum("custom" in line and str(root / "events") in line for line in lines), 3)
        remote = load_yaml(root / "artifacts/runs/slurm/run-manifest.yaml")["analysis"]
        self.assertNotIn("root", inputs["evs"])
        self.assertEqual(remote["input_roots"]["feat_confounds"]["path"], "/site/motion")
        self.assertTrue(all(p.startswith("{input_root}/") for p in remote["inputs"]["confounds"]["patterns"]))
        cli("hpc", "verify", "data", *subjects)
        paths = verify.call_args.kwargs["paths"]
        self.assertEqual(sum(p.startswith("/site/motion/") and p.endswith(".tsv") for p in paths), 2)

    def test_first_level_roots_preserve_pattern_only_location_and_shared_ref(self):
        root, cli, _, _, path = self._scope_fixture()
        configure = ("analysis", "design", "configure", "first-level")
        cli(*configure, "--confounds-pattern", "desc-motion.txt")
        inputs = load_yaml(path)["analysis"]["inputs"]
        self.assertNotIn("root_ref", inputs["confounds"])
        self.assertTrue(all(p.startswith("{derivative_root}/") for p in inputs["confounds"]["patterns"]))
        doc = load_yaml(path)
        analysis = doc["analysis"]
        original = {"local_root": str(root / "study"), "remote_root": "/remote/study"}
        analysis["external_input_roots"] = {"shared": original}
        for name in ("evs", "confounds"):
            item = analysis["inputs"][name]
            item.pop("root", None)
            item.update(root_ref="shared", patterns=["{input_root}/{bids_base}_" + name + ".txt"])
        write_yaml(path, doc)
        cli(*configure, "--confounds-pattern", "desc-new.txt")
        self.assertEqual(load_yaml(path)["analysis"]["inputs"]["confounds"]["root_ref"], "shared")
        cli(*configure, "--confounds-root", str(root / "derivative"))
        analysis = load_yaml(path)["analysis"]
        self.assertEqual(analysis["inputs"]["evs"]["root_ref"], "shared")
        self.assertEqual(analysis["external_input_roots"]["shared"], original)
        ref = analysis["inputs"]["confounds"]["root_ref"]
        self.assertEqual(analysis["external_input_roots"][ref]["local_root"], str(root / "derivative"))
        self.assertFalse(analysis["external_input_roots"][ref].get("remote_root"))

    def test_first_level_roots_refuse_ignored_or_unpaired_declarations_before_write(self):
        root, cli, _, _, path = self._scope_fixture()
        configure = ("analysis", "design", "configure", "first-level")
        original = path.read_bytes()
        for flags in (
            ("--remote-confounds-root", "/remote/other"),
            ("--confounds-pattern", "{input_root}/motion.txt"),
            ("--confounds-root", str(root / "study"), "--confounds-pattern", "{derivative_root}/motion.txt"),
        ):
            path.write_bytes(original)
            with self.subTest(flags=flags), self.assertRaisesRegex(SystemExit, "root"):
                cli(*configure, *flags)
            self.assertEqual(path.read_bytes(), original)

    def test_first_level_roots_edit_checks_existing_dataset_destinations(self):
        root, cli, _, _, path = self._scope_fixture()
        original = path.read_bytes()
        configure = ("analysis", "design", "configure", "first-level")
        path.with_name("compute.yaml").unlink()
        for key, flag in (("evs", "events"), ("confounds", "confounds")):
            for form in ("inline", "named", "new"):
                path.write_bytes(original)
                doc = load_yaml(path)
                analysis = doc["analysis"]
                local = str(root / ("study" if form == "new" else "derivative"))
                flags = []
                if form == "new":
                    flags = [f"--{flag}-root", local]
                elif form == "named":
                    analysis["external_input_roots"] = {"custom": {"local_root": local}}
                    analysis["inputs"][key] = {"root_ref": "custom", "patterns": ["{input_root}/x.txt"]}
                else:
                    analysis["inputs"][key] = {"root": local, "patterns": ["{input_root}/x.txt"]}
                write_yaml(path, doc)
                before = path.read_bytes()
                for mode in (["--dry-run"], []):
                    with self.subTest(key=key, form=form, mode=mode):
                        with self.assertRaisesRegex(SystemExit, "conflicting remote_root"):
                            cli(*configure, *flags, f"--remote-{flag}-root", "/other", *mode)
                        self.assertEqual(path.read_bytes(), before)
        path.write_bytes(original)
        cli(*configure, "--remote-events-root", "/remote/derivative")
        path.with_name("dataset.yaml").unlink()
        cli(*configure, "--remote-events-root", "/other")

    def test_first_level_roots_reject_nonpath_destinations(self):
        root, cli, _, _, path = self._scope_fixture()
        original = path.read_bytes()
        configure = ("analysis", "design", "configure", "first-level", "--bet", "off")
        for form in ("inline", "named"):
            for value in (False, 0, [], {}, " /remote/path", "/remote/path "):
                path.write_bytes(original)
                doc = load_yaml(path)
                analysis = doc["analysis"]
                if form == "inline":
                    analysis["inputs"]["evs"]["remote_root"] = value
                else:
                    analysis["external_input_roots"] = {"events": {
                        "local_root": str(root / "derivative"), "remote_root": value,
                    }}
                    evs = analysis["inputs"]["evs"]
                    evs.pop("root")
                    evs["root_ref"] = "events"
                path.write_text(json.dumps(doc))
                before = path.read_bytes()
                with self.subTest(form=form, value=value):
                    self.assertEqual(cli("config", "validate")[0], 1)
                    with self.assertRaisesRegex(SystemExit, "remote_root"):
                        cli(*configure)
                    self.assertEqual(path.read_bytes(), before)

    def test_first_level_roots_reject_ambiguous_names_before_indexing(self):
        root, cli, verify, _, path = self._scope_fixture()
        doc = load_yaml(path)
        analysis = doc["analysis"]
        evs = analysis["inputs"]["evs"]
        evs.pop("root")
        evs["root_ref"] = "events"
        analysis["external_input_roots"] = {
            "events": {"local_root": str(root / "derivative")},
            " events ": {"local_root": str(root / "study")},
        }
        path.write_text(json.dumps(doc))
        self._assert_invalid_analysis(cli, "name")
        verify.assert_not_called()

    def test_first_level_roots_edit_checks_expanded_destinations_and_preserves_placeholders(self):
        root, cli, _, _, path = self._scope_fixture()
        doc = load_yaml(path)
        doc["analysis"]["inputs"]["evs"]["root"] = "${LOCAL_EVENTS}"
        dataset = path.with_name("dataset.yaml")
        data = load_yaml(dataset)
        data["dataset"]["remote_input_derivative_root"] = "${TARGET}"
        write_yaml(dataset, data)
        configure = ("analysis", "design", "configure", "first-level", "--hpf=100")
        with mock.patch.dict(os.environ, {"TARGET": "/site/shared folder", "LOCAL_EVENTS": str(root / "derivative")}):
            for value in (None, "", "${UNSET:-}", "${TARGET}", "/site/shared folder"):
                doc["analysis"]["inputs"]["evs"]["remote_root"] = value
                write_yaml(path, doc)
                with self.subTest(value=value):
                    cli(*configure)
                    self.assertEqual(load_yaml(path, resolve_env=False)["analysis"]["inputs"], doc["analysis"]["inputs"])
                    self.assertEqual(cli("config", "validate")[0], 0)
            with self.assertRaisesRegex(SystemExit, "conflicting remote_root"):
                cli(*configure, "--remote-events-root", "/site/conflict")

    def test_first_level_input_edits_require_literal_names_for_all_root_bindings(self):
        root, cli, _, _, path = self._scope_fixture()
        configure = ("analysis", "design", "configure", "first-level")
        doc = load_yaml(path)
        analysis = doc["analysis"]
        shared = root / "shared"
        shared.mkdir()
        self.enterContext(mock.patch.dict(os.environ, {"TEMP_FEAT_ALIAS": "shared", "LOCAL_SHARED": str(shared)}))
        analysis["external_input_roots"] = {"shared": {"local_root": "${LOCAL_SHARED}"}}
        for key in ("evs", "confounds"):
            analysis["inputs"][key] = {"root_ref": "shared", "patterns": ["{input_root}/file.txt"]}
        for key, ref in (("evs", "${TEMP_FEAT_ALIAS}"), ("confounds", "${UNSET:-shared}"), (None, None)):
            if key:
                analysis["inputs"][key]["root_ref"] = ref
            else:
                analysis["external_input_roots"]["${TEMP_FEAT_ALIAS}"] = {"local_root": str(root / "study")}
            path.write_text(json.dumps(doc))
            before = path.read_bytes()
            for flag, value in (
                ("--events-root", str(root / "study")), ("--confounds-root", str(root / "study")),
                ("--remote-events-root", "/site/events"), ("--remote-confounds-root", "/site/motion"),
                ("--confounds-pattern", "motion.txt"),
            ):
                with self.subTest(key=key, flag=flag):
                    path.write_bytes(before)
                    with self.assertRaisesRegex(SystemExit, "literal.*root_ref.*local_root.*remote_root"):
                        cli(*configure, flag, value)
                    self.assertEqual(path.read_bytes(), before)
            if key:
                path.write_bytes(before)
                cli(*configure, "--hpf=90")
                self.assertEqual(load_yaml(path, resolve_env=False)["analysis"]["inputs"], analysis["inputs"])
                analysis["inputs"][key]["root_ref"] = "shared"

    def test_first_level_input_edits_preserve_an_implicitly_shared_root(self):
        root, cli, _, _, path = self._scope_fixture()
        doc = load_yaml(path)
        analysis = doc["analysis"]
        analysis["external_input_roots"] = {"confounds": {"local_root": "${SHARED_ROOT}"}}
        analysis["inputs"]["evs"] = {"root_ref": "confounds", "patterns": ["{input_root}/{ev_name}.txt"]}
        analysis["inputs"]["confounds"] = {"patterns": ["{input_root}/motion.txt"]}
        write_yaml(path, doc)
        with mock.patch.dict(os.environ, {"SHARED_ROOT": str(root / "study")}):
            cli("analysis", "design", "configure", "first-level", "--events-root", str(root / "derivative"))
        saved = load_yaml(path, resolve_env=False)["analysis"]
        roots = saved["external_input_roots"]
        self.assertEqual(roots["confounds"]["local_root"], "${SHARED_ROOT}")
        self.assertEqual(roots[saved["inputs"]["evs"]["root_ref"]]["local_root"], str(root / "derivative"))

    def test_first_level_roots_implicit_named_confounds_agree_with_runtime(self):
        root, cli, _, _, path = self._scope_fixture()
        configure = ("analysis", "design", "configure", "first-level")
        doc = load_yaml(path)
        analysis = doc["analysis"]
        analysis["external_input_roots"] = {"confounds": {"local_root": str(root / "study")}}
        write_yaml(path, doc)
        original = path.read_bytes()
        self._assert_invalid_analysis(cli, "root")
        for arg, message in (("--hpf=100", "root"), ("--confounds-pattern=desc-motion.txt", "--confounds-root")):
            with self.subTest(arg=arg):
                with self.assertRaisesRegex(SystemExit, message):
                    cli(*configure, arg)
                self.assertEqual(path.read_bytes(), original)
        analysis["inputs"]["confounds"]["patterns"] = ["{input_root}/motion.txt"]
        write_yaml(path, doc)
        cli(*configure, "--confounds-pattern", "desc-motion.txt")
        patterns = load_yaml(path)["analysis"]["inputs"]["confounds"]["patterns"]
        self.assertTrue(all(pattern.startswith("{input_root}/") for pattern in patterns))
        self.assertEqual(cli("config", "validate")[0], 0)
        path.write_bytes(original)
        cli(*configure, "--confounds-root", str(root / "study"), "--confounds-pattern", "desc-motion.txt")
        self.assertEqual(load_yaml(path)["analysis"]["inputs"]["confounds"]["root_ref"], "confounds")

    def test_first_level_roots_same_name_event_root_is_valid_without_inline_root(self):
        root, cli, _, _, path = self._scope_fixture()
        doc = load_yaml(path)
        analysis = doc["analysis"]
        analysis["inputs"]["evs"].pop("root")
        analysis["external_input_roots"] = {"evs": {"local_root": str(root / "derivative")}}
        write_yaml(path, doc)
        self.assertEqual(cli("config", "validate")[0], 0)
        cli("run", "plan", "analysis", "bids", "--run-id", "implicit")
        manifest = load_yaml(root / "artifacts/runs/implicit/run-manifest.yaml")
        self.assertIn("evs", manifest["analysis"]["input_roots"])

    def test_first_level_roots_invalid_inputs_stop_before_planning(self):
        root, cli, verify, _, path = self._scope_fixture()
        original = path.read_bytes()
        for key, updates, field in (
            ("confounds", {"patterns": ["{derivative_root}/../study/{bids_base}_motion.txt"]}, "patterns"),
            ("evs", {"remote_root": "/remote/different"}, "/remote/different"),
            ("confounds", {"root": str(root / "derivative"), "remote_root": "/remote/different",
                           "patterns": ["{input_root}/motion.txt"]}, "/remote/different"),
            ("confounds", {"required": "false"}, "required"),
            ("evs", {"patterns": ["{ev_root}/events.txt", ""]}, "patterns"),
            ("bold", {"patterns": ["{derivative_root}/**/*_bold.nii.gz", False]}, "patterns"),
            ("evs", {"root_ref": "shared"}, "root"),
            ("evs", {"patterns": ["{derivative_root}/*{ev_name}.txt"]}, "root"),
        ):
            path.write_bytes(original)
            doc = load_yaml(path)
            doc["analysis"]["external_input_roots"] = {"shared": {"local_root": str(root / "study")}}
            doc["analysis"]["inputs"][key].update(updates)
            write_yaml(path, doc)
            with self.subTest(key=key):
                self._assert_invalid_analysis(cli, field)
                with self.assertRaisesRegex(SystemExit, field) as error:
                    cli("run", "submit", "analysis", "bids", "--discover", "--batch", "new", "--run-id", "new")
                self.assertNotIn("existing run", str(error.exception))
        verify.assert_not_called()

    def test_first_level_settings_invalid_or_duplicate_options_do_not_update_yaml(self):
        root, cli, _, _, path = self._scope_fixture()
        original = path.read_bytes()
        for options in (
            ["--tr", "0"], ["--tr=-1"], ["--tr=nan"], ["--hpf=inf"], ["--hpf=0"],
            ["--tr=1_0"], ["--tr=1e-700"], ["--smooth-mm=1e-901"], ["--smooth-mm=-1"],
            ["--tr=1", "--tr", "2"], ["--project", path.parents[1].name],
            ["--slice-timing=on", "--slice-timing=off"], ["--confounds-root", " "],
            ["--bold-desc="], ["--confounds-pattern=a", "--confounds-pattern=b"],
            *([flag, str(root), flag, str(root / "study")] for flag in ("--events-root", "--confounds-root")),
        ):
            for preview in ([], ["--dry-run"]):
                with self.subTest(options=options, preview=preview), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        cli("analysis", "design", "configure", "first-level", *options, *preview)
                    self.assertEqual(original, path.read_bytes())

    def test_first_level_settings_validate_merged_document_and_allow_repairs(self):
        _, cli, _, _, path = self._scope_fixture()
        doc = load_yaml(path)
        settings = doc["analysis"]["stages"]["first_level"]["settings"]
        settings.update(mc=2, slice_timing=4, norm=1)
        write_yaml(path, doc)
        path.chmod(0o640)
        command = ("analysis", "design", "configure", "first-level")
        original = path.read_bytes()
        with self.assertRaisesRegex(SystemExit, "mc|slice_timing"):
            cli(*command, "--bet=on")
        self.assertEqual(path.read_bytes(), original)
        changes = (
            "--norm=off", "--motion-correction=off", "--slice-timing=on", "--smooth-mm=1e-6",
            "--tr=1.2345678901234567", "--hpf=+2e+1",
        )
        with (
            mock.patch("research_platform.core.cli.load_local_hpc_env_defaults", side_effect=AssertionError),
            mock.patch("research_platform.core.cli.apply_hpc_target_defaults", side_effect=AssertionError),
            mock.patch("research_platform.core.config.apply_hpc_target_defaults", side_effect=AssertionError),
        ):
            _, preview = cli(*command, *changes, "--dry-run")
            self.assertEqual(path.read_bytes(), original)
            cli(*command, *changes)
        self.assertEqual(path.read_text().strip(), preview.strip())
        self.assertEqual(path.stat().st_mode & 0o777, 0o640)
        settings = load_yaml(path)["analysis"]["stages"]["first_level"]["settings"]
        self.assertEqual((settings["norm"], settings["mc"], settings["slice_timing"]), (0, 0, 1))
        self.assertEqual((settings["smooth_mm"], settings["tr"], settings["hpf"]), (1e-6, 1.2345678901234567, 20))

    def test_first_level_settings_invalid_before_discovery_planning_or_verification(self):
        for key, bad in (("hpf", -2), ("slice_timing", 4)):
            root, cli, verify, batch, config = self._scope_fixture()
            doc = load_yaml(config)
            doc["analysis"]["stages"]["first_level"]["settings"][key] = bad
            write_yaml(config, doc)
            with self.subTest(key=key):
                self._assert_invalid_analysis(cli, key)
                with self.assertRaisesRegex(SystemExit, key):
                    cli("run", "submit", "analysis", "bids", "--discover", "--batch", "new", "--run-id", "new")
                verify.assert_not_called()
                for name in ("invalid", "new"):
                    self.assertFalse(batch.with_name(f"{name}.tsv").exists())
                    self.assertFalse((root / "artifacts" / "runs" / name).exists())

    def test_first_level_settings_explicit_smoothing_replaces_legacy_alias(self):
        _, cli, _, _, path = self._scope_fixture()
        args = ("analysis", "design", "configure", "first-level")
        for legacy in (6, -1, "bad"):
            doc = load_yaml(path)
            settings = doc["analysis"]["stages"]["first_level"]["settings"]
            settings.update(smooth=legacy, smooth_mm=5)
            write_yaml(path, doc)
            original = path.read_bytes()
            with self.assertRaisesRegex(SystemExit, "smooth"):
                cli(*args, "--bet=off")
            _, preview = cli(*args, "--smooth-mm=0", "--dry-run")
            self.assertEqual(path.read_bytes(), original)
            _, result = cli(*args, "--smooth-mm=0")
            self.assertIn("analysis.stages.first_level.settings.smooth", json.loads(result)["changed"])
            self.assertEqual(preview, path.read_text())
            updated = load_yaml(path)["analysis"]["stages"]["first_level"]["settings"]
            settings.pop("smooth")
            self.assertEqual(updated, settings | {"smooth_mm": 0})

    def test_first_level_settings_require_valid_workspace_project_root(self):
        root, cli, _, _, path = self._scope_fixture()
        workspace = root / "WORKSPACE.yaml"
        document = load_yaml(workspace)
        original = path.read_bytes()
        for repos in (None, [], "project", {"project_root": []}, {"project_root": 1}, {"project_root": " "}):
            write_yaml(workspace, document | {"repos": repos})
            with self.subTest(repos=repos), self.assertRaisesRegex(SystemExit, "repos"):
                cli("analysis", "design", "configure", "first-level", "--hpf=100")
            self.assertEqual(path.read_bytes(), original)

    def test_first_level_settings_failed_publication_preserves_original(self):
        _, cli, _, _, path = self._scope_fixture()
        original = path.read_bytes()
        before = set(path.parent.iterdir())
        with mock.patch("os.replace", side_effect=OSError("simulated replacement failure")):
            with self.assertRaisesRegex(SystemExit, "Cannot update"):
                cli("analysis", "design", "configure", "first-level", "--tr=1.5")
        self.assertEqual(original, path.read_bytes())
        self.assertEqual(before, set(path.parent.iterdir()))

    def test_first_level_settings_explain_overrides_and_slice_order(self):
        root, _, _, _, _ = self._scope_fixture()
        output = io.StringIO()
        with redirect_stdout(output):
            status = self._run_cli_for_workspace_system_exit(
                ["analysis", "design", "configure", "first-level", "--help"],
                workspace_root=root, artifact_root=root / "artifacts",
            )
        self.assertEqual(status, "0")
        help_text = " ".join(output.getvalue().split())
        self.assertIn("regular ascending", help_text)
        self.assertIn("every run", help_text)

    def test_first_level_settings_quoted_yaml_and_malformed_values(self):
        _, cli, _, _, path = self._scope_fixture()
        doc = load_yaml(path)
        settings = doc["analysis"]["stages"]["first_level"]["settings"]
        settings.update(hpf="1.2e2", smooth_mm="0.5", delete_vols="1", slice_timing="5")
        write_yaml(path, doc)
        args = ("analysis", "design", "configure", "first-level", "--prewhiten=on")
        cli(*args)
        self.assertEqual(load_yaml(path)["analysis"]["stages"]["first_level"]["settings"], settings)
        for key, value in (("tr", "1.0"), ("hpf", "nan"), ("smooth_mm", "1e-900"), ("delete_vols", "0.1")):
            saved = settings[key]
            settings[key] = value
            write_yaml(path, doc)
            original = path.read_bytes()
            with self.subTest(key=key), self.assertRaisesRegex(SystemExit, key):
                cli(*args)
            self.assertEqual(original, path.read_bytes())
            settings[key] = saved

    def test_first_level_settings_reject_linked_destinations(self):
        for link in ("file", "hardlink", "config", "project", "projects"):
            root, cli, _, _, path = self._scope_fixture()
            original = path.read_bytes()
            alias = {"config": path.parent, "project": path.parents[1], "projects": path.parents[2]}.get(link, path)
            target = root / "separate"
            alias.rename(target)
            if link == "hardlink":
                alias.hardlink_to(target)
            else:
                alias.symlink_to(target)
            with self.subTest(link=link), self.assertRaisesRegex(SystemExit, "link"):
                cli("analysis", "design", "configure", "first-level", "--tr=1.5")
            self.assertEqual((target / path.relative_to(alias)).read_bytes(), original)

    def _mixed_scope(self):
        root, cli, verify, batch, config = self._scope_fixture()
        preprocessing = {
            "slice": "bids", "pipeline": "preprocess-bids", "default_batch": "sessions",
            "tool": "fmripost_aroma", "input_derivative": "fmriprep",
            "tool_adapter": "research_platform.neuro.fmripost_aroma.adapter:FmripostAromaAdapter",
        }
        write_yaml(config.with_name("preprocessing.yaml"), {"preprocessing": preprocessing})
        batch.with_name("sessions.tsv").write_text("subject_id\tsession_id\nsub-007\t\n")
        batch.with_name("custom.tsv").write_bytes(batch.read_bytes())
        self.enterContext(mock.patch("research_platform.core.cli._load_hpc_profile", return_value=(mock.Mock(), root, "login")))
        actions = self.enterContext(mock.patch("research_platform.core.cli._build_sync_plan_actions", return_value=[]))
        return root, cli, verify, batch, config, actions

    def test_batch_projection_templates_are_portable_and_follow_execution_roots(self):
        root, cli, verify, batch, config = self._scope_fixture()
        events = root / "timings"
        derivative = root / "derivative"
        for path in derivative.rglob("*_events.txt"):
            event = events / path.relative_to(derivative)
            event.parent.mkdir(parents=True, exist_ok=True)
            path.rename(event)
        document = load_yaml(config)
        inputs = document["analysis"]["inputs"]
        inputs["evs"] = {"root": str(events), "remote_root": "/sim/events", "patterns": [
            str(events / "{subject_dir}/func/{bids_base}_desc-{ev_name}_events.txt")
        ]}
        inputs["bold"]["patterns"] = [str(derivative / "{subject_dir}/func/*_bold.nii.gz")]
        write_yaml(config, document)
        project = config.parents[1] / "project.yaml"
        doc = load_yaml(project)
        doc["hpc"] = {"data_roots": [
            {"local_path": str(folder / "sub-007"), "remote_root": f"/redirect/{folder.name}", "sync_enabled": enabled}
            for folder, enabled in ((events, False), (derivative, True))
        ]}
        write_yaml(project, doc)
        cli("run", "slurm", "analysis", "bids", "--run-id", "portable")
        saved = load_yaml(root / "artifacts/runs/portable/run-manifest.yaml")["analysis"]["inputs"]
        cli("hpc", "verify", "data", "--batch", batch.stem)
        paths = verify.call_args.kwargs["paths"]
        for key, remote, placeholder in (("evs", "/sim/events", "{input_root}"), ("bold", "/remote/derivative", "{derivative_root}")):
            with self.subTest(key=key):
                self.assertTrue(any(path.startswith(remote + "/sub-007/func") for path in paths))
                self.assertTrue(saved[key]["patterns"][0].startswith(placeholder + "/"))
                self.assertNotIn(str(root), str(saved[key]))

    def test_batch_projection_refuses_escaping_patterns_only_for_remote_use(self):
        root, cli, verify, _, config = self._scope_fixture()
        document = load_yaml(config)
        patterns = ("{derivative_root}/../derivative/*_bold.nii.gz", str(root / "unmapped/*_bold.nii.gz"))
        for index, pattern in enumerate(patterns):
            document["analysis"]["inputs"]["bold"]["patterns"] = [pattern]
            write_yaml(config, document)
            with self.subTest(pattern=pattern), self.assertRaisesRegex(SystemExit, "pattern"):
                cli("run", "slurm", "analysis", "bids", "--run-id", f"unsafe{index}")
        self.assertEqual(cli("run", "plan", "analysis", "bids", "--run-id", "local")[0], 0)
        verify.assert_not_called()

    def test_batch_projection_relative_workspace_renders_portable_input(self):
        root, _, _, _, config = self._scope_fixture()
        doc = load_yaml(config)
        doc["analysis"]["inputs"]["evs"]["root"] = str(root / "events")
        (root / "events").mkdir()
        write_yaml(config, doc)
        self._run_cli_for_workspace(
            ["run", "slurm", "analysis", "bids", "--project", "project-scope", "--run-id", "relative"],
            workspace_root=root, artifact_root=root / "artifacts", extra_env={"RP_REMOTE_WORKSPACE_ROOT": "remote/workspace"}
        )
        manifest = load_yaml(root / "artifacts/runs/relative/run-manifest.yaml")
        self.assertEqual(manifest["analysis"]["inputs"]["evs"]["root"], "events")

    def test_batch_projection_refuses_overlapping_rows_or_reused_inputs_before_io(self):
        root, cli, verify, batch, config, actions = self._mixed_scope()
        original = batch.read_text()
        doc = load_yaml(config)
        inputs = doc["analysis"]["inputs"]
        (root / "derivative/motion.txt").touch()
        for ev in ("condition_a", "condition_b", "button_press"):
            (root / f"derivative/{ev}.txt").touch()
        for issue in ("Duplicate", "Overlapping", "confounds", "EV"):
            with self.subTest(issue=issue):
                batch.write_text(original + {
                    "Duplicate": original.splitlines()[2] + "\n",
                    "Overlapping": "sub-007\t\ttask-study\t\tbroad\n",
                }.get(issue, ""))
                doc["analysis"]["stages"]["first_level"].pop("run_id", None)
                inputs["confounds"] = {"patterns": ["{derivative_root}/motion.txt"] if issue == "confounds" else []}
                if issue == "EV":
                    inputs["evs"]["patterns"] = ["{input_root}/*{ev_name}.txt"]
                write_yaml(config, doc)
                for command in (("verify", "data"), ("sync", "data", "--selected-only")):
                    with self.assertRaisesRegex(SystemExit, issue):
                        cli("hpc", *command, "--batch", batch.stem)
        verify.assert_not_called()
        actions.assert_not_called()

    def test_first_level_roots_remote_only_keeps_local_form_and_checks_shared_directory(self):
        root, cli, _, _, path = self._scope_fixture()
        configure = ("analysis", "design", "configure", "first-level")
        shared = root / "shared"
        shared.mkdir()
        doc = load_yaml(path)
        doc["analysis"]["inputs"]["evs"]["root"] = str(shared)
        write_yaml(path, doc)
        cli(*configure, "--remote-events-root", "/site/events")
        after = load_yaml(path)["analysis"]["inputs"]["evs"]
        self.assertEqual(after["root"], str(shared))
        self.assertEqual(after["remote_root"], "/site/events")
        original = path.read_bytes()
        with self.assertRaisesRegex(SystemExit, "conflicting remote_root"):
            cli(*configure, "--confounds-root", str(shared), "--remote-confounds-root", "/site/motion")
        self.assertEqual(original, path.read_bytes())

    def test_first_level_roots_remote_only_cannot_choose_between_two_local_roots(self):
        root, cli, _, _, path = self._scope_fixture()
        original = load_yaml(path)
        for key, flag in (("evs", "events"), ("confounds", "confounds")):
            doc = load_yaml(path)
            doc["analysis"]["external_input_roots"] = {"shared": {"local_root": str(root / "study")}}
            doc["analysis"]["inputs"][key].update(
                root=str(root / "derivative"), root_ref="shared", patterns=["{input_root}/file.txt"],
            )
            write_yaml(path, doc)
            before = path.read_bytes()
            with self.subTest(key=key):
                with self.assertRaisesRegex(SystemExit, "root_ref"):
                    cli("analysis", "design", "configure", "first-level", f"--remote-{flag}-root", "/remote/site")
                self.assertEqual(before, path.read_bytes())
            write_yaml(path, original)

    def test_first_level_roots_specialized_change_clears_previous_remote(self):
        root, cli, _, _, path = self._scope_fixture()
        configure = ("analysis", "design", "configure", "first-level")
        shared = root / "shared"
        shared.mkdir()
        cli(*configure, "--events-root", str(shared), "--confounds-root", str(shared),
            "--remote-events-root", "/site/shared", "--remote-confounds-root", "/site/shared")
        original = path.read_bytes()
        with self.assertRaisesRegex(SystemExit, "conflicting remote_root"):
            cli(*configure, "--remote-confounds-root", "/site/other")
        self.assertEqual(original, path.read_bytes())
        cli(*configure, "--confounds-root", str(root / "derivative"))
        declarations = load_yaml(path)["analysis"]["external_input_roots"]
        self.assertEqual(declarations["evs"]["remote_root"], "/site/shared")
        self.assertFalse(declarations["feat_confounds"]["remote_root"])

    def test_batch_projection_external_ev_cannot_authorize_local_shadow_files(self):
        root, cli, verify, batch, config = self._scope_fixture()
        self.enterContext(mock.patch("research_platform.core.cli._load_hpc_profile", return_value=(mock.Mock(), root, "login")))
        actions = self.enterContext(mock.patch("research_platform.core.cli._build_sync_plan_actions", return_value=[]))
        derivative = root / "derivative"
        events = root / "other events"
        events.mkdir()
        for ev in ("condition_a", "condition_b", "button_press"):
            (events / f"{ev}.txt").touch()
            (derivative / "shadow").mkdir(exist_ok=True)
            (derivative / f"shadow/{ev}.txt").write_text("unrelated")
        remote = "/remote/derivative/shadow"
        doc = load_yaml(config)
        analysis = doc["analysis"]
        for key in ("root", "root_ref"):
            evs = {"patterns": ["{input_root}/{ev_name}.txt"]}
            if key == "root":
                evs.update(root=str(events), remote_root=remote)
            else:
                analysis["external_input_roots"] = {"events": {"local_root": str(events), "remote_root": remote}}
                evs.update(root_ref="events", root=str(derivative))
                analysis["inputs"]["evs"] = evs
                write_yaml(config, doc)
                with self.assertRaisesRegex(SystemExit, "root_ref"):
                    cli("hpc", "verify", "data", "--batch", batch.stem)
                del evs["root"]
            analysis["inputs"]["evs"] = evs
            write_yaml(config, doc)
            with self.subTest(key=key):
                self.assertEqual(cli("hpc", "verify", "data", "--batch", batch.stem)[0], 0)
                self.assertIn(remote + "/button_press.txt", verify.call_args.kwargs["paths"])
                _, output = cli("hpc", "sync", "data", "--selected-only", "--batch", batch.stem)
                plan = actions.call_args.kwargs["plan"]
                self.assertEqual(len(plan["entries"]), 3)
                self.assertTrue(all(item["source"].endswith("_bold.nii.gz") for item in plan["entries"]))
                self.assertIn(remote + "/button_press.txt", output)
                cli("run", "slurm", "analysis", "bids", "--run-id", key)
                saved = load_yaml(root / f"artifacts/runs/{key}/run-manifest.yaml")["analysis"]
                rendered = saved["inputs"]["evs"]["root"] if key == "root" else saved["input_roots"]["events"]["path"]
                self.assertEqual(rendered, remote)
                self.assertNotIn(str(root), str(saved["inputs"]))


    def test_implicit_batch_show_identifies_missing_preprocessing_default(self):
        _, cli, _, batch, _, _ = self._mixed_scope()
        self.assertEqual(json.loads(cli("batch", "show")[1])["name"], "sessions")
        batch.with_name("sessions.tsv").unlink()
        with self.assertRaisesRegex(SystemExit, "sessions"):
            cli("batch", "show")
        self.assertEqual(json.loads(cli("batch", "show", "--batch", batch.stem)[1])["name"], batch.stem)

    def test_bids_batch_header_and_explicit_missing_batch(self):
        _, cli, _, batch, _ = self._scope_fixture()
        batch.write_text("subject_id\tsession_id\ttask_id\trun_id\n")
        payload = json.loads(cli("batch", "show", "--batch", batch.stem)[1])
        self.assertEqual(payload["row_count"], 0)
        self.assertEqual(payload["columns"], ["subject_id", "session_id", "task_id", "run_id"])
        with self.assertRaisesRegex(SystemExit, "missing|not found"):
            cli("batch", "show", "--batch", "missing")

    def test_preprocessing_schema_validated_before_remote_checks(self):
        _, cli, verify, batch, config, actions = self._mixed_scope()
        sessions = batch.with_name("sessions.tsv")
        sessions.write_text("subject_id\tsession_id\ttask_id\trnu_id\nsub-007\t\tstudy\t02\n")
        for command in (("verify", "data"), ("sync", "data", "--selected-only")):
            with self.subTest(command=command), self.assertRaisesRegex(SystemExit, "run_id"):
                cli("hpc", *command, "--batch", "sessions")
        preprocessing = config.with_name("preprocessing.yaml")
        document = load_yaml(preprocessing)
        document["preprocessing"].update(
            tool="deepprep", tool_adapter="research_platform.neuro.deepprep.adapter:DeepPrepAdapter",
        )
        write_yaml(preprocessing, document)
        sessions.write_text("subject_id\nsub-007\n")
        with self.assertRaisesRegex(SystemExit, "task_id"):
            cli("hpc", "verify", "data", "--batch", "sessions")
        verify.assert_not_called()
        actions.assert_not_called()

    def test_preprocessing_schema_deepprep_mode_is_explicit(self):
        root, cli, verify, batch, config, _ = self._mixed_scope()
        preprocessing = config.with_name("preprocessing.yaml")
        document = load_yaml(preprocessing)
        document["preprocessing"].update(
            tool="deepprep", tool_adapter="research_platform.neuro.deepprep.adapter:DeepPrepAdapter",
        )
        batch.with_name("sessions.tsv").write_text("subject_id\nsub-007\n")
        expected_files = self.enterContext(mock.patch(
            "research_platform.neuro.deepprep.adapter.DeepPrepAdapter.expected_remote_input_pairs",
            return_value=[[(root / "study/sub-007/anat/sub-007_T1w.nii.gz", "/remote/study/sub-007/anat/sub-007_T1w.nii.gz")]],
        ))
        for options in ("invalid", {"anat_only": False}, {"anat_only": True, "bold_only": True}):
            document["preprocessing"]["tool_options"] = options
            write_yaml(preprocessing, document)
            with self.subTest(options=options), self.assertRaises(SystemExit):
                cli("hpc", "verify", "data", "--batch", "sessions")
        verify.assert_not_called()
        expected_files.assert_not_called()
        document["preprocessing"]["tool_options"] = {"anat_only": True}
        write_yaml(preprocessing, document)
        self.assertEqual(cli("hpc", "verify", "data", "--batch", "sessions")[0], 0)
        expected_files.assert_called_once()
        verify.assert_called_once()

    def test_batch_workflow_verify_and_sync_select_matching_adapter(self):
        root, cli, verify, batch, _, actions = self._mixed_scope()
        for name, workflow, expected in ((None, "preprocess", 4), ("sessions", "preprocess", 4), (batch.stem, "analysis", 3)):
            args = ("--batch", name) if name else ()
            with self.subTest(batch=name):
                code, output = cli("hpc", "verify", "data", *args)
                self.assertEqual(code, 0)
                self.assertIn(f"Workflow: {workflow}", output)
                paths = verify.call_args.kwargs["paths"]
                self.assertEqual(sum(path.endswith(".nii.gz") for path in paths), expected)
                self.assertEqual(sum(path.endswith("_events.txt") for path in paths), 9 if workflow == "analysis" else 0)
                if name:
                    _, output = cli("hpc", "sync", "data", "--selected-only", *args)
                    self.assertIn(f"Workflow: {workflow}", output)
                    entries = actions.call_args.kwargs["plan"]["entries"]
                    self.assertEqual(sum(entry["destination"].endswith(".nii.gz") for entry in entries), expected)
                    self.assertEqual(len(entries), 12 if workflow == "analysis" else 4)

    def test_batch_workflow_ambiguous_or_conflicting_names_stop_before_io(self):
        _, cli, verify, batch, config, actions = self._mixed_scope()
        commands = (("hpc", "verify", "data"), ("hpc", "sync", "data", "--selected-only"))
        for command in commands:
            for args in (
                ("--batch", "custom"), ("--batch", "sessions", "--workflow", "analysis"),
                ("--batch", batch.stem, "--workflow", "preprocess"),
            ):
                with self.subTest(command=command, args=args), self.assertRaisesRegex(SystemExit, "workflow"):
                    cli(*command, *args)
        for args in (("--workflow", "analysis"), ("--batch", "custom")):
            with self.subTest(args=args), self.assertRaisesRegex(SystemExit, "selected-only"):
                cli("hpc", "sync", "data", *args)
        for args in (("--workflow", "preprocess", "--workflow", "analysis"), ("--batch", " ")):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                cli("hpc", "verify", "data", *args)
        verify.assert_not_called()
        actions.assert_not_called()
        for command in commands:
            for workflow in ("analysis", "preprocess"):
                _, output = cli(*command, "--batch", "custom", "--workflow", workflow)
                self.assertIn(f"Workflow: {workflow}", output)
        document = load_yaml(config)
        document["analysis"]["stages"]["first_level"]["default_batch"] = "sessions"
        write_yaml(config, document)
        with self.assertRaisesRegex(SystemExit, "workflow"):
            cli("hpc", "verify", "data", "--batch", "sessions")
        self.assertIn("Workflow: preprocess", cli("hpc", "verify", "data", "--workflow", "preprocess")[1])

    def test_batch_workflow_keeps_raw_preprocessing_and_derivative_analysis_separate(self):
        root, cli, verify, batch, config, actions = self._mixed_scope()
        preprocessing = config.with_name("preprocessing.yaml")
        document = load_yaml(preprocessing)
        document["preprocessing"].update(
            tool="deepprep", tool_adapter="research_platform.neuro.deepprep.adapter:DeepPrepAdapter",
            tool_options={"bold_only": True},
        )
        write_yaml(preprocessing, document)
        batch.with_name("sessions.tsv").write_text("subject_id\tsession_id\ttask_id\trun_id\nsub-007\t\ttask-study\t\n")
        raw = root / "study/sub-007/func/sub-007_task-study_run-02_bold.nii.gz"
        raw.parent.mkdir(parents=True)
        raw.touch()
        cli("hpc", "verify", "data")
        raw_paths = verify.call_args.kwargs["paths"]
        self.assertIn("/remote/study/sub-007/func/" + raw.name, raw_paths)
        self.assertNotIn("/remote/derivative", raw_paths)
        cli("hpc", "sync", "data", "--selected-only", "--batch", "sessions")
        self.assertEqual([entry["source"] for entry in actions.call_args.kwargs["plan"]["entries"]], [str(raw)])
        _, report = cli("hpc", "verify", "data", "--workflow", "analysis")
        self.assertIn(f"Batch: {batch.stem}", report)
        self.assertIn("/remote/derivative", verify.call_args.kwargs["paths"])
        self.assertNotIn("/remote/study/sub-007/func/" + raw.name, verify.call_args.kwargs["paths"])

    def test_batch_workflow_rejects_invalid_analysis_before_sync_or_verification(self):
        _, cli, verify, batch, config, actions = self._mixed_scope()
        original = config.read_bytes()
        model = config.parent / "analysis/models/task_glm.yaml"
        # Leave tool resolution with no selector that could independently require row checks.
        for field, value, error in (
            ("stages.first_level.model_ref", "undefined", "model"),
            ("stages.first_level.model_ref", False, "model_ref"),
            ("stages.first_level.tool", {}, "tool"),
            ("stages.first_level.subject_id", ["007", ""], "subject_id"),
            ("defaults.model_ref", "undefined", "model"),
            ("stages.first_level.tool", "undefined", "tool"),
            ("stages.first_level.tool", "fmripost_aroma", "adapter"),
            ("defaults.tool", "undefined", "tool"),
            ("tools.feat.adapter", "invalid", "adapter"),
            ("tools.feat.adapter", "research_platform.neuro.fmripost_aroma.adapter:FmripostAromaAdapter", "adapter"),
            ("stages.first_level", None, "stage"),
            ("stages.first_level", {}, "stage"),
            ("defaults.stage", "not_first", "first_level"),
            ("stages", None, "stages"),
            ("defaults", None, "defaults"),
            ("tools", None, "tools"),
            ("stages.first_level.validation", None, "validation"),
            ("inputs", None, "inputs"),
            ("inputs.evs", None, "evs"),
            ("model.ev_order", [], "ev_order"),
        ):
            config.write_bytes(original)
            path = model if field.startswith("model.") else config
            document = load_yaml(path)
            target = document.get("analysis", document)
            if "tool" in field:
                stage = target["stages"]["first_level"]
                stage.pop("task_id")
                stage.pop("run_id")
                target["tools"]["fmripost_aroma"] = {
                    "adapter": "research_platform.neuro.fmripost_aroma.adapter:FmripostAromaAdapter"
                }
            if field == "defaults.stage":
                target["stages"][value] = target["stages"].pop("first_level")
            *parents, key = field.split(".")
            for parent in parents:
                target = target[parent]
            target[key] = value
            write_yaml(path, document)
            for command in (
                ("verify", "data", "--workflow", "analysis"),
                ("verify", "data", "--batch", batch.stem),
                ("sync", "data", "--selected-only", "--workflow", "analysis", "--batch", batch.stem),
            ):
                with self.subTest(field=field, value=value, command=command), self.assertRaisesRegex(SystemExit, error):
                    cli("hpc", *command)
        verify.assert_not_called()
        actions.assert_not_called()

    def test_batch_workflow_unrelated_null_analysis_stage_does_not_break_preprocessing(self):
        _, cli, verify, _, config, _ = self._mixed_scope()
        document = load_yaml(config)
        document["analysis"]["stages"]["first_level"] = None
        write_yaml(config, document)
        _, output = cli("hpc", "verify", "data", "--workflow", "preprocess", "--batch", "sessions")
        self.assertIn("Workflow: preprocess", output)
        self.assertEqual(sum(path.endswith(".nii.gz") for path in verify.call_args.kwargs["paths"]), 4)

    def test_batch_workflow_explicit_workflow_needs_more_than_roots(self):
        _, cli, verify, _, config, _ = self._mixed_scope()
        preprocessing = config.with_name("preprocessing.yaml")
        document = load_yaml(preprocessing)
        del document["preprocessing"]["tool_adapter"]
        write_yaml(preprocessing, document)
        with self.assertRaisesRegex(SystemExit, "adapter"):
            cli("hpc", "verify", "data", "--workflow", "preprocess")
        verify.assert_not_called()
        _, report = cli("hpc", "verify", "data")
        self.assertIn("Rows checked: 0", report)
        verify.assert_called_once()

    def test_batch_workflow_explicit_preprocessing_batch_must_exist_and_have_rows(self):
        _, cli, verify, batch, config, actions = self._mixed_scope()
        config.unlink()
        for name in ("missing", "empty"):
            if name == "empty":
                batch.with_name("empty.tsv").write_text("subject_id\tsession_id\n")
            for command in (("hpc", "verify", "data"), ("hpc", "sync", "data", "--selected-only")):
                with self.subTest(command=command, name=name), self.assertRaisesRegex(SystemExit, "missing or empty"):
                    cli(*command, "--batch", name)
        verify.assert_not_called()
        actions.assert_not_called()

    def test_analysis_batch_publication_preserves_names_through_run_manifest(self):
        root, cli, _, batch, _ = self._scope_fixture()
        for index, name in enumerate(("0007", "étude 01+02")):
            run = f"labels-{index}"
            cli("batch", "discover", "analysis", "bids", "--batch", name)
            cli("run", "plan", "analysis", "bids", "--batch", name, "--run-id", run)
            saved = load_yaml(root / "artifacts/runs" / run / "run-manifest.yaml")["batch"]
            self.assertEqual(saved["name"], name)
            self.assertEqual(root / saved["source_path"], batch.with_name(f"{name}.tsv"))
            self.assertEqual(root / saved["path"], root / "artifacts/runs" / run / "inputs" / f"{name}-filtered.tsv")
        for name in ("${BATCH}", "left${BATCH:-other}", "{}", "left\u2028right", "left\u2029right"):
            with self.subTest(name=name), self.assertRaisesRegex(SystemExit, "batch"):
                cli("batch", "discover", "analysis", "bids", "--batch", name)
            self.assertFalse(batch.with_name(f"{name}.tsv").exists())

    def test_analysis_batch_publication_rejects_conflicts_before_planning(self):
        root, cli, _, batch, config = self._scope_fixture()
        curated = batch.read_bytes()
        for command in (
            ("batch", "discover", "analysis", "bids"),
            ("run", "submit", "analysis", "bids", "--discover", "--run-id", "conflict"),
        ):
            with self.subTest(command=command), self.assertRaisesRegex(SystemExit, "--batch"):
                cli(*command)
            self.assertEqual(batch.read_bytes(), curated)
        self.assertFalse((root / "artifacts/runs/conflict/run-manifest.yaml").exists())

        outside = root / "outside"
        outside.with_suffix(".tsv").write_bytes(curated)
        sentinel = root / "outside-filtered.tsv"
        sentinel.write_text("preserve")
        for configured in (False, True):
            args = [] if configured else ["--batch", str(outside)]
            if configured:
                document = load_yaml(config)
                document["analysis"]["stages"]["first_level"]["default_batch"] = str(outside)
                write_yaml(config, document)
            run_id = f"outside-{configured}"
            with self.subTest(configured=configured), self.assertRaisesRegex(SystemExit, "batch"):
                cli("run", "plan", "analysis", "bids", "--run-id", run_id, *args)
            self.assertEqual(sentinel.read_text(), "preserve")
            self.assertFalse((root / "artifacts/runs" / run_id / "run-manifest.yaml").exists())

    def test_bids_requires_a_profile_before_planning_or_discovery(self):
        root, cli, _, batch, _ = self._scope_fixture()
        runs = root / "artifacts/runs"
        for mode, extra in (
            ("slurm", ()), ("submit", ()), ("submit", ("--execute",)),
            ("submit", ("--discover", "--batch", "new")),
        ):
            for options in (("--role=robot",), ("--config", "unused.yaml"), ("--config=unused.yaml", "--role=login")):
                with self.subTest(mode=mode, extra=extra, options=options):
                    with self.assertRaisesRegex(SystemExit, "--profile"):
                        cli("run", mode, "analysis", "bids", "--run-id", "fresh", *options, *extra)
                    self.assertFalse(runs.exists())
                    self.assertFalse(batch.with_name("new.tsv").exists())

    def test_bids_submission_rejects_contradictory_feat_acknowledgement(self):
        root, cli, _, _, _ = self._scope_fixture()

        def mismatch(plan):
            return _successful_submit(plan) | {"stdout": "517\n"}

        with (
            mock.patch("research_platform.core.cli.execute_stage_plan", side_effect=_successful_stage),
            mock.patch("research_platform.core.cli.execute_submit_plan", side_effect=mismatch) as submit,
        ):
            code, output = cli("run", "submit", "analysis", "bids", "--run-id", "mismatch", "--execute")
        submit.assert_called_once()
        self.assertEqual(code, 1)
        self.assertIn("scheduler", output)
        status = load_yaml(root / "artifacts/runs/mismatch/status.yaml")
        self.assertEqual((status["state"], status["job_id"]), ("submit-uncertain", ""))

    def test_bids_submission_keeps_the_reviewed_profile_when_omitted(self):
        root, cli, _, _, _ = self._scope_fixture()
        config = root / "synthetic.yaml"
        write_yaml(config, {"profiles": {"site": {"host": "cluster.example", "user": "researcher"}}})
        base = ("run", "submit", "analysis", "bids", "--run-id", "review")
        with mock.patch.dict(os.environ, {"RP_HPC_PROFILE": "site"}):
            cli(*base, "--config", str(config), "--role", "login")
        with (
            mock.patch("research_platform.core.cli.execute_stage_plan", side_effect=_successful_stage) as stage,
            mock.patch("research_platform.core.cli.execute_submit_plan", side_effect=_successful_submit),
        ):
            self.assertEqual(cli(*base, "--execute")[0], 0)
        stage.assert_called_once()

    def test_bids_submission_reuses_reviewed_selection_without_current_defaults(self):
        root, cli, _, batch, config = self._scope_fixture()
        base = ("analysis", "bids", "--run-id", "review")
        cli("run", "submit", *base, "--subject-id", "007", "--output-desc", "Demo", "--empty-ev-policy", "fail")
        for flag, value in (("--subject-id", "009"), ("--row-run-id", "2"), ("--task-id", "rest"),
                            ("--output-desc", "Other"), ("--empty-ev-policy", "as_zero"), ("--input-run", "other")):
            with self.subTest(flag=flag), self.assertRaises(SystemExit):
                cli("run", "submit", *base, flag, value, "--execute")
        config.write_text("analysis: {}\n")
        batch.unlink()
        with (
            mock.patch("research_platform.core.cli.build_stage_plan", side_effect=AssertionError),
            mock.patch("research_platform.core.cli.execute_stage_plan", side_effect=_successful_stage) as stage,
            mock.patch("research_platform.core.cli.execute_submit_plan", side_effect=_successful_submit) as submit,
        ):
            code, _ = cli("run", "submit", *base, "--subject-id", "sub-007", "--row-run-id", "run-02",
                          "--task-id", "task-study", "--execute")
        self.assertEqual(code, 0)
        stage.assert_called_once()
        submit.assert_called_once()
        self.assertEqual(load_yaml(root / "artifacts/runs/review/status.yaml")["state"], "submitted")

    def test_bids_submission_discovery_requires_unused_id(self):
        root, cli, _, batch, _ = self._scope_fixture()
        cli("run", "slurm", "analysis", "bids", "--run-id", "existing")
        (root / "artifacts/runs/.claimed.claim").mkdir()
        for run_id in ("../invalid", "existing", "claimed"):
            with self.subTest(run_id=run_id):
                with self.assertRaises(SystemExit):
                    cli("run", "submit", "analysis", "bids", "--run-id", run_id, "--discover", "--batch", "new")
                self.assertFalse(batch.with_name("new.tsv").exists())

    def test_bids_submission_reserves_run_id_during_discovery(self):
        root, cli, _, batch, _ = self._scope_fixture()
        command = ("run", "submit", "analysis", "bids", "--discover", "--run-id", "same")
        publish = bids_batches.publish

        def overlap(path, *args, **kwargs):
            if path.name == "first.tsv":
                with self.assertRaisesRegex(SystemExit, "claim"):
                    cli(*command, "--batch", "second")
            return publish(path, *args, **kwargs)

        with mock.patch.object(bids_batches, "publish", side_effect=overlap):
            self.assertEqual(cli(*command, "--batch", "first")[0], 0)
        self.assertTrue(batch.with_name("first.tsv").is_file())
        self.assertFalse(batch.with_name("second.tsv").exists())
        self.assertFalse((root / "artifacts/runs/.same.claim").exists())

    def test_bids_submission_checks_transfer_and_saved_identity_before_dispatch(self):
        root, cli, _, _, _ = self._scope_fixture()
        for name, result in (("nonzero", {"ok": True, "returncode": 7}), ("bool", {"ok": True, "returncode": False}),
                             ("missing", {"ok": True}), ("invalid", None), ("io", OSError("transfer failed")),
                             ("no-evidence", {"ok": True, "returncode": 0}),
                             ("changed", None), ("failed-command", None), ("wrong-order", None), ("missing-command", None)):
            run = root / "artifacts/runs" / name

            def transfer(plan):
                if name == "changed":
                    (run / "hpc/stage/submit.sbatch").write_bytes(b"changed")
                    return _successful_stage(plan)
                if name in {"failed-command", "wrong-order", "missing-command"}:
                    report = _successful_stage(plan)
                    if name == "failed-command":
                        report["commands"][-1]["returncode"] = 5
                    elif name == "wrong-order":
                        report["commands"].reverse()
                    else:
                        report["commands"].pop()
                    return report
                if isinstance(result, Exception):
                    raise result
                return result

            with self.subTest(name=name), mock.patch("research_platform.core.cli.execute_stage_plan", side_effect=transfer):
                try:
                    code, _ = cli("run", "submit", "analysis", "bids", "--run-id", name, "--execute")
                except SystemExit as exc:
                    code = exc.code
                self.assertNotEqual(code, 0)
                self.assertFalse((run.parent / f".{name}.claim").exists())
                state = load_yaml(run / "status.yaml")["state"]
                self.assertEqual(state, "planned" if name == "changed" else "stage-failed")

    def test_slurm_analysis_batch_tracks_staged_input_in_separate_remote_root(self):
        root, _, _, batch, _ = self._scope_fixture()
        name = "étude 007"
        batch.with_name(f"{name}.tsv").write_bytes(batch.read_bytes())
        for mode in ("slurm", "submit"):
            code, _ = self._run_cli_for_workspace(
                ["run", mode, "analysis", "bids", "--project", "project-scope", "--batch", name, "--run-id", mode],
                workspace_root=root, artifact_root=root / "artifacts",
                extra_env={"RP_REMOTE_ARTIFACTS_ROOT": "/cluster/scratch"},
            )
            self.assertEqual(code, 0)
            run = root / "artifacts/runs" / mode
            local = run / "inputs" / f"{name}-filtered.tsv"
            saved = load_yaml(run / "run-manifest.yaml")
            selected = saved["batch"]
            expected = f"/cluster/scratch/runs/{mode}/inputs/{local.name}"
            self.assertEqual(selected["path"], expected)
            self.assertEqual(selected["local_path"], str(local.relative_to(root)))
            self.assertIn(f"batch_manifest={expected}", saved["execution"]["command"])
            self.assertIn(f"batch_manifest={expected}", (run / "submit.sbatch").read_text())
            self.assertEqual(hashlib.sha256(local.read_bytes()).hexdigest(), selected["source_sha256"])
            if mode == "submit":
                stage = run / "hpc/stage"
                self.assertEqual((stage / "inputs" / local.name).read_bytes(), local.read_bytes())
                self.assertIn("submission_identity", saved)
                saved.pop("submission_identity")
                self.assertEqual((stage / "run-manifest.yaml").read_bytes(), dump_yaml(saved).encode())

    def test_effective_scope_invalid_config_stops_before_discovery_and_planning(self):
        root, cli, verify, batch, config = self._scope_fixture()
        discover = self.enterContext(mock.patch(
            "research_platform.neuro.fsl.feat.adapter.FeatAnalysisAdapter.discover_batch_rows",
            side_effect=AssertionError("unexpected discovery"),
        ))
        original = config.read_bytes()
        for section, field, value in (
            ("defaults", "stage", " first_level "),
            ("defaults", "model_ref", " task_glm "),
            ("defaults", "tool", False),
            ("first_level", "tool", 0),
            ("first_level", "model_ref", []),
            ("first_level", "model_ref", " task_glm "),
            ("first_level", "task_id", []),
            ("first_level", "task_id", [""]),
            ("first_level", "subject_id", ["007", ""]),
            ("first_level", "session_id", [" "]),
            ("first_level", "run_id", False),
        ):
            config.write_bytes(original)
            document = load_yaml(config)
            analysis = document["analysis"]
            target = analysis["defaults"] if section == "defaults" else analysis["stages"][section]
            target[field] = value
            write_yaml(config, document)
            with self.subTest(section=section, field=field, value=value):
                code, output = cli("config", "validate")
                self.assertEqual(code, 1, output)
                self.assertIn(field, output)
            for command in (
                ("batch", "discover", "analysis", "bids", "--batch", "invalid"),
                ("run", "plan", "analysis", "bids", "--run-id", "invalid"),
                ("hpc", "verify", "data"),
            ):
                with self.subTest(command=command, field=field, value=value), self.assertRaisesRegex(SystemExit, field):
                    cli(*command)
        verify.assert_not_called()
        discover.assert_not_called()
        self.assertFalse(batch.with_name("invalid.tsv").exists())
        self.assertFalse((root / "artifacts/runs/invalid").exists())

    def _assert_invalid_analysis(self, cli, error, *, check_verify=True):
        with self.subTest(command="config validate"):
            code, output = cli("config", "validate")
            self.assertEqual(code, 1, output)
            self.assertIn(error, output)
        commands = [
            ("run", "plan", "analysis", "bids", "--run-id", "invalid"),
            ("run", "slurm", "analysis", "bids", "--run-id", "invalid"),
            ("batch", "discover", "analysis", "bids", "--batch", "invalid"),
        ]
        if check_verify:
            commands.append(("hpc", "verify", "data", "--workflow", "analysis"))
        for command in commands:
            with self.subTest(command=command), self.assertRaisesRegex(SystemExit, error):
                cli(*command)

    def test_model_authoring_validates_only_the_effective_tool(self):
        _, cli, _, _, config = self._scope_fixture()
        document = load_yaml(config)
        analysis = document["analysis"]
        tools = analysis["tools"]
        tools["other"] = dict(tools["feat"])
        tools["invalid"] = {"adapter": "research_platform.core.config:parse_yaml"}
        for default in ("other", "invalid", " feat ", False, None):
            analysis["defaults"]["tool"] = default
            write_yaml(config, document)
            for target in ("task_glm", "--all"):
                command = ("analysis", "model", "validate", target)
                with self.subTest(default=default, target=target), self.assertRaisesRegex(SystemExit, "tool"):
                    cli(*command)
                with self.subTest(default=default, target=target, override="feat"):
                    code, output = cli(*command, "--tool", "feat")
                    self.assertEqual(code, 0)
                    self.assertEqual(json.loads(output)["tool"], "feat")

    def test_model_authoring_rejects_ambiguous_explicit_tool_before_writes(self):
        _, cli, _, _, config = self._scope_fixture()
        document = load_yaml(config)
        tools = document["analysis"]["tools"]
        tools["other"] = dict(tools["feat"])
        write_yaml(config, document)
        for command in (
            ("validate", "task_glm"), ("validate", "--all"), ("show", "task_glm"),
            ("init", "draft", "--template", "basic"), ("copy", "task_glm", "copied"),
        ):
            for args in (("other",), (" feat ",), ("",), ("other", "--tool", "feat"), ("feat", "--tool", "feat")):
                with self.subTest(command=command, args=args), self.assertRaises(SystemExit):
                    cli("analysis", "model", *command, "--tool", *args)
        self.assertFalse((config.parent / "analysis/models/draft.yaml").exists())
        self.assertFalse((config.parent / "analysis/models/copied.yaml").exists())

    def test_invalid_model_lists_and_weights_stop_config_and_planning(self):
        root, cli, verify, batch, config = self._scope_fixture()
        path = config.parent / "analysis/models/task_glm.yaml"
        document = load_yaml(path)
        for field, value in (
            ("derivative_on", "condition_a condition_b"),
            ("nonconvolved", None),
            ("contrasts", [{"name": "diff", "weights": [1, "-1e-900", 0]}]),
        ):
            with self.subTest(field=field):
                write_yaml(path, {"model": document["model"] | {field: value}})
                self.assertEqual(cli("analysis", "model", "validate", "task_glm")[0], 1)
                self._assert_invalid_analysis(cli, field)
        verify.assert_not_called()
        self.assertFalse((root / "artifacts/runs/invalid").exists())
        self.assertFalse(batch.with_name("invalid.tsv").exists())

    def test_analysis_model_identity_cannot_be_shadowed_by_other_files(self):
        root, cli, verify, batch, config = self._scope_fixture()
        path = config.parent / "analysis/models/task_glm.yaml"
        document = load_yaml(path)
        document["model"]["contrasts"][0]["weights"] = [-1, 0, 0]
        for stem, name in (("AAA", "task_glm"), ("zzz", "task_glm"), ("zzz", " zzz "), ("zzz", ""), ("zzz", None)):
            other = path.with_name(f"{stem}.yaml")
            document["model"]["name"] = name
            write_yaml(other, document)
            with self.subTest(stem=stem, name=name):
                self._assert_invalid_analysis(cli, "model.name")
                self.assertEqual(cli("analysis", "model", "validate", "--all")[0], 1)
                self.assertEqual(cli("analysis", "model", "validate", "task_glm")[0], 0)
            other.unlink()
        verify.assert_not_called()
        self.assertFalse((root / "artifacts/runs/invalid").exists())
        self.assertFalse(batch.with_name("invalid.tsv").exists())

    def test_analysis_model_identity_requires_model_mapping_only_for_analysis(self):
        _, cli, _, _, config, _ = self._mixed_scope()
        path = config.parent / "analysis/models/task_glm.yaml"
        write_yaml(path, load_yaml(path)["model"])
        self.assertEqual(cli("analysis", "model", "validate", "--all")[0], 1)
        with self.assertRaisesRegex(SystemExit, "model.name"):
            cli("hpc", "verify", "data", "--workflow", "analysis")
        self.assertIn("Workflow: preprocess", cli("hpc", "verify", "data", "--workflow", "preprocess")[1])

    def test_analysis_selected_tool_must_match_adapter_and_profile(self):
        _, cli, verify, _, config = self._scope_fixture()
        document = load_yaml(config)
        analysis = document["analysis"]
        for tool, settings, error in (
            ("another", dict(analysis["tools"]["feat"]), "adapter"),
            ("fmripost_aroma", {"adapter": "research_platform.neuro.fmripost_aroma.adapter:FmripostAromaAdapter",
                                "runtime_profile": "fsl"}, "adapter"),
            ("unavailable", {"adapter": "missing", "runtime_profile": "fsl"}, "adapter"),
            ("feat", dict(analysis["tools"]["feat"], runtime_profile="missing"), "tool_profiles"),
        ):
            analysis["stages"]["first_level"]["tool"] = tool
            analysis["tools"][tool] = settings
            write_yaml(config, document)
            with self.subTest(tool=tool):
                self._assert_invalid_analysis(cli, error, check_verify=tool != "feat")
        verify.assert_not_called()

    def test_bids_profile_analysis_keeps_host_and_tool_environments_separate(self):
        for target in ("cli._load_default_hpc_settings", "cli.apply_hpc_target_defaults", "config.apply_hpc_target_defaults"):
            self.enterContext(mock.patch("research_platform.core." + target, return_value=None))
        root, cli, _, _, config = self._scope_fixture()
        analysis = load_yaml(config)
        analysis["analysis"]["tools"]["feat"]["runtime_profile"] = "custom"
        write_yaml(config, analysis)
        path = config.with_name("compute.yaml")
        compute = load_yaml(path, resolve_env=False)["compute"]
        compute["slurm"]["environment"] = {"LAB_CACHE": "/host/cache"}
        profile = compute["tool_profiles"]["fsl"]["slurm"]
        for backend in ("native", "apptainer"):
            block = {"execution_backend": backend, "environment": {"LAB_CACHE": "/tool/cache", "NOTE": "inside"}}
            if backend == "apptainer":
                block["container"] = profile["container"]
            compute["tool_profiles"] = {"custom": {"slurm": block}}
            write_yaml(path, {"compute": compute})
            with self.subTest(backend=backend):
                self.assertEqual(cli("run", "slurm", "analysis", "bids", "--run-id", backend)[0], 0)
                run = root / "artifacts/runs" / backend
                saved = load_yaml(run / "run-manifest.yaml")["tool"]["runtime_profile"]
                self.assertEqual(saved["config"]["slurm"]["environment"], block["environment"])
                script = (run / "submit.sbatch").read_text()
                self.assertIn("/host/cache", script)
                self.assertNotIn("/tool/cache", script)
                self.assertNotIn("NOTE=", script)
        for key, value in (("environment", []), ("container", {"enabled": True}), ("execution_backend", None)):
            compute["tool_profiles"] = {"custom": {"local": {key: value}}}
            write_yaml(path, {"compute": compute})
            with self.subTest(key=key), self.assertRaisesRegex(SystemExit, key):
                cli("run", "plan", "analysis", "bids", "--run-id", f"bad-{key}")
        for field, block in (
            ("FSLOUTPUTTYPE", {"environment": {"FSLOUTPUTTYPE": "ANALYZE"}}),
            ("image", {"execution_backend": "apptainer", "container": {"enabled": True}}),
        ):
            compute["tool_profiles"] = {"custom": {"slurm": block}}
            write_yaml(path, {"compute": compute})
            with self.subTest(field=field), self.assertRaisesRegex(SystemExit, field):
                cli("run", "slurm", "analysis", "bids", "--run-id", f"bad-{field}")

    def test_analysis_selected_tool_without_profile_table_keeps_existing_defaults(self):
        root, cli, _, _, config = self._scope_fixture()
        compute = config.with_name("compute.yaml")
        document = load_yaml(compute)
        del document["compute"]["tool_profiles"]
        write_yaml(compute, document)
        cli("run", "plan", "analysis", "bids", "--run-id", "implicit")
        saved = load_yaml(root / "artifacts/runs/implicit/run-manifest.yaml")
        self.assertEqual(saved["tool"]["runtime_profile"], {"name": "fsl", "config": {}})

    def test_analysis_selected_tool_rejects_invalid_adapter_factory(self):
        _, cli, _, _, config = self._scope_fixture()
        document = load_yaml(config)
        document["analysis"]["tools"]["feat"]["adapter"] = "research_platform.core.config:parse_yaml"
        write_yaml(config, document)
        with self.assertRaisesRegex(SystemExit, "adapter"):
            cli("run", "plan", "analysis", "bids", "--run-id", "invalid")

    def test_analysis_selected_model_validation_follows_overrides(self):
        root, cli, verify, batch, config = self._scope_fixture()
        path = config.parent / "analysis/models/task_glm.yaml"
        alternate = load_yaml(path)
        alternate["model"].update(name="alternate", ev_order=[])
        write_yaml(path.with_name("alternate.yaml"), alternate)
        self.assertEqual(cli("config", "validate")[0], 0)
        with self.assertRaisesRegex(SystemExit, "ev_order"):
            cli("run", "plan", "analysis", "bids", "--model", "alternate", "--run-id", "invalid")
        document = load_yaml(config)
        document["analysis"]["stages"]["first_level"]["model_ref"] = "alternate"
        write_yaml(config, document)
        self._assert_invalid_analysis(cli, "ev_order")
        with self.assertRaisesRegex(SystemExit, "ev_order"):
            cli("run", "submit", "analysis", "bids", "--discover", "--batch", "invalid", "--run-id", "auto")
        verify.assert_not_called()
        self.assertFalse(batch.with_name("invalid.tsv").exists())
        self.assertFalse((root / "artifacts/runs/invalid").exists())
        cli("run", "plan", "analysis", "bids", "--model", "task_glm", "--run-id", "chosen")
        saved = load_yaml(root / "artifacts/runs/chosen/run-manifest.yaml")
        self.assertEqual(saved["analysis"]["model_ref"], "task_glm")

    def test_effective_scope_preserves_selected_model_and_cli_override(self):
        root, cli, verify, _, config = self._scope_fixture()
        model = config.parent / "analysis/models/task_glm.yaml"
        alternate = load_yaml(model)
        alternate["model"]["name"] = "Second"
        alternate["model"]["contrasts"][0]["weights"] = [-1, 0, 0]
        write_yaml(model.with_name("Second.yaml"), alternate)
        document = load_yaml(config)
        stage = document["analysis"]["stages"]["first_level"]
        stage.update(model_ref="Second", task_id=["study", "task-rest"], run_id=["run-01", "02"])
        write_yaml(config, document)
        for expected, args in (("Second", ()), ("task_glm", ("--model", "task_glm"))):
            cli("run", "plan", "analysis", "bids", "--run-id", expected, *args)
            saved = load_yaml(root / "artifacts/runs" / expected / "run-manifest.yaml")
            self.assertEqual(saved["analysis"]["model_ref"], expected)
            self.assertEqual(saved["analysis"]["model"]["name"], expected)
            weights = saved["analysis"]["model"]["contrasts"][0]["weights"]
            self.assertEqual(weights, [-1, 0, 0] if expected == "Second" else [1, 0, 0])
            self.assertEqual(saved["batch"]["row_count"], 12)
        cli("hpc", "verify", "data")
        self.assertEqual(sum(path.endswith(".nii.gz") for path in verify.call_args.kwargs["paths"]), 12)

    def test_effective_scope_dataset_aliases_and_nullable_overrides(self):
        root, cli, verify, batch, config = self._scope_fixture()
        document = load_yaml(config)
        document["analysis"]["stages"]["first_level"].update(
            task_id=None, model_ref=None, tool=None, run_id=["run-01", "02"]
        )
        write_yaml(config, document)
        dataset = config.with_name("dataset.yaml")
        document = load_yaml(dataset)
        document["dataset"]["task_label"] = "rest"
        write_yaml(dataset, document)
        cli("batch", "discover", "analysis", "bids", "--batch", "alias")
        discovered = batch.with_name("alias.tsv").read_text().splitlines()
        self.assertEqual(len(discovered), 7)
        self.assertTrue(all("task-rest" in row for row in discovered[1:]))
        document["dataset"].update(task_id="study", task="task-study")
        write_yaml(dataset, document)
        for command in (("hpc", "verify", "data"), ("run", "slurm", "analysis", "bids", "--run-id", "conflict")):
            with self.assertRaisesRegex(SystemExit, "task"):
                cli(*command)
        verify.assert_not_called()
        cli("run", "plan", "analysis", "bids", "--run-id", "override", "--task-id", "study")
        saved = load_yaml(root / "artifacts/runs/override/run-manifest.yaml")
        self.assertEqual(saved["batch"]["row_count"], 6)
        cli("hpc", "verify", "data", "--task-id", "study")
        self.assertEqual(sum(path.endswith(".nii.gz") for path in verify.call_args.kwargs["paths"]), 6)

    def test_effective_scope_discovery_plan_slurm_and_verify(self):
        root, cli, verify, batch, config = self._scope_fixture()
        for mode in ("plan", "slurm"):
            code, _ = cli("run", mode, "analysis", "bids", "--run-id", mode)
            self.assertEqual(code, 0)
            manifest = load_yaml(root / "artifacts/runs" / mode / "run-manifest.yaml")
            selected = manifest["batch"]
            self.assertEqual(selected["row_count"], 3)
            self.assertEqual(selected["source_row_count"], 12)
            self.assertEqual(selected["filters"], {"task_id": ["task-study"], "run_id": ["run-02"]})
            self.assertEqual(manifest["selection"]["run_id"], "run-02")
            if mode == "plan":
                self.assertNotIn("local_path", selected)
            rendered = (root / selected["local_path" if mode == "slurm" else "path"]).read_bytes()
            self.assertEqual(hashlib.sha256(rendered).hexdigest(), selected["source_sha256"])
            self.assertEqual(rendered.count(b"task-study\trun-02\t  keep  "), 3)
        self.assertEqual(cli("hpc", "verify", "data")[0], 0)
        images = [name for name in verify.call_args.kwargs["paths"] if name.endswith(".nii.gz")]
        self.assertEqual(len(images), 3)
        self.assertTrue(all("task-study_run-02" in name for name in images))
        self.assertEqual(cli("batch", "discover", "analysis", "bids", "--batch", "selected")[0], 0)
        self.assertEqual(batch.with_name("selected.tsv").read_text().count("task-study\trun-02"), 3)
        curated = batch.read_bytes()
        self.assertEqual(cli("run", "submit", "analysis", "bids", "--discover", "--batch", "selected", "--run-id", "submit")[0], 0)
        self.assertEqual(batch.with_name("selected.tsv").read_text().count("task-study\trun-02"), 3)
        self.assertEqual(batch.read_bytes(), curated)

    def test_effective_scope_saved_plan_rechecks_batch_before_fsf_generation(self):
        from research_platform.neuro.fsl.feat.runtime import build_runtime_plan
        from research_platform.neuro.fsl.timing import Timing

        root, cli, _, _, _ = self._scope_fixture()
        cli("run", "plan", "analysis", "bids", "--subject-id", "007", "009", "--run-id", "pair")
        manifest = load_yaml(root / "artifacts/runs/pair/run-manifest.yaml")
        args = dict(
            manifest=manifest, workspace_root=str(root), plan_path=str(root / manifest["outputs"]["runtime_plan"]),
            command_script_path=str(root / manifest["outputs"]["command_script"]),
        )
        timing = Timing(120, 2.0, "header", 2.0, "s")
        with mock.patch("research_platform.neuro.fsl.feat.runtime.resolve_timing", return_value=timing):
            result = build_runtime_plan(**args)
        self.assertEqual([step["row"]["subject_id"] for step in result["steps"]], ["sub-007", "sub-009"])
        self.assertTrue(all(step["row"]["label"] == "  keep  " for step in result["steps"]))
        batch = root / manifest["batch"]["path"]
        batch.write_text(batch.read_text().replace("sub-007", "sub-010"))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            build_runtime_plan(**args)

    def test_effective_scope_subject_and_run_flags_override_stage_and_dataset(self):
        root, cli, verify, batch, config = self._scope_fixture()
        document = load_yaml(config)
        stage = document["analysis"]["stages"]["first_level"]
        stage.update(subject_id="010")
        stage.pop("run_id")
        write_yaml(config, document)
        dataset = config.with_name("dataset.yaml")
        document = load_yaml(dataset)
        document["dataset"].update(task_id="rest", run_id="02")
        write_yaml(dataset, document)
        subjects = ("--subject-id", "007", "sub-009")
        cli("run", "plan", "analysis", "bids", *subjects, "--run-id", "fallback")
        saved = load_yaml(root / "artifacts/runs/fallback/run-manifest.yaml")
        self.assertEqual(saved["selection"]["subject_id"], ["sub-007", "sub-009"])
        self.assertEqual((root / saved["batch"]["path"]).read_text().count("task-study\trun-02"), 2)
        cli("run", "plan", "analysis", "bids", *subjects, "--task-id", "rest", "--row-run-id", "01", "--run-id", "flags")
        saved = load_yaml(root / "artifacts/runs/flags/run-manifest.yaml")
        self.assertEqual((root / saved["batch"]["path"]).read_text().count("task-rest\trun-01"), 2)
        cli("hpc", "verify", "data", *subjects, "--task-id", "rest", "--run-id", "01")
        images = [name for name in verify.call_args.kwargs["paths"] if name.endswith(".nii.gz")]
        self.assertEqual(len(images), 2)
        self.assertTrue(all("task-rest_run-01" in name for name in images))

    def test_effective_scope_multi_subject_discovery_ignores_unselected_conflicts(self):
        root, cli, verify, batch, _ = self._scope_fixture()
        image = next((root / "derivative/sub-010").rglob("*_task-study_run-02_*.nii.gz"))
        image.with_name(image.name.replace("_run-", "_acq-B_run-")).touch()
        subjects = ("--subject-id", "007", "009")
        cli("batch", "discover", "analysis", "bids", "--batch", "pair", *subjects)
        self.assertEqual(batch.with_name("pair.tsv").read_text().count("task-study\trun-02"), 2)
        cli("run", "submit", "analysis", "bids", "--discover", "--batch", "pair", *subjects, "--run-id", "pair")
        self.assertEqual(batch.with_name("pair.tsv").read_text().count("task-study\trun-02"), 2)
        with self.assertRaises(SystemExit):
            cli("batch", "discover", "analysis", "bids", "--subject-id", "010")
        verify.assert_not_called()

    def test_effective_scope_missing_local_image_aborts_verification(self):
        root, cli, verify, _, _ = self._scope_fixture()
        next((root / "derivative/sub-007").rglob("*_task-study_run-02_*.nii.gz")).unlink()
        with self.assertRaisesRegex(SystemExit, "sub-007"):
            cli("hpc", "verify", "data")
        verify.assert_not_called()

    def test_effective_scope_unfiltered_batch_keeps_source_path_and_digest(self):
        root, cli, verify, batch, config = self._scope_fixture()
        document = load_yaml(config)
        stage = document["analysis"]["stages"]["first_level"]
        stage.pop("task_id")
        stage.pop("run_id")
        write_yaml(config, document)
        cli("run", "plan", "analysis", "bids", "--run-id", "all")
        saved = load_yaml(root / "artifacts/runs/all/run-manifest.yaml")
        self.assertEqual(root / saved["batch"]["path"], batch)
        self.assertEqual(saved["batch"]["source_sha256"], hashlib.sha256(batch.read_bytes()).hexdigest())
        self.assertEqual(saved["selection"], {})
        self.assertEqual(saved["batch"]["row_count"], 12)

    def test_effective_scope_discovery_rejects_changed_rows_before_planning(self):
        root, cli, _, batch, config = self._scope_fixture()
        document = load_yaml(config)
        document["analysis"]["stages"]["first_level"].pop("run_id")
        write_yaml(config, document)
        link = os.link
        for operation in ("discover", "submit"):
            for change in ("truncate", "replace", "reorder", "columns"):
                name = f"{operation}-{change}"

                def alter(source, target, **kwargs):
                    link(source, target, **kwargs)
                    path = batch.with_name(f"{name}.tsv")
                    if target == path.name:
                        data = path.read_bytes()
                        lines = data.splitlines(keepends=True)
                        self.assertEqual(len(lines), 7)
                        if change == "truncate":
                            data = b"".join(lines[:-1])
                        elif change == "replace":
                            data = data.replace(b"sub-007", b"sub-500")
                        elif change == "columns":
                            data = b"".join(b"\t".join(reversed(line.rstrip(b"\n").split(b"\t"))) + b"\n" for line in lines)
                        else:
                            data = b"".join([lines[0], *reversed(lines[1:])])
                        path.write_bytes(data)

                with self.subTest(name=name), mock.patch.object(os, "link", alter), self.assertRaisesRegex(
                    SystemExit, "changed"
                ):
                    if operation == "discover":
                        cli("batch", "discover", "analysis", "bids", "--batch", name)
                    else:
                        cli("run", "submit", "analysis", "bids", "--discover", "--batch", name, "--run-id", name)
                self.assertFalse((root / "artifacts/runs" / name / "run-manifest.yaml").exists())

    def test_effective_scope_rejects_changed_filtered_bytes_before_binding(self):
        root, cli, _, _, _ = self._scope_fixture()
        link = os.link

        def substitute(source, target, **kwargs):
            link(source, target, **kwargs)
            if target.endswith("-filtered.tsv"):
                path = root / "artifacts/runs/swap/inputs" / target
                path.write_bytes(path.read_bytes().replace(b"sub-007", b"sub-010"))

        with mock.patch.object(os, "link", substitute), self.assertRaisesRegex(SystemExit, "changed"):
            cli("run", "plan", "analysis", "bids", "--run-id", "swap")
        self.assertFalse((root / "artifacts/runs/swap/run-manifest.yaml").exists())

    def test_effective_scope_repeated_and_empty_selectors(self):
        root, cli, verify, batch, _ = self._scope_fixture()
        repeated = ("--subject-id", "007", "--subject-id", "009", "sub-007")
        cli("run", "plan", "analysis", "bids", *repeated, "--task-id", "study", "--task-id", "study", "--run-id", "repeated")
        saved = load_yaml(root / "artifacts/runs/repeated/run-manifest.yaml")
        self.assertEqual(saved["batch"]["filters"]["subject_id"], ["sub-007", "sub-009"])
        cli("batch", "discover", "analysis", "bids", "--batch", "selected", *repeated)
        self.assertEqual(len(batch.with_name("selected.tsv").read_text().splitlines()), 3)
        cli("hpc", "verify", "data", *repeated)
        self.assertEqual(sum(path.endswith(".nii.gz") for path in verify.call_args.kwargs["paths"]), 2)

    def test_effective_scope_rejects_blank_or_conflicting_selector_flags(self):
        _, cli, verify, _, _ = self._scope_fixture()
        for command, options in (
            (("run", "plan", "analysis", "bids"), ("--subject-id", "")),
            (("run", "plan", "analysis", "bids"), ("--row-run-id", "01", "--row-run-id", "02")),
            (("run", "plan", "analysis", "bids"), ("--task-id", "rest", "--task-id", "study")),
            (("hpc", "verify", "data"), ("--session-id", " ")),
            (("hpc", "verify", "data"), ("--run-id", "01", "--run-id", "02")),
            (("batch", "discover", "analysis", "bids"), ("--subject-id", "007", " ")),
        ):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                cli(*command, *options)
        verify.assert_not_called()

    def test_effective_scope_multiple_configured_runs_exclude_unselected_ambiguity(self):
        root, cli, _, batch, config = self._scope_fixture()
        document = load_yaml(config)
        document["analysis"]["stages"]["first_level"]["run_id"] = ["01", "02"]
        write_yaml(config, document)
        image = next((root / "derivative/sub-007").rglob("*_task-study_run-02_*.nii.gz"))
        for variant in ("run-03", "acq-B_run-03"):
            image.with_name(image.name.replace("run-02", variant)).touch()
        cli("batch", "discover", "analysis", "bids", "--batch", "pair")
        self.assertEqual(len(batch.with_name("pair.tsv").read_text().splitlines()), 7)

    def test_effective_scope_requires_canonical_headers_even_without_run_filter(self):
        root, cli, verify, batch, config = self._scope_fixture()
        document = load_yaml(config)
        document["analysis"]["stages"]["first_level"].pop("run_id")
        write_yaml(config, document)
        for name in ("rnu_id", "run", "RUN_ID"):
            batch.write_text(f"subject_id\tsession_id\ttask_id\t{name}\n007\t\tstudy\t01\n")
            with self.subTest(name=name), self.assertRaisesRegex(SystemExit, "run_id"):
                cli("run", "plan", "analysis", "bids", "--run-id", name)
            with self.subTest(name=name), self.assertRaisesRegex(SystemExit, "run_id"):
                cli("hpc", "verify", "data")
        verify.assert_not_called()
        batch.write_text("subject_id\tsession_id\ttask_id\trun_id\n007\t\tstudy\t\n")
        cli("hpc", "verify", "data")
        self.assertEqual(sum(path.endswith(".nii.gz") for path in verify.call_args.kwargs["paths"]), 2)

    def test_effective_scope_rejects_partial_and_blank_batches(self):
        root, cli, verify, batch, _ = self._scope_fixture()
        for args in (("--subject-id", "007", "999"), ("--task-id", "absent"), ("--run-id", "2")):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                cli("hpc", "verify", "data", *args)
        with self.assertRaises(SystemExit):
            cli("batch", "discover", "analysis", "bids", "--subject-id", "007", "999")
        with self.assertRaises(SystemExit):
            cli("run", "plan", "analysis", "bids", "--subject-id", "007", "999", "--run-id", "partial")
        header = "subject_id\tsession_id\ttask_id\trun_id\n"
        for index, body in enumerate((
            "", "007\t\tstudy\t\n", "007\t\tstudy\t02\n009\t\tstudy\t\n",
            "007\t\tstudy\t02\n009\t\tstudy\n", "007\t\tstudy\t02\n\t\trest\t01\n",
        )):
            batch.write_text(header + body)
            with self.subTest(index=index), self.assertRaises(SystemExit):
                cli("hpc", "verify", "data", "--batch", batch.stem)
            with self.subTest(index=index), self.assertRaises(SystemExit):
                cli("run", "plan", "analysis", "bids", "--run-id", f"bad-{index}")
        with self.assertRaises(SystemExit):
            cli("hpc", "verify", "data", "--batch", "nonexistent")
        verify.assert_not_called()

    def test_batch_discover_and_plan_analysis_bids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_analysis_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "fmriprep"
            study_root.mkdir(parents=True, exist_ok=True)
            func_root = derivative_root / "sub-001" / "ses-01" / "func"
            func_root.mkdir(parents=True, exist_ok=True)
            (
                func_root
                / "sub-001_ses-01_task-rest_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"
            ).write_text("", encoding="utf-8")

            self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-analysis",
                    "--project",
                    "project-new-analysis",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "feat",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )

            discover_exit, discover_output = self._run_cli_for_workspace(
                [
                    "batch",
                    "discover",
                    "analysis",
                    "bids",
                    "--project",
                    "project-new-analysis",
                    "--stage",
                    "first_level",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            plan_exit, _ = self._run_cli_for_workspace(
                [
                    "run",
                    "plan",
                    "analysis",
                    "bids",
                    "--project",
                    "project-new-analysis",
                    "--stage",
                    "first_level",
                    "--empty-ev-policy",
                    "fail",
                    "--output-desc",
                    "modelA",
                    "--run-id",
                    "feat-plan",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            slurm_exit, _ = self._run_cli_for_workspace(
                [
                    "run",
                    "slurm",
                    "analysis",
                    "bids",
                    "--project",
                    "project-new-analysis",
                    "--stage",
                    "first_level",
                    "--run-id",
                    "feat-slurm",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            with mock.patch("research_platform.core.cli.execute_stage_plan") as stage_mock:
                with mock.patch("research_platform.core.cli.execute_submit_plan") as submit_mock:
                    submit_plan_exit, submit_plan_output = self._run_cli_for_workspace(
                        [
                            "run",
                            "submit",
                            "analysis",
                            "bids",
                            "--project",
                            "project-new-analysis",
                            "--stage",
                            "first_level",
                            "--discover",
                            "--run-id",
                            "feat-submit-plan",
                        ],
                        workspace_root=workspace_root,
                        artifact_root=artifact_root,
                    )
            submit_plan_payload = json.loads(submit_plan_output)

            paths = workspace_paths(
                workspace_root,
                {
                    "paths": {"artifacts_root": "./artifacts", "datasets_root": "./datasets", "ops_root": "./ops"},
                    "repos": {"project_root": "./project", "pipelines_root": "./pipelines"},
                },
            )
            plan_manifest = run_path(paths["artifacts_root"], "feat-plan") / "run-manifest.yaml"
            slurm_manifest = run_path(paths["artifacts_root"], "feat-slurm") / "run-manifest.yaml"
            batch_text = (
                workspace_root / "project" / "project-new-analysis" / "manifests" / "batches" / "feat_first_level.tsv"
            ).read_text(encoding="utf-8")
            plan_manifest_text = plan_manifest.read_text(encoding="utf-8")
            slurm_manifest_text = slurm_manifest.read_text(encoding="utf-8")
            plan_manifest = load_yaml(plan_manifest)

        self.assertEqual(discover_exit, 0)
        self.assertEqual(plan_exit, 0)
        self.assertEqual(slurm_exit, 0)
        self.assertEqual(submit_plan_exit, 0)
        stage_mock.assert_not_called()
        submit_mock.assert_not_called()
        self.assertIn(
            str(
                (
                    workspace_root
                    / "project"
                    / "project-new-analysis"
                    / "manifests"
                    / "batches"
                    / "feat_first_level.tsv"
                ).resolve()
            ),
            submit_plan_payload["local_files"],
        )
        self.assertIn('"row_count": 1', discover_output)
        self.assertIn("sub-001\tses-01\ttask-rest\trun-01", batch_text)
        self.assertIn("workflow:", plan_manifest_text)
        self.assertIn("action: analysis", plan_manifest_text)
        self.assertIn("tool:", plan_manifest_text)
        self.assertIn("name: feat", plan_manifest_text)
        self.assertEqual(
            plan_manifest["analysis"]["stage_config"]["validation"]["empty_ev_policy"],
            "fail",
        )
        self.assertEqual(
            plan_manifest["analysis"]["stage_config"]["outputs"]["desc"],
            "modelA",
        )
        self.assertIn("slurm:", slurm_manifest_text)

    def test_plan_analysis_bids_rejects_invalid_output_desc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_analysis_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "fmriprep"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)

            self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-analysis",
                    "--project",
                    "project-new-analysis",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "feat",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            error = self._run_cli_for_workspace_system_exit(
                [
                    "run",
                    "plan",
                    "analysis",
                    "bids",
                    "--project",
                    "project-new-analysis",
                    "--stage",
                    "first_level",
                    "--output-desc",
                    "model A",
                    "--run-id",
                    "feat-plan",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )

        self.assertIn("--output-desc must contain only letters and numbers", error)

    def test_plan_analysis_bids_filters_batch_by_subject_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_analysis_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "fmriprep"
            study_root.mkdir(parents=True, exist_ok=True)
            derivative_root.mkdir(parents=True, exist_ok=True)

            self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-analysis",
                    "--project",
                    "project-new-analysis",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "feat",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            batch_path = (
                workspace_root
                / "project"
                / "project-new-analysis"
                / "manifests"
                / "batches"
                / "feat_first_level.tsv"
            )
            batch_path.write_text(
                "\n".join(
                    [
                        "subject_id\tsession_id\ttask_id\trun_id",
                        "sub-007\tses-01\ttask-rest\trun-01",
                        "sub-009\tses-01\ttask-rest\trun-01",
                        "sub-010\tses-01\ttask-rest\trun-01",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            exit_code, _ = self._run_cli_for_workspace(
                [
                    "run",
                    "plan",
                    "analysis",
                    "bids",
                    "--project",
                    "project-new-analysis",
                    "--stage",
                    "first_level",
                    "--subject-id",
                    "007",
                    "sub-009",
                    "--run-id",
                    "feat-filtered-plan",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            paths = workspace_paths(
                workspace_root,
                {
                    "paths": {"artifacts_root": "./artifacts", "datasets_root": "./datasets", "ops_root": "./ops"},
                    "repos": {"project_root": "./project", "pipelines_root": "./pipelines"},
                },
            )
            manifest_path = run_path(paths["artifacts_root"], "feat-filtered-plan") / "run-manifest.yaml"
            manifest = load_yaml(manifest_path)
            filtered_batch = workspace_root / manifest["batch"]["path"]
            filtered_text = filtered_batch.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(manifest["batch"]["row_count"], 2)
        self.assertEqual(manifest["batch"]["source_row_count"], 3)
        self.assertEqual(manifest["batch"]["filters"]["subject_id"], ["sub-007", "sub-009"])
        self.assertIn("sub-007\tses-01\ttask-rest\trun-01", filtered_text)
        self.assertIn("sub-009\tses-01\ttask-rest\trun-01", filtered_text)
        self.assertNotIn("sub-010", filtered_text)

    def test_config_validate_and_plan_analysis_bids_allow_unset_remote_external_root_envs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_analysis_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "fmriprep"
            ev_root = workspace_root.parent / f"{workspace_root.name}-external-events"
            func_root = derivative_root / "sub-001" / "ses-01" / "func"
            event_func_root = ev_root / "sub-001" / "ses-01" / "func"
            study_root.mkdir(parents=True, exist_ok=True)
            func_root.mkdir(parents=True, exist_ok=True)
            event_func_root.mkdir(parents=True, exist_ok=True)
            (
                func_root
                / "sub-001_ses-01_task-rest_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"
            ).write_text("", encoding="utf-8")
            (event_func_root / "sub-001_ses-01_task-rest_run-01_desc-confounds_noGSR.txt").write_text(
                "0 0\n",
                encoding="utf-8",
            )
            for ev_name in ("condition_a", "condition_b", "button_press"):
                (
                    event_func_root / f"sub-001_ses-01_task-rest_run-01_desc-{ev_name}_events.txt"
                ).write_text("0 1 1\n", encoding="utf-8")

            self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-analysis",
                    "--project",
                    "project-new-analysis",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "feat",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            project_root = workspace_root / "project" / "project-new-analysis"
            self._configure_external_analysis_inputs(
                project_root=project_root,
                ev_env_name="ANALYSIS_EV_ROOT",
                remote_ev_env_name="ANALYSIS_REMOTE_EV_ROOT",
            )

            validate_exit, validate_output = self._run_cli_for_workspace(
                ["config", "validate", "--project", "project-new-analysis"],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
                extra_env={"ANALYSIS_EV_ROOT": str(ev_root), "ANALYSIS_REMOTE_EV_ROOT": None},
            )
            discover_exit, _ = self._run_cli_for_workspace(
                [
                    "batch",
                    "discover",
                    "analysis",
                    "bids",
                    "--project",
                    "project-new-analysis",
                    "--stage",
                    "first_level",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
                extra_env={"ANALYSIS_EV_ROOT": str(ev_root), "ANALYSIS_REMOTE_EV_ROOT": None},
            )
            plan_exit, _ = self._run_cli_for_workspace(
                [
                    "run",
                    "plan",
                    "analysis",
                    "bids",
                    "--project",
                    "project-new-analysis",
                    "--stage",
                    "first_level",
                    "--run-id",
                    "feat-plan-external",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
                extra_env={"ANALYSIS_EV_ROOT": str(ev_root), "ANALYSIS_REMOTE_EV_ROOT": None},
            )

        self.assertEqual(validate_exit, 0)
        self.assertEqual(discover_exit, 0)
        self.assertEqual(plan_exit, 0)
        self.assertIn('"valid": true', validate_output)

    def test_run_slurm_analysis_bids_fails_cleanly_when_external_root_has_no_remote_destination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_analysis_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "fmriprep"
            ev_root = workspace_root.parent / f"{workspace_root.name}-external-events"
            func_root = derivative_root / "sub-001" / "ses-01" / "func"
            event_func_root = ev_root / "sub-001" / "ses-01" / "func"
            study_root.mkdir(parents=True, exist_ok=True)
            func_root.mkdir(parents=True, exist_ok=True)
            event_func_root.mkdir(parents=True, exist_ok=True)
            (
                func_root
                / "sub-001_ses-01_task-rest_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"
            ).write_text("", encoding="utf-8")
            (event_func_root / "sub-001_ses-01_task-rest_run-01_desc-confounds_noGSR.txt").write_text(
                "0 0\n",
                encoding="utf-8",
            )
            for ev_name in ("condition_a", "condition_b", "button_press"):
                (
                    event_func_root / f"sub-001_ses-01_task-rest_run-01_desc-{ev_name}_events.txt"
                ).write_text("0 1 1\n", encoding="utf-8")

            self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-analysis",
                    "--project",
                    "project-new-analysis",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "feat",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            project_root = workspace_root / "project" / "project-new-analysis"
            self._configure_external_analysis_inputs(
                project_root=project_root,
                ev_env_name="ANALYSIS_EV_ROOT",
                remote_ev_env_name="ANALYSIS_REMOTE_EV_ROOT",
            )
            self._run_cli_for_workspace(
                [
                    "batch",
                    "discover",
                    "analysis",
                    "bids",
                    "--project",
                    "project-new-analysis",
                    "--stage",
                    "first_level",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
                extra_env={"ANALYSIS_EV_ROOT": str(ev_root), "ANALYSIS_REMOTE_EV_ROOT": None},
            )
            error = self._run_cli_for_workspace_system_exit(
                [
                    "run",
                    "slurm",
                    "analysis",
                    "bids",
                    "--project",
                    "project-new-analysis",
                    "--stage",
                    "first_level",
                    "--run-id",
                    "feat-slurm-external-missing",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
                extra_env={"ANALYSIS_EV_ROOT": str(ev_root), "ANALYSIS_REMOTE_EV_ROOT": None},
            )

        self.assertIn("selected external analysis input roots", error)
        self.assertIn("feat-confounds-root", error)

    def test_run_slurm_analysis_bids_uses_remote_external_root_paths_in_manifest_and_provision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            artifact_root = workspace_root / "artifacts"
            self._write_analysis_workspace(workspace_root)
            study_root = workspace_root / "external" / "study"
            derivative_root = workspace_root / "external" / "derivatives" / "fmriprep"
            ev_root = workspace_root.parent / f"{workspace_root.name}-external-events"
            func_root = derivative_root / "sub-001" / "ses-01" / "func"
            event_func_root = ev_root / "sub-001" / "ses-01" / "func"
            study_root.mkdir(parents=True, exist_ok=True)
            func_root.mkdir(parents=True, exist_ok=True)
            event_func_root.mkdir(parents=True, exist_ok=True)
            (
                func_root
                / "sub-001_ses-01_task-rest_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"
            ).write_text("", encoding="utf-8")
            (event_func_root / "sub-001_ses-01_task-rest_run-01_desc-confounds_noGSR.txt").write_text(
                "0 0\n",
                encoding="utf-8",
            )
            for ev_name in ("condition_a", "condition_b", "button_press"):
                (
                    event_func_root / f"sub-001_ses-01_task-rest_run-01_desc-{ev_name}_events.txt"
                ).write_text("0 1 1\n", encoding="utf-8")

            self._run_cli_for_workspace(
                [
                    "project",
                    "init",
                    "bids-analysis",
                    "--project",
                    "project-new-analysis",
                    "--study-root",
                    str(study_root),
                    "--derivative-root",
                    str(derivative_root),
                    "--tool",
                    "feat",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
            )
            project_root = workspace_root / "project" / "project-new-analysis"
            self._configure_external_analysis_inputs(
                project_root=project_root,
                ev_env_name="ANALYSIS_EV_ROOT",
                remote_ev_env_name="ANALYSIS_REMOTE_EV_ROOT",
            )
            self._run_cli_for_workspace(
                [
                    "batch",
                    "discover",
                    "analysis",
                    "bids",
                    "--project",
                    "project-new-analysis",
                    "--stage",
                    "first_level",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
                extra_env={
                    "ANALYSIS_EV_ROOT": str(ev_root),
                    "ANALYSIS_REMOTE_EV_ROOT": "/remote/analysis/events",
                },
            )
            slurm_exit, _ = self._run_cli_for_workspace(
                [
                    "run",
                    "slurm",
                    "analysis",
                    "bids",
                    "--project",
                    "project-new-analysis",
                    "--stage",
                    "first_level",
                    "--run-id",
                    "feat-slurm-external",
                ],
                workspace_root=workspace_root,
                artifact_root=artifact_root,
                extra_env={
                    "ANALYSIS_EV_ROOT": str(ev_root),
                    "ANALYSIS_REMOTE_EV_ROOT": "/remote/analysis/events",
                },
            )
            manifest = load_yaml(artifact_root / "runs" / "feat-slurm-external" / "run-manifest.yaml")

        self.assertEqual(slurm_exit, 0)
        self.assertEqual(manifest["analysis"]["input_roots"]["evs"]["path"], "/remote/analysis/events")
        self.assertEqual(manifest["analysis"]["input_roots"]["feat_confounds"]["path"], "/remote/analysis/events")
        neuro_bids_scope = next(scope for scope in manifest["provision"]["scopes"] if scope["name"] == "neuro-bids")
        labels_to_destinations = {entry["label"]: entry["destination"] for entry in neuro_bids_scope["entries"]}
        self.assertEqual(labels_to_destinations["evs-root"], "/remote/analysis/events")


if __name__ == "__main__":
    unittest.main()
