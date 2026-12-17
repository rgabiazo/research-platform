from __future__ import annotations

import shlex
from pathlib import Path
import sys
import tempfile
import unittest

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
CORE_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-core"
NEURO_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-neuro"
sys.path.insert(0, str(CORE_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(NEURO_PACKAGE_ROOT / "src"))

from research_platform.neuro.deepprep.command import build_runtime_plan


def _write_images(raw, subject="sub-synthetic02", task="exampletask"):
    for folder, name in (("anat", "T1w"), ("func", f"task-{task}_bold")):
        path = raw / subject / folder / f"{subject}_{name}.nii.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


class DeepPrepScopeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.raw = self.root / "raw"
        _write_images(self.raw, "sub-001", "A+B")
        self.manifest = {
            "batch": {"path": "batch.tsv"},
            "dataset": {"root": "raw"},
            "execution": {"mode": "local", "output_dir": "out", "work_dir": "work"},
            "tool": {"inputs": {"fs_license_file": "example"}, "options": {}},
        }

    def plan(self, rows="001\t\tA+B\t\n"):
        (self.root / "batch.tsv").write_text("subject_id\tsession_id\ttask_id\trun_id\n" + rows)
        return build_runtime_plan(
            manifest=self.manifest, workspace_root=self.root, plan_path=self.root / "plan.json",
            command_script_path=self.root / "commands.sh",
        )

    def test_command_labels_survive_both_backends(self):
        for mode in ("local", "slurm"):
            self.manifest["execution"]["mode"] = mode
            step, = self.plan()["steps"]
            argv = step["command"]
            if mode == "slurm":
                argv = shlex.split(argv[-1])
            self.assertEqual(argv[argv.index("--participant_label") + 1], "sub-001")
            self.assertEqual(argv[argv.index("--bold_task_type") + 1], "A+B")
            self.assertEqual(step["unit_id"], "sub-001-A+B")
            self.assertEqual(len(step["inputs"]["bold"]), 1)

    def test_disabled_default_options_and_frame_count_are_explicit(self):
        for mode in ("local", "slurm"):
            self.manifest["execution"]["mode"] = mode
            self.manifest["tool"]["options"] = {"bold_confounds": "0", "bold_skip_frame": 0}
            command = self.plan()["steps"][0]["command"]
            argv = shlex.split(command[-1]) if mode == "slurm" else command
            self.assertIn("--bold_sdc", argv)
            for option, value in (("--bold_confounds", "false"), ("--bold_skip_frame", "0")):
                with self.subTest(mode=mode, option=option):
                    self.assertEqual(argv[argv.index(option) + 1], value)
        for options in ({"bold_sdc": "off"}, {"unknown": True}, {"bold_only": "maybe"}, {"bold_skip_frame": 0, "bold_skip_frames": 2},
                        {"device": ["cpu"]}, {"device": "cpu --participant_label sub-002"}, {"bold_volume_res": True},
                        *({"bold_skip_frames": n} for n in (-1, 0.5, False, "1.0", " 1"))):
            self.manifest["tool"]["options"] = options
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.plan()

    def test_scope_rejected_before_writes(self):
        for row in ("001\t01\tA+B\t", "001\t\tA+B\t01", "001\t\t\t", "001\t\tother\t", "002\t\tA+B\t",
                    "001\t\tA+B\t\nsub-001\t\ttask-A+B\t"):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.plan(row + "\n")
        for key, value in (
            ("selection", {"subject_id": "002"}), ("selection", {"session_id": "01"}),
            ("selection", {"task_id": "other"}), ("selection", {"echo": "1"}),
            ("batch", {"path": "batch.tsv", "filters": {"run_id": ["run-01"]}}),
            ("batch", {"path": "batch.tsv", "filters": {"subject_id": ["sub-001", "sub-002"]}}),
        ):
            old = self.manifest.get(key, {})
            self.manifest[key] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.plan()
            self.manifest[key] = old
        for options in ({"ignore_error": True}, {"anat_only": True}, {"bold_task_type": "other"}, {"bold_only": True}):
            self.manifest["tool"]["options"] = options
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.plan()
        self.assertFalse((self.root / "out").exists())

    def test_no_early_work_directories_on_missing_second_task_or_linked_workdir(self):
        with self.assertRaisesRegex(ValueError, "BOLD"):
            self.plan("001\t\tA+B\t\n001\t\tother\t\n")
        self.assertFalse((self.root / "out").exists())
        unit = self.root / "out/deepprep_units/sub-001-A+B"
        unit.mkdir(parents=True)
        (unit / "WorkDir").symlink_to(self.raw)
        with self.assertRaisesRegex(ValueError, "link"):
            self.plan()
        self.assertFalse((self.raw / "nextflow").exists())

    def test_output_paths_do_not_alias(self):
        _write_images(self.raw, "sub-001", "study")
        tool = self.manifest["tool"]
        for template in ("..", "{session}", "{subject_id}", "../x", "_container-ready", "{task_id:.1}"):
            tool["output"] = {"unit_dir_template": template}
            with self.subTest(template=template), self.assertRaises(ValueError):
                self.plan("001\t\tA+B\t\n001\t\tstudy\t\n")
        tool["output"] = {}
        for name in ("../raw", str(self.raw), "runtime-plan-markers", "."):
            tool["runtime_metadata"] = {"output_data_dirname": name}
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.plan()
        self.assertFalse((self.root / "out").exists())
        tool["runtime_metadata"] = {}
        (self.root / "out").symlink_to(self.raw, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "link"):
            self.plan()
        self.assertFalse((self.raw / "deepprep_units").exists())

    def test_anatomy_and_preexisting_recon(self):
        tool = self.manifest["tool"]
        tool["options"] = {"anat_only": True, "bold_sdc": "off"}
        tool["output"] = {"unit_dir_template": "{subject_id}-{task_id}"}
        step, = self.plan("001\t\t\t\n")["steps"]
        self.assertEqual(step["unit_id"], "sub-001")
        self.assertEqual(step["command"][step["command"].index("--bold_sdc") + 1], "false")
        self.assertNotIn("--bold_task_type", step["command"])
        tool["options"] = {"bold_only": True}
        (self.raw / "sub-001/anat/sub-001_T1w.nii.gz").unlink()
        recon = self.root / "out/deepprep_units/sub-001-A+B/Recon/sub-001"
        for folder, names in {
            "mri": "T1 brainmask norm aseg.presurf aseg aparc+aseg".split(),
            "surf": ["lh.pial", "rh.pial", "lh.white", "rh.white"],
            "label": ["lh.cortex.label", "rh.cortex.label", "lh.aparc.annot", "rh.aparc.annot"],
        }.items():
            (recon / folder).mkdir(parents=True)
            for name in names:
                path = recon / folder / (name + ".mgz" if folder == "mri" else name)
                path.write_bytes(b"x")
        self.assertEqual(len(self.plan()["steps"][0]["inputs"]["recon"]), 14)
        path.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Recon"):
            self.plan()


class DeepPrepCommandTests(unittest.TestCase):
    def test_build_runtime_plan_renders_apptainer_command_with_pinned_image_and_resources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            batch_path = workspace_root / "project" / "manifests" / "batches" / "deepprep.tsv"
            batch_path.parent.mkdir(parents=True)
            batch_path.write_text("subject_id\ttask_id\nsub-synthetic02\ttask-exampletask\n", encoding="utf-8")
            _write_images(workspace_root / "datasets" / "example-bids")
            output_root = workspace_root / "artifacts" / "runs" / "deepprep-synthetic02" / "outputs"
            work_root = workspace_root / "artifacts" / "runs" / "deepprep-synthetic02" / "work"
            manifest = {
                "batch": {"path": "project/manifests/batches/deepprep.tsv"},
                "dataset": {"root": "datasets/example-bids"},
                "execution": {
                    "mode": "slurm",
                    "output_dir": "artifacts/runs/deepprep-synthetic02/outputs",
                    "work_dir": "artifacts/runs/deepprep-synthetic02/work",
                },
                "resources": {"cpus": 4},
                "selection": {"subject_id": "synthetic02", "task_id": "exampletask"},
                "tool": {
                    "inputs": {"fs_license_file": "secrets/freesurfer/license.txt", "remote_fs_license_file": "/scratch/licenses/license.txt"},
                    "output": {"unit_dir_template": "{subject_id}-{task_id}"},
                    "options": {
                        "bold_task_type": "exampletask",
                        "bold_surface_spaces": "fsnative",
                        "bold_volume_space": "MNI152NLin6Asym",
                        "bold_volume_res": "02",
                        "bold_sdc": True,
                        "bold_confounds": True,
                        "bold_skip_frame": 0,
                        "device": "cpu",
                    },
                    "runtime_metadata": {"output_data_dirname": "deepprep_units"},
                    "runtime_profile": {
                        "name": "deepprep",
                        "config": {
                            "slurm": {
                                "execution_backend": "apptainer",
                                "container": {
                                    "image": "docker://pbfslab/deepprep:25.1.0",
                                    "pull_mode": "if_missing",
                                    "image_root": "/scratch/containers/deepprep",
                                    "image_name": "deepprep_25.1.0.sif",
                                },
                            }
                        },
                    },
                },
            }

            plan = build_runtime_plan(
                manifest=manifest,
                workspace_root=workspace_root,
                plan_path=output_root / "deepprep-plan.json",
                command_script_path=output_root / "run-deepprep.sh",
            )

        self.assertEqual(plan["image"]["reference"], "docker://pbfslab/deepprep:25.1.0")
        self.assertEqual(plan["image"]["runtime_image"], "/scratch/containers/deepprep/deepprep_25.1.0.sif")
        self.assertEqual(plan["resources"], {"cpus": 4, "memory_gb": 32})
        self.assertEqual(plan["steps"][0]["unit_id"], "sub-synthetic02-exampletask")
        self.assertEqual(plan["steps"][0]["output_dir"], str((output_root / "deepprep_units" / "sub-synthetic02-exampletask").resolve()))
        self.assertIsNotNone(plan["container_prep"])
        command_shell = plan["steps"][0]["command"][2]
        self.assertIn("apptainer run", command_shell)
        self.assertIn("/scratch/containers/deepprep/deepprep_25.1.0.sif", command_shell)
        self.assertIn("--home \"$DEEPPREP_HOME_HOST:$DEEPPREP_HOME_DEST\"", command_shell)
        self.assertIn("NEXTFLOW_JAR_SOURCE", command_shell)
        self.assertIn("nextflow-24.10.3-one.jar", command_shell)
        self.assertNotIn("APPTAINERENV_HOME", command_shell)
        self.assertIn("--fs_license_file /fs_license.txt", command_shell)
        quoted_label = shlex.quote("sub-synthetic02")
        self.assertIn(f"--participant_label {quoted_label}", command_shell)
        self.assertIn("--bold_task_type exampletask", command_shell)
        self.assertIn("--bold_surface_spaces fsnative", command_shell)
        self.assertIn("--cpus 4", command_shell)
        self.assertIn("--memory 32", command_shell)

    def test_build_runtime_plan_uses_prestaged_apptainer_sif_without_container_pull(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            batch_path = workspace_root / "project" / "manifests" / "batches" / "deepprep.tsv"
            batch_path.parent.mkdir(parents=True)
            batch_path.write_text("subject_id\ttask_id\nsub-synthetic02\ttask-exampletask\n", encoding="utf-8")
            _write_images(workspace_root / "datasets" / "example-bids")
            output_root = workspace_root / "artifacts" / "runs" / "deepprep-synthetic02" / "outputs"
            manifest = {
                "batch": {"path": "project/manifests/batches/deepprep.tsv"},
                "dataset": {"root": "datasets/example-bids"},
                "execution": {
                    "mode": "slurm",
                    "output_dir": "artifacts/runs/deepprep-synthetic02/outputs",
                    "work_dir": "artifacts/runs/deepprep-synthetic02/work",
                },
                "resources": {"cpus": 4},
                "selection": {"subject_id": "synthetic02", "task_id": "exampletask"},
                "tool": {
                    "inputs": {"remote_fs_license_file": "/scratch/licenses/license.txt"},
                    "options": {"bold_task_type": "exampletask", "device": "cpu"},
                    "runtime_metadata": {"output_data_dirname": "deepprep_units"},
                    "runtime_profile": {
                        "name": "deepprep",
                        "config": {
                            "slurm": {
                                "execution_backend": "apptainer",
                                "container": {
                                    "image": "$SCRATCH/containers/deepprep/deepprep_25.1.0.sif",
                                    "pull_mode": "never",
                                },
                            }
                        },
                    },
                },
            }

            plan = build_runtime_plan(
                manifest=manifest,
                workspace_root=workspace_root,
                plan_path=output_root / "deepprep-plan.json",
                command_script_path=output_root / "run-deepprep.sh",
            )

        self.assertIsNone(plan["container_prep"])
        self.assertEqual(plan["image"]["runtime_image"], "$SCRATCH/containers/deepprep/deepprep_25.1.0.sif")
        self.assertEqual(plan["nextflow"]["version"], "24.10.3")
        self.assertIn("$SCRATCH/containers/deepprep/deepprep_25.1.0.sif", plan["steps"][0]["command"][2])
        self.assertIn("Missing pre-staged Nextflow jar", plan["steps"][0]["command"][2])


if __name__ == "__main__":
    unittest.main()
