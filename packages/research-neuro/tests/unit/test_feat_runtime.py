from __future__ import annotations

from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import nibabel as nib

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PACKAGE_ROOT.parents[1]
CORE_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-core"
sys.path.insert(0, str(PACKAGE_ROOT / "src"))
sys.path.insert(0, str(CORE_PACKAGE_ROOT / "src"))

from research_platform.neuro.fsl.feat.models import (
    FeatContrast, FeatFirstLevelModel, FeatFirstLevelPlan, preflight_feat_model, render_first_level_fsf,
    validate_confounds_rows, validate_ev_files,
)
from research_platform.neuro.fsl.feat.runtime import _feat_output_parent, _feat_output_stem, build_runtime_plan


class FeatRuntimeBackendTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch("shutil.which", return_value=None))

    def test_direct_execution_rejects_a_changed_unit_before_any_command(self):
        from research_platform.neuro.fsl.feat.runtime import execute_runtime_plan

        args, _, _ = self.timing_batch()
        with mock.patch("subprocess.run") as run, mock.patch("subprocess.Popen"):
            plan = build_runtime_plan(**args)
            plan["units"][-1]["step_count"] = True
            with self.assertRaises(ValueError):
                execute_runtime_plan(plan, cwd=args["workspace_root"])
            run.assert_not_called()

    def test_direct_execution_validates_prep_and_all_steps_before_dispatch(self):
        from research_platform.neuro.fsl.feat.runtime import execute_runtime_plan

        good = {"command": ["synthetic"]}
        with mock.patch("subprocess.run") as run, mock.patch("subprocess.Popen") as popen:
            run.return_value.returncode = 0
            for prep, steps in (({}, [good]), (False, [good]), ({"command": "bad"}, [good]),
                                (good, [good, {"command": []}]), (good, [good, {"command": ["bad"], "env": None}])):
                with self.subTest(prep=prep, steps=steps), self.assertRaises(ValueError):
                    execute_runtime_plan({"container_prep": prep, "steps": steps}, cwd=".")
            self.assertNotEqual(execute_runtime_plan({"container_prep": good, "steps": []}, cwd="."), 0)
            run.assert_not_called()
            popen.assert_not_called()

    def test_direct_preparation_ignores_old_markers_and_stops_on_failure(self):
        import subprocess
        from research_platform.neuro.fsl.feat.runtime import execute_runtime_plan

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        marker = root / "old"
        marker.touch()
        for path in (marker, root):
            prep = {"marker_path": str(path), "command": ("prep",), "env": {"ITEM": " retained "}}
            plan = {"container_prep": prep, "steps": [{"command": ["compute"]}]}
            with self.subTest(path=path), mock.patch("subprocess.run") as run, mock.patch("subprocess.Popen"):
                run.return_value = subprocess.CompletedProcess(["prep"], 17)
                self.assertEqual(execute_runtime_plan(plan, cwd=root), 17)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0], ["prep"])
                self.assertEqual(run.call_args.kwargs["env"]["ITEM"], " retained ")

    def timing_batch(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "workspace"
        manifest, plan, script = _build_manifest(workspace_root=root, mode="local", runtime_profile={})
        batch = root / manifest["batch"]["path"]
        first = batch.read_text().splitlines()[1]
        batch.write_text(batch.read_text() + first.replace("run-01", "run-02") + "\n")
        evs = Path(manifest["analysis"]["input_roots"]["evs"]["path"])
        for ev in evs.rglob("*run-01*.txt"):
            ev.with_name(ev.name.replace("run-01", "run-02")).write_bytes(ev.read_bytes())
        derivative = root / manifest["dataset"]["derivative_root"]
        image = next(derivative.rglob("*.nii.gz"))
        header = nib.Nifti1Header()
        header.set_data_shape((2, 3, 4, 5))
        header.set_xyzt_units("mm", "msec")
        for run, interval in (("01", 1000), ("02", 1250)):
            header["pixdim"][4] = interval
            target = image.with_name(image.name.replace("run-01", f"run-{run}"))
            target.write_bytes(gzip.compress(header.binaryblock))
        sidecar = derivative / "task-rest_run-02_bold.json"
        sidecar.write_text('{"RepetitionTime": 1.25}')
        design = plan.parent / "fsf/sub-001/ses-01/sub-001_ses-01_task-rest_run-01.fsf"
        args = dict(manifest=manifest, workspace_root=str(root), plan_path=str(plan), command_script_path=str(script))
        return args, sidecar, design

    @staticmethod
    def fresh_controls(args, label):
        return args | {
            "plan_path": str(Path(args["plan_path"]).with_name(f"{label}.json")),
            "command_script_path": str(Path(args["command_script_path"]).with_name(f"{label}.sh")),
        }

    def test_control_conflict_blocks_explicit_design_update(self):
        args, _, design = self.timing_batch()
        build_runtime_plan(**args)
        saved = design.read_bytes()
        stage = args["manifest"]["analysis"]["stage_config"]
        stage["settings"]["smooth_mm"] = 3
        stage["overwrite"]["design"] = True
        with self.assertRaisesRegex(ValueError, "fresh"):
            build_runtime_plan(**args)
        self.assertEqual(design.read_bytes(), saved)
        stage["settings"]["smooth_mm"] = 5.0
        args["manifest"]["analysis"]["model"]["contrasts"][0]["name"] = "renamed"
        with self.assertRaisesRegex(ValueError, "fresh"):
            build_runtime_plan(**args)
        self.assertEqual(design.read_bytes(), saved)

    def test_control_repeat_rejects_missing_design(self):
        args, _, design = self.timing_batch()
        build_runtime_plan(**args)
        design.unlink()
        with self.assertRaisesRegex(ValueError, "fresh"):
            build_runtime_plan(**args)
        self.assertFalse(design.exists())

    def test_control_digest_comes_from_rendered_fsf_before_publication(self):
        import os

        args, _, design = self.timing_batch()
        link = os.link
        expected = {}

        def change_after_publication(source, target):
            link(source, target)
            if target == Path(args["plan_path"]):
                expected["sha256"] = sha256(design.read_bytes()).hexdigest()
                design.write_bytes(b"changed")

        with (
            mock.patch("os.link", side_effect=change_after_publication),
            mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", return_value=(True, "ok")),
            mock.patch("subprocess.run", side_effect=AssertionError),
            mock.patch("subprocess.Popen", side_effect=AssertionError),
        ):
            plan = build_runtime_plan(**args)
        control = plan["steps"][0]["unit_control"]
        self.assertEqual(control, {"path": str(design), "sha256": expected["sha256"]})
        self.assertNotEqual(control["sha256"], sha256(design.read_bytes()).hexdigest())
        script = Path(args["command_script_path"])
        self.assertEqual(plan["command_script_sha256"], sha256(script.read_bytes()).hexdigest())

    def test_control_second_write_failure_preserves_any_competing_preview(self):
        import os

        link = os.link
        for replace in (False, True):
            args, _, _ = self.timing_batch()
            preview = Path(args["command_script_path"])
            plan = Path(args["plan_path"])

            def publish(source, target):
                if target == plan:
                    self.assertTrue(preview.exists())
                    if replace:
                        preview.unlink()
                        preview.write_text("other")
                    raise OSError("publish failed")
                link(source, target)

            with self.subTest(replace=replace):
                with mock.patch("os.link", side_effect=publish), self.assertRaisesRegex(OSError, "publish failed"):
                    build_runtime_plan(**args)
                self.assertFalse(plan.exists())
                if replace:
                    self.assertEqual(preview.read_text(), "other")
                else:
                    self.assertFalse(preview.exists())

    def test_minimum_products_and_design_updates(self):
        args, _, design = self.timing_batch()
        stage = args["manifest"]["analysis"]["stage_config"]
        plan = build_runtime_plan(**args)
        step = plan["steps"][0]
        self.assertEqual(step, plan["units"][0]["steps"][0])
        self.assertEqual(step["env"]["FSLOUTPUTTYPE"], "NIFTI_GZ")
        expected = ["mask", "filtered_func_data", "stats/sigmasquareds", "stats/cope1", "stats/varcope1"]
        expected.extend(f"stats/pe{i}" for i in range(1, 6))
        self.assertCountEqual(step["expected_products"],
                              ["design.fsf", "design.mat", "design.con"] + [f"{stem}.nii.gz" for stem in expected])
        build_runtime_plan(**args)
        stage["settings"]["smooth_mm"] = 3
        original = design.read_bytes()
        with self.assertRaisesRegex(ValueError, "overwrite.design"):
            build_runtime_plan(**args)
        self.assertEqual(design.read_bytes(), original)
        stage["overwrite"]["design"] = True
        profile = args["manifest"]["tool"]["runtime_profile"]["config"]
        profile["local"] = {"environment": {"FSLOUTPUTTYPE": "NIFTI", "EXAMPLE": "a,b"}}
        step = build_runtime_plan(**self.fresh_controls(args, "uncompressed"))["steps"][0]
        self.assertIn("stats/pe5.nii", step["expected_products"])
        self.assertIn("set fmri(overwrite_yn) 0\n", design.read_text())
        self.assertNotEqual(design.read_bytes(), original)

    def test_changed_design_restricts_permissions(self):
        args, _, design = self.timing_batch()
        design.parent.mkdir(parents=True)
        stage = args["manifest"]["analysis"]["stage_config"]
        stage["overwrite"]["design"] = True
        design.write_text("old")
        with mock.patch("os.geteuid", return_value=design.stat().st_uid + 1), self.assertRaisesRegex(ValueError, "owner"):
            build_runtime_plan(**args)
        self.assertEqual(design.read_text(), "old")
        for mode in (0o400, 0o600, 0o640, 0o444):
            with self.subTest(mode=mode):
                design.write_text("old")
                design.chmod(mode)
                build_runtime_plan(**self.fresh_controls(args, mode))
                self.assertEqual(design.stat().st_mode & 0o7777, mode & 0o600)
                design.unlink()

    def test_unreadable_later_design_blocks_all_updates(self):
        for mode in (0, 0o200, 0o040):
            with self.subTest(mode=mode):
                args, _, first = self.timing_batch()
                first.parent.mkdir(parents=True)
                second = first.with_name(first.name.replace("01.fsf", "02.fsf"))
                second.write_text("previous")
                second.chmod(mode)
                args["manifest"]["analysis"]["stage_config"]["overwrite"]["design"] = True
                with self.assertRaisesRegex(ValueError, "read"):
                    build_runtime_plan(**args)
                self.assertFalse(first.exists())
                self.assertFalse(Path(args["plan_path"]).exists())
                second.chmod(0o600)
                self.assertEqual(second.read_text(), "previous")

    def test_identical_design_must_remain_readable(self):
        args, _, design = self.timing_batch()
        build_runtime_plan(**args)
        design.chmod(0o200)
        with self.assertRaisesRegex(ValueError, "read"):
            build_runtime_plan(**args)

    def test_unreadable_new_design_is_not_published(self):
        args, _, design = self.timing_batch()
        write = Path.write_bytes

        def restricted_write(path, data):
            write(path, data)
            path.chmod(0o200)

        with mock.patch.object(Path, "write_bytes", restricted_write), self.assertRaisesRegex(ValueError, "read"):
            build_runtime_plan(**args)
        self.assertFalse(design.exists())
        self.assertFalse(Path(args["plan_path"]).exists())

    def test_changed_design_rechecks_edits_and_permissions_before_replacement(self):
        for change in ("host", "content", "permissions"):
            args, _, design = self.timing_batch()
            design.parent.mkdir(parents=True)
            design.write_text("old")
            design.chmod(0o600)
            args["manifest"]["analysis"]["stage_config"]["overwrite"]["design"] = True
            write = Path.write_bytes

            def host(*args, **kwargs):
                if change == "host":
                    design.write_text("new")
                return True, "checked"

            def stage(path, data):
                if change == "content":
                    design.write_text("new")
                if change == "permissions":
                    design.chmod(0o400)
                return write(path, data)

            with (
                self.subTest(change=change),
                mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", side_effect=host),
                mock.patch.object(Path, "write_bytes", stage),
            ):
                with self.assertRaisesRegex(ValueError, "changed"):
                    build_runtime_plan(**args)
                self.assertEqual(design.read_text(), "old" if change == "permissions" else "new")
                self.assertFalse(Path(args["plan_path"]).exists())

    def test_existing_result_or_linked_design_blocks_every_design(self):
        for kind in ("complete", "empty", "hardlink", "symlink", "linked-parent"):
            args, _, design = self.timing_batch()
            second = design.with_name(design.name.replace("01.fsf", "02.fsf"))
            unrelated = design.parents[3] / "unrelated"
            unrelated.parent.mkdir(parents=True)
            unrelated.write_text("preserve")
            if kind in ("complete", "empty"):
                result = design.parents[3] / "fsl_feat/sub-001/ses-01" / second.with_suffix(".feat").name
                result.mkdir(parents=True)
                if kind == "complete":
                    (result / "design.fsf").touch()
                    (result / "filtered_func_data.nii.gz").touch()
            elif kind == "linked-parent":
                second.parent.parent.mkdir(parents=True)
                second.parent.symlink_to(unrelated.parent)
            else:
                second.parent.mkdir(parents=True)
                (second.hardlink_to if kind == "hardlink" else second.symlink_to)(unrelated)
            args["manifest"]["analysis"]["stage_config"]["overwrite"]["design"] = True
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                build_runtime_plan(**args)
            self.assertEqual(unrelated.read_text(), "preserve")
            self.assertFalse(design.exists())

    def test_design_creation_cannot_replace_a_late_competitor(self):
        import os

        args, _, design = self.timing_batch()
        link = os.link

        def compete(source, target):
            design.write_text("someone else")
            link(source, target)

        with mock.patch("os.link", side_effect=compete), self.assertRaises(FileExistsError):
            build_runtime_plan(**args)
        self.assertEqual(design.read_text(), "someone else")
        self.assertFalse(Path(args["plan_path"]).exists())

    def test_reject_ambiguous_output_settings_before_design(self):
        for overwrite in (None, {"design": "false"}, {"results": 0}, {"results": True}):
            args, _, design = self.timing_batch()
            args["manifest"]["analysis"]["stage_config"]["overwrite"] = overwrite
            with self.subTest(overwrite=overwrite), self.assertRaisesRegex(ValueError, "overwrite"):
                build_runtime_plan(**args)
            self.assertFalse(design.exists())
        for env in ([], {"FSLOUTPUTTYPE": ""}, {"FSLOUTPUTTYPE": "NIFTI_PAIR"},
                    {" FSLOUTPUTTYPE": "NIFTI", "FSLOUTPUTTYPE": "NIFTI_GZ"},
                    {"OTHER FSLOUTPUTTYPE": "NIFTI"}, {"EXAMPLE": []}, {"EMPTY": ""},
                    {"OTHER": "1,FSLOUTPUTTYPE=NIFTI"}):
            args, _, design = self.timing_batch()
            args["manifest"]["tool"]["runtime_profile"]["config"]["local"] = {
                "execution_backend": "apptainer", "environment": env,
                "container": {"enabled": True, "image": "/tmp/fsl.sif"},
            }
            with self.subTest(env=env), self.assertRaisesRegex(ValueError, "environment|FSLOUTPUTTYPE"):
                build_runtime_plan(**args)
            self.assertFalse(design.exists())

    def test_invalid_runtime_profiles_stop_before_feat_preflight(self):
        for mode, profile in (
            ("local", []), ("plan", {"config": []}), ("slurm", {"config": {"slurm": []}}), ("slrum", {}),
        ):
            args, _, design = self.timing_batch()
            args["manifest"]["tool"]["runtime_profile"] = profile
            args["manifest"]["execution"]["mode"] = mode
            with (
                self.subTest(mode=mode),
                mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model") as check,
            ):
                with self.assertRaisesRegex(ValueError, "profile|mode"):
                    build_runtime_plan(**args)
                check.assert_not_called()
                self.assertFalse(design.exists())

    def test_managed_feat_environment_targets_only_the_chosen_backend(self):
        from subprocess import CompletedProcess
        from research_platform.neuro.fsl.feat.runtime import execute_runtime_plan

        for backend in ("native", "apptainer", "singularity"):
            args, _, _ = self.timing_batch()
            profile = {
                "execution_backend": backend, "environment": {"SCRATCH": "/configured"},
            }
            if backend != "native":
                profile["container"] = {
                    "enabled": True, "image": "docker://example/fsl:1",
                    "image_root": "$SCRATCH/images", "pull_mode": "if_missing",
                }
            args["manifest"]["tool"]["runtime_profile"]["config"]["local"] = profile
            with (
                self.subTest(backend=backend),
                mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", return_value=(True, "ok")),
                mock.patch("subprocess.run") as run, mock.patch("subprocess.Popen"),
            ):
                run.side_effect = lambda args, **kw: CompletedProcess(args, 0)
                plan = build_runtime_plan(**args)
                self.assertEqual(execute_runtime_plan(plan, cwd=args["workspace_root"]), 0)
                step = plan["steps"][0]
                preview = Path(plan["command_script"]).read_text()
                if backend == "native":
                    self.assertNotIn("container_env", step)
                    self.assertEqual(run.call_args.kwargs["env"]["SCRATCH"], "/configured")
                    self.assertIn("\nenv ", preview)
                else:
                    self.assertEqual(run.call_count, len(plan["steps"]) + 1)
                    for call in run.call_args_list:
                        self.assertTrue(call.kwargs["env"] is None)
                        self.assertIn("$SCRATCH/images", call.args[0][-1])
                    self.assertNotIn("env", step)
                    self.assertEqual(step["container_env"]["SCRATCH"], "/configured")
                    self.assertNotIn("\nenv ", preview)
                    self.assertEqual(preview.count("SCRATCH=/configured"), len(plan["steps"]))

    def test_container_command_uses_the_declared_product_format(self):
        for environment, expected in (({}, "NIFTI_GZ"), ({"FSLOUTPUTTYPE": "NIFTI"}, "NIFTI")):
            args, _, _ = self.timing_batch()
            args["manifest"]["tool"]["runtime_profile"]["config"]["local"] = {
                "execution_backend": "apptainer", "environment": environment,
                "container": {"enabled": True, "image": "/tmp/fsl.sif"},
            }
            with mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", return_value=(True, "ok")):
                step = build_runtime_plan(**args)["steps"][0]
            self.assertEqual(step["container_env"]["FSLOUTPUTTYPE"], expected)
            self.assertEqual(step["command"][-1].count("FSLOUTPUTTYPE="), 1)
            self.assertIn("FSLOUTPUTTYPE=" + expected, step["command"][-1])
            self.assertIn("mask.nii.gz" if expected == "NIFTI_GZ" else "mask.nii", step["expected_products"])

    def test_numeric_files_validate_all_rows_and_preserve_signed_values(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "test.txt"
        for token in ("-1.25e+2", "+.1", "-0e-999", "5e-324", "1.", "1.7976931348623157e308"):
            with self.subTest(token=token):
                path.write_bytes(f"\r\n{token}\t0\t{token}\r\n1 2 3\n".encode())
                self.assertEqual(validate_ev_files({"a": path}, ev_order=["a"]), [])
                self.assertEqual(validate_confounds_rows(path, npts=2), (True, None))
        for row in (
            "1 2", "1 2 3 4", "1.0 0 NaN", "1 -inf 0", "1 1_0 0", "1 1 ２", "0 1 -1e-900",
            "1e+500 0 0", "1 1 2#late", "# comment", "1 2 3 # comment", "1\u00a02 3", "1\x1c2 3",
        ):
            with self.subTest(row=row):
                path.write_text(f"0 1 1\n{row}\n")
                self.assertTrue(validate_ev_files({"a": path}, ev_order=["a"]))
                self.assertFalse(validate_confounds_rows(path, npts=2)[0])
        path.write_text("0 1 1\n0 -1 1\n")
        self.assertTrue(validate_ev_files({"a": path}, ev_order=["a"]))
        self.assertEqual(validate_confounds_rows(path, npts=2), (True, None))

    def test_empty_ev_policy_is_literal_in_config_and_runtime(self):
        from research_platform.neuro.fsl.feat.adapter import FeatAnalysisAdapter

        args, _, _ = self.timing_batch()
        analysis = args["manifest"]["analysis"]
        stage = analysis["stage_config"]
        for value in (None, False, 0, [], {}, "", " as_zero", "fail ", "skip"):
            stage["validation"]["empty_ev_policy"] = value
            with self.subTest(value=value, path="config"), self.assertRaisesRegex(ValueError, "empty_ev_policy"):
                FeatAnalysisAdapter().validate_analysis_stage(stage=stage, inputs=analysis["inputs"])
            with self.subTest(value=value, path="runtime"), self.assertRaisesRegex(ValueError, "empty_ev_policy"):
                build_runtime_plan(**args)

    def test_empty_evs_disclose_nonzero_contrasts_without_changing_weights(self):
        args, _, design = self.timing_batch()
        analysis = args["manifest"]["analysis"]
        root = Path(analysis["input_roots"]["evs"]["path"])
        first = next(root.rglob("*run-01_desc-condition_a_events.txt"))
        first.write_text(" \t\n")
        with self.assertRaisesRegex(ValueError, "EV file is empty"):
            build_runtime_plan(**args)
        validation = analysis["stage_config"]["validation"]
        validation["empty_ev_policy"] = "as_zero"
        analysis["model"]["contrasts"] = [
            {"name": "diff", "weights": [0.5, -1, 0]},
            {"name": "absent", "weights": [1e-220, 0, 0]},
            {"name": "other", "weights": [0, 1, 0]},
        ]
        next(root.rglob("*run-02_desc-condition_a_events.txt")).write_text("-1 0 0\n")
        steps = build_runtime_plan(**args)["steps"]
        self.assertEqual(steps[0]["empty_evs"], ["condition_a"])
        self.assertEqual(steps[0]["affected_contrasts"], ["diff", "absent"])
        self.assertEqual(steps[1]["empty_evs"], [])
        self.assertEqual(steps[1]["affected_contrasts"], [])
        self.assertIn("set fmri(con_real1.1) 0.5\n", design.read_text())
        self.assertIn("set fmri(con_real1.2) -1.0\n", design.read_text())
        first.write_text("# timing not available\n")
        with self.assertRaisesRegex(ValueError, "EV"):
            build_runtime_plan(**args)

    def confound_batch(self, *, delete=0):
        args, _, design = self.timing_batch()
        analysis = args["manifest"]["analysis"]
        analysis["stage_config"]["settings"]["delete_vols"] = delete
        root = Path(args["workspace_root"]) / "motion files"
        root.mkdir()
        analysis["inputs"]["confounds"] = {
            "required": True, "root": str(root), "patterns": ["{input_root}/{bids_base}_motion.txt"],
        }
        paths = []
        for run in ("01", "02"):
            path = root / f"sub-001_ses-01_task-rest_run-{run}_motion.txt"
            path.write_text("".join(f"{i} 0\n" for i in range(10 + delete, 15)))
            paths.append(path)
        return args, paths, design

    def test_managed_input_replay_keeps_explicit_images_timings_and_text(self):
        from research_platform.neuro.fsl.feat.adapter import FeatAnalysisAdapter

        adapter = FeatAnalysisAdapter()
        for change in ("ev", "confound", "sidecar", "new-metadata", "bold"):
            with self.subTest(change=change):
                args, confounds, _ = self.confound_batch()
                plan = adapter.build_runtime_plan(**args, managed=True)
                step = plan["steps"][1]
                review = dict(plan=plan, workspace_root=args["workspace_root"], manifest=args["manifest"])
                adapter.verify_runtime_inputs(**review, unit=None)
                metadata = Path(step["timing"]["metadata"][0]["path"])
                if change == "new-metadata":
                    Path(step["bold_path"].removesuffix(".nii.gz") + ".json").write_bytes(metadata.read_bytes())
                else:
                    path = {
                        "ev": Path(step["ev_paths_by_name"]["condition_a"]),
                        "confound": confounds[1], "sidecar": metadata, "bold": Path(step["bold_path"]),
                    }[change]
                    before = path.stat()
                    data = path.read_bytes()
                    if change in ("ev", "confound"):
                        data = b"2" + data[1:]
                    path.write_bytes(data)
                    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
                adapter.verify_runtime_inputs(**review, unit=plan["units"][0])
                with self.assertRaisesRegex(ValueError, "changed|timing"):
                    adapter.verify_runtime_inputs(**review, unit=None)

    def test_managed_input_replay_accepts_an_explicit_zero_event_column(self):
        from research_platform.neuro.fsl.feat.adapter import FeatAnalysisAdapter

        args, _, _ = self.timing_batch()
        analysis = args["manifest"]["analysis"]
        analysis["stage_config"]["validation"]["empty_ev_policy"] = "as_zero"
        evs = Path(analysis["input_roots"]["evs"]["path"])
        next(evs.rglob("*run-01_desc-condition_a_events.txt")).write_bytes(b"")
        adapter = FeatAnalysisAdapter()
        plan = adapter.build_runtime_plan(**args, managed=True)
        self.assertEqual(plan["steps"][0]["empty_evs"], ["condition_a"])
        adapter.verify_runtime_inputs(plan=plan, workspace_root=args["workspace_root"], manifest=args["manifest"], unit=None)

    def test_managed_input_replay_uses_the_files_seen_before_design_preflight(self):
        from research_platform.neuro.fsl.feat.adapter import FeatAnalysisAdapter

        adapter = FeatAnalysisAdapter()
        args, confounds, _ = self.confound_batch()

        def change_during_preflight(path, **kwargs):
            confounds[0].write_text("5 0\n" * 5)
            return True, "synthetic"

        with mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", change_during_preflight):
            plan = adapter.build_runtime_plan(**args, managed=True)
        with self.assertRaisesRegex(ValueError, "changed"):
            adapter.verify_runtime_inputs(plan=plan, workspace_root=args["workspace_root"], manifest=args["manifest"], unit=None)

    def test_managed_input_replay_detects_fsl_ambiguity_at_planning_and_review(self):
        from research_platform.neuro.fsl.feat.adapter import FeatAnalysisAdapter

        adapter = FeatAnalysisAdapter()
        args, _, design = self.timing_batch()
        root = Path(args["workspace_root"])
        stem = str(next(root.rglob("*run-01*.nii.gz"))).removesuffix(".nii.gz")
        alternate = Path(stem + ".nii")
        alternate.touch()
        with self.assertRaisesRegex(ValueError, "competing"):
            adapter.build_runtime_plan(**args, managed=True)
        self.assertFalse(design.exists())
        alternate.unlink()
        Path(stem + ".nii.backup").touch()
        plan = adapter.build_runtime_plan(**args, managed=True)
        for suffix in ("", ".nii.bz2", ".img.zst", ".hdr.gz"):
            path = Path(stem + suffix)
            path.symlink_to(root / "absent")
            with self.subTest(suffix=suffix), self.assertRaisesRegex(ValueError, "competing"):
                adapter.verify_runtime_inputs(plan=plan, workspace_root=root, manifest=args["manifest"], unit=None)
            path.unlink()

    def test_later_input_or_preflight_error_preserves_every_design(self):
        args, confounds, first = self.confound_batch()
        second = first.with_name(first.name.replace("run-01", "run-02"))
        root = Path(args["manifest"]["analysis"]["input_roots"]["evs"]["path"])
        timing = next(root.rglob("*run-02_desc-condition_b_events.txt"))
        outputs = [first, second, Path(args["plan_path"]), Path(args["command_script_path"])]
        for source, text in (
            (timing, "0 1 1\n1 1 nan\n"), (timing, "0 1 1\n1 -2 0\n"), (timing, ""),
            (confounds[1], "1 2\n" * 4 + "3 bad\n"), (confounds[1], "1 2\n" * 4), (None, ""),
        ):
            original = source.read_text() if source else None
            if source:
                source.write_text(text)
            with self.subTest(text=text, source=source), mock.patch(
                "research_platform.neuro.fsl.feat.runtime.preflight_feat_model",
                side_effect=[(True, "ok"), (True, "ok") if source else (False, "bad model")],
            ):
                with self.assertRaisesRegex(ValueError, "EV|confounds|preflight"):
                    build_runtime_plan(**args)
                for path in outputs:
                    self.assertFalse(path.exists())
                if source:
                    self.assertEqual(source.read_text(), text)
            if source:
                source.write_text(original)
        for path in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("original")
        with mock.patch(
            "research_platform.neuro.fsl.feat.runtime.preflight_feat_model",
            side_effect=[(True, "ok"), (False, "bad model")],
        ):
            with self.assertRaisesRegex(ValueError, "bad model"):
                build_runtime_plan(**args)
        self.assertTrue(all(path.read_text() == "original" for path in outputs))

    def test_confound_alignment_and_host_matrix_use_retained_volumes(self):
        args, confounds, design = self.confound_batch(delete=2)
        content = "12 0\n13 0\n14 0\n"

        def host(command, *, cwd, **kwargs):
            (Path(cwd) / f"{command[1]}.mat").write_text(
                "/NumWaves 7\n/NumPoints 3\n/PPheights 1 2 1 1 1 1 1\n\n/Matrix\n"
                "1 0 0 1 0 12 0\n0 -2e+2 0 0 1 13 0\n.5 1 0 1 0 14 0\n"
            )
            return mock.Mock(returncode=0)

        with (
            mock.patch("shutil.which", return_value="/mock/feat_model"),
            mock.patch("subprocess.run", side_effect=host) as run,
        ):
            steps = build_runtime_plan(**args)["steps"]
        self.assertEqual(len(steps), 2)
        self.assertEqual(len(run.call_args_list), 2)
        for call, step, path in zip(run.call_args_list, steps, confounds, strict=True):
            self.assertEqual(call.args[0], ["/mock/feat_model", Path(step["fsf_path"]).stem, str(path)])
            self.assertFalse(Path(call.kwargs["cwd"]).exists())
            self.assertEqual(path.read_text(), content)
            self.assertEqual(Path(step["ev_paths_by_name"]["condition_a"]).read_text(), "0 1 1\n")
        self.assertIn("set fmri(npts) 5\n", design.read_text())
        self.assertIn("set fmri(ndelete) 2\n", design.read_text())
        confounds[1].write_text("10 0\n11 0\n" + content)
        with self.assertRaisesRegex(ValueError, "confounds.*3"):
            build_runtime_plan(**args)

    def test_preflight_width_includes_only_active_derivatives_and_supplied_confounds(self):
        def host(command, *, cwd, **kwargs):
            width = expected + offset
            (Path(cwd) / f"{command[1]}.mat").write_text(
                f"/NumWaves {width}\n/NumPoints 5\n/Matrix\n" + ("1 " * width + "\n") * 5
            )
            return mock.Mock(returncode=0)

        for nuisance, empty, expected in ((0, False, 5), (0, True, 4), (1, False, 6), (3, True, 7)):
            if nuisance:
                args, files, design = self.confound_batch()
                for path in files:
                    path.write_text(("1 " * nuisance + "\n") * 5)
            else:
                args, _, design = self.timing_batch()
            if empty:
                analysis = args["manifest"]["analysis"]
                analysis["stage_config"]["validation"]["empty_ev_policy"] = "as_zero"
                for path in Path(analysis["input_roots"]["evs"]["path"]).rglob("*condition_b_events.txt"):
                    path.write_text("")
            for offset in (-1, 1, 0):
                with (
                    self.subTest(nuisance=nuisance, empty=empty, offset=offset),
                    mock.patch("shutil.which", return_value="/mock/feat_model"),
                    mock.patch("subprocess.run", side_effect=host),
                ):
                    if offset:
                        with self.assertRaisesRegex(ValueError, "NumWaves"):
                            build_runtime_plan(**args)
                        self.assertFalse(design.exists())
                    else:
                        steps = build_runtime_plan(**args)["steps"]
                        self.assertEqual(len(steps), 2)
                        for step in steps:
                            pes = [name for name in step["expected_products"] if name.startswith("stats/pe")]
                            self.assertEqual(len(pes), expected - nuisance)
                        self.assertIn(f"set fmri(evs_real) {expected - nuisance}\n", design.read_text())

    def test_host_preflight_requires_fresh_rectangular_matrix(self):
        args, _, design = self.timing_batch()
        header = "/NumPoints 5\n/NumWaves 5\n/Matrix\n"
        row = "1 2 0 0 1\n"
        rows = row * 5

        def host(command, *, cwd, **kwargs):
            matrix = Path(cwd) / f"{command[1]}.mat"
            if data in ("symlink", "hardlink"):
                reference = Path(cwd) / "reference.mat"
                reference.write_text(header + rows)
                if data == "symlink":
                    matrix.symlink_to(reference)
                else:
                    matrix.hardlink_to(reference)
            elif data is not None:
                matrix.write_text(data)
            return mock.Mock(returncode=0)

        for data in (
            None, "symlink", "hardlink", "", header, header + rows + row, header + rows + "3\n",
            header + rows.replace("1", "NaN"), header + rows.replace("2", "1e-999"),
            header.replace("/Matrix", "") + rows, header.replace("Waves 5", "Waves 0") + rows,
            "/NumWaves 5\n" + header + rows, "/NumPoints 5\n" + header + rows,
            header.replace("Points 5", "Points 4") + row * 4, header.replace("Points 5", "Points 5.0") + rows,
        ):
            with (
                self.subTest(data=data),
                mock.patch("shutil.which", return_value="/mock/feat_model"),
                mock.patch("subprocess.run", side_effect=host) as run,
            ):
                with self.assertRaisesRegex(ValueError, "preflight"):
                    build_runtime_plan(**args)
                self.assertFalse(design.exists())
                self.assertEqual(len(run.call_args.args[0]), 2)
                self.assertFalse(Path(run.call_args.kwargs["cwd"]).exists())

    def test_preflight_cannot_mistake_the_input_for_host_output(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "from elsewhere.mat"
        path.write_text("/NumWaves 1\n/NumPoints 2\n/Matrix\n1\n0\n")
        with mock.patch("shutil.which", return_value="/mock/feat_model"), mock.patch("subprocess.run") as run:
            run.return_value = mock.Mock(returncode=0)
            self.assertFalse(preflight_feat_model(path)[0])
            run.side_effect = RuntimeError("mock error")
            self.assertFalse(preflight_feat_model(path)[0])

    def test_invalid_model_stops_planning_before_selection(self):
        args, _, design = self.timing_batch()
        analysis = args["manifest"]["analysis"]
        model = analysis["model"]
        contrast = model["contrasts"][0]
        cases = [
            ("name", "other"), ("name", 1), ("ev_order", ["a", "a", "b"]),
            ("derivative_on", "condition_a"), ("nonconvolved", None),
            ("derivative_on", ["button_press"]), ("nonconvolved", ["unknown"]),
            ("contrasts", None), ("contrasts", []), ("contrasts", [None]),
            ("contrasts", [contrast, contrast]),
        ]
        cases.extend(("contrasts", [dict(contrast, weights=w)]) for w in (
            [1, -1], [1, -1, 0, 3], [0, 0, 0], [1, 0, "1e-900"], [0, True, 0],
        ))
        with mock.patch("research_platform.neuro.fsl.feat.runtime.resolve_first_level_inputs") as select:
            select.return_value = ([], [])
            for field, value in cases:
                with self.subTest(field=field, value=value):
                    analysis["model"] = model | {field: value}
                    with self.assertRaisesRegex(ValueError, f"model[.]{field}"):
                        build_runtime_plan(**args)
            analysis["model"] = model
            del analysis["model_ref"]
            with self.assertRaisesRegex(ValueError, "model_ref"):
                build_runtime_plan(**args)
            select.assert_not_called()
        self.assertFalse(design.exists())
        self.assertFalse(Path(args["plan_path"]).exists())

    def test_both_designs_keep_declared_order_derivatives_and_weights(self):
        args, _, _ = self.timing_batch()
        model = args["manifest"]["analysis"]["model"]
        model["ev_order"] = ["condition_b", "button_press", "condition_a"]
        model["contrasts"] = [
            {"name": "b + a #2", "weights": ["-0.10000000000000002", "+5e-324", "1e-200"]},
            {"name": "2", "weights": [0, -0.25, 0]},
            {"name": "diff", "weights": [1, 0, -1]},
        ]
        steps = build_runtime_plan(**args)["steps"]
        self.assertEqual(len(steps), 2)
        weights = ((-0.10000000000000002, 5e-324, 1e-200), (0, -0.25, 0), (1, 0, -1))
        for step in steps:
            lines = Path(step["fsf_path"]).read_text().splitlines()
            self.assertIn('set fmri(conname_orig.1) "b + a #2"', lines)
            self.assertIn('set fmri(conname_real.2) "2"', lines)
            for index, (conv, deriv) in enumerate(((3, 1), (0, 0), (3, 1)), 1):
                self.assertIn(f'set fmri(evtitle{index}) "{model["ev_order"][index - 1]}"', lines)
                self.assertIn(f"set fmri(convolve{index}) {conv}", lines)
                self.assertIn(f"set fmri(deriv_yn{index}) {deriv}", lines)
            for index, (a, b, c) in enumerate(weights, 1):
                for mode, expected in (("orig", [a, b, c]), ("real", [a, 0, b, c, 0])):
                    prefix = f"set fmri(con_{mode}{index}."
                    actual = [float(line.split()[-1]) for line in lines if line.startswith(prefix)]
                    self.assertEqual(actual, expected)

    def test_fsf_paths_preserve_literal_text(self):
        model = FeatFirstLevelModel("task", ["café+"], [], [FeatContrast("Δ #2 + 1", [1])])
        path = Path("étude #2 + 1")
        fields = dict(out_dir=path, bold_path=path, confounds_path=path, ev_paths_by_name={"café+": path})

        def render(**paths):
            plan = FeatFirstLevelPlan(
                row={}, entities={}, bids_base="task", missing_evs=[], fsf_path=Path("design"), **paths,
            )
            return render_first_level_fsf(model=model, plan=plan, tr=1, npts=5, settings={})

        text = render(**fields)
        self.assertEqual(text.count(f'"{path}"'), 4)
        self.assertIn('set fmri(conname_orig.1) "Δ #2 + 1"', text)
        self.assertIn('set fmri(evtitle1) "café+"', text)
        for key in fields:
            for symbol in ('"', "\\", "\t", "\n", "$", "[", "]"):
                bad = Path(f"site {symbol}x")
                value = {"café+": bad} if key == "ev_paths_by_name" else bad
                with self.subTest(field=key, symbol=symbol), self.assertRaisesRegex(ValueError, "FSF"):
                    render(**(fields | {key: value}))

    def test_invalid_output_directory_fails_before_preflight(self):
        args, _, _ = self.timing_batch()
        args["manifest"]["execution"]["output_dir"] = "site [one]"
        with mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model") as check:
            check.return_value = (True, "")
            with self.assertRaisesRegex(ValueError, "FSF"):
                build_runtime_plan(**args)
            check.assert_not_called()
        self.assertFalse(Path(args["plan_path"]).exists())
        self.assertFalse(list((Path(args["workspace_root"]) / "site [one]").rglob("*.fsf")))

    def test_direct_render_keeps_empty_column_and_rejects_wrong_counts(self):
        contrast = FeatContrast("effect", [0.25, -0.5])
        model = FeatFirstLevelModel("task", ["a", "b"], ["a", "b"], [contrast])
        plan = FeatFirstLevelPlan(
            row={}, entities={}, bids_base="task", bold_path=Path("bold"), confounds_path=None,
            ev_paths_by_name={"b": Path("b.txt")}, missing_evs=[], out_dir=Path("out"),
            fsf_path=Path("design"), empty_evs=["a"],
        )
        kwargs = dict(model=model, plan=plan, tr=1.0, npts=5, settings={})
        lines = render_first_level_fsf(**kwargs).splitlines()
        self.assertIn("set fmri(deriv_yn1) 0", lines)
        self.assertIn("set fmri(con_real1.1) 0.25", lines)
        self.assertIn("set fmri(con_real1.2) -0.5", lines)
        self.assertIn("set fmri(con_real1.3) 0.0", lines)
        for weights in ([1], [1, 0, 2]):
            with self.subTest(weights=weights), self.assertRaisesRegex(ValueError, "weights"):
                contrast.weights[:] = weights
                render_first_level_fsf(**kwargs)

    def test_timing_published_in_seconds_with_original_evidence(self):
        args, sidecar, design = self.timing_batch()
        build_runtime_plan(**args)
        first, second = json.loads(Path(args["plan_path"]).read_text())["steps"]
        self.assertIn("set fmri(tr) 1.0\n", design.read_text())
        self.assertIn("set fmri(npts) 5\n", design.read_text())
        self.assertEqual(first["timing"]["source"], "header")
        self.assertEqual(second["timing"]["tr_seconds"], 1.25)
        self.assertIn("set fmri(tr) 1.25\n", Path(second["fsf_path"]).read_text())
        sidecar.write_text('{"RepetitionTime": 1.75}')
        args["manifest"]["analysis"]["stage_config"]["overwrite"]["design"] = True
        args["manifest"]["analysis"]["stage_config"]["settings"]["tr"] = 2.0
        result = build_runtime_plan(**self.fresh_controls(args, "tr-override"))
        timing = result["steps"][1]["timing"]
        self.assertEqual(timing["source"], "override")
        self.assertEqual(timing["tr_seconds"], 2.0)
        self.assertEqual(timing["nvols"], 5)
        self.assertEqual(timing["pixdim4"], 1250)
        self.assertEqual(timing["units"], "ms")
        self.assertEqual(timing["metadata"], [{"path": str(sidecar), "RepetitionTime": 1.75}])
        self.assertIn("set fmri(tr) 2.0\n", Path(second["fsf_path"]).read_text())

    def test_only_raw_dataset_supplies_sibling_pipelines(self):
        args, _, design = self.timing_batch()
        dataset = args["manifest"]["dataset"]
        root = Path(args["workspace_root"])
        processed = (root / dataset["derivative_root"]).rename(root / "processed")
        dataset["derivative_root"] = str(processed)
        image = next(processed.rglob("*run-01*.nii.gz"))
        header = nib.Nifti1Header(gzip.decompress(image.read_bytes()))
        header["pixdim"][4] = 0
        image.write_bytes(gzip.compress(header.binaryblock))
        for source, tr in ((processed, 9), (root / dataset["root"], 0.857)):
            func = source / "derivatives/upstream/sub-001/ses-01/func"
            func.mkdir(parents=True)
            sidecar = func / "sub-001_ses-01_task-rest_run-01_desc-other_bold.json"
            sidecar.write_text(json.dumps({"RepetitionTime": tr}))
        timing = build_runtime_plan(**args)["steps"][0]["timing"]
        self.assertEqual(timing["metadata"], [{"path": str(sidecar), "RepetitionTime": 0.857}])
        self.assertIn("set fmri(tr) 0.857\n", design.read_text())

    def test_invalid_later_timing_or_override_preserves_design(self):
        args, sidecar, design = self.timing_batch()
        design.parent.mkdir(parents=True)
        design.write_text("previous design")
        settings = args["manifest"]["analysis"]["stage_config"]["settings"]
        for bad in (True, False, 0, -1, float("nan"), float("inf"), [], {}, "2", ""):
            settings["tr"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_runtime_plan(**args)
        settings["tr"] = None
        sidecar.write_text('{"RepetitionTime": 2}')
        with self.assertRaises(ValueError):
            build_runtime_plan(**args)
        self.assertEqual(design.read_text(), "previous design")
        self.assertFalse(Path(args["plan_path"]).exists())
        self.assertFalse(Path(args["command_script_path"]).exists())

    def test_design_settings_rejected_before_writing_any_design(self):
        args, _, design = self.timing_batch()
        stage = args["manifest"]["analysis"]["stage_config"]
        bad = [
            None, [], {"smooth": 1, "smooth_mm": 2},
            {"delete_vols": 4}, {"slice_timing": 3}, {"slice_timing": 4},
            {"slice_timing": 6}, {"hpf": 0}, {"hpf": False}, {"smooth_mm": True},
            {"smooth_mm": "1e-900"}, {"delete_vols": True},
        ]
        for key in ("hpf", "smooth", "smooth_mm", "delete_vols", "norm", "mc", "bet", "prewhiten", "slice_timing"):
            bad.extend({key: value} for value in (-1, "", [], {}, "NaN", "1_0", float("inf")))
        for key in ("delete_vols", "slice_timing", "norm", "mc", "bet", "prewhiten"):
            bad.append({key: 1.5})
        for settings in bad:
            stage["settings"] = settings
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                build_runtime_plan(**args)
        self.assertFalse(design.exists())
        self.assertFalse(Path(args["plan_path"]).exists())

    def test_delete_vols_checked_across_batch_before_first_design(self):
        args, _, design = self.timing_batch()
        args["manifest"]["analysis"]["stage_config"]["settings"]["delete_vols"] = 3
        image = next(Path(args["workspace_root"]).rglob("*run-02*.nii.gz"))
        header = nib.Nifti1Header(gzip.decompress(image.read_bytes()))
        header["dim"][4] = 4
        image.write_bytes(gzip.compress(header.binaryblock))
        with self.assertRaisesRegex(ValueError, "delete_vols"):
            build_runtime_plan(**args)
        self.assertFalse(design.exists())

    def test_design_settings_render_exact_modes_and_numeric_strings(self):
        from research_platform.neuro.fsl.feat.adapter import FeatAnalysisAdapter

        args, _, design = self.timing_batch()
        stage = args["manifest"]["analysis"]["stage_config"]
        stage["overwrite"]["design"] = True
        for mode in (0, 1, 2, 5):
            stage["settings"] = FeatAnalysisAdapter().configure_first_level_settings(
                settings={
                    "slice_timing": str(mode), "delete_vols": "3", "hpf": "+2e+1",
                    "smooth_mm": 0, "smooth": 6 if mode else "0.0",
                    "norm": True, "prewhiten": False, "bet": 1, "mc": 1,
                },
                changes={"bet": 0, "smooth_mm": "0"} if mode else {"bet": 0},
            )
            published = build_runtime_plan(**self.fresh_controls(args, mode))["steps"][0]["settings"]
            self.assertEqual((published["tr"], published["slice_timing"], published["bet"]), (1, mode, 0))
            expected = {
                "st": mode, "ndelete": 3, "paradigm_hp": 20.0, "smooth": 0.0,
                "norm_yn": 1, "prewhiten_yn": 0, "bet_yn": 0, "mc": 1,
            }
            for key, value in expected.items():
                self.assertIn(f"set fmri({key}) {value}\n", design.read_text())

    def test_later_metadata_protected_from_all_outputs(self):
        for target in ("plan_path", "command_script_path", "symlink", "hardlink"):
            args, sidecar, design = self.timing_batch()
            if target in args:
                args[target] = str(sidecar)
            else:
                design.parent.mkdir(parents=True)
                if target == "symlink":
                    design.symlink_to(sidecar)
                else:
                    design.hardlink_to(sidecar)
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "collision"):
                build_runtime_plan(**args)
            self.assertEqual(sidecar.read_text(), '{"RepetitionTime": 1.25}')

    def test_preflight_sidecars_cannot_overwrite_existing_files_or_linked_timings(self):
        for link in ("existing", "ev_to_mat", "mat_to_ev", "hardlink"):
            with self.subTest(link=link), tempfile.TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir) / "workspace"
                manifest, plan, script = _build_manifest(workspace_root=root, mode="local", runtime_profile={})
                base = "sub-001_ses-01_task-rest_run-01"
                matrix = plan.parent / "fsf" / "sub-001" / "ses-01" / f"{base}.mat"
                matrix.parent.mkdir(parents=True)
                ev_root = Path(manifest["analysis"]["input_roots"]["evs"]["path"])
                timing = next(ev_root.rglob("*_desc-condition_a_events.txt"))
                if link == "existing":
                    matrix.write_text("previous design")
                elif link == "ev_to_mat":
                    timing.rename(matrix)
                    timing.symlink_to(matrix)
                    _include_outputs_in_event_root(manifest)
                elif link == "mat_to_ev":
                    matrix.symlink_to(timing)
                else:
                    matrix.hardlink_to(timing)
                original = matrix.read_bytes()
                designs = []

                def fake_model(command, *, cwd, **kwargs):
                    directory = Path(cwd)
                    designs.append((directory / f"{command[1]}.fsf").read_text())
                    (directory / f"{command[1]}.mat").write_text(
                        "/NumWaves 5\n/NumPoints 120\n/Matrix\n" + "1 0 0 1 0\n" * 120
                    )
                    return mock.Mock(returncode=0)

                with (
                    mock.patch("shutil.which", return_value="/mock/feat_model"),
                    mock.patch("subprocess.run", side_effect=fake_model) as run,

                ):
                    build_runtime_plan(
                        manifest=manifest, workspace_root=str(root),
                        plan_path=str(plan), command_script_path=str(script)
                    )
                self.assertEqual(timing.read_text(), "0 1 1\n")
                self.assertEqual(matrix.read_bytes(), original)
                self.assertEqual(designs, [matrix.with_suffix(".fsf").read_text()])
                self.assertIn(str(timing.resolve()), designs[0])
                self.assertFalse(Path(run.call_args.kwargs["cwd"]).exists())

    def test_preflight_cleans_up_and_preserves_failure_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            design = Path(tmp_dir) / "test.fsf"
            design.write_text("original")
            with mock.patch("subprocess.run") as run:
                ok, message = preflight_feat_model(design)
                self.assertTrue(ok)
                self.assertIn("skipping", message)
                run.assert_not_called()
            with (
                mock.patch("shutil.which", return_value="/mock/feat_model"),
                mock.patch("subprocess.run") as run,
            ):
                run.return_value = mock.Mock(returncode=1, stderr="first\nsecond\n")
                ok, message = preflight_feat_model(design)
                self.assertFalse(ok)
                self.assertIn("first\nsecond", message)
                self.assertFalse(Path(run.call_args.kwargs["cwd"]).exists())
                run.side_effect = OSError("test failure")
                ok, message = preflight_feat_model(design)
                self.assertFalse(ok)
                self.assertIn("test failure", message)
                self.assertFalse(Path(run.call_args.kwargs["cwd"]).exists())
            self.assertEqual(design.read_text(), "original")

    def test_failed_preflight_preserves_existing_fsf(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "workspace"
            manifest, plan, script = _build_manifest(workspace_root=root, mode="local", runtime_profile={})
            design = plan.parent / "fsf/sub-001/ses-01/sub-001_ses-01_task-rest_run-01.fsf"
            design.parent.mkdir(parents=True)
            design.write_text("original")
            with (

                mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", return_value=(False, "bad model")),
                self.assertRaisesRegex(ValueError, "bad model"),
            ):
                build_runtime_plan(
                    manifest=manifest, workspace_root=str(root),
                    plan_path=str(plan), command_script_path=str(script)
                )
            self.assertEqual(design.read_text(), "original")
            self.assertFalse(plan.exists())

    def test_saved_selection_and_batch_integrity_checked_before_planning(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "workspace"
            manifest, plan, script = _build_manifest(workspace_root=root, mode="local", runtime_profile={})
            batch = root / manifest["batch"]["path"]
            original = batch.read_text()
            with mock.patch("research_platform.neuro.fsl.feat.runtime.resolve_timing") as infer:
                for overrides in (
                    {"selection": {"subject_id": ["001", "002"]}},
                    {"selection": {"task_id": "study"}},
                    {"batch": manifest["batch"] | {"filters": {"run_id": ["02"]}}},
                    {"batch": manifest["batch"] | {"row_count": 2}},
                    {"analysis": manifest["analysis"] | {"stage_config": {"run_id": "02"}}},
                    {"selection": {"subject_id": "001"}, "batch": manifest["batch"] | {"filters": {"subject_id": ["002"]}}},
                ):
                    with self.subTest(overrides=overrides.keys()), self.assertRaises(ValueError):
                        build_runtime_plan(
                            manifest=manifest | overrides, workspace_root=str(root),
                            plan_path=str(plan), command_script_path=str(script)
                        )
                    self.assertFalse(plan.parent.exists())

                for malformed in (
                    original.replace("run_id", "task_id"), original.replace("sub-001", ""),
                    original.replace("run_id", "rnu_id"), original.replace("session_id", "ses"),
                    original.replace("task_id", "task"),
                    original.replace("\trun-01", ""), original.replace("run-01", "run-01\textra"),
                    original.replace("run-01", '"run-01'), original.splitlines()[0] + "\n", "",
                ):
                    batch.write_text(malformed)
                    with self.subTest(batch=malformed), self.assertRaises(ValueError):
                        build_runtime_plan(
                            manifest=manifest, workspace_root=str(root),
                            plan_path=str(plan), command_script_path=str(script)
                        )
                    self.assertFalse(plan.parent.exists())
                infer.assert_not_called()

    def test_runtime_batch_alias_rejected_before_feat_planning(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        manifest, plan, script = _build_manifest(workspace_root=root, mode="local", runtime_profile={})
        batch = root / manifest["batch"]["path"]
        alias = batch.with_name("alias.tsv")
        alias.symlink_to(batch)
        manifest["batch"]["path"] = str(alias.relative_to(root))
        with mock.patch("research_platform.neuro.fsl.feat.runtime.resolve_timing", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "batch"):
                build_runtime_plan(
                    manifest=manifest, workspace_root=str(root), plan_path=str(plan), command_script_path=str(script)
                )
        self.assertFalse(plan.parent.exists())

    def test_rendered_batch_digest_binds_order_and_contents(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "workspace"
            manifest, plan, script = _build_manifest(workspace_root=root, mode="local", runtime_profile={})
            batch = root / manifest["batch"]["path"]
            header, first = batch.read_text().splitlines()
            second = first.replace("001", "002")
            batch.write_text(f"{header}\n{first}\n{second}\n")
            manifest["batch"].update(source_sha256=sha256(batch.read_bytes()).hexdigest(), row_count=2)
            for rows in ((second, first), (first, second.replace("002", "003"))):
                batch.write_text("\n".join((header, *rows)) + "\n")
                with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "digest|SHA-256"):
                    build_runtime_plan(
                        manifest=manifest, workspace_root=str(root), plan_path=str(plan), command_script_path=str(script)
                    )
                self.assertFalse(plan.parent.exists())

    def test_legacy_selection_overrides_stage_and_preserves_metadata(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "workspace"
            manifest, plan, script = _build_manifest(workspace_root=root, mode="local", runtime_profile={})
            batch = root / manifest["batch"]["path"]
            header, row = batch.read_text().splitlines()
            batch.write_text(f"{header}\tnote\n{row}\tkeep\n{row.replace('001', '002')}\tother\n")
            manifest["selection"] = {"subject_id": "001"}
            manifest["analysis"]["stage_config"]["subject_id"] = "002"
            with mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", return_value=(True, "mock")):
                result = build_runtime_plan(
                    manifest=manifest, workspace_root=str(root), plan_path=str(plan), command_script_path=str(script)
                )
            self.assertEqual(len(result["steps"]), 1)
            self.assertEqual(result["steps"][0]["row"]["note"], "keep")

    def test_bad_selection_or_target_collision_fails_before_writes(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "workspace"
            manifest, plan, script = _build_manifest(workspace_root=root, mode="local", runtime_profile={})
            batch = root / manifest["batch"]["path"]
            original = batch.read_text()
            with mock.patch("research_platform.neuro.fsl.feat.runtime.resolve_timing") as infer:
                for run in ("run-01", "run-02"):
                    batch.write_text(original + f"sub-001\tses-01\ttask-rest\t{run}\n")
                    with self.subTest(run=run), self.assertRaises(ValueError):
                        build_runtime_plan(
                            manifest=manifest, workspace_root=str(root),
                            plan_path=str(plan), command_script_path=str(script)
                        )
                    self.assertFalse(plan.parent.exists())
                batch.write_text(original)
                with self.assertRaisesRegex(ValueError, "collision"):
                    build_runtime_plan(
                        manifest=manifest, workspace_root=str(root),
                        plan_path=str(plan), command_script_path=str(plan)
                    )
                self.assertFalse(plan.parent.exists())
                linked_plan = root / "plan.json"
                linked_plan.hardlink_to(batch)
                with self.assertRaisesRegex(ValueError, "extra hard links"):
                    build_runtime_plan(
                        manifest=manifest, workspace_root=str(root),
                        plan_path=str(linked_plan), command_script_path=str(script)
                    )
                self.assertEqual(batch.read_text(), original)
                infer.assert_not_called()

    def test_target_and_marker_collisions_precede_any_output_writes(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "workspace"
            manifest, plan, script = _build_manifest(workspace_root=root, mode="local", runtime_profile={})
            manifest["tool"]["runtime_metadata"]["completion_marker_filename"] = "complete.txt"
            outputs = plan.parent
            markers = outputs / "runtime-plan-markers" / "feat"
            base = "sub-001_ses-01_task-rest_run-01"
            marker = markers / f"{base}.txt"
            results = outputs / "fsl_feat" / "sub-001" / "ses-01" / f"{base}.feat"
            with mock.patch("research_platform.neuro.fsl.feat.runtime.resolve_timing") as infer:
                for target, command in (
                    (marker, script), (markers / "_container-ready.txt", script),
                    (outputs / "complete.txt", script), (plan, plan / "child"),
                    (plan, outputs / "fsf"), (results / "design.txt", script),
                ):
                    with self.subTest(target=target, script=command), self.assertRaisesRegex(ValueError, "collision"):
                        build_runtime_plan(
                            manifest=manifest, workspace_root=str(root),
                            plan_path=str(target), command_script_path=str(command)
                        )
                    self.assertFalse(outputs.exists())
                markers.mkdir(parents=True)
                marker.write_text("0 1 1\n")
                ev_root = Path(manifest["analysis"]["input_roots"]["evs"]["path"])
                timing = next(ev_root.rglob("*_desc-condition_a_events.txt"))
                timing.unlink()
                timing.symlink_to(marker)
                with self.assertRaisesRegex(ValueError, "outside its input root"):
                    build_runtime_plan(
                        manifest=manifest, workspace_root=str(root),
                        plan_path=str(plan), command_script_path=str(script)
                    )
                _include_outputs_in_event_root(manifest)
                with self.assertRaisesRegex(ValueError, "collision"):
                    build_runtime_plan(
                        manifest=manifest, workspace_root=str(root),
                        plan_path=str(plan), command_script_path=str(script)
                    )
                infer.assert_not_called()
                self.assertFalse(plan.exists())
                self.assertFalse((outputs / "fsf").exists())

    def test_existing_wrong_type_and_declared_completion_path_are_checked_before_writes(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "workspace"
            manifest, plan, script = _build_manifest(workspace_root=root, mode="local", runtime_profile={})
            folder = root / "existing"
            folder.mkdir()
            file = folder / "file"
            file.touch()
            manifest["outputs"] = {"completion_marker": "done.txt"}
            with mock.patch("research_platform.neuro.fsl.feat.runtime.resolve_timing") as infer:
                for command in (folder, file / "child", root / "done.txt"):
                    with self.subTest(command=command), self.assertRaisesRegex(ValueError, "collision"):
                        build_runtime_plan(
                            manifest=manifest, workspace_root=str(root),
                            plan_path=str(plan), command_script_path=str(command)
                        )
                    self.assertFalse(plan.parent.exists())
                infer.assert_not_called()

    def test_build_runtime_plan_keeps_native_feat_command_and_headless_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            manifest, plan_path, command_script_path = _build_manifest(
                workspace_root=workspace_root,
                mode="local",
                runtime_profile={
                    "local": {
                        "execution_backend": "native",
                        "environment": {"FSLOUTPUTTYPE": "NIFTI_GZ"},
                    }
                },
            )

            with mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", return_value=(True, "feat_model ok")):
                plan = build_runtime_plan(
                    manifest=manifest,
                    workspace_root=str(workspace_root),
                    plan_path=str(plan_path),
                    command_script_path=str(command_script_path),
                )

        step = plan["steps"][0]
        self.assertEqual(step["command"], ["feat", step["fsf_path"]])
        self.assertIsNone(step["confounds_path"])
        self.assertEqual(set(step["ev_paths_by_name"]), {"condition_a", "condition_b", "button_press"})
        self.assertTrue(step["ev_paths_by_name"]["condition_a"].endswith("_run-01_desc-condition_a_events.txt"))
        self.assertEqual(step["backend"], "native")
        self.assertEqual(step["env"]["FSLOUTPUTTYPE"], "NIFTI_GZ")
        self.assertEqual(step["env"]["FSL_FEAT_WATCH"], "0")
        self.assertEqual(step["env"]["BROWSER"], "false")

    def test_build_runtime_plan_wraps_apptainer_backend_with_pull_and_external_binds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            manifest, plan_path, command_script_path = _build_manifest(
                workspace_root=workspace_root,
                mode="slurm",
                runtime_profile={
                    "slurm": {
                        "execution_backend": "apptainer",
                        "environment": {"FSLOUTPUTTYPE": "NIFTI_GZ"},
                        "container": {
                            "enabled": True,
                            "backend": "apptainer",
                            "image": "docker://ghcr.io/example/fsl:6.0.7",
                            "pull_mode": "if_missing",
                            "image_name": "fsl-feat",
                            "image_root": "$SCRATCH/containers/fsl",
                        },
                    }
                },
            )

            with mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", return_value=(True, "feat_model ok")):
                plan = build_runtime_plan(
                    manifest=manifest,
                    workspace_root=str(workspace_root),
                    plan_path=str(plan_path),
                    command_script_path=str(command_script_path),
                )

        step = plan["steps"][0]
        self.assertEqual(step["command"][:2], ["bash", "-lc"])
        self.assertEqual(step["backend"], "apptainer")
        self.assertIsNotNone(plan["container_prep"])
        prep_command = plan["container_prep"]["command"]
        self.assertEqual(prep_command[:2], ["bash", "-lc"])
        self.assertIn('export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${SLURM_TMPDIR:-$SCRATCH/apptainer-tmp}}"', prep_command[2])
        self.assertIn('apptainer pull "$TMP_IMAGE" "$IMAGE_SOURCE"', prep_command[2])
        self.assertIn("os.link(", prep_command[2])
        self.assertNotIn(".lock.d", prep_command[2])
        self.assertIn("exec apptainer exec --cleanenv", step["command"][2])
        self.assertNotIn("apptainer pull", step["command"][2])
        self.assertIn('$SCRATCH/containers/fsl/fsl-feat.sif', step["command"][2])
        self.assertIn(
            f"--bind {(workspace_root.parent / f'{workspace_root.name}-events').resolve()}:{(workspace_root.parent / f'{workspace_root.name}-events').resolve()}",
            step["command"][2],
        )
        self.assertIn(
            f"--bind {workspace_root.resolve()}:{workspace_root.resolve()}",
            step["command"][2],
        )
        self.assertEqual(step["container_env"]["BROWSER"], "false")
        self.assertEqual(step["container_env"]["FSL_FEAT_WATCH"], "0")

    def test_build_runtime_plan_supports_singularity_with_prebuilt_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            manifest, plan_path, command_script_path = _build_manifest(
                workspace_root=workspace_root,
                mode="slurm",
                runtime_profile={
                    "slurm": {
                        "execution_backend": "singularity",
                        "environment": {"FSLOUTPUTTYPE": "NIFTI_GZ"},
                        "container": {
                            "enabled": True,
                            "backend": "singularity",
                            "image": "/shared/containers/fsl-feat.sif",
                            "pull_mode": "never",
                        },
                    }
                },
            )

            with mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", return_value=(True, "feat_model ok")):
                plan = build_runtime_plan(
                    manifest=manifest,
                    workspace_root=str(workspace_root),
                    plan_path=str(plan_path),
                    command_script_path=str(command_script_path),
                )

        step = plan["steps"][0]
        self.assertEqual(step["command"][:2], ["bash", "-lc"])
        self.assertIn("exec singularity exec --cleanenv", step["command"][2])
        self.assertNotIn("singularity pull", step["command"][2])
        self.assertIsNone(plan["container_prep"])
        self.assertIn("/shared/containers/fsl-feat.sif", step["command"][2])

    def test_build_runtime_plan_nests_feat_outputs_by_subject_and_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            manifest, plan_path, command_script_path = _build_manifest(
                workspace_root=workspace_root,
                mode="local",
                runtime_profile={
                    "local": {
                        "execution_backend": "native",
                        "environment": {"FSLOUTPUTTYPE": "NIFTI_GZ"},
                    }
                },
            )

            with mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", return_value=(True, "feat_model ok")):
                plan = build_runtime_plan(
                    manifest=manifest,
                    workspace_root=str(workspace_root),
                    plan_path=str(plan_path),
                    command_script_path=str(command_script_path),
                )

        step = plan["steps"][0]
        self.assertIn("/outputs/fsl_feat/sub-001/ses-01/sub-001_ses-01_task-rest_run-01.feat", step["output_dir"])
        self.assertIn("/outputs/fsf/sub-001/ses-01/sub-001_ses-01_task-rest_run-01.fsf", step["fsf_path"])

    def test_build_runtime_plan_appends_output_desc_to_feat_and_fsf_stems(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            manifest, plan_path, command_script_path = _build_manifest(
                workspace_root=workspace_root,
                mode="local",
                runtime_profile={
                    "local": {
                        "execution_backend": "native",
                        "environment": {"FSLOUTPUTTYPE": "NIFTI_GZ"},
                    }
                },
                outputs={"desc": "modelA"},
            )

            with mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", return_value=(True, "feat_model ok")):
                plan = build_runtime_plan(
                    manifest=manifest,
                    workspace_root=str(workspace_root),
                    plan_path=str(plan_path),
                    command_script_path=str(command_script_path),
                )

        step = plan["steps"][0]
        self.assertIn("/outputs/fsl_feat/sub-001/ses-01/sub-001_ses-01_task-rest_run-01_desc-modelA.feat", step["output_dir"])
        self.assertIn("/outputs/fsf/sub-001/ses-01/sub-001_ses-01_task-rest_run-01_desc-modelA.fsf", step["fsf_path"])

    def test_build_runtime_plan_renders_zero_smoothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            manifest, plan_path, command_script_path = _build_manifest(
                workspace_root=workspace_root,
                mode="local",
                runtime_profile={
                    "local": {
                        "execution_backend": "native",
                        "environment": {"FSLOUTPUTTYPE": "NIFTI_GZ"},
                    }
                },
                settings={"tr": None, "hpf": 100.0, "smooth_mm": 0.0},
            )

            with mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", return_value=(True, "feat_model ok")):
                plan = build_runtime_plan(
                    manifest=manifest,
                    workspace_root=str(workspace_root),
                    plan_path=str(plan_path),
                    command_script_path=str(command_script_path),
                )
            fsf_text = Path(plan["steps"][0]["fsf_path"]).read_text(encoding="utf-8")

        self.assertIn("set fmri(smooth) 0.0", fsf_text)

    def test_feat_output_parent_omits_session_segment_when_missing(self) -> None:
        parent = _feat_output_parent(
            row={"subject_id": "sub-001", "session_id": ""},
            entities={"subject_id": "sub-001"},
        )

        self.assertEqual(parent, Path("sub-001"))

    def test_feat_output_stem_appends_optional_desc(self) -> None:
        self.assertEqual(_feat_output_stem("sub-001_task-rest_run-01", output_desc=None), "sub-001_task-rest_run-01")
        self.assertEqual(
            _feat_output_stem("sub-001_task-rest_run-01", output_desc="modelA"),
            "sub-001_task-rest_run-01_desc-modelA",
        )

    def test_build_runtime_plan_renders_empty_ev_as_zero_and_disables_derivative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            manifest, plan_path, command_script_path = _build_manifest(
                workspace_root=workspace_root,
                mode="local",
                runtime_profile={
                    "local": {
                        "execution_backend": "native",
                        "environment": {"FSLOUTPUTTYPE": "NIFTI_GZ"},
                    }
                },
                empty_ev_names={"condition_a"},
                validation={"require_confounds": False, "allow_missing_evs": False, "empty_ev_policy": "as_zero"},
            )

            with mock.patch("research_platform.neuro.fsl.feat.runtime.preflight_feat_model", return_value=(True, "feat_model ok")):
                plan = build_runtime_plan(
                    manifest=manifest,
                    workspace_root=str(workspace_root),
                    plan_path=str(plan_path),
                    command_script_path=str(command_script_path),
                )
            fsf_text = Path(plan["steps"][0]["fsf_path"]).read_text(encoding="utf-8")

        self.assertIn("set fmri(evs_real) 4", fsf_text)
        self.assertIn("set fmri(shape1) 10", fsf_text)
        self.assertIn("set fmri(convolve1) 0", fsf_text)
        self.assertIn("set fmri(deriv_yn1) 0", fsf_text)
        self.assertNotIn("set fmri(custom1)", fsf_text)
        self.assertIn("set fmri(shape2) 3", fsf_text)
        self.assertIn("set fmri(deriv_yn2) 1", fsf_text)
        self.assertIn("set fmri(con_real1.1) 1.0", fsf_text)
        self.assertIn("set fmri(con_real1.4) 0.0", fsf_text)
        self.assertNotIn("set fmri(con_real1.5)", fsf_text)

    def test_build_runtime_plan_rejects_empty_ev_when_policy_is_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            manifest, plan_path, command_script_path = _build_manifest(
                workspace_root=workspace_root,
                mode="local",
                runtime_profile={
                    "local": {
                        "execution_backend": "native",
                        "environment": {"FSLOUTPUTTYPE": "NIFTI_GZ"},
                    }
                },
                empty_ev_names={"condition_a"},
                validation={"require_confounds": False, "allow_missing_evs": False, "empty_ev_policy": "fail"},
            )

            with self.assertRaises(ValueError) as exc_info:
                build_runtime_plan(
                    manifest=manifest,
                    workspace_root=str(workspace_root),
                    plan_path=str(plan_path),
                    command_script_path=str(command_script_path),
                )

        self.assertIn("EV file is empty", str(exc_info.exception))


def _include_outputs_in_event_root(manifest):
    """Exercise output collisions even when a timing symlink stays inside its root."""
    analysis = manifest["analysis"]
    events = analysis["input_roots"]["evs"]
    directory = Path(events["path"])
    events["path"] = str(directory.parent)
    evs = analysis["inputs"]["evs"]
    evs["patterns"] = [
        pattern.replace("{input_root}/", "{input_root}/" + directory.name + "/") for pattern in evs["patterns"]
    ]


def _build_manifest(
    *,
    workspace_root: Path,
    mode: str,
    runtime_profile: dict[str, object],
    empty_ev_names: set[str] | None = None,
    validation: dict[str, object] | None = None,
    outputs: dict[str, object] | None = None,
    settings: dict[str, object] | None = None,
) -> tuple[dict[str, object], Path, Path]:
    dataset_root = workspace_root / "datasets" / "project-demo"
    derivative_root = workspace_root / "external" / "derivatives" / "fmriprep"
    events_root = workspace_root.parent / f"{workspace_root.name}-events"
    func_root = derivative_root / "sub-001" / "ses-01" / "func"
    event_func_root = events_root / "sub-001" / "ses-01" / "func"
    func_root.mkdir(parents=True, exist_ok=True)
    event_func_root.mkdir(parents=True, exist_ok=True)
    dataset_root.mkdir(parents=True, exist_ok=True)

    image = func_root / "sub-001_ses-01_task-rest_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"
    header = nib.Nifti1Header()
    header.set_data_shape((2, 3, 4, 120))
    header.set_xyzt_units("mm", "sec")
    header["pixdim"][4] = 2.0
    image.write_bytes(gzip.compress(header.binaryblock))
    empty_ev_names = empty_ev_names or set()
    for ev_name in ("condition_a", "condition_b", "button_press"):
        (
            event_func_root / f"sub-001_ses-01_task-rest_run-01_desc-{ev_name}_events.txt"
        ).write_text("" if ev_name in empty_ev_names else "0 1 1\n", encoding="utf-8")

    batch_path = workspace_root / "project" / "project-demo" / "manifests" / "batches" / "feat_first_level.tsv"
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    batch_path.write_text("subject_id\tsession_id\ttask_id\trun_id\nsub-001\tses-01\ttask-rest\trun-01\n", encoding="utf-8")

    output_dir = workspace_root / "artifacts" / "runs" / f"feat-{mode}" / "outputs"
    plan_path = output_dir / "fsl-feat-plan.json"
    command_script_path = output_dir / "run-fsl-feat.sh"

    manifest: dict[str, object] = {
        "batch": {"path": str(batch_path.relative_to(workspace_root))},
        "dataset": {
            "name": "project-demo",
            "root": str(dataset_root.relative_to(workspace_root)),
            "derivative_root": str(derivative_root.relative_to(workspace_root)),
        },
        "execution": {
            "mode": mode,
            "output_dir": str(output_dir.relative_to(workspace_root)) if mode == "local" else str(output_dir),
            "work_dir": str((workspace_root / "artifacts" / "runs" / f"feat-{mode}" / "work").relative_to(workspace_root))
            if mode == "local"
            else str(workspace_root / "artifacts" / "runs" / f"feat-{mode}" / "work"),
        },
        "analysis": {
            "stage": "first_level",
            "inputs": {
                "bold": {
                    "patterns": [
                        "{derivative_root}/{subject_dir}/{session_dir}/func/{bids_base}_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"
                    ]
                },
                "evs": {
                    "root_ref": "evs",
                    "patterns": [
                        "{input_root}/{subject_dir}/{session_dir}/func/{bids_base}_desc-{ev_name}_events.txt"
                    ],
                },
            },
            "input_roots": {
                "evs": {
                    "path": str(events_root),
                    "remote_root": "/remote/analysis/events",
                    "sync_enabled": True,
                }
            },
            "stage_config": {
                "validation": validation or {"require_confounds": False, "allow_missing_evs": False},
                "overwrite": {"design": False, "results": False},
                "settings": settings or {"tr": None, "hpf": 100.0, "smooth_mm": 5.0},
                "outputs": outputs or {},
            },
            "model_ref": "task_glm",
            "model": {
                "name": "task_glm",
                "ev_order": ["condition_a", "condition_b", "button_press"],
                "derivative_on": ["condition_a", "condition_b"],
                "nonconvolved": ["button_press"],
                "contrasts": [{"name": "condition_a_gt_baseline", "weights": [1, 0, 0]}],
            },
        },
        "tool": {
            "runtime_metadata": {"output_data_dirname": "fsl_feat"},
            "runtime_profile": {
                "name": "fsl",
                "config": runtime_profile,
            },
        },
    }
    return manifest, plan_path, command_script_path


if __name__ == "__main__":
    unittest.main()
