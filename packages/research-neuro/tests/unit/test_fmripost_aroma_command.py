from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from research_platform.neuro.fmripost_aroma.command import (
    DEFAULT_APPTAINER_IMAGE_ROOT,
    DEFAULT_IMAGE_TAG,
    THREAD_ENVIRONMENT,
    _resolve_templateflow_home,
    build_thread_environment,
    build_batch_runtime_plan,
    resolve_fmripost_aroma_runtime_resources,
    write_command_script,
    write_runtime_plan,
)


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        # A TMPDIR named "runs" must not turn this fixture into a managed run.
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "workspace"
        root.mkdir()
        self.raw = root / "raw"
        self.der = self.raw / "derivatives" / "model"
        self.func = self.der / "sub-A" / "func"
        self.output = root / "outputs"
        self.filters = self.output / "bids-filters"
        self.options = dict(
            raw_bids_root=self.raw, derivative_root=self.der, derivative_name="fmriprep",
            output_root=self.output, work_root=root / "work", plan_path=self.output / "plan.json",
            command_script_path=self.output / "run.sh", templateflow_home=root / "cache",
            batch_rows=[{"subject_id": "sub-A", "note": "ignored"}],
        )

    def add(self, labels, *, derivative=True, raw=True, parent="sub-A/func"):
        base = "sub-A_" + labels
        if derivative:
            self.func.mkdir(parents=True, exist_ok=True)
            (self.func / (base + "_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz")).touch()
        if raw:
            path = self.raw / parent / (base + "_bold.nii")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            return path

    def plan(self, **kwargs):
        return build_batch_runtime_plan(**(self.options | kwargs))

    def test_direct_planning_skips_unused_rendering_and_still_rejects_orphans(self):
        self.add("task-A")
        with (
            patch("research_platform.neuro._runtime_controls._json", side_effect=AssertionError),
            patch("research_platform.neuro._runtime_controls._preview", side_effect=AssertionError),
        ):
            plan = self.plan()
        self.assertTrue(Path(plan["steps"][0]["bids_filter_file"]).exists())
        write_runtime_plan(plan, self.options["plan_path"])
        with self.assertRaisesRegex(ValueError, "fresh"):
            self.plan()

    def test_control_conflict_precedes_filter_publication(self):
        self.add("task-A")
        self.output.mkdir()
        self.options["command_script_path"].write_text("previous")
        with self.assertRaises(ValueError):
            self.plan()
        self.assertFalse(self.filters.exists())

    @patch.dict(os.environ, clear=True)
    def test_control_competing_plan_blocks_managed_pair(self):
        from research_platform.neuro.fmripost_aroma.adapter import FmripostAromaAdapter

        self.add("task-A")
        root = self.raw.parent
        (root / "batch.tsv").write_text("subject_id\tsession_id\nsub-A\t\n")
        manifest = {
            "batch": {"path": "batch.tsv"},
            "dataset": {"root": "raw", "derivative_root": str(self.der), "derivative_name": "fmriprep"},
            "execution": {"mode": "local", "output_dir": "outputs", "work_dir": "work"},
        }
        link = os.link
        plan = self.options["plan_path"]
        script = self.options["command_script_path"]

        def publish(source, target):
            if target == plan:
                plan.write_text("other")
            link(source, target)

        build = FmripostAromaAdapter().build_runtime_plan
        args = dict(manifest=manifest, workspace_root=str(root), plan_path=str(plan), command_script_path=str(script))
        with patch("os.link", side_effect=publish), self.assertRaises(FileExistsError):
            build(**args)
        self.assertEqual(plan.read_text(), "other")
        self.assertFalse(script.exists())
        self.assertFalse(list(self.filters.iterdir()))

        plan.unlink()
        step, = build(**args)["steps"]
        missing = Path(step["bids_filter_file"])
        missing.unlink()
        with self.assertRaisesRegex(ValueError, "fresh"):
            build(**args)
        self.assertFalse(missing.exists())

    def test_minimum_products_follow_each_grouped_run_and_method(self):
        stems = []
        for run in ("01", "02"):
            labels = f"task-A_acq-fast_dir-AP_run-{run}"
            self.add(labels)
            stems.append("sub-A/func/sub-A_" + labels)
        metrics = [stem + "_desc-aroma_metrics.tsv" for stem in stems]
        self.assertCountEqual(self.plan()["steps"][0]["expected_products"], metrics)
        for method in ("nonaggr", "aggr", "orthaggr"):
            plan = self.plan(tool_options={"denoising_method": method})
            bolds = [f"{stem}_space-MNI152NLin6Asym_res-2_desc-{method}Denoised_bold.nii.gz" for stem in stems]
            self.assertCountEqual(plan["units"][0]["steps"][0]["expected_products"], metrics + bolds)

    def test_aroma_products_use_template_order_and_padded_run_labels(self):
        products = []
        for run in ("01", "02"):
            self.add(f"ses-S_dir-AP_task-A_run-{run}_acq-fast", parent="sub-A/ses-S/func")
            stem = f"sub-A/ses-S/func/sub-A_ses-S_task-A_acq-fast_dir-AP_run-{run}"
            products.extend((
                stem + "_desc-aroma_metrics.tsv",
                stem + "_space-MNI152NLin6Asym_res-2_desc-aggrDenoised_bold.nii.gz",
            ))
        options = {"denoising_method": "aggr"}
        step, = self.plan(tool_options=options)["steps"]
        self.assertCountEqual(step["expected_products"], products)
        stale = Path(step["output_dir"]) / products[-1]
        stale.parent.mkdir(parents=True)
        stale.touch()
        with self.assertRaisesRegex(ValueError, "run-02"):
            self.plan(tool_options=options)

    def test_minimum_products_reject_bad_method_and_late_collision_before_filters(self):
        self.add("task-A_run-01")
        self.add("task-A_run-02")
        for method in (False, "aggr nonaggr", ["aggr"], ""):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "denoising_method"):
                self.plan(tool_options={"denoising_method": method})
        target = self.output / "fmripost_aroma/sub-A/func/sub-A_task-A_run-02_desc-aroma_metrics.tsv"
        for control in (target, target.with_name(target.name.upper()), target.parent, target / "child",
                        self.output / "../other", self.raw / "sub-A/func/sub-A_task-A_run-02_bold.nii"):
            with self.subTest(control=control), self.assertRaises(ValueError):
                self.plan(plan_path=control)
        self.assertFalse(self.output.exists())
        target.parent.mkdir(parents=True)
        target.touch()
        with self.assertRaisesRegex(ValueError, "metrics.tsv"):
            self.plan(tool_options={"runtime_grouping": "row"})
        self.assertFalse(self.filters.exists())

    def test_direct_execution_requires_all_subject_steps_in_order(self):
        from research_platform.neuro.fmripost_aroma.command import execute_runtime_plan

        self.add("task-A_run-01")
        self.add("task-A_run-02")
        plan = self.plan(tool_options={"runtime_grouping": "row"})
        self.assertEqual([step.get("unit_id") for step in plan["steps"]], ["sub-A", "sub-A"])
        self.assertEqual(plan["units"][0]["steps"], plan["steps"])
        plan["units"][0]["steps"].reverse()
        with patch("subprocess.run") as run, patch("subprocess.Popen"):
            with self.assertRaises(ValueError):
                execute_runtime_plan(plan, cwd=self.raw.parent)
            run.assert_not_called()

    def test_managed_templateflow_and_threads_stay_inside_container(self):
        from subprocess import CompletedProcess
        from research_platform.neuro.fmripost_aroma.command import execute_runtime_plan

        self.add("task-A")
        for backend in ("docker", "apptainer", "singularity"):
            with self.subTest(backend=backend), patch("subprocess.run") as run, patch("subprocess.Popen"):
                run.side_effect = lambda args, **kw: CompletedProcess(args, 0)
                plan = self.plan(
                    backend=backend, container_image_root="$TEMPLATEFLOW_HOME/images",
                    command_script_path=self.output / f"{backend}.sh",
                )
                preview = write_command_script(plan, plan["command_script"])
                self.assertNotIn("\nenv ", preview.read_text())
                self.assertEqual(execute_runtime_plan(plan, cwd=self.raw.parent), 0)
                self.assertEqual(run.call_count, 1 if backend == "docker" else 2)
                self.assertTrue(all(call.kwargs["env"] is None for call in run.call_args_list))
                step, = plan["steps"]
                self.assertNotIn("env", step)
                self.assertEqual(step["container_env"]["TEMPLATEFLOW_HOME"], "/templateflow")
                self.assertIn("TEMPLATEFLOW_HOME=/templateflow", " ".join(step["command"]))
                if backend != "docker":
                    for call in run.call_args_list:
                        self.assertIn("$TEMPLATEFLOW_HOME/images", call.args[0][-1])

    def test_direct_execution_keeps_steps_and_environments_checked_before_prep(self):
        import subprocess
        from research_platform.neuro.fmripost_aroma.command import execute_runtime_plan

        step = {"command": ["compute"], "env": {"VALUE": ""}}
        prep = {"command": ["prep"], "marker_path": str(self.raw.parent), "env": {"VALUE": " prepared "}}
        plan = {"container_prep": prep, "steps": [step, {"command": ["later"]}]}

        def run(args, **kwargs):
            if args == ["prep"]:
                step["command"].clear()
                step["env"].clear()
            return subprocess.CompletedProcess(args, -9 if args == ["compute"] else 0)

        with patch("subprocess.run", side_effect=run) as process, patch("subprocess.Popen"):
            self.assertEqual(execute_runtime_plan(plan, cwd=self.raw.parent), -9)
        self.assertEqual([call.args[0] for call in process.call_args_list], [["prep"], ["compute"]])
        self.assertEqual([call.kwargs["env"]["VALUE"] for call in process.call_args_list], [" prepared ", ""])

    def test_direct_preparation_cannot_split_a_string_or_run_before_an_invalid_step(self):
        from research_platform.neuro.fmripost_aroma.command import execute_runtime_plan

        good = {"command": ["first"]}
        with patch("subprocess.run") as run, patch("subprocess.Popen"):
            run.return_value.returncode = 0
            for prep, later in (({"command": "prep"}, good), (good, {"command": ["later"], "env": {"K": None}})):
                with self.subTest(prep=prep), self.assertRaises(ValueError):
                    execute_runtime_plan({"container_prep": prep, "steps": [good, later]}, cwd=".")
            run.assert_not_called()

    def test_default_templateflow_path_follows_output_layout(self):
        for output, expected in (
            ("/outputs", "/outputs/templateflow"),
            ("/tmp/case/outputs", "/tmp/case/outputs/templateflow"),
            ("/srv/site/project/results", "/srv/site/project/results/templateflow"),
            ("/study/runs/run-01/outputs", "/study/templateflow"),
            ("/runs/run-01/outputs", "/runs/run-01/outputs/templateflow"),
            ("/study/runs/run-01/results", "/study/runs/run-01/results/templateflow"),
        ):
            with self.subTest(output=output):
                self.assertEqual(_resolve_templateflow_home(Path(output), None), Path(expected))
        with self.assertRaisesRegex(ValueError, "TemplateFlow"):
            _resolve_templateflow_home(Path("/"), None)
        self.assertEqual(_resolve_templateflow_home(Path("/"), "/cache"), Path("/cache"))

    def test_direct_default_templateflow_is_created_under_actual_output(self):
        self.add("task-A")
        controls = self.raw.parent / "controls" / "custom" / "plans"
        plan = self.plan(
            plan_path=controls / "plan.json", command_script_path=controls / "run.sh", templateflow_home=None,
        )
        expected = self.output / "templateflow"
        self.assertEqual(plan["templateflow_home"], str(expected))
        self.assertTrue(expected.is_dir())
        step, = plan["steps"]
        self.assertIn(f"{expected}:/templateflow", step["command"])
        self.assertEqual(step["container_env"]["TEMPLATEFLOW_HOME"], "/templateflow")

    @patch.dict(os.environ, clear=True)
    def test_managed_templateflow_defaults_and_overrides(self):
        from research_platform.neuro.fmripost_aroma.adapter import FmripostAromaAdapter

        raw = self.add("task-A")
        raw.write_bytes(b"raw")
        next(self.func.glob("*.nii.gz")).write_bytes(b"derivative")
        root = self.raw.parent
        (root / "batch.tsv").write_text("subject_id\tsession_id\nsub-A\t\n")
        legacy = {"templateflow_home": str(root / "legacy")}
        for name, output, environment, defaults, expected in (
            ("canonical", "study/runs/run-01/outputs", {}, None, "study/templateflow"),
            ("custom", "results/run-02", {}, None, "results/run-02/templateflow"),
            ("legacy", "results/run-03", {}, legacy, "legacy"),
            ("standard-env", "results/run-04", {"TEMPLATEFLOW_HOME": str(root / "standard")}, legacy, "standard"),
            ("rp-env", "results/run-05", {"RP_TEMPLATEFLOW_HOME": str(root / "rp"),
                                         "TEMPLATEFLOW_HOME": str(root / "standard")}, legacy, "rp"),
        ):
            with self.subTest(name=name), patch.dict(os.environ, environment):
                controls = root / "controls" / name / "plans"
                manifest = {
                    "batch": {"path": "batch.tsv"},
                    "dataset": {"root": "raw", "derivative_root": str(self.der), "derivative_name": "fmriprep"},
                    "execution": {"mode": "local", "output_dir": output, "work_dir": "work"},
                }
                plan = FmripostAromaAdapter().build_runtime_plan(
                    manifest=manifest, workspace_root=str(root), plan_path=str(controls / "plan.json"),
                    command_script_path=str(controls / "run.sh"), managed=True,
                    legacy_defaults=defaults,
                )
                cache = root / expected
                self.assertEqual(plan["templateflow_home"], str(cache))
                self.assertTrue(cache.is_dir())
                step, = plan["steps"]
                self.assertIn(f"{cache}:/templateflow", step["command"])
                self.assertEqual(step["container_env"]["TEMPLATEFLOW_HOME"], "/templateflow")

    def test_declared_mount_modes_survive_container_rendering(self):
        self.add("task-A")
        cache = self.raw.parent / "Template # $trial 'a' \"b\""
        for backend in ("docker", "apptainer", "singularity"):
            with self.subTest(backend=backend):
                command = self.plan(backend=backend, templateflow_home=cache)["steps"][0]["command"]
                argv, flag = (command, "-v") if backend == "docker" else (shlex.split(command[-1]), "--bind")
                self.assertEqual([argv[i + 1] for i, arg in enumerate(argv) if arg == flag], [
                    f"{self.raw}:/data:ro", f"{self.der}:/derivatives/fmriprep:ro",
                    f"{self.output}/fmripost_aroma:/out", f"{self.options['work_root']}:/work",
                    f"{self.filters}:/filters:ro", f"{cache}:/templateflow",
                ])

    def test_bad_mounts_and_image_paths_precede_filters(self):
        self.add("task-A")
        for backend in ("docker", "apptainer", "singularity"):
            options = [{"derivative_name": "a:b"}]
            if backend != "docker":
                options.extend([{"templateflow_home": self.raw.parent / "a,b"},
                                {"container_image_name": "/escaped.sif"}, {"container_image_root": "../other"}])
            for choice in options:
                with self.subTest(backend=backend, choice=choice), self.assertRaises(ValueError):
                    self.plan(backend=backend, **choice)
                self.assertFalse(self.filters.exists())

    def test_writable_mounts_cannot_overlap_input_or_filter_trees(self):
        self.add("task-A")
        alias = self.raw.parent / "link"
        alias.symlink_to(self.der, target_is_directory=True)
        for backend in ("docker", "apptainer", "singularity"):
            for choice in (
                {"templateflow_home": self.raw}, {"templateflow_home": alias},
                {"templateflow_home": self.func}, {"work_root": self.raw.parent},
                {"work_root": self.raw / "sub-A/func"}, {"work_root": self.filters},
                {"templateflow_home": self.filters / "sub"},
            ):
                with self.subTest(backend=backend, choice=choice), self.assertRaisesRegex(ValueError, "mount"):
                    self.plan(backend=backend, **choice)
        self.assertFalse(self.output.exists())

    def test_execution_requires_selected_raw_func(self):
        self.add("task-A_run-01", raw=False)
        for parent in ("code/sub-A/func", "sourcedata/sub-A/func", "models/sub-A/func", ".old/sub-A/func",
                       "stimuli/sub-A/func", "derivatives/model/sub-A/func", "sub-A/anat"):
            self.add("task-A_run-01", parent=parent, derivative=False)
        self.add("task-A_run-01_echo-1", derivative=False)
        with self.assertRaisesRegex(ValueError, "raw"):
            self.plan()
        self.assertFalse(self.output.exists())

    def test_raw_file_cannot_be_another_derivative(self):
        self.add("task-A")
        raw = self.add("task-B")
        raw.unlink()
        raw.hardlink_to(next(self.func.glob("sub-A_task-A_*")))
        with self.assertRaisesRegex(ValueError, "distinct raw"):
            self.plan()

    def test_flat_filter_cannot_include_extra_or_duplicate_acquisitions(self):
        raw = self.add("task-A")
        for label in ("task-A_run-02", "task-A_dir-AP", "task-A_rec-other", "task-A_part-mag"):
            extra = self.add(label, derivative=False)
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.plan()
            extra.unlink()
        raw.with_suffix(".nii.gz").touch()
        with self.assertRaises(ValueError):
            self.plan()
        self.assertFalse(self.filters.exists())

    def test_exact_mixed_presence_and_deduplication(self):
        for label in ("task-A_run-01", "task-A_acq-fast_run-02", "task-A_acq-fast_dir-AP_run-03"):
            self.add(label)
        self.add("task-A_run-04", derivative=False)
        rows = [{"subject_id": "A", "run_id": run} for run in ("01", "02", "03", "03")]
        for grouping in ("compatible", "row"):
            plan = self.plan(batch_rows=rows, tool_options={"runtime_grouping": grouping})
            self.assertEqual(len(plan["steps"]), 3)
            for step in plan["steps"]:
                self.assertEqual(json.loads(Path(step["bids_filter_file"]).read_text()), step["bids_filter"])

    def test_selected_rows_share_one_derivative_and_raw_inventory(self):
        from research_platform.neuro.fmripost_aroma import selection

        for run in ("01", "02", "03"):
            self.add(f"task-query_run-{run}")
        rows = [{"subject_id": "A", "run_id": run} for run in ("03", "01")]
        with patch.object(selection, "inventory", wraps=selection.inventory) as scan:
            plan = self.plan(batch_rows=rows)
        self.assertEqual([call.args[0] for call in scan.call_args_list], [self.der, self.raw])
        self.assertEqual(plan["steps"][0]["bids_filter"], {"task": ["query"], "run": ["01", "03"]})
        self.assertEqual(plan["units"][0]["unit_id"], "A")

    def test_distinct_groups_share_one_checked_mount_list(self):
        from research_platform.neuro.fmripost_aroma import command

        self.add("task-A")
        self.add("task-B")
        for backend in ("docker", "apptainer", "singularity"):
            with (
                self.subTest(backend=backend),
                patch.object(command, "mount_arguments", wraps=command.mount_arguments) as mounts,
            ):
                first, second = self.plan(backend=backend)["steps"]
                mounts.assert_called_once()
                self.assertNotEqual(first["bids_filter_file"], second["bids_filter_file"])
                for step in (first, second):
                    argv = step["command"]
                    if backend != "docker":
                        argv = shlex.split(argv[-1])
                    self.assertIn(str(self.filters) + ":/filters:ro", argv)
                    self.assertIn("/filters/" + Path(step["bids_filter_file"]).name, argv)

    def test_query_in_subject_does_not_enter_filter(self):
        for path in (self.add("task-rest"), next(self.func.glob("*.nii.gz"))):
            dest = Path(str(path).replace("sub-A", "sub-Query"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.rename(dest)
        plan = self.plan(batch_rows=[{"subject_id": "sub-Query"}])
        self.assertEqual(plan["steps"][0]["bids_filter"], {"task": ["rest"]})

    def test_empty_unmatched_unsupported_and_conflicting_requests(self):
        self.add("task-A_run-01")
        rows = self.options["batch_rows"]
        for request in ({"batch_rows": []}, {"batch_rows": rows + [{"subject_id": "B"}]},
                        {"batch_rows": rows + [{"subject_id": "A", "run_id": "01"}]},
                        {"batch_rows": [{"subject_id": "A", "echo": "1"}]},
                        {"selection": {"subject_id": "B"}}, {"selection": {"subject_id": ["A", "B"]}},
                        {"selection": {"task": "A"}}, {"selection": {"run_id": "02"},
                         "batch_rows": [{"subject_id": "A", "run_id": "01"}]}):
            with self.subTest(request=request), self.assertRaises(ValueError):
                self.plan(**request)
        self.assertFalse(self.filters.exists())

    def test_query_enum_in_filter_rejected_before_writes(self):
        self.add("task-A")
        self.add("task-MyQueryANY2025")
        with self.assertRaisesRegex(ValueError, "Query"):
            self.plan()
        self.assertFalse(self.filters.exists())

    def test_derivative_must_be_indexable_as_func(self):
        self.add("task-A")
        source = next(self.func.glob("*.nii.gz"))
        for location in ("", "anat/func", "anat/nested", "code/func", ".hidden/func", "stimuli/func",
                         "sourcedata/func", "models/func"):
            target = self.der / location / source.name
            target.parent.mkdir(exist_ok=True, parents=True)
            source.rename(target)
            with self.subTest(location=location), self.assertRaises(ValueError):
                self.plan()
            target.rename(source)

    def test_nested_derivatives_layout_is_never_a_candidate(self):
        self.add("task-A")
        source = next(self.func.glob("*.nii.gz"))
        nested = self.der / "derivatives/sub-A/func" / source.name
        nested.parent.mkdir(parents=True)
        nested.touch()
        self.assertEqual(len(self.plan()["steps"]), 1)
        source.unlink()
        with self.assertRaisesRegex(ValueError, "No matching derivative"):
            self.plan()

    def test_selected_ambiguous_layout_fails_as_sole_input_or_competitor(self):
        raw = self.add("task-A")
        self.options["selection"] = {"task_id": "A"}
        derivative = next(self.func.glob("*.nii.gz"))
        for root, path in ((self.der, derivative), (self.raw, raw)):
            for folder in ("motion/func", "sub-A/func/.copy", "sub-A/func/vendor.zarr", "code-old/sub-A/func"):
                target = root / folder / path.name
                target.parent.mkdir(parents=True)
                path.rename(target)
                with self.subTest(root=root, folder=folder), self.assertRaises(ValueError):
                    self.plan()
                path.touch()
                with self.subTest(competitor=target), self.assertRaises(ValueError):
                    self.plan()
                target.rename(target.with_name(target.name.replace("task-A", "task-B")))
        self.assertEqual(len(self.plan()["steps"]), 1)

    def test_nested_raw_competitor_still_matches_func(self):
        self.add("task-A")
        self.add("task-A_run-02", derivative=False, parent="sub-A/func/vendor")
        with self.assertRaises(ValueError):
            self.plan()
        self.assertFalse(self.filters.exists())

    def test_incomplete_scans_fail_before_writes(self):
        self.add("task-A")
        scandir = os.scandir
        for root in (self.raw, self.der):
            other = root / "sub-A/ses-other"
            other.mkdir()

            def deny(path):
                if Path(path) == other:
                    raise PermissionError(13, "denied", str(path))
                return scandir(path)

            with self.subTest(root=root), patch("os.scandir", side_effect=deny), self.assertRaises(ValueError):
                self.plan()
            other.rmdir()
            other.symlink_to(self.func, target_is_directory=True)
            with self.subTest(link=other), self.assertRaises(ValueError):
                self.plan()
            other.unlink()
        self.assertFalse(self.filters.exists())
        (self.der / "sub-B").symlink_to(self.func, target_is_directory=True)
        self.assertEqual(len(self.plan()["steps"]), 1)

    def test_input_roots_and_redirected_outputs_are_refused(self):
        self.add("task-A")
        alias = self.output.parent / "alias"
        alias.symlink_to(self.der, target_is_directory=True)
        for path in (self.raw, self.der, alias / "new"):
            for key in ("work_root", "output_root"):
                with self.subTest(path=path, key=key), self.assertRaises(ValueError):
                    self.plan(**{key: path})

    def test_linked_runtime_directories_are_refused(self):
        self.add("task-A")
        work = self.options["work_root"]
        for path in (work, work / "sub-A_task-A", self.output / "fmripost_aroma",
                     self.output / "runtime-plan-markers", self.output / "runtime-plan-markers/fmripost_aroma"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(self.der, target_is_directory=True)
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.plan()
            path.unlink()
        self.assertFalse(self.filters.exists())

    def test_keyboard_interrupt_keeps_previous_filter_and_removes_new_ones(self):
        self.add("task-A")
        self.plan()
        prior = next(self.filters.iterdir())
        self.add("task-B")
        self.add("task-C")
        link = os.link

        def interrupt(source, target):
            if "task-C" in str(target):
                raise KeyboardInterrupt
            link(source, target)

        with patch("os.link", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.plan()
        self.assertEqual(list(self.filters.iterdir()), [prior])

    def test_rollback_keeps_a_concurrent_filter_replacement(self):
        self.add("task-A")
        self.add("task-Z")
        first = self.filters / "sub-A_task-A_bids-filter.json"
        link = os.link

        def interrupt(source, target):
            if target == first:
                return link(source, target)
            replacement = self.filters / "replacement"
            replacement.write_text("concurrent")
            replacement.replace(first)
            raise KeyboardInterrupt

        with patch("os.link", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.plan()
        self.assertEqual(first.read_text(), "concurrent")

    def test_interrupt_immediately_after_link_removes_only_our_filter(self):
        self.add("task-A")
        self.plan()
        prior = next(self.filters.iterdir())
        self.add("task-B")
        link = os.link

        def interrupt(source, target):
            link(source, target)
            raise KeyboardInterrupt

        with patch("os.link", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.plan()
        self.assertEqual(list(self.filters.iterdir()), [prior])

    def test_replacement_during_first_link_survives_later_interrupt(self):
        self.add("task-A")
        self.add("task-B")
        first = self.filters / "sub-A_task-A_bids-filter.json"
        competitor = self.output.parent / "competitor"
        link = os.link

        for kind in ("file", "symlink"):
            def replace(source, target):
                if target != first:
                    raise KeyboardInterrupt
                link(source, target)
                if kind == "file":
                    competitor.write_text("other")
                else:
                    competitor.symlink_to(source)
                competitor.replace(target)

            with self.subTest(kind=kind):
                with patch("os.link", side_effect=replace), self.assertRaises(KeyboardInterrupt):
                    self.plan()
                self.assertEqual(list(self.filters.iterdir()), [first])
                if kind == "file":
                    self.assertEqual(first.read_text(), "other")
                else:
                    self.assertTrue(first.is_symlink())
                first.unlink()

    def test_filter_size_checked_before_read(self):
        self.add("task-A")
        path = Path(self.plan()["steps"][0]["bids_filter_file"])
        path.write_bytes(b"x" * 1024)
        with patch.object(Path, "read_bytes", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "filter"):
            self.plan()

    def test_replaced_filter_cannot_be_reported_as_published(self):
        self.add("task-A")
        link = os.link

        def replace(source, target):
            link(source, target)
            other = self.output / "replacement"
            other.write_text("other")
            other.replace(target)

        with patch("os.link", side_effect=replace), self.assertRaisesRegex(ValueError, "changed"):
            self.plan()
        self.assertEqual([path.read_text() for path in self.filters.iterdir()], ["other"])

    def test_all_filter_destinations_checked_before_publication(self):
        self.add("task-A")
        self.add("task-Z")
        self.filters.mkdir(parents=True)
        last = self.filters / "sub-A_task-Z_bids-filter.json"
        source = self.add("task-B")
        for kind in ("different", "symlink", "hardlink", "directory"):
            if kind == "different":
                last.write_text("original")
            elif kind == "directory":
                last.mkdir()
            elif kind == "symlink":
                last.symlink_to(source)
            else:
                last.hardlink_to(source)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.plan()
            self.assertEqual(list(self.filters.iterdir()), [last])
            self.assertEqual(source.read_bytes(), b"")
            if last.is_dir():
                last.rmdir()
            else:
                last.unlink()

    def test_linked_directories_and_interrupted_publication(self):
        self.add("task-A")
        self.add("task-Z")
        for path in (self.output, self.filters):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(self.der, target_is_directory=True)
            with self.assertRaises(ValueError):
                self.plan()
            path.unlink()
        link = os.link

        def interrupt(source, target):
            if "task-Z" in str(target):
                raise OSError("interrupted")
            link(source, target)

        with patch("os.link", side_effect=interrupt), self.assertRaisesRegex(OSError, "interrupted"):
            self.plan()
        self.assertFalse(list(self.filters.glob("*")))


def _raw_inputs(root: Path) -> Path:
    derivatives = root / "derivatives"
    raw = root / "rawdata"
    for path in derivatives.rglob("*_bold.nii.gz"):
        base = path.name.split("_space-")[0]
        target = raw / path.parent.relative_to(derivatives) / f"{base}_bold.nii.gz"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    return raw


class FmripostAromaCommandTests(unittest.TestCase):
    def test_build_plan_uses_derivative_first_filter_and_excludes_raw_only_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            raw_func = root / "rawdata" / "sub-002" / "ses-01" / "func"
            derivative_func = root / "derivatives" / "sub-002" / "ses-01" / "func"
            raw_func.mkdir(parents=True, exist_ok=True)
            derivative_func.mkdir(parents=True, exist_ok=True)
            (raw_func / "sub-002_ses-01_task-exampletask_run-01_bold.nii.gz").write_text("", encoding="utf-8")
            (raw_func / "sub-002_ses-01_task-rest_run-02_bold.nii.gz").write_text("", encoding="utf-8")
            (derivative_func / "sub-002_ses-01_task-exampletask_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz").write_text("", encoding="utf-8")

            output_root = root / "artifacts" / "runs" / "unit" / "outputs"
            work_root = root / "artifacts" / "runs" / "unit" / "work"
            plan_path = output_root / "fmripost-aroma-plan.json"
            command_script = output_root / "run-fmripost-aroma.sh"
            plan = build_batch_runtime_plan(
                raw_bids_root=root / "rawdata",
                derivative_root=root / "derivatives",
                derivative_name="fmriprep",
                batch_rows=[{"subject_id": "sub-002", "session_id": "ses-01"}],
                output_root=output_root,
                work_root=work_root,
                plan_path=plan_path,
                command_script_path=command_script,
                selection={"task_id": "exampletask"},
                backend="docker",
            )
            write_runtime_plan(plan, plan_path)
            write_command_script(plan, command_script)
            persisted = json.loads(plan_path.read_text(encoding="utf-8"))
            self.assertEqual(len(plan["steps"]), 1)
            self.assertEqual(persisted["image"]["tag"], DEFAULT_IMAGE_TAG)
            self.assertIn("bids_filter_file", plan["steps"][0])
            self.assertTrue(Path(plan["steps"][0]["bids_filter_file"]).exists())
            self.assertEqual(plan["steps"][0]["bids_filter"]["task"], ["exampletask"])
            self.assertNotIn("rest", json.dumps(plan["steps"][0]))
            self.assertIn("--bids-filter-file", plan["steps"][0]["command"])
            docker_command = plan["steps"][0]["command"]
            image_index = docker_command.index(f"nipreps/fmripost-aroma:{DEFAULT_IMAGE_TAG}")
            self.assertEqual(docker_command[image_index + 1 : image_index + 4], ["/data", "/out", "participant"])
            self.assertNotIn("--mem", docker_command)
            self.assertTrue(command_script.exists())
            self.assertEqual(plan["steps"][0]["container_env"]["OMP_NUM_THREADS"], THREAD_ENVIRONMENT["OMP_NUM_THREADS"])

    def test_build_plan_supports_apptainer_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            derivative_func = root / "derivatives" / "sub-003" / "ses-02" / "func"
            derivative_func.mkdir(parents=True, exist_ok=True)
            (derivative_func / "sub-003_ses-02_task-nback_dir-AP_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz").write_text("", encoding="utf-8")
            plan = build_batch_runtime_plan(
                raw_bids_root=_raw_inputs(root),
                derivative_root=root / "derivatives",
                derivative_name="deepprep-bold",
                batch_rows=[{"subject_id": "sub-003", "session_id": "ses-02"}],
                output_root=root / "artifacts" / "runs" / "unit-hpc" / "outputs",
                work_root=root / "artifacts" / "runs" / "unit-hpc" / "work",
                plan_path=root / "artifacts" / "runs" / "unit-hpc" / "outputs" / "plan.json",
                command_script_path=root / "artifacts" / "runs" / "unit-hpc" / "outputs" / "run.sh",
                selection={"task_id": "nback"},
                backend="apptainer",
            )
            self.assertEqual(plan["backend"], "apptainer")
            self.assertIsNotNone(plan["container_prep"])
            prep_command = plan["container_prep"]["command"]
            self.assertEqual(prep_command[:2], ["bash", "-lc"])
            self.assertIn('export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${SLURM_TMPDIR:-$SCRATCH/apptainer-tmp}}"', prep_command[2])
            self.assertIn('apptainer pull "$TMP_IMAGE" "$IMAGE_SOURCE"', prep_command[2])
            self.assertIn("os.link(", prep_command[2])
            self.assertNotIn(".lock.d", prep_command[2])
            command = plan["steps"][0]["command"]
            self.assertEqual(command[:2], ["bash", "-lc"])
            self.assertNotIn("apptainer pull", command[2])
            self.assertIn(DEFAULT_APPTAINER_IMAGE_ROOT, command[2])
            self.assertIn("nipreps-fmripost-aroma-0.0.12.sif", command[2])
            self.assertIn('exec apptainer run --cleanenv', command[2])
            self.assertIn("/data /out participant", command[2])
            self.assertNotIn("success_markers", plan["steps"][0])
            self.assertNotIn("success_markers", plan["units"][0]["steps"][0])

    def test_build_plan_allows_prepulled_apptainer_image_without_pull_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            derivative_func = root / "derivatives" / "sub-003" / "ses-02" / "func"
            derivative_func.mkdir(parents=True, exist_ok=True)
            (derivative_func / "sub-003_ses-02_task-nback_dir-AP_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz").write_text("", encoding="utf-8")
            plan = build_batch_runtime_plan(
                raw_bids_root=_raw_inputs(root),
                derivative_root=root / "derivatives",
                derivative_name="deepprep-bold",
                batch_rows=[{"subject_id": "sub-003", "session_id": "ses-02"}],
                output_root=root / "artifacts" / "runs" / "unit-hpc" / "outputs",
                work_root=root / "artifacts" / "runs" / "unit-hpc" / "work",
                plan_path=root / "artifacts" / "runs" / "unit-hpc" / "outputs" / "plan.json",
                command_script_path=root / "artifacts" / "runs" / "unit-hpc" / "outputs" / "run.sh",
                selection={"task_id": "nback"},
                backend="apptainer",
                container_pull_mode="never",
                container_image_root="/shared/containers/fmripost_aroma",
                container_image_name="fmripost-aroma-0.0.12.sif",
            )

            command = plan["steps"][0]["command"]
            self.assertEqual(command[:2], ["bash", "-lc"])
            self.assertNotIn("apptainer pull", command[2])
            self.assertIsNone(plan["container_prep"])
            self.assertIn('RUNTIME_IMAGE="docker://nipreps/fmripost-aroma:0.0.12"', command[2])
            self.assertIn('exec apptainer run --cleanenv', command[2])

    def test_build_plan_groups_steps_into_subject_units_with_deterministic_markers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            derivative_root = root / "derivatives"
            for filename in (
                "sub-002/ses-01/func/sub-002_ses-01_task-memory_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz",
                "sub-002/ses-01/func/sub-002_ses-01_task-memory_run-02_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz",
                "sub-007/ses-01/func/sub-007_ses-01_task-memory_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz",
            ):
                path = derivative_root / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("", encoding="utf-8")

            plan = build_batch_runtime_plan(
                raw_bids_root=_raw_inputs(root),
                derivative_root=derivative_root,
                derivative_name="deepprep-bold",
                batch_rows=[
                    {"subject_id": "sub-002", "session_id": "ses-01", "task_id": "task-memory", "run_id": "run-01"},
                    {"subject_id": "sub-002", "session_id": "ses-01", "task_id": "task-memory", "run_id": "run-02"},
                    {"subject_id": "sub-007", "session_id": "ses-01"},
                ],
                output_root=root / "artifacts" / "runs" / "unit-fanout" / "outputs",
                work_root=root / "artifacts" / "runs" / "unit-fanout" / "work",
                plan_path=root / "artifacts" / "runs" / "unit-fanout" / "outputs" / "plan.json",
                command_script_path=root / "artifacts" / "runs" / "unit-fanout" / "outputs" / "run.sh",
                backend="apptainer",
            )

        unit_ids = [unit["unit_id"] for unit in plan["units"]]
        self.assertEqual(unit_ids, ["sub-002", "sub-007"])
        self.assertEqual([unit["step_count"] for unit in plan["units"]], [1, 1])
        self.assertEqual(plan["steps"][0]["bids_filter"], {"session": ["01"], "task": ["memory"], "run": ["01", "02"]})
        self.assertTrue(plan["units"][0]["marker_path"].endswith("outputs/runtime-plan-markers/fmripost_aroma/sub-002.txt"))
        self.assertTrue(plan["units"][1]["marker_path"].endswith("outputs/runtime-plan-markers/fmripost_aroma/sub-007.txt"))

    def test_build_plan_merges_safe_same_direction_runs_into_one_step_and_one_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            derivative_root = root / "derivatives"
            output_root = root / "artifacts" / "runs" / "lossless-merge" / "outputs"
            command_script = output_root / "run.sh"
            for filename in (
                "sub-002/ses-01/func/sub-002_ses-01_task-memory_dir-AP_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz",
                "sub-002/ses-01/func/sub-002_ses-01_task-memory_dir-AP_run-02_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz",
            ):
                path = derivative_root / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("", encoding="utf-8")

            plan = build_batch_runtime_plan(
                raw_bids_root=_raw_inputs(root),
                derivative_root=derivative_root,
                derivative_name="deepprep-bold",
                batch_rows=[
                    {"subject_id": "sub-002", "session_id": "ses-01", "task_id": "task-memory", "run_id": "run-01"},
                    {"subject_id": "sub-002", "session_id": "ses-01", "task_id": "task-memory", "run_id": "run-02"},
                ],
                output_root=output_root,
                work_root=root / "artifacts" / "runs" / "lossless-merge" / "work",
                plan_path=output_root / "plan.json",
                command_script_path=command_script,
                backend="apptainer",
            )
            write_command_script(plan, command_script)
            command_lines = [line for line in command_script.read_text(encoding="utf-8").splitlines() if " participant " in line]

        self.assertEqual(len(plan["steps"]), 1)
        self.assertEqual(len(plan["units"]), 1)
        self.assertEqual(plan["tool_options"]["runtime_grouping"], "compatible")
        self.assertEqual(plan["units"][0]["unit_id"], "sub-002")
        self.assertEqual(plan["units"][0]["step_count"], 1)
        self.assertEqual(
            plan["steps"][0]["bids_filter"],
            {"session": ["01"], "task": ["memory"], "run": ["01", "02"], "direction": ["AP"]},
        )
        self.assertEqual(len(command_lines), 1)
        self.assertIn("--task-id", plan["steps"][0]["command"][2])
        self.assertIn("memory", plan["steps"][0]["command"][2])

    def test_build_plan_splits_mixed_directions_to_avoid_overbroad_flat_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            derivative_root = root / "derivatives"
            output_root = root / "artifacts" / "runs" / "lossless-split" / "outputs"
            command_script = output_root / "run.sh"
            for filename in (
                "sub-002/ses-01/func/sub-002_ses-01_task-memory_dir-AP_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz",
                "sub-002/ses-01/func/sub-002_ses-01_task-memory_dir-PA_run-02_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz",
            ):
                path = derivative_root / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("", encoding="utf-8")

            plan = build_batch_runtime_plan(
                raw_bids_root=_raw_inputs(root),
                derivative_root=derivative_root,
                derivative_name="deepprep-bold",
                batch_rows=[
                    {"subject_id": "sub-002", "session_id": "ses-01", "task_id": "task-memory", "run_id": "run-01"},
                    {"subject_id": "sub-002", "session_id": "ses-01", "task_id": "task-memory", "run_id": "run-02"},
                ],
                output_root=output_root,
                work_root=root / "artifacts" / "runs" / "lossless-split" / "work",
                plan_path=output_root / "plan.json",
                command_script_path=command_script,
                backend="apptainer",
            )
            write_command_script(plan, command_script)
            command_lines = [line for line in command_script.read_text(encoding="utf-8").splitlines() if " participant " in line]

        filters = sorted(plan["steps"], key=lambda step: step.get("direction") or "")
        self.assertEqual(len(plan["steps"]), 2)
        self.assertEqual(len(plan["units"]), 1)
        self.assertEqual(plan["units"][0]["unit_id"], "sub-002")
        self.assertEqual(plan["units"][0]["step_count"], 2)
        self.assertEqual(filters[0]["bids_filter"], {"session": ["01"], "task": ["memory"], "run": ["01"], "direction": ["AP"]})
        self.assertEqual(filters[1]["bids_filter"], {"session": ["01"], "task": ["memory"], "run": ["02"], "direction": ["PA"]})
        self.assertFalse(
            any(
                step["bids_filter"].get("direction") == ["AP", "PA"] and step["bids_filter"].get("run") == ["01", "02"]
                for step in plan["steps"]
            )
        )
        self.assertEqual(len(command_lines), 2)

    def test_build_plan_runtime_grouping_row_splits_steps_but_preserves_subject_unit_grouping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            derivative_root = root / "derivatives"
            output_root = root / "artifacts" / "runs" / "row-grouping" / "outputs"
            command_script = output_root / "run.sh"
            for filename in (
                "sub-002/ses-01/func/sub-002_ses-01_task-memory_dir-AP_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz",
                "sub-002/ses-01/func/sub-002_ses-01_task-memory_dir-AP_run-02_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz",
            ):
                path = derivative_root / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("", encoding="utf-8")

            plan = build_batch_runtime_plan(
                raw_bids_root=_raw_inputs(root),
                derivative_root=derivative_root,
                derivative_name="deepprep-bold",
                batch_rows=[
                    {"subject_id": "sub-002", "session_id": "ses-01", "task_id": "task-memory", "run_id": "run-01"},
                    {"subject_id": "sub-002", "session_id": "ses-01", "task_id": "task-memory", "run_id": "run-02"},
                    {"subject_id": "sub-002", "session_id": "ses-01", "task_id": "task-memory", "run_id": "run-01"},
                ],
                output_root=output_root,
                work_root=root / "artifacts" / "runs" / "row-grouping" / "work",
                plan_path=output_root / "plan.json",
                command_script_path=command_script,
                backend="apptainer",
                tool_options={"runtime_grouping": "row"},
            )
            write_command_script(plan, command_script)
            command_lines = [line for line in command_script.read_text(encoding="utf-8").splitlines() if " participant " in line]

        filters = sorted(plan["steps"], key=lambda step: step["bids_filter"]["run"][0])
        self.assertEqual(plan["tool_options"]["runtime_grouping"], "row")
        self.assertEqual(len(plan["steps"]), 2)
        self.assertEqual(len(plan["units"]), 1)
        self.assertEqual(plan["units"][0]["unit_id"], "sub-002")
        self.assertEqual(plan["units"][0]["step_count"], 2)
        self.assertEqual(filters[0]["bids_filter"], {"session": ["01"], "task": ["memory"], "run": ["01"], "direction": ["AP"]})
        self.assertEqual(filters[1]["bids_filter"], {"session": ["01"], "task": ["memory"], "run": ["02"], "direction": ["AP"]})
        self.assertEqual(len(command_lines), 2)

    def test_build_plan_does_not_infer_task_cli_arg_when_task_was_not_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            derivative_root = root / "derivatives"
            path = derivative_root / "sub-005" / "ses-01" / "func" / "sub-005_ses-01_task-rest_dir-AP_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

            plan = build_batch_runtime_plan(
                raw_bids_root=_raw_inputs(root),
                derivative_root=derivative_root,
                derivative_name="deepprep-bold",
                batch_rows=[{"subject_id": "sub-005", "session_id": "ses-01"}],
                output_root=root / "artifacts" / "runs" / "implicit-task" / "outputs",
                work_root=root / "artifacts" / "runs" / "implicit-task" / "work",
                plan_path=root / "artifacts" / "runs" / "implicit-task" / "outputs" / "plan.json",
                command_script_path=root / "artifacts" / "runs" / "implicit-task" / "outputs" / "run.sh",
                backend="apptainer",
            )

        self.assertEqual(plan["steps"][0]["bids_filter"], {"session": ["01"], "task": ["rest"], "run": ["01"], "direction": ["AP"]})
        self.assertNotIn("--task-id", plan["steps"][0]["command"][2])

    def test_build_plan_maps_normalized_resources_to_runtime_flags_and_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            derivative_func = root / "derivatives" / "sub-003" / "ses-02" / "func"
            derivative_func.mkdir(parents=True, exist_ok=True)
            (derivative_func / "sub-003_ses-02_task-nback_dir-AP_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz").write_text("", encoding="utf-8")
            plan = build_batch_runtime_plan(
                raw_bids_root=_raw_inputs(root),
                derivative_root=root / "derivatives",
                derivative_name="deepprep-bold",
                batch_rows=[{"subject_id": "sub-003", "session_id": "ses-02"}],
                output_root=root / "artifacts" / "runs" / "unit-hpc" / "outputs",
                work_root=root / "artifacts" / "runs" / "unit-hpc" / "work",
                plan_path=root / "artifacts" / "runs" / "unit-hpc" / "outputs" / "plan.json",
                command_script_path=root / "artifacts" / "runs" / "unit-hpc" / "outputs" / "run.sh",
                selection={"task_id": "nback"},
                backend="apptainer",
                resources={"cpus": 4, "threads": 2},
            )

            command = plan["steps"][0]["command"]
            shell = command[2]
            self.assertEqual(plan["resources"], {"nprocs": 4, "omp_nthreads": 2})
            self.assertIn("--nprocs 4", shell)
            self.assertIn("--omp-nthreads 2", shell)
            self.assertNotIn("--mem ", shell)
            self.assertEqual(plan["steps"][0]["container_env"]["OMP_NUM_THREADS"], "2")
            self.assertEqual(plan["steps"][0]["container_env"]["MKL_NUM_THREADS"], "2")

    def test_build_plan_maps_memory_budget_when_ram_gb_is_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            derivative_func = root / "derivatives" / "sub-003" / "ses-02" / "func"
            derivative_func.mkdir(parents=True, exist_ok=True)
            (derivative_func / "sub-003_ses-02_task-nback_dir-AP_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz").write_text("", encoding="utf-8")
            plan = build_batch_runtime_plan(
                raw_bids_root=_raw_inputs(root),
                derivative_root=root / "derivatives",
                derivative_name="deepprep-bold",
                batch_rows=[{"subject_id": "sub-003", "session_id": "ses-02"}],
                output_root=root / "artifacts" / "runs" / "unit-hpc" / "outputs",
                work_root=root / "artifacts" / "runs" / "unit-hpc" / "work",
                plan_path=root / "artifacts" / "runs" / "unit-hpc" / "outputs" / "plan.json",
                command_script_path=root / "artifacts" / "runs" / "unit-hpc" / "outputs" / "run.sh",
                selection={"task_id": "nback"},
                backend="apptainer",
                resources={"cpus": 4, "threads": 2, "ram_gb": 16},
            )

            command = plan["steps"][0]["command"]
            shell = command[2]
            self.assertEqual(plan["resources"], {"nprocs": 2, "omp_nthreads": 2, "mem_mb": 16384})
            self.assertIn("--nprocs 2", shell)
            self.assertIn("--mem 16384", shell)

    def test_build_plan_keeps_full_nprocs_when_memory_budget_is_large_enough(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            derivative_func = root / "derivatives" / "sub-003" / "ses-02" / "func"
            derivative_func.mkdir(parents=True, exist_ok=True)
            (derivative_func / "sub-003_ses-02_task-nback_dir-AP_run-01_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz").write_text("", encoding="utf-8")
            plan = build_batch_runtime_plan(
                raw_bids_root=_raw_inputs(root),
                derivative_root=root / "derivatives",
                derivative_name="deepprep-bold",
                batch_rows=[{"subject_id": "sub-003", "session_id": "ses-02"}],
                output_root=root / "artifacts" / "runs" / "unit-hpc" / "outputs",
                work_root=root / "artifacts" / "runs" / "unit-hpc" / "work",
                plan_path=root / "artifacts" / "runs" / "unit-hpc" / "outputs" / "plan.json",
                command_script_path=root / "artifacts" / "runs" / "unit-hpc" / "outputs" / "run.sh",
                selection={"task_id": "nback"},
                backend="apptainer",
                resources={"cpus": 4, "threads": 1, "ram_gb": 32},
            )

            command = plan["steps"][0]["command"]
            shell = command[2]
            self.assertEqual(plan["resources"], {"nprocs": 4, "omp_nthreads": 1, "mem_mb": 32768})
            self.assertIn("--nprocs 4", shell)
            self.assertIn("--mem 32768", shell)

    def test_runtime_resource_helpers_preserve_default_single_thread_behavior(self) -> None:
        self.assertEqual(resolve_fmripost_aroma_runtime_resources(None), {"nprocs": 1, "omp_nthreads": 1})
        self.assertEqual(build_thread_environment(1), THREAD_ENVIRONMENT)

    def test_build_plan_maps_tool_options_to_runtime_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            derivative_func = root / "derivatives" / "sub-004" / "ses-01" / "func"
            derivative_func.mkdir(parents=True, exist_ok=True)
            (
                derivative_func
                / "sub-004_ses-01_task-rest_run-03_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"
            ).write_text("", encoding="utf-8")
            plan = build_batch_runtime_plan(
                raw_bids_root=_raw_inputs(root),
                derivative_root=root / "derivatives",
                derivative_name="deepprep-bold",
                batch_rows=[{"subject_id": "sub-004", "session_id": "ses-01", "task_id": "task-rest", "run_id": "run-03"}],
                output_root=root / "artifacts" / "runs" / "unit-tool-options" / "outputs",
                work_root=root / "artifacts" / "runs" / "unit-tool-options" / "work",
                plan_path=root / "artifacts" / "runs" / "unit-tool-options" / "outputs" / "plan.json",
                command_script_path=root / "artifacts" / "runs" / "unit-tool-options" / "outputs" / "run.sh",
                backend="docker",
                tool_options={
                    "denoising_method": "nonaggr",
                    "melodic_dimensionality": 25,
                    "melodic_seed": 11,
                    "dummy_scans": 0,
                    "low_mem": True,
                },
            )

        command = plan["steps"][0]["command"]
        self.assertIn("--denoising-method", command)
        self.assertIn("nonaggr", command)
        self.assertIn("--melodic-dimensionality", command)
        self.assertIn("25", command)
        self.assertIn("--random-seed", command)
        self.assertIn("11", command)
        self.assertIn("--dummy-scans", command)
        self.assertIn("0", command)
        self.assertIn("--low-mem", command)
