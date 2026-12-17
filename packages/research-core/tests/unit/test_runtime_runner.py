"""Exercise managed runners against CLI-generated runs without external processes."""

from argparse import Namespace
from contextlib import contextmanager
from hashlib import sha256
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

WORKSPACE = Path(__file__).resolve().parents[4]
for package in ("core", "utils", "hpc", "neuro"):
    sys.path.insert(0, str(WORKSPACE / f"packages/research-{package}/src"))

from research_platform.core import cli
from research_platform.core.config import load_yaml, write_yaml
from research_platform.core.tool_adapters import load_registered_bids_tool_adapter, resolve_bids_tool_adapter_ref


class RuntimeRunnerTests(unittest.TestCase):
    def setUp(self):
        self.workspace = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="runner workspace "))).resolve()
        self.enterContext(mock.patch.dict(os.environ, {"RP_TEMPLATEFLOW_HOME": str(self.workspace / "templates")}, clear=True))
        self.enterContext(mock.patch("shutil.which", return_value=None))
        for target in ("cli._load_default_hpc_settings", "cli.apply_hpc_target_defaults", "config.apply_hpc_target_defaults"):
            self.enterContext(mock.patch("research_platform.core." + target, side_effect=AssertionError))
        self.run = self.enterContext(mock.patch("subprocess.run"))
        self.run.side_effect = lambda args, **kw: subprocess.CompletedProcess(args, 0)
        self.enterContext(mock.patch("subprocess.Popen", side_effect=AssertionError))
        self.enterContext(mock.patch("sys.stderr", new_callable=io.StringIO))
        self.project = self.workspace / "project/demo"
        self.pipeline = self.workspace / "pipelines/preprocess-bids"
        (self.pipeline / "config").mkdir(parents=True)
        defaults = self.pipeline / "config/defaults.yaml"
        shutil.copyfile(WORKSPACE / "pipelines/preprocess-bids/config/defaults.yaml", defaults)
        self.defaults = load_yaml(defaults)
        self.raw = self.workspace / "raw"
        self.derivative = self.workspace / "derived"
        self.table = self.project / "manifests/batches/demo.tsv"
        self.table.parent.mkdir(parents=True)
        rows = "subject_id\tsession_id\ttask_id\trun_id\tlabel\n"
        for subject in ("sub-001", "sub-002"):
            for base, suffix in ((self.raw, ""), (self.derivative, "_space-MNI152NLin6Asym_res-2_desc-preproc")):
                folder = base / subject / "func"
                folder.mkdir(parents=True)
                (folder / f"{subject}_task-rest{suffix}_bold.nii.gz").write_bytes(b"image")
            rows += subject + "\t\t\t\t  $" + "{MOCK_ROW}  \n"
        self.table.write_text(rows)
        self.runner = self.script("run_bids_preprocess")
        self.generate()

    def script(self, name):
        category = "analysis" if name == "run_bids_analysis" else "preprocess"
        source = WORKSPACE / f"pipelines/{category}-bids/scripts/{name}.py"
        spec = importlib.util.spec_from_file_location(name, source)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        runner.WORKSPACE_ROOT = self.workspace
        return runner

    def generate(self, name="example", *, dry=False, mode="local", selectors=None, tool="fmripost_aroma"):
        context = {
            "workspace_root": self.workspace, "paths": {"artifacts_root": self.workspace / "results"},
            "pipeline_root": self.pipeline, "pipeline_defaults": self.defaults,
            "project": {"name": "demo"}, "project_root": self.project,
            "dataset": {"primary": "test", "input_derivative": "fmriprep"},
            "dataset_root": self.raw, "input_derivative_root": self.derivative,
            "preprocessing": {"tool": tool, "tool_adapter": resolve_bids_tool_adapter_ref(tool),
                              "pipeline": "preprocess-bids", "local_profile": "local", "slurm_profile": "slurm"},
            "tool_adapter": load_registered_bids_tool_adapter(tool), "compute": {},
            "batch": {"name": "demo", "path": str(self.table), "row_count": 2,
                      "source_sha256": sha256(self.table.read_bytes()).hexdigest(),
                      "rows": [{"subject_id": "sub-001"}, {"subject_id": "sub-002"}]},
        }
        if tool == "deepprep":
            context["dataset"].pop("input_derivative")
            context["input_derivative_root"] = self.raw
            context["preprocessing"].update(
                inputs={"fs_license_file": "placeholder"},
                tool_options={"bold_only": True, "bold_task_type": "rest"},
                output={"unit_dir_template": "{task_id}-{subject_id}"},
            )
        cli._plan_bids_run(Namespace(run_id=name, dry_run=dry), context=context, mode=mode,
                           connection=None, execute=False, quiet=True, selectors=selectors or {})
        self.root = self.workspace / "results/runs" / name
        self.manifest = self.root / "run-manifest.yaml"
        self.saved = load_yaml(self.manifest, resolve_env=False)
        outputs = self.saved["outputs"]
        self.plan = self.workspace / outputs["runtime_plan"]
        self.preview = self.workspace / outputs["command_script"]
        self.complete = self.workspace / outputs["completion_marker"]
        self.markers = self.root / "outputs/runtime-plan-markers" / tool
        self.marker = self.markers / "sub-001.txt"
        self.prep = self.markers / "_container-ready.txt"
        self.unit = ["--unit-id", "sub-001", "--marker", str(self.marker)]

    def invoke(self, *args):
        return self.runner.main(["--run-manifest", str(self.manifest), *args])

    def refuse(self, *args):
        with self.assertRaises(SystemExit) as exc:
            self.invoke(*args)
        self.assertNotEqual(exc.exception.code, 0)
        self.run.assert_not_called()

    def test_exact_plan_repeat_and_selected_unit(self):
        self.assertEqual(self.invoke("--plan-only"), 0)
        saved = self.plan.stat()
        self.runner = self.script("run_fmripost_aroma")
        self.assertEqual(self.invoke("--plan-only", "--plan-path", str(self.plan)), 0)
        self.assertEqual(self.plan.stat().st_ctime_ns, saved.st_ctime_ns)
        self.assertEqual(self.invoke(*self.unit), 0)
        plan = json.loads(self.plan.read_bytes())
        self.assertEqual(self.run.call_args.args[0], plan["units"][0]["steps"][0]["command"])
        self.run.assert_called_once()
        self.assertEqual(self.marker.read_text(), "unit_id=sub-001\nsteps=1\n")

    def test_managed_aroma_rejects_empty_images_before_publication(self):
        for root in (self.raw, self.derivative):
            self.generate(f"empty-{root.name}")
            self.run.reset_mock()
            path = next((root / "sub-001/func").glob("*.nii.gz"))
            path.write_bytes(b"")
            with self.subTest(root=root):
                self.refuse(*self.unit)
                self.assertFalse(self.plan.exists())
            path.write_bytes(b"image")

    def test_managed_aroma_stops_before_launching_a_changed_later_step(self):
        for root in (self.raw, self.derivative):
            path = next((root / "sub-001/func").glob("*.nii.gz"))
            for run in ("01", "02"):
                path.with_name(path.name.replace("rest", f"rest_run-{run}")).write_bytes(b"image")
            path.unlink()
        for mode in ("unit", "full"):
            for change in ("image", "filter", "unchanged"):
                with self.subTest(mode=mode, change=change):
                    self.generate(f"{mode}-{change}")
                    self.saved["tool"]["options"] = {"runtime_grouping": "row"}
                    write_yaml(self.manifest, self.saved)
                    self.invoke("--plan-only")
                    units = json.loads(self.plan.read_bytes())["units"]
                    first, second = units[0]["steps"]
                    selected = second["matched_runs"][0]["source_file"] if change == "image" else second["bids_filter_file"]

                    def mutate(args, **kwargs):
                        if change != "unchanged":
                            Path(selected).write_text(f"changed-{mode}")
                        return subprocess.CompletedProcess(args, 0)

                    self.run.reset_mock()
                    self.run.side_effect = mutate
                    args = self.unit if mode == "unit" else ["--marker", str(self.complete)]
                    if change == "unchanged":
                        self.assertEqual(self.invoke(*args), 0)
                        self.assertEqual(self.run.call_count, 2 if mode == "unit" else 3)
                        continue
                    with self.assertRaises(SystemExit):
                        self.invoke(*args)
                    self.assertEqual([call.args[0] for call in self.run.call_args_list], [first["command"]])
                    self.assertFalse(self.marker.exists())
                    self.assertFalse(self.complete.exists())

    def test_managed_aroma_rechecks_the_selected_membership_on_both_sides(self):
        self.invoke("--plan-only")
        for root in (self.raw, self.derivative):
            selected = next((root / "sub-001/func").glob("*.nii.gz"))
            unrelated = selected.with_name(selected.name.replace("rest", "other"))
            unrelated.touch()
            self.assertEqual(self.invoke("--plan-only"), 0)
            extra = selected.with_name(selected.name.replace("rest", "rest_acq-new"))
            extra.touch()
            with self.subTest(root=root):
                self.refuse(*self.unit)
            extra.unlink()
            self.assertFalse(self.marker.exists())

    def test_managed_aroma_selected_unit_and_aggregate_check_different_scopes(self):
        self.invoke("--plan-only")
        selected = next((self.raw / "sub-002/func").glob("*.nii.gz"))
        (self.workspace / "alias").hardlink_to(selected)
        with mock.patch("os.scandir", wraps=os.scandir) as scan:
            self.assertEqual(self.invoke(*self.unit), 0)
        visited = {Path(call.args[0]) for call in scan.call_args_list if not isinstance(call.args[0], int)}
        for root in (self.raw, self.derivative):
            self.assertIn(root / "sub-001/func", visited)
            self.assertNotIn(root / "sub-002", visited)
        self.run.reset_mock()
        self.refuse("--aggregate-only", "--marker", str(self.complete))
        self.assertFalse(self.complete.exists())

    def test_managed_aroma_binds_inputs_before_publication_and_after_invocation(self):
        raw = next((self.raw / "sub-001/func").glob("*.nii.gz"))
        link = os.link

        def change(source, target):
            link(source, target)
            if target == self.plan:
                raw.write_bytes(b"replaced")

        with mock.patch("os.link", side_effect=change):
            self.refuse(*self.unit)
        self.assertFalse((self.root / "runtime-review.json").exists())
        self.generate("later")
        self.runner = self.script("run_fmripost_aroma")
        derivative = next((self.derivative / "sub-001/func").glob("*.nii.gz"))

        def update(args, **kwargs):
            derivative.unlink()
            return subprocess.CompletedProcess(args, 0)

        self.run.side_effect = update
        with self.assertRaises(SystemExit):
            self.invoke(*self.unit)
        self.run.assert_called_once()
        self.assertFalse(self.marker.exists())

    def test_managed_aroma_rechecks_same_size_replacements_before_reuse(self):
        for i, root in enumerate((self.raw, self.derivative)):
            self.generate(f"changed-{i}")
            selected = next((root / "sub-001/func").glob("*.nii.gz"))
            selected.write_bytes(b"before")
            self.invoke("--plan-only")
            before = selected.stat()
            selected.write_bytes(b"edited")
            os.utime(selected, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.refuse("--plan-only")
            self.refuse(*self.unit)

    def test_managed_deepprep_accepts_only_staged_recon_and_binds_its_required_files(self):
        self.generate("functional", tool="deepprep")
        outputs = self.root / "outputs"
        data = outputs / "deepprep_units"
        for subject in ("sub-001", "sub-002"):
            unit = data / f"rest-{subject}"
            recon = unit / "Recon" / subject
            for folder, files in {
                "mri": "T1.mgz brainmask.mgz norm.mgz aseg.presurf.mgz aseg.mgz aparc+aseg.mgz extra.mgz",
                "surf": "lh.pial lh.white rh.pial rh.white",
                "label": "lh.cortex.label rh.cortex.label lh.aparc.annot rh.aparc.annot",
            }.items():
                (recon / folder).mkdir(parents=True)
                for file in files.split():
                    (recon / folder / file).write_bytes(b"example")
        for extra in (outputs / "marker", data / "another", unit / "WorkDir", unit / "BOLD", unit / "Recon/sub-001"):
            extra.mkdir()
            with self.subTest(extra=extra):
                self.refuse("--plan-only")
                self.assertFalse(self.plan.exists())
            extra.rmdir()
        self.assertEqual(self.invoke("--plan-only"), 0)
        (recon / "mri/extra.mgz").touch()
        self.assertEqual(self.invoke("--plan-only"), 0)
        (recon / "surf/rh.white").write_bytes(b"changed")
        self.refuse("--unit-id", unit.name, "--marker", str(self.markers / f"{unit.name}.txt"))

    def test_unknown_first_unit_allows_corrected_id_without_rebuilding(self):
        other = self.markers / "SUB-001.txt"
        with self.assertRaisesRegex(SystemExit, "unit") as error:
            self.invoke("--unit-id", "SUB-001", "--marker", str(other))
        self.run.assert_not_called()
        self.assertFalse(other.exists())
        self.assertNotIn("fresh run", str(error.exception))
        before = self.plan.stat()
        self.assertEqual(self.invoke("--plan-only"), 0)
        self.assertEqual(self.invoke(*self.unit), 0)
        self.assertEqual(self.plan.stat().st_ctime_ns, before.st_ctime_ns)
        self.run.assert_called_once()

    def test_linked_manifest_diagnostic_names_the_control(self):
        (self.root / "second-link").hardlink_to(self.manifest)
        with self.assertRaisesRegex(SystemExit, "run-manifest.yaml") as error:
            self.invoke("--plan-only")
        self.assertNotIn("BIDS batch", str(error.exception))
        self.run.assert_not_called()

    def test_aroma_filtered_table_requires_every_selected_subject_and_no_others(self):
        for index, script in enumerate(("run_bids_preprocess", "run_fmripost_aroma")):
            self.runner = self.script(script)
            for case, (selected, changed) in enumerate((
                ("001", "002"), ("001", ["001", "002"]), (["001", "002"], "001"),
            )):
                with self.subTest(script=script, selected=selected, changed=changed):
                    self.run.reset_mock()
                    self.generate(f"selection-{index}-{case}", selectors={"subject_id": selected})
                    self.saved["batch"]["filters"] = cli._normalized_bids_filter_manifest({"subject_id": changed})
                    self.saved["selection"] = {"subject_id": changed} if isinstance(changed, str) else {}
                    write_yaml(self.manifest, self.saved)
                    self.refuse(*self.unit)
                    self.assertFalse(self.plan.exists())

    def test_filtered_manifest_representation_matches_cli(self):
        selectors = {"subject_id": "001"}
        for i, (field, value) in enumerate((
            ("filters", {"subject_id": "sub-001"}), ("filters", {"subject_id": ["001"]}),
            ("filters", {"subject_id": ["sub-001", "sub-001"]}), ("filters", {"other": ["sub-001"]}),
            ("source_row_count", 0), ("source_row_count", True), ("source_row_count", None),
            ("selection", {}), ("selection", {"subject_id": "sub-001"}), ("selection", {"other": "001"}),
        )):
            with self.subTest(field=field, value=value):
                self.generate(f"malformed-{i}", selectors=selectors)
                target = self.saved if field == "selection" else self.saved["batch"]
                target[field] = value
                write_yaml(self.manifest, self.saved)
                self.refuse("--plan-only")
        self.generate("single", selectors=selectors)
        self.assertEqual(self.invoke("--plan-only"), 0)
        self.generate("multiple", selectors={"subject_id": ["001", "002"]})
        self.table.unlink()
        self.assertEqual(self.invoke("--plan-only"), 0)
        self.assertEqual(self.invoke(*self.unit), 0)
        self.run.assert_called_once()

    def test_filtered_analysis_requires_the_prefixed_selection(self):
        self.generate("analysis", selectors={"subject_id": ["001", "002"]})
        self.runner = self.script("run_bids_analysis")
        with self.select_mock_planner("feat") as build:
            self.refuse("--plan-only")
            build.assert_not_called()
            self.saved["selection"] = {"subject_id": ["sub-001", "sub-002"]}
            write_yaml(self.manifest, self.saved)
            self.assertEqual(self.invoke("--plan-only"), 0)
            build.assert_called_once()

    def test_dry_plans_never_dispatch_or_mark(self):
        for mode in ("plan", "local"):
            self.generate(mode, dry=True, mode=mode)
            self.assertEqual(self.invoke("--plan-only"), 0)
            for args in (self.unit, ["--marker", str(self.complete)], ["--aggregate-only", "--marker", str(self.complete)],
                         ["--prepare-container-only", "--marker", str(self.prep)]):
                with self.subTest(mode=mode, args=args):
                    self.refuse(*args)
            self.assertFalse(self.complete.exists())
            self.assertFalse(self.marker.exists())
            self.assertFalse(self.prep.exists())

    def test_reject_conflicting_actions_and_redirects_before_building(self):
        for args in (["--plan-on"], ["--plan-only", "--aggregate-only"], ["--plan-only", "--marker", str(self.complete)],
                     ["--plan-only", "--plan-only"], [*self.unit, "--prepare-container-only"],
                     [*self.unit, "--unit-id", "sub-001"], ["--plan-only", "--plan-path", str(self.root / "other")],
                     ["--marker", str(self.root / "other")], ["--plan-only", "--run-manifest", str(self.manifest)]):
            with self.subTest(args=args):
                self.refuse(*args)
                self.assertFalse(self.plan.exists())

    def test_reject_touched_controls_with_changed_bytes(self):
        self.invoke("--plan-only")
        step = json.loads(self.plan.read_bytes())["steps"][0]
        for path in (self.plan, self.preview, self.manifest, self.table, Path(step["bids_filter_file"])):
            original = path.read_bytes()
            path.touch()
            self.assertEqual(self.invoke("--plan-only"), 0)
            for new in (original + b"\n", None):
                with self.subTest(path=path, deleted=new is None):
                    if new is None:
                        path.unlink()
                    else:
                        path.write_bytes(new)
                    self.refuse(*self.unit)
                path.write_bytes(original)
                if path == self.preview:
                    path.chmod(0o700)
        self.plan.unlink()
        self.preview.unlink()
        self.refuse("--plan-only")
        self.assertFalse(self.plan.exists())

    def test_engine_arguments_and_tool_registration(self):
        command = self.saved["execution"]["command"]
        for key in ("batch_manifest", "run_manifest", "dataset_root", "input_derivative_root", "tool", "run_output_root"):
            index = next(i for i, text in enumerate(command) if text.startswith(key + "="))
            for replacement in ([], [command[index]] * 2, [key + "=other"]):
                with self.subTest(key=key, replacement=replacement):
                    self.saved["execution"]["command"] = command[:index] + replacement + command[index + 1:]
                    write_yaml(self.manifest, self.saved)
                    self.refuse("--plan-only")
        self.saved["execution"]["command"] = command
        self.saved["tool"]["adapter"] = "unknown:adapter"
        write_yaml(self.manifest, self.saved)
        with mock.patch("research_platform.core.tool_adapters.import_module", side_effect=AssertionError):
            self.refuse("--plan-only")
        self.assertFalse(self.plan.exists())

    def test_in_place_change_during_first_publication(self):
        link = os.link

        def change(source, target):
            link(source, target)
            if target == self.plan:
                self.preview.write_bytes(b"unrelated\n")

        with mock.patch("os.link", side_effect=change):
            self.refuse(*self.unit)
        self.assertFalse(self.marker.exists())

    def test_legacy_aroma_pipeline_defaults_and_environment_precedence(self):
        self.runner = self.script("run_fmripost_aroma")
        self.defaults["tool"]["image_tag"] = "custom"
        write_yaml(self.pipeline / "config/defaults.yaml", self.defaults)
        self.assertEqual(self.invoke("--plan-only"), 0)
        self.assertEqual(json.loads(self.plan.read_bytes())["image"]["tag"], "custom")
        self.generate("overridden")
        with mock.patch.dict(os.environ, {"RP_FMRIPOST_AROMA_IMAGE_TAG": "override"}):
            self.assertEqual(self.invoke("--plan-only"), 0)
        self.assertEqual(json.loads(self.plan.read_bytes())["image"]["tag"], "override")
        self.generate("bad-default")
        self.defaults["tool"]["image_tag"] = []
        write_yaml(self.pipeline / "config/defaults.yaml", self.defaults)
        self.refuse("--plan-only")

    def test_late_report_failure_leaves_no_success_marker(self):
        self.runner = self.script("run_fmripost_aroma")
        log = "fMRIPost-AROMA finished successfully!\nReport generation failed\n"
        self.run.side_effect = lambda args, **kw: subprocess.CompletedProcess(args, 17, stderr=log)
        self.assertEqual(self.invoke(*self.unit), 17)
        self.assertFalse(self.marker.exists())
        self.run.assert_called_once()

    def test_standalone_aroma_batch_evidence_and_literal_metadata(self):
        from research_platform.neuro.fmripost_aroma import adapter

        self.runner = self.script("run_fmripost_aroma")
        batch = self.saved["batch"]
        for changes in ({"row_count": 3}, {"source_sha256": "x" * 64}):
            write_yaml(self.manifest, self.saved | {"batch": batch | changes})
            with self.subTest(changes=changes):
                self.refuse("--plan-only")
        write_yaml(self.manifest, self.saved)
        with mock.patch.dict(os.environ, {"MOCK_ROW": "changed"}), mock.patch.object(
            adapter, "build_batch_runtime_plan", wraps=adapter.build_batch_runtime_plan,
        ) as build:
            self.assertEqual(self.invoke("--plan-only"), 0)
        build.assert_called_once()
        self.assertEqual(build.call_args.kwargs["batch_rows"][0]["label"], "  $" + "{MOCK_ROW}  ")
        self.run.assert_not_called()

    def test_controls_changed_by_process_block_marker(self):
        def mutate(args, **kw):
            self.preview.write_bytes(b"unrelated")
            return subprocess.CompletedProcess(args, 0)

        self.run.side_effect = mutate
        with self.assertRaisesRegex(SystemExit, "preview"):
            self.invoke(*self.unit)
        self.run.assert_called_once()
        self.assertFalse(self.marker.exists())

    def test_aliases_and_marker_redirection(self):
        self.invoke("--plan-only")
        alias = self.root / "alias"
        alias.symlink_to(self.plan)
        self.refuse("--plan-only", "--plan-path", str(alias))
        self.refuse("--plan-only", "--plan-path", str(self.root / "work/../outputs" / self.plan.name))
        self.refuse("--unit-id", "SUB-001", "--marker", str(self.markers / "SUB-001.txt"))
        self.refuse("--unit-id", "sub-001", "--marker", str(self.complete))
        self.marker.symlink_to(self.manifest)
        self.refuse(*self.unit)
        self.preview.chmod(0o600)
        self.refuse("--plan-only")
        self.preview.chmod(0o700)
        (self.root / "second-link").hardlink_to(self.preview)
        self.refuse("--plan-only")

    def test_blank_aroma_image_selections_do_not_build(self):
        for key in ("IMAGE_REPOSITORY", "IMAGE_TAG"):
            for value in ("", " padded"):
                with self.subTest(key=key, value=value), mock.patch.dict(os.environ, {"RP_FMRIPOST_AROMA_" + key: value}):
                    self.refuse("--plan-only")
                    self.assertFalse(self.plan.exists())

    @contextmanager
    def select_mock_planner(self, tool):
        """Use registered metadata and real publication with synthetic steps and no science inputs."""
        from research_platform.core import bids_run, tool_adapters
        from research_platform.neuro._runtime_controls import pending_controls, publish_files

        analysis = tool == "feat"
        action = "analysis" if analysis else "preprocess"
        source = f"pipelines/{action}-bids"
        if analysis:
            (self.workspace / source / "config").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(WORKSPACE / source / "config/defaults.yaml", self.workspace / source / "config/defaults.yaml")
            adapter = tool_adapters.load_registered_bids_analysis_tool_adapter(tool)
            ref = tool_adapters.resolve_bids_analysis_tool_adapter_ref(tool)
            self.saved["analysis"] = {"tool": tool}
        else:
            adapter = load_registered_bids_tool_adapter(tool)
            ref = resolve_bids_tool_adapter_ref(tool)
        if tool == "deepprep":
            self.saved["dataset"].update(derivative_root="raw", local_derivative_root="raw")
            self.saved["tool"]["scope"] = adapter.validate_batch_scope(rows=None, selectors={}, tool={})
        metadata = adapter.runtime_metadata(
            pipeline_defaults=load_yaml(self.workspace / source / "config/defaults.yaml"),
            output_dir=str(self.root / "outputs"),
        )
        self.saved["workflow"]["action"] = action
        self.saved["pipeline"].update(name=f"{action}-bids", root=source)
        self.saved["tool"].update(name=tool, adapter=ref, runtime_metadata=metadata)
        for field in ("runtime_plan", "command_script", "completion_marker"):
            self.saved["outputs"][field] = str(self.root / "outputs" / metadata[field + "_filename"])
        self.plan = Path(self.saved["outputs"]["runtime_plan"])
        self.complete = Path(self.saved["outputs"]["completion_marker"])
        execution = self.saved["execution"]
        execution["command"] = bids_run.workflow_command(
            pipeline=source, profile="local", metadata=metadata, work=execution["work_dir"],
            output=execution["output_dir"], manifest=str(self.manifest.relative_to(self.workspace)),
            batch=self.saved["batch"]["path"], dataset="raw", derivative=self.saved["dataset"]["derivative_root"],
            tool=tool, resources=self.saved["resources"], dry=False,
        )
        write_yaml(self.manifest, self.saved)
        self.markers = self.root / "outputs/runtime-plan-markers" / tool
        self.prep = self.markers / "_container-ready.txt"
        self.marker = self.markers / "sub-002.txt"
        self.unit = ["--unit-id", "sub-002", "--marker", str(self.marker)]

        def build(*, plan_path, command_script_path, **kwargs):
            steps = [{"unit_id": "sub-001", "command": ["first"]}, {"unit_id": "sub-002", "command": ["second"]}]
            units = [{"unit_id": s["unit_id"], "step_count": 1, "steps": [s],
                      "marker_path": str(self.markers / (s["unit_id"] + ".txt"))} for s in steps]
            plan = {
                "tool": tool, "plan_path": plan_path, "command_script": command_script_path,
                "output_root": str(self.root / "outputs"), "steps": steps, "units": units,
                "container_prep": {"command": ["prep"], "marker_path": str(self.prep), "env": {"CHECK": " kept "}},
            }
            publish_files(pending_controls(plan))
            return plan

        with mock.patch.object(type(adapter), "verify_runtime_inputs"), mock.patch.object(
            type(adapter), "build_runtime_plan", side_effect=build,
        ) as planner:
            yield planner

    def test_preparation_whole_plan_and_unit_dispatch_across_scripts(self):
        for script, tool in (("run_bids_analysis", "feat"), ("run_bids_preprocess", "deepprep"),
                             ("run_fmripost_aroma", "fmripost_aroma")):
            self.runner = self.script(script)
            for mode in ("full", "unit", "prepare", "aggregate", "invalid"):
                self.generate(f"{tool}-{mode}")
                self.run.reset_mock()
                with self.subTest(script=script, mode=mode), self.select_mock_planner(tool):
                    if mode == "invalid":
                        self.run.side_effect = [subprocess.CompletedProcess(["wrong"], 0)]
                        self.assertNotEqual(self.invoke(*self.unit), 0)
                        self.run.side_effect = lambda args, **kw: subprocess.CompletedProcess(args, 0)
                        self.run.assert_called_once()
                        self.assertFalse(self.prep.exists())
                        self.assertFalse(self.marker.exists())
                        continue
                    args, commands = {
                        "full": (["--marker", str(self.complete)], ["prep", "first", "second"]),
                        "unit": (self.unit, ["prep", "second"]),
                        "prepare": (["--prepare-container-only", "--marker", str(self.prep)], ["prep"]),
                        "aggregate": (["--aggregate-only", "--marker", str(self.complete)], []),
                    }[mode]
                    self.assertEqual(self.invoke(*args), 0)
                    self.assertEqual([c.args[0][0] for c in self.run.call_args_list], commands)
                    if commands:
                        self.assertEqual(self.run.call_args_list[0].kwargs["env"]["CHECK"], " kept ")
                        self.assertEqual(self.prep.read_text(), "steps=1\n")
                    if mode == "unit":
                        self.assertEqual(self.marker.read_text(), "unit_id=sub-002\nsteps=1\n")
                    elif mode != "prepare":
                        self.assertEqual(self.complete.read_text(), "steps=2\nunits=2\n")

    def test_standalone_aroma_refuses_other_tools(self):
        self.runner = self.script("run_fmripost_aroma")
        with self.select_mock_planner("deepprep") as build:
            self.refuse("--plan-only")
            build.assert_not_called()

    def test_generated_deepprep_manifest_requires_the_selected_scope(self):
        with self.select_mock_planner("deepprep") as build:
            del self.saved["tool"]["scope"]
            write_yaml(self.manifest, self.saved)
            self.refuse("--plan-only")
            build.assert_not_called()

    def test_remote_plan_requires_execution_workspace_and_reviewed_submission(self):
        from research_platform.core.run_lifecycle import build_plan_identity

        remote = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="remote scratch "))).resolve()
        previous = self.root
        self.root = remote / "runs" / previous.name
        shutil.copytree(previous, self.root)
        self.manifest = self.root / self.manifest.name
        self.plan = self.root / "outputs" / self.plan.name
        (self.root / "status.yaml").unlink()
        saved = json.loads(json.dumps(self.saved).replace(str(previous), str(self.root)).replace(
            str(previous.relative_to(self.workspace)), str(self.root),
        ))
        saved["execution"]["mode"] = "slurm"
        saved["tool"]["runtime_metadata"]["output_dir"] = str(previous / "outputs")
        saved["hpc"] = {"remote_workspace_root": str(self.workspace), "remote_artifacts_root": str(remote),
                        "remote_run_root": str(self.root)}
        saved["provision"] = {"remote_workspace_root": str(self.workspace)}
        saved["slurm"] = {"script_path": str(previous / "submit.sbatch")}
        script = self.root / "submit.sbatch"
        args = ["--plan-only", "--plan-path", str(self.plan)]
        command = saved["execution"]["command"]
        rule = saved["tool"]["runtime_metadata"]["execution_rule_name"]
        saved["slurm"]["jobspec"] = {"time": "90:00"}
        for value, limit in ((None, "90:00"), ("90h", "90:00"), ("1h30m", "90:00"), ("90m", "0"), ("90m", "90:00")):
            script.write_text(f"#!/bin/sh\n#SBATCH --time={limit}\nsynthetic\n")
            override = [f"{rule}:runtime={value}"] if value else []
            saved["execution"]["command"] = [*command[:-2], *override, *command[-2:]]
            saved["plan_identity"] = build_plan_identity(saved, None, script.read_bytes())
            write_yaml(self.manifest, saved)
            if value != "90m" or limit != "90:00":
                with self.subTest(value=value, limit=limit):
                    self.refuse(*args)
                    self.assertFalse(self.plan.exists())
        self.refuse("--plan-only")
        with mock.patch.object(self.runner, "WORKSPACE_ROOT", self.workspace / "other"):
            self.refuse(*args)
        self.assertFalse(self.plan.exists())
        self.assertEqual(self.invoke(*args), 0)
        self.assertEqual(self.invoke(*args), 0)
        script.write_bytes(b"changed\n")
        self.refuse(*args)

    def test_linked_marker_directory_stops_full_execution_before_preparation(self):
        with self.select_mock_planner("fmripost_aroma"):
            self.assertEqual(self.invoke("--plan-only"), 0)
            self.markers.parent.mkdir()
            self.markers.symlink_to(self.workspace, target_is_directory=True)
            self.refuse("--marker", str(self.complete))

    def test_runtime_rejects_compound_and_unbounded_walltime(self):
        args = self.saved["execution"]["command"]
        rule = self.saved["tool"]["runtime_metadata"]["execution_rule_name"]
        for value in ("1h5m", "90s", "0m", "35791396m"):
            with self.subTest(value=value):
                self.saved["execution"]["command"] = [*args[:-2], f"{rule}:runtime={value}", *args[-2:]]
                write_yaml(self.manifest, self.saved)
                self.refuse("--plan-only")
                self.assertFalse(self.plan.exists())
        self.saved["execution"]["command"] = [*args[:-2], f"{rule}:runtime=65m", *args[-2:]]
        write_yaml(self.manifest, self.saved)
        self.assertEqual(self.invoke("--plan-only"), 0)

    def test_dry_flag_and_command_must_agree_before_planning(self):
        for bad in ("false", 0, 1, None, True):
            with self.subTest(dry_run=bad):
                self.saved["execution"]["dry_run"] = bad
                write_yaml(self.manifest, self.saved)
                self.refuse("--plan-only")
        self.assertFalse(self.plan.exists())

    def test_existing_controls_cannot_be_adopted_without_review(self):
        self.invoke("--plan-only")
        (self.root / "runtime-review.json").unlink()
        self.refuse(*self.unit)
        self.assertFalse(self.marker.exists())
