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
        self.run.side_effect = self.succeed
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

    def generate(self, name="example", *, dry=False, mode="local", selectors=None, tool="fmripost_aroma", execute=False):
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
        code = cli._plan_bids_run(Namespace(run_id=name, dry_run=dry), context=context, mode=mode,
                                  connection=None, execute=execute, quiet=True, selectors=selectors or {})
        if not execute:
            self.select(name, tool)
        return code

    def select(self, name, tool="fmripost_aroma"):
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

    @staticmethod
    def products(step):
        return [Path(step["output_dir"]) / name for name in step["expected_products"]]

    def succeed(self, args, **kwargs):
        plan = json.loads(self.plan.read_bytes())
        prep = plan.get("container_prep") or {}
        if args == prep.get("command"):
            if "runtime_image" in prep and "$" not in prep["runtime_image"]:
                image = Path(prep["runtime_image"])
                self.assertTrue(image.is_relative_to(self.workspace))
                image.parent.mkdir(exist_ok=True, parents=True)
                if not image.exists():
                    image.write_bytes(b"cache")
        else:
            step = next(s for s in plan["steps"] if s["command"] == args)
            for path in self.products(step):
                self.assertTrue(path.is_relative_to(self.workspace))
                path.parent.mkdir(exist_ok=True, parents=True)
                with path.open("xb") as file:
                    file.write(b"synthetic")
        return subprocess.CompletedProcess(args, 0)

    def refuse(self, *args):
        with self.assertRaises(SystemExit) as exc:
            self.invoke(*args)
        self.assertNotEqual(exc.exception.code, 0)
        self.run.assert_not_called()

    def test_local_engine_requires_verified_completion_and_exact_exit(self):
        cases = ("ok", "missing", "lost-review", "product", "status", "manifest", "wrong-command",
                 "mutated", "false", "overflow", "unavailable", "error", "timeout", "interrupt", "signal", "failed")
        for case in cases:
            self.root = self.workspace / "results/runs" / case

            def engine(argv, **kwargs):
                self.select(case)
                self.assertEqual(argv, self.saved["execution"]["command"])
                if case == "error":
                    raise OSError("engine error")
                if case == "timeout":
                    raise subprocess.TimeoutExpired(argv, 10)
                if case == "interrupt":
                    raise KeyboardInterrupt
                if case not in ("missing", "signal", "failed"):
                    with mock.patch("subprocess.run", side_effect=self.succeed):
                        self.assertEqual(self.invoke("--marker", str(self.complete)), 0)
                    if case == "product":
                        self.products(json.loads(self.plan.read_bytes())["steps"][0])[0].unlink()
                    elif case == "lost-review":
                        (self.root / "runtime-review.json").unlink()
                    elif case == "status":
                        (self.root / "status.yaml").write_text("job_id: '803'\n")
                    elif case == "manifest":
                        self.manifest.write_bytes(b"changed")
                    elif case == "wrong-command":
                        argv = ["other"]
                    elif case == "mutated":
                        argv.append("other")
                code = {"false": False, "overflow": 256, "signal": -9, "failed": 7}.get(case, 0)
                return subprocess.CompletedProcess(argv, code)

            with self.subTest(case=case), mock.patch("shutil.which", return_value=None if case == "unavailable" else "engine"):
                self.run.side_effect = engine
                self.run.reset_mock()
                try:
                    code = self.generate(case, execute=True)
                except KeyboardInterrupt:
                    self.fail("uncaught engine interrupt")
                self.assertEqual(self.run.call_count, int(case != "unavailable"))
                self.assertEqual(code, {"ok": 0, "interrupt": 130, "signal": -9, "failed": 7}.get(case, 1))
                status = load_yaml(self.root / "status.yaml")
                if case == "status":
                    self.assertEqual(status["job_id"], "803")
                elif case == "manifest":
                    self.assertEqual(self.manifest.read_bytes(), b"changed")
                else:
                    self.assertEqual(status["state"], "succeeded" if case == "ok" else "failed")
                if case == "missing":
                    self.assertFalse(self.plan.exists())
                if case == "lost-review":
                    self.assertFalse((self.root / "runtime-review.json").exists())

    def test_runner_binds_active_local_status_and_never_relaunches_after_success(self):
        for case in ("missing", "switched", "job", "claim", "attempt", "failed", "succeeded"):
            self.generate(case)
            self.assertEqual(self.invoke("--plan-only"), 0)
            path = self.root / "status.yaml"
            status = load_yaml(path)
            if case == "missing":
                path.unlink()
            elif case in ("claim", "attempt"):
                self.root.with_name(f".{case}." + ("claim" if case == "claim" else "job")).mkdir()
            else:
                if case == "job":
                    status["job_id"] = "803"
                else:
                    status["state"] = "running" if case == "switched" else case
                write_yaml(path, status)
            with self.subTest(case=case):
                self.run.reset_mock()
                self.refuse(*self.unit)

    def test_completed_local_run_can_only_recover_the_aggregate(self):
        def engine(argv, **kwargs):
            self.select("finished")
            with mock.patch("subprocess.run", side_effect=self.succeed):
                self.assertEqual(self.invoke("--marker", str(self.complete)), 0)
            return subprocess.CompletedProcess(tuple(argv), 0)

        self.run.side_effect = engine
        with mock.patch("shutil.which", return_value="engine"):
            self.assertEqual(self.generate("finished", execute=True), 0)
        self.run.reset_mock()
        self.complete.unlink()
        self.assertEqual(self.invoke("--aggregate-only", "--marker", str(self.complete)), 0)
        self.run.assert_not_called()
        self.complete.unlink()
        self.marker.unlink()
        self.marker.with_suffix(".attempt.json").unlink()
        for product in self.products(json.loads(self.plan.read_bytes())["steps"][0]):
            product.unlink()
        self.refuse(*self.unit)

    def test_local_engine_rechecks_ownership_and_evidence_through_terminal_sync(self):
        sync = os.fsync
        for case in ("before", "claim", "job", "status", "staged", "product", "directory", "interrupt"):
            root = self.workspace / "results/runs" / case
            status = root / "status.yaml"
            fired = []

            def locate(_):
                if case == "before":
                    fired.append(case)
                    root.with_name(".before.job").mkdir()
                return "engine"

            def engine(argv, **kwargs):
                self.select(case)
                with mock.patch("subprocess.run", side_effect=self.succeed):
                    self.assertEqual(self.invoke("--marker", str(self.complete)), 0)
                return subprocess.CompletedProcess(argv, 0)

            def change(fd):
                sync(fd)
                if fired or not status.exists():
                    return
                if case == "directory":
                    if os.path.samestat(os.fstat(fd), root.stat()) and load_yaml(status)["state"] == "succeeded":
                        fired.append(case)
                        status.write_text("job_id: '803'\n")
                    return
                temporary = next(root.glob(".status.*.tmp"), None)
                if not temporary:
                    return
                fired.append(case)
                if case in ("claim", "job"):
                    root.with_name(f".{case}.{case}").mkdir()
                elif case == "status":
                    status.write_text("job_id: '803'\n")
                elif case == "staged":
                    temporary.write_text("job_id: '803'\n")
                elif case == "product":
                    self.products(json.loads(self.plan.read_bytes())["steps"][0])[0].unlink()
                else:
                    raise KeyboardInterrupt

            with self.subTest(case=case), mock.patch("shutil.which", locate), mock.patch("os.fsync", change):
                self.run.reset_mock()
                self.run.side_effect = engine
                self.assertEqual(self.generate(case, execute=True), 130 if case == "interrupt" else 1)
                self.assertEqual(self.run.call_count, int(case != "before"))
                self.assertEqual(fired, [case])
                if case in ("status", "directory"):
                    self.assertEqual(load_yaml(status)["job_id"], "803")
                else:
                    self.assertNotEqual(load_yaml(status)["state"], "succeeded")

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
        receipt = json.loads(self.marker.read_bytes())
        self.assertEqual((receipt["unit_id"], receipt["step_count"]), ("sub-001", 1))

    def test_aggregate_requires_all_units_and_intact_receipts(self):
        aggregate = ["--aggregate-only", "--marker", str(self.complete)]
        self.refuse(*aggregate)
        self.assertEqual(self.invoke(*self.unit), 0)
        self.run.reset_mock()
        self.refuse(*aggregate)
        other = self.markers / "sub-002.txt"
        self.assertEqual(self.invoke("--unit-id", "sub-002", "--marker", str(other)), 0)
        self.run.reset_mock()
        for path in (self.marker, self.prep, other):
            path.touch()
        self.assertEqual(self.invoke(*aggregate), 0)
        saved = self.complete.stat()
        self.assertEqual(self.invoke(*aggregate), 0)
        self.assertEqual(self.invoke("--marker", str(self.complete)), 0)
        self.assertEqual(self.complete.stat().st_ctime_ns, saved.st_ctime_ns)
        for path in (self.marker, self.prep, other, self.complete):
            original = path.read_bytes()
            for content in (b"", b"steps=1\n", other.read_bytes() if path != other else self.marker.read_bytes(),
                            original.replace(b'"step_count": 1', b'"step_count": true') if path == self.marker else original + b" "):
                with self.subTest(path=path, length=len(content)):
                    path.write_bytes(content)
                    self.refuse(*aggregate)
            path.write_bytes(original)
        (self.markers / "extra.txt").touch()
        self.refuse(*aggregate)

    def test_unit_never_retries_an_interrupted_failed_or_incomplete_attempt(self):
        for case in ("interrupt", "failed", "missing", "deleted"):
            with self.subTest(case=case):
                self.generate(case)
                self.run.reset_mock()
                if case == "interrupt":
                    self.run.side_effect = KeyboardInterrupt
                    with self.assertRaises(KeyboardInterrupt):
                        self.invoke(*self.unit)
                elif case == "deleted":
                    self.run.side_effect = self.succeed
                    self.assertEqual(self.invoke(*self.unit), 0)
                    self.marker.unlink()
                    for path in self.products(json.loads(self.plan.read_bytes())["steps"][0]):
                        path.unlink()
                else:
                    self.run.side_effect = lambda args, **kw: subprocess.CompletedProcess(args, 17 if case == "failed" else 0)
                    if case == "failed":
                        self.assertEqual(self.invoke(*self.unit), 17)
                    else:
                        with self.assertRaises(SystemExit):
                            self.invoke(*self.unit)
                self.run.assert_called_once()
                self.run.reset_mock()
                self.run.side_effect = AssertionError("unexpected retry")
                self.refuse(*self.unit)
                self.assertFalse(self.marker.exists())

    def test_full_run_preflights_all_existing_evidence_before_any_dispatch(self):
        for case in ("valid", "marker", "attempt", "product", "extra"):
            with self.subTest(case=case):
                self.generate(case)
                second = self.markers / "sub-002.txt"
                self.assertEqual(self.invoke("--unit-id", "sub-002", "--marker", str(second)), 0)
                plan = json.loads(self.plan.read_bytes())
                self.run.reset_mock()
                args = ["--marker", str(self.complete)]
                if case == "valid":
                    self.assertEqual(self.invoke(*args), 0)
                    self.run.assert_called_once()
                    self.assertEqual(self.run.call_args.args[0], plan["units"][0]["steps"][0]["command"])
                    continue
                if case == "marker":
                    second.write_bytes(self.prep.read_bytes())
                elif case == "attempt":
                    second.with_suffix(".attempt.json").write_bytes(b"changed")
                elif case == "product":
                    product = self.products(plan["units"][1]["steps"][0])[0]
                    before = product.stat()
                    product.write_bytes(b"x" * before.st_size)
                    os.utime(product, ns=(before.st_atime_ns, before.st_mtime_ns))
                else:
                    (self.markers / "unknown.txt").touch()
                self.refuse(*args)
                self.assertFalse(self.marker.exists())
                self.assertFalse(self.complete.exists())

    def test_failed_sync_never_publishes_receipts_or_authorizes_retry(self):
        for case in ("prep", "unit", "aggregate"):
            with self.subTest(case=case):
                self.generate(case)
                self.invoke("--plan-only")
                prep = ["--prepare-container-only", "--marker", str(self.prep)]
                if case != "prep":
                    self.assertEqual(self.invoke(*prep), 0)
                if case == "aggregate":
                    self.assertEqual(self.invoke(*self.unit), 0)
                    other = self.markers / "sub-002.txt"
                    self.assertEqual(self.invoke("--unit-id", "sub-002", "--marker", str(other)), 0)
                self.run.reset_mock()
                args, target = {
                    "prep": (prep, self.prep), "unit": (self.unit, self.marker),
                    "aggregate": (["--aggregate-only", "--marker", str(self.complete)], self.complete),
                }[case]
                # A fresh preparation or unit syncs the attempt before its receipt.
                effects = [] if case == "aggregate" else [None]
                with mock.patch("os.fsync", side_effect=[*effects, OSError("failed sync")]):
                    with self.assertRaisesRegex(SystemExit, "failed sync"):
                        self.invoke(*args)
                self.assertFalse(target.exists())
                self.assertEqual(self.run.call_count, int(case == "unit"))
                self.run.reset_mock()
                if case == "aggregate":
                    self.assertEqual(self.invoke(*args), 0)
                    self.run.assert_not_called()
                else:
                    self.assertTrue(target.with_suffix(".attempt.json").is_file())
                    self.refuse(*args)

    def test_old_review_and_damaged_attempt_are_not_adopted(self):
        self.invoke("--plan-only")
        review = self.root / "runtime-review.json"
        original = review.read_bytes()
        fields = json.loads(original)
        fields.pop("schema")
        review.write_text(json.dumps(fields, sort_keys=True) + "\n")
        self.refuse(*self.unit)
        review.write_bytes(original)
        self.assertEqual(self.invoke(*self.unit), 0)
        self.run.reset_mock()
        attempt = self.marker.with_suffix(".attempt.json")
        attempt.write_bytes(attempt.read_bytes() + b" ")
        self.refuse(*self.unit)
        attempt.unlink()
        self.refuse(*self.unit)

    def test_exclusive_receipt_writes_preserve_competing_files(self):
        from research_platform.core.run_lifecycle import publish_exclusive

        directory = self.workspace / "evidence"
        directory.mkdir()
        target = directory / "receipt"
        link = os.link

        def compete(staged, destination, **kwargs):
            destination.write_bytes(b"other")
            link(staged, destination, **kwargs)

        with mock.patch("os.link", side_effect=compete), self.assertRaises(FileExistsError):
            publish_exclusive(target, b"new")
        self.assertEqual(target.read_bytes(), b"other")
        self.assertEqual(list(directory.iterdir()), [target])

        def replace_stage(staged, destination, **kwargs):
            staged.rename(directory / "moved")
            staged.write_bytes(b"unrelated")
            raise OSError("interrupted")

        with mock.patch("os.link", side_effect=replace_stage), self.assertRaisesRegex(OSError, "interrupted"):
            publish_exclusive(directory / "second", b"ours")
        self.assertEqual(sorted(p.read_bytes() for p in directory.iterdir()), [b"other", b"ours", b"unrelated"])

    def test_managed_product_layout_refuses_aliases_and_escapes(self):
        self.runner = self.script("run_bids_analysis")
        for i, other in enumerate(("résumé", "RE\u0301SUME\u0301", "RÉSUMÉ/file", "../alias", "/outside", "a//b")):
            with self.subTest(other=other):
                self.generate(f"layout-{i}")
                with self.select_mock_planner("feat", products=("résumé", other)):
                    self.refuse("--plan-only")
                self.assertFalse((self.root / "runtime-review.json").exists())

    def test_concurrent_other_unit_is_independent_but_same_unit_is_reserved(self):
        other = self.markers / "sub-002.txt"

        def overlap(args, **kw):
            self.run.side_effect = self.succeed
            with self.assertRaises(SystemExit):
                self.invoke(*self.unit)
            self.assertEqual(self.invoke("--unit-id", "sub-002", "--marker", str(other)), 0)
            return self.succeed(args)

        self.run.side_effect = overlap
        self.assertEqual(self.invoke(*self.unit), 0)
        self.assertEqual(self.invoke(*self.unit), 0)
        self.assertEqual(self.invoke("--aggregate-only", "--marker", str(self.complete)), 0)
        self.assertEqual(self.run.call_count, 2)

    def test_products_must_be_fresh_regular_and_unchanged(self):
        for case in ("stale", "empty", "link", "hardlink", "removed", "replace", "changed"):
            with self.subTest(case=case):
                self.generate(case)
                self.run.reset_mock()
                self.invoke("--plan-only")
                path = self.products(json.loads(self.plan.read_bytes())["steps"][0])[0]
                if case == "stale":
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"existing")
                    self.refuse(*self.unit)
                    self.assertEqual(path.read_bytes(), b"existing")
                    continue
                args = ["--marker", str(self.complete)]
                self.assertEqual(self.invoke(*args), 0)
                before = path.stat()
                self.run.reset_mock()
                if case == "hardlink":
                    (self.root / "alias").hardlink_to(path)
                elif case == "empty":
                    path.write_bytes(b"")
                elif case == "changed":
                    path.write_bytes(b"x" * before.st_size)
                    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
                else:
                    original = path.rename(self.root / "original")
                    if case == "replace":
                        shutil.copy2(original, path)
                    elif case == "link":
                        path.symlink_to(original)
                self.refuse("--aggregate-only", *args)
                self.refuse(*self.unit)

    def test_concrete_prepared_image_is_rechecked(self):
        with mock.patch.dict(os.environ, {
            "RP_FMRIPOST_AROMA_LOCAL_BACKEND": "apptainer", "RP_FMRIPOST_AROMA_CONTAINER_PULL_MODE": "if_missing",
            "RP_FMRIPOST_AROMA_IMAGE_ROOT": str(self.workspace / "cache"),
        }):
            args = ["--prepare-container-only", "--marker", str(self.prep)]
            self.assertEqual(self.invoke(*args), 0)
            self.assertEqual(self.invoke(*args), 0)
            self.run.assert_called_once()
            image = Path(json.loads(self.plan.read_bytes())["container_prep"]["runtime_image"])
            image.write_bytes(b"wrong")
            self.run.reset_mock()
            self.refuse(*self.unit)
            self.refuse(*args)

    def test_no_pull_registry_and_unresolved_cache_use_command_evidence(self):
        for mode in ("never", "if_missing"):
            self.generate(mode)
            with self.subTest(mode=mode), mock.patch.dict(os.environ, {
                "RP_FMRIPOST_AROMA_LOCAL_BACKEND": "apptainer", "RP_FMRIPOST_AROMA_CONTAINER_PULL_MODE": mode,
                "RP_FMRIPOST_AROMA_IMAGE_ROOT": "$SCRATCH/cache",
            }):
                self.run.reset_mock()
                self.assertEqual(self.invoke(*self.unit), 0)
                self.assertEqual(self.run.call_count, 1 if mode == "never" else 2)
                self.assertEqual(json.loads(self.prep.read_bytes())["image"], {})

    def test_preparation_does_not_relaunch_after_overlap_interruption_or_damage(self):
        for case in ("overlap", "interrupt", "failure", "missing", "deleted", "unclaimed"):
            with self.subTest(case=case), mock.patch.dict(os.environ, {
                "RP_FMRIPOST_AROMA_LOCAL_BACKEND": "apptainer", "RP_FMRIPOST_AROMA_CONTAINER_PULL_MODE": "if_missing",
                "RP_FMRIPOST_AROMA_IMAGE_ROOT": str(self.workspace / case),
            }):
                self.generate(case)
                self.run.reset_mock()
                args = ["--prepare-container-only", "--marker", str(self.prep)]

                def prepare(issued, **kw):
                    if case == "overlap":
                        self.run.side_effect = AssertionError("duplicate preparation")
                        with self.assertRaises(SystemExit):
                            self.invoke(*args)
                    if case == "interrupt":
                        raise KeyboardInterrupt
                    if case in ("failure", "missing"):
                        return subprocess.CompletedProcess(issued, 7 if case == "failure" else 0)
                    return self.succeed(issued)

                self.run.side_effect = prepare
                if case == "overlap":
                    self.assertEqual(self.invoke(*args), 0)
                    self.assertEqual(self.invoke(*args), 0)
                    self.run.assert_called_once()
                    continue
                if case == "unclaimed":
                    self.invoke("--plan-only")
                    self.prep.write_text("steps=1\n")
                elif case == "deleted":
                    self.assertEqual(self.invoke(*args), 0)
                    self.prep.unlink()
                elif case == "failure":
                    self.assertEqual(self.invoke(*args), 7)
                else:
                    with self.assertRaises(KeyboardInterrupt if case == "interrupt" else SystemExit):
                        self.invoke(*args)
                self.assertEqual(self.run.call_count, 0 if case == "unclaimed" else 1)
                self.run.reset_mock()
                self.run.side_effect = AssertionError("unexpected retry")
                self.refuse(*args)
                self.refuse(*self.unit)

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
            for run in ("01", "02", "03"):
                path.with_name(path.name.replace("rest", f"rest_run-{run}")).write_bytes(b"image")
            path.unlink()
        for mode in ("unit", "full"):
            for change in ("image", "filter", "early", "overwrite", "unchanged"):
                with self.subTest(mode=mode, change=change):
                    self.generate(f"{mode}-{change}")
                    self.saved["tool"]["options"] = {"runtime_grouping": "row"}
                    write_yaml(self.manifest, self.saved)
                    self.invoke("--plan-only")
                    units = json.loads(self.plan.read_bytes())["units"]
                    first, second, _ = units[0]["steps"]
                    selected = second["matched_runs"][0]["source_file"] if change == "image" else second["bids_filter_file"]

                    def mutate(args, **kwargs):
                        result = self.succeed(args)
                        if change in ("image", "filter"):
                            Path(selected).write_text(f"changed-{mode}")
                        if change == "early":
                            self.products(second)[0].write_bytes(b"stale")
                        if change == "overwrite" and args == second["command"]:
                            self.products(first)[0].write_bytes(b"replaced")
                        return result

                    self.run.reset_mock()
                    self.run.side_effect = mutate
                    args = self.unit if mode == "unit" else ["--marker", str(self.complete)]
                    if change == "unchanged":
                        self.assertEqual(self.invoke(*args), 0)
                        self.assertEqual(self.run.call_count, 3 if mode == "unit" else 4)
                        continue
                    with self.assertRaises(SystemExit):
                        self.invoke(*args)
                    expected = [first["command"]]
                    if change == "overwrite":
                        expected.append(second["command"])
                    self.assertEqual([call.args[0] for call in self.run.call_args_list], expected)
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
            return self.succeed(args)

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
    def select_mock_planner(self, tool, *, products=("first.txt", "second.txt")):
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
            for step, product in zip(steps, products, strict=True):
                step.update(output_dir=str(self.root / "outputs/data"), expected_products=[product])
            units = [{"unit_id": s["unit_id"], "step_count": 1, "steps": [s],
                      "marker_path": str(self.markers / (s["unit_id"] + ".txt"))} for s in steps]
            plan = {
                "tool": tool, "plan_path": plan_path, "command_script": command_script_path,
                # Full managed dispatch must follow the declared unit order.
                "output_root": str(self.root / "outputs"), "steps": steps[::-1], "units": units,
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
                        self.run.side_effect = self.succeed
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
                    if mode == "aggregate":
                        self.refuse(*args)
                        self.assertFalse(self.complete.exists())
                        continue
                    self.assertEqual(self.invoke(*args), 0)
                    self.assertEqual([c.args[0][0] for c in self.run.call_args_list], commands)
                    if commands:
                        self.assertEqual(self.run.call_args_list[0].kwargs["env"]["CHECK"], " kept ")
                        self.assertEqual(json.loads(self.prep.read_bytes())["step_count"], 1)
                    if mode == "unit":
                        record = json.loads(self.marker.read_bytes())
                        self.assertEqual((record["unit_id"], record["step_count"]), ("sub-002", 1))
                    elif mode != "prepare":
                        record = json.loads(self.complete.read_bytes())
                        self.assertEqual((record["step_count"], record["unit_count"]), (2, 2))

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
