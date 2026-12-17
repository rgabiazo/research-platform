from __future__ import annotations

from hashlib import sha256
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from research_platform.core.runtime_plan import (
    execute_runtime_plan_steps,
    execute_runtime_plan_unit,
    find_runtime_plan_unit,
    runtime_plan_unit_ids,
    runtime_plan_units,
    write_runtime_plan_marker,
)


class RuntimePlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.run_mock = self.enterContext(mock.patch.object(subprocess, "run"))
        self.run_mock.side_effect = lambda args, **kwargs: subprocess.CompletedProcess(args, 0)
        self.popen_mock = self.enterContext(mock.patch.object(subprocess, "Popen"))

    def test_execute_runtime_plan_unit_runs_only_selected_unit_steps(self) -> None:
        plan = {
            "units": [
                {"unit_id": "sub-001", "steps": [{"command": ["first"]}]},
                {"unit_id": "sub-002", "steps": [{"command": ["second", ""]}]},
            ]
        }
        self.assertEqual(execute_runtime_plan_unit(plan, "sub-002", cwd="workspace"), 0)
        self.run_mock.assert_called_once_with(["second", ""], cwd=Path("workspace"), check=False, env=None)
        self.popen_mock.assert_not_called()

    def test_dispatch_uses_only_validated_commands_and_overrides(self):
        for unit in (False, True):
            later = {"command": ["second", "λ", ""], "env": {"INNER": " original ", "EMPTY": ""}}
            steps = [{"command": ("first",)}, later]

            def run(args, **kwargs):
                if args[0] == "first":
                    later["command"][:] = ["changed"]
                    later["env"].clear()
                    steps[1:] = [{"command": ["replacement"]}, {"command": ["added"]}]
                return subprocess.CompletedProcess(tuple(args), 0)

            self.run_mock.reset_mock()
            self.run_mock.side_effect = run
            with self.subTest(unit=unit), mock.patch.dict(os.environ, {"PARENT": "p"}, clear=True):
                if unit:
                    plan = {"units": [{"unit_id": "A", "steps": steps}]}
                    code = execute_runtime_plan_unit(plan, "A", cwd=".")
                else:
                    code = execute_runtime_plan_steps(steps, cwd=".")
                self.assertEqual(code, 0)
                self.assertEqual([call.args[0] for call in self.run_mock.call_args_list], [["first"], ["second", "λ", ""]])
                self.assertEqual(self.run_mock.call_args.kwargs["env"], {"PARENT": "p", "INNER": " original ", "EMPTY": ""})

    def test_rejects_missing_malformed_or_unrelated_process_evidence(self):
        from enum import IntEnum

        class Status(IntEnum):
            OK = 0

        command = ["a", "private-arg"]
        steps = [{"command": command, "env": {"KEY": "private-value"}}, {"command": ["later"]}]
        replies = [
            None, object(), mock.Mock(spec=["returncode"], returncode=0), mock.Mock(spec=["args"], args=command),
            *(subprocess.CompletedProcess(args, 0) for args in (
                None, [], "a", reversed(command), iter(command), list(reversed(command)), ["other"],
            )),
            *(subprocess.CompletedProcess(command, code) for code in (
                None, 0.0, False, True, Status.OK, "0", 256, -256, 4096, -512,
            )),
            OSError("private-value"), ValueError("private-value"), OverflowError("private-value"),
        ]
        for reply in replies:
            self.run_mock.reset_mock()
            self.run_mock.side_effect = [reply, subprocess.CompletedProcess(["later"], 0)]
            with self.subTest(reply=reply), mock.patch("sys.stderr", new_callable=io.StringIO) as errors:
                code = execute_runtime_plan_steps(steps, cwd=".")
                self.assertIs(type(code), int)
                self.assertIn(code, range(1, 256))
                self.run_mock.assert_called_once()
                self.assertIn("steps[0]", errors.getvalue())
                self.assertNotIn("private", errors.getvalue())
                raw = getattr(reply, "returncode", None)
                if type(raw) is int and abs(raw) > 255:
                    self.assertIn(str(raw), errors.getvalue())

    def test_dispatched_argv_cannot_rewrite_expected_evidence(self):
        command = ["original", "two"]

        def run(args, **kwargs):
            args.reverse()
            return subprocess.CompletedProcess(args, 0)

        self.run_mock.side_effect = run
        with mock.patch("sys.stderr", new_callable=io.StringIO):
            self.assertNotEqual(execute_runtime_plan_steps([{"command": command}], cwd="."), 0)
        self.assertEqual(command, ["original", "two"])

    @mock.patch.dict(os.environ, {"PARENT": "inherited"}, clear=True)
    def test_changed_dispatch_or_reply_stops_before_next_step(self):
        prep = {"command": ["prep", ""], "env": {"SLOT": "private", "EMPTY": ""}}
        for change in ("issued", "reported", "replace", "delete", "wildcard", "inherited"):
            def run(args, *, env, **kwargs):
                if args == ["later"]:
                    return subprocess.CompletedProcess(args, 0)
                reported = args.copy()
                if change == "issued":
                    args[1] = mock.ANY
                elif change == "reported":
                    reported[1] = mock.ANY
                elif change == "replace":
                    env["SLOT"] = "different"
                elif change == "delete":
                    del env["EMPTY"]
                elif change == "wildcard":
                    env["SLOT"] = mock.ANY
                else:
                    del env["PARENT"]
                return subprocess.CompletedProcess(reported, 0)

            self.run_mock.reset_mock()
            self.run_mock.side_effect = run
            with self.subTest(change=change), mock.patch("sys.stderr", new_callable=io.StringIO) as errors:
                code = execute_runtime_plan_steps([{"command": ["later"]}], cwd=".", container_prep=prep)
                if change == "inherited":
                    self.assertEqual(code, 0)
                    self.assertEqual(self.run_mock.call_count, 2)
                    continue
                self.assertNotEqual(code, 0)
                self.run_mock.assert_called_once()
                self.assertIn("container_prep", errors.getvalue())
                self.assertNotIn("private", errors.getvalue())
                self.assertNotIn("SLOT", errors.getvalue())

    def test_unencodable_later_arguments_and_overrides_block_all_commands(self):
        for bad_step in (
            {"command": ["second", "\ud800"]}, {"command": ["second"], "env": {"\ud800": "x"}},
            {"command": ["second"], "env": {"KEY": "\ud800"}},
        ):
            with self.subTest(step=bad_step), self.assertRaisesRegex(ValueError, r"steps\[1\]"):
                execute_runtime_plan_steps([{"command": ["first"]}, bad_step], cwd=".")
        self.run_mock.assert_not_called()

    def test_dispatch_propagates_interrupts(self):
        self.run_mock.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            execute_runtime_plan_steps([{"command": ["first"]}, {"command": ["second"]}], cwd=".")
        self.run_mock.assert_called_once()

    def test_first_failure_or_signal_stops_remaining_steps(self) -> None:
        for code in (1, 7, 17, 255, -9):
            with self.subTest(code=code):
                steps = [{"command": [name]} for name in ("first", "second", "third")]
                if code < 0:
                    steps[1]["success_markers"] = ["finished successfully"]
                self.run_mock.reset_mock()
                self.run_mock.side_effect = [
                    subprocess.CompletedProcess(["first"], 0),
                    subprocess.CompletedProcess(["second"], code, stdout="finished successfully"),
                ]
                self.assertEqual(execute_runtime_plan_steps(steps, cwd="."), code)
                self.assertEqual([call.args[0] for call in self.run_mock.call_args_list], [["first"], ["second"]])
        self.popen_mock.assert_not_called()

    def test_legacy_markers_do_not_impose_a_timeout_or_require_output(self) -> None:
        step = {"command": ["slow-tool"], "success_markers": ["finished successfully"]}
        self.assertEqual(execute_runtime_plan_steps([step], cwd="."), 0)
        self.run_mock.assert_called_once_with(["slow-tool"], cwd=Path("."), check=False, env=None)
        self.popen_mock.assert_not_called()

    def test_step_environment_preserves_parent_and_applies_overrides(self) -> None:
        overrides = {"FSLOUTPUTTYPE": "NIFTI_GZ", "EMPTY": "", "PADDED": " value "}
        step = {"command": ["synthetic-tool"], "env": overrides}
        with mock.patch.dict(os.environ, {"KEEP": "yes", "FSLOUTPUTTYPE": "NIFTI"}, clear=True):
            self.assertEqual(execute_runtime_plan_steps([step], cwd="."), 0)
            self.assertEqual(os.environ["FSLOUTPUTTYPE"], "NIFTI")
        self.assertEqual(self.run_mock.call_args.kwargs["env"], {"KEEP": "yes", **overrides})

    @mock.patch.dict(os.environ, clear=True)
    def test_malformed_environment_prevents_earlier_launches(self) -> None:
        for env in (None, [], "bad", {"": "x"}, {1: "x"}, {"A=B": "x"}, {"A\0": "x"}, {"A": 1}, {"A": "x\0"}):
            with self.subTest(env=env), self.assertRaisesRegex(ValueError, r"steps\[1\]\.env"):
                execute_runtime_plan_steps([{"command": ["first"]}, {"command": ["second"], "env": env}], cwd=".")
        self.run_mock.assert_not_called()
        self.popen_mock.assert_not_called()

    def test_malformed_steps_are_rejected_before_the_first_launch(self) -> None:
        for command in (None, "tool", b"tool", [], [""], [" "], ["tool", 1], ["tool", "a\0b"]):
            with self.subTest(command=command), self.assertRaises(ValueError):
                execute_runtime_plan_steps([{"command": ["first"]}, {"command": command}], cwd=".")
        for steps in (None, "tool", {}, [None], [{}]):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                execute_runtime_plan_steps(steps, cwd=".")
        self.run_mock.assert_not_called()
        self.popen_mock.assert_not_called()

    def test_empty_plan_has_no_units_and_cannot_report_execution_success(self) -> None:
        self.assertEqual(runtime_plan_units({}), [])
        self.assertEqual(runtime_plan_unit_ids({"units": []}), [])
        self.assertNotEqual(execute_runtime_plan_steps([], cwd="."), 0)
        self.run_mock.assert_not_called()
        self.popen_mock.assert_not_called()

    def test_invalid_units_anywhere_in_plan_prevent_lookup_and_execution(self) -> None:
        valid = {"unit_id": "sub-001", "steps": [{"command": ["first"]}]}
        for units in (None, {}, "bad", [valid, None], [valid, {}], [valid, valid]):
            plan = {"units": units}
            with self.subTest(units=units):
                with self.assertRaises(ValueError):
                    runtime_plan_units(plan)
                with self.assertRaises(ValueError):
                    runtime_plan_unit_ids(plan)
                with self.assertRaises(ValueError):
                    execute_runtime_plan_unit(plan, "sub-001", cwd=".")
        self.run_mock.assert_not_called()
        self.popen_mock.assert_not_called()

    def test_unit_ids_are_safe_and_exact_for_listing_and_lookup(self) -> None:
        ids = ["1", "sub-002_run.1", "_extra-sub-001-memory", ".preview-sub-001-memory"]
        valid = {"units": [{"unit_id": name} for name in ids]}
        self.assertEqual(runtime_plan_unit_ids(valid), ids)
        with self.assertRaises(KeyError):
            find_runtime_plan_unit(valid, "missing")
        for unit_id in (
            None, 1, "", " ", " 1", "1 ", ".", "..", "../x", "a/b", "a\\b", "-x", "a b", "a\nb",
            "_container-ready", "_Container-Ready",
        ):
            with self.subTest(unit_id=unit_id):
                invalid = {"units": [*valid["units"], {"unit_id": unit_id}]}
                with self.assertRaisesRegex(ValueError, r"units\[4\]\.unit_id"):
                    runtime_plan_unit_ids(invalid)
                with self.assertRaises(ValueError):
                    find_runtime_plan_unit(invalid, "1")
                with self.assertRaises(ValueError):
                    find_runtime_plan_unit(valid, unit_id)

    def test_unit_marker_names_must_be_distinct_even_on_case_insensitive_filesystems(self) -> None:
        plan = {"units": [{"unit_id": "sub-X"}, {"unit_id": "sub-x"}]}
        with self.assertRaisesRegex(ValueError, r"units\[1\]\.unit_id"):
            find_runtime_plan_unit(plan, "sub-X")

    @mock.patch.dict(os.environ, clear=True)
    def test_aroma_plan_with_plus_in_subject_label_executes_by_exact_id(self) -> None:
        neuro_src = WORKSPACE_ROOT / "packages" / "research-neuro" / "src"
        with mock.patch.object(sys, "path", [str(neuro_src), *sys.path]):
            from research_platform.neuro.fmripost_aroma import build_batch_runtime_plan

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            func = root / "derivatives" / "sub-S+Z" / "func"
            func.mkdir(parents=True)
            (func / "sub-S+Z_task-rest_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz").touch()
            raw = root / "rawdata" / "sub-S+Z" / "func"
            raw.mkdir(parents=True)
            (raw / "sub-S+Z_task-rest_bold.nii.gz").touch()
            plan = build_batch_runtime_plan(
                raw_bids_root=root / "rawdata",
                derivative_root=root / "derivatives",
                derivative_name="fmriprep",
                batch_rows=[{"subject_id": "sub-S+Z"}],
                output_root=root / "outputs",
                work_root=root / "work",
                plan_path=root / "plan.json",
                command_script_path=root / "run.sh",
                templateflow_home=root / "templateflow",
            )
            self.assertEqual(runtime_plan_unit_ids(plan), ["sub-S+Z"])
            with self.assertRaises(KeyError):
                find_runtime_plan_unit(plan, "sub-s+z")
            self.assertEqual(execute_runtime_plan_unit(plan, "sub-S+Z", cwd=root), 0)
            self.run_mock.assert_called_once()
            self.assertEqual(self.run_mock.call_args.args[0], plan["steps"][0]["command"])

    def test_write_runtime_plan_marker_writes_deterministic_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            marker_path = Path(tmp_dir) / "outputs" / "runtime-plan-markers" / "fmripost_aroma" / "sub-001.txt"
            write_runtime_plan_marker(marker_path, unit_id="sub-001", step_count=3)
            marker_text = marker_path.read_text(encoding="utf-8")

        self.assertEqual(marker_text, "unit_id=sub-001\nsteps=3\n")

    def _runners(self):
        for script in (
            "analysis-bids/scripts/run_bids_analysis.py",
            "preprocess-bids/scripts/run_bids_preprocess.py",
            "preprocess-bids/scripts/run_fmripost_aroma.py",
        ):
            spec = importlib.util.spec_from_file_location("test_runner", WORKSPACE_ROOT / "pipelines" / script)
            runner = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runner)
            yield script, runner

    def test_all_runners_require_confirmed_preparation_before_writing_marker(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        prep = {"command": ["prep"], "env": {"CHECK": "  kept  "}, "marker_path": str(root / "ready")}
        for script, runner in self._runners():
            for args, status in ((["other"], 0), (["prep"], False), (["prep"], 256), (["prep"], None)):
                self.run_mock.reset_mock()
                self.run_mock.side_effect = [subprocess.CompletedProcess(args, status)]
                with self.subTest(script=script, args=args, status=status), mock.patch("sys.stderr", new_callable=io.StringIO):
                    code = runner._prepare_runtime_container({"container_prep": prep}, cwd=root)
                    self.assertIn(code, range(1, 256))
                    self.assertFalse((root / "ready").exists())
                    self.run_mock.assert_called_once()
                    self.assertEqual(self.run_mock.call_args.kwargs["env"]["CHECK"], "  kept  ")

    def test_whole_plan_runners_prepare_once_then_run_in_order(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        batch = root / "batch.tsv"
        batch.write_text("subject_id\tsession_id\ttask_id\trun_id\nsub-001\t\t\t\n", encoding="utf-8")
        manifest = {
            "batch": {"path": str(batch)},
            "execution": {"mode": "local", "dry_run": False, "output_dir": str(root), "work_dir": str(root)},
            "outputs": {"runtime_plan": str(root / "plan.json"), "command_script": str(root / "commands.sh")},
        }
        steps = [{"command": [name]} for name in ("first", "second")]
        plan = {
            "container_prep": {"command": ["prep"]},
            "steps": steps,
            "units": [{"unit_id": step["command"][0], "steps": [step]} for step in steps],
        }
        for script, runner in self._runners():
            marker = root / (Path(script).stem + ".txt")
            self.run_mock.reset_mock()
            with (
                self.subTest(script=script),
                mock.patch.object(runner, "load_yaml", side_effect=lambda path: (
                    manifest if path.name == "manifest.yaml" else {"tool": {}}
                )),
                mock.patch.object(runner, "_load_or_build_plan", return_value=plan),
            ):
                self.assertEqual(runner.main(["--run-manifest", str(root / "manifest.yaml"), "--marker", str(marker)]), 0)
                self.assertEqual([call.args[0] for call in self.run_mock.call_args_list], [["prep"], ["first"], ["second"]])
                self.assertTrue(marker.is_file())

    def test_standalone_aroma_batch_evidence_and_literal_metadata(self):
        module_path = WORKSPACE_ROOT / "pipelines/preprocess-bids/scripts/run_fmripost_aroma.py"
        spec = importlib.util.spec_from_file_location("standalone_aroma_reader", module_path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch.dict(os.environ, {"MOCK_ROW": "changed"}, clear=True))
        self.enterContext(mock.patch("shutil.which", return_value=None))
        batch = root / "batch.tsv"
        batch.write_text("subject_id\tsession_id\ttask_id\trun_id\tlabel\nsub-001\t\t\t\t  ${MOCK_ROW}  \n")
        saved = {"path": str(batch), "row_count": 1, "source_sha256": sha256(batch.read_bytes()).hexdigest()}
        manifest = {
            "batch": saved,
            "execution": {"mode": "local", "output_dir": str(root), "work_dir": str(root)},
            "outputs": {"runtime_plan": str(root / "plan.json"), "command_script": str(root / "commands.sh")},
        }
        self.enterContext(mock.patch.object(runner, "load_yaml", side_effect=lambda path: (
            manifest if path.name == "manifest.yaml" else {"tool": {}}
        )))
        build = self.enterContext(mock.patch.object(runner, "_load_or_build_plan", return_value={"steps": [{}]}))
        args = ["--run-manifest", str(root / "manifest.yaml"), "--plan-only"]
        for changes in ({"row_count": 2}, {"source_sha256": "x" * 64}):
            manifest["batch"] = saved | changes
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                runner.main(args)
        manifest["batch"] = saved
        self.assertEqual(runner.main(args), 0)
        self.assertEqual(build.call_args.kwargs["batch_rows"][0]["label"], "  ${MOCK_ROW}  ")
        build.assert_called_once()
        self.run_mock.assert_not_called()

    def test_run_fmripost_aroma_script_executes_exactly_one_unit_by_id(self) -> None:
        module_path = WORKSPACE_ROOT / "pipelines" / "preprocess-bids" / "scripts" / "run_fmripost_aroma.py"
        module_spec = importlib.util.spec_from_file_location("run_fmripost_aroma_test_module", module_path)
        assert module_spec is not None
        assert module_spec.loader is not None
        runner_module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(runner_module)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            batch_path = tmp_root / "batch.tsv"
            batch_path.write_text("subject_id\tsession_id\ttask_id\trun_id\nsub-001\tses-01\ttask-rest\trun-01\n", encoding="utf-8")
            plan_path = tmp_root / "plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "steps": [{"command": ["echo", "sub-001"]}, {"command": ["echo", "sub-002"]}],
                        "units": [
                            {
                                "unit_id": "sub-001",
                                "step_count": 1,
                                "marker_path": str(tmp_root / "outputs" / "runtime-plan-markers" / "fmripost_aroma" / "sub-001.txt"),
                                "steps": [{"command": ["echo", "sub-001"]}],
                            },
                            {
                                "unit_id": "sub-002",
                                "step_count": 1,
                                "marker_path": str(tmp_root / "outputs" / "runtime-plan-markers" / "fmripost_aroma" / "sub-002.txt"),
                                "steps": [{"command": ["echo", "sub-002"]}],
                            },
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            manifest_path = tmp_root / "run-manifest.yaml"
            manifest_path.write_text(
                "\n".join(
                    [
                        "dataset:",
                        "  root: /tmp/dataset",
                        "  derivative_root: /tmp/derivatives",
                        "  derivative_name: deepprep-bold",
                        "batch:",
                        f"  path: {batch_path}",
                        "execution:",
                        "  mode: slurm",
                        "  dry_run: false",
                        f"  output_dir: {tmp_root / 'outputs'}",
                        f"  work_dir: {tmp_root / 'work'}",
                        "outputs:",
                        f"  runtime_plan: {plan_path}",
                        f"  command_script: {tmp_root / 'run.sh'}",
                        "tool:",
                        "  options: {}",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            marker_path = tmp_root / "sub-002.marker"

            with mock.patch.object(runner_module, "execute_runtime_plan_unit", return_value=0) as execute_mock:
                exit_code = runner_module.main(
                    [
                        "--run-manifest",
                        str(manifest_path),
                        "--plan-path",
                        str(plan_path),
                        "--unit-id",
                        "sub-002",
                        "--marker",
                        str(marker_path),
                    ]
                )

            marker_text = marker_path.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        execute_mock.assert_called_once()
        self.assertEqual(execute_mock.call_args.args[1], "sub-002")
        self.assertEqual(marker_text, "unit_id=sub-002\nsteps=1\n")

    def test_run_bids_preprocess_script_executes_existing_plan_unit_by_id(self) -> None:
        module_path = WORKSPACE_ROOT / "pipelines" / "preprocess-bids" / "scripts" / "run_bids_preprocess.py"
        module_spec = importlib.util.spec_from_file_location("run_bids_preprocess_test_module", module_path)
        assert module_spec is not None
        assert module_spec.loader is not None
        runner_module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(runner_module)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            plan_path = tmp_root / "plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "steps": [{"command": ["echo", "sub-synthetic02"]}],
                        "units": [
                            {
                                "unit_id": "sub-synthetic02-exampletask",
                                "step_count": 1,
                                "marker_path": str(tmp_root / "outputs" / "runtime-plan-markers" / "deepprep" / "sub-synthetic02-exampletask.txt"),
                                "steps": [{"command": ["echo", "sub-synthetic02"]}],
                            }
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            manifest_path = tmp_root / "run-manifest.yaml"
            manifest_path.write_text(
                "\n".join(
                    [
                        "execution:",
                        "  mode: slurm",
                        "  dry_run: false",
                        f"  output_dir: {tmp_root / 'outputs'}",
                        f"  work_dir: {tmp_root / 'work'}",
                        "outputs:",
                        f"  runtime_plan: {plan_path}",
                        f"  command_script: {tmp_root / 'run-deepprep.sh'}",
                        "tool:",
                        "  name: deepprep",
                        "  adapter: research_platform.neuro.deepprep.adapter:DeepPrepAdapter",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            marker_path = tmp_root / "sub-synthetic02.marker"

            with mock.patch.object(runner_module, "execute_runtime_plan_unit", return_value=0) as execute_mock:
                exit_code = runner_module.main(
                    [
                        "--run-manifest",
                        str(manifest_path),
                        "--plan-path",
                        str(plan_path),
                        "--unit-id",
                        "sub-synthetic02-exampletask",
                        "--marker",
                        str(marker_path),
                    ]
                )

            marker_text = marker_path.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        execute_mock.assert_called_once()
        self.assertEqual(execute_mock.call_args.args[1], "sub-synthetic02-exampletask")
        self.assertEqual(marker_text, "unit_id=sub-synthetic02-exampletask\nsteps=1\n")

    def test_run_fmripost_aroma_script_prepares_container_before_selected_unit(self) -> None:
        module_path = WORKSPACE_ROOT / "pipelines" / "preprocess-bids" / "scripts" / "run_fmripost_aroma.py"
        module_spec = importlib.util.spec_from_file_location("run_fmripost_aroma_test_module_container_prep", module_path)
        assert module_spec is not None
        assert module_spec.loader is not None
        runner_module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(runner_module)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            batch_path = tmp_root / "batch.tsv"
            batch_path.write_text("subject_id\tsession_id\ttask_id\trun_id\nsub-002\tses-01\ttask-rest\trun-01\n", encoding="utf-8")
            prep_marker_path = tmp_root / "outputs" / "runtime-plan-markers" / "fmripost_aroma" / "_container-ready.txt"
            plan_path = tmp_root / "plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "container_prep": {
                            "marker_path": str(prep_marker_path),
                            "command": ["bash", "-lc", "echo prep"],
                        },
                        "steps": [{"command": ["echo", "sub-002"]}],
                        "units": [
                            {
                                "unit_id": "sub-002",
                                "step_count": 1,
                                "marker_path": str(tmp_root / "outputs" / "runtime-plan-markers" / "fmripost_aroma" / "sub-002.txt"),
                                "steps": [{"command": ["echo", "sub-002"]}],
                            },
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            manifest_path = tmp_root / "run-manifest.yaml"
            manifest_path.write_text(
                "\n".join(
                    [
                        "dataset:",
                        "  root: /tmp/dataset",
                        "  derivative_root: /tmp/derivatives",
                        "  derivative_name: deepprep-bold",
                        "batch:",
                        f"  path: {batch_path}",
                        "execution:",
                        "  mode: slurm",
                        "  dry_run: false",
                        f"  output_dir: {tmp_root / 'outputs'}",
                        f"  work_dir: {tmp_root / 'work'}",
                        "outputs:",
                        f"  runtime_plan: {plan_path}",
                        f"  command_script: {tmp_root / 'run.sh'}",
                        "tool:",
                        "  options: {}",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            unit_marker_path = tmp_root / "sub-002.marker"

            with mock.patch.object(runner_module, "execute_runtime_plan_unit", return_value=0) as execute_mock:
                exit_code = runner_module.main(
                    [
                        "--run-manifest",
                        str(manifest_path),
                        "--plan-path",
                        str(plan_path),
                        "--unit-id",
                        "sub-002",
                        "--marker",
                        str(unit_marker_path),
                    ]
                )
            prep_marker_text = prep_marker_path.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.run_mock.assert_called_once_with(
            ["bash", "-lc", "echo prep"], cwd=runner_module.WORKSPACE_ROOT, check=False, env=None,
        )
        execute_mock.assert_called_once()
        self.assertEqual(prep_marker_text, "steps=1\n")

    def test_run_fmripost_aroma_script_prepare_container_only_writes_marker(self) -> None:
        module_path = WORKSPACE_ROOT / "pipelines" / "preprocess-bids" / "scripts" / "run_fmripost_aroma.py"
        module_spec = importlib.util.spec_from_file_location("run_fmripost_aroma_test_module_prepare_only", module_path)
        assert module_spec is not None
        assert module_spec.loader is not None
        runner_module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(runner_module)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            batch_path = tmp_root / "batch.tsv"
            batch_path.write_text("subject_id\tsession_id\ttask_id\trun_id\nsub-006\tses-01\ttask-rest\trun-01\n", encoding="utf-8")
            marker_path = tmp_root / "container-ready.txt"
            plan_path = tmp_root / "plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "container_prep": {"marker_path": str(marker_path), "command": ["bash", "-lc", "echo prep"]},
                        "steps": [{"command": ["echo", "sub-006"]}],
                        "units": [{"unit_id": "sub-006", "step_count": 1, "marker_path": str(tmp_root / "sub-006.txt"), "steps": []}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            manifest_path = tmp_root / "run-manifest.yaml"
            manifest_path.write_text(
                "\n".join(
                    [
                        "dataset:",
                        "  root: /tmp/dataset",
                        "  derivative_root: /tmp/derivatives",
                        "  derivative_name: deepprep-bold",
                        "batch:",
                        f"  path: {batch_path}",
                        "execution:",
                        "  mode: slurm",
                        "  dry_run: false",
                        f"  output_dir: {tmp_root / 'outputs'}",
                        f"  work_dir: {tmp_root / 'work'}",
                        "outputs:",
                        f"  runtime_plan: {plan_path}",
                        f"  command_script: {tmp_root / 'run.sh'}",
                        "tool:",
                        "  options: {}",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            exit_code = runner_module.main(
                [
                    "--run-manifest",
                    str(manifest_path),
                    "--plan-path",
                    str(plan_path),
                    "--prepare-container-only",
                    "--marker",
                    str(marker_path),
                ]
            )
            prep_marker_text = marker_path.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.run_mock.assert_called_once()
        self.assertEqual(prep_marker_text, "steps=1\n")

    def test_run_bids_analysis_script_prepares_container_before_selected_unit(self) -> None:
        module_path = WORKSPACE_ROOT / "pipelines" / "analysis-bids" / "scripts" / "run_bids_analysis.py"
        module_spec = importlib.util.spec_from_file_location("run_bids_analysis_test_module_container_prep", module_path)
        assert module_spec is not None
        assert module_spec.loader is not None
        runner_module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(runner_module)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            batch_path = tmp_root / "batch.tsv"
            batch_path.write_text("subject_id\tsession_id\ttask_id\trun_id\nsub-002\tses-01\ttask-rest\trun-01\n", encoding="utf-8")
            prep_marker_path = tmp_root / "outputs" / "runtime-plan-markers" / "feat" / "_container-ready.txt"
            plan_path = tmp_root / "plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "container_prep": {
                            "marker_path": str(prep_marker_path),
                            "command": ["bash", "-lc", "echo prep"],
                        },
                        "steps": [{"command": ["echo", "sub-002"]}],
                        "units": [
                            {
                                "unit_id": "sub-002",
                                "step_count": 1,
                                "marker_path": str(tmp_root / "outputs" / "runtime-plan-markers" / "feat" / "sub-002.txt"),
                                "steps": [{"command": ["echo", "sub-002"]}],
                            },
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            manifest_path = tmp_root / "run-manifest.yaml"
            manifest_path.write_text(
                "\n".join(
                    [
                        "dataset:",
                        "  root: /tmp/dataset",
                        "  derivative_root: /tmp/derivatives",
                        "batch:",
                        f"  path: {batch_path}",
                        "execution:",
                        "  mode: slurm",
                        "  dry_run: false",
                        f"  output_dir: {tmp_root / 'outputs'}",
                        f"  work_dir: {tmp_root / 'work'}",
                        "outputs:",
                        f"  runtime_plan: {plan_path}",
                        f"  command_script: {tmp_root / 'run.sh'}",
                        "tool:",
                        "  options: {}",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            unit_marker_path = tmp_root / "sub-002.marker"

            with mock.patch.object(runner_module, "execute_runtime_plan_unit", return_value=0) as execute_mock:
                exit_code = runner_module.main(
                    [
                        "--run-manifest",
                        str(manifest_path),
                        "--plan-path",
                        str(plan_path),
                        "--unit-id",
                        "sub-002",
                        "--marker",
                        str(unit_marker_path),
                    ]
                )
            prep_marker_text = prep_marker_path.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.run_mock.assert_called_once_with(
            ["bash", "-lc", "echo prep"], cwd=runner_module.WORKSPACE_ROOT, check=False, env=None,
        )
        execute_mock.assert_called_once()
        self.assertEqual(prep_marker_text, "steps=1\n")

    def test_run_bids_analysis_script_prepare_container_only_writes_marker(self) -> None:
        module_path = WORKSPACE_ROOT / "pipelines" / "analysis-bids" / "scripts" / "run_bids_analysis.py"
        module_spec = importlib.util.spec_from_file_location("run_bids_analysis_test_module_prepare_only", module_path)
        assert module_spec is not None
        assert module_spec.loader is not None
        runner_module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(runner_module)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            batch_path = tmp_root / "batch.tsv"
            batch_path.write_text("subject_id\tsession_id\ttask_id\trun_id\nsub-006\tses-01\ttask-rest\trun-01\n", encoding="utf-8")
            marker_path = tmp_root / "container-ready.txt"
            plan_path = tmp_root / "plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "container_prep": {"marker_path": str(marker_path), "command": ["bash", "-lc", "echo prep"]},
                        "steps": [{"command": ["echo", "sub-006"]}],
                        "units": [{"unit_id": "sub-006", "step_count": 1, "marker_path": str(tmp_root / "sub-006.txt"), "steps": []}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            manifest_path = tmp_root / "run-manifest.yaml"
            manifest_path.write_text(
                "\n".join(
                    [
                        "dataset:",
                        "  root: /tmp/dataset",
                        "  derivative_root: /tmp/derivatives",
                        "batch:",
                        f"  path: {batch_path}",
                        "execution:",
                        "  mode: slurm",
                        "  dry_run: false",
                        f"  output_dir: {tmp_root / 'outputs'}",
                        f"  work_dir: {tmp_root / 'work'}",
                        "outputs:",
                        f"  runtime_plan: {plan_path}",
                        f"  command_script: {tmp_root / 'run.sh'}",
                        "tool:",
                        "  options: {}",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            exit_code = runner_module.main(
                [
                    "--run-manifest",
                    str(manifest_path),
                    "--plan-path",
                    str(plan_path),
                    "--prepare-container-only",
                    "--marker",
                    str(marker_path),
                ]
            )
            prep_marker_text = marker_path.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.run_mock.assert_called_once()
        self.assertEqual(prep_marker_text, "steps=1\n")

    def test_run_fmripost_aroma_script_does_not_mark_a_late_report_failure_complete(self) -> None:
        module_path = WORKSPACE_ROOT / "pipelines" / "preprocess-bids" / "scripts" / "run_fmripost_aroma.py"
        module_spec = importlib.util.spec_from_file_location("run_fmripost_aroma_test_module_success_markers", module_path)
        assert module_spec is not None
        assert module_spec.loader is not None
        runner_module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(runner_module)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            batch_path = tmp_root / "batch.tsv"
            batch_path.write_text("subject_id\tsession_id\ttask_id\trun_id\nsub-007\tses-01\ttask-rest\trun-01\n", encoding="utf-8")
            plan_path = tmp_root / "plan.json"
            unit_marker_path = tmp_root / "outputs" / "runtime-plan-markers" / "fmripost_aroma" / "sub-007.txt"
            plan_path.write_text(
                json.dumps(
                    {
                        "steps": [
                            {
                                "command": [
                                    "apptainer",
                                    "run",
                                    "docker://nipreps/fmripost-aroma:0.0.12",
                                    "/data",
                                    "/out",
                                    "participant",
                                ],
                                "success_markers": ["fMRIPost-AROMA finished successfully!"],
                            }
                        ],
                        "units": [
                            {
                                "unit_id": "sub-007",
                                "step_count": 1,
                                "marker_path": str(unit_marker_path),
                                "steps": [
                                    {
                                        "command": [
                                            "apptainer",
                                            "run",
                                            "docker://nipreps/fmripost-aroma:0.0.12",
                                            "/data",
                                            "/out",
                                            "participant",
                                        ],
                                        "success_markers": ["fMRIPost-AROMA finished successfully!"],
                                    }
                                ],
                            }
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            manifest_path = tmp_root / "run-manifest.yaml"
            manifest_path.write_text(
                "\n".join(
                    [
                        "dataset:",
                        "  root: /tmp/dataset",
                        "  derivative_root: /tmp/derivatives",
                        "  derivative_name: deepprep-bold",
                        "batch:",
                        f"  path: {batch_path}",
                        "execution:",
                        "  mode: slurm",
                        "  dry_run: false",
                        f"  output_dir: {tmp_root / 'outputs'}",
                        f"  work_dir: {tmp_root / 'work'}",
                        "outputs:",
                        f"  runtime_plan: {plan_path}",
                        f"  command_script: {tmp_root / 'run.sh'}",
                        "tool:",
                        "  options: {}",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            # fMRIPost-AROMA 0.0.12 logs workflow success before generating reports.
            log = "fMRIPost-AROMA finished successfully!\nReport generation failed\n"
            process = self.popen_mock.return_value
            process.stdout = io.StringIO(log)
            process.wait.side_effect = [subprocess.TimeoutExpired("apptainer", 10), 17]
            self.run_mock.side_effect = lambda args, **kwargs: subprocess.CompletedProcess(args, 17, stderr=log)
            exit_code = runner_module.main(
                [
                    "--run-manifest",
                    str(manifest_path),
                    "--plan-path",
                    str(plan_path),
                    "--unit-id",
                    "sub-007",
                    "--marker",
                    str(unit_marker_path),
                ]
            )

            self.assertEqual(exit_code, 17)
            self.assertFalse(unit_marker_path.exists())
            self.popen_mock.assert_not_called()
            self.run_mock.assert_called_once()

    def test_run_fmripost_aroma_script_rejects_local_plan_only_for_remote_slurm_paths(self) -> None:
        module_path = WORKSPACE_ROOT / "pipelines" / "preprocess-bids" / "scripts" / "run_fmripost_aroma.py"
        module_spec = importlib.util.spec_from_file_location("run_fmripost_aroma_test_module_remote_plan_validation", module_path)
        assert module_spec is not None
        assert module_spec.loader is not None
        runner_module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(runner_module)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            batch_path = tmp_root / "batch.tsv"
            batch_path.write_text("subject_id\tsession_id\ttask_id\trun_id\nsub-001\tses-01\ttask-rest\trun-01\n", encoding="utf-8")
            manifest_path = tmp_root / "run-manifest.yaml"
            manifest_path.write_text(
                "\n".join(
                    [
                        "dataset:",
                        "  root: /tmp/dataset",
                        "  derivative_root: /tmp/derivatives",
                        "  derivative_name: deepprep-bold",
                        "batch:",
                        f"  path: {batch_path}",
                        "execution:",
                        "  mode: slurm",
                        "  dry_run: true",
                        "  output_dir: /scratch/example/research-platform/artifacts/run-001/outputs",
                        "  work_dir: /scratch/example/research-platform/artifacts/run-001/work",
                        "outputs:",
                        "  runtime_plan: /scratch/example/research-platform/artifacts/run-001/outputs/fmripost-aroma-plan.json",
                        "  command_script: /scratch/example/research-platform/artifacts/run-001/outputs/run-fmripost-aroma.sh",
                        "tool:",
                        "  options: {}",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            with (
                mock.patch.object(runner_module, "WORKSPACE_ROOT", tmp_root),
                mock.patch.object(runner_module, "_load_or_build_plan") as build_plan_mock,
            ):
                with self.assertRaises(SystemExit) as exc:
                    runner_module.main(["--run-manifest", str(manifest_path), "--plan-only"])

        self.assertIn("This manifest is planned for remote/SLURM execution", str(exc.exception))
        self.assertIn("rp run plan preprocess bids", str(exc.exception))
        build_plan_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
