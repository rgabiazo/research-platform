from __future__ import annotations

import io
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


def _runner_plan(root, tool, commands, *, prepare=False):
    output = root / "outputs"
    markers = output / "runtime-plan-markers" / tool
    steps = [{"unit_id": name, "command": command} for name, command in commands.items()]
    plan = {
        "tool": tool, "output_root": str(output), "plan_path": str(root / "plan.json"),
        "command_script": str(root / "run.sh"), "steps": steps,
        "units": [
            {"unit_id": name, "step_count": 1, "marker_path": str(markers / f"{name}.txt"), "steps": [step]}
            for name, step in zip(commands, steps)
        ],
    }
    if prepare:
        plan["container_prep"] = {
            "command": ["bash", "-lc", "echo prep"], "marker_path": str(markers / "_container-ready.txt"),
        }
    return plan


class RuntimePlanTests(unittest.TestCase):
    def test_workflow_paths_require_exact_siblings_of_the_work_directory(self):
        from research_platform.core.runtime_plan import managed_workflow_paths

        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        root = base / "a study #trial/runs/example"
        expected = root / "run-manifest.yaml", root / "outputs"
        with mock.patch.object(Path, "cwd", return_value=root / "work"):
            for absolute in (False, True):
                paths = [str(p if absolute else p.relative_to(base)) for p in expected]
                config = dict(zip(("run_manifest", "run_output_root"), paths))
                self.assertEqual(managed_workflow_paths(base, config), expected)
                for key in config:
                    with self.assertRaises(ValueError):
                        managed_workflow_paths(base, config | {key: config[key].split(" #")[0]})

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

    def test_preparation_requires_confirmed_process_before_writing_marker(self):
        from research_platform.core.runtime_plan import _prepare_runtime_container

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        plan = _runner_plan(root, "example", {"A": ["first"]}, prepare=True)
        prep = plan["container_prep"]
        prep.update(command=["prep"], env={"CHECK": "  kept  "})
        for args, status in ((["other"], 0), (["prep"], False), (["prep"], 256), (["prep"], None)):
            self.run_mock.reset_mock()
            self.run_mock.side_effect = [subprocess.CompletedProcess(args, status)]
            with self.subTest(args=args, status=status), mock.patch("sys.stderr", new_callable=io.StringIO):
                code = _prepare_runtime_container(plan, cwd=root)
                self.assertIn(code, range(1, 256))
                self.assertFalse(Path(prep["marker_path"]).exists())
                self.run_mock.assert_called_once()
                self.assertEqual(self.run_mock.call_args.kwargs["env"]["CHECK"], "  kept  ")


if __name__ == "__main__":
    unittest.main()
