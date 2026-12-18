from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from research_platform.core.runtime_plan import (
    _prepare_runtime_container, execute_runtime_plan, execute_runtime_plan_unit, find_runtime_plan_unit,
    iter_runtime_preview_steps, load_runtime_plan, runtime_path_key, runtime_plan_bytes, runtime_plan_unit_ids,
)


class RuntimePlanIdentityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = self.root / "plan.json"
        self.run = self.enterContext(mock.patch("subprocess.run"))
        self.run.side_effect = lambda args, **kw: subprocess.CompletedProcess(args, 0)
        self.enterContext(mock.patch("subprocess.Popen"))

    def plan(self, *, output=None):
        output = output or self.root
        markers = output / "runtime-plan-markers" / "example"
        steps = [
            {"unit_id": name, "command": [command, "λ", ""], "env": {"K": " "}, "row": [1, None]}
            for name, command in (("A+", "first"), ("_B", "other"), ("A+", "second"))
        ]
        units = []
        for name in ("_B", "A+"):
            group = [deepcopy(step) for step in steps if step["unit_id"] == name]
            units.append({"unit_id": name, "marker_path": str(markers / f"{name}.txt"),
                          "steps": group, "step_count": len(group)})
        return {
            "tool": "example", "output_root": str(output), "unit_marker_root": str(markers),
            "command_script": str(self.root / "commands.sh"), "plan_path": str(self.path),
            "container_prep": {"command": ["prepare"], "marker_path": str(markers / "_container-ready.txt")},
            "steps": steps, "units": units,
        }

    def test_preview_steps_return_explicit_process_values_in_order(self):
        env = {"X": "", "-i": "a b"}
        plan = {"container_prep": {"command": ["prepare"], "env": env}, "steps": (
            {"command": ("first", "λ", ""), "env": {}}, {"command": ["second"]},
        )}
        checked = list(iter_runtime_preview_steps(plan))
        self.assertEqual(checked, [
            ("container_prep", ("prepare",), env),
            ("steps[0]", ("first", "λ", ""), {}),
            ("steps[1]", ("second",), None),
        ])
        checked[0][2].clear()
        self.assertEqual(env, {"X": "", "-i": "a b"})
        for empty in ({}, {"container_prep": None}, {"steps": ()}):
            self.assertEqual(list(iter_runtime_preview_steps(empty)), [])
        self.assertEqual(list(iter_runtime_preview_steps({"container_prep": {"command": ["prep"]}})),
                         [("container_prep", ("prep",), None)])
        self.run.assert_not_called()

    def test_preview_steps_check_only_as_requested(self):
        prep = {"command": ["prepare"]}
        for value in (None, {}, "tool", b"tool", bytearray(b"tool")):
            checked = iter_runtime_preview_steps({"container_prep": prep, "steps": value})
            self.assertEqual(next(checked), ("container_prep", ("prepare",), None))
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "steps must be a sequence"):
                next(checked)
        steps = iter_runtime_preview_steps({"steps": [{"command": ["first"]}, {"command": [""]}]})
        self.assertEqual(next(steps), ("steps[0]", ("first",), None))
        with self.assertRaisesRegex(ValueError, r"steps\[1\]\.command"):
            next(steps)
        self.run.assert_not_called()

    def test_runtime_plan_bytes_encode_partial_plans_in_input_order(self):
        self.assertEqual(runtime_plan_bytes({"z": ("é", ""), "a": -0.0}),
                         b'{\n  "z": [\n    "\\u00e9",\n    ""\n  ],\n  "a": -0.0\n}\n')
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                runtime_plan_bytes({"z": [value]})

    def test_runtime_path_key_compares_spelling_and_retains_path_structure(self):
        key = runtime_path_key(Path("Straße/CAFE\u0301"))
        self.assertEqual(key, Path("strasse/cafe\u0301"))
        self.assertEqual(key, runtime_path_key(Path("STRASSE/caf\udcc3\udca9")))
        self.assertEqual(runtime_path_key(Path("α\u0345\u0300")), runtime_path_key(Path("α\u0300\u0345")))
        self.assertEqual(runtime_path_key(Path("A/../B")), Path("a/../b"))
        target = self.root / "control"
        target.touch()
        alias = self.root / "alias"
        alias.symlink_to(target)
        self.assertNotEqual(runtime_path_key(target), runtime_path_key(alias))

    def test_interleaved_steps_keep_unit_order_and_exact_values(self):
        plan = self.plan()
        plan["steps"][0]["env"]["K"] = "${LITERAL}"
        plan["units"][1]["steps"][0] = dict(reversed(plan["steps"][0].items()))
        self.path.write_text(json.dumps(plan))
        loaded = load_runtime_plan(self.path)
        self.assertEqual(loaded, plan)
        self.assertEqual(runtime_plan_unit_ids(loaded), ["_B", "A+"])
        self.assertEqual(execute_runtime_plan_unit(loaded, "A+", cwd=self.root), 0)
        self.assertEqual([c.args[0][0] for c in self.run.call_args_list], ["first", "second"])

    def test_any_disagreement_blocks_lookup_and_launch_even_in_another_unit(self):
        changes = {
            "no units": lambda p: p.pop("units"),
            "no steps": lambda p: p.pop("steps"),
            "no plan path": lambda p: p.pop("plan_path"),
            "no script": lambda p: p.pop("command_script"),
            "missing step": lambda p: p["steps"].pop(),
            "missing unit": lambda p: p["units"].pop(),
            "no step ID": lambda p: p["steps"][0].pop("unit_id"),
            "reordered steps": lambda p: p["units"][1]["steps"].reverse(),
            "missing count": lambda p: p["units"][0].pop("step_count"),
            "different command": lambda p: p["units"][1]["steps"][0].update(command=["other"]),
            "different environment": lambda p: p["units"][1]["steps"][0]["env"].clear(),
            "different ID": lambda p: p["steps"][2].update(unit_id="A"),
            "bool": lambda p: p["steps"][1].update(row=[True, None]),
            "float": lambda p: p["steps"][1].update(row=[1.0, None]),
            "unsafe tool": lambda p: p.update(tool="../example"),
            "no output root": lambda p: p.pop("output_root"),
            "wrong root": lambda p: p.update(unit_marker_root=p["output_root"]),
            "marker collision": lambda p: p["units"][0].update(marker_path=p["units"][1]["marker_path"]),
            "script collision": lambda p: p.update(command_script=p["units"][0]["marker_path"]),
            "alias": lambda p: p["units"][1].update(marker_path=p["unit_marker_root"] + "/../example/A+.txt"),
            "no prep marker": lambda p: p["container_prep"].pop("marker_path"),
            "empty prep argv": lambda p: p["container_prep"].update(command=[]),
            "prep collision": lambda p: p["container_prep"].update(marker_path=p["units"][0]["marker_path"]),
            "invalid prep": lambda p: p.update(container_prep=False),
        }
        for problem, change in changes.items():
            with self.subTest(problem=problem):
                plan = self.plan()
                change(plan)
                with self.assertRaises(ValueError):
                    find_runtime_plan_unit(plan, "_B")
                with self.assertRaises(ValueError):
                    execute_runtime_plan_unit(plan, "_B", cwd=self.root)
        self.run.assert_not_called()

    def test_plan_script_and_markers_require_separate_files(self):
        plan = self.plan()
        markers = Path(plan["unit_marker_root"])
        for field, other in (("plan_path", "command_script"), ("command_script", "plan_path")):
            for path in (
                self.root, markers.parent, markers, markers / "A+.txt",
                markers / "a+.TXT" / "nested" / "file", markers / "_Container-ready.txt" / "file",
                Path(plan[other]), Path(plan[other].upper()) / "nested",
            ):
                with self.subTest(field=field, path=path), self.assertRaises(ValueError):
                    execute_runtime_plan_unit(plan | {field: str(path)}, "_B", cwd=self.root)
        self.run.assert_not_called()
        plan.update(
            plan_path=str(markers / "A+.txt.json"),
            command_script=str(markers / "_container-ready.txt.d" / "script"),
        )
        self.assertEqual(execute_runtime_plan_unit(plan, "_B", cwd=self.root), 0)
        self.run.assert_called_once()

    def test_unicode_and_filesystem_byte_aliases_cannot_occupy_markers(self):
        plan = self.plan(output=self.root / "café")
        for spelling in ("CAFE\u0301", "caf\udcc3\udca9"):
            alias = self.root / spelling
            markers = alias / "runtime-plan-markers" / "example"
            for changes in (
                {"plan_path": str(markers / "_container-ready.txt" / "plan.json")},
                {"command_script": str(markers / "A+.txt")},
                {"plan_path": str(alias), "command_script": str(self.root / "café" / "run.sh")},
            ):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    execute_runtime_plan_unit(plan | changes, "_B", cwd=self.root)
            with self.subTest(output=spelling), self.assertRaises(ValueError):
                runtime_plan_unit_ids(self.plan(output=alias) | {"command_script": str(self.root / "café")})
        self.run.assert_not_called()

        plan["command_script"] = str(self.root / "cafe\u0301s" / "run.sh")
        self.path.write_text(json.dumps(plan))
        self.assertEqual(load_runtime_plan(self.path), plan)

    def test_combining_marks_must_be_ordered_before_case_folding(self):
        plan = self.plan(output=self.root / "\u03b1\u0301\u0345")
        alias = self.root / "\u03b1\u0345\u0301"
        plan["plan_path"] = str(alias / "runtime-plan-markers" / "example" / "_container-ready.txt" / "plan.json")
        with self.assertRaises(ValueError):
            runtime_plan_unit_ids(plan)

    def test_nested_plan_cannot_create_its_own_preparation_marker(self):
        plan = self.plan()
        path = Path(plan["container_prep"]["marker_path"]) / "plan.json"
        path.parent.mkdir(parents=True)
        plan["plan_path"] = str(path)
        path.write_text(json.dumps(plan))
        with self.assertRaises(ValueError):
            load_runtime_plan(path)
        with self.assertRaises(ValueError):
            _prepare_runtime_container(plan, cwd=self.root)
        self.run.assert_not_called()

    def test_partial_plan_cannot_run_as_an_unmarked_unit_or_prepare_a_container(self):
        plan = self.plan()
        unit = {"unit_id": "_B", "steps": plan["units"][0]["steps"]}
        with self.assertRaises(ValueError):
            execute_runtime_plan_unit({"units": [unit]}, "_B", cwd=self.root)
        with self.assertRaises(ValueError):
            execute_runtime_plan({"steps": plan["steps"]}, cwd=self.root)
        plan["units"][0].pop("steps")
        with self.assertRaises(ValueError):
            _prepare_runtime_container(plan, cwd=self.root)
        self.run.assert_not_called()

    def test_invalid_count_or_later_command_blocks_first_unit(self):
        for count in (True, "1", 1.0, 0, -1, 2):
            plan = self.plan()
            plan["units"][0]["step_count"] = count
            with self.subTest(count=count), self.assertRaises(ValueError):
                execute_runtime_plan_unit(plan, "_B", cwd=self.root)
        for bad in ({"command": []}, {"command": ["x", "\ud800"]}, {"env": {"BAD=": "x"}}):
            plan = self.plan()
            plan["steps"][-1].update(bad)
            plan["units"][-1]["steps"][-1].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                execute_runtime_plan_unit(plan, "_B", cwd=self.root)
        self.run.assert_not_called()

    def test_file_requires_complete_unambiguous_json(self):
        plan = self.plan()
        text = json.dumps(plan)
        for raw in (
            "[]", "{}", '{"units": [{"unit_id": "A"}]}',
            json.dumps(plan | {"units": []}), json.dumps(plan | {"tool": ".."}),
            text.replace('"unit_id":', '"unit_\\u0069d":"A", "unit_id":', 1),
            text.replace('"command":', '"command":[], "command":', 1),
            text.replace("null", "NaN"), text.replace("null", "1e900"),
        ):
            self.path.write_text(raw)
            with self.subTest(raw=raw[:90]), self.assertRaises(ValueError):
                load_runtime_plan(self.path)

    def test_generated_dispatch_checks_all_units_and_snapshots_commands_before_launch(self):
        plan = self.plan()
        plan["container_prep"] = None
        self.assertNotEqual(execute_runtime_plan(plan | {"units": [], "steps": []}, cwd=self.root), 0)
        with self.assertRaises(ValueError):
            execute_runtime_plan(plan | {"units": []}, cwd=self.root)
        invalid = deepcopy(plan)
        invalid["units"][-1]["steps"][-1]["command"].clear()
        with self.assertRaises(ValueError):
            execute_runtime_plan(invalid, cwd=self.root)
        self.run.assert_not_called()

        def run(args, **kwargs):
            plan["steps"][-1]["command"].clear()
            return subprocess.CompletedProcess(args, 0)

        self.run.side_effect = run
        self.assertEqual(execute_runtime_plan(plan, cwd=self.root), 0)
        self.assertEqual([c.args[0][0] for c in self.run.call_args_list], ["first", "other", "second"])
