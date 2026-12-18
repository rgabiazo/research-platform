"""Direct runtime control writers use the same safety rules as managed planning."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "src"))
sys.path.insert(0, str(PACKAGE.parent / "research-core/src"))

from research_platform.neuro import deepprep, fmripost_aroma
from research_platform.neuro._runtime_controls import pending_controls
from research_platform.neuro._runtime_files import reserve_targets
from research_platform.neuro.fsl import feat


class RuntimeControlTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.plan = {"steps": [{"command": ("tool", "two words", "a'b"), "env": {"X": "a b"}}]}

    def test_control_direct_text_mode_and_exact_repeat(self):
        for tool in (deepprep, fmripost_aroma, feat):
            for script in (True, False):
                with self.subTest(tool=tool, script=script):
                    path = self.root / tool.__name__ / str(script)
                    write = tool.write_command_script if script else tool.write_runtime_plan
                    self.assertEqual(write(self.plan, path), path)
                    if script:
                        self.assertEqual(path.read_text(), "#!/usr/bin/env bash\nset -euo pipefail\n\n"
                                         "env X='a b' tool 'two words' 'a'\"'\"'b'\n")
                    else:
                        self.assertEqual(path.read_text(), json.dumps(self.plan, indent=2) + "\n")
                    self.assertEqual(path.stat().st_mode & 0o777, 0o700 if script else 0o600)
                    before = path.stat()
                    write(self.plan, path)
                    self.assertEqual(path.stat().st_ctime_ns, before.st_ctime_ns)
                    if script:
                        path.chmod(0o600)
                        with self.assertRaises(ValueError):
                            write(self.plan, path)
                        self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_preview_keeps_explicit_host_overrides_on_their_own_commands(self):
        import shlex

        for tool in (deepprep, fmripost_aroma, feat):
            path = self.root / tool.__name__
            prep = {"command": ["prepare"], "env": {"EMPTY": "", "OPT": " a'b "}}
            tool.write_command_script(self.plan | {"container_prep": prep}, path)
            prep_line, step_line = path.read_text().splitlines()[-2:]
            self.assertEqual(shlex.split(prep_line), ["env", "EMPTY=", "OPT= a'b ", "prepare"])
            self.assertEqual(shlex.split(step_line), ["env", "X=a b", "tool", "two words", "a'b"])
            bad = {"command": ["bad"], "env": {"-i": "x"}}
            for invalid in ({"steps": [bad]}, {"container_prep": bad}):
                with self.subTest(tool=tool, invalid=invalid), self.assertRaises(ValueError):
                    tool.write_command_script(self.plan | invalid, path.with_suffix(".invalid"))

    def test_direct_preview_validates_step_and_preparation_commands(self):
        for tool in (deepprep, fmripost_aroma, feat):
            for field in ("steps", "container_prep"):
                for i, command in enumerate(([], ["  "], "tool", ["tool", 1], ["tool", "x\0"])):
                    step = {"command": command}
                    plan = self.plan | {field: [step] if field == "steps" else step}
                    path = self.root / tool.__name__ / f"{field}-{i}"
                    with self.subTest(tool=tool, field=field, command=command), self.assertRaises(ValueError):
                        tool.write_command_script(plan, path)
        with self.assertRaises(ValueError):
            feat.write_command_script({"steps": [{"env": {"X\nY": "value"}, "command": ["feat"]}]}, self.root / "env")
        self.assertFalse(list(self.root.iterdir()))

    def test_direct_preview_preserves_empty_plan_diagnostics_and_quoted_preparation(self):
        header = b"#!/usr/bin/env bash\nset -euo pipefail\n\n"
        for tool, label in ((feat, "FEAT runs"), (deepprep, "DeepPrep units"),
                            (fmripost_aroma, "derivative-backed runs")):
            for index, plan in enumerate(({}, {"steps": []}, {"steps": ()})):
                with self.subTest(tool=tool, plan=plan):
                    path = self.root / tool.__name__ / str(index)
                    tool.write_command_script(plan, path)
                    self.assertEqual(path.read_bytes(), header + f"printf 'No {label} were selected.\\n' >&2\nexit 1\n".encode())
            path = self.root / tool.__name__ / "prep"
            tool.write_command_script({"container_prep": {"command": ["prep"]}}, path)
            self.assertEqual(path.read_bytes(), header + b"prep\n")
        preview = self.root / "preview"
        feat.write_command_script(self.plan | {"container_prep": {"command": ("prep", "a b")}}, preview)
        self.assertIn("\nprep 'a b'\nenv X='a b' ", preview.read_text())

    def test_preview_reports_first_invalid_field_in_command_order(self):
        bad_env = {"command": ["tool"], "env": {"-i": "x"}}
        bad_step = {"command": []}
        plan_path = self.root / "plan.json"
        script_path = self.root / "run.sh"
        cases = (
            ({"container_prep": bad_env, "steps": "invalid"}, "Use shell variable names for container_prep.env."),
            ({"container_prep": bad_env, "steps": [bad_step]}, "Use shell variable names for container_prep.env."),
            ({"steps": [bad_env, bad_step]}, "Use shell variable names for steps[0].env."),
            ({"steps": [self.plan["steps"][0], "invalid"]}, "Runtime plan steps[1] must be an object."),
            ({"container_prep": {"command": ["prepare"]}, "steps": {}},
             "Runtime plan steps must be a sequence of objects."),
        )
        for fields, expected in cases:
            plan = {"tool": "feat", "plan_path": str(plan_path), "command_script": str(script_path)} | fields
            with self.subTest(fields=fields):
                for preview in (lambda: feat.write_command_script(plan, script_path), lambda: pending_controls(plan)):
                    with self.assertRaises(ValueError) as error:
                        preview()
                    self.assertEqual(str(error.exception), expected)
                self.assertNotIn("command_script_sha256", plan)
        self.assertFalse(list(self.root.iterdir()))

    def test_pending_controls_preserves_exact_bytes_and_pair_reuse(self):
        plan_path = self.root / "plan.json"
        script_path = self.root / "run.sh"
        plan = {
            "tool": "feat", "plan_path": str(plan_path), "command_script": str(script_path),
            "container_prep": {"command": ("prep", "a b"), "env": {"Z": "", "A": "café"}},
            "steps": ({"command": ["tool", "a'b"], "env": {}}, {"command": ["last", ""]}),
        }
        preview = ("#!/usr/bin/env bash\nset -euo pipefail\n\n"
                   "env A='café' Z='' prep 'a b'\ntool 'a'\"'\"'b'\nlast ''\n").encode()
        unsigned = pending_controls(plan, bind_preview=False)
        self.assertNotIn("command_script_sha256", plan)
        self.assertEqual(unsigned[plan_path], ((json.dumps(plan, indent=2) + "\n").encode(), 0o600))
        pending = pending_controls(plan)
        self.assertEqual(plan["command_script_sha256"], sha256(preview).hexdigest())
        encoded = (json.dumps(plan, indent=2) + "\n").encode()
        self.assertEqual(list(pending.items()), [(script_path, (preview, 0o700)), (plan_path, (encoded, 0o600))])
        self.assertFalse(list(self.root.iterdir()))

        feat.write_command_script(plan, script_path)
        with self.assertRaisesRegex(ValueError, "Incomplete runtime controls"):
            pending_controls(plan)
        self.assertFalse(plan_path.exists())
        feat.write_runtime_plan(plan, plan_path)
        self.assertEqual(script_path.read_bytes(), preview)
        self.assertEqual(plan_path.read_bytes(), encoded)
        self.assertEqual(pending_controls(plan), {})
        plan_path.write_bytes(encoded + b" ")
        with self.assertRaisesRegex(ValueError, "Choose a fresh runtime control path"):
            pending_controls(plan)
        self.assertEqual(plan_path.read_bytes(), encoded + b" ")
        self.assertEqual(script_path.read_bytes(), preview)

    def test_plan_writers_reject_nonfinite_json_before_publication(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            plan = self.plan | {"metadata": {"value": value}}
            for tool in (deepprep, fmripost_aroma, feat):
                with self.subTest(value=value, tool=tool), self.assertRaisesRegex(ValueError, "Out of range float"):
                    tool.write_runtime_plan(plan, self.root / "plan.json")
        self.assertFalse(list(self.root.iterdir()))

    def test_direct_writers_protect_roots_and_nested_steps_without_unit_ids(self):
        for write in (deepprep.write_runtime_plan, fmripost_aroma.write_command_script):
            root = self.root / write.__name__
            step = {
                "bold_path": str(root / "bold.nii"), "output_dir": str(root / "out"),
                "expected_products": ["result.nii"], "command": ["tool"],
            }
            plan = self.plan | {
                "raw_bids_root": str(root / "raw"), "derivative_root": str(root / "derivatives"),
                "units": [{"steps": [step]}],
            }
            for name in ("raw", "derivatives", "bold.nii", "out/result.nii"):
                with self.subTest(write=write, name=name), self.assertRaises(ValueError):
                    write(plan, root / name)
            self.assertFalse(root.exists())
            write(plan, root / "safe")

    def test_control_direct_rejects_existing_files_links_and_redirection(self):
        target = self.root / "control"
        link = self.root / "alias"
        link.symlink_to(target)
        hard = self.root / "hard"
        parent = self.root / "linked"
        parent.symlink_to(self.root)
        for tool in (deepprep, fmripost_aroma, feat):
            for write in (tool.write_runtime_plan, tool.write_command_script):
                target.write_text("keep")
                for path in (target, link, parent / "other", self.root / "missing/../other"):
                    with self.subTest(tool=tool, write=write, path=path), self.assertRaises(ValueError):
                        write(self.plan, path)
                self.assertEqual(target.read_text(), "keep")
                hard.hardlink_to(target)
                with self.assertRaises(ValueError):
                    write(self.plan, hard)
                hard.unlink()
                plan = self.plan | {"plan_path": str(self.root / "one"), "command_script": str(self.root / "two")}
                with self.assertRaises(ValueError):
                    write(plan, self.root / "third")
        self.assertFalse((self.root / "other").exists())

    def test_control_direct_respects_declared_siblings_and_product_roles(self):
        for a, b in (("café", "CAFE\u0301"), ("café", "caf\udcc3\udca9"), ("same", "same"), ("file", "file/child")):
            plan = {"plan_path": str(self.root / a), "command_script": str(self.root / b)}
            with self.subTest(a=a), self.assertRaises(ValueError):
                feat.write_runtime_plan(plan, plan["plan_path"])
        step = {"command": ["tool"], "output_dir": str(self.root), "expected_products": ["func/file.nii"]}
        with self.assertRaises(ValueError):
            deepprep.write_command_script({"steps": [step]}, self.root / "func/file.nii")
        self.assertFalse(list(self.root.iterdir()))

    def test_reserve_targets_checks_caseless_directories_and_input_aliases(self):
        for left, right in (("Straße", "STRASSE"), ("α\u0345\u0300", "α\u0300\u0345")):
            target = self.root / left
            alias = self.root / right
            with self.subTest(left=left, right=right):
                with self.assertRaisesRegex(ValueError, "Directory collision"):
                    reserve_targets(files=[target], results=[], roots=[alias])
                reserved = reserve_targets(files=[], results=[target], roots=[])
                with self.assertRaisesRegex(ValueError, "Input collision"):
                    reserved.check_inputs([alias / "child"])
        self.assertFalse(list(self.root.iterdir()))

        target = self.root / "control"
        target.write_text("keep")
        alias = self.root / "input"
        alias.symlink_to(target)
        reserved = reserve_targets(files=[target], results=[], roots=[])
        with self.assertRaisesRegex(ValueError, "aliases a runtime output"):
            reserved.check_inputs([alias])
        alias.unlink()
        alias.hardlink_to(target)
        with self.assertRaisesRegex(ValueError, "extra hard links"):
            reserve_targets(files=[target], results=[], roots=[])
        self.assertEqual(target.read_text(), "keep")

    def test_reserve_targets_recognizes_darwin_path_prefix_aliases(self):
        # Duplicate targets are checked before any filesystem inspection.
        with patch.object(sys, "platform", "darwin"):
            for prefix in ("tmp", "var"):
                target = Path("/private") / prefix / "control"
                alias = Path("/") / prefix / "control"
                with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, "Output collision"):
                    reserve_targets(files=[target], results=[alias], roots=[])

    def test_control_direct_reserves_declared_directories_and_markers(self):
        plan = self.plan | {"output_root": str(self.root / "out"), "unit_marker_root": str(self.root / "markers")}
        for path in ("out", "markers/_container-ready.txt"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                deepprep.write_runtime_plan(plan, self.root / path)
        self.assertFalse(list(self.root.iterdir()))

    def test_aroma_direct_plan_and_preview_remain_reusable(self):
        raw = self.root / "raw"
        derivative = self.root / "derivative"
        for root, suffix in ((raw, ""), (derivative, "_space-MNI152NLin6Asym_res-2_desc-preproc")):
            folder = root / "sub-A/func"
            folder.mkdir(parents=True)
            (folder / f"sub-A_task-rest{suffix}_bold.nii.gz").touch()
        settings = dict(
            raw_bids_root=raw, derivative_root=derivative, derivative_name="fmriprep",
            batch_rows=[{"subject_id": "sub-A"}], output_root=self.root / "outputs",
            work_root=self.root / "work", templateflow_home=self.root / "templates",
            plan_path=self.root / "plan.json", command_script_path=self.root / "run.sh",
        )
        plan = fmripost_aroma.build_batch_runtime_plan(**settings)
        fmripost_aroma.write_runtime_plan(plan, settings["plan_path"])
        fmripost_aroma.write_command_script(plan, settings["command_script_path"])
        self.assertEqual(fmripost_aroma.build_batch_runtime_plan(**settings), plan)
