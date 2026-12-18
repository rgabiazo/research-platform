"""Only synthetic batches reach the mocked preprocessing planners."""

from hashlib import sha256
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
for package in ("research-core", "research-neuro"):
    sys.path.insert(0, str(WORKSPACE_ROOT / "packages" / package / "src"))

from research_platform.neuro.deepprep.adapter import DeepPrepAdapter
from research_platform.neuro.fmripost_aroma.adapter import FmripostAromaAdapter


HEADER = "subject_id\tsession_id\ttask_id\trun_id\tlabel\n"
FIRST = "sub-001\t\ttask-study\trun-01\t  ${DUMMY_ID}  \n"
SECOND = FIRST.replace("001", "002")
ADAPTERS = (DeepPrepAdapter(), FmripostAromaAdapter())


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch.dict(os.environ, {"DUMMY_ID": "changed"}, clear=True))
        self.enterContext(mock.patch("subprocess.run", side_effect=AssertionError))
        self.enterContext(mock.patch("shutil.which", return_value=None))
        self.enterContext(mock.patch("research_platform.neuro.deepprep.command._resolve_fs_license_file"))
        self.deep = self.enterContext(mock.patch(
            "research_platform.neuro.deepprep.command._runtime_units_from_rows", side_effect=StopIteration
        ))
        self.aroma = self.enterContext(mock.patch(
            "research_platform.neuro.fmripost_aroma.adapter.build_batch_runtime_plan", side_effect=StopIteration
        ))

    def plan(self, adapter, text, *, batch=None, anatomical=False):
        if text is not None:
            (self.root / "batch.tsv").write_text(text)
        manifest = {
            "batch": {"path": "batch.tsv", **(batch or {})},
            "tool": {"options": {"anat_only": anatomical} if isinstance(adapter, DeepPrepAdapter) else {}},
            "execution": {"mode": "local", "output_dir": "outputs", "work_dir": "work"},
            "dataset": {"root": "raw", "derivative_root": "input", "derivative_name": "fmriprep"},
        }
        try:
            adapter.build_runtime_plan(
                manifest=manifest, workspace_root=str(self.root),
                plan_path=str(self.root / "plan.json"), command_script_path=str(self.root / "commands.sh"),
            )
        except StopIteration:
            if isinstance(adapter, DeepPrepAdapter):
                return self.deep.call_args.args[0]
            return self.aroma.call_args.kwargs["batch_rows"]
        self.fail("Unexpected planner output")

    def test_runtime_batch_alias_rejected_even_for_identical_bytes(self):
        text = HEADER + FIRST
        digest = sha256(text.encode()).hexdigest()
        for location in ("project/manifests/batches", "run/inputs", "legacy"):
            batch = self.root / location / "original.tsv"
            batch.parent.mkdir(parents=True)
            batch.write_text(text)
            aliases = [batch.with_name("link.tsv"), batch.parent / ".." / batch.parent.name / batch.name]
            aliases[0].symlink_to(batch)
            for parent in batch.parents:
                if parent == self.root:
                    break
                alias = parent.with_name(parent.name + "-link")
                alias.symlink_to(parent, target_is_directory=True)
                aliases.append(alias / batch.relative_to(parent))
            for adapter in ADAPTERS:
                with self.subTest(location=location, adapter=adapter.tool_name()):
                    self.assertEqual(self.plan(adapter, None, batch={"path": str(batch)})[0]["subject_id"], "sub-001")
                for alias in aliases:
                    binding = {"path": str(alias), "source_sha256": digest, "row_count": 1}
                    with self.subTest(alias=alias, adapter=adapter.tool_name()), self.assertRaises(ValueError):
                        self.plan(adapter, None, batch=binding)
            batch.with_name("hard.tsv").hardlink_to(batch)
            for adapter in ADAPTERS:
                with self.subTest(hardlink=location, adapter=adapter.tool_name()), self.assertRaises(ValueError):
                    self.plan(adapter, None, batch={"path": str(batch)})

    def test_batch_label_controls_and_outer_whitespace(self):
        for adapter in ADAPTERS:
            for label in (" ", " run-01", "run-01 ", "run-0\u200d1", "run-\u202e01"):
                with self.subTest(label=label, adapter=adapter.tool_name()), self.assertRaises(ValueError):
                    self.plan(adapter, HEADER + FIRST.replace("run-01", label))
            rows = self.plan(adapter, HEADER + FIRST.replace("001", "Α+001").replace("${DUMMY_ID}", "a\u200db"))
            self.assertEqual(rows[0]["subject_id"], "sub-Α+001")
            self.assertEqual(rows[0]["label"], "  a\u200db  ")

    def test_exact_bytes_and_integer_count_checked_before_outputs(self):
        original = HEADER + FIRST + SECOND
        binding = {"row_count": 2, "source_sha256": sha256(original.encode()).hexdigest()}
        for adapter in ADAPTERS:
            for text, batch in (
                (HEADER + SECOND + FIRST, binding), (HEADER + SECOND, binding),
                (original.replace("study", "other"), binding), (original.replace("\n", "\r\n"), binding),
                (original, {"row_count": 1}), (original, {"row_count": 2.0}),
                (HEADER + FIRST, {"row_count": True}), (original, {"source_sha256": None}),
            ):
                with self.subTest(adapter=adapter.tool_name(), text=text, batch=batch):
                    with self.assertRaisesRegex(ValueError, "digest|SHA-256|row_count"):
                        self.plan(adapter, text, batch=batch)
                    self.assertFalse((self.root / "outputs").exists())
                    self.assertFalse((self.root / "work").exists())

    def test_both_readers_keep_literal_metadata_and_legacy_rows(self):
        text = HEADER + FIRST
        for adapter in ADAPTERS:
            for binding in ({}, {"source_sha256": sha256(text.encode()).hexdigest(), "row_count": 1}):
                with self.subTest(adapter=adapter.tool_name(), binding=binding):
                    rows = self.plan(adapter, text, batch=binding)
                    self.assertEqual(rows, [dict(zip(HEADER.rstrip().split("\t"), FIRST[:-1].split("\t")))])

    def test_invalid_tables_never_reach_the_planner(self):
        for adapter in ADAPTERS:
            for text in (
                HEADER, HEADER.replace("task_id", "task") + FIRST, HEADER.replace("run_id", "rnu_id") + FIRST,
                HEADER.replace("run_id", "task_id") + FIRST, HEADER + "\n", HEADER + FIRST + "bad\n",
                HEADER + FIRST.replace("sub-001", ""), HEADER + FIRST.replace("01", "${DUMMY_ID}"),
                HEADER + FIRST.replace("study", "stu\x00dy"), HEADER + FIRST.replace("study", '"study'),
                "subject_id\nsub-001\n", "subject_id\tsession_id\tlabel\nsub-001\t\tkeep\n",
            ):
                with self.subTest(adapter=adapter.tool_name(), text=text), self.assertRaises(ValueError):
                    self.plan(adapter, text)
        self.deep.assert_not_called()
        self.aroma.assert_not_called()

    def test_compact_headers_follow_the_configured_mode(self):
        sessions = "session_id\tsubject_id\nses-01\tsub-001\n"
        tasks = "task_id\tsubject_id\ntask-study\tsub-001\n"
        participants = "subject_id\nsub-001\n"
        for adapter, anatomical, valid, invalid in (
            (ADAPTERS[0], False, tasks, sessions),
            (ADAPTERS[0], True, participants, tasks),
            (ADAPTERS[1], False, sessions, tasks),
        ):
            self.assertEqual(self.plan(adapter, valid, anatomical=anatomical)[0]["subject_id"], "sub-001")
            with self.subTest(adapter=adapter.tool_name(), anatomical=anatomical), self.assertRaises(ValueError):
                self.plan(adapter, invalid, anatomical=anatomical)
