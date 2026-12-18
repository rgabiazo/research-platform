"""Synthetic BIDS batch publication on the local filesystem."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from research_platform.core import bids_batches as batches


HEADER = b"subject_id\tsession_id\ttask_id\trun_id\n"
ROWS = [{"subject_id": "sub-001", "label": "  keep  "}, {"subject_id": "sub-002", "label": "second"}]


class BidsBatchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = batches.batch_path(self.root, "group A+1")
        self.path.parent.mkdir(parents=True)

    def test_analysis_selectors_validate_all_active_alternatives(self):
        stage = {
            "subject_id": ["A+B", "sub-A+B", "007"], "session_id": ["ses-001"],
            "task_id": ["Study", "rest"], "task": ["task-rest", "Study"], "run_id": [1, "run-02"],
        }
        self.assertEqual(batches.analysis_selection({}, stage, {"task": False}), {
            "subject_id": ["sub-A+B", "sub-007"], "session_id": "ses-001",
            "task_id": ["task-Study", "task-rest"], "run_id": ["run-1", "run-02"],
        })
        for key, value in (
            ("run_id", [1, True]), ("run_id", 1.5), ("task", ["Study", None]), ("task_id", []),
            ("subject_id", ["007", {}]), ("session_id", " ses-01"), ("subject_id", "sub-sub-001"),
            ("task_label", ["task-Study"]), ("task", ["study", "rest"]),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(batches.BatchError):
                batches.analysis_selection({}, stage | {key: value}, {})

    def test_preprocessing_selector_precedence_and_literal_aliases(self):
        defaults = {"task_id": "study", "task_label": "task-study", "session_id": "ses-01"}
        dataset = {"task": "other", "task_label": "different", "run_id": "run-02", "subject_id": "002"}
        self.assertEqual(
            batches.preprocessing_selection({"subject_id": ["Α+7", "sub-Α+7", "007"]}, defaults, dataset),
            {"subject_id": ["Α+7", "007"], "session_id": "01", "task_id": "study", "run_id": "02"},
        )
        self.assertEqual(batches.preprocessing_selection({"task_id": "rest"}, {}, dataset)["task_id"], "rest")
        for invalid in (dataset, {"subject_id": [[]]}, {"subject_id": []}, {"task": ["a", "b"]},
                        {"session_id": 1}, {"run_id": "run-"}, {"task_label": " "}):
            with self.subTest(defaults=invalid), self.assertRaises(batches.BatchError):
                batches.preprocessing_selection({}, {}, invalid)

    def test_preprocessing_prefix_labels_validate_once_without_reinterpreting_ids(self):
        for key, values in (
            ("subject_id", ["sub-sub-001", "ses-01", "sub-", "sub- A"]),
            ("session_id", ["ses-ses-01", "ses-", "01/02"]),
            ("task_id", ["task-task-rest", "task-", "rest_task"]),
            ("run_id", ["run-run-01", "run-", "1.0", "²"]),
        ):
            for value in values:
                for name in (key, "task_label") if key == "task_id" else (key,):
                    with self.subTest(name=name, value=value), self.assertRaisesRegex(batches.BatchError, key):
                        batches.preprocessing_selection({}, {name: value}, {})
                with self.subTest(cell=value), self.assertRaisesRegex(batches.BatchError, key):
                    batches.select_preprocessing_rows([ROWS[0] | {key: value}], {})
        labels = {"subject_id": "sub-A+B", "session_id": "ses-02", "task_id": "task-rest", "run_id": "run-01"}
        once = batches.preprocessing_selection(labels, {}, {})
        self.assertEqual(batches.preprocessing_selection(once, {}, {}), once)
        self.assertEqual(batches.select_preprocessing_rows([labels], once), [labels])

    def test_preprocessing_narrowing_is_opt_in_and_scoped(self):
        rows = [ROWS[0], ROWS[1] | {"task_id": "task-study"}]
        filters = {"task_id": "study", "subject_id": "001"}
        with self.assertRaisesRegex(batches.BatchError, "Blank"):
            batches.select_preprocessing_rows(rows, filters)
        self.assertEqual(
            batches.select_preprocessing_rows(rows, filters, fill_fields=("task_id",)),
            [ROWS[0] | {"task_id": "task-study"}],
        )
        self.assertNotIn("task_id", rows[0])
        with self.assertRaisesRegex(batches.BatchError, "Mixed"):
            batches.select_preprocessing_rows(rows, {"task_id": "other"}, fill_fields=("task_id",))

    def test_preprocessing_disjoint_rows_may_have_different_run_lists(self):
        rows = [ROWS[0] | {"run_id": "01"}, ROWS[0] | {"run_id": "02"}, ROWS[1] | {"run_id": "01"}]
        self.assertEqual(batches.select_preprocessing_rows(rows, {"subject_id": ["001", "002"]}), rows)
        for conflicting in (ROWS[0], {"subject_id": "001", "task_id": "rest"}, rows[1] | {"label": "new"}):
            with self.subTest(conflict=conflicting), self.assertRaisesRegex(batches.BatchError, "Duplicate|Overlapping"):
                batches.select_preprocessing_rows([*rows, conflicting], {})

    def test_names_are_literal_stems(self):
        self.assertEqual(self.path, self.root / "manifests/batches/group A+1.tsv")
        for name in (None, 1, "", ".", "..", " ", " x", "x ", "/abs", "../x", "a/b", "a\\b", "a\tb", "a\x7fb"):
            with self.subTest(name=name), self.assertRaises(batches.BatchError):
                batches.batch_path(self.root, name)

    def test_discovery_fills_only_exact_initializer_and_reuses_ordered_literal_rows(self):
        batches.publish(self.path, [])
        self.assertEqual(self.path.read_bytes(), HEADER)
        batches.publish(self.path, ROWS, discovery=True)
        self.assertEqual(batches.read_rows(self.path)[0]["label"], "  keep  ")
        for newline in (b"\n", b"\r\n"):
            content = self.path.read_bytes().replace(b"\n", newline)
            self.path.write_bytes(content)
            original = self.path.stat()
            batches.publish(self.path, ROWS, discovery=True)
            self.assertEqual(self.path.stat().st_ino, original.st_ino)
            self.assertEqual(self.path.stat().st_mtime_ns, original.st_mtime_ns)
            self.assertEqual(self.path.read_bytes(), content)
        for different in (ROWS[::-1], ROWS[:1], [ROWS[0] | {"label": "keep"}, ROWS[1]]):
            with self.subTest(different=different), self.assertRaisesRegex(batches.BatchError, "--batch"):
                batches.publish(self.path, different, discovery=True)
            self.assertEqual(self.path.read_bytes(), content)
        fresh = batches.batch_path(self.root, "new")
        batches.publish(fresh, ROWS[:1], discovery=True)
        self.assertEqual(self.path.read_bytes(), content)
        self.assertEqual(len(batches.read_rows(fresh)), 1)

    def test_malformed_or_custom_files_are_never_replaced(self):
        for data in (b"", b"\xff", b"subject_id\n", HEADER + b"sub-001\n", HEADER.rstrip(), HEADER + b"\n"):
            self.path.write_bytes(data)
            with self.subTest(data=data), self.assertRaisesRegex(batches.BatchError, "--batch"):
                batches.publish(self.path, ROWS, discovery=True)
            self.assertEqual(self.path.read_bytes(), data)

    def test_linked_or_nonregular_destinations_and_linked_parents_are_rejected(self):
        sentinel = self.root / "sentinel"
        sentinel.write_bytes(HEADER)
        for kind in ("symlink", "hardlink", "directory", "broken"):
            path = batches.batch_path(self.root, kind)
            if kind == "hardlink":
                path.hardlink_to(sentinel)
            elif kind == "directory":
                path.mkdir()
            else:
                path.symlink_to(sentinel if kind == "symlink" else self.root / "missing")
            with self.subTest(kind=kind), self.assertRaises(batches.BatchError):
                batches.publish(path, ROWS, discovery=True)
            self.assertEqual(sentinel.read_bytes(), HEADER)
        self.assertFalse((self.root / "missing").exists())
        for parent in ("manifests", "manifests/batches", "inputs"):
            project = self.root / ("project-" + parent.replace("/", "-"))
            outside = self.root / "outside"
            outside.mkdir(exist_ok=True)
            alias = project / parent
            alias.parent.mkdir(parents=True)
            alias.symlink_to(outside, target_is_directory=True)
            path = batches.batch_path(project, "data", filtered=parent == "inputs")
            with self.subTest(parent=parent), self.assertRaises(batches.BatchError):
                batches.publish(path, ROWS)
            self.assertFalse(list(outside.iterdir()))

    def test_filtered_batch_conflicts_require_a_fresh_run(self):
        path = batches.batch_path(self.root, "data", filtered=True)
        path.parent.mkdir()
        path.write_bytes(HEADER)
        with self.assertRaisesRegex(batches.BatchError, "--run-id"):
            batches.publish(path, ROWS)
        self.assertEqual(path.read_bytes(), HEADER)

    def test_intervening_edit_to_initializer_prevents_replacement(self):
        self.path.write_bytes(HEADER)
        read = batches._read_file
        edited = False

        def edit(directory, name):
            nonlocal edited
            result = read(directory, name)
            if name == self.path.name and not edited:
                self.path.write_bytes(b"manual")
                edited = True
            return result

        with mock.patch.object(batches, "_read_file", edit), self.assertRaisesRegex(batches.BatchError, "changed"):
            batches.publish(self.path, ROWS, discovery=True)
        self.assertEqual(self.path.read_bytes(), b"manual")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_reloaded_preprocessing_batch_must_match_discovery(self):
        expected = batches.publish(self.path, ROWS, discovery=True)
        self.path.write_bytes(self.path.read_bytes().replace(b"  keep  ", b"keep"))
        with self.assertRaisesRegex(batches.BatchError, "changed"):
            batches.read_rows(self.path, expected=expected)

    def test_competing_publication_and_stale_scratch_preserve_the_owner(self):
        link = os.link

        def compete(*args, **kwargs):
            with self.assertRaisesRegex(batches.BatchError, "busy"):
                batches.publish(self.path, ROWS[::-1], discovery=True)
            link(*args, **kwargs)

        with mock.patch.object(os, "link", compete):
            batches.publish(self.path, ROWS, discovery=True)
        self.assertEqual(batches.read_rows(self.path)[0]["subject_id"], "sub-001")
        scratch = self.path.with_name(f".{self.path.name}.pending")
        scratch.write_bytes(b"pending")
        with self.assertRaisesRegex(batches.BatchError, "busy"):
            batches.publish(self.path, ROWS, discovery=True)
        self.assertEqual(scratch.read_bytes(), b"pending")

    def test_parent_move_during_creation_fails_even_if_replacement_contains_identical_rows(self):
        link = os.link
        moved = self.root / "moved"

        def move(source, target, **kwargs):
            self.path.parent.rename(moved)
            self.path.parent.mkdir()
            link(source, target, **kwargs)
            self.path.write_bytes((moved / target).read_bytes())

        with mock.patch.object(os, "link", move), self.assertRaises(batches.BatchError):
            batches.publish(self.path, ROWS, discovery=True)
        self.assertEqual(self.path.read_bytes(), (moved / self.path.name).read_bytes())

    def test_reused_batch_must_still_have_the_same_file_identity(self):
        batches.publish(self.path, ROWS, discovery=True)
        verify = batches._verify_table

        def swap(*args):
            self.path.rename(self.root / "original")
            self.path.write_bytes((self.root / "original").read_bytes())
            return verify(*args)

        with mock.patch.object(batches, "_verify_table", swap), self.assertRaises(batches.BatchError):
            batches.publish(self.path, ROWS, discovery=True)

    def test_scratch_replaced_by_foreign_link_survives_refusal_and_retry(self):
        sentinel = self.root / "sentinel"
        sentinel.write_bytes(b"preserve")
        scratch = self.path.with_name(f".{self.path.name}.pending")
        link = os.link

        def substitute(*args, **kwargs):
            scratch.rename(self.root / "original")
            scratch.symlink_to(sentinel)
            link(*args, **kwargs)

        with mock.patch.object(os, "link", substitute), self.assertRaises(batches.BatchError):
            batches.publish(self.path, ROWS, discovery=True)
        with self.assertRaisesRegex(batches.BatchError, "busy"):
            batches.publish(self.path, ROWS, discovery=True)
        self.assertEqual(scratch.readlink(), sentinel)
        self.assertEqual(sentinel.read_bytes(), b"preserve")

    def test_creation_never_replaces_an_intervening_file(self):
        link = os.link

        def intervene(*args, **kwargs):
            self.path.write_bytes(b"manual")
            link(*args, **kwargs)

        with mock.patch.object(os, "link", intervene), self.assertRaises(batches.BatchError):
            batches.publish(self.path, ROWS, discovery=True)
        self.assertEqual(self.path.read_bytes(), b"manual")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
