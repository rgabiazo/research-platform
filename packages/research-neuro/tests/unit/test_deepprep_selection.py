from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
CORE_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-core"
NEURO_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-neuro"
sys.path.insert(0, str(CORE_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(NEURO_PACKAGE_ROOT / "src"))

from research_platform.neuro.deepprep.selection import discover_batch_rows, expected_remote_input_files


class DeepPrepSelectionTests(unittest.TestCase):
    def _fieldmap_fixture(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        subject = root / "sub-001"
        (subject / "func").mkdir(parents=True)
        (subject / "func/sub-001_task-x_bold.nii.gz").touch()
        fmap = subject / "ses-02/fmap"
        fmap.mkdir(parents=True)

        def project():
            return expected_remote_input_files(
                root, remote_bids_root="/remote", row={"subject_id": "001", "task_id": "x"},
                tool_options={"bold_only": True},
            )

        return root, fmap, project

    def test_only_direct_b0_images_and_inherited_metadata_are_projected(self):
        root, fmap, project = self._fieldmap_fixture()
        (root / "sub-001/fmap").mkdir()
        expected = [root / "sub-001/fmap/sub-001_dir-PA_epi.nii.gz", root / "chunk-1_epi.json"]
        expected.append(fmap / "sub-001_ses-02_acq-Test_ce-x_rec-A_dir-AP_run-01_part-mag_chunk-01_epi.nii.gz")
        for suffix in ("phase1", "phase2", "phasediff", "fieldmap", "magnitude1", "magnitude2", "magnitude"):
            expected.append(fmap / f"sub-001_ses-02_acq-x_run-01_chunk-01_{suffix}.nii")
        for path in expected:
            path.touch()
        (fmap / "archive").mkdir()
        for name in (
            ".hidden", "notes.txt", "sub-001_ses-02_T1w.nii.gz", "sub-001_ses-02_task-y_bold.nii.gz",
            "sub-001_ses-02_TB1map.nii.gz", "archive/sub-001_ses-02_dir-AP_epi.nii.gz", "chunk-02_epi.json",
        ):
            (fmap / name).touch()
        targets = [f"/remote/{p.relative_to(root)}" for p in expected]
        targets += ["/remote/sub-001", "/remote/sub-001/func/sub-001_task-x_bold.nii.gz"]
        with self.subTest(case="ordinary files"):
            self.assertCountEqual(project(), targets)
        (fmap / "notes.link").symlink_to(fmap / "absent")
        (fmap / "copies").symlink_to(fmap / "archive")
        self.assertCountEqual(project(), targets)

    def test_reject_conflicting_or_malformed_fieldmap_identity(self):
        _, fmap, project = self._fieldmap_fixture()
        (fmap / "sub-001_ses-02_dir-AP_run-01_chunk-01_epi.nii.gz").touch()
        for name in (
            "sub-002_ses-02_dir-AP_epi.nii.gz", "sub-001_ses-01_dir-AP_epi.nii.gz", "sub-001_dir-AP_epi.nii.gz",
            "sub-001_ses-02_epi.nii.gz", "sub-001_ses-02_dir-AP_part-x_epi.nii.gz",
            "sub-001_ses-02_dir-AP_run-1_chunk-01_epi.nii.gz", "sub-001_ses-02_dir-AP_run-01_chunk-1_epi.nii.gz",
            "sub-001_ses-02_dir-AP_run-01_chunk-01_epi.nii", "sub-001_ses-02_dir-AP_fieldmap.nii.gz",
            "sub-001_ses-02_run-1_dir-AP_epi.nii.gz", "sub-001_ses-02_dir-AP_dir-AP_epi.nii.gz",
            "sub-001_ses-02_dir-AP_echo-01_epi.nii.gz", "sub-001_ses-02_chunk-x_phase1.nii.gz",
        ):
            path = fmap / name
            path.touch()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "fmap"):
                project()
            path.unlink()

    def _assert_projection_rejects_aliases(self, project, path, source):
        for kind in ("missing", "cycle", "link", "hardlink", "directory"):
            if kind == "directory":
                path.mkdir()
            elif kind == "hardlink":
                path.hardlink_to(source)
            else:
                path.symlink_to({"link": source, "cycle": path, "missing": source.with_name("absent")}[kind])
            with self.subTest(path=path, kind=kind), self.assertRaisesRegex(ValueError, path.name):
                project()
            if kind == "directory":
                path.rmdir()
            else:
                path.unlink()

    def test_projection_requires_regular_unlinked_global_files_and_fieldmaps(self):
        root, fmap, project = self._fieldmap_fixture()
        source = root / "file"
        source.touch()
        for path in (root / "dataset_description.json", root / "participants.tsv", fmap / "sub-001_ses-02_dir-AP_epi.nii.gz"):
            self._assert_projection_rejects_aliases(project, path, source)

    def test_selected_raw_layout_and_entity_order(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        for relative in (
            "sub-A_task-x_bold", "nirs/sub-A_task-x_bold", "func/extra/sub-A_task-x_bold",
            "func/sub-A_ses-01_task-x_bold", "func/task-x_sub-A_bold", "func/sub-A_run-1_task-x_bold",
            "anat/sub-A_ses-01_T1w", "sub-A_T1w", "anat/acq-x_sub-A_T1w",
        ):
            image = root / "sub-A" / (relative + ".nii.gz")
            image.parent.mkdir(parents=True, exist_ok=True)
            image.touch()
            mode = "anat_only" if relative.endswith("T1w") else "bold_only"
            with self.subTest(path=relative), self.assertRaisesRegex(ValueError, "BIDS"):
                discover_batch_rows(root, tool_options={mode: True})
            image.unlink()

    def test_fsaverage_label_filtered_by_bold_only_picker(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        subject = root / "sub-Afsaverage1"
        for folder, suffix in (("func", "task-study_bold"), ("anat", "T1w")):
            (subject / folder).mkdir(parents=True)
            (subject / folder / f"{subject.name}_{suffix}.nii.gz").touch()
        self.assertEqual(len(discover_batch_rows(root)), 1)
        with self.assertRaisesRegex(ValueError, "fsaverage"):
            discover_batch_rows(root, tool_options={"bold_only": True})

    def test_project_all_applicable_sidecars_once_and_reject_ambiguous_or_linked_json(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        visit = root / "sub-A/ses-01"
        for folder, suffix in (
            ("anat", "T1w"), ("func", "task-x_run-01_bold"), ("func", "task-x_run-02_bold"), ("fmap", "dir-AP_epi"),
        ):
            (visit / folder).mkdir(parents=True, exist_ok=True)
            (visit / folder / f"sub-A_ses-01_{suffix}.nii.gz").touch()
        direct = visit / "func/sub-A_ses-01_task-x_run-01_bold.json"
        inherited = root / "task-x_bold.json"
        selected = [
            inherited, root / "sub-A/sub-A_bold.json", visit / "run-1_bold.json", direct,
            root / "T1w.json", root / "epi.json", visit / "fmap/dir-AP_epi.json",
        ]
        for path in selected:
            path.touch()
        (root / "task-y_bold.json").symlink_to(root / "absent")
        (visit / "run-03_bold.json").touch()

        def project():
            return expected_remote_input_files(root, remote_bids_root="/remote", row={"subject_id": "A", "task_id": "x"})

        with self.subTest(case="all levels"):
            self.assertCountEqual(
                [p for p in project() if p.endswith(".json")],
                [f"/remote/{p.relative_to(root)}" for p in selected],
            )
        for extra in (root / "bold.json", visit / "run-01_bold.json", direct.with_name("task-x_bold.json")):
            extra.touch()
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "Ambiguous.*json"):
                project()
            extra.unlink()
        source = root / "file"
        source.touch()
        for path in (direct, inherited, root / "epi.json"):
            path.unlink()
            self._assert_projection_rejects_aliases(project, path, source)
            path.touch()

    def test_eligible_images_are_scoped_by_modality_subject_and_task(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        def image(suffix, *, subject="001", compression=".gz"):
            folder = "anat" if suffix == "T1w" else "func"
            path = root / f"sub-{subject}" / folder / f"sub-{subject}_{suffix}.nii{compression}"
            path.parent.mkdir(exist_ok=True, parents=True)
            path.touch()
            return path

        image("task-x_bold", subject="002", compression="")
        image("task-y_bold", compression="")
        first = image("task-x_acq-fast_dir-AP_bold")
        image("task-x_acq-fast_dir-PA_bold")
        selectors = {"subject_id": "001", "task_id": "x"}
        with self.assertRaisesRegex(ValueError, "T1w"):
            discover_batch_rows(root, selectors=selectors)
        image("T1w")
        self.assertEqual(len(discover_batch_rows(root, selectors=selectors)), 1)
        for name in ("01", "False", "TRUE"):
            image(f"task-{name}_bold")
            with self.assertRaisesRegex(ValueError, "Nextflow"):
                discover_batch_rows(root, selectors={**selectors, "task_id": name})
        with self.assertRaisesRegex(ValueError, "task-y.*nii"):
            discover_batch_rows(root, selectors={**selectors, "task_id": "y"})
        linked = first.with_name("sub-001_task-x_run-02_bold.nii.gz")
        linked.hardlink_to(first)
        with self.assertRaises(ValueError):
            discover_batch_rows(root, selectors=selectors)
        linked.unlink()
        (root / "sub-001/ses-02").symlink_to(root / "sub-002")
        with self.assertRaisesRegex(ValueError, "link"):
            discover_batch_rows(root, selectors=selectors)

    def test_discovery_modes_and_competing_raw_image_identities(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        subject = root / "sub-A+1"
        func = subject / "ses-01/func"
        func.mkdir(parents=True)
        (func / "sub-A+1_ses-01_task-x_run-01_bold.nii.gz").touch()
        (func / "sub-A+1_ses-01_task-y_run-01_bold.nii.gz").touch()
        bold = {"bold_only": True}
        self.assertEqual(
            discover_batch_rows(root, tool_options=bold),
            [{"subject_id": subject.name, "task_id": task} for task in ("task-x", "task-y")],
        )
        (subject / "anat").mkdir()
        (subject / "anat/sub-A+1_T1w.nii.gz").touch()
        for marker in ("ses-02_task-x_run-02", "ses-01_task-x_run-1", "ses-01_task-x_task-y_run-02"):
            other = func / f"sub-A+1_{marker}_bold.nii.gz"
            other.touch()
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                discover_batch_rows(root, selectors={"task_id": "x"})
            self.assertEqual(
                discover_batch_rows(root, tool_options={"anat_only": True}), [{"subject_id": subject.name}],
            )
            other.unlink()

    def test_discover_batch_rows_groups_sessions_and_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            bids_root = Path(tmp_dir) / "bids"
            func_dir = bids_root / "sub-synthetic02" / "ses-01" / "func"
            func_dir.mkdir(parents=True)
            (bids_root / "participants.tsv").write_text("participant_id\nsub-synthetic02\n", encoding="utf-8")
            (func_dir / "sub-synthetic02_ses-01_task-exampletask_run-01_bold.nii.gz").write_text("", encoding="utf-8")

            other = bids_root / "sub-synthetic02" / "ses-02" / "func"
            other.mkdir(parents=True)
            (other / "sub-synthetic02_ses-02_task-exampletask_run-02_bold.nii.gz").touch()
            anat = bids_root / "sub-synthetic02/anat"
            anat.mkdir()
            (anat / "sub-synthetic02_T1w.nii.gz").touch()
            rows = discover_batch_rows(
                bids_root,
                selectors={"subject_id": "synthetic02", "task_id": "exampletask"},
            )

        self.assertEqual(
            rows,
            [
                {
                    "subject_id": "sub-synthetic02",
                    "task_id": "task-exampletask",
                }
            ],
        )

    def test_remote_projection_requires_subject_and_rejects_redirected_input(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "participants.tsv").touch()
            options = {"remote_bids_root": "/remote", "row": {"subject_id": "001"}, "tool_options": {"anat_only": True}}
            self.assertEqual(expected_remote_input_files(root, **options), [])
            subject = root / "sub-001/anat"
            subject.mkdir(parents=True)
            (subject / "sub-001_T1w.nii.gz").symlink_to(root / "participants.tsv")
            with self.assertRaisesRegex(ValueError, "symlink"):
                expected_remote_input_files(root, **options)


    def test_expected_remote_input_files_includes_raw_subject_bold_t1w_and_fmap_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            bids_root = Path(tmp_dir) / "bids"
            func_dir = bids_root / "sub-synthetic02" / "ses-01" / "func"
            anat_dir = bids_root / "sub-synthetic02" / "ses-01" / "anat"
            fmap_dir = bids_root / "sub-synthetic02" / "ses-01" / "fmap"
            func_dir.mkdir(parents=True)
            anat_dir.mkdir(parents=True)
            fmap_dir.mkdir(parents=True)
            (bids_root / "dataset_description.json").write_text("{}", encoding="utf-8")
            (bids_root / "participants.tsv").write_text("participant_id\nsub-synthetic02\n", encoding="utf-8")
            bold_path = func_dir / "sub-synthetic02_ses-01_task-exampletask_run-01_bold.nii.gz"
            bold_path.write_text("", encoding="utf-8")
            (func_dir / "sub-synthetic02_ses-01_task-exampletask_run-01_bold.json").write_text("{}", encoding="utf-8")
            t1w_path = anat_dir / "sub-synthetic02_ses-01_T1w.nii.gz"
            t1w_path.write_text("", encoding="utf-8")
            (anat_dir / "sub-synthetic02_ses-01_T1w.json").write_text("{}", encoding="utf-8")
            fmap_path = fmap_dir / "sub-synthetic02_ses-01_dir-AP_epi.nii.gz"
            fmap_path.write_text("", encoding="utf-8")
            (fmap_dir / "sub-synthetic02_ses-01_dir-AP_epi.json").write_text("{}", encoding="utf-8")

            expected = expected_remote_input_files(
                bids_root,
                remote_bids_root="/scratch/project/example-bids",
                row={
                    "subject_id": "sub-synthetic02",
                    "task_id": "task-exampletask",
                },
            )

        self.assertIn("/scratch/project/example-bids/dataset_description.json", expected)
        self.assertIn("/scratch/project/example-bids/participants.tsv", expected)
        self.assertIn("/scratch/project/example-bids/sub-synthetic02", expected)
        self.assertIn("/scratch/project/example-bids/sub-synthetic02/ses-01/func/sub-synthetic02_ses-01_task-exampletask_run-01_bold.nii.gz", expected)
        self.assertIn("/scratch/project/example-bids/sub-synthetic02/ses-01/func/sub-synthetic02_ses-01_task-exampletask_run-01_bold.json", expected)
        self.assertIn("/scratch/project/example-bids/sub-synthetic02/ses-01/anat/sub-synthetic02_ses-01_T1w.nii.gz", expected)
        self.assertIn("/scratch/project/example-bids/sub-synthetic02/ses-01/anat/sub-synthetic02_ses-01_T1w.json", expected)
        self.assertIn("/scratch/project/example-bids/sub-synthetic02/ses-01/fmap/sub-synthetic02_ses-01_dir-AP_epi.nii.gz", expected)
        self.assertIn("/scratch/project/example-bids/sub-synthetic02/ses-01/fmap/sub-synthetic02_ses-01_dir-AP_epi.json", expected)


if __name__ == "__main__":
    unittest.main()
