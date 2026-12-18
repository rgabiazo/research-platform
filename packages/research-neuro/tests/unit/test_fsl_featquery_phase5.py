from __future__ import annotations

import csv
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    import nibabel as nib
    import numpy as np
except ImportError:  # pragma: no cover - local minimal environments may skip.
    nib = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
BIDS_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-bids"
sys.path.insert(0, str(PACKAGE_ROOT / "src"))
sys.path.insert(0, str(BIDS_PACKAGE_ROOT / "src"))

from research_platform.neuro.fsl.featquery import (
    build_featquery_command_plan,
    parse_featquery_report_text,
)
from research_platform.neuro import _roi_runtime_outputs as runtime_outputs
from research_platform.neuro._roi_runtime_outputs import RoiRuntimeOutputError
from research_platform.bids.roi import build_loso_flame1_mask_path, build_roi_sidecar_path
from research_platform.neuro.roi import validate_extraction_set_document
from research_platform.neuro.roi_cleanup import cleanup_after_loso_featquery_extraction, cleanup_after_loso_roi_build
from research_platform.neuro.roi_execution import (
    RoiExecutionContext,
    _qc_summary_table_path,
    _summary_layout,
    _write_extraction_summary_tables,
    plan_roi_build,
    plan_roi_extraction,
    preflight_roi_extraction,
    run_roi_extraction,
)
from research_platform.neuro.roi_publication import (
    _column_description,
    contrast_alias_for,
    publish_loso_featquery_extraction,
    publish_loso_roi_build_result,
)


def fake_find_featquery(tool: str, **_: object) -> str | None:
    if tool == "featquery":
        return "/mock/fsl/bin/featquery"
    return None


def fake_featquery(report: str, *, fail: bool = False):
    def run(argv, **kwargs):
        folder = Path(argv[2]) / argv[5]
        assert folder.name.startswith(".roi-runtime-")
        folder.mkdir()
        if "-p" in argv:
            (folder / "mask.nii.gz").write_bytes(Path(argv[-1]).read_bytes())
        (folder / "report.txt").write_text(report, encoding="utf-8")
        if fail:
            raise RuntimeError("injected featquery failure")
        return SimpleNamespace(returncode=0, args=argv)

    return run


class FslFeatqueryPhase5Tests(unittest.TestCase):
    def test_featquery_mean_cope_command_plan_is_shell_safe_and_does_not_require_fsl(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            plan = build_featquery_command_plan(
                feat_dir=root / "sub-001.feat",
                roi_mask_path=root / "roi masks" / "seed.nii.gz",
                output_name="fq_SeedA_CondA",
                value_image="stats/cope1",
                metrics=["mean_cope"],
            )

        self.assertEqual(plan.command[0], "featquery")
        self.assertEqual(
            plan.command,
            (
                "featquery",
                "1",
                str((root / "sub-001.feat").resolve()),
                "1",
                "stats/cope1",
                "fq_SeedA_CondA",
                str((root / "roi masks" / "seed.nii.gz").resolve()),
            ),
        )
        self.assertNotIn("-p", plan.command)
        self.assertFalse(plan.include_percent_signal_change)

    def test_featquery_percent_signal_change_command_plan_adds_p_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            plan = build_featquery_command_plan(
                feat_dir=root / "sub-001.feat",
                roi_mask_path=root / "roi masks" / "seed.nii.gz",
                output_name="fq_SeedA_CondA",
                value_image="stats/cope1",
                metrics=["percent_signal_change", "roi_voxel_count"],
            )

        self.assertIn("-p", plan.command)
        self.assertEqual(plan.command[-2:], ("-p", str((root / "roi masks" / "seed.nii.gz").resolve())))
        self.assertTrue(plan.include_percent_signal_change)

    def test_featquery_command_plan_rejects_mixed_raw_cope_and_psc(self) -> None:
        with self.assertRaisesRegex(ValueError, "separate extraction targets"):
            build_featquery_command_plan(
                feat_dir="example.feat",
                roi_mask_path="seed.nii.gz",
                output_name="fq_SeedA_CondA",
                metrics=["mean_cope", "percent_signal_change"],
            )

    def test_featquery_command_rejects_unsafe_output_name(self) -> None:
        with self.assertRaises(ValueError):
            build_featquery_command_plan(
                feat_dir="example.feat",
                roi_mask_path="seed.nii.gz",
                output_name="../bad",
            )

    def test_publication_contrast_aliases_are_generic_and_configurable(self) -> None:
        self.assertEqual(
            contrast_alias_for(
                "pair_enc_hit_gt_item_enc_hit",
                contrast_desc="PairEncHitGtItemEncHit",
                settings={},
            ),
            "PairEncHitGtItemEncHit",
        )
        self.assertEqual(
            contrast_alias_for(
                "pair_enc_hit_gt_item_enc_hit",
                contrast_desc="PairEncHitGtItemEncHit",
                settings={"contrast_aliases": {"pair_enc_hit_gt_item_enc_hit": "EncPairGtItem"}},
            ),
            "EncPairGtItem",
        )

    def test_report_parser_extracts_percent_signal_change_and_cope_mean(self) -> None:
        report = parse_featquery_report_text(
            "Mean % signal change:\t1.25\nMean cope: 2.5\nVoxels = 42\n",
            required_metrics=["percent_signal_change", "mean_cope", "roi_voxel_count"],
        )

        self.assertTrue(report.usable)
        self.assertEqual(report.mean_psc, 1.25)
        self.assertEqual(report.mean_cope, 2.5)
        self.assertEqual(report.roi_voxel_count, 42)

    def test_report_parser_extracts_non_percent_featquery_main_row(self) -> None:
        report = parse_featquery_report_text(
            "1 stats/cope1 117 -18.97 0 31.71 32.88 65.28 88.15 24.42 44 34 69 -2.0 -58.0 66.0\n",
            required_metrics=["mean_cope", "roi_voxel_count"],
        )

        self.assertTrue(report.usable)
        self.assertEqual(report.stats_image, "stats/cope1")
        self.assertEqual(report.roi_voxel_count, 117)
        self.assertEqual(report.mean_cope, 31.71)
        self.assertEqual(report.median_cope, 32.88)
        self.assertEqual(report.max_cope, 88.15)
        self.assertEqual(report.max_voxel_coordinate, (44, 34, 69))
        self.assertEqual(report.max_mm_coordinate, (-2.0, -58.0, 66.0))
        self.assertIsNone(report.mean_psc)

    def test_report_parser_does_not_synthesize_psc_for_non_percent_row(self) -> None:
        report = parse_featquery_report_text(
            "1 stats/cope1 117 -18.97 0 31.71 32.88 65.28 88.15 24.42 44 34 69 -2.0 -58.0 66.0\n",
            required_metrics=["percent_signal_change", "mean_cope", "roi_voxel_count"],
        )

        self.assertIsNone(report.mean_psc)
        self.assertEqual(report.mean_cope, 31.71)
        self.assertIn("missing_report_values", report.qc_flags)
        self.assertTrue(any("mean_psc" in warning for warning in report.warnings))

    def test_report_parser_maps_percent_signal_change_result_row_to_mean_psc(self) -> None:
        report = parse_featquery_report_text(
            "1 stats/cope1 117 -18.97 0 1.25 1.10 2.5 3.0 0.9 44 34 69 -2.0 -58.0 66.0\n",
            required_metrics=["percent_signal_change", "roi_voxel_count"],
        )

        self.assertTrue(report.usable)
        self.assertEqual(report.stats_image, "stats/cope1")
        self.assertEqual(report.mean_psc, 1.25)
        self.assertEqual(report.median_psc, 1.10)
        self.assertIsNone(report.mean_cope)

    def test_report_parser_tolerates_whitespace_variants(self) -> None:
        report = parse_featquery_report_text(
            "mean percent signal change    -0.125\nmedian cope\t1.75\nmean value    2.25\nnvoxels: 7\n",
            required_metrics=["percent_signal_change", "mean_cope"],
        )

        self.assertEqual(report.mean_psc, -0.125)
        self.assertEqual(report.mean_cope, 2.25)
        self.assertEqual(report.median_cope, 1.75)
        self.assertEqual(report.roi_voxel_count, 7)

    def test_malformed_report_marks_qc_without_inventing_values(self) -> None:
        report = parse_featquery_report_text(
            "Mean % signal change: 1.0 2.0\nunrelated text\n",
            required_metrics=["percent_signal_change"],
        )

        self.assertFalse(report.usable)
        self.assertIsNone(report.mean_psc)
        self.assertIn("ambiguous_report_values", report.qc_flags)
        self.assertIn("missing_report_values", report.qc_flags)

    def test_fsl_featquery_extraction_config_validation(self) -> None:
        document = self._explicit_extraction_document()

        self.assertEqual(validate_extraction_set_document(document), [])

    def test_summary_writer_splits_analysis_values_and_qc_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            values_path = (
                Path(tmpdir)
                / "group_ses-01_task-memory_desc-ModelAFeatquery_values.tsv"
            )
            _write_extraction_summary_tables(_summary_layout([self._summary_writer_row(mean_psc=1.25)]), values_path)

            values_header, values_rows = self._read_tsv(values_path)
            qc_header, qc_rows = self._read_tsv(
                values_path.with_name("group_ses-01_task-memory_desc-ModelAFeatquery_qc.tsv")
            )

        forbidden = {
            "feat_dir",
            "roi_mask_path",
            "featquery_output_dir",
            "report_path",
            "backend",
            "featquery_command",
            "usable",
            "qc_flags",
            "warnings",
        }
        self.assertEqual(len(values_rows), 1)
        self.assertEqual(len(qc_rows), 1)
        self.assertFalse(forbidden & set(values_header))
        self.assertTrue(forbidden <= set(qc_header))
        self.assertIn("included_in_values", qc_header)
        self.assertIn("exclude_reason", qc_header)

    def test_summary_writer_omits_all_empty_mean_psc_from_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            values_path = Path(tmpdir) / "group_ses-01_task-memory_desc-ModelAFeatquery_values.tsv"
            _write_extraction_summary_tables(
                _summary_layout([
                    self._summary_writer_row(subject_id="sub-002", mean_psc=None),
                    self._summary_writer_row(subject_id="sub-003", mean_psc=""),
                ]),
                values_path,
            )

            values_header, _values_rows = self._read_tsv(values_path)

        self.assertNotIn("mean_psc", values_header)
        self.assertIn("mean_cope", values_header)

    def test_summary_writer_keeps_mean_psc_when_any_value_is_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            values_path = Path(tmpdir) / "group_ses-01_task-memory_desc-ModelAFeatquery_values.tsv"
            _write_extraction_summary_tables(
                _summary_layout([
                    self._summary_writer_row(subject_id="sub-002", mean_psc=None),
                    self._summary_writer_row(subject_id="sub-003", mean_psc=0.5),
                ]),
                values_path,
            )

            values_header, values_rows = self._read_tsv(values_path)

        self.assertIn("mean_psc", values_header)
        self.assertEqual(values_rows[1]["mean_psc"], "0.5")

    def test_publication_column_metadata_labels_mean_psc_as_percent_signal_change(self) -> None:
        mean_psc = _column_description("mean_psc")
        mean_cope = _column_description("mean_cope")

        self.assertEqual(mean_psc["Units"], "percent signal change")
        self.assertIn("percent signal change", mean_psc["Description"])
        self.assertNotEqual(mean_psc["Units"], "millimeters")
        self.assertEqual(mean_cope["Units"], "arbitrary")
        self.assertEqual(_column_description("source_mask_voxel_count")["Format"], "integer")
        self.assertEqual(_column_description("reported_voxel_count")["Format"], "integer")
        self.assertIn("sidecar", _column_description("roi_voxel_count_source")["Description"])
        self.assertIn("Raw mean COPE", mean_cope["Description"])

    def test_summary_writer_normalizes_subject_and_session_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            values_path = Path(tmpdir) / "group_ses-01_task-memory_desc-ModelAFeatquery_values.tsv"
            _write_extraction_summary_tables(
                _summary_layout([
                    self._summary_writer_row(subject_id="sub-002", session_id="ses-01"),
                    self._summary_writer_row(subject_id="002", session_id="01"),
                ]),
                values_path,
            )

            _values_header, values_rows = self._read_tsv(values_path)
            _qc_header, qc_rows = self._read_tsv(
                values_path.with_name("group_ses-01_task-memory_desc-ModelAFeatquery_qc.tsv")
            )

        self.assertEqual([row["subject_id"] for row in values_rows], ["002", "002"])
        self.assertEqual([row["session_id"] for row in values_rows], ["01", "01"])
        self.assertEqual([row["subject_id"] for row in qc_rows], ["002", "002"])
        self.assertEqual([row["session_id"] for row in qc_rows], ["01", "01"])

    def test_summary_writer_uses_values_stem_for_qc_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            values_path = Path(tmpdir) / "group_ses-01_task-memory_desc-ModelAFeatquery_values.tsv"
            written = _write_extraction_summary_tables(_summary_layout([self._summary_writer_row()]), values_path)

        self.assertEqual(written[0].name, "group_ses-01_task-memory_desc-ModelAFeatquery_values.tsv")
        self.assertEqual(written[1].name, "group_ses-01_task-memory_desc-ModelAFeatquery_qc.tsv")

    def test_summary_writer_excludes_unusable_rows_from_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            values_path = Path(tmpdir) / "group_ses-01_task-memory_desc-ModelAFeatquery_values.tsv"
            _write_extraction_summary_tables(
                _summary_layout([
                    self._summary_writer_row(subject_id="sub-002", usable=True, qc_flags="pass"),
                    self._summary_writer_row(
                        subject_id="sub-003",
                        usable=False,
                        qc_flags="missing_report_values",
                        warnings="Missing requested featquery report value(s): mean_cope.",
                    ),
                ]),
                values_path,
            )

            _values_header, values_rows = self._read_tsv(values_path)
            _qc_header, qc_rows = self._read_tsv(
                values_path.with_name("group_ses-01_task-memory_desc-ModelAFeatquery_qc.tsv")
            )

        self.assertEqual([row["subject_id"] for row in values_rows], ["002"])
        self.assertEqual([row["included_in_values"] for row in qc_rows], ["true", "false"])
        self.assertIn("missing_report_values", qc_rows[1]["exclude_reason"])

    def test_plan_only_featquery_extraction_from_explicit_masks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)

            plan = plan_roi_extraction(self._explicit_extraction_document(), context=context)

        action = plan.actions[0]
        self.assertFalse(plan.executed)
        self.assertEqual(action.backend, "fsl_featquery")
        self.assertIn("roi_extract/featquery_values/group/ses-01", str(action.table_path))
        self.assertEqual(action.metadata["missing_inputs"], [])
        self.assertEqual(action.metadata["command"][0], "featquery")
        self.assertFalse(action.table_path.exists())
        self.assertTrue(str(project_root) in str(action.mask_path))

    def test_plan_percent_signal_change_featquery_extraction_uses_p_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)

            plan = plan_roi_extraction(
                self._explicit_extraction_document(metrics=["percent_signal_change", "roi_voxel_count"], include_psc=True),
                context=context,
            )

        action = plan.actions[0]
        self.assertEqual(action.metrics, ("percent_signal_change", "roi_voxel_count"))
        self.assertIn("-p", action.metadata["command"])
        self.assertEqual(action.metadata["command"][-2], "-p")
        self.assertTrue(action.metadata["include_percent_signal_change"])

    def test_plan_mixed_raw_cope_and_percent_signal_change_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _root, _project_root, context = self._workspace_context(tmpdir)

            with self.assertRaisesRegex(ValueError, "separate extraction targets"):
                plan_roi_extraction(
                    self._explicit_extraction_document(metrics=["mean_cope", "percent_signal_change", "roi_voxel_count"]),
                    context=context,
                )

    def test_plan_reports_missing_feat_dir_and_roi_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _root, _project_root, context = self._workspace_context(tmpdir)

            plan = plan_roi_extraction(self._explicit_extraction_document(), context=context)

        action = plan.actions[0]
        self.assertEqual(action.metadata["missing_inputs"], ["feat_dir", "roi_mask"])
        self.assertTrue(any("FEAT directory is missing" in warning for warning in action.metadata["warnings"]))
        self.assertTrue(any("ROI mask is missing" in warning for warning in action.metadata["warnings"]))

    def test_roi_masks_can_be_discovered_from_roi_set_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            roi_document = self._coordinate_roi_document()
            build_plan = plan_roi_build(roi_document, context=context)
            mask_path = build_plan.actions[0].mask_path
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            mask_path.write_text("mask", encoding="utf-8")

            plan = plan_roi_extraction(
                self._roi_set_ref_extraction_document(),
                roi_set_document=roi_document,
                context=context,
            )

        self.assertEqual(len(plan.actions), 1)
        self.assertEqual(plan.actions[0].mask_path, mask_path)
        self.assertEqual(plan.actions[0].metadata["missing_inputs"], [])

    def test_old_fsl_roi_set_config_without_mask_source_uses_runtime_masks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_loso_fixed_effects_inputs(root)
            roi_document = self._published_loso_roi_document()
            extraction_document = self._published_mask_extraction_document()
            extraction_document["extraction_set"].pop("roi_mask_source")  # type: ignore[index]

            plan = plan_roi_extraction(
                extraction_document,
                roi_set_document=roi_document,
                context=context,
            )
            runtime_mask = plan_roi_build(roi_document, context=context).actions[0].mask_path

        self.assertEqual(len(plan.actions), 1)
        self.assertEqual(plan.actions[0].mask_path, runtime_mask)
        self.assertIn(".research-platform/roi-loso-flame1-runtime/rois/loso_modelA", str(plan.actions[0].mask_path))

    def test_explicit_roi_masks_override_published_mask_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            explicit_mask = self._write_explicit_mask(root)
            document = self._explicit_extraction_document()
            document["extraction_set"]["roi_mask_source"] = {"source": "roi_set_publication"}  # type: ignore[index]

            plan = plan_roi_extraction(document, context=context)

        self.assertEqual(plan.actions[0].mask_path, explicit_mask.resolve())

    def test_published_loso_masks_are_resolved_from_roi_publication(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_loso_fixed_effects_inputs(root)
            roi_document = self._published_loso_roi_document()
            expected_mask = self._write_published_loso_mask(root)

            plan = plan_roi_extraction(
                self._published_mask_extraction_document(),
                roi_set_document=roi_document,
                context=context,
            )

        self.assertEqual(len(plan.actions), 1)
        self.assertEqual(plan.actions[0].mask_path, expected_mask.resolve())
        self.assertIn("/roi-loso-flame1/masks/", str(plan.actions[0].mask_path))
        self.assertEqual(plan.actions[0].metadata["missing_inputs"], [])
        self.assertEqual(plan.actions[0].metadata["roi_sidecar"]["voxel_count"], 19)
        self.assertEqual(plan.actions[0].metadata["roi_sidecar"]["fallback_status"], "thresholded")

    def test_featquery_warns_only_for_an_identifiable_training_operand(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            image = self._write_feat_dir(root) / "stats/cope1.nii.gz"
            self._write_loso_fixed_effects_inputs(root)
            roi = self._published_loso_roi_document()
            self._write_published_loso_mask(root)
            doc = self._published_mask_extraction_document()
            job = plan_roi_build(roi, context=context).actions[0].metadata["loso_group_job"]
            for role, selected in ((job["heldout_input"], False), (job["training_inputs"][0], True)):
                image.unlink()
                image.hardlink_to(role["cope_path"])
                action, = plan_roi_extraction(doc, roi_set_document=roi, context=context).actions
                self.assertEqual("selection" in str(action.metadata["warnings"]), selected)

    def test_loso_mask_sidecar_matches_selected_build_job_without_requiring_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_loso_fixed_effects_inputs(root)
            roi = self._published_loso_roi_document()
            action = plan_roi_build(roi, context=context).actions[0]
            _write_test_nifti(action.mask_path, binary=True)
            published = self._write_published_loso_mask(root)
            for mask in (action.mask_path, published):
                doc = self._published_mask_extraction_document()
                if mask == action.mask_path:
                    del doc["extraction_set"]["roi_mask_source"]
                sidecar = build_roi_sidecar_path(mask)
                for claim in (
                    {"ROILabel": "SeedB"}, {"ROI": "Other"}, {"training_subjects": ["001"]},
                    {"TrainingSubjects": ["999"]}, {"RuntimeSidecar": {"training_subjects": ["sub-003"]}},
                    {"Subject": "002"}, {"source_contrast": "Other"}, {"ContrastName": "Other"},
                    {"cope_number": "2"}, {"FSLCOPE": True}, {"ContrastAlias": "Other"},
                ):
                    with self.subTest(mask=mask, claim=claim):
                        sidecar.write_text(json.dumps(claim))
                        self._refused_before_dispatch(doc, context, roi_set_document=roi)
                for claim in (
                    {},
                    {"ROI": "SeedA", "TrainingSubjects": ["sub-002"], "FSLCOPE": 1, "ContrastAlias": "CondA",
                     "RuntimeSidecar": {"training_subjects": ["002"], "subject_id": "001"}},
                ):
                    sidecar.write_text(json.dumps(claim))
                    plan = plan_roi_extraction(doc, context=context, roi_set_document=roi)
                    self.assertEqual(plan.actions[0].mask_path, mask)

    def test_published_loso_mask_execution_uses_normalized_sidecar_qc(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_loso_fixed_effects_inputs(root)
            roi_document = self._published_loso_roi_document()
            self._write_published_loso_mask(root)

            fake_execute = fake_featquery("Mean cope: 4.5\n")

            with (
                mock.patch(
                    "research_platform.neuro.fsl.featquery.subprocess.run",
                    side_effect=fake_execute,
                ),
                mock.patch(
                    "research_platform.neuro.roi_execution.shutil.which",
                    side_effect=fake_find_featquery,
                ) as find_fsl_tool,
            ):
                plan = run_roi_extraction(
                    self._published_mask_extraction_document(),
                    roi_set_document=roi_document,
                    context=context,
                )
            self.assertEqual([call.args[0] for call in find_fsl_tool.call_args_list], ["featquery"])

            _values_header, values_rows = self._read_tsv(plan.tables[0])

        self.assertEqual(values_rows[0]["mean_cope"], "4.5")
        self.assertEqual(values_rows[0]["roi_voxel_count"], "19")
        self.assertEqual(values_rows[0]["thresholded_peak"], "True")
        self.assertEqual(values_rows[0]["peak_x_mm"], "1")
        self.assertIn("/roi-loso-flame1/masks/", plan.actions[0].metadata["command"][-1])

    def test_duplicate_published_mask_destinations_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_loso_fixed_effects_inputs(root, models=("ModelA", "ModelB"))
            roi_document = self._published_loso_roi_document(models=["ModelA", "ModelB"])
            roi_document["roi_set"]["publication"]["mask_desc"] = "SameMask"  # type: ignore[index]

            with self.assertRaisesRegex(ValueError, "duplicate destination path"):
                plan_roi_extraction(
                    self._published_mask_extraction_document(),
                    roi_set_document=roi_document,
                    context=context,
                )

    def test_mocked_execution_writes_summary_table_with_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)

            fake_execute = fake_featquery("1 stats/cope1 117 -18.97 0 31.71 32.88 65.28 88.15 24.42 44 34 69 -2.0 -58.0 66.0\n")

            with (
                mock.patch(
                    "research_platform.neuro.fsl.featquery.subprocess.run",
                    side_effect=fake_execute,
                ),
                mock.patch(
                    "research_platform.neuro.roi_execution.shutil.which",
                    side_effect=fake_find_featquery,
                ) as find_fsl_tool,
            ):
                plan = run_roi_extraction(self._explicit_extraction_document(), context=context)
            self.assertEqual([call.args[0] for call in find_fsl_tool.call_args_list], ["featquery"])

            values_path, qc_path = plan.tables
            values_header, values_rows = self._read_tsv(values_path)
            qc_header, qc_rows = self._read_tsv(qc_path)

            self.assertTrue(values_path.exists())
            self.assertTrue(qc_path.exists())
            self.assertEqual(qc_path.name, values_path.name.replace("_values.tsv", "_qc.tsv"))
            self.assertNotIn("backend", values_header)
            self.assertNotIn("featquery_command", values_header)
            self.assertNotIn("usable", values_header)
            self.assertNotIn("qc_flags", values_header)
            self.assertNotIn("warnings", values_header)
            self.assertNotIn("mean_psc", values_header)
            self.assertEqual(values_rows[0]["subject_id"], "001")
            self.assertEqual(values_rows[0]["session_id"], "01")
            self.assertEqual(values_rows[0]["mean_cope"], "31.71")
            self.assertEqual(values_rows[0]["roi_voxel_count"], "117")
            self.assertIn("backend", qc_header)
            self.assertEqual(qc_rows[0]["backend"], "fsl_featquery")
            self.assertEqual(qc_rows[0]["mean_psc"], "")
            self.assertEqual(qc_rows[0]["usable"], "True")
            self.assertEqual(qc_rows[0]["included_in_values"], "true")
            self.assertEqual(qc_rows[0]["qc_flags"], "pass")
            self.assertEqual(qc_rows[0]["warnings"], "")
            self.assertIn("report.txt", qc_rows[0]["report_path"])
            self.assertIn("featquery", qc_rows[0]["featquery_command"])

    def test_changed_staged_report_cannot_be_promoted_with_earlier_values(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)
            document = self._explicit_extraction_document()
            output = plan_roi_extraction(document, context=context).actions[0].metadata["featquery_output_dir"]

            def change(*args, **kwargs):
                tables = _write_extraction_summary_tables(*args, **kwargs)
                next(root.rglob("report.txt")).write_text("Mean cope: 2\nVoxels: 19\n")
                return tables

            with (
                mock.patch(
                    "research_platform.neuro.fsl.featquery.subprocess.run",
                    side_effect=fake_featquery("Mean cope: 1\nVoxels: 19\n"),
                ),
                mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_featquery),
                mock.patch("research_platform.neuro.roi_execution._write_extraction_summary_tables", side_effect=change),
                self.assertRaisesRegex(RoiRuntimeOutputError, "report"),
            ):
                run_roi_extraction(document, context=context)
            self.assertFalse(Path(output).exists())

    def test_staged_psc_preserves_the_requested_cope_and_invalid_report_qc(self):
        for text in (
            "1 stats/cope1 19 0 0 1 1 2 3 0.5 1 2 3",
            "1 stats/cope2 19 0 0 1 1 2 3 0.5 1 2 3",
            "Mean PSC: 1\nMean PSC: 1.0000000000002",
        ):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as tmpdir:
                root, _, context = self._workspace_context(tmpdir)
                self._write_feat_dir(root, psc_count=19)
                self._write_explicit_mask(root)
                document = self._explicit_extraction_document(metrics=["percent_signal_change"])
                target = document["extraction_set"]["targets"][0]
                target["inputs"]["value_image"] = "stats/cope{cope}.nii.gz"

                with (
                    mock.patch(
                        "research_platform.neuro.fsl.featquery.subprocess.run", side_effect=fake_featquery(text),
                    ) as runner,
                    mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_featquery),
                ):
                    result = run_roi_extraction(document, context=context)
                runner.assert_called_once()
                self.assertEqual(runner.call_args.args[0][4], "stats/cope1")
                _, rows = self._read_tsv(result.tables[1])
                if text.startswith("1 stats/cope1"):
                    self.assertEqual(rows[0]["mean_psc"], "1.0")
                else:
                    self.assertEqual(rows[0]["usable"], "False")
                    self.assertEqual(rows[0]["mean_psc"], "")
                    self.assertIn("ambiguous_report_values", rows[0]["qc_flags"])

    def test_percent_signal_change_execution_writes_mean_psc_not_mean_cope(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root, psc_count=117)
            self._write_explicit_mask(root)
            document = self._explicit_extraction_document(metrics=["percent_signal_change", "roi_voxel_count"], include_psc=True)

            fake_execute = fake_featquery("1 stats/cope1 117 0 0 1.25 1.10 2.5 3.0 0.9 2 3 4 -2.0 -58.0 66.0\n")

            with (
                mock.patch(
                    "research_platform.neuro.fsl.featquery.subprocess.run",
                    side_effect=fake_execute,
                ),
                mock.patch(
                    "research_platform.neuro.roi_execution.shutil.which",
                    side_effect=fake_find_featquery,
                ) as find_fsl_tool,
            ):
                plan = run_roi_extraction(document, context=context)
            self.assertEqual([call.args[0] for call in find_fsl_tool.call_args_list], ["featquery"])

            values_header, values_rows = self._read_tsv(plan.tables[0])
            _qc_header, qc_rows = self._read_tsv(plan.tables[1])

        self.assertIn("mean_psc", values_header)
        self.assertNotIn("mean_cope", values_header)
        self.assertEqual(values_rows[0]["mean_psc"], "1.25")
        self.assertEqual(qc_rows[0]["mean_psc"], "1.25")
        self.assertEqual(qc_rows[0]["mean_cope"], "")
        self.assertIn("-p", plan.actions[0].metadata["command"])

    def test_featquery_execution_publishes_bidslike_tables_when_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)
            document = self._explicit_extraction_document()
            extraction_set = document["extraction_set"]  # type: ignore[index]
            extraction_set["direction"] = "AP"  # type: ignore[index]
            extraction_set["resolution"] = "2"  # type: ignore[index]
            extraction_set["publication"] = {  # type: ignore[index]
                "enabled": True,
                "layout": "loso_flame1_bidslike",
                "root": {"root_ref": "artifacts_root", "path": "roi-loso-flame1"},
                "table_desc": "{model}LOSOFlame1Featquery",
                "existing_output": "replace",
            }
            extraction_set["runtime"] = {"existing_output": "replace"}  # type: ignore[index]

            fake_execute = fake_featquery("1 stats/cope1 117 -18.97 0 31.71 32.88 65.28 88.15 24.42 44 34 69 -2.0 -58.0 66.0\n")

            with (
                mock.patch(
                    "research_platform.neuro.fsl.featquery.subprocess.run",
                    side_effect=fake_execute,
                ),
                mock.patch(
                    "research_platform.neuro.roi_execution.shutil.which",
                    side_effect=fake_find_featquery,
                ) as find_fsl_tool,
            ):
                run_roi_extraction(document, context=context)
                run_roi_extraction(document, context=context)
            self.assertEqual(
                [call.args[0] for call in find_fsl_tool.call_args_list],
                ["featquery", "featquery"],
            )

            published_root = root / "artifacts" / "roi-loso-flame1"
            values_path = (
                published_root
                / "tables"
                / "group"
                / "ses-01"
                / "func"
                / "ses-01_task-memory_dir-AP_desc-ModelALOSOFlame1Featquery_roistats.tsv"
            )
            qc_path = values_path.with_name("ses-01_task-memory_dir-AP_desc-ModelALOSOFlame1FeatqueryQC_roistats.tsv")
            values_exists = values_path.exists()
            qc_exists = qc_path.exists()
            values_json = json.loads(values_path.with_suffix(".json").read_text(encoding="utf-8"))
            qc_json = json.loads(qc_path.with_suffix(".json").read_text(encoding="utf-8"))
            dataset = json.loads((published_root / "dataset_description.json").read_text(encoding="utf-8"))

        self.assertTrue(values_exists)
        self.assertTrue(qc_exists)
        self.assertEqual(dataset["ContrastAliases"], {"CondA": "CondA"})
        self.assertIn("Columns", values_json)
        self.assertIn("mean_cope", values_json["Columns"])
        self.assertEqual(values_json["ROIExtraction"]["Backend"], "fsl_featquery")
        self.assertEqual(qc_json["Description"], "QC/audit ROI extraction table.")

    def test_featquery_execution_cleanup_removes_runtime_tables_after_publication(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)
            document = self._explicit_extraction_document()
            extraction_set = document["extraction_set"]  # type: ignore[index]
            extraction_set["direction"] = "AP"  # type: ignore[index]
            extraction_set["outputs"] = {"root_ref": "artifacts_root", "path": "roi-runtime", "format": "tsv"}  # type: ignore[index]
            extraction_set["runtime"] = {"cleanup": {"after_extraction": "extraction_runtime"}}  # type: ignore[index]
            extraction_set["publication"] = {  # type: ignore[index]
                "enabled": True,
                "layout": "loso_flame1_bidslike",
                "root": {"root_ref": "artifacts_root", "path": "roi-loso-flame1"},
                "table_desc": "{model}LOSOFlame1Featquery",
            }

            fake_execute = fake_featquery("Mean cope: 4.5\nVoxels = 19\n")

            with (
                mock.patch(
                    "research_platform.neuro.fsl.featquery.subprocess.run",
                    side_effect=fake_execute,
                ),
                mock.patch(
                    "research_platform.neuro.roi_execution.shutil.which",
                    side_effect=fake_find_featquery,
                ) as find_fsl_tool,
            ):
                plan = run_roi_extraction(document, context=context)
            self.assertEqual([call.args[0] for call in find_fsl_tool.call_args_list], ["featquery"])

            runtime_table_root = root / "artifacts" / "roi-runtime" / "roi_extract" / "featquery_values"
            published_root = root / "artifacts" / "roi-loso-flame1"
            published_tables = list((published_root / "tables").rglob("*_roistats.tsv"))

        self.assertFalse(runtime_table_root.exists())
        self.assertTrue(published_tables)
        self.assertEqual(plan.cleanup[0]["scope"], "extraction_set")
        self.assertEqual(plan.cleanup[0]["policy"], "extraction_runtime")
        self.assertEqual(plan.cleanup[0]["targets"][0]["status"], "removed")

    def test_managed_publication_retains_runtime_when_ownership_or_names_conflict(self):
        for case in ("unrelated", "other_table", "duplicate", "pair", "psc_mask"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmpdir:
                root, _, context = self._workspace_context(tmpdir)
                self._write_feat_dir(root, psc_count=19 if case == "psc_mask" else None)
                self._write_explicit_mask(root)
                document = self._explicit_extraction_document()
                fields = document["extraction_set"]
                fields["runtime"] = {"cleanup": {"after_extraction": "extraction_runtime"}}
                fields["publication"] = {"enabled": True, "root": {"root_ref": "artifacts_root", "path": "public"}}
                target = fields["targets"][0]
                runtime = root / "artifacts/roi-derivatives/roi_extract/featquery_values"
                report = "Mean cope: 4.5\nVoxels = 19\n"
                if case == "psc_mask":
                    mask = runtime / "provided.nii.gz"
                    _write_test_nifti(mask, binary=True)
                    target["roi_masks"][0].update(
                        root_ref="artifacts_root", pattern=str(mask.relative_to(context.artifacts_root)),
                    )
                    target.update(metrics=["percent_signal_change", "roi_voxel_count"],
                                  featquery={"include_percent_signal_change": True})
                    report = "Mean PSC: 1.5\nVoxels = 19\n"
                if case == "duplicate":
                    other = deepcopy(target)
                    other.update(name="Other", desc="Other", featquery_output_name="fq_other")
                    fields["targets"].append(other)
                elif case != "psc_mask":
                    runtime.mkdir(parents=True)
                    (runtime / "unrelated").write_text("keep")
                if case == "pair":
                    fields["session"] = "ses-89"
                    target.update(session="ses-01", outputs={"summary_table": "custom/part_qc_table.tsv"})
                if case == "other_table":
                    target["outputs"] = {"summary_table": "custom/values.tsv"}
                with (
                    mock.patch("research_platform.neuro.fsl.featquery.subprocess.run",
                               side_effect=fake_featquery(report)),
                    mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_featquery),
                    mock.patch("research_platform.neuro.roi_cleanup.shutil") as cleanup,
                ):
                    if case == "duplicate":
                        with self.assertRaisesRegex(ValueError, "duplicate"):
                            run_roi_extraction(document, context=context)
                        self.assertEqual(len(list(runtime.rglob("*.tsv"))), 4)
                    else:
                        result = run_roi_extraction(document, context=context)
                        self.assertTrue(all(path.exists() for path in result.tables))
                        if case == "psc_mask":
                            self.assertEqual(result.cleanup[0]["targets"][0]["reason"], "protected_input")
                        published = list((root / "artifacts/public").rglob("*.tsv"))
                        self.assertEqual(len(published), 2)
                        self.assertTrue(all("ses-01" in path.name for path in published))
                    cleanup.rmtree.assert_not_called()

    def test_managed_publication_verifies_runtime_and_published_tables_before_cleanup(self):
        from dataclasses import replace
        from research_platform.neuro import roi_publication

        original = roi_publication.publish_loso_featquery_extraction_result
        for case in ("scope", "input", "published", "metadata", "directory"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmpdir:
                root, _, context = self._workspace_context(tmpdir)
                self._write_feat_dir(root)
                self._write_explicit_mask(root)
                document = self._explicit_extraction_document()
                fields = document["extraction_set"]
                fields["runtime"] = {"cleanup": {"after_extraction": "extraction_runtime"}}
                fields["publication"] = {"enabled": True, "root": {"root_ref": "artifacts_root", "path": "public"}}

                def substitute(*args, **kwargs):
                    table = kwargs["tables"][0]
                    prior = table.read_bytes()
                    if case == "input":
                        table.write_bytes(prior.replace(b"4.5", b"9.5"))
                    try:
                        result = original(*args, **kwargs)
                    finally:
                        if case == "input":
                            table.write_bytes(prior)
                    if case == "scope":
                        foreign = result.root / "other.tsv"
                        foreign.write_text("unrelated")
                        return replace(result, paths=(*result.paths[:-1], foreign))
                    if case == "directory":
                        table.unlink()
                        table.mkdir()
                        (table / "unrelated").write_text("keep")
                    if case in {"published", "metadata"}:
                        suffix = ".tsv" if case == "published" else ".json"
                        next(path for path in result.paths if path.suffix == suffix).write_text("changed")
                    return result

                with (
                    mock.patch("research_platform.neuro.fsl.featquery.subprocess.run",
                               side_effect=fake_featquery("Mean cope: 4.5\nVoxels = 19\n")),
                    mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_featquery),
                    mock.patch.object(roi_publication, "publish_loso_featquery_extraction_result", side_effect=substitute),
                    mock.patch("research_platform.neuro.roi_cleanup.shutil") as cleanup,
                ):
                    with self.assertRaises(roi_publication.RoiPublicationError):
                        run_roi_extraction(document, context=context)
                    cleanup.rmtree.assert_not_called()
                    if case == "input":
                        self.assertFalse((context.artifacts_root / "public").exists())

    def test_cleanup_refuses_a_committed_table_replaced_by_a_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            table = root / "artifacts/runtime/roi_extract/demo/values.tsv"
            table.mkdir(parents=True)
            (table / "unrelated").write_text("retain")
            document = self._cleanup_extraction_document(
                "demo", outputs={"root_ref": "artifacts_root", "path": "runtime"},
                cleanup={"after_extraction": "extraction_runtime"},
            )
            with mock.patch("research_platform.neuro.roi_cleanup.shutil") as cleanup:
                result = cleanup_after_loso_featquery_extraction(
                    document, roi_set_document=None, context=context, publication_complete=True,
                    publication_root=root / "public", _managed_outputs={table: "file"},
                )
            cleanup.rmtree.assert_not_called()
            self.assertEqual(result[0]["targets"][0]["reason"], "unverified_contents")

    def test_cleanup_refuses_linked_targets_or_uncertain_publication(self):
        for case in ("leaf", "parent", "root", "null", "truthy", "alias", "unconfirmed"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmpdir:
                root, _, context = self._workspace_context(tmpdir)
                runtime = root / "artifacts/runtime"
                target = runtime / "roi_extract/demo"
                outside = runtime / "other" if case != "root" else root / "other"
                outside.mkdir(parents=True)
                if case in {"leaf", "parent", "root"}:
                    link = {"leaf": target, "parent": target.parent, "root": runtime}[case]
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(outside, target_is_directory=True)
                target.mkdir(parents=True, exist_ok=True)
                document = self._cleanup_extraction_document(
                    "demo", outputs={"root_ref": "artifacts_root", "path": "runtime"},
                    cleanup={"after_extraction": "extraction_runtime"},
                )
                published = None if case == "null" else root / "public"
                if case == "alias":
                    published = target.with_name("DEMO")
                with mock.patch("research_platform.neuro.roi_cleanup.shutil") as cleanup:
                    ownership = {} if case == "unconfirmed" else {"confirm_runtime_ownership": True}
                    result = cleanup_after_loso_featquery_extraction(
                        document, roi_set_document=None, context=context, **ownership,
                        publication_complete=1 if case == "truthy" else True, publication_root=published,
                    )
                    cleanup.rmtree.assert_not_called()
                    if case == "unconfirmed":
                        self.assertEqual(result[0]["reason"], "runtime_ownership_unconfirmed")

    def test_cleanup_cache_only_removes_only_current_loso_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            runtime_root = root / "artifacts" / "roi-runtime"
            current_cache = runtime_root / ".cache" / "loso_groupmaps" / "loso_modelA"
            current_groupmaps = runtime_root / "loso_groupmaps" / "loso_modelA"
            current_rois = runtime_root / "rois" / "loso_modelA"
            sibling_cache = runtime_root / ".cache" / "loso_groupmaps" / "other_rois"
            for path in (current_cache, current_groupmaps, current_rois, sibling_cache):
                path.mkdir(parents=True)
                (path / "keep.txt").write_text("x", encoding="utf-8")
            document = self._cleanup_roi_document(
                "loso_modelA",
                outputs={"root_ref": "artifacts_root", "path": "roi-runtime"},
                cleanup={"after_roi_build": "cache_only"},
            )

            cleanup = cleanup_after_loso_roi_build(
                document,
                context=context,
                publication_complete=True,
                publication_root=root / "artifacts" / "roi-loso-flame1",
                confirm_runtime_ownership=True,
            )
            current_cache_exists = current_cache.exists()
            current_groupmaps_exists = current_groupmaps.exists()
            current_rois_exists = current_rois.exists()
            sibling_cache_exists = sibling_cache.exists()

        self.assertFalse(current_cache_exists)
        self.assertTrue(current_groupmaps_exists)
        self.assertTrue(current_rois_exists)
        self.assertTrue(sibling_cache_exists)
        self.assertEqual(cleanup[0]["targets"][0]["status"], "removed")

    def test_cleanup_roi_runtime_after_build_preserves_sibling_roi_sets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            runtime_root = root / "artifacts" / "roi-runtime"
            current_paths = (
                runtime_root / ".cache" / "loso_groupmaps" / "loso_modelA",
                runtime_root / "loso_groupmaps" / "loso_modelA",
                runtime_root / "rois" / "loso_modelA",
            )
            sibling_paths = (
                runtime_root / ".cache" / "loso_groupmaps" / "other_rois",
                runtime_root / "loso_groupmaps" / "other_rois",
                runtime_root / "rois" / "other_rois",
            )
            for path in (*current_paths, *sibling_paths):
                path.mkdir(parents=True)
                (path / "keep.txt").write_text("x", encoding="utf-8")
            document = self._cleanup_roi_document(
                "loso_modelA",
                outputs={"root_ref": "artifacts_root", "path": "roi-runtime"},
                cleanup={"after_roi_build": "roi_runtime"},
            )

            cleanup = cleanup_after_loso_roi_build(
                document,
                context=context,
                publication_complete=True,
                publication_root=root / "artifacts" / "roi-loso-flame1",
                confirm_runtime_ownership=True,
            )
            current_exists = tuple(path.exists() for path in current_paths)
            sibling_exists = tuple(path.exists() for path in sibling_paths)

        self.assertTrue(all(not exists for exists in current_exists))
        self.assertTrue(all(sibling_exists))
        self.assertEqual(cleanup[0]["policy"], "roi_runtime")
        self.assertEqual({target["status"] for target in cleanup[0]["targets"]}, {"removed"})

    def test_cleanup_reports_missing_targets_without_failing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            document = self._cleanup_roi_document(
                "loso_modelA",
                outputs={"root_ref": "artifacts_root", "path": "roi-runtime"},
                cleanup={"after_roi_build": "roi_runtime"},
            )

            cleanup = cleanup_after_loso_roi_build(
                document,
                context=context,
                publication_complete=True,
                publication_root=root / "artifacts" / "roi-loso-flame1",
                confirm_runtime_ownership=True,
            )

        self.assertEqual(cleanup[0]["status"], "skipped")
        self.assertEqual({target["status"] for target in cleanup[0]["targets"]}, {"missing"})

    def test_cleanup_extraction_runtime_removes_only_current_extraction_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            runtime_root = root / "artifacts" / "roi-runtime"
            current = runtime_root / "roi_extract" / "featquery_values"
            sibling = runtime_root / "roi_extract" / "other_values"
            for path in (current, sibling):
                path.mkdir(parents=True)
                (path / "table.tsv").write_text("x", encoding="utf-8")
            document = self._cleanup_extraction_document(
                "featquery_values",
                outputs={"root_ref": "artifacts_root", "path": "roi-runtime"},
                cleanup={"after_extraction": "extraction_runtime"},
            )

            cleanup = cleanup_after_loso_featquery_extraction(
                document,
                roi_set_document=None,
                context=context,
                publication_complete=True,
                publication_root=root / "artifacts" / "roi-loso-flame1",
                confirm_runtime_ownership=True,
            )
            current_exists = current.exists()
            sibling_exists = sibling.exists()

        self.assertFalse(current_exists)
        self.assertTrue(sibling_exists)
        self.assertEqual(cleanup[0]["targets"][0]["status"], "removed")

    def test_cleanup_roi_runtime_after_extraction_preserves_siblings(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            runtime_root = root / "artifacts" / "roi-runtime"
            current_paths = (
                runtime_root / ".cache" / "loso_groupmaps" / "loso_modelA",
                runtime_root / "loso_groupmaps" / "loso_modelA",
                runtime_root / "rois" / "loso_modelA",
            )
            sibling_paths = (
                runtime_root / ".cache" / "loso_groupmaps" / "other_rois",
                runtime_root / "loso_groupmaps" / "other_rois",
                runtime_root / "rois" / "other_rois",
            )
            for path in (*current_paths, *sibling_paths):
                path.mkdir(parents=True)
                (path / "keep.txt").write_text("x", encoding="utf-8")
            extraction_document = self._cleanup_extraction_document(
                "featquery_values",
                outputs={"root_ref": "artifacts_root", "path": "roi-runtime"},
            )
            roi_document = self._cleanup_roi_document(
                "loso_modelA",
                outputs={"root_ref": "artifacts_root", "path": "roi-runtime"},
                cleanup={"after_extraction": "roi_runtime"},
            )

            cleanup = cleanup_after_loso_featquery_extraction(
                extraction_document,
                roi_set_document=roi_document,
                context=context,
                publication_complete=True,
                publication_root=root / "artifacts" / "roi-loso-flame1",
                confirm_runtime_ownership=True,
            )
            current_exists = tuple(path.exists() for path in current_paths)
            sibling_exists = tuple(path.exists() for path in sibling_paths)

        self.assertTrue(all(not exists for exists in current_exists))
        self.assertTrue(all(sibling_exists))
        self.assertEqual(cleanup[0]["scope"], "roi_set")
        self.assertEqual({target["status"] for target in cleanup[0]["targets"]}, {"removed"})

    def test_cleanup_skips_when_publication_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            runtime_root = root / "artifacts" / "roi-runtime"
            current_cache = runtime_root / ".cache" / "loso_groupmaps" / "loso_modelA"
            current_cache.mkdir(parents=True)
            document = self._cleanup_roi_document(
                "loso_modelA",
                outputs={"root_ref": "artifacts_root", "path": "roi-runtime"},
                cleanup={"after_roi_build": "cache_only"},
            )

            cleanup = cleanup_after_loso_roi_build(
                document,
                context=context,
                publication_complete=False,
                publication_root=root / "artifacts" / "roi-loso-flame1",
            )
            current_cache_exists = current_cache.exists()

        self.assertTrue(current_cache_exists)
        self.assertEqual(cleanup[0]["status"], "skipped")
        self.assertEqual(cleanup[0]["reason"], "publication_incomplete")

    def test_cleanup_skips_when_publication_is_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            runtime_root = root / "artifacts" / "roi-runtime"
            current_rois = runtime_root / "rois" / "loso_modelA"
            current_rois.mkdir(parents=True)
            document = self._cleanup_roi_document(
                "loso_modelA",
                outputs={"root_ref": "artifacts_root", "path": "roi-runtime"},
                cleanup={"after_roi_build": "roi_runtime"},
            )

            cleanup = cleanup_after_loso_roi_build(
                document,
                context=context,
                publication_complete=False,
                publication_root=None,
            )
            current_rois_exists = current_rois.exists()

        self.assertTrue(current_rois_exists)
        self.assertEqual(cleanup[0]["status"], "skipped")
        self.assertEqual(cleanup[0]["reason"], "publication_incomplete")

    def test_cleanup_skips_when_roi_publication_result_is_missing_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            runtime_root = root / "dataset" / "derivatives" / ".research-platform" / "roi-loso-flame1-runtime"
            current_rois = runtime_root / "rois" / "loso_modelA"
            current_rois.mkdir(parents=True)
            action = SimpleNamespace(
                family="loso_group_map",
                roi_label="SeedA",
                mask_path=runtime_root / "rois" / "loso_modelA" / "missing_mask.nii.gz",
                sidecar_path=runtime_root / "rois" / "loso_modelA" / "missing_mask.json",
                metadata={
                    "entities": {
                        "subject_id": "001",
                        "session_id": "01",
                        "task_id": "memory",
                        "direction": "AP",
                        "space": "MNI152NLin6Asym",
                        "resolution": "2",
                        "model": "ModelA",
                    },
                    "roi_parameters": {"sphere_radius_mm": 6},
                    "loso_group_job": {
                        "contrast": {"contrast_id": "CondA", "cope_number": 1, "desc": "CondA"},
                        "zstat_path": runtime_root / "loso_groupmaps" / "missing_zstat.nii.gz",
                        "heldout_subject": "001",
                        "session_id": "01",
                        "task_id": "memory",
                        "model": "ModelA",
                        "group_mask_path": root / "missing_group_mask.nii.gz",
                        "training_inputs": [],
                    },
                },
            )
            document = self._published_loso_roi_document()
            document["roi_set"]["runtime"] = {"cleanup": {"after_roi_build": "roi_runtime"}}  # type: ignore[index]

            publication = publish_loso_roi_build_result(document, actions=[action], context=context)
            cleanup = cleanup_after_loso_roi_build(
                document,
                context=context,
                publication_complete=publication.complete,
                publication_root=publication.root,
            )
            current_rois_exists = current_rois.exists()

        self.assertFalse(publication.complete)
        self.assertTrue(publication.missing_sources)
        self.assertTrue(current_rois_exists)
        self.assertEqual(cleanup[0]["status"], "skipped")
        self.assertEqual(cleanup[0]["reason"], "publication_incomplete")

    def test_old_configs_without_cleanup_do_not_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            runtime_root = root / "artifacts" / "roi-runtime"
            current_cache = runtime_root / ".cache" / "loso_groupmaps" / "loso_modelA"
            current_cache.mkdir(parents=True)
            document = self._cleanup_roi_document("loso_modelA", outputs={"root_ref": "artifacts_root", "path": "roi-runtime"})

            cleanup = cleanup_after_loso_roi_build(
                document,
                context=context,
                publication_complete=True,
                publication_root=root / "artifacts" / "roi-loso-flame1",
                confirm_runtime_ownership=True,
            )
            current_cache_exists = current_cache.exists()

        self.assertEqual(cleanup, ())
        self.assertTrue(current_cache_exists)

    def test_featquery_publication_accepts_env_resolved_personal_paths_after_raw_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_derivatives_root = root / "dataset" / "derivatives"
            context = RoiExecutionContext(
                workspace_root=root,
                project_root=root / "project" / "project-demo",
                artifacts_root=root / "artifacts",
                project_name="project-demo",
                root_refs={"dataset_derivatives_root": dataset_derivatives_root},
            )
            table_path = root / "artifacts" / "roi-runtime" / "group_ses-01_task-memory_desc-ModelA_values.tsv"
            table_path.parent.mkdir(parents=True, exist_ok=True)
            table_path.write_text("subject_id\tmean_cope\n001\t4.5\n", encoding="utf-8")
            raw_document = self._explicit_extraction_document()
            resolved_document = self._explicit_extraction_document()
            raw_extraction = raw_document["extraction_set"]  # type: ignore[index]
            resolved_extraction = resolved_document["extraction_set"]  # type: ignore[index]
            raw_extraction["outputs"] = {"root": "${ROI_DERIV_ROOT:-}", "format": "tsv"}  # type: ignore[index]
            raw_extraction["publication"] = {  # type: ignore[index]
                "enabled": True,
                "layout": "loso_flame1_bidslike",
                "root": {"root_ref": "dataset_derivatives_root", "path": "roi-loso-flame1"},
                "table_desc": "{model}LOSOFlame1Featquery",
            }
            resolved_extraction["outputs"] = {"root": "/mnt/ExampleDataset/derivatives/roi-runtime", "format": "tsv"}  # type: ignore[index]
            resolved_extraction["publication"] = dict(raw_extraction["publication"])  # type: ignore[index]
            raw_target = raw_extraction["targets"][0]  # type: ignore[index]
            resolved_target = resolved_extraction["targets"][0]  # type: ignore[index]
            raw_target["inputs"] = {  # type: ignore[index]
                "feat_dir": "${ROI_FEAT_ROOT:-}/{subject_dir}/{session_dir}/func/example.feat",
                "value_image": "stats/cope{cope}",
            }
            resolved_target["inputs"] = {  # type: ignore[index]
                "feat_dir": "/mnt/ExampleDataset/derivatives/fsl/feat/{subject_dir}/{session_dir}/func/example.feat",
                "value_image": "stats/cope{cope}",
            }
            action = SimpleNamespace(
                backend="fsl_featquery",
                roi_label="SeedA",
                table_path=table_path,
                metrics=("mean_cope",),
                metadata={
                    "session_id": "01",
                    "task_id": "memory",
                    "direction": "AP",
                    "model": "ModelA",
                    "source_contrast": "CondA",
                    "cope": "1",
                },
            )

            validation_errors = validate_extraction_set_document(resolved_document, personal_path_document=raw_document)
            published = publish_loso_featquery_extraction(
                resolved_document,
                roi_set_document=None,
                actions=[action],
                tables=[table_path],
                context=context,
            )
            published_root = dataset_derivatives_root / "roi-loso-flame1"
            dataset_exists = (published_root / "dataset_description.json").exists()

        self.assertEqual(validation_errors, [])
        self.assertTrue(published)
        self.assertTrue(dataset_exists)
        self.assertTrue(any(path.name.endswith("_roistats.tsv") for path in published))

    def test_featquery_target_aliases_select_the_same_participant_for_files_and_dispatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            feat = self._write_feat_dir(root)
            mask = self._write_explicit_mask(root)
            other_feat = Path(str(feat).replace("sub-001", "sub-002"))
            other_mask = Path(str(mask).replace("sub-001", "sub-002"))
            _write_test_nifti(other_feat / "stats/cope1.nii.gz", binary=False)
            _write_test_nifti(other_mask, binary=True)
            for key in ("subject", "subject_id", "subject_ids"):
                doc = self._explicit_extraction_document()
                target = doc["extraction_set"]["targets"][0]
                target[key] = ["sub-002"] if key == "subject_ids" else "002"
                with self.subTest(key=key):
                    plan = plan_roi_extraction(doc, context=context)
                    self.assertEqual(plan.actions[0].mask_path, other_mask)
                    self.assertEqual(plan.actions[0].metadata["subject_id"], "002")
            sidecar = build_roi_sidecar_path(other_mask)
            sidecar.write_text('{"HeldOutSubject":"001"}')
            with self.subTest(mismatch=True):
                self._refused_before_dispatch(doc, context)
            sidecar.write_text('{"HeldOutSubject":"002"}')
            with (
                mock.patch("research_platform.neuro.fsl.featquery.subprocess.run",
                           side_effect=fake_featquery("Mean cope: 2\nVoxels: 19")) as runner,
                mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_featquery),
            ):
                plan = run_roi_extraction(doc, context=context)
            self.assertEqual(runner.call_args.args[0][2], str(other_feat))
            self.assertEqual(runner.call_args.args[0][-1], str(other_mask))
            self.assertEqual(self._read_tsv(plan.tables[0])[1][0]["subject_id"], "002")
            json.dumps(plan.to_dict(), allow_nan=False)

    def test_featquery_entity_overrides_and_optional_dimensions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            self._write_explicit_mask(root)
            doc = self._explicit_extraction_document()
            settings = doc["extraction_set"]
            target = settings["targets"][0]
            target.update(session_id="ses-02", tasks=["learn"], model_ids=["ModelB"], subject="001")
            target["inputs"]["feat_dir"] = "{subject_dir}/{session_dir}/{task_id}-{model_id}.feat"
            target["missing"] = {"feat_dir": "warn", "roi_mask": "warn"}
            action = plan_roi_extraction(doc, context=context).actions[0]
            self.assertTrue(action.metadata["feat_dir"].endswith("sub-001/ses-02/learn-ModelB.feat"))
            self.assertEqual(action.metadata["session_id"], "02")
            self.assertEqual(action.metadata["model"], "ModelB")
            self.assertEqual(action.metadata["task_id"], "learn")
            for key in ("session", "model"):
                del settings[key]
            del target["model_ids"], target["session_id"]
            target["inputs"]["feat_dir"] = "{subject_dir}/{task_id}.feat"
            target["roi_masks"][0]["pattern"] = "{subject_dir}/mask.nii.gz"
            action = plan_roi_extraction(doc, context=context).actions[0]
            self.assertIsNone(action.metadata["session_id"])
            self.assertIsNone(action.metadata["model"])

    def test_featquery_bad_selectors_cannot_fall_back_to_shared_values(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)
            for invalid in (
                {"subject_id": "002", "subjects": ["001"]}, {"subjects": ["001", "sub-001"]},
                {"session_id": False}, {"task_id": None}, {"model_id": ["ModelA", "ModelA"]},
                *({"subject": value} for value in ([], [""], None, False, 1, "sub-sub-001", ["001", None])),
            ):
                doc = self._explicit_extraction_document()
                doc["extraction_set"]["targets"][0].update(invalid)
                with self.subTest(invalid=invalid):
                    self._refused_before_dispatch(doc, context)

    def test_sidecar_json_zero_exponents_and_subnormals_survive_serialization(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            sidecar = build_roi_sidecar_path(self._write_explicit_mask(root))
            sidecar.write_text('{"PeakCoordinate":[-0.0e-400,0E500,5e-324],"meta":[1e-300]}')
            plan = plan_roi_extraction(self._explicit_extraction_document(), context=context)
            data = json.loads(json.dumps(plan.to_dict(), allow_nan=False))
            peak = data["actions"][0]["metadata"]["roi_sidecar"]["loso_peak_coordinate"]
            self.assertEqual(peak, [-0.0, 0, 5e-324])

    def test_invalid_mask_sidecar_refuses_dispatch_and_output_writes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            feat = self._write_feat_dir(root, psc_count=125)
            original = set(feat.iterdir())
            sidecar = build_roi_sidecar_path(self._write_explicit_mask(root))
            raw = self._explicit_extraction_document()
            psc = self._explicit_extraction_document(metrics=["percent_signal_change", "roi_voxel_count"], include_psc=True)
            for evidence in (
                "{", "[]", '{"VoxelCount":1,"VoxelCount":125}', '{"QCFlags":["fail"],"QCFlags":["pass"]}',
                '{"meta":{"nested":[1e309]}}', '{"PeakZStatistic":-1e-400}', '{"PeakCoordinate":[1.234e-400,1,2]}',
                '{"PeakZStatistic":1e-400}', '{"meta":1e-99999999999999999999999999999999999999999}',
                {"VoxelCount": 125, "RuntimeSidecar": {"voxel_count": 1}},
                {"voxel_count": 125, "VoxelCount": 2}, {"RuntimeSidecar": []},
                {"QCFlags": "fail"}, {"qc_flags": [None]}, {"qc_flags": ["pass;FAIL"]},
                {"QCFlags": ["pass"], "RuntimeSidecar": {"qc_flags": ["FAIL"]}},
                {"QCFlags": ["FAIL"], "qc_flags": ["pass"]},
                {"runtime_sidecar": {"QCFlags": ["FAIL"]}, "QCFlags": ["pass"]},
                {"QCFlags": ["pass", "FAIL"]}, {"QCFlags": []}, {"QCFlags": ["PASS", "fail:bad"]},
                {"voxel_count": "0125"}, {"voxel_count": " 125"}, {"QCFlags": {"fail": True}},
                {"HeldOutSubject": "sub-1"}, {"held_out_subject": "sub-sub-001"},
                {"RuntimeSidecar": {"HeldOutSubject": "002"}, "held_out_subject": "001"},
                {"Subject": "002", "AnalysisLevel": "participant"},
                {"Subject": "001", "AnalysisLevel": "participant", "RuntimeSidecar": {"subject_id": "002"}},
                {"HeldOutSubject": "001", "RuntimeSidecar": {"subject_id": "002"}},
                {"HeldOutSubject": "001", "Subject": "002"},
                {"HeldOutSubject": "001", "training_subjects": ["001", "002"]},
                {"HeldOutSubject": "001", "TrainingSubjects": ["005", "sub-005"]},
                {"HeldOutSubject": "001", "RuntimeSidecar": {"training_subjects": []}},
                {"HeldOutSubject": "001", "training_subjects": "002"},
                {"HeldOutSubject": "001", "training_subjects": ["002"], "TrainingSubjects": ["003"]},
                {"PeakCoordinate": [1, 2]}, {"PeakZStatistic": "unknown"},
                {"shape": [5, 5, 4]}, {"shape": [5.0, 5, 5]}, {"voxel_count": 125, "shape": []},
                *({"voxel_count": value} for value in (
                    None, -1, 0, 124, 126, True, 125.4, 125.0, "125.0", "unknown", float("inf"), float("nan"),
                )),
            ):
                sidecar.write_text(evidence if isinstance(evidence, str) else json.dumps(evidence))
                for doc in (raw, psc):
                    with self.subTest(evidence=evidence, metrics=doc["extraction_set"]["targets"][0]["metrics"]):
                        self._refused_before_dispatch(doc, context)
            self.assertEqual(set(feat.iterdir()), original)
            self.assertFalse(context.artifacts_root.exists())

    def test_mask_counts_are_distinct_from_report_counts_and_failed_qc_is_excluded(self):
        for psc, flags in ((False, ["pass"]), (True, ["pass"]), (False, ["FAIL_min_voxels"])):
            with self.subTest(psc=psc, flags=flags), tempfile.TemporaryDirectory() as tmpdir:
                root, _, context = self._workspace_context(tmpdir)
                self._write_feat_dir(root, psc_count=19 if psc else None)
                mask = self._write_explicit_mask(root)
                build_roi_sidecar_path(mask).write_text(json.dumps({
                    "HeldOutSubject": "001", "Subject": "sub-001", "TrainingSubjects": ["sub-002", "003"],
                    "ContrastName": "IndependentLocalizer", "ROILabel": "Anatomical", "Extra": {"unknown": True},
                    "RuntimeSidecar": {"VoxelCount": "125", "held_out_subject": "sub-001",
                                       "QCFlags": flags, "training_subjects": ["002", "sub-003"]},
                }))
                doc = self._explicit_extraction_document(
                    metrics=["percent_signal_change" if psc else "mean_cope", "roi_voxel_count"], include_psc=psc,
                )
                report = ("Mean PSC" if psc else "Mean cope") + ": 1\nVoxels: 19"
                with (
                    mock.patch("research_platform.neuro.fsl.featquery.subprocess.run", side_effect=fake_featquery(report)),
                    mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_featquery),
                ):
                    result = run_roi_extraction(doc, context=context)
                header, values = self._read_tsv(result.tables[0])
                _, qc = self._read_tsv(result.tables[1])
                self.assertEqual(bool(values), flags == ["pass"])
                self.assertEqual(qc[0]["usable"], str(bool(values)))
                self.assertEqual(qc[0]["roi_voxel_count"], "125")
                self.assertEqual(qc[0]["source_mask_voxel_count"], "125")
                self.assertEqual(qc[0]["reported_voxel_count"], "19")
                self.assertEqual(qc[0]["roi_voxel_count_source"], "returned_mask" if psc else "sidecar")
                if psc:
                    self.assertEqual(qc[0]["sidecar_voxel_count"], "125")
                self.assertNotIn("source_mask_voxel_count", header)

    def test_source_sidecars_must_be_regular_unlinked_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            sidecar = build_roi_sidecar_path(self._write_explicit_mask(root))
            other = root / "other.json"
            other.write_text("{}")
            sidecar.hardlink_to(other)
            self._refused_before_dispatch(self._explicit_extraction_document(), context)
            sidecar.unlink()
            sidecar.symlink_to(other)
            self._refused_before_dispatch(self._explicit_extraction_document(), context)

    def test_featquery_validates_shared_source_mask_once_before_dispatch(self):
        from research_platform.neuro import nifti

        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            feat = self._write_feat_dir(root)
            _write_test_nifti(feat / "stats/cope2.nii.gz", binary=False)
            self._write_explicit_mask(root)
            doc = self._explicit_extraction_document()
            doc["extraction_set"]["targets"][0]["contrasts"].append({"id": "CondB", "cope": 2})
            with (
                mock.patch("research_platform.neuro.fsl.featquery.subprocess.run",
                           side_effect=fake_featquery("Mean cope: 2\nVoxels: 19")) as runner,
                mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_featquery),
                mock.patch("research_platform.neuro.roi_execution.plan_roi_extraction", wraps=plan_roi_extraction) as plan,
                mock.patch.object(nifti, "_image_values", wraps=nifti._image_values) as read,
            ):
                result = run_roi_extraction(doc, context=context)
            self.assertEqual(runner.call_count, 2)
            self.assertEqual(plan.call_count, 1)
            self.assertEqual(read.call_count, 1)
            _, rows = self._read_tsv(result.tables[1])
            self.assertEqual(rows[0]["source_mask_voxel_count"], "125")
            self.assertEqual(rows[0]["roi_voxel_count_source"], "report")

    def test_invalid_source_mask_data_fails_image_readability(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            mask = self._write_explicit_mask(root)
            for kind in ("complex", "scaled", "truncated"):
                with self.subTest(kind=kind):
                    if kind == "complex":
                        image = nib.Nifti1Image(np.full((5, 5, 5), 1 + 1j), np.eye(4))
                        nib.save(image, mask)
                    elif kind == "scaled":
                        # Separate multiply/add rounds this to 1, exact support is not binary.
                        image = nib.Nifti1Image(np.full((5, 5, 5), 2.0**52 + 1), np.eye(4))
                        image.header.set_slope_inter(1.25, -1.25 * 2**52)
                        nib.save(image, mask)
                    else:
                        mask.write_bytes(mask.read_bytes()[:50])
                    doc = self._explicit_extraction_document()
                    check = preflight_roi_extraction(doc, context=context, command_finder=fake_find_featquery)
                    self.assertTrue(any(
                        item.check_id == "image_readable" and item.status == "error" and item.path == mask
                        for item in check.checks
                    ))
                    self._refused_before_dispatch(doc, context)

    def test_empty_source_mask_cannot_support_a_mean(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            mask = self._write_explicit_mask(root)
            _write_test_nifti(mask, binary=True, support=0)
            build_roi_sidecar_path(mask).write_text('{"VoxelCount":0}')
            self._refused_before_dispatch(self._explicit_extraction_document(), context)

    def test_sidecar_roi_voxel_count_satisfies_requested_count_when_report_omits_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            mask = self._write_explicit_mask(root)
            _write_test_nifti(mask, binary=True, support=19)
            build_roi_sidecar_path(mask).write_text(
                json.dumps({"roi_label": "SeedA", "roi_family": "manual_mask", "voxel_count": 19, "qc_flags": ["pass"]}),
                encoding="utf-8",
            )

            fake_execute = fake_featquery("Mean cope: 4.5\n")

            with (
                mock.patch(
                    "research_platform.neuro.fsl.featquery.subprocess.run",
                    side_effect=fake_execute,
                ),
                mock.patch(
                    "research_platform.neuro.roi_execution.shutil.which",
                    side_effect=fake_find_featquery,
                ) as find_fsl_tool,
            ):
                plan = run_roi_extraction(self._explicit_extraction_document(), context=context)
            self.assertEqual([call.args[0] for call in find_fsl_tool.call_args_list], ["featquery"])

            _values_header, values_rows = self._read_tsv(plan.tables[0])
            _qc_header, qc_rows = self._read_tsv(plan.tables[1])

        self.assertEqual(values_rows[0]["mean_cope"], "4.5")
        self.assertEqual(values_rows[0]["roi_voxel_count"], "19")
        self.assertEqual(qc_rows[0]["usable"], "True")
        self.assertNotIn("roi_voxel_count", qc_rows[0]["warnings"])

    def test_missing_psc_still_fails_when_report_values_policy_is_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root, psc_count=117)
            self._write_explicit_mask(root)
            document = self._explicit_extraction_document()
            target = document["extraction_set"]["targets"][0]  # type: ignore[index]
            target["metrics"] = ["percent_signal_change", "roi_voxel_count"]  # type: ignore[index]
            target["featquery"] = {"include_percent_signal_change": True}  # type: ignore[index]
            target["missing"] = {"report_values": "fail"}  # type: ignore[index]

            fake_execute = fake_featquery("Mean cope: 31.71\nVoxels = 117\n")

            with (
                mock.patch(
                    "research_platform.neuro.fsl.featquery.subprocess.run",
                    side_effect=fake_execute,
                ),
                mock.patch(
                    "research_platform.neuro.roi_execution.shutil.which",
                    side_effect=fake_find_featquery,
                ) as find_fsl_tool,
            ):
                with self.assertRaisesRegex(ValueError, "mean_psc"):
                    run_roi_extraction(document, context=context)
            self.assertEqual([call.args[0] for call in find_fsl_tool.call_args_list], ["featquery"])

    def test_replace_requires_a_recognizable_report_in_nonempty_query_directories(self):
        for text in (
            None, "hello", "Mean: 1", "Mean: 1\nMedian COPE: 0", "Voxels: 2",
            "1 stats/cope2 10 0 0 1 1 1 2 1 0 1 2", "1 stats/cope1 10 0 0 1 1 1 2 1",
        ):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as tmpdir:
                root, _, context = self._workspace_context(tmpdir)
                self._write_feat_dir(root)
                self._write_explicit_mask(root)
                doc = self._explicit_extraction_document()
                doc["extraction_set"]["runtime"] = {"existing_output": "replace"}
                action = plan_roi_extraction(doc, context=context).actions[0]
                output = Path(action.metadata["featquery_output_dir"])
                output.mkdir()
                (output / "notes").write_text("keep")
                if text is not None:
                    (output / "report.txt").write_text(text)
                self._refused_before_dispatch(doc, context)
                self.assertEqual((output / "notes").read_text(), "keep")

    def test_featquery_selection_preserves_explicit_mappings_and_scaffold_layouts(self):
        from research_platform.neuro.roi_scaffold import build_extraction_set_document

        with tempfile.TemporaryDirectory() as tmpdir:
            _, _, context = self._workspace_context(tmpdir)
            doc = self._explicit_extraction_document()
            target = doc["extraction_set"]["targets"][0]
            target["contrasts"] = [
                {"id": "A", "name": "A", "alias": "SeedA", "cope": 2, "cope_number": "2"},
                {"id": "B", "cope": "2"},
            ]
            actions = plan_roi_extraction(doc, context=context).actions
            self.assertEqual([a.metadata["source_contrast"] for a in actions], ["A", "B"])
            self.assertEqual([a.metadata["local_cope"] for a in actions], ["2", "2"])
            self.assertNotIn("feat_index", actions[0].metadata)

            profile = build_extraction_set_document(
                "demo", roi_set="example", template="fsl_featquery", path_profile="research_platform_fsl_ffx",
                overrides={"contrasts": ["A:2"]},
            )["extraction_set"]["targets"][0]
            doc["extraction_set"]["direction"] = "AP"
            target["contrasts"] = profile["contrasts"]
            target["inputs"].update(
                feat_dir=profile["inputs"]["feat_dir"].split("/", 1)[1],
                value_image=profile["inputs"]["value_image"],
            )
            metadata = plan_roi_extraction(doc, context=context).actions[0].metadata
            self.assertEqual((metadata["cope"], metadata["local_cope"]), ("2", "1"))
            self.assertEqual((metadata["level"], metadata["level_source"]), ("higher_level", "layout"))

            del target["contrasts"]
            target.update(source_contrast="A", cope_number=2, level="fixed_effects", local_cope="3")
            target["inputs"]["value_image"] = "stats/cope{local_cope}"
            for folder in ("custom.feat", "visit.gfeat/cope2.feat"):
                target["inputs"]["feat_dir"] = folder
                metadata = plan_roi_extraction(doc, context=context).actions[0].metadata
                self.assertEqual(metadata["command"][4], "stats/cope3")
                self.assertEqual(metadata["local_cope"], "3")

    def test_featquery_selection_rejects_ambiguous_scientific_settings(self):
        first = {"id": "CondA", "cope": 1}
        cases = [
            {"contrasts": [{**first, **extra}]} for extra in (
                {"contrast_id": "CondB"}, {"cope_number": 2}, {"local_cope": 2},
                {"value_image": "stats/cope2"}, {"include_percent_signal_change": True},
                {"featquery": {"include_percent_signal_change": True}}, {"level": "run"},
                {"runs": ["01"]}, {"scaling": "signal"}, {"cope": True}, {"cope": "١"},
                {"alias": "A", "compact_alias": "B"},
                {"invalid_voxels": "omit"},
            )
        ] + [
            {"source_contrasts": [{"id": "CondB", "cope": 2}]}, {"cope": 2}, {"copes": [1]},
            {"contrasts": ["A"], "cope_numbers": [1, 2]}, {"contrasts": [first, first]},
            {"contrasts": [first, {**first, "cope": 2}]}, {"level": "group"},
            {"run": "01"}, {"scaling": "height"}, {"local_cope": 2},
            {"invalid_voxels": "omit"}, {"featquery": {"invalid_voxels": "omit"}},
            {"value_image_path": "stats/cope2"},
            {"metrics": {"mean_cope": False}}, {"feat_dir_pattern": "other.feat"},
            {"include_percent_signal_change": False, "fsl": {"include_percent_signal_change": True}},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            _, _, context = self._workspace_context(tmpdir)
            for options in cases:
                with self.subTest(options=options):
                    doc = self._explicit_extraction_document()
                    doc["extraction_set"]["targets"][0].update(options)
                    with self.assertRaises(ValueError):
                        plan_roi_extraction(doc, context=context)

    def test_featquery_selection_requires_a_local_choice_for_higher_levels(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            self._write_explicit_mask(root)
            folder = "session.gfeat/cope2.feat"
            stats = context.resolve_root_ref("feat_root") / folder / "stats"
            stats.mkdir(parents=True)
            for index, value in enumerate((7.0, -7.0), 1):
                data = np.full((5, 5, 5), value)
                nib.save(nib.Nifti1Image(data, np.eye(4)), stats / f"cope{index}.nii.gz")

            doc = self._explicit_extraction_document()
            target = doc["extraction_set"]["targets"][0]
            target["contrasts"] = [{"id": "B", "cope": 2}]
            inputs = target["inputs"] = {"feat_root_ref": "feat_root", "feat_dir": folder}
            with self.subTest(choice="absent"):
                self._refused_before_dispatch(doc, context)

            def query(argv, **kwargs):
                data = nib.load(Path(argv[2]) / (argv[4] + ".nii.gz")).get_fdata()
                return fake_featquery(f"Mean cope: {data.mean()}\nVoxels: 125")(argv, **kwargs)

            for index, expected in ((1, 7), (2, -7)):
                target["featquery_output_name"] = f"query{index}"
                target["outputs"] = {"summary_table": f"table{index}.tsv"}
                if index == 1:
                    target["local_cope"] = index
                else:
                    del target["local_cope"]
                    inputs["value_image"] = "stats/cope{cope}"
                with (
                    self.subTest(choice=index),
                    mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_featquery),
                    mock.patch("research_platform.neuro.fsl.featquery.subprocess.run", side_effect=query),
                ):
                    result = run_roi_extraction(doc, context=context)
                    row = self._read_tsv(result.tables[1])[1][0]
                    self.assertEqual((row["cope"], row["local_cope"]), ("2", str(index)))
                    self.assertEqual(float(row["mean_cope"]), expected)

            del inputs["value_image"]
            inputs["feat_dir"] = "run.feat"
            self.assertEqual(plan_roi_extraction(doc, context=context).actions[0].metadata["value_image"], "stats/cope2")
            inputs["feat_dir"] = "copeCombined.feat"
            target.update(level="fixed_effects", local_cope=1)
            self.assertEqual(plan_roi_extraction(doc, context=context).actions[0].metadata["value_image"], "stats/cope1")

    def test_featquery_selection_rejects_misplaced_conversion_in_either_scope(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)
            for shared in (True, False):
                for key in ("outputs", "runtime", "roi_masks", "entities", "bids_entities"):
                    for metric in ("mean_cope", "percent_signal_change"):
                        with self.subTest(shared=shared, key=key, metric=metric):
                            doc = self._explicit_extraction_document(metrics=[metric])
                            common = doc["extraction_set"]
                            target = common["targets"][0]
                            scope = common if shared else target
                            if key == "roi_masks":
                                block = scope.setdefault(key, [dict(target[key][0])])[0]
                            else:
                                block = scope.setdefault(key, {})
                            block["include_percent_signal_change"] = metric == "mean_cope"
                            self._refused_before_dispatch(doc, context)

    def test_featquery_selection_binds_source_before_dispatch_for_both_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            self._write_explicit_mask(root)
            for metric in ("mean_cope", "percent_signal_change"):
                for folder, image, options in (
                    ("run.feat", "stats/cope3", {}),
                    ("session.gfeat/cope1.feat", "stats/cope1", {}),
                    ("session.gfeat/cope01.feat", "stats/cope2", {}),
                    ("session.gfeat/cope+2.feat", "stats/cope2", {}),
                    ("session.gfeat/cope2.0.feat", "stats/cope2", {}),
                    ("session.gfeat/cope2.feat", "stats/varcope2", {}),
                    ("session.gfeat/cope2.feat", "stats/cope2", {"level": "run"}),
                    ("session.gfeat/cope2.feat", "stats/cope1", {"local_cope": 2}),
                    ("custom.feat", "stats/cope1", {"level": "fixed_effects"}),
                ):
                    with self.subTest(metric=metric, folder=folder, options=options):
                        _write_test_nifti(context.resolve_root_ref("feat_root") / folder / (image + ".nii.gz"), binary=False)
                        doc = self._explicit_extraction_document(metrics=[metric])
                        target = doc["extraction_set"]["targets"][0]
                        target.update(contrasts=[{"id": "B", "cope": 2}], **options)
                        target["inputs"].update(feat_dir=folder, value_image=image)
                        self._refused_before_dispatch(doc, context)

    def test_featquery_selection_tracks_source_local_cope_and_original_directory_order(self):
        from research_platform.neuro.roi_doctor import doctor_extraction_set

        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            self._write_explicit_mask(root)
            doc = self._explicit_extraction_document()
            shared = doc["extraction_set"]
            shared.update(contrasts=[{"id": "Other", "cope": 3}], include_percent_signal_change=True)
            target = shared["targets"][0]
            target.pop("contrasts")
            target.update(source_contrasts=["B"], cope_numbers=["2"], missing={"feat_dir": "skip"},
                          backend_settings={"include_percent_signal_change": False})
            patterns = [f"{name}.gfeat/cope{{cope}}.feat" for name in ("missing", "first", "second")]
            target["inputs"] = {"feat_root_ref": "feat_root", "patterns": patterns, "value_image": "stats/cope1.nii.gz"}
            directories = [context.resolve_root_ref("feat_root") / p.format(cope=2) for p in patterns[1:]]
            for directory in directories:
                _write_test_nifti(directory / "stats/cope1.nii.gz", binary=False)
            report = doctor_extraction_set(doc, context=context, command_finder=fake_find_featquery)
            self.assertTrue(report["ready_for_execution"], report["errors"])
            with (
                mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_featquery),
                mock.patch("research_platform.neuro.fsl.featquery.subprocess.run",
                           side_effect=fake_featquery("Mean cope: 2\nVoxels: 19")) as run,
            ):
                result = run_roi_extraction(doc, context=context)
            self.assertEqual([call.args[0][4] for call in run.call_args_list], ["stats/cope1.nii.gz"] * 2)
            values, qc = (self._read_tsv(path)[1] for path in result.tables)
            for rows in (values, qc):
                self.assertEqual([(row["source_contrast"], row["cope"], row["feat_index"]) for row in rows],
                                 [("B", "2", "1"), ("B", "2", "2")])
            self.assertEqual([row["local_cope"] for row in qc], ["1", "1"])
            self.assertEqual([row["feat_dir"] for row in qc], list(map(str, directories)))
            for name in ("feat_index", "local_cope"):
                self.assertEqual(_column_description(name)["Format"], "integer")

    def _refused_before_dispatch(self, doc, context, *, roi_set_document=None):
        check = preflight_roi_extraction(
            doc, context=context, command_finder=fake_find_featquery, validate_personal_paths=False,
            roi_set_document=roi_set_document,
        )
        self.assertFalse(check.ready_for_execution)
        with (
            mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_featquery),
            mock.patch("research_platform.neuro.fsl.featquery.subprocess.run") as run,
            self.assertRaises(RoiRuntimeOutputError),
        ):
            run_roi_extraction(doc, context=context, validate_personal_paths=False, roi_set_document=roi_set_document)
        run.assert_not_called()

    def test_replacement_protects_all_inputs_and_output_roles(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, project, context = self._workspace_context(tmpdir)
            feat = self._write_feat_dir(root)
            mask = self._write_explicit_mask(root)
            original = self._explicit_extraction_document()
            original["extraction_set"]["runtime"] = {"existing_output": "replace"}
            for name in ("stats", "reg", "seed.feat", "custom"):
                folder = feat / name
                folder.mkdir(exist_ok=True)
                (folder / "report.txt").write_text("Mean cope: 1")
            for name in ("STATS", "reg", "seed.feat"):
                doc = deepcopy(original)
                doc["extraction_set"]["targets"][0]["featquery_output_name"] = name
                with self.subTest(name=name):
                    self._refused_before_dispatch(doc, context)
            (project / "linked").symlink_to(root)
            (project / "alias.tsv").symlink_to(mask)
            for path in (
                mask, feat / "design.mat", feat / "stats" / "summary.csv", feat / "mean_func.nii.gz",
                feat / "seed.feat" / "summary.tsv", feat / "custom" / "summary.tsv",
                "linked/table.tsv", "alias.tsv", "notes.txt",
            ):
                doc = deepcopy(original)
                target = doc["extraction_set"]["targets"][0]
                target.update(featquery_output_name="custom", outputs={"summary_table": str(path)})
                with self.subTest(path=path):
                    self._refused_before_dispatch(doc, context)

            nested = feat / "custom" / "seed.nii.gz"
            _write_test_nifti(nested, binary=True)
            absent = feat / "custom" / "missing.nii.gz"
            sidecar = build_roi_sidecar_path(absent)
            sidecar.write_text("{}")
            # A query may collide with a skipped target's FEAT tree, mask or sidecar.
            for skip, directory, roi in (
                (None, feat, nested),
                ("feat_dir", root / "absent.feat", nested),
                ("roi_mask", feat / "custom", root / "absent.nii.gz"),
                ("roi_mask", feat, absent),
            ):
                doc = deepcopy(original)
                targets = doc["extraction_set"]["targets"]
                targets[0]["featquery_output_name"] = "custom"
                other = dict(
                    targets[0], name="Other", desc="Other", featquery_output_name="second",
                    inputs={"feat_dir": str(directory)}, roi_masks=[{"label": "SeedA", "path": str(roi)}],
                )
                if skip:
                    other["missing"] = {skip: "skip"}
                targets.append(other)
                for reverse in (True, False):
                    targets.reverse()
                    with self.subTest(skip=skip, roi=roi, reverse=reverse):
                        plan = plan_roi_extraction(doc, context=context, validate_personal_paths=False)
                        self.assertEqual(len(plan.actions), 1 if skip else 2)
                        self._refused_before_dispatch(doc, context)
            self.assertTrue(nested.is_file())
            self.assertEqual(sidecar.read_text(), "{}")

    def test_changed_featquery_mean_fails_before_replacing_query_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)
            doc = self._explicit_extraction_document()
            doc["extraction_set"]["runtime"] = {"existing_output": "replace"}
            action = plan_roi_extraction(doc, context=context).actions[0]
            report = Path(action.metadata["report_path"])
            report.parent.mkdir()
            report.write_text("Mean PSC: 0.25")

            def change(*args, **kwargs):
                paths = _write_extraction_summary_tables(*args, **kwargs)
                data = paths[0].read_bytes()
                self.assertIn(b"4.5", data)
                paths[0].write_bytes(data.replace(b"4.5", b"4.5000000000001"))
                return paths

            with (
                mock.patch(
                    "research_platform.neuro.fsl.featquery.subprocess.run",
                    side_effect=fake_featquery("Mean cope: 4.5\nVoxels: 19"),
                ) as run,
                mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_featquery),
                mock.patch("research_platform.neuro.roi_execution._write_extraction_summary_tables", side_effect=change),
                self.assertRaisesRegex(RoiRuntimeOutputError, "table"),
            ):
                run_roi_extraction(doc, context=context)
            run.assert_called_once()
            self.assertEqual(report.read_text(), "Mean PSC: 0.25")
            self.assertFalse(action.table_path.exists())

    def test_conflicting_destinations_cannot_fall_back_to_a_different_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)
            _write_test_nifti(context.resolve_root_ref("feat_root") / "different.feat/stats/cope1.nii.gz", binary=False)
            for update in (
                {"output_name": "other"}, {"outputs": {"output_name": "other"}},
                {"feat_dir": {"root_ref": "feat_root", "path": "different.feat"}},
                {"outputs": {"summary_table": "a.tsv", "summary_table_path": "b.tsv"}},
                {"outputs": {"summary_table": {"path": "a.tsv", "pattern": "b.tsv"}}},
                {"outputs": {"summary_table": {"root_ref": "", "path": "fallback.tsv"}}},
                {"outputs": {"summary_table": ""}}, {"value_image": "stats/cope2"},
                {"outputs": {"summary_table": False}}, {"outputs": {"summary_table": "a.csv", "format": "tsv"}},
                {"outputs": {"format": "csv", "extension": ".tsv"}},
                {"outputs": {"root": "a", "output_root": "b"}},
                {"outputs": {"root_ref": "project_root", "path": "a", "subpath": "b"}},
                {"masks": [{"label": "SeedB", "path": "another.nii.gz"}]},
                {"outputs": {"summary_table": {"path": ["a.tsv"]}}},
                {"outputs": {"summary_table": " a.tsv"}},
                {"inputs": {"feat_dir": ["a.feat"]}},
                {"featquery_output_name": " changed"},
                {"inputs": ["other.feat"], "feat_dir": {
                    "root_ref": "feat_root",
                    "pattern": "{subject_dir}/{session_dir}/func/sub-{subject_id}_{session_dir}_task-{task_id}_model-{model}.feat",
                }},
            ):
                doc = self._explicit_extraction_document()
                doc["extraction_set"]["targets"][0].update(update)
                with self.subTest(update=update):
                    self._refused_before_dispatch(doc, context)

    def test_feat_dir_root_and_inherited_table_format_are_binding(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, project, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)
            doc = self._explicit_extraction_document()
            settings = doc["extraction_set"]
            settings["outputs"]["summary_table"] = "shared.tsv"
            settings["provenance"] = {"outputs": {"summary_table": "notes.tsv"}}
            with self.subTest(source="provenance"):
                self.assertEqual(plan_roi_extraction(doc, context=context).tables, (project / "shared.tsv",))
            del settings["provenance"]
            target = settings["targets"][0]
            for key in ("format", "extension"):
                target["outputs"] = {key: "csv"}
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "format"):
                    plan_roi_extraction(doc, context=context)
            del target["outputs"]
            pattern = target["inputs"].pop("feat_dir")
            for spec in (pattern, [pattern], {"root_ref": "project_root", "path": pattern}):
                target["feat_dir"] = spec
                with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "Conflicting"):
                    plan_roi_extraction(doc, context=context)
            target["feat_dir"] = {"root_ref": "feat_root", "path": pattern}
            self.assertEqual(plan_roi_extraction(doc, context=context).tables, (project / "shared.tsv",))

    def test_featquery_root_override_keeps_every_directory_and_does_not_replace_a_root_query(self):
        for names in (["one.feat", "two.feat"], ["two.feat", "one.feat"]):
            with self.subTest(names=names), tempfile.TemporaryDirectory() as tmpdir:
                root, _, context = self._workspace_context(tmpdir)
                self._write_explicit_mask(root)
                base = context.resolve_root_ref("feat_root")
                for directory in [base, *(base / name for name in names)]:
                    _write_test_nifti(directory / "stats/cope1.nii.gz", binary=False)
                sentinel = base / "query" / "notes"
                sentinel.parent.mkdir()
                sentinel.write_text("keep")
                (sentinel.parent / "report.txt").write_text("Mean cope: 2")
                doc = self._explicit_extraction_document()
                settings = doc["extraction_set"]
                settings["runtime"] = {"existing_output": "replace"}
                settings["feat_dirs"] = {"root_ref": "feat_root", "patterns": names}
                settings["targets"][0].update(inputs={"feat_root_ref": "feat_root"}, featquery_output_name="query")
                with (
                    mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_featquery),
                    mock.patch("research_platform.neuro.fsl.featquery.subprocess.run",
                               side_effect=fake_featquery("Mean cope: 1\nVoxels: 2")) as runner,
                ):
                    run_roi_extraction(doc, context=context)
                self.assertTrue(sentinel.exists())
                self.assertEqual(sentinel.read_text(), "keep")
                self.assertEqual([call.args[0][2] for call in runner.call_args_list], [str(base / n) for n in names])

    def test_featquery_directory_selection_across_scopes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, project, context = self._workspace_context(tmpdir)
            self._write_explicit_mask(root)
            base = context.resolve_root_ref("feat_root")
            names = ["one.feat", "two.feat"]
            for directory in (base, project):
                for name in names:
                    (directory / name).mkdir(parents=True)
            shared = {"root_ref": "project_root", "patterns": names}
            nested = {"feat_root_ref": "feat_root", "patterns": names}
            for common, override, expected in (
                ({}, {"inputs": nested}, [base / n for n in names]),
                ({"inputs": {"feat_root_ref": "feat_root"}}, {"inputs": {"feat_dir": names[0]}}, [base / names[0]]),
                ({"feat_dirs": shared}, {"feat_dir": {"root_ref": "feat_root"}}, [base / n for n in names]),
                ({"inputs": nested}, {"inputs": {"root_ref": "project_root"}}, [project / n for n in names]),
                ({"feat_dirs": [shared]}, {"inputs": {"feat_root_ref": "feat_root"}}, [base / n for n in names]),
                ({"feat_dirs": shared}, {"inputs": {"feat_root_ref": "feat_root", "feat_dir": names[1]}}, [base / names[1]]),
                ({}, {"inputs": {"feat_root_ref": "feat_root"}}, [base]),
            ):
                with self.subTest(common=common, override=override):
                    doc = self._directory_document(common, override)
                    plan = plan_roi_extraction(doc, context=context)
                    self.assertEqual([Path(a.metadata["feat_dir"]) for a in plan.actions], expected)

    def test_ambiguous_featquery_directory_or_mask_cannot_default_to_root(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, project, context = self._workspace_context(tmpdir)
            mask = self._write_explicit_mask(root)
            base = context.resolve_root_ref("feat_root")
            for directory in (base, project, base / "one.feat", project / "one.feat"):
                _write_test_nifti(directory / "stats/cope1.nii.gz", binary=False)
            inherited = {"inputs": {"feat_root_ref": "feat_root"}}
            spec = {"root_ref": "feat_root", "feat_dir": "one.feat"}
            conflict = dict(spec, patterns=["other.feat"])
            for common, override in (
                (inherited, {"feat_dir": "one.feat"}),
                ({}, {"inputs": spec, "outputs": {"summary_table": {"path": "a.tsv", "patterns": ["b.tsv"]}}}),
                ({"feat_dirs": [spec, {"root_ref": "project_root", "path": "one.feat"}]},
                 {"inputs": {"root_ref": "feat_root"}}),
                ({"feat_dirs": [spec]}, {"feat_dirs": [{"root_ref": "project_root"}, {"root_ref": "feat_root"}]}),
                ({}, {"inputs": conflict}),
                ({}, {"feat_dirs": [conflict]}),
                ({"feat_dirs": [{"root_ref": ["feat_root"], "path": "one.feat"}]}, {"inputs": spec}),
                ({"inputs": {"patterns": ["one.feat"], "path": "one.feat"}}, {"inputs": spec}),
                ({"outputs": {"summary_table": {"path": "a.tsv", "patterns": ["b.tsv"]}}},
                 {"inputs": spec, "outputs": {"summary_table": "c.tsv"}}),
                ({}, {"inputs": {"root_ref": "feat_root", "paterns": ["one.feat"]}}),
                ({}, {"inputs": spec, "roi_masks": [
                    {"label": "SeedA", "path": str(mask), "patterns": ["other.nii.gz"]},
                ]}),
            ):
                with self.subTest(common=common, override=override):
                    self._refused_before_dispatch(self._directory_document(common, override), context)

    def _directory_document(self, common, override):
        doc = self._explicit_extraction_document()
        doc["extraction_set"].update(common)
        target = doc["extraction_set"]["targets"][0]
        target.pop("inputs")
        target.update(override)
        return doc

    def test_mixed_targets_can_keep_a_featquery_specific_table_and_override_shared_masks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, project, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            mask = self._write_explicit_mask(root)
            doc = self._explicit_extraction_document()
            settings = doc["extraction_set"]
            settings["roi_set"] = "coordinate"
            settings["roi_masks"] = [{"label": "Other", "path": "other.nii.gz"}]
            target = settings["targets"][0]
            target["masks"] = target.pop("roi_masks")
            target["outputs"] = {"summary_table": {"root_ref": "project_root", "path": "tables/memory_values.tsv"}}
            settings["targets"].append({
                "name": "Generic", "backend": "generic_nifti", "metrics": ["mean"],
                "value_map": "values.nii.gz", "masks": target["masks"],
            })
            plan = plan_roi_extraction(doc, context=context, roi_set_document=self._coordinate_roi_document())
            self.assertEqual([action.mask_path for action in plan.actions], [mask, mask])
            self.assertEqual(plan.tables[0], project / "tables/memory_values.tsv")
            self.assertEqual(len(plan.tables), 2)

            _write_test_nifti(project / "values.nii.gz", binary=False)
            settings["targets"][1].update(
                task="other", masks=[{"label": "SeedA", "path": str(mask.relative_to(project))}],
            )
            settings["runtime"] = {"existing_output": "replace"}
            with (
                mock.patch("research_platform.neuro.fsl.featquery.subprocess.run",
                           side_effect=fake_featquery("Mean cope: 4.5\nVoxels = 19\n")),
                mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_featquery),
                mock.patch("research_platform.neuro.roi_cleanup.shutil") as cleanup,
            ):
                runtime = run_roi_extraction(doc, context=context, roi_set_document=self._coordinate_roi_document())
                self.assertEqual(len(runtime.tables), 4)
                settings["publication"] = {"enabled": True, "root": {"root_ref": "artifacts_root", "path": "published"}}
                with self.assertRaisesRegex(ValueError, "separate extraction sets"):
                    run_roi_extraction(doc, context=context, roi_set_document=self._coordinate_roi_document())
                self.assertTrue(all(table.is_file() for table in runtime.tables))
                self.assertFalse((context.artifacts_root / "published").exists())
                cleanup.rmtree.assert_not_called()

    def test_target_paths_override_common_aliases_but_cannot_collide_by_case(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, project, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)
            doc = self._explicit_extraction_document()
            settings = doc["extraction_set"]
            settings["outputs"]["summary_table"] = {"path": "first.tsv"}
            first = settings["targets"][0]
            first["outputs"] = {"summary_table_path": {"path": "second.csv"}, "output_name": first["featquery_output_name"]}
            self.assertEqual(plan_roi_extraction(doc, context=context).tables, (context.project_root / "second.csv",))
            second = dict(first, name="Other", featquery_output_name="other", outputs={"summary_table": "SECOND.csv"})
            settings["targets"].append(second)
            self._refused_before_dispatch(doc, context)
            first["outputs"]["summary_table_path"]["path"] = "caf\u00e9.csv"
            second["outputs"]["summary_table"] = "cafe\u0301.csv"
            self._refused_before_dispatch(doc, context)

    def test_readiness_rejects_a_linked_cope_selected_by_stem(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _, context = self._workspace_context(tmpdir)
            image = self._write_feat_dir(root) / "stats/cope1.nii.gz"
            self._write_explicit_mask(root)
            other = image.rename(root / "other.nii.gz")
            image.symlink_to(other)
            self._refused_before_dispatch(self._explicit_extraction_document(), context)

    def test_featquery_failure_preserves_existing_output_and_cleans_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)
            document = self._explicit_extraction_document()
            document["extraction_set"]["runtime"] = {"existing_output": "replace"}  # type: ignore[index]
            planned = plan_roi_extraction(document, context=context)
            output_dir = Path(str(planned.actions[0].metadata["featquery_output_dir"]))
            sentinel = output_dir / "sentinel.txt"
            sentinel.parent.mkdir(parents=True)
            sentinel.write_text("keep\n", encoding="utf-8")
            (output_dir / "report.txt").write_text("Mean cope: 1\n")

            fail_after_partial_output = fake_featquery("partial\n", fail=True)

            with mock.patch(
                "research_platform.neuro.fsl.featquery.subprocess.run",
                side_effect=fail_after_partial_output,
            ), mock.patch(
                "research_platform.neuro.roi_execution.shutil.which",
                side_effect=fake_find_featquery,
            ) as find_fsl_tool:
                with self.assertRaisesRegex(RuntimeError, "injected featquery failure"):
                    run_roi_extraction(document, context=context)
            self.assertEqual([call.args[0] for call in find_fsl_tool.call_args_list], ["featquery"])

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep\n")
            self.assertFalse(planned.tables[0].exists())
            self.assertFalse(any(root.rglob(".roi-runtime-*")))

    def test_featquery_geometry_failure_occurs_before_external_tool(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            mask = self._write_explicit_mask(root)
            if nib is None or np is None:
                self.skipTest("numpy and nibabel are required for ROI execution tests")
            nib.save(nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.uint8), np.eye(4)), mask)

            with mock.patch("research_platform.neuro.fsl.featquery.subprocess.run") as execute:
                with self.assertRaisesRegex(Exception, "not ready for execution"):
                    run_roi_extraction(self._explicit_extraction_document(), context=context)

            execute.assert_not_called()
            self.assertFalse(any(root.rglob(".roi-runtime-*")))

    def test_featquery_success_promotes_complete_directory_without_staging_references(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)
            document = self._explicit_extraction_document()
            document["extraction_set"]["runtime"] = {"existing_output": "replace"}  # type: ignore[index]
            planned = plan_roi_extraction(document, context=context)
            output_dir = Path(str(planned.actions[0].metadata["featquery_output_dir"]))
            stale = output_dir / "stale.txt"
            stale.parent.mkdir(parents=True)
            stale.write_text("replace me\n", encoding="utf-8")
            (output_dir / "report.txt").write_text("Mean: 1\nVoxels: 19\n")

            fake_execute = fake_featquery("Mean cope: 4.5\nVoxels = 19\n")

            with mock.patch(
                "research_platform.neuro.fsl.featquery.subprocess.run",
                side_effect=fake_execute,
            ), mock.patch(
                "research_platform.neuro.roi_execution.shutil.which",
                side_effect=fake_find_featquery,
            ) as find_fsl_tool:
                result = run_roi_extraction(document, context=context)
            self.assertEqual([call.args[0] for call in find_fsl_tool.call_args_list], ["featquery"])

            self.assertFalse(stale.exists())
            self.assertTrue((output_dir / "report.txt").is_file())
            self.assertEqual(result.actions[0].result["report_path"], str(output_dir / "report.txt"))
            self.assertNotIn(".roi-runtime-", result.tables[0].read_text(encoding="utf-8"))
            self.assertFalse(any(root.rglob(".roi-runtime-*")))

    def test_featquery_table_promotion_failure_restores_directory_and_table_sentinels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, _project_root, context = self._workspace_context(tmpdir)
            self._write_feat_dir(root)
            self._write_explicit_mask(root)
            document = self._explicit_extraction_document()
            document["extraction_set"]["runtime"] = {"existing_output": "replace"}  # type: ignore[index]
            planned = plan_roi_extraction(document, context=context)
            output_dir = Path(str(planned.actions[0].metadata["featquery_output_dir"]))
            directory_sentinel = output_dir / "sentinel.txt"
            directory_sentinel.parent.mkdir(parents=True)
            directory_sentinel.write_text("keep directory\n", encoding="utf-8")
            (output_dir / "report.txt").write_text("1 stats/cope1 0 0 0 0 0 0 0 0 0 0 0\n")
            table_sentinels: dict[Path, str] = {}
            for table_path in (planned.tables[0], _qc_summary_table_path(planned.tables[0])):
                table_path.parent.mkdir(parents=True, exist_ok=True)
                table_path.write_text(f"keep {table_path.name}\n", encoding="utf-8")
                table_sentinels[table_path] = table_path.read_text(encoding="utf-8")

            fake_execute = fake_featquery("Mean cope: 4.5\nVoxels = 19\n")

            real_replace = runtime_outputs.os.replace

            def fail_table_promotion(source: object, destination: object) -> None:
                source_path = Path(source)
                destination_path = Path(destination)
                if "candidate" in source_path.parts and destination_path.suffix == ".tsv":
                    raise OSError("injected table promotion failure")
                real_replace(source, destination)

            with (
                mock.patch(
                    "research_platform.neuro.fsl.featquery.subprocess.run",
                    side_effect=fake_execute,
                ),
                mock.patch(
                    "research_platform.neuro.roi_execution.shutil.which",
                    side_effect=fake_find_featquery,
                ) as find_fsl_tool,
                mock.patch.object(runtime_outputs.os, "replace", side_effect=fail_table_promotion),
            ):
                with self.assertRaisesRegex(RoiRuntimeOutputError, "prior destination set was restored"):
                    run_roi_extraction(document, context=context)
            self.assertEqual([call.args[0] for call in find_fsl_tool.call_args_list], ["featquery"])

            self.assertEqual(directory_sentinel.read_text(encoding="utf-8"), "keep directory\n")
            self.assertEqual(
                {path: path.read_text(encoding="utf-8") for path in table_sentinels},
                table_sentinels,
            )
            self.assertFalse(any(root.rglob(".roi-runtime-*")))

    def _read_tsv(self, path: Path) -> tuple[list[str], list[dict[str, str]]]:
        with path.open(encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            rows = list(reader)
        return list(reader.fieldnames or []), rows

    def _summary_writer_row(self, **overrides: object) -> dict[str, object]:
        row: dict[str, object] = {
            "subject_id": "sub-002",
            "session_id": "ses-01",
            "task_id": "memory",
            "model": "ModelA",
            "roi_set": "loso_modelA",
            "roi_label": "SeedA",
            "roi_desc": "SeedADesc",
            "roi_family": "loso_group_map",
            "source_contrast": "CondA",
            "cope": "1",
            "feat_dir": "datasets/first-level/sub-002/ses-01/func/example.feat",
            "roi_mask_path": "artifacts/roi/sub-002/ses-01/func/mask.nii.gz",
            "featquery_output_dir": "artifacts/roi_extract/fq_SeedA_CondA_cope1",
            "report_path": "artifacts/roi_extract/fq_SeedA_CondA_cope1/report.txt",
            "mean_psc": "",
            "mean_cope": 31.71,
            "roi_voxel_count": 117,
            "usable": True,
            "thresholded_peak": True,
            "below_threshold_fallback": False,
            "peak_x_mm": -2.0,
            "peak_y_mm": -58.0,
            "peak_z_mm": 66.0,
            "z_at_peak": 4.2,
            "backend": "fsl_featquery",
            "featquery_command": '["featquery", "1"]',
            "qc_flags": "pass",
            "warnings": "",
        }
        row.update(overrides)
        return row

    def _workspace_context(self, tmpdir: str) -> tuple[Path, Path, RoiExecutionContext]:
        root = Path(tmpdir).resolve(strict=True)
        project_root = root / "project" / "project-demo"
        artifacts_root = root / "artifacts"
        project_root.mkdir(parents=True, exist_ok=True)
        return (
            root,
            project_root,
            RoiExecutionContext(
                workspace_root=root,
                project_root=project_root,
                artifacts_root=artifacts_root,
                project_name="project-demo",
                root_refs={
                    "feat_root": root / "datasets" / "first-level",
                    "mask_root": project_root / "config" / "analysis" / "masks",
                    "dataset_derivatives_root": root / "dataset" / "derivatives",
                },
            ),
        )

    def _write_feat_dir(self, root: Path, *, psc_count: int | None = None) -> Path:
        feat_dir = root / "datasets" / "first-level" / "sub-001" / "ses-01" / "func" / "sub-001_ses-01_task-memory_model-ModelA.feat"
        stats = feat_dir / "stats"
        stats.mkdir(parents=True, exist_ok=True)
        _write_test_nifti(stats / "cope1.nii.gz", binary=False, support=psc_count)
        if psc_count is not None:
            _write_test_nifti(feat_dir / "mean_func.nii.gz", binary=False)
            (feat_dir / "design.con").write_text("/PPheights 1\n")
        return feat_dir

    def _write_loso_fixed_effects_inputs(self, root: Path, *, models: tuple[str, ...] = ("ModelA",)) -> None:
        feat_root = root / "datasets" / "first-level"
        for model in models:
            for subject in ("sub-001", "sub-002"):
                cope_dir = feat_root / subject / "ses-01" / "func" / f"task-memory_model-{model}_contrast-CondA"
                cope_dir.mkdir(parents=True, exist_ok=True)
                _write_test_nifti(cope_dir / "cope1.nii.gz", binary=False)
                _write_test_nifti(cope_dir / "varcope1.nii.gz", binary=False)
                _write_test_nifti(cope_dir / "mask.nii.gz", binary=True)
            group_mask = feat_root / "group" / "ses-01" / "func" / f"task-memory_model-{model}_contrast-CondA_mask.nii.gz"
            group_mask.parent.mkdir(parents=True, exist_ok=True)
            _write_test_nifti(group_mask, binary=True)

    def _write_explicit_mask(self, root: Path) -> Path:
        mask = (
            root
            / "project"
            / "project-demo"
            / "config"
            / "analysis"
            / "masks"
            / "sub-001"
            / "ses-01"
            / "func"
            / "sub-001_ses-01_task-memory_label-SeedA_mask.nii.gz"
        )
        mask.parent.mkdir(parents=True, exist_ok=True)
        _write_test_nifti(mask, binary=True)
        return mask

    def _explicit_extraction_document(
        self,
        *,
        metrics: list[str] | None = None,
        include_psc: bool | None = None,
    ) -> dict[str, object]:
        target: dict[str, object] = {
            "name": "FeatqueryValues",
            "backend": "fsl_featquery",
            "desc": "ModelAFeatquery",
            "metrics": metrics or ["mean_cope", "roi_voxel_count"],
            "inputs": {
                "feat_root_ref": "feat_root",
                "feat_dir": "{subject_dir}/{session_dir}/func/sub-{subject_id}_{session_dir}_task-{task_id}_model-{model}.feat",
                "value_image": "stats/cope{cope}",
            },
            "contrasts": [{"id": "CondA", "cope": 1, "desc": "CondA"}],
            "featquery_output_name": "fq_{roi_label}_{source_contrast}_cope{cope}",
            "roi_masks": [
                {
                    "label": "SeedA",
                    "family": "manual_mask",
                    "root_ref": "mask_root",
                    "pattern": "{subject_dir}/{session_dir}/func/sub-{subject_id}_{session_dir}_task-{task_id}_label-SeedA_mask.nii.gz",
                }
            ],
        }
        if include_psc is not None:
            target["featquery"] = {"include_percent_signal_change": include_psc}
        return {
            "extraction_set": {
                "name": "featquery_values",
                "subjects": ["sub-001"],
                "session": "ses-01",
                "task": "memory",
                "model": "ModelA",
                "outputs": {"root_ref": "artifacts_root", "path": "roi-derivatives", "format": "tsv"},
                "targets": [target],
            }
        }

    def _coordinate_roi_document(self) -> dict[str, object]:
        return {
            "roi_set": {
                "name": "coordinate",
                "subject": "sub-001",
                "session": "ses-01",
                "task": "memory",
                "space": "MNI152NLin2009cAsym",
                "outputs": {"root_ref": "artifacts_root", "path": "roi-derivatives"},
                "rois": [
                    {
                        "label": "SeedSphere",
                        "family": "coordinate_sphere",
                        "backend": "generic_nifti",
                        "desc": "CoordinateSphere",
                        "reference_image": {"root_ref": "mask_root", "pattern": "reference.nii.gz"},
                        "coordinate": [0, 0, 0],
                        "radius_mm": 2,
                    }
                ],
            }
        }

    def _published_loso_roi_document(self, *, models: object = "ModelA") -> dict[str, object]:
        return {
            "roi_set": {
                "name": "loso_modelA",
                "backend": "fsl_flame1",
                "subjects": ["sub-001", "sub-002"],
                "held_out_subjects": ["sub-001"],
                "session": "ses-01",
                "task": "memory",
                "direction": "AP",
                "model": models,
                "space": "MNI152NLin6Asym",
                "resolution": "2",
                "min_group_n": 1,
                "outputs": {
                    "root_ref": "dataset_derivatives_root",
                    "path": ".research-platform/roi-loso-flame1-runtime",
                },
                "publication": {
                    "enabled": True,
                    "layout": "loso_flame1_bidslike",
                    "root": {"root_ref": "dataset_derivatives_root", "path": "roi-loso-flame1"},
                    "map_desc": "{model}LOSOFlame1",
                    "mask_desc": "{model}LOSOFlame1Sphere{sphere_radius_mm}mm",
                },
                "fixed_effects_inputs": {
                    "root_ref": "feat_root",
                    "cope_dir": "{subject_dir}/{session_dir}/func/task-{task_id}_model-{model}_contrast-{contrast_id}",
                    "cope_image": "cope{cope_number}.nii.gz",
                    "varcope_image": "varcope{cope_number}.nii.gz",
                    "mask_image": "mask.nii.gz",
                },
                "group_mask": {
                    "root_ref": "feat_root",
                    "pattern": "group/{session_dir}/func/task-{task_id}_model-{model}_contrast-{contrast_id}_mask.nii.gz",
                },
                "contrasts": [{"id": "CondA", "cope_number": 1, "desc": "CondA"}],
                "rois": [
                    {
                        "label": "SeedA",
                        "family": "loso_group_map",
                        "backend": "fsl_flame1",
                        "desc": "CondA",
                        "contrast": "CondA",
                        "seed_coordinate": [0, 0, 0],
                        "search_radius_mm": 12,
                        "sphere_radius_mm": 6,
                        "z_threshold": 3.1,
                        "allow_below_threshold_fallback": True,
                    }
                ],
            }
        }

    def _published_mask_extraction_document(self) -> dict[str, object]:
        document = self._explicit_extraction_document()
        extraction = document["extraction_set"]  # type: ignore[index]
        extraction["roi_set_ref"] = "loso_modelA"  # type: ignore[index]
        extraction["direction"] = "AP"  # type: ignore[index]
        extraction["space"] = "MNI152NLin6Asym"  # type: ignore[index]
        extraction["resolution"] = "2"  # type: ignore[index]
        extraction["roi_mask_source"] = {"source": "roi_set_publication"}  # type: ignore[index]
        target = extraction["targets"][0]  # type: ignore[index]
        target.pop("roi_masks")  # type: ignore[attr-defined]
        target["roi_labels"] = ["SeedA"]  # type: ignore[index]
        return document

    def _write_published_loso_mask(self, root: Path) -> Path:
        mask = build_loso_flame1_mask_path(
            root / "dataset" / "derivatives" / "roi-loso-flame1",
            subject_id="001",
            session_id="01",
            task_id="memory",
            direction="AP",
            space="MNI152NLin6Asym",
            resolution="2",
            roi_label="SeedA",
            contrast_alias="CondA",
            mask_desc="ModelALOSOFlame1Sphere6mm",
        )
        mask.parent.mkdir(parents=True, exist_ok=True)
        _write_test_nifti(mask, binary=True, support=19)
        build_roi_sidecar_path(mask).write_text(
            json.dumps(
                {
                    "ROILabel": "SeedA",
                    "ContrastName": "CondA",
                    "FSLCOPE": 1,
                    "VoxelCount": 19,
                    "QCFlags": ["pass"],
                    "FallbackStatus": "thresholded",
                    "PeakCoordinate": [1, 2, 3],
                    "PeakZStatistic": 4.2,
                }
            ),
            encoding="utf-8",
        )
        return mask
    def _roi_set_ref_extraction_document(self) -> dict[str, object]:
        document = self._explicit_extraction_document()
        extraction = document["extraction_set"]  # type: ignore[index]
        extraction["roi_set_ref"] = "coordinate"  # type: ignore[index]
        target = extraction["targets"][0]  # type: ignore[index]
        target.pop("roi_masks")  # type: ignore[attr-defined]
        target["roi_labels"] = ["SeedSphere"]  # type: ignore[index]
        return document

    def _cleanup_roi_document(
        self,
        name: str,
        *,
        outputs: dict[str, object],
        cleanup: dict[str, object] | None = None,
    ) -> dict[str, object]:
        roi_set: dict[str, object] = {
            "name": name,
            "outputs": outputs,
            "rois": [{"label": "SeedA", "family": "loso_group_map"}],
        }
        if cleanup is not None:
            roi_set["runtime"] = {"cleanup": cleanup}
        return {"roi_set": roi_set}

    def _cleanup_extraction_document(
        self,
        name: str,
        *,
        outputs: dict[str, object],
        cleanup: dict[str, object] | None = None,
    ) -> dict[str, object]:
        extraction_set: dict[str, object] = {
            "name": name,
            "roi_set": "loso_modelA",
            "outputs": outputs,
            "targets": [{"name": "FeatqueryValues", "backend": "fsl_featquery"}],
        }
        if cleanup is not None:
            extraction_set["runtime"] = {"cleanup": cleanup}
        return {"extraction_set": extraction_set}


def _write_test_nifti(path: Path, *, binary: bool, support: int | None = None) -> None:
    if nib is None or np is None:
        raise unittest.SkipTest("numpy and nibabel are required for ROI execution tests")
    data = np.ones((5, 5, 5), dtype=np.uint8 if binary else float)
    if support is not None:
        data.flat[support:] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)


if __name__ == "__main__":
    unittest.main()
