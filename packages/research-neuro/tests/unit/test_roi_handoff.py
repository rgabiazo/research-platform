from __future__ import annotations

from pathlib import Path
import copy
import json
import sys
import tempfile
import types
import unittest
from unittest import mock

import nibabel as nib
import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
BIDS_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-bids"
sys.path.insert(0, str(PACKAGE_ROOT / "src"))
sys.path.insert(0, str(BIDS_PACKAGE_ROOT / "src"))

from research_platform.neuro.localizer_ffx import plan_localizer_fixed_effects
from research_platform.neuro.localizer_ffx_execution import execute_localizer_fixed_effects_plan
from research_platform.neuro import roi_execution, roi_loso
from research_platform.neuro.roi_execution import RoiExecutionContext
from research_platform.neuro.roi_handoff import (
    generate_loso_roi_set_plan_object,
    inventory_completed_subject_ffx_outputs,
    map_ffx_outputs_to_loso_fixed_effects_inputs,
    plan_loso_roi_handoff,
)


SUBJECTS = ("participant-a", "participant-b", "participant-c")
SESSION_ID = "sessiona"
TASK_ID = "taskalpha"
RUN_ID = "runa"
MODEL_ID = "modelalpha"
CONTRAST_ID = "contrastalpha"
ROI_SET_NAME = "roialpha"
ROI_LABEL = "RoiAlpha"


def _localizer_document() -> dict[str, object]:
    return {
        "localizer_fixed_effects": {
            "feat_sources": [
                {
                    "name": "localizer-source",
                    "root_ref": "feat-root",
                    "feat_dir_template": "{participant_id}/{session_id}/{task_id}/{run_id}.feat",
                }
            ],
            "contrast_aliases": [{"id": CONTRAST_ID, "aliases": ["contrast alpha"]}],
            "runs": [
                {
                    "participant_id": subject_id,
                    "session_id": SESSION_ID,
                    "task_id": TASK_ID,
                    "run_id": RUN_ID,
                }
                for subject_id in SUBJECTS
            ],
            "outputs": {
                "root_ref": "ffx-root",
                "output_dir_template": "fixed-effects/{participant_id}/{session_id}/{task_id}/{contrast_id}/ffx.feat",
                "work_dir_template": "work/{participant_id}/{session_id}/{task_id}/{contrast_id}",
            },
            "min_complete_runs": 1,
        }
    }


def _write_run_level_feat(feat_root: Path, subject_id: str) -> None:
    feat_dir = feat_root / subject_id / SESSION_ID / TASK_ID / f"{RUN_ID}.feat"
    stats_dir = feat_dir / "stats"
    stats_dir.mkdir(parents=True)
    (feat_dir / "design.fsf").write_text('set fmri(conname_real.1) "contrast alpha"\n', encoding="utf-8")
    (stats_dir / "cope1.nii.gz").write_text("run cope\n", encoding="utf-8")
    (stats_dir / "varcope1.nii.gz").write_text("run varcope\n", encoding="utf-8")
    (feat_dir / "mask.nii.gz").write_text("run mask\n", encoding="utf-8")


def _planned_path(plan: object, job_id: str, path_kind: str) -> Path:
    for row in plan.output_path_rows:
        if row.job_id == job_id and row.path_kind == path_kind:
            return Path(row.path)
    raise AssertionError(f"Missing planned path {job_id} {path_kind}")


def _materialize_subject_ffx_outputs(plan: object, *, missing: set[tuple[str, str]] | None = None) -> dict[str, object]:
    missing = missing or set()
    checks: list[dict[str, str]] = []
    completed_rows: list[dict[str, object]] = []
    for job in plan.ffx_job_rows:
        job_checks: list[dict[str, str]] = []
        for path_kind, text in (
            ("output_cope", "ffx cope\n"),
            ("output_varcope", "ffx varcope\n"),
            ("output_mask", "ffx mask\n"),
        ):
            path = _planned_path(plan, job.job_id, path_kind)
            if (job.job_id, path_kind) not in missing:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            row = {
                "job_id": job.job_id,
                "path_kind": path_kind,
                "path": str(path),
                "status": "present" if path.is_file() else "missing",
            }
            checks.append(row)
            job_checks.append(row)
        if all(row["status"] == "present" for row in job_checks):
            completed_rows.append({"job_id": job.job_id, "status": "completed", "expected_outputs": job_checks})
    return {
        "status": "ok" if completed_rows else "error",
        "executed": True,
        "completed_job_rows": completed_rows,
        "expected_output_check_rows": checks,
    }


def _plan(root: Path):
    feat_root = root / "feat"
    ffx_root = root / "ffx"
    for subject_id in SUBJECTS:
        _write_run_level_feat(feat_root, subject_id)
    return plan_localizer_fixed_effects(
        _localizer_document(),
        roots={"feat-root": feat_root, "ffx-root": ffx_root},
    )


def _roi_document() -> dict[str, object]:
    return {
        "roi_set": {
            "name": ROI_SET_NAME,
            "backend": "fsl_flame1",
            "subjects": list(SUBJECTS),
            "held_out_subjects": ["participant-a"],
            "session": SESSION_ID,
            "task": TASK_ID,
            "model": MODEL_ID,
            "space": "spaceAlpha",
            "min_group_n": 1,
            "outputs": {"root_ref": "roi-output-root", "path": "roi-runtime"},
            "fixed_effects_inputs": _fixed_effects_inputs(),
            "group_mask": {
                "root_ref": "ffx-root",
                "pattern": "group/{session_id}/func/group_{session_id}_task-{task_id}_space-{space}_mask.nii.gz",
            },
            "contrasts": [{"id": CONTRAST_ID, "cope_number": 1, "desc": "contrastAlpha"}],
            "rois": [
                {
                    "label": ROI_LABEL,
                    "family": "loso_group_map",
                    "backend": "fsl_flame1",
                    "desc": "contrastAlpha",
                    "contrast": CONTRAST_ID,
                    "group": "roi-group-alpha",
                    "tags": ["tag-alpha"],
                    "seed_coordinate": [1, 2, 3],
                    "search_radius_mm": 4,
                    "sphere_radius_mm": 2,
                    "z_threshold": 3,
                    "allow_below_threshold_fallback": True,
                    "mask_intersection_policy": "none",
                }
            ],
        }
    }


def _fixed_effects_inputs() -> dict[str, object]:
    return {
        "root_ref": "ffx-root",
        "cope_dir": "fixed-effects/{subject_id}/{session_id}/{task_id}/{contrast_id}/ffx.feat",
        "cope_image": "stats/cope{cope_number}.nii.gz",
        "varcope_image": "stats/varcope{cope_number}.nii.gz",
        "mask_image": "mask.nii.gz",
    }


def _write_group_mask(root: Path) -> None:
    group_mask = root / "ffx" / "group" / SESSION_ID / "func" / f"group_{SESSION_ID}_task-{TASK_ID}_space-spaceAlpha_mask.nii.gz"
    group_mask.parent.mkdir(parents=True)
    group_mask.write_text("group mask\n", encoding="utf-8")


def _context(root: Path) -> RoiExecutionContext:
    return RoiExecutionContext(
        workspace_root=root,
        project_root=root / "project",
        artifacts_root=root / "artifacts",
        root_refs={
            "ffx-root": root / "ffx",
            "roi-output-root": root / "roi-output",
        },
    )


def _snapshot(root: Path) -> tuple[tuple[str, str, int | None], ...]:
    rows: list[tuple[str, str, int | None]] = []
    for path in sorted(root.rglob("*")):
        kind = "file" if path.is_file() else "dir"
        size = path.stat().st_size if path.is_file() else None
        rows.append((path.relative_to(root).as_posix(), kind, size))
    return tuple(rows)


class ReceiptHandoffTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.plan = _plan(self.root)
        self.compact = _materialize_subject_ffx_outputs(self.plan)
        _write_group_mask(self.root)

    def reject(self, plan, result):
        for check in (False, True):
            with self.subTest(check=check):
                rows = inventory_completed_subject_ffx_outputs(plan, execution_result=result, check_filesystem=check)
                self.assertFalse(any(row.complete for row in rows))
                handoff = plan_loso_roi_handoff(
                    localizer_ffx_plan=plan, localizer_ffx_execution_result=result, check_filesystem=check,
                    roi_set_document=_roi_document(), context=_context(self.root),
                )
                self.assertFalse(handoff.valid)
                self.assertTrue(handoff.errors)
                self.assertFalse(handoff.fixed_effects_input_mapping_rows)
                self.assertFalse(handoff.existing_roi_build_preview_rows)

    def test_compact_requires_complete_and_consistent_claims(self):
        for change in (
            lambda r: r.update(status="error"),
            lambda r: r.update(executed=False),
            lambda r: r.update(errors=["error"]),
            lambda r: r.update(failed_job_rows=[r["completed_job_rows"][0]]),
            lambda r: r.update(command_records=[]),
            lambda r: r["completed_job_rows"].append(r["completed_job_rows"][0]),
            lambda r: r["expected_output_check_rows"].append(r["expected_output_check_rows"][0]),
            lambda r: r["completed_job_rows"][0]["expected_outputs"].pop(),
            lambda r: r["expected_output_check_rows"][0].update(path_kind="other"),
            lambda r: r["expected_output_check_rows"][0].update(path="elsewhere.nii.gz"),
            lambda r: r["expected_output_check_rows"][0].update(status="missing"),
            lambda r: r["completed_job_rows"][0]["expected_outputs"][0].update(path="other.nii.gz"),
            lambda r: r["completed_job_rows"][0].update(subject_id="other"),
        ):
            result = json.loads(json.dumps(self.compact))
            change(result)
            with self.subTest(line=change.__code__.co_firstlineno):
                self.reject(self.plan, result)

    def test_edited_plan_does_not_authorize_files(self):
        for change in (
            lambda p: p["ffx_job_rows"].append(p["ffx_job_rows"][0]),
            lambda p: p["ffx_job_rows"][0].update(subject_id="other"),
            lambda p: p["ffx_job_rows"][0].update(run_ids=["other"]),
            lambda p: p["output_path_rows"].append(p["output_path_rows"][0]),
            lambda p: p["output_path_rows"][0].update(path="elsewhere"),
        ):
            plan = self.plan.to_dict()
            change(plan)
            with self.subTest(line=change.__code__.co_firstlineno):
                self.reject(plan, self.compact)

    def test_inventory_and_compact_are_explicitly_unverified(self):
        (self.root / "feat").rename(self.root / "archived")
        for source, options in (("filesystem", {}), ("compact_unverified", {"execution_result": self.compact})):
            with self.subTest(source=source):
                rows = inventory_completed_subject_ffx_outputs(self.plan, **options)
                self.assertEqual([row.completion_source for row in rows if row.complete], [source] * 3)
                strict = inventory_completed_subject_ffx_outputs(self.plan, require_verified_execution=True, **options)
                self.assertFalse(any(row.complete for row in strict))
        unchecked = plan_loso_roi_handoff(
            localizer_ffx_plan=self.plan, check_filesystem=False, roi_set_document=_roi_document(),
            context=_context(self.root),
        )
        self.assertFalse(unchecked.valid)
        self.assertEqual(unchecked.source_spec.completion_check, "planned_unchecked")
        self.assertFalse(unchecked.existing_roi_build_preview_rows)
        self.reject(self.plan, None)

    def test_no_evidence_precedence_or_fallback_in_config(self):
        options = {"localizer_ffx_plan": self.plan, "context": _context(self.root), "roi_set_document": _roi_document()}
        config = {"ffx_plan": self.plan.to_dict(), "ffx_execution_result": self.compact}
        for wrap in (
            lambda x: {"document": x},
            lambda x: {"handoff_config": x},
            lambda x: {"document": {"roi_handoff": x}},
            lambda x: {"document": {"analysis_workflow": {"extensions": {"mvpa": {"loso_roi_handoff": x}}}}},
        ):
            valid = plan_loso_roi_handoff(**options, **wrap(config), preview_existing_roi_build=False)
            self.assertEqual(valid.source_spec.completion_check, "compact_unverified")
            self.assertTrue(valid.valid, valid.errors)
            for update in (
                {"ffx_execution_result": None}, {"ffx_execution_result": {}}, {"ffx_execution_result": False},
                {"ffx_execution_result": "none"}, {"localizer_fixed_effects_execution_result": {"status": "error"}},
                {"ffx_plan": {}}, {"require_verified_execution": True}, {"require_verified_execution": "false"},
            ):
                with self.subTest(line=wrap.__code__.co_firstlineno, update=update):
                    handoff = plan_loso_roi_handoff(**options, **wrap({**config, **update}))
                    self.assertFalse(handoff.valid)
                    self.assertFalse(handoff.fixed_effects_input_mapping_rows)
                    self.assertFalse(handoff.existing_roi_build_preview_rows)
        for override in ({"require_verified_execution": False}, {"handoff_config": {"require_verified_execution": False}}):
            handoff = plan_loso_roi_handoff({"roi_handoff": {"require_verified_execution": True}}, **options, **override)
            self.assertFalse(handoff.valid)

    def test_config_honors_keyword_spellings_and_filesystem_choice(self):
        valid = plan_loso_roi_handoff(handoff_config={
            "localizer_ffx_plan": self.plan, "localizer_ffx_execution_result": self.compact,
        })
        self.assertTrue(valid.valid, valid.errors)
        self.assertEqual(valid.source_spec.completion_check, "compact_unverified")
        for override in (
            {"localizer_ffx_execution_result": {"status": "error", "executed": False}},
            {"localizer_ffx_plan": {}}, {"check_filesystem": False}, {"check_filesystem": "false"},
        ):
            with self.subTest(override=override):
                handoff = plan_loso_roi_handoff(
                    {"roi_handoff": {"ffx_plan": self.plan}}, handoff_config=override,
                )
                self.assertFalse(handoff.valid)
                self.assertTrue(handoff.errors)
                self.assertFalse(handoff.handoff_rows)
        conflict = plan_loso_roi_handoff(
            {"loso_roi_handoff": {"check_filesystem": False}}, check_filesystem=True, localizer_ffx_plan=self.plan,
        )
        self.assertFalse(conflict.valid)

    def test_file_inventory_rejects_empty_links_and_redirected_parents(self):
        path = _planned_path(self.plan, self.plan.ffx_job_rows[0].job_id, "output_cope")
        backup = self.root / "copy.nii.gz"
        path.rename(backup)
        for make in (path.touch, lambda: path.hardlink_to(backup), lambda: path.symlink_to(backup)):
            make()
            self.assertFalse(inventory_completed_subject_ffx_outputs(self.plan)[0].complete)
            path.unlink()
        backup.rename(path)
        directory = path.parent
        directory.rename(self.root / "stats")
        directory.symlink_to(self.root / "stats", target_is_directory=True)
        self.assertFalse(inventory_completed_subject_ffx_outputs(self.plan)[0].complete)


def _simulated_ffx(root):
    subjects = ["A01", "B02", "C04"]
    config = _localizer_document()
    feat = root / "feat"

    def image(path, value):
        img = nib.Nifti1Image(np.asarray(value, dtype=np.float32), np.eye(4))
        img.header.set_xyzt_units("mm")
        nib.save(img, path)

    for index, run in enumerate(config["localizer_fixed_effects"]["runs"]):
        run["participant_id"] = subjects[index]
        _write_run_level_feat(feat, subjects[index])
        directory = feat / subjects[index] / SESSION_ID / TASK_ID / f"{RUN_ID}.feat"
        ones = np.ones((2, 2, 2))
        image(directory / "mask.nii.gz", ones)
        image(directory / "stats/cope1.nii.gz", (3 + 10 * index) * ones)
        image(directory / "stats/varcope1.nii.gz", ones)

    def simulate(argv):
        if argv[0] == "fslmerge":
            image(argv[2], nib.load(argv[3]).get_fdata()[..., None])
        else:
            flags = dict(arg.split("=", 1) for arg in argv[1:])
            stats = Path(flags["--ld"])
            stats.mkdir()
            for key, name in (("--cope", "cope1"), ("--vc", "varcope1")):
                image(stats / (name + ".nii.gz"), nib.load(flags[key]).get_fdata()[..., 0])
        return types.SimpleNamespace(args=argv, returncode=0)

    plan = plan_localizer_fixed_effects(config, roots={"feat-root": feat, "ffx-root": root / "ffx"})
    result = execute_localizer_fixed_effects_plan(plan, runner=simulate)
    if result["status"] != "ok":
        raise AssertionError(result["errors"])
    _write_group_mask(root)
    document = _roi_document()
    document["roi_set"].update(subjects=subjects, held_out_subjects=["A01"])
    return plan, result, document


class MatchedHandoffTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.plan, self.execution, self.document = _simulated_ffx(self.root)
        self.roi = self.document["roi_set"]
        self.rows = inventory_completed_subject_ffx_outputs(self.plan, execution_result=self.execution)
        self.context = _context(self.root)

    def handoff(self, **options):
        return plan_loso_roi_handoff(
            roi_set_document=self.document, localizer_ffx_plan=self.plan,
            localizer_ffx_execution_result=self.execution, context=self.context, **options,
        )

    def rejected(self, **options):
        handoff = self.handoff(**options)
        self.assertTrue(handoff.errors)
        self.assertFalse(handoff.existing_roi_build_preview_rows)
        self.assertFalse(any(row.matched_fixed_effects_input for row in handoff.handoff_rows))
        self.assertFalse(any(row.matched_source_job_id for row in handoff.fixed_effects_input_mapping_rows))

    def test_source_inventory_must_be_consistent_even_without_roi(self):
        available = map_ffx_outputs_to_loso_fixed_effects_inputs(self.rows)
        self.assertEqual(len(available), 3)
        self.assertFalse(any(row.matched_source_job_id for row in available))
        for updates in (
            {"subject_id": "X"}, {"session_id": "X"}, {"task_id": "X"}, {"contrast_id": "X"},
            {"source_name": "other"}, {"fixed_effects_cope_number": "2"}, {"status": "failed"},
            {"run_ids": []}, {"run_ids": ["one", "one"]}, {"source_job_id": "other"},
            {"errors": ["wrong"]}, {"missing_paths": ["other"]}, {"complete": False},
            {"source_job_id": self.rows[1].source_job_id}, {"cope_path": self.rows[1].cope_path},
            {"varcope_path": self.rows[0].cope_path}, {"output_dir": self.rows[1].output_dir},
        ):
            rows = [row.to_dict() for row in self.rows]
            rows[0].update(updates)
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                map_ffx_outputs_to_loso_fixed_effects_inputs(rows)
        with self.assertRaises(ValueError):
            map_ffx_outputs_to_loso_fixed_effects_inputs([*self.rows, self.rows[0]])

    def test_equivalent_declarations_and_explicit_subset_remain_supported(self):
        self.roi["subjects"] = ["sub-B02", "A01"]
        config = {"roi_set": copy.deepcopy(self.roi), "fixed_effects_inputs": _fixed_effects_inputs()}
        handoff = self.handoff(handoff_config=config, generate_plan_object=True)
        self.assertTrue(handoff.valid, handoff.errors)
        self.assertEqual(len(handoff.fixed_effects_input_mapping_rows), 2)
        rows = [row.to_dict() for row in reversed(self.rows)]
        rows[1]["subject_id"] = "sub-B02"
        rows[1]["session_id"] = "ses-" + SESSION_ID
        mapped = map_ffx_outputs_to_loso_fixed_effects_inputs(rows, roi_set_document=self.document, context=self.context)
        self.assertTrue(all(row.complete for row in mapped))
        self.roi["subjects"] = ["A01", "sub-A01", "C04"]
        self.rejected()

    def test_shared_mask_and_coherent_job_labels_are_available(self):
        rows = [item.to_dict() for item in self.rows]
        rows[1]["mask_path"] = rows[0]["mask_path"]
        self.assertTrue(all(r.complete for r in map_ffx_outputs_to_loso_fixed_effects_inputs(rows)))
        for updates in ({"mask_path": rows[0]["cope_path"]}, {"subject": "A01"}, {"model": "m", "model_id": "n"}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                map_ffx_outputs_to_loso_fixed_effects_inputs([rows[0], dict(rows[1], **updates)])

    def test_failed_scoped_result_never_falls_back_to_supplied_files(self):
        error = {"status": "error", "executed": False}
        for config in (
            {"execution_result": error}, {"roi_handoff": {"execution_result": error}},
            {"analysis_workflow": {"name": "metadata"}, "ffx_plan": self.plan, "execution_result": error},
        ):
            handoff = plan_loso_roi_handoff(
                localizer_ffx_plan=self.plan, handoff_config=config, context=self.context,
                roi_set_document=self.document,
            )
            self.assertFalse(handoff.valid)
            self.assertFalse(handoff.existing_roi_build_preview_rows)
        handoff = plan_loso_roi_handoff(
            {"analysis_workflow": {"name": "metadata"}, "execution_result": error},
            localizer_ffx_plan=self.plan, context=self.context, roi_set_document=self.document,
        )
        self.assertTrue(handoff.valid, handoff.errors)

    def test_invalid_handoff_parents_cannot_fall_back_to_file_inspection(self):
        failed = {"require_verified_execution": True, "execution_result": {"status": "error", "executed": False}}
        for layer in ("document", "handoff_config"):
            for value in (
                [{"roi_handoff": failed}],
                {"analysis_workflow": False},
                {"analysis_workflow": {"extensions": None}},
                {"analysis_workflow": {"extensions": {"mvpa": "invalid"}}},
                {"analysis_workflow": {"mvpa": [{"roi_handoff": failed}]}},
            ):
                with self.subTest(layer=layer, value=value):
                    handoff = plan_loso_roi_handoff(
                        localizer_ffx_plan=self.plan, roi_set_document=self.document,
                        context=self.context, **{layer: value},
                    )
                    self.assertFalse(handoff.valid)
                    self.assertFalse(handoff.completed_ffx_output_rows)
                    self.assertFalse(handoff.existing_roi_build_preview_rows)
        metadata = {"analysis_workflow": {"extensions": {"mvpa": {}, "other": [failed]}}}
        self.assertTrue(self.handoff(document=metadata, handoff_config={}).valid)

    def test_bad_sections_and_incomplete_contrast_mappings_fail_even_with_a_valid_layer(self):
        for config in (
            [{"execution_result": {"status": "error"}}], {"roi_handoff": []},
            {"loso_roi_handoff": False}, {"step5_handoff": None},
            {"analysis_workflow": {"extensions": {"mvpa": {"roi_handoff": []}}}},
            {"contrast_mapping": []}, {"contrast_mapping": [{}]}, {"contrast_mapping": [{"target": CONTRAST_ID}]},
            {"contrast_handoffs": [{"from": CONTRAST_ID}]},
        ):
            with self.subTest(config=config):
                self.rejected(handoff_config=config)
        self.assertTrue(self.handoff(handoff_config={"contrast_aliases": [{"alias": "display"}]}).valid)

    def test_only_consistent_roots_can_authorize_a_match(self):
        alias = self.root / "alias"
        alias.symlink_to(self.root / "ffx")
        roots = {"ffx-root": {"path": alias, "root": self.root / "ffx"}, "unused": self.root / "unused"}
        handoff = self.handoff(roots=roots)
        self.assertTrue(handoff.valid, handoff.errors)
        self.assertNotIn("unused", {r.root_ref for r in handoff.provenance_root_rows})
        for name in ("ffx-root", "roi-output-root"):
            with self.subTest(name=name):
                self.rejected(roots={name: self.root / "elsewhere"})
        roots["roi-output-root"] = self.root / "roi-output"
        for directory in (self.root / "ffx", self.root / "elsewhere"):
            roots["ffx-root"]["root"] = directory
            result = plan_loso_roi_handoff(
                localizer_ffx_plan=self.plan, roi_set_document=self.document, roots=roots,
            )
            self.assertEqual(result.valid, directory == self.root / "ffx", result.errors)

    def test_only_contrasts_requested_by_rois_need_matches(self):
        self.roi["contrasts"].append({"id": "other", "cope_number": 1, "desc": "other"})
        self.assertEqual(len(roi_loso.discover_subject_fixed_effects_inputs(self.document, context=self.context)), 6)
        for preview in (True, False):
            result = self.handoff(preview_existing_roi_build=preview)
            self.assertTrue(result.valid, result.errors)
            self.assertEqual(len(result.fixed_effects_input_mapping_rows), 3)
        self.roi["rois"].append(dict(self.roi["rois"][0], label="SeedB", contrast="other"))
        for preview in (True, False):
            self.rejected(preview_existing_roi_build=preview)

    def test_one_source_job_cannot_prove_two_model_assignments(self):
        for model in (MODEL_ID, "other"):
            self.roi["model"] = model
            self.assertTrue(self.handoff().valid)
        self.roi["model"] = [MODEL_ID, "other"]
        for preview in (True, False):
            self.rejected(preview_existing_roi_build=preview)

    def test_inconsistent_input_declarations_cannot_be_silently_replaced(self):
        self.roi["fixed_effects_inputs"]["cope_image"] = "other.nii.gz"
        self.roi["rois"][0]["fixed_effects_inputs"] = {"cope_image": "stats/cope1.nii.gz"}
        self.rejected(preview_existing_roi_build=False)
        self.rejected()

    def test_missing_roi_name_never_starts_a_preview(self):
        del self.roi["name"]
        self.rejected()

    def test_same_paths_wrong_session_task_model_or_index_never_match(self):
        config = self.roi["fixed_effects_inputs"]
        config["cope_dir"] = config["cope_dir"].replace("{session_id}", SESSION_ID).replace("{task_id}", TASK_ID)
        for key in ("session", "task"):
            original = self.roi[key]
            self.roi[key] = "other"
            for preview in (True, False):
                with self.subTest(key=key, preview=preview):
                    self.rejected(preview_existing_roi_build=preview)
            self.roi[key] = original
        config.update(cope_image="stats/cope1.nii.gz", varcope_image="stats/varcope1.nii.gz")
        self.roi["contrasts"][0]["cope_number"] = 2
        self.rejected()
        self.roi["contrasts"][0]["cope_number"] = 1
        rows = [row.to_dict() for row in self.rows]
        rows[0]["model"] = "other"
        mapped = map_ffx_outputs_to_loso_fixed_effects_inputs(rows, roi_set_document=self.document, context=self.context)
        self.assertFalse(mapped[0].complete)
        self.assertIsNone(mapped[0].matched_source_job_id)

    def test_subset_and_repeated_rois_match_only_actual_contributors(self):
        self.roi.update(subjects=["sub-C04", "A01"], held_out_subjects=["A01"])
        self.roi["rois"].append(dict(self.roi["rois"][0], label="SeedB"))
        handoff = self.handoff()
        self.assertTrue(handoff.valid, handoff.errors)
        self.assertEqual([r.subject_id for r in handoff.handoff_rows if r.matched_fixed_effects_input], ["A01", "C04"])
        self.assertEqual(len(handoff.existing_roi_build_preview_rows), 2)
        for action in handoff.existing_roi_build_preview_rows:
            job = action.metadata["loso_group_job"]
            self.assertEqual(job["training_subjects"], ["C04"])
            self.assertEqual(nib.load(job["training_inputs"][0]["cope_path"]).get_fdata().flat[0], 23)
        self.roi["held_out_subjects"] = ["external"]
        self.assertIn("external target", str(self.handoff().warnings))
        self.roi["missing_inputs"] = "error"
        self.rejected()

    def test_only_explicit_directional_aliases_allow_different_contrast_ids(self):
        self.roi["fixed_effects_inputs"]["cope_dir"] = self.roi["fixed_effects_inputs"]["cope_dir"].replace(
            "{contrast_id}", CONTRAST_ID,
        )
        self.roi["contrasts"][0].update(id="new", desc=CONTRAST_ID)
        self.roi["rois"][0].update(contrast="new")
        for aliases in ([], [{"source": "new", "target": CONTRAST_ID}],
                        [{"alias": CONTRAST_ID, "target": "new"}],
                        [{"from": CONTRAST_ID, "to": "new"}, {"from": "other", "to": "new"}]):
            with self.subTest(aliases=aliases):
                self.rejected(handoff_config={"contrast_mapping": aliases})
        alias = {"source_contrast_id": CONTRAST_ID, "target_contrast_id": "new"}
        handoff = self.handoff(handoff_config={"contrast_mapping": [alias]})
        self.assertTrue(handoff.valid, handoff.errors)
        self.assertTrue(all(row.matched_fixed_effects_input for row in handoff.handoff_rows))
        for aliases in (handoff.contrast_alias_rows, [row.to_dict() for row in handoff.contrast_alias_rows]):
            replay = self.handoff(handoff_config={"contrast_aliases": aliases})
            self.assertTrue(replay.valid, replay.errors)
            direct = map_ffx_outputs_to_loso_fixed_effects_inputs(
                self.rows, roi_set_document=self.document, context=self.context, contrast_aliases=aliases,
            )
            self.assertTrue(all(row.complete for row in direct))
        self.rejected(handoff_config={"contrast_mapping": [alias, {"source": "new", "target": "new"}]})
        self.rejected(handoff_config={"contrast_aliases": [{**alias, "from": "other"}]})
        direct = map_ffx_outputs_to_loso_fixed_effects_inputs(
            self.rows, roi_set_document=self.document, context=self.context,
            contrast_aliases=[{"from": CONTRAST_ID, "to": "new"}],
        )
        self.assertTrue(all(row.complete for row in direct))

    def test_conflicting_settings_and_alternate_inputs_have_no_preview(self):
        different = copy.deepcopy(self.document)
        different["roi_set"]["subjects"] = ["A01", "B02"]
        for config in (
            {"roi_set": different}, {"roi_set_document": different}, {"generate_plan_object": "maybe"},
            {"preview_existing_roi_build": "maybe"}, {"execution_result": {"status": "error"}},
            {"fixed_effects_inputs": {"cope_dir": "other"}, "generate_plan_object": True},
        ):
            with self.subTest(config=list(config)):
                self.rejected(handoff_config=config)
        for row in self.rows:
            Path(row.output_dir, "alternate.nii.gz").write_bytes(Path(row.cope_path).read_bytes())
        self.roi["rois"][0]["fixed_effects_inputs"] = {"cope_image": "alternate.nii.gz"}
        self.rejected(preview_existing_roi_build=False)
        self.rejected()

    def test_preview_checks_the_planners_actual_members_and_files(self):
        original = roi_execution.plan_roi_build(self.document, context=self.context)
        for key, value in (("subject_id", "A01"), ("cope_path", self.rows[0].cope_path)):
            changed = copy.deepcopy(original)
            changed.actions[0].metadata["loso_group_job"]["training_inputs"][0][key] = value
            with self.subTest(key=key), mock.patch.object(roi_execution, "plan_roi_build", return_value=changed):
                self.rejected()
        for key in ("subject_id", "task_id", "session_id", "model"):
            changed = copy.deepcopy(original)
            changed.actions[0].metadata["entities"][key] = "other"
            with self.subTest(key=key), mock.patch.object(roi_execution, "plan_roi_build", return_value=changed):
                self.rejected()


class RoiHandoffTests(unittest.TestCase):
    def test_completed_ffx_outputs_map_to_existing_loso_fixed_effects_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            plan = _plan(root)
            execution = _materialize_subject_ffx_outputs(plan)
            _write_group_mask(root)
            document = _roi_document()
            before = _snapshot(root)

            handoff = plan_loso_roi_handoff(
                roi_set_reference="roi-alpha.yaml",
                roi_set_document=document,
                localizer_ffx_plan=plan,
                localizer_ffx_execution_result=execution,
                context=_context(root),
                preview_existing_roi_build=False,
            )
            after = _snapshot(root)

        self.assertEqual(handoff.status, "ok")
        self.assertFalse(handoff.executed)
        self.assertTrue(handoff.plan_only)
        self.assertEqual(before, after)
        self.assertEqual(len(handoff.completed_ffx_output_rows), 3)
        self.assertTrue(all(row.complete for row in handoff.completed_ffx_output_rows))
        self.assertEqual({row.status for row in handoff.fixed_effects_input_mapping_rows}, {"matched"})
        self.assertEqual(handoff.existing_roi_build_preview_rows, ())
        json.dumps(handoff.to_dict(), allow_nan=False, sort_keys=True)

    def test_missing_completed_ffx_output_produces_error_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            plan = _plan(root)
            first_job = plan.ffx_job_rows[0].job_id
            execution = _materialize_subject_ffx_outputs(plan, missing={(first_job, "output_mask")})

            handoff = plan_loso_roi_handoff(
                roi_set_reference="roi-alpha.yaml",
                localizer_ffx_plan=plan,
                localizer_ffx_execution_result=execution,
                roots={"ffx-root": root / "ffx", "roi-output-root": root / "roi-output"},
                preview_existing_roi_build=False,
            )

        self.assertEqual(handoff.status, "error")
        self.assertTrue(any(row.path_kind == "output_mask" for row in handoff.missing_ffx_output_rows))
        self.assertTrue(any("not complete" in error for error in handoff.errors))

    def test_existing_roi_set_reference_and_document_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            plan = _plan(root)
            execution = _materialize_subject_ffx_outputs(plan)
            _write_group_mask(root)
            document = _roi_document()
            original = copy.deepcopy(document)

            handoff = plan_loso_roi_handoff(
                roi_set_reference="preserved-roi-set.yaml",
                roi_set_document=document,
                localizer_ffx_plan=plan,
                localizer_ffx_execution_result=execution,
                context=_context(root),
                preview_existing_roi_build=False,
            )

        self.assertEqual(document, original)
        self.assertEqual(handoff.roi_set_rows[0].roi_set_reference, "preserved-roi-set.yaml")
        self.assertTrue(handoff.roi_set_rows[0].preserved)

    def test_generated_roi_set_plan_object_is_in_memory_and_json_safe(self) -> None:
        document = _roi_document()
        original = copy.deepcopy(document)
        del document["roi_set"]["fixed_effects_inputs"]  # type: ignore[index]

        generated = generate_loso_roi_set_plan_object(
            document,
            fixed_effects_inputs=_fixed_effects_inputs(),
            validate_personal_paths=False,
        )

        self.assertNotIn("fixed_effects_inputs", document["roi_set"])  # type: ignore[operator]
        self.assertIn("fixed_effects_inputs", generated["roi_set"])
        self.assertIn("fixed_effects_inputs", original["roi_set"])  # sanity check the helper input is complete elsewhere
        json.dumps(generated, allow_nan=False, sort_keys=True)

    def test_handoff_reuses_existing_roi_build_planner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            plan, execution, document = _simulated_ffx(root)
            with mock.patch.object(roi_execution, "plan_roi_build", wraps=roi_execution.plan_roi_build) as planner:
                handoff = plan_loso_roi_handoff(
                    roi_set_document=document,
                    localizer_ffx_plan=plan,
                    localizer_ffx_execution_result=execution,
                    context=_context(root),
                )
            self.assertEqual(planner.call_count, 1)
            expected = roi_execution.plan_roi_build(document, context=_context(root))
            self.assertTrue(handoff.valid, handoff.errors)
            self.assertEqual(handoff.existing_roi_build_preview_rows[0].mask_path, str(expected.actions[0].mask_path))
            self.assertEqual(handoff.package_plan_preview_rows[0].package_api, "research_platform.neuro.roi_execution.plan_roi_build")

    def test_catalog_metadata_and_contrast_aliases_are_metadata_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            plan = _plan(root)
            execution = _materialize_subject_ffx_outputs(plan)
            handoff = plan_loso_roi_handoff(
                roi_set_document=_roi_document(),
                localizer_ffx_plan=plan,
                localizer_ffx_execution_result=execution,
                context=_context(root),
                preview_existing_roi_build=False,
            )

        catalog = handoff.roi_catalog_rows[0].to_dict()
        self.assertEqual(catalog["metadata"]["group"], "roi-group-alpha")
        self.assertNotIn("seed_coordinate", catalog["metadata"])
        self.assertNotIn("z_threshold", catalog["metadata"])
        self.assertTrue(all(row.status == "metadata_only" for row in handoff.contrast_alias_rows))

    def test_module_keeps_bounded_import_and_call_surface(self) -> None:
        source = (PACKAGE_ROOT / "src" / "research_platform" / "neuro" / "roi_handoff.py").read_text(encoding="utf-8")
        forbidden = (
            "research_platform.analysis",
            "research_platform.hpc",
            "pipelines",
            "ops.",
            "nibabel",
            "numpy",
            "pandas",
            "scipy",
            "sklearn",
            "nilearn",
            "rsatoolbox",
            "run_roi_build",
            "run_roi_extraction",
            "execute_loso_build_action",
            "run_mvpa",
            "extract_patterns",
            "compute_distances",
            "confidential-study-marker",
            "private-task-marker",
            "private-cohort-marker",
            "participant-alpha",
            "participant-beta",
        )
        for token in forbidden:
            self.assertNotIn(token, source)

    def test_public_inventory_and_mapping_helpers_are_json_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            plan = _plan(root)
            execution = _materialize_subject_ffx_outputs(plan)
            rows = inventory_completed_subject_ffx_outputs(plan, execution_result=execution)
            mapped = map_ffx_outputs_to_loso_fixed_effects_inputs(rows)

        self.assertTrue(all(row.complete for row in rows))
        self.assertEqual(len(mapped), len(rows))
        json.dumps([row.to_dict() for row in rows], allow_nan=False, sort_keys=True)
        json.dumps([row.to_dict() for row in mapped], allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    unittest.main()
