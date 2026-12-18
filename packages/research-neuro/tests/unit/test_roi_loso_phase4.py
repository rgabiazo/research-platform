from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import copy
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

try:
    import numpy as np
    import nibabel as nib
except ImportError:  # pragma: no cover - local minimal environments may skip.
    np = None  # type: ignore[assignment]
    nib = None  # type: ignore[assignment]

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
BIDS_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-bids"
sys.path.insert(0, str(PACKAGE_ROOT / "src"))
sys.path.insert(0, str(BIDS_PACKAGE_ROOT / "src"))

from research_platform.neuro.fsl.flame import (
    build_flame1_command_plan,
    execute_flame1_command_plan,
    write_one_sample_group_mean_design,
)
from research_platform.neuro.roi_execution import (
    RoiExecutionContext,
    plan_roi_build,
    preflight_roi_build,
    run_roi_build,
)
from research_platform.neuro.roi import (
    RoiDefinition,
    normalize_sidecar_provenance,
    validate_portable_provenance_paths,
    validate_roi_sidecar_document,
)
from research_platform.neuro.roi_loso import (
    build_loso_group_map_cache_key,
    discover_loso_group_mask_inputs,
    discover_subject_fixed_effects_inputs,
    execute_loso_build_action,
    load_loso_roi_set_config,
    materialize_generated_group_mask,
    plan_loso_group_map_jobs,
)


def fake_find_loso_fsl_tool(tool: str, **_: object) -> str | None:
    if tool in {"fslmerge", "flameo"}:
        return f"/mock/fsl/bin/{tool}"
    return None


class LosoMembershipTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.context = _context(self.root)
        self.document = _loso_document(two_rois=True)
        self.fields = self.document["roi_set"]
        _write_fixed_effects_tree(self.root, subjects=("001", "002", "003"))
        self.inputs = discover_subject_fixed_effects_inputs(self.document, context=self.context)
        for row, value in zip(self.inputs, ("3", "13", "23"), strict=True):
            row.cope_path.write_text(value)

    def jobs(self):
        return plan_loso_group_map_jobs(self.document, context=self.context)

    def invalid(self, document=None):
        for operation in (discover_subject_fixed_effects_inputs, plan_loso_group_map_jobs):
            with self.subTest(operation=operation.__name__), self.assertRaises(ValueError):
                operation(document or self.document, context=self.context)

    def test_either_order_excludes_heldout_and_preserves_declared_training_order(self):
        for reverse in (False, True):
            self.fields["subject_ids"] = ["003", "002", "001"] if reverse else ["001", "002", "003"]
            self.fields["subjects"] = [f"sub-{item}" for item in self.fields["subject_ids"]]
            self.fields["heldout_subject"] = "001"
            job, = self.jobs()
            observed = {row.subject_id: row.cope_path.read_text() for row in job.training_inputs}
            self.assertEqual(observed, {"002": "13", "003": "23"})
            self.assertEqual(list(observed), ["003", "002"] if reverse else ["002", "003"])
            for target in ("common", "roi"):
                doc = copy.deepcopy(self.document)
                config = doc["roi_set"]
                where = [config] if target == "common" else config["rois"]
                for row in where:
                    row.setdefault("fixed_effects_inputs", {})["cope_dir"] = str(
                        self.inputs[0].cope_dir.relative_to(self.root / "derivatives")
                    )
                with self.subTest(target=target, reverse=reverse):
                    self.invalid(doc)

    def test_invalid_membership_and_ambiguous_entities(self):
        for update in (
            {"subjects": ["001", "002", "sub-002", "003"], "min_group_n": 3},
            {"subjects": []}, {"subjects": ["001", "002", "003", ""]}, {"subjects": ["sub-sub-001"]},
            {"subjects": ["001", "002", None]}, {"subjects": {"001": ["002"]}},
            {"subject_ids": ["002", "003"]}, {"loso": {"subjects": ["001"]}},
            {"held_out_subjects": []}, {"held_out_subjects": ["001", "sub-001"]},
            {"heldout_subject": "002"}, {"loso": {"held_out_subjects": ["002"]}},
            {"session": ["01", "ses-01"]}, {"session_id": "02"}, {"task_id": "other"},
            {"task": ["memory", "memory"]}, {"model": ["ModelA", "ModelA"]},
            {"contrasts": [{"id": "CondA", "cope_number": 1}, {"id": "CondA", "cope_number": 2}]},
            {"contrasts": [{"id": "CondA", "name": "other", "cope_number": 1}]},
            {"contrasts": [{"id": "CondA", "cope_number": 1, "cope": 2}]},
            {"cope_number": 2}, {"contrast_id": "other"},
            {"loso": {"cope_number": 2}}, {"loso": {"contrast": "other"}}, {"loso": ["001"]},
        ):
            doc = copy.deepcopy(self.document)
            doc["roi_set"].update(update)
            with self.subTest(update=update):
                self.invalid(doc)

    def test_exact_minimum_and_external_targets(self):
        self.fields["held_out_subjects"] = ["009"]
        self.fields["min_group_n"] = "3"
        self.fields["group_mask"] = {
            "strategy": "fixed_effects_mask_intersection", "root_ref": "artifacts_root",
            "path": "generated/{heldout_subject_dir}/mask.nii.gz",
        }
        job, = self.jobs()
        self.assertEqual(len(job.training_inputs), 3)
        self.assertIn("external target", " ".join(job.warnings))
        self.assertEqual(job.generated_group_mask.excluded_subjects, ())
        self.fields["missing_inputs"] = "error"
        with self.assertRaisesRegex(ValueError, "external target"):
            self.jobs()

    def test_minimum_is_not_truncated(self):
        for value in (2.99, float("inf"), True, 2.0, " 2", "2.0", 0):
            self.fields["min_group_n"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "min_group_n"):
                self.jobs()

    def test_aliases_rejected_even_for_incomplete_members(self):
        heldout, second, third = self.inputs
        self.fields["min_group_n"] = 1
        third.mask_path.unlink()
        for path in (second.cope_path, third.varcope_path, second.mask_path):
            data = path.read_bytes()
            for link in (path.symlink_to, path.hardlink_to):
                path.unlink()
                link(heldout.cope_path)
                with self.subTest(path=path, link=link):
                    self.invalid()
            path.unlink()
            path.write_bytes(data)
        second.mask_path.unlink()
        second.mask_path.hardlink_to(heldout.mask_path)
        job, = self.jobs()
        self.assertEqual([row.subject_id for row in job.training_inputs], ["002"])
        self.assertIn("sub-003 missing mask", " ".join(job.warnings))

    def test_empty_directory_and_paired_files_are_not_absent(self):
        for path in (self.inputs[0].cope_path, self.inputs[1].mask_path, self.inputs[2].varcope_path):
            data = path.read_bytes()
            path.write_bytes(b"")
            self.invalid()
            path.unlink()
            path.mkdir()
            self.invalid()
            path.rmdir()
            path.write_bytes(data)
        self.fields["fixed_effects_inputs"]["mask_image"] = "mask.hdr"
        self.invalid()

    def test_group_mask_cannot_alias_an_estimate(self):
        mask, = discover_loso_group_mask_inputs(self.document, context=self.context)
        mask.mask_path.unlink()
        mask.mask_path.hardlink_to(self.inputs[0].cope_path)
        for generated in (False, True):
            if generated:
                self.fields["group_mask"]["strategy"] = "fixed_effects_mask_intersection"
            for operation in (discover_loso_group_mask_inputs, discover_subject_fixed_effects_inputs, plan_loso_group_map_jobs):
                with self.subTest(operation=operation.__name__, generated=generated), self.assertRaisesRegex(
                    ValueError, "reuses"
                ):
                    operation(self.document, context=self.context)

    def test_standalone_discovery_and_sessionless_string_labels(self):
        static_only = copy.deepcopy(self.document)
        del static_only["roi_set"]["fixed_effects_inputs"]
        mask, = discover_loso_group_mask_inputs(static_only, context=self.context)
        self.assertTrue(mask.complete)
        del self.fields["group_mask"], self.fields["session"]
        self.fields["subjects"] = ["participant-a", "participant-b"]
        inputs = discover_subject_fixed_effects_inputs(self.document, context=self.context)
        self.assertEqual([item.subject_id for item in inputs], self.fields["subjects"])
        self.assertTrue(all(item.session_id is None for item in inputs))

    def test_real_absence_and_missing_policy_aliases(self):
        self.inputs[0].mask_path.unlink()
        job, = self.jobs()
        self.assertEqual(len(job.training_inputs), 2)
        self.assertIn("sub-001 missing mask", " ".join(job.warnings))
        self.fields["loso"] = {"missing_inputs": "error"}
        with self.assertRaisesRegex(ValueError, "sub-001 missing mask"):
            self.jobs()

    def test_provenance_cannot_change_the_fold_or_the_minimum(self):
        self.fields["provenance"] = {"held_out_subjects": ["002"], "min_group_n": 1}
        job, = self.jobs()
        self.assertEqual(job.heldout_subject, "001")
        self.assertEqual([item.subject_id for item in job.training_inputs], ["002", "003"])
        self.inputs[2].mask_path.unlink()
        with self.assertRaisesRegex(ValueError, "min_group_n"):
            self.jobs()

    def test_repeated_settings_must_agree_in_type(self):
        for number in (True, 1.0):
            self.fields["loso"] = {"contrasts": [dict(self.fields["contrasts"][0], cope_number=number)]}
            with self.subTest(number=number):
                self.invalid()

    def test_discovery_accepts_explicit_entities_and_per_roi_contrasts(self):
        del self.fields["contrasts"]
        for roi in self.fields["rois"]:
            roi["cope_number"] = 1
        job, = self.jobs()
        for standalone in (False, True):
            if standalone:
                del self.fields["task"], self.fields["model"]
            options = dict(context=self.context, task_id="memory", model="ModelA")
            with self.subTest(standalone=standalone):
                self.assertEqual(discover_subject_fixed_effects_inputs(self.document, **options), self.inputs)
                mask, = discover_loso_group_mask_inputs(self.document, **options)
                self.assertEqual(mask.mask_path, job.group_mask_path)

    def _add_contrast(self):
        self.fields["contrasts"].append({"id": "CondB", "cope_number": 1})
        self.fields["rois"][1]["contrast"] = "CondB"
        directories = {}
        for item in self.inputs:
            directory = item.cope_dir.with_name(item.cope_dir.name.replace("CondA", "CondB"))
            directory.mkdir()
            directories[item.subject_id] = directory
            for source in (item.cope_path, item.varcope_path, item.mask_path):
                (directory / source.name).hardlink_to(source)
        return directories

    def test_shared_inputs_across_fits_must_preserve_role_and_participant(self):
        directories = self._add_contrast()
        self.assertEqual(len(self.jobs()), 2)
        heldout = directories["001"]
        for path in (heldout / "cope1.nii.gz", heldout / "mask.nii.gz"):
            path.unlink()
            path.write_text("other fit")
        cope = directories["003"] / "cope1.nii.gz"
        for source in (self.inputs[0].cope_path, self.inputs[0].mask_path):
            cope.unlink()
            cope.hardlink_to(source)
            with self.subTest(source=source):
                self.invalid()

    def test_plan_rejects_output_collisions(self):
        job, = self.jobs()
        job.zstat_path.parent.mkdir(parents=True)
        job.zstat_path.hardlink_to(self.inputs[0].cope_path)
        with self.assertRaisesRegex(ValueError, "zstat"):
            self.jobs()
        job.zstat_path.unlink()
        self._add_contrast()
        self.fields["contrasts"][1]["desc"] = "CondA"
        with self.assertRaisesRegex(ValueError, "duplicate destinations"):
            self.jobs()

    def test_input_path_aliases_cannot_silently_redirect_a_fit(self):
        for override in (
            {"cope_path": "other.nii.gz"}, {"mask_path": "other.nii.gz"},
            {"varcope_pattern": "other.nii.gz"}, {"cope_dir_pattern": "other"},
            {"layout": "fsl_gfeat_nested", "source_layout": "other"},
            {"path_root": "other"},
        ):
            doc = copy.deepcopy(self.document)
            doc["roi_set"]["fixed_effects_inputs"].update(override)
            with self.subTest(override=override):
                self.invalid(doc)
        self.fields["group_mask"]["path"] = "other.nii.gz"
        self.invalid()
        self.fields["group_mask"]["strategy"] = "fixed_effects_mask_intersection"
        self.invalid()

    def test_supplied_nested_image_paths_override_defaults(self):
        config = self.fields["fixed_effects_inputs"]
        root = self.root / "derivatives"
        directory = str(self.inputs[0].cope_dir.relative_to(root)).replace("sub-001", "{subject_dir}")
        config.update(
            layout="fsl_gfeat_nested", source_layout="fsl_gfeat_nested",
            cope_path=directory + "/cope1.nii.gz", varcope_path=directory + "/varcope1.nii.gz",
            mask_path=directory + "/mask.nii.gz",
        )
        self.assertEqual(self.jobs()[0].training_inputs, self.inputs[1:])
        for key in ("cope_image", "varcope_image", "mask_image"):
            del config[key]
        job, = self.jobs()
        self.assertEqual(job.training_inputs, self.inputs[1:])

    def test_literal_filenames_still_bind_the_declared_index(self):
        self.fields["fixed_effects_inputs"].update(cope_image="cope1.nii.gz", varcope_image="varcope1.nii.gz")
        job, = self.jobs()
        self.fields["contrasts"][0]["cope_number"] = 2
        changed, = self.jobs()
        self.assertNotEqual(changed.cache_key, job.cache_key)

    def test_regular_and_nested_indices_remain_distinct(self):
        self.fields["contrasts"][0]["cope_number"] = 3
        config = self.fields["fixed_effects_inputs"]
        config["cope_image"] = "cope{cope_number}.nii"
        for item in self.inputs:
            item.cope_path.rename(item.cope_dir / "cope3.nii")
            item.varcope_path.rename(item.cope_dir / "varcope3.nii.gz")
        direct, = self.jobs()
        self.assertEqual(direct.training_inputs[0].cope_path.name, "cope3.nii")
        _write_nested_gfeat_tree(self.root, subjects=("001", "002", "003"), model="ModelA", cope_numbers=("3",))
        self.fields.update(direction="AP", fixed_effects_inputs={
            "layout": "fsl_gfeat_nested", "root_ref": "derivative_root",
        })
        nested, = self.jobs()
        self.assertTrue(nested.training_inputs[0].cope_path.as_posix().endswith("cope3.feat/stats/cope1.nii.gz"))

    def test_a_second_roi_must_agree_on_the_shared_fit(self):
        for update in (
            {"fixed_effects_inputs": {"cope_image": "cope2.nii.gz"}}, {"min_group_n": 1},
            {"subject_fixed_effects": {"cope_image": "cope2.nii.gz"}},
            {"group_mask_path": "other.nii.gz"},
            {"group_mask": {"pattern": "other.nii.gz"}}, {"backend_config": {"runmode": "different"}},
            {"subjects": ["001", "002"]}, {"held_out_subjects": ["002"]},
            {"contrasts": [{"id": "CondA", "cope_number": 2}]},
            {"loso": {"group_mask_path": "other.nii.gz"}},
            {"loso": {"contrasts": [{"id": "CondA", "cope_number": 2}]}},
        ):
            doc = copy.deepcopy(self.document)
            doc["roi_set"]["rois"][1].update(update)
            with self.subTest(update=update):
                self.invalid(doc)
        self.fields["rois"][1].update(z_threshold=2.2, sphere_radius_mm=3, seed_coordinate=[1, 2, 3])
        self.assertEqual(len(self.jobs()), 1)

    def test_secondary_settings_cannot_hide_a_conflicting_shared_fit(self):
        self.fields.update(cache={"reuse": True}, backend_config={"environment": {"TEST": "A"}})
        other = {"environment": {"TEST": "B"}}
        for override in (
            {"reuse_loso_group_maps": False}, {"loso": {"cache": {"reuse": False}}},
            {"fsl_flame1": other}, {"loso": {"backend_config": other}},
        ):
            doc = copy.deepcopy(self.document)
            doc["roi_set"]["rois"][1].update(override)
            with self.subTest(override=override):
                self.invalid(doc)

    def test_individual_and_equal_aliases_preserve_settings_over_runtime_fallback(self):
        backend = {"environment": {"TEST": "A"}}
        self.fields["runtime"] = {"existing_output": "fail"}
        self.assertEqual(self.jobs()[0].backend_config, self.fields["runtime"])
        for settings in (
            {"reuse_loso_group_maps": False, "fsl_flame1": backend},
            {"loso": {"cache": {"reuse": False}, "backend_config": backend}},
        ):
            doc = copy.deepcopy(self.document)
            fields = doc["roi_set"]
            fields.update(settings)
            for repeat in (False, True):
                if repeat:
                    fields.update(cache={"reuse": "false"}, backend_config=backend)
                with self.subTest(settings=settings, repeat=repeat):
                    job, = plan_loso_group_map_jobs(doc, context=self.context)
                    self.assertFalse(job.cache_reuse)
                    self.assertEqual(job.backend_config, backend)

    def test_coverage_templates_use_each_job_subject_and_model(self):
        for item in self.inputs:
            target = item.cope_dir.with_name(item.cope_dir.name.replace("ModelA", "ModelB"))
            target.mkdir()
            for source in (item.cope_path, item.varcope_path, item.mask_path):
                (target / source.name).write_bytes(source.read_bytes())
        self.fields.update(model=["ModelA", "ModelB"], held_out_subjects=["001", "002"])
        for scope in ("set", "roi", "loso"):
            doc = copy.deepcopy(self.document)
            fields = doc["roi_set"]
            fields["rois"] = fields["rois"][:1]
            target = {"set": fields, "roi": fields["rois"][0], "loso": fields.setdefault("loso", {})}[scope]
            target["coverage_masks"] = {
                "extra": {"root_ref": "derivative_root", "path": "{subject_dir}/{session_dir}/{model}/extra.nii"},
            }
            with self.subTest(scope=scope):
                actions = plan_roi_build(doc, context=self.context).actions
                self.assertEqual(len(actions), 4)
                for action in actions:
                    job = action.metadata["loso_group_job"]
                    subject = f"sub-{job['heldout_subject']}"
                    path = self.root / "derivatives" / subject / "ses-01" / job["model"] / "extra.nii"
                    self.assertEqual(action.input_paths["coverage_mask:extra"], path)
                    self.assertEqual(action.metadata["coverage_masks"]["extra"], str(path))

    def test_effective_loso_aliases_follow_roi_precedence(self):
        self.fields.update(seed_coordinate=[1, 1, 1], sphere_radius_mm=1, below_threshold_fallback=False)
        roi = self.fields["rois"][0]
        del roi["seed_coordinate"], roi["sphere_radius_mm"]
        roi.update(coordinate=[3, 3, 3], radius_mm=4)
        plan = plan_roi_build(self.document, context=self.context)
        params = plan.actions[0].metadata["roi_parameters"]
        self.assertEqual(params["seed_coordinate"], (3, 3, 3))
        self.assertEqual(params["sphere_radius_mm"], 4)
        self.assertTrue(params["allow_below_threshold_fallback"])

    def test_inherited_loso_settings_are_validated_before_execution(self):
        for key, value in (
            ("seed_coordinate", [0, 1, float("nan")]), ("z_threshold", "-inf"),
            ("exploratory_z_threshold", 4), ("exploratory_z_threshold", float("nan")),
            ("min_voxels_warn", 4),
        ):
            doc = copy.deepcopy(self.document)
            fields = doc["roi_set"]
            fields[key] = value
            roi = fields["rois"][0]
            roi.pop(key, None)
            roi["min_voxels_fail"] = 5
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                plan_roi_build(doc, context=self.context)

    def test_intersection_policy_must_agree_within_each_roi_only(self):
        first, second = self.fields["rois"]
        first["mask_intersection_policy"] = "none"
        second["mask_intersection_policy"] = "intersection"
        second["loso"] = {"mask_intersection_policy": "intersection"}
        plan = plan_roi_build(self.document, context=self.context)
        self.assertEqual([a.metadata["mask_intersection_policy"] for a in plan.actions], ["none", "intersection"])
        second["loso"]["mask_intersection_policy"] = "none"
        self.invalid()
        with self.assertRaisesRegex(ValueError, "mask_intersection_policy"):
            plan_roi_build(self.document, context=self.context)

    def test_revision_only_invalidates_folds_using_that_estimate(self):
        subjects = tuple(f"{i:03d}" for i in range(1, 10))
        _write_fixed_effects_tree(self.root, subjects=subjects)
        self.fields.update(subjects=subjects, held_out_subjects=subjects)
        path = self.inputs[0].cope_path
        info = path.stat()
        from research_platform.neuro import roi_loso

        with mock.patch.object(roi_loso, "_path_fingerprint", wraps=roi_loso._path_fingerprint) as reads:
            jobs = self.jobs()
            before = {job.heldout_subject: job.cache_key for job in jobs}
        path.write_bytes(b"x" * info.st_size)
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        after = {job.heldout_subject: job.cache_key for job in self.jobs()}
        self.assertEqual({s for s in before if before[s] == after[s]}, {"001"})
        paths = [call.args[0] for call in reads.call_args_list]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(len(set(paths) - {job.zstat_path for job in jobs}), 3 * len(subjects) + 1)


class RoiLosoPhase4Tests(unittest.TestCase):
    def test_loso_config_validation_and_fixed_effects_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document()
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"))

            roi_set = load_loso_roi_set_config(document)
            inputs = discover_subject_fixed_effects_inputs(document, context=context)
            jobs = plan_loso_group_map_jobs(document, context=context)

        self.assertEqual(roi_set.name, "loso_demo")
        self.assertEqual(len(inputs), 3)
        self.assertTrue(all(item.complete for item in inputs))
        self.assertEqual(len(jobs), 1)
        self.assertEqual([item.subject_id for item in jobs[0].training_inputs], ["002", "003"])
        self.assertEqual(jobs[0].heldout_input.subject_id, "001")

    def test_direct_subject_ffx_feat_layout_resolves_fixed_effects_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document()
            roi_set = document["roi_set"]  # type: ignore[index]
            roi_set["direction"] = "AP"  # type: ignore[index]
            roi_set["fixed_effects_inputs"] = {  # type: ignore[index]
                "root_ref": "derivative_root",
                "cope_dir": (
                    "{subject_dir}/{session_dir}/"
                    "{subject_dir}_{session_dir}_task-{task_id}_dir-{direction}_desc-{model}_contrast-{contrast_id}.feat"
                ),
                "cope_image": "cope1.nii.gz",
                "varcope_image": "varcope1.nii.gz",
                "mask_image": "mask.nii.gz",
            }
            for subject in ("001", "002", "003"):
                ffx_dir = (
                    root
                    / "derivatives"
                    / f"sub-{subject}"
                    / "ses-01"
                    / f"sub-{subject}_ses-01_task-memory_dir-AP_desc-ModelA_contrast-CondA.feat"
                )
                ffx_dir.mkdir(parents=True, exist_ok=True)
                (ffx_dir / "cope1.nii.gz").write_text("cope", encoding="utf-8")
                (ffx_dir / "varcope1.nii.gz").write_text("varcope", encoding="utf-8")
                (ffx_dir / "mask.nii.gz").write_text("mask", encoding="utf-8")

            inputs = discover_subject_fixed_effects_inputs(document, context=context)

        self.assertEqual(len(inputs), 3)
        self.assertTrue(all(item.complete for item in inputs))
        self.assertTrue(inputs[0].cope_path.as_posix().endswith("contrast-CondA.feat/cope1.nii.gz"))
        self.assertTrue(inputs[0].varcope_path.as_posix().endswith("contrast-CondA.feat/varcope1.nii.gz"))
        self.assertTrue(inputs[0].mask_path.as_posix().endswith("contrast-CondA.feat/mask.nii.gz"))

    def test_fsl_gfeat_nested_layout_resolves_cope_level_feat_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document(min_group_n=2)
            roi_set = document["roi_set"]  # type: ignore[index]
            roi_set["direction"] = "AP"  # type: ignore[index]
            roi_set["model"] = "AlltrialsLocalizerFFX"  # type: ignore[index]
            roi_set["fixed_effects_inputs"] = {  # type: ignore[index]
                "layout": "fsl_gfeat_nested",
                "root_ref": "derivative_root",
                "gfeat_dir": "{subject_dir}/{session_dir}/{subject_dir}_{session_dir}_task-{task_id}_dir-{direction}_desc-{model}.gfeat",
            }
            _write_nested_gfeat_tree(
                root,
                subjects=("001", "002", "003"),
                model="AlltrialsLocalizerFFX",
                cope_numbers=("1",),
            )

            inputs = discover_subject_fixed_effects_inputs(document, context=context)
            plan = plan_roi_build(document, context=context)

        self.assertEqual(len(inputs), 3)
        self.assertTrue(all(item.complete for item in inputs))
        self.assertTrue(
            inputs[0].cope_path.as_posix().endswith(
                "sub-001_ses-01_task-memory_dir-AP_desc-AlltrialsLocalizerFFX.gfeat/cope1.feat/stats/cope1.nii.gz"
            )
        )
        self.assertTrue(inputs[0].varcope_path.as_posix().endswith("cope1.feat/stats/varcope1.nii.gz"))
        self.assertTrue(inputs[0].mask_path.as_posix().endswith("cope1.feat/mask.nii.gz"))
        self.assertEqual(len(plan.actions), 1)
        training_input = plan.actions[0].metadata["loso_group_job"]["training_inputs"][0]
        self.assertIn("AlltrialsLocalizerFFX.gfeat/cope1.feat/stats/cope1.nii.gz", training_input["cope_path"])

    def test_generated_group_mask_strategy_plans_loso_training_subject_intersection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document(min_group_n=2)
            roi_set = document["roi_set"]  # type: ignore[index]
            roi_set["group_mask"] = {  # type: ignore[index]
                "strategy": "fixed_effects_mask_intersection",
                "scope": "loso_training_subjects",
                "root_ref": "artifacts_root",
                "path": (
                    "generated-masks/{heldout_subject_dir}/"
                    "group_{session_dir}_task-{task_id}_desc-{contrast_desc}_heldout-sub{heldout_subject_id}_mask.nii.gz"
                ),
            }
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"))

            jobs = plan_loso_group_map_jobs(document, context=context)
            masks = discover_loso_group_mask_inputs(document, context=context)
            generated = jobs[0].generated_group_mask

        self.assertIsNotNone(generated)
        assert generated is not None
        self.assertEqual(len(masks), 1)
        self.assertTrue(masks[0].generated)
        self.assertEqual(masks[0].missing, ())
        self.assertEqual(masks[0].source_mask_paths, generated.source_mask_paths)
        self.assertEqual(generated.strategy, "fixed_effects_mask_intersection")
        self.assertEqual(generated.scope, "loso_training_subjects")
        self.assertEqual(generated.included_subjects, ("002", "003"))
        self.assertEqual(generated.excluded_subjects, ("001",))
        self.assertTrue(generated.mask_path.as_posix().endswith("heldout-sub001_mask.nii.gz"))
        self.assertEqual(len(generated.source_mask_paths), 2)
        self.assertEqual(jobs[0].group_mask_path, generated.mask_path)
        self.assertNotIn("group mask is missing", "\n".join(jobs[0].warnings))

    def test_generated_group_mask_collision_across_distinct_jobs_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document(min_group_n=1)
            roi_set = document["roi_set"]  # type: ignore[index]
            roi_set["held_out_subjects"] = ["sub-001", "sub-002"]  # type: ignore[index]
            roi_set["group_mask"] = {  # type: ignore[index]
                "strategy": "fixed_effects_mask_intersection",
                "root_ref": "artifacts_root",
                "path": "generated-masks/shared_mask.nii.gz",
            }
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"))

            report = preflight_roi_build(document, context=context)
            with self.assertRaisesRegex(ValueError, "duplicate destinations"):
                plan_loso_group_map_jobs(document, context=context)

        self.assertFalse(report.ready_for_execution)
        self.assertTrue(any("duplicate destinations" in message for message in report.errors))

    def test_generated_group_mask_still_reports_missing_subject_fixed_effects_masks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document(min_group_n=1)
            roi_set = document["roi_set"]  # type: ignore[index]
            roi_set["group_mask"] = {  # type: ignore[index]
                "strategy": "fixed_effects_mask_intersection",
                "root_ref": "artifacts_root",
                "path": "generated-masks/{heldout_subject_dir}/{contrast_desc}_mask.nii.gz",
            }
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), missing={("002", "mask")})

            jobs = plan_loso_group_map_jobs(document, context=context)

        warnings = "\n".join(jobs[0].warnings)
        self.assertIn("sub-002 missing mask", warnings)
        self.assertEqual([item.subject_id for item in jobs[0].training_inputs], ["003"])
        self.assertEqual(jobs[0].generated_group_mask.included_subjects, ("003",))

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are required for generated mask execution tests")
    def test_generated_group_mask_execution_intersects_source_masks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document(min_group_n=1)
            roi_set = document["roi_set"]  # type: ignore[index]
            roi_set["group_mask"] = {  # type: ignore[index]
                "strategy": "fixed_effects_mask_intersection",
                "root_ref": "artifacts_root",
                "path": "generated-masks/{heldout_subject_dir}/{contrast_desc}_mask.nii.gz",
            }
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            sub002_mask = np.zeros((5, 5, 5), dtype=np.uint8)
            sub002_mask[1, 1, 1] = 1
            sub002_mask[2, 2, 2] = 1
            sub003_mask = np.zeros((5, 5, 5), dtype=np.uint8)
            sub003_mask[2, 2, 2] = 1
            nib.save(_image(sub002_mask), root / "derivatives" / "sub-002" / "ses-01" / "func" / "task-memory_model-ModelA_contrast-CondA" / "mask.nii.gz")
            nib.save(_image(sub003_mask), root / "derivatives" / "sub-003" / "ses-01" / "func" / "task-memory_model-ModelA_contrast-CondA" / "mask.nii.gz")
            job = plan_loso_group_map_jobs(document, context=context)[0]

            output_path = materialize_generated_group_mask(job.to_dict(), root_refs=context.root_refs)
            output = nib.load(str(output_path)).get_fdata().astype(np.uint8)
            sidecar = json.loads(job.generated_group_mask.sidecar_path.read_text(encoding="utf-8"))

        self.assertEqual(int(output.sum()), 1)
        self.assertEqual(int(output[2, 2, 2]), 1)
        self.assertEqual(sidecar["generation_policy"], "fixed_effects_mask_intersection")
        self.assertEqual(sidecar["included_subjects"], ["sub-002", "sub-003"])
        self.assertEqual(sidecar["voxel_count"], 1)

    def test_missing_cope_varcope_and_mask_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document(min_group_n=1)
            _write_fixed_effects_tree(
                root,
                subjects=("001", "002", "003"),
                missing={("002", "cope"), ("002", "varcope"), ("002", "mask")},
            )

            jobs = plan_loso_group_map_jobs(document, context=context)

        warnings = "\n".join(jobs[0].warnings)
        self.assertIn("sub-002 missing cope", warnings)
        self.assertIn("sub-002 missing varcope", warnings)
        self.assertIn("sub-002 missing mask", warnings)
        self.assertEqual([item.subject_id for item in jobs[0].training_inputs], ["003"])

    def test_min_group_n_failure_excludes_heldout_subject(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document(min_group_n=2)
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), missing={("002", "cope")})

            with self.assertRaisesRegex(ValueError, "fewer than min_group_n"):
                plan_loso_group_map_jobs(document, context=context)

    def test_one_sample_group_design_files_are_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            design = write_one_sample_group_mean_design(Path(tmpdir), n_subjects=3)

            mat = design.design_mat.read_text(encoding="utf-8")
            con = design.design_con.read_text(encoding="utf-8")
            grp = design.design_grp.read_text(encoding="utf-8")

        self.assertIn("/NumPoints 3", mat)
        self.assertEqual(mat.split("/Matrix\n", 1)[1].strip().splitlines(), ["1", "1", "1"])
        self.assertIn("/NumContrasts 1", con)
        self.assertIn("/NumPoints 3", grp)

    def test_fsl_command_construction_does_not_require_fsl(self) -> None:
        plan = build_flame1_command_plan(
            cope_inputs=["inputs/sub-001/cope.nii.gz", "inputs/sub-002/cope.nii.gz"],
            varcope_inputs=["inputs/sub-001/varcope.nii.gz", "inputs/sub-002/varcope.nii.gz"],
            mask_path="inputs/group/mask.nii.gz",
            work_dir="work/flame",
            output_zstat_path="outputs/zstat.nii.gz",
            environment={"FSLOUTPUTTYPE": "NIFTI_GZ"},
        )

        commands = [command[0] for command in plan.commands]
        self.assertEqual(commands, ["fslmerge", "fslmerge", "flameo"])
        self.assertIn("--runmode=flame1", plan.commands[2])
        self.assertEqual(plan.environment["FSLOUTPUTTYPE"], "NIFTI_GZ")

    def test_recursive_sidecar_provenance_normalization_rewrites_nested_paths(self) -> None:
        feat_root = Path("/home/alice/example/feat-root")
        deriv_root = Path("/home/alice/example/roi-derivatives")
        payload = {
            "command_plan": {
                "commands": [
                    [
                        "fslmerge",
                        "-t",
                        str(deriv_root / ".cache" / "loso" / "merged_cope.nii.gz"),
                        str(feat_root / "sub-001" / "cope1.nii.gz"),
                    ],
                    [
                        "flameo",
                        f"--cope={deriv_root / '.cache' / 'loso' / 'merged_cope.nii.gz'}",
                        f"--mask={feat_root / 'group' / 'mask.nii.gz'}",
                    ],
                ],
            },
            "paths": [deriv_root / "loso_groupmaps" / "modelA" / "zstat.nii.gz"],
        }

        normalized = normalize_sidecar_provenance(
            payload,
            env_roots={"ROI_FEAT_ROOT": feat_root, "ROI_DERIV_ROOT": deriv_root},
        )

        self.assertEqual(normalized["command_plan"]["commands"][0][2], "${ROI_DERIV_ROOT:-}/.cache/loso/merged_cope.nii.gz")
        self.assertEqual(normalized["command_plan"]["commands"][0][3], "${ROI_FEAT_ROOT:-}/sub-001/cope1.nii.gz")
        self.assertEqual(normalized["command_plan"]["commands"][1][1], "--cope=${ROI_DERIV_ROOT:-}/.cache/loso/merged_cope.nii.gz")
        self.assertEqual(normalized["command_plan"]["commands"][1][2], "--mask=${ROI_FEAT_ROOT:-}/group/mask.nii.gz")
        self.assertEqual(normalized["paths"][0], "${ROI_DERIV_ROOT:-}/loso_groupmaps/modelA/zstat.nii.gz")
        self.assertEqual(validate_portable_provenance_paths(normalized), [])

    def test_roi_sidecar_validation_rejects_nested_personal_command_paths(self) -> None:
        document = {
            "roi_label": "LosoMap",
            "roi_family": "loso_group_map",
            "command_plan": {
                "commands": [["flameo", "--cope=/home/alice/example/unmapped/cope1.nii.gz"]],
            },
        }

        errors = validate_roi_sidecar_document(document)

        self.assertTrue(any("command_plan.commands[0][1]" in error and "personal absolute path" in error for error in errors))

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are needed")
    def test_direct_flame1_validates_and_publishes_fresh_zstat_in_both_layouts(self) -> None:
        for wrapper, nested in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(wrapper=wrapper, nested=nested), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir).resolve(strict=True)
                output = root / ("work/flame1/zstat1.nii.gz" if nested else "out/zstat.nii.gz")
                plan = _direct_flame1_plan(root, output=output)
                plan.work_dir.mkdir()
                unrelated = plan.work_dir / "keep.txt"
                unrelated.write_bytes(b"keep")
                calls = []

                def runner(command):
                    calls.append(command)
                    self.assertFalse(output.exists())
                    _fake_flame1(command, wrapper=wrapper)
                    return subprocess.CompletedProcess(command, 0) if wrapper else None

                result = execute_flame1_command_plan(plan, runner=runner)
                self.assertEqual(result, output)
                self.assertEqual([command[0] for command in calls], ["fslmerge", "fslmerge", "flameo"])
                self.assertFalse(any(str(plan.flame_output_dir) in part for part in calls[-1]))
                self.assertEqual(nib.load(result).get_fdata()[2, 2, 2], 5.5)
                self.assertEqual(unrelated.read_bytes(), b"keep")

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are needed")
    def test_direct_flame1_does_not_publish_failed_or_invalid_products(self) -> None:
        for failure, error in (
            ("merge missing", RuntimeError),
            ("merge invalid", ValueError),
            ("merge volume count", ValueError),
            ("merge wrong data", ValueError),
            ("alternate zstat", FileNotFoundError),
            ("source changed", ValueError),
            ("exit", subprocess.CalledProcessError),
            ("invalid status", ValueError),
            ("interrupted", KeyboardInterrupt),
            ("no zstat", FileNotFoundError),
            ("invalid zstat", ValueError),
            ("wrong grid", ValueError),
            ("two zstats", ValueError),
            ("zstat link", RuntimeError),
            ("changed merge", ValueError),
        ):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir).resolve(strict=True)
                plan = _direct_flame1_plan(root)
                plan.work_dir.mkdir()
                keep = plan.work_dir / "keep.txt"
                keep.write_bytes(b"keep")
                calls = []

                def runner(command):
                    calls.append(command)
                    if command[0] == "fslmerge":
                        if failure == "merge missing":
                            return 0
                        if failure == "merge invalid":
                            Path(command[2]).write_bytes(b"not an image")
                            return 0
                        if failure == "merge wrong data":
                            nib.save(_image(np.zeros((5, 5, 5, 1))), command[2])
                            return 0
                        if failure == "merge volume count":
                            nib.save(_image(np.zeros((5, 5, 5, 2))), command[2])
                            return 0
                        return _fake_flame1(command)
                    if failure == "exit":
                        return 2
                    if failure == "invalid status":
                        return False
                    if failure == "interrupted":
                        raise KeyboardInterrupt
                    if failure == "no zstat":
                        return 0
                    _fake_flame1(command)
                    path = _fake_zstat_path(command)
                    if failure == "invalid zstat":
                        path.write_bytes(b"not an image")
                    elif failure == "wrong grid":
                        nib.save(_image(np.full((4, 5, 5), 5.5)), path)
                    elif failure == "two zstats":
                        _fake_flame1(command, wrapper=True)
                    elif failure == "zstat link":
                        path.unlink()
                        path.symlink_to(plan.mask_path)
                    elif failure == "alternate zstat":
                        path.parent.rename(str(path.parent) + "+")
                    elif failure == "source changed":
                        plan.cope_inputs[0].write_bytes(b"changed")
                    elif failure == "changed merge":
                        Path(calls[0][2]).write_bytes(b"changed")
                    return 0

                with self.assertRaises(error):
                    execute_flame1_command_plan(plan, runner=runner)
                self.assertFalse(plan.output_zstat_path.exists())
                self.assertEqual(list(plan.work_dir.iterdir()), [keep])
                self.assertEqual(keep.read_bytes(), b"keep")
                self.assertFalse(any(root.rglob(".roi-runtime-*")))
                self.assertEqual(len(calls), 1 if failure.startswith("merge") else 3)

    def test_direct_flame1_refuses_alternate_log_directory_before_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            plan = build_flame1_command_plan(
                cope_inputs=[root / "cope1.nii.gz"],
                varcope_inputs=[root / "varcope1.nii.gz"],
                mask_path=root / "mask.nii.gz",
                work_dir=root / "work",
                output_zstat_path=root / "out" / "zstat.nii.gz",
            )
            alternate = root / "alternate"
            alternate.mkdir()
            prior = alternate / "zstat1.nii.gz"
            prior.write_bytes(b"stale")
            changed = replace(plan, commands=(*plan.commands[:2], (*plan.commands[2][:-1], f"--ld={alternate}")))
            runner = mock.Mock(return_value=0)

            with self.assertRaisesRegex(ValueError, "must match the plan"):
                execute_flame1_command_plan(changed, runner=runner)

            runner.assert_not_called()
            self.assertEqual(prior.read_bytes(), b"stale")
            self.assertFalse(plan.work_dir.exists())
            self.assertFalse(plan.output_zstat_path.exists())

    def test_direct_flame1_rejects_prior_products_before_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve(strict=True)
            plan = build_flame1_command_plan(
                cope_inputs=[root / "cope1.nii.gz"],
                varcope_inputs=[root / "varcope1.nii.gz"],
                mask_path=root / "mask.nii.gz",
                work_dir=root / "work",
                output_zstat_path=root / "out" / "zstat.nii.gz",
            )
            stale = plan.flame_output_dir / "stats" / "zstat1.nii.gz"
            stale.parent.mkdir(parents=True)
            stale.write_bytes(b"prior statistic")
            runner = mock.Mock(return_value=0)

            with self.assertRaisesRegex(FileExistsError, "already exists"):
                execute_flame1_command_plan(plan, runner=runner)

            runner.assert_not_called()
            self.assertFalse(plan.output_zstat_path.exists())
            self.assertEqual(stale.read_bytes(), b"prior statistic")

    def test_direct_flame1_preserves_owned_products_and_protected_paths(self) -> None:
        for obstruction, reason in (
            ("design", "already exists"),
            ("merge", "already exists"),
            ("final", "already exists"),
            ("work link", "symbolic link"),
            ("output link", "symbolic link"),
            ("input alias", "overlaps an input"),
            ("traversal", "parent traversal"),
        ):
            with self.subTest(obstruction=obstruction), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir).resolve(strict=True)
                plan = build_flame1_command_plan(
                    cope_inputs=[root / "cope1.nii.gz"],
                    varcope_inputs=[root / "varcope1.nii.gz"],
                    mask_path=root / "mask.nii.gz",
                    work_dir=root / "work",
                    output_zstat_path={
                        "input alias": root / "cope1.nii.gz",
                        "traversal": root / "work/flame1/../../../zstat.nii.gz",
                    }.get(obstruction, root / "zstat.nii.gz"),
                )
                protected = root / "protected.txt"
                protected.write_bytes(b"keep")
                if obstruction == "work link":
                    plan.work_dir.symlink_to(root, target_is_directory=True)
                elif obstruction == "output link":
                    plan.output_zstat_path.symlink_to(protected)
                elif obstruction in ("design", "merge", "final"):
                    product = {
                        "design": plan.design_paths.design_con,
                        "merge": plan.merged_cope_path,
                        "final": plan.output_zstat_path,
                    }[obstruction]
                    product.parent.mkdir(parents=True, exist_ok=True)
                    product.write_bytes(b"prior")
                runner = mock.Mock(return_value=0)

                with self.assertRaisesRegex(
                    (OSError, RuntimeError, ValueError), reason,
                ):
                    execute_flame1_command_plan(plan, runner=runner)

                runner.assert_not_called()
                self.assertEqual(protected.read_bytes(), b"keep")
                if obstruction in ("design", "merge", "final"):
                    self.assertEqual(product.read_bytes(), b"prior")

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are needed")
    def test_direct_loso_rejects_invalid_cache_and_preserves_prior_sidecar(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document()
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            action = plan_roi_build(document, context=context).actions[0]
            roi = load_loso_roi_set_config(document).rois[0]
            job = action.metadata["loso_group_job"]
            sidecar = Path(job["sidecar_path"])
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            sidecar.write_bytes(b"existing provenance")
            runner = mock.Mock(side_effect=_fake_flame1)
            with mock.patch("research_platform.neuro.fsl.flame._subprocess_runner", return_value=runner):
                with self.assertRaises(ValueError):
                    execute_loso_build_action(action, roi, context=context)
                self.assertEqual(sidecar.read_bytes(), b"existing provenance")
                sidecar.unlink()
                cache = {}
                execute_loso_build_action(action, roi, context=context, cache_state=cache)
                zstat = Path(job["zstat_path"])
                nib.save(_image(np.full((5, 5, 5), 8.0)), zstat)
                with self.assertRaisesRegex(ValueError, "cache"):
                    execute_loso_build_action(action, roi, context=context, cache_state=cache)
                self.assertEqual(runner.call_count, 3)

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are needed")
    def test_direct_loso_preserves_existing_roi_products_even_with_valid_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document(two_rois=True)
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            first, second = plan_roi_build(document, context=context).actions
            rois = load_loso_roi_set_config(document).rois
            with mock.patch("research_platform.neuro.fsl.flame._subprocess_runner", return_value=_fake_flame1) as runner:
                execute_loso_build_action(first, rois[0], context=context)
                original = first.mask_path.read_bytes(), first.sidecar_path.read_bytes()
                with self.assertRaises(ValueError):
                    execute_loso_build_action(first, rois[0], context=context)
                self.assertEqual((first.mask_path.read_bytes(), first.sidecar_path.read_bytes()), original)
                second.sidecar_path.write_bytes(b"prior")
                with self.assertRaises(ValueError):
                    execute_loso_build_action(second, rois[1], context=context)
                self.assertEqual(second.sidecar_path.read_bytes(), b"prior")
                self.assertFalse(second.mask_path.exists())
                self.assertEqual(runner.call_count, 1)

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are needed")
    def test_memory_cache_requires_current_training_data(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document(two_rois=True)
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            first, second = plan_roi_build(document, context=context).actions
            rois = load_loso_roi_set_config(document).rois
            cache = {}
            with mock.patch("research_platform.neuro.fsl.flame._subprocess_runner", return_value=_fake_flame1):
                execute_loso_build_action(first, rois[0], context=context, cache_state=cache)
                job = first.metadata["loso_group_job"]
                nib.save(_image(np.full((5, 5, 5), 6.0)), job["training_inputs"][0]["cope_path"])
                with self.assertRaisesRegex(ValueError, "changed"):
                    execute_loso_build_action(second, rois[1], context=context, cache_state=cache)
                self.assertFalse(second.mask_path.exists())

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are needed")
    def test_generated_mask_and_provenance_must_match_the_cached_fit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document(two_rois=True)
            document["roi_set"]["runtime"] = {"existing_output": "replace"}
            document["roi_set"]["group_mask"] = {
                "strategy": "fixed_effects_mask_intersection", "root_ref": "artifacts_root",
                "path": "generated-masks/{heldout_subject_dir}/{contrast_desc}_mask.nii.gz",
            }
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            runner = mock.Mock(side_effect=_fake_flame1)
            with (
                mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_loso_fsl_tool),
                mock.patch("research_platform.neuro.fsl.flame._subprocess_runner", return_value=runner),
            ):
                first, second = run_roi_build(document, context=context).actions
                job = first.metadata["loso_group_job"]
                generated = job["generated_group_mask"]
                mask = Path(generated["mask_path"])
                sidecar = Path(generated["sidecar_path"])
                original = (mask.read_bytes(), sidecar.read_bytes())
                rois = load_loso_roi_set_config(document).rois
                for change in ("mask", "provenance"):
                    with self.subTest(change=change):
                        runner.reset_mock()
                        cache = {}
                        first.mask_path.unlink()
                        first.sidecar_path.unlink()
                        execute_loso_build_action(first, rois[0], context=context, cache_state=cache)
                        runner.assert_not_called()
                        if change == "mask":
                            altered = nib.load(mask).get_fdata()
                            altered[2, 2, 2] = 0
                            nib.save(_image(altered), mask)
                        else:
                            sidecar.write_text("{}")
                        second.mask_path.unlink()
                        second.sidecar_path.unlink()
                        for state in (cache, {}):
                            with self.assertRaises(ValueError):
                                execute_loso_build_action(second, rois[1], context=context, cache_state=state)
                        run_roi_build(document, context=context)
                        self.assertEqual(runner.call_count, 3)
                        self.assertEqual((mask.read_bytes(), sidecar.read_bytes()), original)

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are needed")
    def test_fit_support_limits_peak_search_independently_of_final_coverage(self):
        for policy, background in (("intersection", 0), ("none", 0), ("none", 9), ("none", None)):
            with self.subTest(policy=policy, background=background), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                context = _context(root)
                document = _loso_document()
                document["roi_set"]["rois"][0]["mask_intersection_policy"] = policy
                _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
                group = plan_loso_group_map_jobs(document, context=context)[0].group_mask_path
                support = np.zeros((5, 5, 5), dtype=np.uint8)
                support[0, 0, 0] = 1
                if background is not None:
                    support[1:3, 2, 2] = 1
                nib.save(_image(support), group)

                def runner(command):
                    _fake_flame1(command)
                    if command[0] != "fslmerge":
                        values = np.full((5, 5, 5), background or 0, dtype=np.float32)
                        values[1, 2, 2] = -1
                        values[2, 2, 2] = -2
                        nib.save(_image(values), _fake_zstat_path(command))

                with (
                    mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_loso_fsl_tool),
                    mock.patch("research_platform.neuro.fsl.flame._subprocess_runner", return_value=runner),
                ):
                    if background is None:
                        with self.assertRaisesRegex(ValueError, "peak search domain"):
                            run_roi_build(document, context=context)
                        continue
                    action = run_roi_build(document, context=context).actions[0]
                    info = json.loads(action.sidecar_path.read_text())
                    self.assertEqual(info["selected_peak_z"], -1)
                    self.assertEqual(info["searched_voxel_count"], 2)
                    self.assertEqual(info["selected_peak_voxel"], [1, 2, 2])
                    # The held-out mask excludes the fitted peak only at final intersection.
                    self.assertEqual(nib.load(action.mask_path).get_fdata()[1, 2, 2], int(policy == "none"))

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are needed")
    def test_flame_rejects_reversed_participant_order_before_fit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve(strict=True)
            base = _direct_flame1_plan(root)
            extra = [root / "cope2.nii.gz", root / "varcope2.nii.gz"]
            for path in extra:
                nib.save(_image(np.full((5, 5, 5), 2.0)), path)
            plan = build_flame1_command_plan(
                cope_inputs=[*base.cope_inputs, extra[0]], varcope_inputs=[*base.varcope_inputs, extra[1]],
                mask_path=base.mask_path, work_dir=base.work_dir, output_zstat_path=base.output_zstat_path,
            )

            def reverse(command):
                volumes = [nib.load(path).get_fdata() for path in reversed(command[3:])]
                nib.save(_image(np.stack(volumes, axis=3)), command[2])

            runner = mock.Mock(side_effect=reverse)
            with self.assertRaises(ValueError):
                execute_flame1_command_plan(plan, runner=runner)
            self.assertEqual(runner.call_count, 1)
            self.assertFalse(plan.output_zstat_path.exists())

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are needed")
    def test_direct_loso_rechecks_planned_sources_before_dispatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document()
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            action = plan_roi_build(document, context=context).actions[0]
            job = action.metadata["loso_group_job"]
            Path(job["training_inputs"][0]["cope_path"]).write_bytes(b"changed")
            with mock.patch("research_platform.neuro.fsl.flame._subprocess_runner", return_value=_fake_flame1) as runner:
                with self.assertRaisesRegex(ValueError, "changed"):
                    execute_loso_build_action(action, load_loso_roi_set_config(document).rois[0], context=context)
                runner.assert_not_called()

    def test_loso_cache_key_changes_when_input_fingerprint_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "cope.nii.gz"
            path.write_text("first", encoding="utf-8")
            first = build_loso_group_map_cache_key(
                input_paths=[path],
                contrast_id="CondA",
                heldout_subject="sub-001",
                design_config={"kind": "one_sample_group_mean"},
                backend_config={"runmode": "flame1"},
            )
            path.write_text("second-longer", encoding="utf-8")
            second = build_loso_group_map_cache_key(
                input_paths=[path],
                contrast_id="CondA",
                heldout_subject="sub-001",
                design_config={"kind": "one_sample_group_mean"},
                backend_config={"runmode": "flame1"},
            )

        self.assertNotEqual(first, second)

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are required for LOSO NIfTI mask tests")
    def test_loso_builder_thresholded_and_below_threshold_paths(self) -> None:
        from research_platform.neuro.roi_builders import build_loso_group_map_roi

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data = np.zeros((5, 5, 5), dtype=float)
            data[2, 2, 2] = 4.5
            thresholded = build_loso_group_map_roi(
                zstat_image=_image(data),
                roi_label="SeedA",
                desc="CondA",
                output_mask_path=root / "thresholded.nii.gz",
                sidecar_path=root / "thresholded.json",
                seed_xyz_mm=[2, 2, 2],
                search_radius_mm=2,
                sphere_radius_mm=1.01,
                z_threshold=3.1,
            )
            fallback = build_loso_group_map_roi(
                zstat_image=_image(data),
                roi_label="SeedB",
                desc="CondA",
                output_mask_path=root / "fallback.nii.gz",
                sidecar_path=root / "fallback.json",
                seed_xyz_mm=[2, 2, 2],
                search_radius_mm=2,
                sphere_radius_mm=1.01,
                z_threshold=10,
                allow_below_threshold_fallback=True,
            )

            thresholded_sidecar = json.loads((root / "thresholded.json").read_text(encoding="utf-8"))
            fallback_sidecar = json.loads((root / "fallback.json").read_text(encoding="utf-8"))

        self.assertEqual(thresholded.peak.fallback_status, "thresholded")
        self.assertEqual(thresholded_sidecar["fallback_status"], "thresholded")
        self.assertEqual(fallback.peak.fallback_status, "below_threshold_fallback")
        self.assertEqual(fallback_sidecar["thresholded_voxel_count"], 0)

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are required for LOSO NIfTI execution tests")
    def test_loso_build_refuses_group_input_in_any_runtime_destination(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            context = _context(root)
            document = _loso_document(two_rois=True)
            document["roi_set"]["runtime"] = {"existing_output": "replace"}
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            action = plan_roi_build(document, context=context).actions[1]
            mask = action.mask_path
            for path in (mask, mask.with_name(mask.name.lower())):
                path.parent.mkdir(parents=True, exist_ok=True)
                nib.save(_image(np.ones((5, 5, 5))), path)
                document["roi_set"]["group_mask"] = {
                    "root_ref": "artifacts_root", "pattern": str(path.relative_to(context.artifacts_root)),
                }
                with self.subTest(path=path):
                    report = preflight_roi_build(document, context=context, command_finder=fake_find_loso_fsl_tool)
                    self.assertTrue(any(item.check_id == "output_collision" and item.status == "error"
                                        for item in report.checks), report.errors)

    def test_loso_build_checks_project_links_at_their_declared_location(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            context = _context(root)
            document = _loso_document()
            fields = document["roi_set"]
            fields["runtime"] = {"existing_output": "replace"}
            fields["outputs"] = {"root": "results"}
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            action, = plan_roi_build(document, context=context).actions
            work = Path(action.metadata["loso_group_job"]["work_dir"])
            work.mkdir(parents=True)

            def ready():
                return preflight_roi_build(
                    document, context=context, command_finder=fake_find_loso_fsl_tool,
                ).ready_for_execution

            for directory in (work.parent, work):
                link = directory / "alias.nii.gz"
                link.symlink_to(action.input_paths["group_mask"])
                fields["group_mask"] = {"path": str(link.relative_to(context.project_root))}
                with self.subTest(directory=directory):
                    self.assertEqual(ready(), directory != work)

            # The target and cache key stay the same, but replacing work would
            # remove an intermediate link needed to reach the original mask.
            (context.project_root / "outer.nii.gz").symlink_to(link)
            (context.project_root / "outer").symlink_to(work, target_is_directory=True)
            for alias in ("outer.nii.gz", "outer/alias.nii.gz"):
                fields["group_mask"] = {"path": alias}
                with self.subTest(alias=alias):
                    self.assertFalse(ready())

            (context.project_root / "alias").symlink_to("results", target_is_directory=True)
            fields["outputs"] = {"root": "alias"}
            fields["group_mask"] = _loso_document()["roi_set"]["group_mask"]
            self.assertFalse(ready())

    def test_empty_training_mask_blocks_the_fit_even_when_final_qc_is_optional(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            document = _loso_document()
            document["roi_set"]["rois"][0]["fail_on_qc"] = False
            action, = plan_roi_build(document, context=context).actions
            nib.save(_image(np.zeros((5, 5, 5))), action.input_paths["mask:sub-002"])
            report = preflight_roi_build(document, context=context, command_finder=fake_find_loso_fsl_tool)
            self.assertFalse(report.ready_for_execution)

    def test_loso_coverage_cannot_replace_or_bypass_required_masks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            for name, policy in (("group", "intersection"), ("heldout_subject", "intersection"), ("extra", "none")):
                with self.subTest(name=name):
                    document = _loso_document()
                    roi = document["roi_set"]["rois"][0]
                    roi["mask_intersection_policy"] = policy
                    roi["coverage_masks"] = {name: document["roi_set"]["group_mask"]}
                    with self.assertRaisesRegex(ValueError, "coverage"):
                        plan_roi_build(document, context=context)

    def test_execute_loso_roi_reuses_one_group_map_across_roi_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document(two_rois=True, min_voxels_warn=7)
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            coverage = np.ones((5, 5, 5), dtype=np.uint8)
            coverage[3, 2, 2] = 0
            nib.save(_image(coverage), root / "derivatives/extra.nii")
            document["roi_set"]["rois"][1]["coverage_masks"] = {
                "extra": {"root_ref": "derivative_root", "path": "extra.nii"},
            }

            def fake_execute(plan: object) -> Path:
                data = np.zeros((5, 5, 5), dtype=float)
                data[2, 2, 2] = 5.5
                nib.save(_image(data), plan.output_zstat_path)
                return plan.output_zstat_path

            with (
                mock.patch(
                    "research_platform.neuro.roi_execution.shutil.which",
                    side_effect=fake_find_loso_fsl_tool,
                ) as find_loso_fsl_tool,
                mock.patch(
                    "research_platform.neuro.fsl.flame.execute_flame1_command_plan",
                    side_effect=fake_execute,
                ) as execute,
            ):
                result = run_roi_build(document, context=context)

            actions = result.actions
            sidecar = json.loads(actions[0].sidecar_path.read_text(encoding="utf-8"))
            group_sidecar = json.loads(Path(actions[0].metadata["loso_group_job"]["sidecar_path"]).read_text(encoding="utf-8"))
            command_plan = group_sidecar["command_plan"]
            self.assertEqual(len(actions), 2)
            self.assertEqual(
                find_loso_fsl_tool.call_args_list,
                [mock.call("fslmerge"), mock.call("flameo")],
            )
            self.assertEqual(execute.call_count, 1)
            self.assertTrue(actions[0].mask_path.exists())
            self.assertTrue(actions[0].sidecar_path.exists())
            self.assertTrue(actions[1].mask_path.exists())
            self.assertTrue(actions[1].sidecar_path.exists())
            self.assertEqual(sidecar["roi_family"], "loso_group_map")
            self.assertEqual(sidecar["fallback_status"], "thresholded")
            self.assertEqual(sidecar["voxel_count"], 6)
            self.assertEqual(json.loads(actions[1].sidecar_path.read_text())["voxel_count"], 5)
            self.assertTrue(sidecar["group_map_path"].startswith("${ROI_DERIV_ROOT:-}/loso_groupmaps/"))
            self.assertEqual(validate_roi_sidecar_document(sidecar), [])
            self.assertTrue(group_sidecar["zstat_path"].startswith("${ROI_DERIV_ROOT:-}/loso_groupmaps/"))
            self.assertTrue(group_sidecar["group_mask_path"].startswith("${ROI_FEAT_ROOT:-}/group/"))
            self.assertTrue(command_plan["commands"][0][2].startswith("${ROI_DERIV_ROOT:-}/.cache/loso_groupmaps/"))
            self.assertTrue(command_plan["commands"][0][3].startswith("${ROI_FEAT_ROOT:-}/sub-002/"))
            self.assertTrue(command_plan["commands"][1][2].startswith("${ROI_DERIV_ROOT:-}/.cache/loso_groupmaps/"))
            self.assertTrue(command_plan["commands"][1][3].startswith("${ROI_FEAT_ROOT:-}/sub-002/"))
            self.assertTrue(any(part.startswith("--cope=${ROI_DERIV_ROOT:-}/.cache/") for part in command_plan["commands"][2]))
            self.assertTrue(any(part.startswith("--vc=${ROI_DERIV_ROOT:-}/.cache/") for part in command_plan["commands"][2]))
            self.assertTrue(any(part.startswith("--mask=${ROI_FEAT_ROOT:-}/group/") for part in command_plan["commands"][2]))
            self.assertTrue(any(part.startswith("--ld=${ROI_DERIV_ROOT:-}/.cache/") for part in command_plan["commands"][2]))
            self.assertNotIn(str(root.resolve()), json.dumps(group_sidecar))
            self.assertIn("warn_min_voxels", sidecar["qc_flags"])
            self.assertIn("label-SeedA_desc-CondA_mask.nii.gz", actions[0].mask_path.name)
            self.assertIn("/rois/loso_demo/sub-001/ses-01/func/", str(actions[0].mask_path))
            self.assertFalse((root / "artifacts" / "roi-derivatives" / "roi-loso-flame1").exists())

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are needed")
    def test_managed_flame1_recomputes_altered_zstat_with_matching_cache_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document()
            document["roi_set"]["runtime"] = {"existing_output": "replace"}
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)

            runner = mock.Mock(side_effect=_fake_flame1)
            with (
                mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_loso_fsl_tool),
                mock.patch("research_platform.neuro.fsl.flame._subprocess_runner", return_value=runner),
            ):
                built = run_roi_build(document, context=context)
                job = built.actions[0].metadata["loso_group_job"]
                zstat = Path(job["zstat_path"])
                sidecar = Path(job["sidecar_path"])
                original = zstat.read_bytes()
                group_evidence = json.loads(sidecar.read_text())
                altered = np.zeros((5, 5, 5), dtype=np.float32)
                altered[2, 2, 2] = 9.0
                nib.save(_image(altered), zstat)
                prior = zstat.read_bytes()

                def omit_zstat(command):
                    if command[0] == "fslmerge":
                        _fake_flame1(command)
                    return 0

                runner.side_effect = omit_zstat
                with self.assertRaisesRegex(FileNotFoundError, "did not produce expected zstat"):
                    run_roi_build(document, context=context)
                self.assertEqual(zstat.read_bytes(), prior)
                self.assertEqual(json.loads(sidecar.read_text()), group_evidence)

                runner.side_effect = _fake_flame1
                for stale_reason in ("tampered zstat", "legacy sidecar", "other key"):
                    with self.subTest(stale_reason=stale_reason):
                        if stale_reason != "tampered zstat":
                            evidence = dict(group_evidence)
                            if stale_reason == "legacy sidecar":
                                evidence.pop("zstat_sha256")
                            else:
                                evidence["cache_key"] = "stale"
                            sidecar.write_text(json.dumps(evidence))
                        runner.reset_mock()
                        repaired = run_roi_build(document, context=context)
                        repaired_sidecar = repaired.actions[0].sidecar_path
                        self.assertEqual(runner.call_count, 3)
                        self.assertEqual(zstat.read_bytes(), original)
                        self.assertEqual(json.loads(sidecar.read_text()), group_evidence)
                        self.assertEqual(json.loads(repaired_sidecar.read_text())["group_map_cache_status"], "computed")

                runner.reset_mock()
                reused = run_roi_build(document, context=context)
                runner.assert_not_called()
                mask_evidence = json.loads(reused.actions[0].sidecar_path.read_text())
                self.assertEqual(mask_evidence["group_map_cache_status"], "reused_existing")

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are required for LOSO NIfTI execution tests")
    def test_loso_tool_failure_restores_cache_and_work_sentinels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document()
            document["roi_set"]["runtime"] = {"existing_output": "replace"}  # type: ignore[index]
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            planned = plan_roi_build(document, context=context)
            action = planned.actions[0]
            job = action.metadata["loso_group_job"]
            zstat_path = Path(str(job["zstat_path"]))
            group_sidecar = Path(str(job["sidecar_path"]))
            work_dir = Path(str(job["work_dir"]))
            zstat_path.parent.mkdir(parents=True, exist_ok=True)
            nib.save(_image(np.full((5, 5, 5), 2.0)), zstat_path)
            group_sidecar.write_text('{"cache_key": "stale", "sentinel": true}\n', encoding="utf-8")
            work_sentinel = work_dir / "sentinel.txt"
            work_sentinel.parent.mkdir(parents=True, exist_ok=True)
            work_sentinel.write_text("keep\n", encoding="utf-8")
            prior_zstat = zstat_path.read_bytes()

            def fail_after_mutation(command_plan: object) -> Path:
                self.assertNotEqual(command_plan.work_dir, work_dir)
                self.assertNotEqual(command_plan.output_zstat_path, zstat_path)
                self.assertEqual(zstat_path.read_bytes(), prior_zstat)
                self.assertEqual(work_sentinel.read_text(encoding="utf-8"), "keep\n")
                command_plan.work_dir.mkdir(parents=True, exist_ok=True)
                (command_plan.work_dir / "partial.txt").write_text("partial\n", encoding="utf-8")
                nib.save(_image(np.full((5, 5, 5), 9.0)), command_plan.output_zstat_path)
                raise RuntimeError("injected FLAME failure")

            with (
                mock.patch(
                    "research_platform.neuro.roi_execution.shutil.which",
                    side_effect=fake_find_loso_fsl_tool,
                ) as find_loso_fsl_tool,
                mock.patch(
                    "research_platform.neuro.fsl.flame.execute_flame1_command_plan",
                    side_effect=fail_after_mutation,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "injected FLAME failure"):
                    run_roi_build(document, context=context)

            self.assertEqual(
                find_loso_fsl_tool.call_args_list,
                [mock.call("fslmerge"), mock.call("flameo")],
            )
            self.assertEqual(zstat_path.read_bytes(), prior_zstat)
            self.assertEqual(
                group_sidecar.read_text(encoding="utf-8"),
                '{"cache_key": "stale", "sentinel": true}\n',
            )
            self.assertEqual(work_sentinel.read_text(encoding="utf-8"), "keep\n")
            self.assertFalse(action.mask_path.exists())
            self.assertFalse(action.sidecar_path.exists())
            self.assertFalse(any(root.rglob(".roi-runtime-*")))

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are required for LOSO NIfTI execution tests")
    def test_loso_unreadable_input_fails_before_external_tool(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document()
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            unreadable = (
                root
                / "derivatives"
                / "sub-002"
                / "ses-01"
                / "func"
                / "task-memory_model-ModelA_contrast-CondA"
                / "cope1.nii.gz"
            )
            unreadable.write_text("not an image\n", encoding="utf-8")

            with mock.patch("research_platform.neuro.fsl.flame.execute_flame1_command_plan") as execute:
                with self.assertRaisesRegex(Exception, "not ready for execution"):
                    run_roi_build(document, context=context)

            execute.assert_not_called()
            self.assertFalse(any(root.rglob(".roi-runtime-*")))

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are required for LOSO NIfTI execution tests")
    def test_generated_group_mask_failure_restores_existing_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document(min_group_n=1)
            roi_set = document["roi_set"]  # type: ignore[index]
            roi_set["runtime"] = {"existing_output": "replace"}  # type: ignore[index]
            roi_set["group_mask"] = {  # type: ignore[index]
                "strategy": "fixed_effects_mask_intersection",
                "root_ref": "artifacts_root",
                "path": "generated-masks/{heldout_subject_dir}/{contrast_desc}_mask.nii.gz",
            }
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            planned = plan_roi_build(document, context=context)
            action = planned.actions[0]
            job = action.metadata["loso_group_job"]
            generated = job["generated_group_mask"]
            mask_path = Path(str(generated["mask_path"]))
            sidecar_path = Path(str(generated["sidecar_path"]))
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            nib.save(_image(np.zeros((5, 5, 5), dtype=np.uint8)), mask_path)
            sidecar_path.write_text('{"sentinel": true}\n', encoding="utf-8")
            prior_mask = mask_path.read_bytes()

            def fail_after_generated_mask(command_plan: object) -> Path:
                self.assertNotEqual(command_plan.mask_path, mask_path)
                self.assertEqual(mask_path.read_bytes(), prior_mask)
                self.assertEqual(sidecar_path.read_text(encoding="utf-8"), '{"sentinel": true}\n')
                nib.save(_image(np.full((5, 5, 5), 8.0)), command_plan.output_zstat_path)
                raise RuntimeError("injected post-mask failure")

            with (
                mock.patch(
                    "research_platform.neuro.roi_execution.shutil.which",
                    side_effect=fake_find_loso_fsl_tool,
                ) as find_loso_fsl_tool,
                mock.patch(
                    "research_platform.neuro.fsl.flame.execute_flame1_command_plan",
                    side_effect=fail_after_generated_mask,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "injected post-mask failure"):
                    run_roi_build(document, context=context)

            self.assertEqual(
                find_loso_fsl_tool.call_args_list,
                [mock.call("fslmerge"), mock.call("flameo")],
            )
            self.assertEqual(mask_path.read_bytes(), prior_mask)
            self.assertEqual(sidecar_path.read_text(encoding="utf-8"), '{"sentinel": true}\n')
            self.assertFalse(Path(str(job["zstat_path"])).exists())
            self.assertFalse(action.mask_path.exists())
            self.assertFalse(action.sidecar_path.exists())
            self.assertFalse(any(root.rglob(".roi-runtime-*")))

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are required for LOSO NIfTI execution tests")
    def test_generated_group_mask_success_promotes_only_portable_final_references(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document(min_group_n=1)
            roi_set = document["roi_set"]  # type: ignore[index]
            roi_set["group_mask"] = {  # type: ignore[index]
                "strategy": "fixed_effects_mask_intersection",
                "root_ref": "artifacts_root",
                "path": "generated-masks/{heldout_subject_dir}/{contrast_desc}_mask.nii.gz",
            }
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            planned = plan_roi_build(document, context=context)
            job = planned.actions[0].metadata["loso_group_job"]
            generated = job["generated_group_mask"]
            generated_mask = Path(str(generated["mask_path"]))
            generated_sidecar = Path(str(generated["sidecar_path"]))

            def fake_execute(command_plan: object) -> Path:
                self.assertNotEqual(command_plan.mask_path, generated_mask)
                data = np.zeros((5, 5, 5), dtype=float)
                data[2, 2, 2] = 5.5
                nib.save(_image(data), command_plan.output_zstat_path)
                return command_plan.output_zstat_path

            with (
                mock.patch(
                    "research_platform.neuro.roi_execution.shutil.which",
                    side_effect=fake_find_loso_fsl_tool,
                ) as find_loso_fsl_tool,
                mock.patch(
                    "research_platform.neuro.fsl.flame.execute_flame1_command_plan",
                    side_effect=fake_execute,
                ),
            ):
                result = run_roi_build(document, context=context)

            self.assertEqual(
                find_loso_fsl_tool.call_args_list,
                [mock.call("fslmerge"), mock.call("flameo")],
            )
            generated_payload = json.loads(generated_sidecar.read_text(encoding="utf-8"))
            group_payload = json.loads(Path(str(job["sidecar_path"])).read_text(encoding="utf-8"))

            self.assertTrue(generated_mask.is_file())
            self.assertTrue(result.actions[0].mask_path.is_file())
            self.assertEqual(validate_portable_provenance_paths(generated_payload), [])
            self.assertEqual(validate_portable_provenance_paths(group_payload), [])
            self.assertNotIn(".roi-runtime-", json.dumps(generated_payload))
            self.assertNotIn(".roi-runtime-", json.dumps(group_payload))
            self.assertNotIn(str(root.resolve()), json.dumps(generated_payload))
            self.assertNotIn(str(root.resolve()), json.dumps(group_payload))
            self.assertFalse(any(root.rglob(".roi-runtime-*")))

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are required for LOSO NIfTI execution tests")
    def test_managed_fit_records_the_ordered_command_plan_at_final_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            context = _context(root)
            document = _loso_document(two_rois=True)
            fields = document["roi_set"]
            ordered_subjects = ["sub-003", "sub-002"]
            environment = {"FSLOUTPUTTYPE": "NIFTI_GZ", "OMP_NUM_THREADS": "2"}
            fields["subjects"] = [*ordered_subjects, "sub-001"]
            fields["backend_config"] = {"environment": environment}
            fields["group_mask"] = {
                "strategy": "fixed_effects_mask_intersection", "root_ref": "artifacts_root",
                "path": "generated-masks/{heldout_subject_dir}/{contrast_desc}_mask.nii.gz",
            }
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            planned = plan_roi_build(document, context=context)
            job = planned.actions[0].metadata["loso_group_job"]
            directories = [
                root / "derivatives" / subject / "ses-01/func/task-memory_model-ModelA_contrast-CondA"
                for subject in ordered_subjects
            ]
            expected = build_flame1_command_plan(
                cope_inputs=[directory / "cope1.nii.gz" for directory in directories],
                varcope_inputs=[directory / "varcope1.nii.gz" for directory in directories],
                mask_path=job["group_mask_path"], work_dir=job["work_dir"],
                output_zstat_path=job["zstat_path"], environment=environment,
            )
            runner = mock.Mock(side_effect=_fake_flame1)
            with (
                mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_loso_fsl_tool),
                mock.patch("research_platform.neuro.fsl.flame._subprocess_runner", return_value=runner) as make_runner,
                mock.patch(
                    "research_platform.neuro.fsl.flame.execute_flame1_command_plan",
                    wraps=execute_flame1_command_plan,
                ) as execute,
            ):
                result = run_roi_build(document, context=context)

            self.assertEqual(len(result.actions), 2)
            self.assertEqual(execute.call_count, 1)
            make_runner.assert_called_once_with(environment)
            self.assertEqual(runner.call_count, 3)
            staged = execute.call_args.args[0]
            self.assertEqual(staged.cope_inputs, expected.cope_inputs)
            self.assertEqual(staged.varcope_inputs, expected.varcope_inputs)
            self.assertEqual(staged.environment, environment)
            for source, final in (
                (staged.mask_path, expected.mask_path),
                (staged.work_dir, expected.work_dir),
                (staged.output_zstat_path, expected.output_zstat_path),
            ):
                self.assertNotEqual(source, final)
                self.assertTrue(any(part.startswith(".roi-runtime-") for part in source.parts))
                self.assertTrue(final.exists())
            commands = [call.args[0] for call in runner.call_args_list]
            self.assertEqual(commands[0][3:], tuple(map(str, expected.cope_inputs)))
            self.assertEqual(commands[1][3:], tuple(map(str, expected.varcope_inputs)))
            self.assertIn(f"--mask={staged.mask_path}", commands[2])
            sidecar = json.loads(Path(job["sidecar_path"]).read_text(encoding="utf-8"))
            recorded = normalize_sidecar_provenance(
                expected.to_dict(), env_roots={"ROI_FEAT_ROOT": job["input_root"], "ROI_DERIV_ROOT": job["output_root"]},
                root_refs=context.root_refs,
            )
            self.assertEqual(sidecar["training_subjects"], ordered_subjects)
            self.assertEqual(sidecar["command_plan"], recorded)
            self.assertEqual(validate_portable_provenance_paths(sidecar), [])
            self.assertNotIn(".roi-runtime-", json.dumps(sidecar))

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are required for LOSO NIfTI execution tests")
    def test_publication_failure_leaves_complete_committed_runtime_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document()
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            planned = plan_roi_build(document, context=context)
            job = planned.actions[0].metadata["loso_group_job"]

            def fake_execute(command_plan: object) -> Path:
                data = np.zeros((5, 5, 5), dtype=float)
                data[2, 2, 2] = 5.5
                nib.save(_image(data), command_plan.output_zstat_path)
                return command_plan.output_zstat_path

            with (
                mock.patch(
                    "research_platform.neuro.roi_execution.shutil.which",
                    side_effect=fake_find_loso_fsl_tool,
                ) as find_loso_fsl_tool,
                mock.patch(
                    "research_platform.neuro.fsl.flame.execute_flame1_command_plan",
                    side_effect=fake_execute,
                ),
                mock.patch(
                    "research_platform.neuro.roi_execution._publish_loso_roi_build_if_enabled",
                    side_effect=RuntimeError("injected publication failure"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "injected publication failure"):
                    run_roi_build(document, context=context)

            self.assertEqual(
                find_loso_fsl_tool.call_args_list,
                [mock.call("fslmerge"), mock.call("flameo")],
            )
            self.assertTrue(planned.actions[0].mask_path.is_file())
            self.assertTrue(planned.actions[0].sidecar_path.is_file())
            self.assertTrue(Path(str(job["zstat_path"])).is_file())
            self.assertTrue(Path(str(job["sidecar_path"])).is_file())
            self.assertFalse(any(root.rglob(".roi-runtime-*")))

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are required for LOSO NIfTI publication tests")
    def test_loso_build_cleanup_keeps_inputs_and_unrelated_entries(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document()
            fields = document["roi_set"]
            fields.update(
                direction="AP", resolution="2",
                publication={"enabled": True, "root": {"root_ref": "artifacts_root", "path": "public"}},
                runtime={"cleanup": {"after_roi_build": "roi_runtime"}},
            )
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)
            relative = Path("roi-derivatives/rois/loso_demo/static.nii.gz")
            mask = context.artifacts_root / relative
            mask.parent.mkdir(parents=True)
            nib.save(_image(np.ones((5, 5, 5))), mask)
            fields["group_mask"] = {"root_ref": "artifacts_root", "path": str(relative)}
            old_map = context.artifacts_root / "roi-derivatives/loso_groupmaps/loso_demo/other"
            old_map.parent.mkdir(parents=True)
            old_map.write_text("preserve")

            def fake_execute(plan):
                plan.work_dir.mkdir(parents=True, exist_ok=True)
                data = np.zeros((5, 5, 5))
                data[2, 2, 2] = 5.5
                nib.save(_image(data), plan.output_zstat_path)
                return plan.output_zstat_path

            with (
                mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_loso_fsl_tool),
                mock.patch("research_platform.neuro.fsl.flame.execute_flame1_command_plan", side_effect=fake_execute),
                mock.patch("research_platform.neuro.roi_cleanup.shutil") as cleanup,
            ):
                result = run_roi_build(document, context=context)
            cleanup.rmtree.assert_called_once_with(context.artifacts_root / "roi-derivatives/.cache/loso_groupmaps/loso_demo")
            targets = result.cleanup[0]["targets"]
            self.assertEqual([target.get("reason") for target in targets], [None, "unverified_contents", "protected_input"])

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are required for LOSO NIfTI publication tests")
    def test_loso_build_refuses_changed_published_images_before_cleanup(self):
        from research_platform.neuro import roi_publication

        publish = roi_publication.publish_loso_roi_build_result

        def fake_execute(plan):
            data = np.zeros((5, 5, 5))
            data[2, 2, 2] = 5.5
            nib.save(_image(data), plan.output_zstat_path)
            return plan.output_zstat_path

        for kind in ("mask", "statmap"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                context = _context(root)
                document = _loso_document()
                document["roi_set"].update(
                    direction="AP", resolution="2",
                    publication={"enabled": True, "root": {"root_ref": "artifacts_root", "path": "public"}},
                    runtime={"cleanup": {"after_roi_build": "roi_runtime"}},
                )
                _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)

                def substitute(*args, **kwargs):
                    result = publish(*args, **kwargs)
                    path = next(path for path in result.paths if path.name.endswith(f"_{kind}.nii.gz"))
                    data = path.read_bytes()
                    path.write_bytes(data[:1] if kind == "mask" else bytes([data[0] ^ 1]) + data[1:])
                    return result

                with (
                    mock.patch("research_platform.neuro.roi_execution.shutil.which", side_effect=fake_find_loso_fsl_tool),
                    mock.patch("research_platform.neuro.fsl.flame.execute_flame1_command_plan", side_effect=fake_execute),
                    mock.patch.object(roi_publication, "publish_loso_roi_build_result", side_effect=substitute),
                    mock.patch("research_platform.neuro.roi_cleanup.shutil") as cleanup,
                ):
                    with self.assertRaises(roi_publication.RoiPublicationError):
                        run_roi_build(document, context=context)
                    cleanup.rmtree.assert_not_called()

    @unittest.skipIf(nib is None or np is None, "numpy and nibabel are required for LOSO NIfTI publication tests")
    def test_loso_build_publishes_bidslike_maps_masks_and_sidecars_when_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document()
            roi_set = document["roi_set"]  # type: ignore[index]
            roi_set["direction"] = "AP"  # type: ignore[index]
            roi_set["resolution"] = "2"  # type: ignore[index]
            roi_set["publication"] = {  # type: ignore[index]
                "enabled": True,
                "layout": "loso_flame1_bidslike",
                "root": {"root_ref": "artifacts_root", "path": "roi-derivatives/roi-loso-flame1"},
                "map_desc": "{model}LOSOFlame1",
                "mask_desc": "{model}LOSOFlame1Sphere{sphere_radius_mm}mm",
                "existing_output": "replace",
            }
            roi_set["runtime"] = {"existing_output": "replace"}  # type: ignore[index]
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"), nifti_masks=True)

            def fake_execute(plan: object) -> Path:
                data = np.zeros((5, 5, 5), dtype=float)
                data[2, 2, 2] = 5.5
                nib.save(_image(data), plan.output_zstat_path)
                return plan.output_zstat_path

            with (
                mock.patch(
                    "research_platform.neuro.roi_execution.shutil.which",
                    side_effect=fake_find_loso_fsl_tool,
                ) as find_loso_fsl_tool,
                mock.patch(
                    "research_platform.neuro.fsl.flame.execute_flame1_command_plan",
                    side_effect=fake_execute,
                ) as execute,
            ):
                run_roi_build(document, context=context)
                run_roi_build(document, context=context)

            published_root = root / "artifacts" / "roi-derivatives" / "roi-loso-flame1"
            map_path = (
                published_root
                / "maps"
                / "group"
                / "ses-01"
                / "func"
                / "ses-01_task-memory_dir-AP_space-MNI152NLin2009cAsym_res-2_contrast-CondA_stat-z_heldout-sub001_desc-ModelALOSOFlame1_statmap.nii.gz"
            )
            mask_path = (
                published_root
                / "masks"
                / "sub-001"
                / "ses-01"
                / "func"
                / "sub-001_ses-01_task-memory_dir-AP_space-MNI152NLin2009cAsym_res-2_label-SeedA_contrast-CondA_desc-ModelALOSOFlame1Sphere101mm_mask.nii.gz"
            )
            dataset = json.loads((published_root / "dataset_description.json").read_text(encoding="utf-8"))
            map_exists = map_path.exists()
            mask_exists = mask_path.exists()
            map_sidecar = json.loads(map_path.with_name(map_path.name[:-7] + ".json").read_text(encoding="utf-8"))
            mask_sidecar = json.loads(mask_path.with_name(mask_path.name[:-7] + ".json").read_text(encoding="utf-8"))

        self.assertTrue(map_exists)
        self.assertTrue(mask_exists)
        self.assertEqual(
            find_loso_fsl_tool.call_args_list,
            [
                mock.call("fslmerge"),
                mock.call("flameo"),
                mock.call("fslmerge"),
                mock.call("flameo"),
            ],
        )
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(dataset["DatasetType"], "derivative")
        self.assertEqual(dataset["ContrastAliases"], {"CondA": "CondA"})
        self.assertEqual(map_sidecar["Estimator"], "FLAME1")
        self.assertEqual(map_sidecar["HeldOutSubject"], "sub-001")
        self.assertEqual(map_sidecar["ContrastAlias"], "CondA")
        self.assertEqual(mask_sidecar["AnalysisLevel"], "participant")
        self.assertEqual(mask_sidecar["DefiningMap"], map_path.relative_to(published_root).as_posix())
        self.assertEqual(mask_sidecar["PeakZStatistic"], 5.5)

    def test_loso_roi_sidecar_provenance_uses_safe_root_reference_without_nibabel(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output_root = Path("/home/alice/example/artifacts/roi-derivatives")
            zstat_path = output_root / "loso_groupmaps" / "loso_demo" / "group" / "func" / "task-memory_desc-CondA_heldout-sub001_zstat.nii.gz"
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"))
            action = plan_roi_build(_loso_document(), context=_context(root)).actions[0]
            job = action.metadata["loso_group_job"]
            recorded = dict(job, output_root=str(output_root), zstat_path=str(zstat_path))
            Path(job["zstat_path"]).parent.mkdir(parents=True, exist_ok=True)
            Path(job["zstat_path"]).write_bytes(b"synthetic")
            Path(job["sidecar_path"]).write_text("{}")
            from research_platform.neuro.roi_loso import _group_revision
            action.metadata["roi_parameters"]["allow_below_threshold_fallback"] = "false"
            context = RoiExecutionContext(
                workspace_root=root,
                project_root=root / "project" / "project-default",
                artifacts_root=root / "artifacts",
                project_name="project-default",
                root_refs={"derivative_root": output_root},
            )

            fake_nifti = types.ModuleType("research_platform.neuro.nifti")
            fake_nifti.load_nifti_image = lambda _path: object()
            fake_nifti.validate_compatible_geometry = lambda *_args, **_kwargs: None

            fake_builders = types.ModuleType("research_platform.neuro.roi_builders")

            def fake_build_loso_group_map_roi(**kwargs: object) -> object:
                self.assertIs(kwargs["allow_below_threshold_fallback"], False)
                payload = {
                    "roi_label": kwargs["roi_label"],
                    "roi_family": "loso_group_map",
                    "backend": "fsl_flame1",
                    "seed_coordinate": list(kwargs["seed_xyz_mm"]),
                    "search_radius_mm": kwargs["search_radius_mm"],
                    "sphere_radius_mm": kwargs["sphere_radius_mm"],
                    "z_threshold": kwargs["z_threshold"],
                    "fallback_status": "thresholded",
                    "selected_peak_coordinate": [2.0, 2.0, 2.0],
                    "loso_peak_coordinate": [2.0, 2.0, 2.0],
                    "selected_peak_stat": 5.5,
                    "selected_peak_z": 5.5,
                    "mask_intersection_policy": "none",
                    "voxel_count": 1,
                    "warnings": [],
                    "qc_flags": ["pass"],
                    **dict(kwargs["provenance"]),
                }
                errors = validate_roi_sidecar_document(payload)
                if errors:
                    raise AssertionError(errors)
                mask_path = Path(kwargs["output_mask_path"])
                sidecar_path = Path(kwargs["sidecar_path"])
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                sidecar_path.parent.mkdir(parents=True, exist_ok=True)
                mask_path.write_text("mask", encoding="utf-8")
                sidecar_path.write_text(json.dumps(payload), encoding="utf-8")
                return types.SimpleNamespace(
                    mask_path=mask_path,
                    sidecar_path=sidecar_path,
                    voxel_count=1,
                    qc=types.SimpleNamespace(qc_flags=("pass",), warnings=()),
                    provenance=payload,
                    peak=None,
                )

            fake_builders.build_loso_group_map_roi = fake_build_loso_group_map_roi
            with mock.patch.dict(
                sys.modules,
                {
                    "research_platform.neuro.nifti": fake_nifti,
                    "research_platform.neuro.roi_builders": fake_builders,
                },
            ):
                result = execute_loso_build_action(
                    action,
                    RoiDefinition(label="SeedA", family="loso_group_map", backend="fsl_flame1"),
                    context=context,
                    cache_state={job["cache_key"]: {"revision": _group_revision(job)}},
                    provenance_job=recorded,
                )

            sidecar = json.loads(Path(result.sidecar_path).read_text(encoding="utf-8"))

        self.assertEqual(sidecar["group_map_path"], "${ROI_DERIV_ROOT:-}/loso_groupmaps/loso_demo/group/func/task-memory_desc-CondA_heldout-sub001_zstat.nii.gz")
        self.assertNotIn("/home/alice/example", json.dumps(sidecar))
        self.assertEqual(validate_roi_sidecar_document(sidecar), [])

    def test_plan_only_loso_build_reports_group_map_paths_without_writing_masks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            context = _context(root)
            document = _loso_document(two_rois=True)
            _write_fixed_effects_tree(root, subjects=("001", "002", "003"))

            plan = plan_roi_build(document, context=context)

        self.assertFalse(plan.executed)
        self.assertEqual(len(plan.actions), 2)
        self.assertEqual(
            plan.actions[0].metadata["loso_group_job"]["cache_key"],
            plan.actions[1].metadata["loso_group_job"]["cache_key"],
        )
        self.assertIn("loso_groupmaps/loso_demo/group/ses-01/func", plan.actions[0].metadata["loso_group_job"]["zstat_path"])
        self.assertFalse(plan.actions[0].mask_path.exists())


def _context(root: Path) -> RoiExecutionContext:
    project_root = root / "project" / "project-default"
    project_root.mkdir(parents=True, exist_ok=True)
    return RoiExecutionContext(
        workspace_root=root,
        project_root=project_root,
        artifacts_root=root / "artifacts",
        project_name="project-default",
        root_refs={
            "derivative_root": root / "derivatives",
            "artifacts_root": root / "artifacts",
        },
    )


def _loso_document(
    *,
    min_group_n: int = 2,
    two_rois: bool = False,
    min_voxels_warn: int | None = None,
) -> dict[str, object]:
    rois: list[dict[str, object]] = [
        {
            "label": "SeedA",
            "family": "loso_group_map",
            "backend": "fsl_flame1",
            "desc": "CondA",
            "contrast": "CondA",
            "seed_coordinate": [2, 2, 2],
            "search_radius_mm": 2,
            "sphere_radius_mm": 1.01,
            "z_threshold": 3.1,
            "allow_below_threshold_fallback": True,
        }
    ]
    if min_voxels_warn is not None:
        rois[0]["min_voxels_warn"] = min_voxels_warn
    if two_rois:
        rois.append({**rois[0], "label": "SeedB", "seed_coordinate": [2, 2, 2]})
    return {
        "roi_set": {
            "name": "loso_demo",
            "backend": "fsl_flame1",
            "subjects": ["sub-001", "sub-002", "sub-003"],
            "held_out_subjects": ["sub-001"],
            "session": "ses-01",
            "task": "memory",
            "model": "ModelA",
            "space": "MNI152NLin2009cAsym",
            "min_group_n": min_group_n,
            "outputs": {"root_ref": "artifacts_root", "path": "roi-derivatives"},
            "fixed_effects_inputs": {
                "root_ref": "derivative_root",
                "cope_dir": "{subject_dir}/{session_dir}/func/task-{task_id}_model-{model}_contrast-{contrast_id}",
                "cope_image": "cope{cope_number}.nii.gz",
                "varcope_image": "varcope{cope_number}.nii.gz",
                "mask_image": "mask.nii.gz",
            },
            "group_mask": {
                "root_ref": "derivative_root",
                "pattern": "group/{session_dir}/func/group_{session_dir}_task-{task_id}_space-{space}_mask.nii.gz",
            },
            "contrasts": [{"id": "CondA", "cope_number": 1, "desc": "CondA"}],
            "rois": rois,
        }
    }


def _write_fixed_effects_tree(
    root: Path,
    *,
    subjects: tuple[str, ...],
    missing: set[tuple[str, str]] | None = None,
    nifti_masks: bool = False,
) -> None:
    missing = missing or set()
    derivative = root / "derivatives"
    group_mask = derivative / "group" / "ses-01" / "func" / "group_ses-01_task-memory_space-MNI152NLin2009cAsym_mask.nii.gz"
    group_mask.parent.mkdir(parents=True, exist_ok=True)
    if nifti_masks and nib is not None:
        nib.save(_image(np.ones((5, 5, 5), dtype=np.uint8)), group_mask)
    else:
        group_mask.write_text("group mask", encoding="utf-8")
    for subject in subjects:
        cope_dir = derivative / f"sub-{subject}" / "ses-01" / "func" / "task-memory_model-ModelA_contrast-CondA"
        cope_dir.mkdir(parents=True, exist_ok=True)
        for kind, filename in (
            ("cope", "cope1.nii.gz"),
            ("varcope", "varcope1.nii.gz"),
            ("mask", "mask.nii.gz"),
        ):
            if (subject, kind) in missing:
                continue
            path = cope_dir / filename
            if nifti_masks and nib is not None:
                data = np.ones((5, 5, 5), dtype=np.uint8 if kind == "mask" else float)
                if kind == "mask" and subject == "001":
                    data[1, 2, 2] = 0
                nib.save(_image(data), path)
            else:
                path.write_text(kind, encoding="utf-8")


def _write_nested_gfeat_tree(
    root: Path,
    *,
    subjects: tuple[str, ...],
    model: str,
    cope_numbers: tuple[str, ...],
) -> None:
    derivative = root / "derivatives"
    group_mask = derivative / "group" / "ses-01" / "func" / "group_ses-01_task-memory_space-MNI152NLin2009cAsym_mask.nii.gz"
    group_mask.parent.mkdir(parents=True, exist_ok=True)
    group_mask.write_text("group mask", encoding="utf-8")
    for subject in subjects:
        gfeat_dir = (
            derivative
            / f"sub-{subject}"
            / "ses-01"
            / f"sub-{subject}_ses-01_task-memory_dir-AP_desc-{model}.gfeat"
        )
        for cope_number in cope_numbers:
            cope_dir = gfeat_dir / f"cope{cope_number}.feat"
            (cope_dir / "stats").mkdir(parents=True, exist_ok=True)
            (cope_dir / "stats" / "cope1.nii.gz").write_text("cope", encoding="utf-8")
            (cope_dir / "stats" / "varcope1.nii.gz").write_text("varcope", encoding="utf-8")
            (cope_dir / "mask.nii.gz").write_text("mask", encoding="utf-8")


def _direct_flame1_plan(root, *, output=None):
    plan = build_flame1_command_plan(
        cope_inputs=[root / "cope1.nii.gz"],
        varcope_inputs=[root / "varcope1.nii.gz"],
        mask_path=root / "mask.nii.gz",
        work_dir=root / "work",
        output_zstat_path=output if output is not None else root / "out/zstat.nii.gz",
    )
    for path in (*plan.cope_inputs, *plan.varcope_inputs, plan.mask_path):
        nib.save(_image(np.ones((5, 5, 5), dtype=np.float32)), path)
    return plan


def _fake_zstat_path(command, *, wrapper=False):
    output_dir = Path(next(argument.split("=", 1)[1] for argument in command if argument.startswith("--ld=")))
    return output_dir / ("stats/zstat1.nii.gz" if wrapper else "zstat1.nii.gz")


def _fake_flame1(command, *, wrapper=False):
    if command[0] == "fslmerge":
        nib.save(_image(np.ones((5, 5, 5, len(command[3:])), dtype=np.float32)), command[2])
    else:
        zstat = _fake_zstat_path(command, wrapper=wrapper)
        zstat.parent.mkdir(parents=True)
        data = np.zeros((5, 5, 5), dtype=np.float32)
        data[2, 2, 2] = 5.5
        nib.save(_image(data), zstat)


def _image(data: np.ndarray) -> object:
    image = nib.Nifti1Image(np.asarray(data), np.eye(4))
    image.header.set_xyzt_units("mm")
    return image


if __name__ == "__main__":
    unittest.main()
