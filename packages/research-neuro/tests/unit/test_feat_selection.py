from __future__ import annotations

import glob
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))
sys.path.insert(0, str(PACKAGE_ROOT.parent / "research-core" / "src"))

from research_platform.neuro.fsl.feat.selection import (
    discover_batch_rows,
    expected_remote_input_files,
    portable_analysis_inputs,
    resolve_first_level_inputs,
)


class FeatSelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.base = "sub-S01_ses-A_task-memory_run-01"
        self.row = dict(subject_id="sub-S01", session_id="ses-A", task_id="task-memory", run_id="run-01")
        self.bold = self.root / f"{self.base}_desc-preproc_bold.nii.gz"
        self.bold.touch()
        self.inputs = {"bold": {"patterns": ["{derivative_root}/**/*_bold.nii*"]}}
        self.context = {"workspace_root": self.root, "analysis_inputs": self.inputs}

    def discover(self, row):
        return discover_batch_rows(str(self.root), selectors=row, context=self.context)

    def resolve(self, *rows):
        return resolve_first_level_inputs(
            derivative_root=self.root, workspace_root=self.root, batch_rows=list(rows), context=self.context
        )[0]

    def remote(self, row):
        return expected_remote_input_files(
            str(self.root), remote_derivative_root="/remote", row=row, context=self.context
        )

    def test_runtime_uses_only_the_resolved_auxiliary_root(self):
        for name in ("evs", "confounds"):
            folder = self.root / name
            folder.mkdir()
            item = folder / "input.txt"
            item.write_text("1 1 1\n")
            shadow = self.root / item.name
            shadow.write_text("2 2 2\n")
            self.context["analysis_model"] = {"ev_order": ["go"] if name == "evs" else []}
            self.context["input_roots"] = {name: {"path": name}}
            for pattern in ("{input_root}/input.txt", str(item)):
                for looks in ({}, {"root_ref": name}):
                    self.inputs[name] = {"patterns": [pattern], **looks}
                    unit = self.resolve(self.row)[0]
                    actual = unit["ev_paths_by_name"]["go"] if name == "evs" else unit["confounds_path"]
                    self.assertEqual(actual, item)
            for overrides in (
                {"root": str(self.root)}, {"patterns": ["{derivative_root}/input.txt"]},
                {"patterns": [str(shadow)]}, {"patterns": ["{input_root}/../input.txt"]},
                {"required": "false"},
            ):
                self.inputs[name] = {"patterns": ["{input_root}/input.txt"], "root_ref": name, **overrides}
                with self.subTest(name=name, overrides=overrides), self.assertRaisesRegex(ValueError, "root|required"):
                    self.resolve(self.row)
            del self.inputs[name]
        self.context["stage_config"] = {"validation": {"require_confounds": "false"}}
        with self.assertRaisesRegex(ValueError, "require_confounds"):
            self.resolve(self.row)

    def test_derivative_backed_auxiliary_files_must_stay_under_derivative_root(self):
        outside = self.root / "other" / f"{self.base}_motion.txt"
        outside.parent.mkdir()
        outside.touch()
        inside = self.root / "derivative"
        inside.mkdir()
        self.bold.rename(inside / self.bold.name)
        self.root = inside
        motion = inside / outside.name
        motion.symlink_to(outside)
        (inside / "redirect").symlink_to(outside.parent)
        eligible = inside / "actual.txt"
        eligible.touch()
        (inside / "alias.txt").symlink_to(eligible)
        for key in ("evs", "confounds"):
            self.context["analysis_model"] = {"ev_order": ["go"] if key == "evs" else []}
            for pattern in (
                "{derivative_root}/../other/{bids_base}_motion.txt", str(outside), str(motion),
                "{derivative_root}/{bids_base}_motion.txt", "{derivative_root}/redirect/{bids_base}_motion.txt",
            ):
                self.inputs[key] = {"patterns": [pattern]}
                with self.subTest(key=key, pattern=pattern), self.assertRaisesRegex(ValueError, "root"):
                    self.resolve(self.row)
            for pattern in ("{derivative_root}/alias.txt", str(eligible)):
                self.inputs[key] = {"patterns": [pattern]}
                unit = self.resolve(self.row)[0]
                actual = unit["ev_paths_by_name"]["go"] if key == "evs" else unit["confounds_path"]
                self.assertEqual(actual, eligible)
            del self.inputs[key]

    def test_remote_patterns_require_the_exact_leading_root_and_preserve_the_tail(self):
        context = {**self.context, "input_derivative_root": self.root}
        for name in ("events", "events [A]"):
            folder = self.root / name
            folder.mkdir()
            (folder / "motion.txt").touch()
            for prefix in ("./", ".//", "././"):
                pattern = prefix + "{input_root}/motion.txt"
                self.inputs["confounds"] = {"root": str(folder), "patterns": [pattern]}
                self.assertIsNone(self.resolve(self.row)[0]["confounds_path"])
                with self.subTest(name=name, pattern=pattern, route="slurm"), self.assertRaisesRegex(ValueError, "pattern"):
                    portable_analysis_inputs(context=context)
                with self.subTest(name=name, pattern=pattern, route="verify"), self.assertRaisesRegex(ValueError, "pattern"):
                    self.remote(self.row)
            tail = "//./mo[tx]*.txt"
            for prefix in (["{input_root}", str(folder)] if name == "events" else ["{input_root}"]):
                self.inputs["confounds"]["patterns"] = [prefix + tail]
                with self.subTest(prefix=prefix):
                    rendered = portable_analysis_inputs(context=context)
                    self.assertEqual(rendered["confounds"]["patterns"], ["{input_root}" + tail])
                    self.assertEqual(self.remote(self.row)[-1], f"/remote/{name}/motion.txt")

        for pattern in ("{input_root}suffix/file", "{input_root}/{derivative_root}/file", str(self.root) + "-other/file"):
            self.inputs["confounds"]["patterns"] = [pattern]
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, "pattern"):
                portable_analysis_inputs(context=context)

    def test_remote_optional_confound_cannot_turn_a_directory_pattern_into_a_file(self):
        (self.root / "motion.txt").touch()
        context = {**self.context, "input_derivative_root": self.root}
        for prefix in ("{input_root}", str(self.root)):
            for suffix in ("/", "/.", "//", "/.//"):
                pattern = prefix + "/motion.txt" + suffix
                self.inputs["confounds"] = {"root": str(self.root), "patterns": [pattern]}
                self.assertIsNone(self.resolve(self.row)[0]["confounds_path"])
                with self.subTest(pattern=pattern, route="slurm"), self.assertRaisesRegex(ValueError, "file"):
                    portable_analysis_inputs(context=context)
                with self.subTest(pattern=pattern, route="verify"), self.assertRaisesRegex(ValueError, "file"):
                    self.remote(self.row)
            self.inputs["confounds"]["patterns"] = [prefix + "/motion.txt"]
            self.assertEqual(self.remote(self.row)[-1], "/remote/motion.txt")

    def test_remote_absolute_pattern_requires_literal_root_but_accepts_globs_in_tail(self):
        context = {**self.context, "input_derivative_root": self.root}
        for name in ("workspace [A]", "workspace {subject_dir}"):
            folder = self.root / name
            folder.mkdir()
            path = folder / "motion.txt"
            path.touch()
            self.inputs["confounds"] = {"root": str(folder), "patterns": [str(path)]}
            self.assertIsNone(self.resolve(self.row)[0]["confounds_path"])
            with self.subTest(name=name, route="slurm"), self.assertRaisesRegex(ValueError, "input_root"):
                portable_analysis_inputs(context=context)
            with self.subTest(name=name, route="verify"), self.assertRaisesRegex(ValueError, "input_root"):
                self.remote(self.row)
            self.inputs["confounds"]["patterns"] = ["{input_root}/m[oa]t?*.txt"]
            self.assertEqual(self.resolve(self.row)[0]["confounds_path"], path)
            self.assertEqual(self.remote(self.row)[-1], f"/remote/{name}/motion.txt")

    def test_remote_batch_keeps_broad_row_owners_in_order_with_one_bold_inventory(self):
        from research_platform.neuro.fsl.feat.adapter import FeatAnalysisAdapter

        second = self.root / self.bold.name.replace("run-01", "run-02")
        other = self.root / self.bold.name.replace("sub-S01", "sub-S02")
        second.touch()
        other.touch()
        event = self.root / "shared.txt"
        event.touch()
        self.context["analysis_model"] = {"ev_order": ["go"]}
        self.inputs["evs"] = {"patterns": [str(event)]}
        rows = [{"subject_id": "S02", "metadata": "first"}, {"subject_id": "S01"}]
        with mock.patch("glob.glob", wraps=glob.glob) as search:
            groups = FeatAnalysisAdapter().expected_remote_input_pairs(
                derivative_root=str(self.root), remote_derivative_root="/remote", rows=rows, context=self.context
            )
        self.assertEqual(sum("_bold" in call.args[0] for call in search.call_args_list), 1)
        self.assertEqual(groups, [
            [(other, "/remote/" + other.name), (event, "/remote/shared.txt")],
            [(self.bold, "/remote/" + self.bold.name), (event, "/remote/shared.txt"), (second, "/remote/" + second.name)],
        ])

    def test_remote_projection_rejects_cross_row_collision_even_in_reverse_order(self):
        from research_platform.neuro.fsl.feat.adapter import FeatAnalysisAdapter

        other = self.root / self.bold.name.replace("sub-S01", "sub-S02")
        other.touch()
        self.inputs["confounds"] = {"patterns": ["{derivative_root}/{subject_dir}/motion.txt"]}
        roots = []
        rows = []
        for subject in ("sub-S01", "sub-S02"):
            folder = self.root / subject
            folder.mkdir()
            (folder / "motion.txt").touch()
            roots.append({"path": folder, "remote_root": "/motion"})
            rows.append({"subject_id": subject})
        self.context["data_roots"] = roots
        for order in (rows, rows[::-1]):
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, "/motion/motion.txt"):
                FeatAnalysisAdapter().expected_remote_input_pairs(
                    derivative_root=str(self.root), remote_derivative_root="/remote", rows=order, context=self.context
                )

    def test_remote_projection_does_not_bypass_an_unresolved_root_reference(self):
        (self.root / "event.txt").touch()
        self.context["analysis_model"] = {"ev_order": ["go"]}
        self.inputs["evs"] = {"root_ref": "missing", "root": str(self.root), "patterns": ["{input_root}/event.txt"]}
        with self.assertRaisesRegex(ValueError, "missing"):
            self.remote(self.row)

    def test_remote_projection_workspace_fallback_and_redirected_timing(self):
        event = self.root / "event.txt"
        event.touch()
        self.context.update(workspace_root=self.root.parent, remote_workspace_root="/workspace",
                            analysis_model={"ev_order": ["go"]})
        self.inputs["evs"] = {"patterns": ["{derivative_root}/event.txt"]}
        self.assertEqual(self.remote(self.row)[-1], "/remote/event.txt")
        event.unlink()
        with tempfile.TemporaryDirectory(dir=self.root.parent) as sibling:
            path = Path(sibling) / "timing.txt"
            path.touch()
            event.symlink_to(path)
            with self.assertRaisesRegex(ValueError, "symlink"):
                self.remote(self.row)
            self.inputs["evs"] = {"root": sibling, "patterns": ["{input_root}/timing.txt"]}
            self.assertEqual(self.remote(self.row)[-1], f"/workspace/{path.parent.name}/timing.txt")

    def test_remote_projection_anchors_to_the_pattern_root_and_checks_declarations(self):
        event = self.root / "nested/within/ev.txt"
        event.parent.mkdir(parents=True)
        event.touch()
        self.context["analysis_model"] = {"ev_order": ["go"]}
        roots = [{"path": self.root / "nested", "remote_root": "/outer"},
                 {"path": event.parent, "remote_root": "/inner"}]
        for order in (roots, roots[::-1]):
            self.context["data_roots"] = order
            self.inputs["evs"] = {"patterns": ["{derivative_root}/nested/within/ev.txt"]}
            self.assertEqual(self.remote(self.row), ["/remote/" + self.bold.name, "/remote/nested/within/ev.txt"])
            self.inputs["evs"] = {"root": str(event.parent), "patterns": ["{input_root}/ev.txt"]}
            self.assertEqual(self.remote(self.row), ["/remote/" + self.bold.name, "/inner/ev.txt"])
        for remote in ("/other", "/outer/../other", "relative", "None/path"):
            self.context["data_roots"] = roots + [{"path": event.parent, "remote_root": remote}]
            with self.subTest(remote=remote), self.assertRaises(ValueError):
                self.remote(self.row)
        with tempfile.TemporaryDirectory() as sibling:
            (Path(sibling) / "ev.txt").touch()
            self.inputs["evs"] = {"root": sibling, "patterns": ["{input_root}/ev.txt"]}
            self.context.update(remote_dataset_root=None, data_roots=[{"path": sibling, "remote_root": None}])
            with self.assertRaisesRegex(ValueError, "remote"):
                self.remote(self.row)

    def test_remote_projection_cannot_merge_distinct_inputs_or_make_one_a_parent(self):
        for name in ("events", "motion"):
            (self.root / name).mkdir()
            (self.root / name / "same.txt").touch()
        self.context["analysis_model"] = {"ev_order": ["go"]}
        self.inputs["evs"] = {"root": "events", "remote_root": "/target", "patterns": ["{input_root}/same.txt"]}
        for destination in ("/target/", "/target/same.txt", "/target/./"):
            self.inputs["confounds"] = {"root": "motion", "remote_root": destination, "patterns": ["{input_root}/same.txt"]}
            with self.subTest(destination=destination), self.assertRaisesRegex(ValueError, "collision"):
                self.remote(self.row)

    def test_same_run_variants_fail_with_both_paths_across_routes(self):
        self.inputs["bold"]["patterns"] = ["{derivative_root}/**/*.nii", "{derivative_root}/*.nii.gz"]
        for variant in ("acq-A", "dir-AP", "echo-1", "desc-clean", "space-T1w", "res-2"):
            other = self.root / f"{self.base}_{variant}_bold.nii"
            other.touch()
            for route in (self.discover, self.resolve, self.remote):
                with self.subTest(variant=variant, route=route), self.assertRaises(ValueError) as caught:
                    route(self.row)
                self.assertIn(str(self.bold), str(caught.exception))
                self.assertIn(str(other), str(caught.exception))
                self.assertIn("patterns", str(caught.exception))
            other.unlink()

    def test_denoised_patterns_cannot_fall_back_to_preproc(self):
        self.assertEqual(self.resolve(self.row)[0]["bold_path"], self.bold)
        for other in ("*_desc-preproc_bold.nii.gz", "*_bold.nii.gz"):
            self.inputs["bold"]["patterns"] = [
                "{derivative_root}/*_desc-nonaggrDenoised_bold.nii.gz",
                "{derivative_root}/" + other,
            ]
            for route in (self.discover, self.resolve, self.remote):
                with self.subTest(other=other, route=route), self.assertRaisesRegex(ValueError, "preproc"):
                    route(self.row)

    def test_one_inventory_for_batch_and_deduplication_by_resolved_path(self):
        self.inputs["bold"]["patterns"].append("{derivative_root}/*.nii.gz")
        alias = self.root / "alias" / self.bold.name
        alias.parent.mkdir()
        alias.symlink_to(self.bold)
        rows = [self.row]
        for run in range(2, 32):
            rows.append(self.row | {"run_id": f"run-{run:02d}"})
            (self.root / self.bold.name.replace("run-01", f"run-{run:02d}")).touch()
        with mock.patch("glob.glob", wraps=glob.glob) as search:
            resolved = self.resolve(*rows)
        self.assertEqual(search.call_count, 2)
        self.assertEqual([unit["row"] for unit in resolved], rows)
        self.assertEqual(self.discover({}), rows)
        self.assertEqual(len(self.resolve({})), len(rows))

    def test_malformed_or_ineligible_sole_candidate_fails(self):
        self.bold.unlink()
        self.inputs["bold"]["patterns"] = ["{derivative_root}/*"]
        for filename in (
            "sub-S01_bold.nii", "task-memory_bold.nii", self.base + "_bold.json",
            self.base + "_run-02_bold.nii", self.base + "_task-other_bold.nii",
            self.base + "_desc-a_desc-a_bold.nii", self.base + "_part-phase_bold.nii",
            self.base + "_echo-A_bold.nii", self.base + "_acq-_bold.nii",
            self.base + "_boldref.nii.gz", self.base + "_junk_bold.nii",
            self.base.replace("run-01", "run-1A") + "_bold.nii",
        ):
            bad = self.root / filename
            bad.touch()
            for route in (self.discover, self.resolve, self.remote):
                with self.subTest(filename=filename, route=route), self.assertRaises(ValueError):
                    route({})
            bad.unlink()
        self.bold.mkdir()
        with self.assertRaises(ValueError):
            self.discover({})

    def test_exact_spelling_and_unselected_malformed_run(self):
        plus = self.root / "sub-S+1_task-A+B_acq-X+Y_run-08_echo-2_bold.nii"
        plus.touch()
        (self.root / "sub-S01_task-memory_run-02_part-phase_bold.nii").touch()
        rows = self.discover({"subject_id": "S+1"})
        self.assertEqual(rows, [dict(subject_id="sub-S+1", session_id="", task_id="task-A+B", run_id="run-08")])
        self.assertEqual(self.resolve(*rows)[0]["bids_base"], plus.name.removesuffix("_bold.nii"))
        self.assertEqual(self.remote(*rows), [f"/remote/{plus.name}"])

    def test_case_and_index_variants_collide_even_with_exact_selector(self):
        for name in (self.bold.name.replace("01_desc", "1_desc"), self.bold.name.replace("memory", "Memory")):
            other = self.root / "other" / name
            other.parent.mkdir(exist_ok=True)
            other.touch()
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.discover(self.row)
            other.unlink()

    def test_alias_or_parent_directory_must_agree_with_bold(self):
        for name in ("sub-S02/" + self.bold.name, self.bold.name.replace("run-01", "run-02")):
            alias = self.root / name
            alias.parent.mkdir(exist_ok=True)
            alias.symlink_to(self.bold)
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.resolve(self.row)
            alias.unlink()

    def test_overlapping_or_unmatched_rows_are_errors(self):
        for row in (self.row, {"task_id": "memory"}, {"run_id": "02"}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.resolve(self.row, row)

    def test_auxiliary_patterns_are_a_union_even_for_optional_confounds(self):
        self.context["analysis_model"] = {"ev_order": ["go"]}
        for name in ("event.txt", "motion.txt", "other.txt"):
            (self.root / name).touch()
        self.inputs["evs"] = {"root": str(self.root), "patterns": ["{ev_root}/event.txt"]}
        self.inputs["confounds"] = {"patterns": ["{derivative_root}/motion.txt"]}
        for key in ("evs", "confounds"):
            patterns = self.inputs[key]["patterns"]
            patterns.append(str(self.root / "other.txt"))
            for route in (self.resolve, self.remote):
                with self.subTest(key=key, route=route), self.assertRaisesRegex(ValueError, "other.txt"):
                    route(self.row)
            patterns.pop()
        self.inputs["evs"]["patterns"].append("{ev_root}/event.*")
        self.assertEqual(len(self.remote(self.row)), 3)

    def test_specific_denoising_pattern_cannot_select_other_denoising_mode(self):
        self.bold.rename(self.root / f"{self.base}_desc-aggrDenoised_bold.nii.gz")
        self.inputs["bold"]["patterns"].append("{derivative_root}/*_desc-nonaggrDenoised_bold.nii.gz")
        with self.assertRaises(ValueError):
            self.discover(self.row)

    def test_auxiliary_aliases_must_agree_and_refer_to_regular_distinct_inputs(self):
        self.context["analysis_model"] = {"ev_order": ["go"]}
        self.inputs["evs"] = {"patterns": ["{derivative_root}/*.txt"]}
        event = self.root / "go.txt"
        event.touch()
        alias = self.root / "timing.txt"
        alias.symlink_to(event)
        self.assertEqual(self.resolve(self.row)[0]["ev_paths_by_name"]["go"], event)
        alias.unlink()
        event.unlink()
        for target in (self.bold, self.root / "run-02.tsv", self.root):
            if not target.exists():
                target.touch()
            event.symlink_to(target)
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.resolve(self.row)
            event.unlink()
        event.hardlink_to(self.bold)
        with self.assertRaises(ValueError):
            self.resolve(self.row)

    def test_ancestor_names_outside_configured_root_are_not_run_labels(self):
        root = self.root / "run-project" / "task-other" / "denoised-data"
        root.mkdir(parents=True)
        self.bold = self.bold.rename(root / self.bold.name)
        self.root = root
        self.inputs["evs"] = {"root": str(root), "patterns": ["{ev_root}/{ev_name}.txt"]}
        self.context["analysis_model"] = {"ev_order": ["go"]}
        (root / "go.txt").touch()
        self.assertEqual(self.resolve(self.row)[0]["bold_path"], self.bold)

    def test_confounds_required_by_stage_even_if_input_default_is_optional(self):
        self.context["analysis_stage"] = {"validation": {"require_confounds": True}}
        self.inputs["confounds"] = {"required": False}
        with self.assertRaisesRegex(ValueError, "confounds.*run-01"):
            self.remote(self.row)

    def test_missing_required_input_includes_unit_and_name(self):
        self.inputs["confounds"] = {"required": True}
        with self.assertRaisesRegex(ValueError, "(?i)confounds.*run-01|run-01.*confounds"):
            self.remote(self.row)
        self.inputs["confounds"] = {"required": False}
        self.context["analysis_model"] = {"ev_order": ["go"]}
        with self.assertRaisesRegex(ValueError, "go.*run-01|run-01.*go"):
            self.resolve(self.row)

    def test_conflicting_identity_in_either_auxiliary_path_is_rejected(self):
        for rel in ("sub-S03/go.txt", "ses-B/go.txt", "task-rest_go.txt", "run-02_go.txt", "run-01_run-02_go.txt"):
            path = self.root / rel
            path.parent.mkdir(exist_ok=True)
            path.touch()
            for key in ("evs", "confounds"):
                self.context["analysis_model"] = {"ev_order": ["go"] if key == "evs" else []}
                self.inputs[key] = {"root": str(self.root), "patterns": [str(path)]}
                with self.subTest(rel=rel, key=key), self.assertRaises(ValueError):
                    self.remote(self.row)
                del self.inputs[key]

    def test_only_explicit_same_condition_timing_may_be_reused(self):
        (self.root / self.bold.name.replace("run-01", "run-02")).touch()
        (self.root / "go.txt").touch()
        self.context["analysis_model"] = {"ev_order": ["go"]}
        self.inputs["evs"] = {"root": str(self.root), "patterns": ["{input_root}/{ev_name}.txt"]}
        self.assertEqual(len(self.resolve({})), 2)
        self.inputs["evs"]["patterns"] = ["{input_root}/*.txt"]
        with self.assertRaises(ValueError):
            self.resolve({})
        self.inputs["evs"]["patterns"] = ["{input_root}/go.txt"]
        self.context["analysis_model"] = {"ev_order": ["go", "stop"]}
        with self.assertRaises(ValueError):
            self.resolve(self.row)
        self.context["analysis_model"] = {"ev_order": ["go"]}
        self.inputs["confounds"] = {"patterns": ["{derivative_root}/go.txt"]}
        with self.assertRaises(ValueError):
            self.resolve(self.row)
        self.context["analysis_model"] = {"ev_order": []}
        with self.assertRaises(ValueError):
            self.resolve({})

    def test_bold_hardlink_under_another_run_is_not_independent(self):
        other = self.root / self.bold.name.replace("run-01", "run-02")
        other.hardlink_to(self.bold)
        for route in (self.resolve, self.remote, self.discover):
            with self.subTest(route=route), self.assertRaisesRegex(ValueError, "run-01.*run-02"):
                route({})

    def test_unknown_placeholders_must_not_expand_to_wildcards(self):
        for pattern in ("*_{targetSpace}_bold.nii.gz", "*_desc-{denoise_mode}_bold.nii.gz"):
            self.inputs["bold"]["patterns"] = ["{derivative_root}/" + pattern]
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, "targetSpace|denoise_mode"):
                self.discover({})

    def test_discovery_must_produce_nonoverlapping_rows(self):
        for token in ("_run-01", "_ses-A", "_ses-A_task-memory_run-01"):
            other = self.root / self.bold.name.replace(token, "_task-memory" if "task" in token else "")
            other.touch()
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "patterns"):
                self.discover({})
            self.assertEqual(self.discover(self.row), [self.row])
            other.unlink()

    def test_ev_names_must_be_nonempty_unique_strings(self):
        self.inputs["evs"] = {"patterns": ["{derivative_root}/{ev_name}.txt"]}
        for name in ["g", "o", "go", "1"]:
            (self.root / f"{name}.txt").touch()
        for order in (["go", "go"], ["go", " go "], ["go", " "], "go", [1], None):
            self.context["analysis_model"] = {"ev_order": order}
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, "ev_order"):
                self.resolve(self.row)

    def test_explicit_event_descriptions_must_match_the_ev_on_both_paths(self):
        for one, two in (("go", "stop"), ("condition_a", "condition_b")):
            self.context["analysis_model"] = {"ev_order": [one, two]}
            for name in (one, two):
                (self.root / f"{self.base}_desc-{name}_events.txt").touch()
            self.inputs["evs"] = {"patterns": ["{derivative_root}/{bids_base}_desc-{ev_name}_events.txt"]}
            self.assertEqual(len(self.resolve(self.row)), 1)
            folder = self.root / one
            folder.mkdir()
            for a, b in ((one, two), (two, one)):
                (folder / f"desc-{a}_events.txt").symlink_to(self.root / f"{self.base}_desc-{b}_events.txt")
            self.inputs["evs"]["patterns"] = [str(folder / "desc-{ev_name}_events.txt")]
            with self.subTest(ev=one), self.assertRaisesRegex(ValueError, one):
                self.resolve(self.row)
            self.context["analysis_model"] = {"ev_order": [one]}
            self.inputs["evs"]["patterns"] = [str(self.root / f"{self.base}_desc-{two}_events.txt")]
            with self.subTest(ev=one), self.assertRaisesRegex(ValueError, one):
                self.remote(self.row)

    def test_auxiliary_directory_variants_must_match_bold(self):
        self.bold.rename(self.root / f"{self.base}_acq-1_rec-A_dir-AP_echo-1_bold.nii")
        self.context["analysis_model"] = {"ev_order": ["go"]}
        for variant in ("acq-2", "dir-PA", "echo-2", "rec-B", "part-phase"):
            folder = self.root / variant
            folder.mkdir()
            (folder / "go.txt").touch()
            self.inputs["evs"] = {"patterns": [str(folder / "go.txt")]}
            with self.subTest(variant=variant), self.assertRaisesRegex(ValueError, variant):
                self.resolve(self.row)
