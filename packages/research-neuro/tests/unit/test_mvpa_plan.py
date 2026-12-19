from __future__ import annotations

from pathlib import Path
import copy
import json
import sys
import unittest

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from research_platform.neuro.mvpa import MvpaDiscoveryPlan, plan_mvpa_discovery

from test_mvpa_config import _valid_config


class MvpaPlanTests(unittest.TestCase):
    def test_plan_returns_invalid_plan_with_errors_for_invalid_config(self) -> None:
        document = copy.deepcopy(_valid_config())
        mvpa_set = document["mvpa_set"]  # type: ignore[index]
        mvpa_set["distance"]["metrics"] = ["unsupported"]  # type: ignore[index]

        plan = plan_mvpa_discovery(document)

        self.assertEqual(plan.status, "invalid")
        self.assertFalse(plan.valid)
        self.assertTrue(plan.errors)
        self.assertEqual(plan.mvpa_set_name, "memory_mvpa")

    def test_conflicting_scientific_settings_prevent_discovery(self) -> None:
        document = _valid_config()
        document["mvpa_set"].update({
            "mean_centering": {"enabled": "false"},
            "threshold_sweeps": [{"min_events": 2, "min_events_per_condition": 1}],
        })
        plan = plan_mvpa_discovery(document, enable_backend_discovery=False)
        self.assertFalse(plan.schema_valid)
        self.assertTrue(any("mean_centering" in error for error in plan.errors))
        self.assertTrue(any("min_events" in error for error in plan.errors))
        self.assertEqual(plan.distances, ())

    def test_conflicting_feat_titles_prevent_planning(self) -> None:
        document = _valid_config()
        document["mvpa_set"]["conditions"] = [{"id": "a", "ev_title": "X", "fsl_ev_title": "Y"}]
        plan = plan_mvpa_discovery(document, enable_backend_discovery=False)
        self.assertFalse(plan.schema_valid)
        self.assertTrue(any("ev_title" in error for error in plan.errors))
        self.assertEqual(plan.pattern_sources, ())

    def test_grouping_declarations_must_be_nonempty_in_every_supported_location(self) -> None:
        locations = (
            ("grouping_columns",), ("group_by",), ("distance", "grouping_columns"),
            ("distance", "cross_validation", "grouping_columns"), ("distance", "cross_validation", "group_by"),
            ("distance", "cv", "grouping_columns"), ("distance", "cv", "group_by"),
        )
        for location in locations:
            for value in (None, [], "", ["subject_id", "subject_id"], "subject_id", ["participant_id", "task_id"]):
                with self.subTest(location=location, value=value):
                    document = _valid_config()
                    payload = document["mvpa_set"]
                    payload["distance"]["cross_validation"].pop("grouping_columns")
                    parent = payload
                    for key in location[:-1]:
                        parent = parent.setdefault(key, {})
                    parent[location[-1]] = value
                    plan = plan_mvpa_discovery(document, enable_backend_discovery=False)
                    if value in ("subject_id", ["participant_id", "task_id"]):
                        self.assertTrue(plan.schema_valid, plan.errors)
                        columns = [value] if isinstance(value, str) else value
                        self.assertEqual(plan.to_dict()["grouping_columns"], columns)
                    else:
                        self.assertFalse(plan.schema_valid)
                        self.assertFalse(plan.valid)
                        self.assertTrue(any("group" in error for error in plan.errors))
                        self.assertEqual(plan.distances, ())

    def test_omitted_and_conflicting_grouping_declarations(self) -> None:
        document = _valid_config()
        payload = document["mvpa_set"]
        payload["distance"]["cross_validation"].pop("grouping_columns")
        plan = plan_mvpa_discovery(document, enable_backend_discovery=False)
        self.assertTrue(plan.schema_valid, plan.errors)
        self.assertEqual(plan.to_dict()["grouping_columns"], [])

        payload["group_by"] = ["participant_id"]
        payload["distance"]["cross_validation"]["grouping_columns"] = ["subject_id"]
        plan = plan_mvpa_discovery(document, enable_backend_discovery=False)
        self.assertFalse(plan.schema_valid)
        self.assertTrue(any("grouping_columns" in error for error in plan.errors))
        self.assertEqual(plan.distances, ())

    def test_strict_grouping_is_schema_valid_but_discovery_requires_a_decision(self) -> None:
        document = _valid_config()
        cv = document["mvpa_set"]["distance"]["cross_validation"]
        cv.pop("grouping_columns")
        for configured, requested in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(configured=configured, requested=requested):
                cv["require_explicit_grouping"] = configured
                plan = plan_mvpa_discovery(document, require_explicit_grouping=requested)
                self.assertTrue(plan.schema_valid)
                self.assertEqual(plan.valid, not (configured or requested))
                self.assertEqual(plan.grouping_intent, "omitted")
                self.assertEqual(plan.require_explicit_grouping, configured or requested)
                if configured or requested:
                    self.assertIn("Explicit grouping is required", " ".join(plan.errors))
                    self.assertFalse(plan.backend_summary["integration_attempted"])
                    self.assertEqual(plan.analysis_units, ())

    def test_managed_pool_is_positive_and_exclusive_of_all_column_aliases(self) -> None:
        for spelling in ("cross_validation", "cv"):
            for value in (True, False, "true", 1, None):
                with self.subTest(spelling=spelling, value=value):
                    document = _valid_config()
                    distance = document["mvpa_set"]["distance"]
                    distance.pop("cross_validation")
                    distance[spelling] = {"unit": "run", "pool_rows": value}
                    plan = plan_mvpa_discovery(document, require_explicit_grouping=True)
                    self.assertEqual(plan.valid, value is True)
                    if value is True:
                        self.assertEqual(plan.grouping_intent, "pool")
                        self.assertEqual(plan.to_dict()["grouping_columns"], [])
                        for columns in (["subject_id"], [], None):
                            document["mvpa_set"]["group_by"] = columns
                            self.assertFalse(plan_mvpa_discovery(document).schema_valid)

    def test_misplaced_controls_and_conflicting_policy_are_rejected(self) -> None:
        for location, key, value in (
            ((), "grouping_columns", ["subject_id"]),
            (("mvpa_set",), "pool_rows", True),
            (("mvpa_set", "distance"), "require_explicit_grouping", True),
            (("mvpa_set", "distance"), "grouping_colums", ["subject_id"]),
            (("mvpa_set", "distance", "cross_validation"), "require_explicit_grouping", "true"),
        ):
            with self.subTest(location=location, key=key):
                document = _valid_config()
                current = document
                for part in location:
                    current = current[part]
                current[key] = value
                self.assertFalse(plan_mvpa_discovery(document).schema_valid)
        document = _valid_config()
        document["distance"] = {"cross_validation": {"grouping_columns": ["subject_id"]}}
        self.assertFalse(plan_mvpa_discovery(document).schema_valid)

        document = _valid_config()
        document["mvpa_set"]["unit_selection"] = {"group_by": ["subject_id"]}
        self.assertFalse(plan_mvpa_discovery(document).schema_valid)

        document = _valid_config()
        document["mvpa_set"]["distance"]["grouping_columns_note"] = "Study notes"
        self.assertTrue(plan_mvpa_discovery(document).valid)

        document = _valid_config()
        distance = document["mvpa_set"]["distance"]
        distance["cross_validation"]["require_explicit_grouping"] = True
        distance["cv"] = {"require_explicit_grouping": False}
        self.assertFalse(plan_mvpa_discovery(document).schema_valid)
        self.assertFalse(plan_mvpa_discovery(_valid_config(), require_explicit_grouping=1).valid)

    def test_equivalent_declarations_resolve_to_one_plan(self) -> None:
        document = _valid_config()
        payload = document["mvpa_set"]
        payload.update({
            "conditions": [{"id": "a", "condition_id": "a"}, {"id": "b"}],
            "condition_pairs": {"ab": {"name": "ab", "left": "a", "condition_a": "a", "right": "b"}},
            "event_thresholds": {"min_events_per_condition_per_run": "2"},
            "events": {"thresholds": {"min_events_per_condition_per_run": 2}},
            "threshold_sweeps": [{"name": "more", "min_events": 3, "min_events_per_condition": "3"}],
            "thresholds": {"sweeps": [{"id": "more", "min_events_per_condition": 3}]},
            "mean_centering": {"enabled": True, "scope": "within_roi"},
            "within_roi_mean_centering": True,
            "group_by": ["subject_id"],
            "distance": {
                "condition_pairs": {"mode": "all_pairs", "conditions": ["a", "b"],
                                    "condition_ids": ["a", "b"], "id_template": "{left}{right}",
                                    "pair_id_template": "{condition_a}{condition_b}"},
                "engine": {"preferred": "native_reference"}, "engines": ["native_reference"],
                "metric": "crossnobis", "metrics": ["crossnobis"],
                "cv_unit": "run", "cv": {"unit": "run", "grouping_columns": "subject_id"},
                "noise_normalization": {"nonpositive": "fail", "nonpositive_policy": "strict"},
            },
        })
        plan = plan_mvpa_discovery(document, enable_backend_discovery=False)
        self.assertTrue(plan.schema_valid, plan.errors)
        self.assertEqual([pair.id for pair in plan.condition_pairs], ["ab"])
        self.assertEqual(plan.event_thresholds, {"min_events_per_condition_per_run": 2})
        self.assertEqual([(row.id, row.min_events) for row in plan.threshold_sweeps], [("more", 3)])
        self.assertEqual(plan.mean_centering, {"enabled": True, "scope": "roi"})
        self.assertEqual(len(plan.distances), 1)
        self.assertEqual(plan.distances[0].noise_nonpositive_policy, "strict")

    def test_plan_returns_valid_deferred_plan_for_valid_config(self) -> None:
        plan = plan_mvpa_discovery(_valid_config(), context={"caller": "unit_test"})

        self.assertEqual(plan.status, "deferred")
        self.assertTrue(plan.valid)
        self.assertEqual(plan.errors, ())
        self.assertEqual(plan.mvpa_set_name, "memory_mvpa")
        self.assertEqual(plan.context["caller"], "unit_test")

    def test_deferred_backend_rows_are_generated(self) -> None:
        plan = plan_mvpa_discovery(_valid_config())

        self.assertEqual(len(plan.pattern_sources), 1)
        self.assertEqual(plan.pattern_sources[0].status, "deferred")
        self.assertEqual(plan.pattern_sources[0].reason, "adapter_planning_not_attempted")
        self.assertEqual(plan.pattern_sources[0].backend, "fsl_feat_pe")
        self.assertTrue(plan.distances)
        self.assertTrue(all(row.status == "planned" for row in plan.distances))
        self.assertTrue(
            all(
                row.reason == "configured_for_representation_aware_runtime"
                for row in plan.distances
            )
        )

    def test_json_dumps_plan_to_dict_works(self) -> None:
        plan = plan_mvpa_discovery(_valid_config())

        encoded = json.dumps(plan.to_dict(), sort_keys=True)

        self.assertIn('"status": "deferred"', encoded)
        self.assertIn('"relative_path_template"', encoded)

    def test_plan_valid_is_distinct_from_schema_valid(self) -> None:
        deferred = plan_mvpa_discovery(_valid_config())
        failed_plan = MvpaDiscoveryPlan(
            mvpa_set_name="neutral_mvpa",
            status="error",
            schema_valid=True,
            errors=("source planning failed",),
        )

        self.assertTrue(deferred.schema_valid)
        self.assertTrue(deferred.plan_valid)
        self.assertTrue(deferred.to_dict()["valid"])
        self.assertFalse(failed_plan.plan_valid)
        self.assertFalse(failed_plan.valid)
        self.assertEqual(
            failed_plan.to_dict()["schema_valid"],
            True,
        )
        self.assertEqual(failed_plan.to_dict()["plan_valid"], False)
        self.assertEqual(failed_plan.to_dict()["valid"], False)

    def test_plan_output_previews_keep_root_refs_and_relative_templates(self) -> None:
        plan = plan_mvpa_discovery(_valid_config())
        previews = {row.name: row for row in plan.outputs}

        self.assertEqual(previews["runtime_root"].root_ref, "artifact_root")
        self.assertEqual(previews["runtime_root"].relative_path_template, ".research-platform/mvpa/{mvpa_set}")
        self.assertEqual(previews["published_root"].root_ref, "dataset_derivatives_root")

    def test_missing_input_rows_are_not_checked(self) -> None:
        plan = plan_mvpa_discovery(_valid_config())

        self.assertEqual(plan.missing_inputs[0].policy, "warn")
        self.assertEqual(plan.missing_inputs[0].status, "not_checked")

    def test_nonexistent_roots_and_masks_do_not_cause_filesystem_errors_in_plan(self) -> None:
        document = copy.deepcopy(_valid_config())
        mvpa_set = document["mvpa_set"]  # type: ignore[index]
        mvpa_set["roi_sources"] = [  # type: ignore[index]
            {
                "name": "explicit_rois",
                "source": "explicit_masks",
                "root_ref": "root_that_does_not_exist",
                "masks": [{"label": "V1", "path": "no/such/mask.nii.gz"}],
            }
        ]

        plan = plan_mvpa_discovery(document)

        self.assertEqual(plan.status, "deferred")
        self.assertEqual(plan.roi_sources[0].status, "deferred")
        self.assertEqual(plan.roi_sources[0].mask_count, 1)


if __name__ == "__main__":
    unittest.main()
