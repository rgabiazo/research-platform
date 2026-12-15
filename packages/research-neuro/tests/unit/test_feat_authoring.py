from __future__ import annotations

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest
from unittest import mock

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PACKAGE_ROOT.parents[1]
CORE_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-core"
HPC_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-hpc"
sys.path.insert(0, str(PACKAGE_ROOT / "src"))
sys.path.insert(0, str(CORE_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(HPC_PACKAGE_ROOT / "src"))

from research_platform.neuro.fsl.feat.authoring import (
    init_model_document,
    interactive_init_model_document,
    rename_model_document,
    summarize_model_document,
    validate_model_document,
)


class FeatAuthoringTests(unittest.TestCase):
    def test_serialized_evs_are_explicit_lists_of_unique_names(self):
        model = init_model_document(name="task", options={}, template="basic")["model"]
        model.pop("derivative_on")
        model.pop("nonconvolved")
        self.assertEqual(validate_model_document(model_name="task", document={"model": model}), [])
        for field in ("ev_order", "derivative_on", "nonconvolved"):
            for value in (
                None, 1, "condition_a", {"condition_a": True}, ["condition_a condition_b"],
                ["condition_a,condition_b"], [""], [False], ["condition_a"] * 2, ['a"b'], ["a\nb"],
            ):
                with self.subTest(field=field, value=value):
                    errors = validate_model_document(model_name="task", document={"model": model | {field: value}})
                    self.assertIn(f"model.{field}", " ".join(errors))

    def test_invalid_contrasts_report_the_field(self):
        document = init_model_document(name="task", options={}, template="basic")
        contrast = document["model"]["contrasts"][0]
        for name in (None, " ", 2, "a\nb", "a\tb", 'a"b', "a\\"):
            with self.subTest(name=name):
                contrast["name"] = name
                errors = validate_model_document(model_name="task", document=document)
                self.assertIn("model.contrasts[0].name", " ".join(errors))
        contrast["name"] = "a + b #2"
        for value in (
            True, None, float("nan"), float("inf"), "1e+800", "-1e-901", "1_0",
            "３", "1x", 10**400, 2**53 + 1, "9007199254740993",
        ):
            with self.subTest(value=value):
                contrast["weights"] = [1, value]
                errors = validate_model_document(model_name="task", document=document)
                self.assertIn("model.contrasts[0].weights[1]", " ".join(errors))
        contrast["weights"] = [0, "-0.0"]
        self.assertIn("nonzero", " ".join(validate_model_document(model_name="task", document=document)))

    def test_authoring_returns_only_valid_models_except_blank_draft(self):
        for field, value in (
            ("ev_order", ["a", "a"]), ("derivative_on", ["x"]), ("nonconvolved", ["a", "a"]),
            ("contrasts", ["diff:1"]), ("contrasts", ["diff:0,0"]), ("contrasts", ["diff\n:1,0"]),
            ("contrasts", {"diff:1,0": True}),
        ):
            options = {"ev_order": ["a", "b"], "contrasts": ["diff:1,-1"]} | {field: value}
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, field):
                init_model_document(name="task", options=options)
        draft = init_model_document(name="task", options={}, template="blank")
        self.assertEqual(draft["model"]["contrasts"], [])

    def test_template_cannot_discard_model_options(self):
        defaults = dict(ev_order=[], derivative_on=[], nonconvolved=[], contrasts=[])
        for template in ("blank", "basic"):
            model = init_model_document(name="task", options=defaults, template=template)["model"]
            self.assertEqual(model["derivative_on"], model["ev_order"])
            for key in defaults:
                options = defaults | {key: ["effect:1"] if key == "contrasts" else ["condition_a"]}
                with self.subTest(template=template, key=key), self.assertRaisesRegex(ValueError, "template"):
                    init_model_document(name="task", options=options, template=template)

    def test_model_titles_must_be_literal_fsf_text(self):
        for title in ("Cost[USD]", "cost]", "gain$USD", "cost\namount"):
            for key, options in (
                ("ev_order", {"ev_order": [title], "contrasts": ["gain:1,0" if "\n" in title else "gain:1"]}),
                ("contrasts", {"ev_order": ["a"], "contrasts": [f"{title}:1"]}),
            ):
                with self.subTest(title=title, key=key), self.assertRaisesRegex(ValueError, key):
                    init_model_document(name="task", options=options)

    def test_wizard_aborts_on_interrupted_input(self):
        for responses in ([], ["a", "", "", "effect:1"]):
            with self.subTest(responses=responses), redirect_stdout(io.StringIO()):
                with mock.patch("builtins.input", side_effect=[*responses, EOFError(), AssertionError("retry")]):
                    with self.assertRaisesRegex(ValueError, "interrupted"):
                        interactive_init_model_document(name="task")

    def test_validate_rejects_duplicate_evs(self) -> None:
        errors = validate_model_document(
            model_name="task_glm",
            document={
                "model": {
                    "name": "task_glm",
                    "ev_order": ["condition_a", "condition_a"],
                    "derivative_on": [],
                    "nonconvolved": [],
                    "contrasts": [{"name": "a", "weights": [1, 0]}],
                }
            },
        )

        self.assertTrue(any("duplicate EV names" in error for error in errors))

    def test_validate_rejects_unknown_derivative_and_nonconvolved_evs(self) -> None:
        errors = validate_model_document(
            model_name="task_glm",
            document={
                "model": {
                    "name": "task_glm",
                    "ev_order": ["condition_a", "condition_b"],
                    "derivative_on": ["missing_ev"],
                    "nonconvolved": ["missing_ev_2"],
                    "contrasts": [{"name": "a", "weights": [1, 0]}],
                }
            },
        )

        self.assertTrue(any("model.derivative_on contains EV names not present" in error for error in errors))
        self.assertTrue(any("model.nonconvolved contains EV names not present" in error for error in errors))

    def test_validate_rejects_overlap_duplicate_contrasts_and_length_mismatch(self) -> None:
        errors = validate_model_document(
            model_name="task_glm",
            document={
                "model": {
                    "name": "task_glm",
                    "ev_order": ["condition_a", "condition_b"],
                    "derivative_on": ["condition_a"],
                    "nonconvolved": ["condition_a"],
                    "contrasts": [
                        {"name": "dup", "weights": [1]},
                        {"name": "dup", "weights": [0, 1]},
                    ],
                }
            },
        )

        self.assertTrue(any("must not overlap" in error for error in errors))
        self.assertTrue(any("duplicate contrast names" in error for error in errors))
        self.assertTrue(any("must contain exactly 2 values" in error for error in errors))

    def test_validate_requires_exact_string_model_name(self) -> None:
        for name, stem in ((" task_glm ", "task_glm"), (" padded ", " padded "), (1, "1"), (False, "False")):
            with self.subTest(name=name):
                errors = validate_model_document(model_name=stem, document={"model": {"name": name}})
                self.assertTrue(any("model.name" in error for error in errors))

    def test_validate_rejects_filename_name_mismatch(self) -> None:
        errors = validate_model_document(
            model_name="file_name",
            document={
                "model": {
                    "name": "different_name",
                    "ev_order": ["condition_a"],
                    "derivative_on": [],
                    "nonconvolved": [],
                    "contrasts": [{"name": "a", "weights": [1]}],
                }
            },
        )

        self.assertTrue(any("must match the file name" in error for error in errors))

    def test_init_model_document_accepts_space_and_comma_separated_values(self) -> None:
        document = init_model_document(
            name="task_glm",
            options={
                "ev_order": ["condition_a", "condition_b,button_press"],
                "derivative_on": ["condition_a", "condition_b"],
                "nonconvolved": ["button_press"],
                "contrasts": ["condition_a_gt_baseline:1,0,0"],
            },
        )

        self.assertEqual(document["model"]["ev_order"], ["condition_a", "condition_b", "button_press"])
        self.assertEqual(document["model"]["contrasts"][0]["weights"], [1, 0, 0])

    def test_interactive_init_builds_valid_document(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            with mock.patch(
                "builtins.input",
                side_effect=[
                    "condition_a condition_b button_press",
                    "condition_a condition_b",
                    "button_press",
                    "condition_a_gt_baseline:1,0,0",
                    "",
                ],
            ):
                document = interactive_init_model_document(name="task_glm")

        errors = validate_model_document(model_name="task_glm", document=document)
        self.assertEqual(errors, [])

    def test_rename_and_summary_are_user_facing(self) -> None:
        document = {
            "model": {
                "name": "task_glm",
                "ev_order": ["condition_a", "condition_b"],
                "derivative_on": ["condition_a"],
                "nonconvolved": [],
                "contrasts": [{"name": "a_gt_b", "weights": [1, -1]}],
            }
        }

        renamed = rename_model_document(new_name="task_glm_copy", document=document)
        summary = summarize_model_document(model_name="task_glm_copy", document=renamed)

        self.assertEqual(renamed["model"]["name"], "task_glm_copy")
        self.assertIn("FEAT first-level model: task_glm_copy", summary)
        self.assertIn("Contrasts (1): a_gt_b", summary)


if __name__ == "__main__":
    unittest.main()
