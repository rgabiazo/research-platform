from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from research_platform.neuro.localizer_ffx import plan_localizer_fixed_effects


def _document(*, min_complete_runs: int = 1) -> dict[str, object]:
    return {
        "localizer_fixed_effects": {
            "feat_sources": [
                {
                    "name": "localizer-source",
                    "root_ref": "feat-root",
                    "feat_dir_template": "{participant_id}/{session_id}/{task_id}/{run_id}.feat",
                }
            ],
            "contrast_aliases": [
                {"id": "localizer-alpha", "aliases": ["contrast-alpha"]},
            ],
            "runs": [
                {
                    "participant_id": "participant-a",
                    "session_id": "session-a",
                    "task_id": "task-alpha",
                    "run_id": "run-a",
                },
                {
                    "participant_id": "participant-a",
                    "session_id": "session-a",
                    "task_id": "task-alpha",
                    "run_id": "run-b",
                },
            ],
            "outputs": {
                "root_ref": "output-root",
                "output_dir_template": "{participant_id}/{session_id}/{task_id}/{contrast_id}/ffx.feat",
                "work_dir_template": "work/{participant_id}/{session_id}/{task_id}/{contrast_id}",
            },
            "min_complete_runs": min_complete_runs,
        }
    }


def _generic_workflow_document() -> dict[str, object]:
    return {
        "analysis_workflow": {
            "name": "workflow-alpha",
            "runtime_tag": "runtime-alpha",
            "cohort": {
                "subjects": {"include": ["participant-a"]},
                "sessions": ["session-a"],
                "tasks": ["task-alpha"],
                "runs": ["run-a"],
            },
            "output_roots": {
                "runtime_root": {
                    "root_ref": "output-root",
                    "path": "{workflow}/{runtime_tag}",
                }
            },
            "extensions": {
                "mvpa": {
                    "localizer_feat_sources": [
                        {
                            "name": "localizer-source",
                            "root_ref": "feat-root",
                            "feat_dir_template": "{participant_id}/{session_id}/{task_id}/{run_id}.feat",
                        }
                    ],
                    "pe_mapping_aliases": {
                        "localizer-alpha": ["contrast-alpha"],
                    },
                    "localizer_fixed_effects": {
                        "outputs": {
                            "output_dir_template": "{participant_id}/{session_id}/{task_id}/{contrast_id}/ffx.feat",
                            "work_dir_template": "work/{participant_id}/{session_id}/{task_id}/{contrast_id}",
                        }
                    },
                }
            },
        }
    }


def _feat_dir(root: Path, run_id: str) -> Path:
    return root / "participant-a" / "session-a" / "task-alpha" / f"{run_id}.feat"


def _write_feat(
    root: Path,
    run_id: str,
    *,
    design: str = 'set fmri(conname_real.1) "contrast-alpha"\n',
    cope: bool = True,
    varcope: bool = True,
    mask: bool = True,
) -> Path:
    feat_dir = _feat_dir(root, run_id)
    stats_dir = feat_dir / "stats"
    stats_dir.mkdir(parents=True)
    (feat_dir / "design.fsf").write_text(design, encoding="utf-8")
    if cope:
        (stats_dir / "cope1.nii.gz").write_text("synthetic cope\n", encoding="utf-8")
    if varcope:
        (stats_dir / "varcope1.nii.gz").write_text("synthetic varcope\n", encoding="utf-8")
    if mask:
        (feat_dir / "mask.nii.gz").write_text("synthetic mask\n", encoding="utf-8")
    return feat_dir


def _snapshot(root: Path) -> tuple[tuple[str, str, int | None], ...]:
    rows: list[tuple[str, str, int | None]] = []
    for path in sorted(root.rglob("*")):
        kind = "file" if path.is_file() else "dir"
        size = path.stat().st_size if path.is_file() else None
        rows.append((path.relative_to(root).as_posix(), kind, size))
    return tuple(rows)


class LocalizerSelectionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.roots = {"feat-root": self.root, "output-root": self.root / "results"}
        self.a = _write_feat(self.root, "run-a")
        self.b = _write_feat(self.root, "run-b")

    def plan(self, document, **kwargs):
        return plan_localizer_fixed_effects(document, roots=self.roots, **kwargs)

    def invalid(self, document, **kwargs):
        plan = self.plan(document, **kwargs)
        self.assertTrue(plan.errors)
        self.assertFalse(plan.ffx_job_rows)
        self.assertFalse(plan.output_path_rows)
        return plan

    def test_positive_integer_minimum(self):
        for value in (False, True, 1.0, 2.8, -1, 0, "2", "", "many", None):
            with self.subTest(config=value):
                self.invalid(_document(min_complete_runs=value))
            if value is not None:
                with self.subTest(override=value):
                    self.invalid(_document(), min_complete_runs=value)

    def test_request_records_only_effective_inputs_without_opening_images(self):
        doc = _generic_workflow_document()
        workflow = doc["analysis_workflow"]
        workflow["unrelated"] = {"note": "unused"}
        workflow["extensions"]["mvpa"]["localizer_fixed_effects"]["min_complete_runs"] = 3
        read = Path.read_bytes

        def design_only(path):
            self.assertEqual(path.name, "design.fsf")
            return read(path)

        with patch.object(Path, "read_bytes", design_only):
            plan = self.plan(doc, min_complete_runs=1, case_sensitive=False)
        self.assertTrue(plan.valid, plan.errors)
        request = plan.to_dict()["request"]
        self.assertNotIn("unused", json.dumps(request))
        selection = request["document"]["localizer_fixed_effects"]
        self.assertEqual(selection["min_complete_runs"], 1)
        self.assertFalse(selection["case_sensitive"])
        self.assertEqual([r["run_id"] for r in selection["runs"]], ["run-a"])
        self.assertEqual(len(plan.input_revisions), 4)
        self.assertIn("sha256", plan.input_revisions[str(self.a / "design.fsf")])
        image = plan.input_revisions[str(self.a / "stats/cope1.nii.gz")]
        self.assertEqual(set(image), {"dev", "ino", "size", "mtime_ns", "ctime_ns"})

    def test_unused_template_context_is_not_copied_to_plan(self):
        config = _document()["localizer_fixed_effects"]
        config["feat_sources"].append({
            "name": "unused-source", "root_ref": "feat-root",
            "feat_dir_template": "{extra}", "extra": {"note": "unused template data"},
        })
        for row in config["runs"]:
            row["source"] = "localizer-source"
        plan = self.plan(config)
        self.assertTrue(plan.valid, plan.errors)
        self.assertNotIn("unused template data", json.dumps(plan.request))
        self.assertEqual(self.plan(_document(min_complete_runs=3), min_complete_runs=2).min_complete_runs, 2)

    def test_explicit_run_and_source_identity(self):
        for extra in ({"subject": "other"}, {"task": "other"}, {"session": "other"}, {"run": "other"},
                      {"run_id": ""}, {"run_id": False}, {"source": "bad", "source_name": "localizer-source"}):
            doc = _document()
            doc["localizer_fixed_effects"]["runs"][0].update(extra)
            with self.subTest(extra=extra):
                self.invalid(doc)
        for extra in ("run-c", None, {}, {"participant_id": "participant-a"}):
            doc = _document()
            doc["localizer_fixed_effects"]["runs"].append(extra)
            with self.subTest(extra=extra):
                self.invalid(doc)
        for change in ({"id": "other"}, {"participant_id": "other"}, {"path_template": "ignored"},
                       {"mask_path": "other", "mask_file": "mask.nii.gz"}):
            doc = _document()
            doc["localizer_fixed_effects"]["feat_sources"][0].update(change)
            with self.subTest(change=change):
                self.invalid(doc)
        doc = _document()
        runs = doc["localizer_fixed_effects"]["runs"]
        runs.append(dict(runs[0]))
        self.invalid(doc)

    def test_generic_cohort_and_output_keys(self):
        for update in ({"runs": ["run-a", "run-a"]}, {"subjects": ["participant-a", "participant-a"]},
                       {"runs": ["run-a", None]}, {"subjects": {"include": ["participant-a"], "exclude": ["participant-a"]}},
                       {"tasks": ["task-alpha"], "task": "other"}):
            doc = _generic_workflow_document()
            doc["analysis_workflow"]["cohort"].update(update)
            with self.subTest(update=update):
                self.invalid(doc)
        doc = _generic_workflow_document()
        doc["analysis_workflow"]["output_roots"] = {
            "first": {"root_ref": "output-root"}, "second": {"root_ref": "feat-root"},
        }
        self.invalid(doc)

    def test_exclusions_are_explicit_and_matching(self):
        for key in ("exclude", "excluded"):
            doc = _document()
            doc["localizer_fixed_effects"]["runs"][0][key] = True
            with self.subTest(key=key):
                self.invalid(doc)
        for row in ({"selectors": {}}, {"selectors": {"rnu_id": "run-b"}}, {"selectors": {"run": ""}},
                    {"selectors": {"run_id": "run-b"}, "run": "run-a"}, {"run": "other"},
                    {"run": "run-a", "name": "other"}, {"id": "", "run": "run-a"}):
            doc = _document()
            doc["localizer_fixed_effects"]["run_exclusions"] = [{"id": "drop", **row}]
            with self.subTest(row=row):
                self.invalid(doc)
        for exclusions in ([{"run_id": "run-b"}], [{"id": "d", "run": "run-a"}, {"id": "d", "run": "run-b"}]):
            doc = _document()
            doc["localizer_fixed_effects"]["run_exclusions"] = exclusions
            with self.subTest(exclusions=exclusions):
                self.invalid(doc)

    def test_observations_are_distinct_even_via_links(self):
        for relative in ("design.fsf", "mask.nii.gz"):
            (self.b / relative).unlink()
            (self.b / relative).symlink_to(self.a / relative)
        self.assertEqual(self.plan(_document()).status, "ok")
        cope = self.a / "stats/cope1.nii.gz"
        for path in (self.b / "stats/cope1.nii.gz", self.b / "stats/varcope1.nii.gz",
                     self.a / "stats/varcope1.nii.gz", self.b / "mask.nii.gz"):
            for link in (path.hardlink_to, path.symlink_to):
                with self.subTest(path=path, link=link):
                    path.unlink()
                    link(cope)
                    self.invalid(_document())
            path.unlink()
            path.write_text("synthetic")
        for entity in ("participant_id", "session_id", "task_id", "run_id"):
            doc = _document()
            ffx = doc["localizer_fixed_effects"]
            ffx["feat_sources"][0]["feat_dir_template"] = str(self.a.relative_to(self.root))
            ffx["runs"] = [ffx["runs"][0], {**ffx["runs"][0], entity: "other"}]
            with self.subTest(entity=entity):
                self.invalid(doc)

    def test_reserved_input_and_output_trees(self):
        (self.root / "results").mkdir()
        (self.root / "results/link").symlink_to(self.b)
        for pattern in ("/absolute", "../other", "link/out", "work", "{typo}/out", "{run_id}/out"):
            doc = _document()
            doc["localizer_fixed_effects"]["outputs"]["output_dir_template"] = pattern
            with self.subTest(pattern=pattern):
                self.invalid(doc)
        self.roots["output-root"] = self.root
        self.assertTrue(self.plan(_document()).valid)
        doc = _document()
        doc["localizer_fixed_effects"]["outputs"]["work_dir_template"] = str(self.a.relative_to(self.root) / "work")
        self.invalid(doc)

    def test_per_run_contrast_identity_and_consensus(self):
        doc = _document()
        ffx = doc["localizer_fixed_effects"]
        ffx["contrast_aliases"] = {"alpha": ["contrast-alpha", "alternate"]}
        for number in (1, 2):
            for name in ("contrast-alpha", "alternate"):
                (self.b / "design.fsf").write_text(f'set fmri(conname_real.{number}) "{name}"\n')
                for kind in ("cope", "varcope"):
                    (self.b / f"stats/{kind}{number}.nii.gz").write_text("synthetic")
                for field in ("contrast_number", "contrast_name", "cope_number", "varcope_number"):
                    ffx["outputs"]["output_dir_template"] = "out/{" + field + "}"
                    with self.subTest(number=number, name=name, field=field):
                        if (name == "alternate" if field == "contrast_name" else number != 1):
                            self.invalid(doc)
                        else:
                            self.assertTrue(self.plan(doc).valid)
                ffx["outputs"]["output_dir_template"] = "out/{contrast_id}"
                ffx["runs"].reverse()
                with self.subTest(number=number, name=name):
                    plan = self.plan(doc)
                    self.assertTrue(plan.valid, plan.errors)
                    job = plan.ffx_job_rows[0]
                    self.assertEqual(job.contrast_number, 1 if number == 1 else None)
                    self.assertEqual(job.contrast_name, name if name == "contrast-alpha" else None)
                    self.assertTrue(job.cope_inputs[1].endswith(f"/cope{number}.nii.gz"))
                    self.assertTrue(job.varcope_inputs[1].endswith(f"/varcope{number}.nii.gz"))

    def test_two_contrasts_require_distinct_output_and_work_trees(self):
        for folder in (self.a, self.b):
            (folder / "design.fsf").write_text("set fmri(conname_real.2) B\nset fmri(conname_real.1) A\n")
            for kind in ("cope", "varcope"):
                (folder / f"stats/{kind}2.nii.gz").write_text("second synthetic contrast")
        doc = _document()
        ffx = doc["localizer_fixed_effects"]
        ffx["contrast_aliases"] = {"a": "A", "b": "B"}
        plan = self.plan(doc)
        self.assertEqual(len(plan.ffx_job_rows), 2, plan.errors)
        for field in ("work_dir_template", "output_dir_template"):
            original = ffx["outputs"][field]
            ffx["outputs"][field] = "shared"
            self.invalid(doc)
            ffx["outputs"][field] = original
        first = self.a / "stats/varcope1.nii.gz"
        second = self.a / "stats/varcope2.nii.gz"
        second.unlink()
        second.hardlink_to(first)
        self.invalid(doc)

    def test_distinct_subjects_and_implicit_sessions(self):
        doc = _document()
        ffx = doc["localizer_fixed_effects"]
        ffx["feat_sources"][0]["feat_dir_template"] = "{subject}.feat"
        ffx["outputs"] = {"root_ref": "output-root"}
        for name, folder in (("1", self.a), ("01", self.b)):
            (self.root / f"{name}.feat").symlink_to(folder)
        ffx["runs"] = [{"subject": key, "run": "A"} for key in ("01", "1")]
        plan = self.plan(doc)
        self.assertEqual([job.subject_id for job in plan.ffx_job_rows], ["01", "1"], plan.errors)
        self.assertTrue(all(job.run_ids == ("A",) for job in plan.ffx_job_rows))
        ffx["runs"] = [{"subject": "x", "session": "visit", "run": "01"},
                       {"subject": "x", "task": "visit", "run": "1"}]
        ffx["feat_sources"][0]["feat_dir_template"] = "{run_id}.feat"
        plan = self.invalid(doc)
        self.assertTrue(any("job ID" in message for message in plan.errors), plan.errors)

    def test_unknown_or_escaping_input_is_not_used(self):
        doc = _document()
        ffx = doc["localizer_fixed_effects"]
        source = ffx["feat_sources"][0]
        for pattern in ("{subject}/{session}/{task}/{run}.feat/../{run}.feat",
                        "{subject}/{workflow}/{session}/{task}/{run}.feat",
                        "/{subject}/{session}/{task}/{run}.feat"):
            with self.subTest(pattern=pattern):
                source["feat_dir_template"] = pattern
                self.invalid(doc)
        outside = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        for name in ("design.fsf", "mask.nii.gz", "stats/cope1.nii.gz", "stats/varcope1.nii.gz"):
            path = self.a / name
            moved = outside / path.name
            path.rename(moved)
            path.symlink_to(moved)
            with self.subTest(name=name):
                self.invalid(_document())
            path.unlink()
            moved.rename(path)

    def test_destination_aliases_and_mixed_selectors(self):
        doc = _document()
        for key, declaration in (("runs", ["run-a"]), ("exclude", ["run-b"])):
            with self.subTest(key=key):
                self.invalid({**doc, key: declaration})
        plan = self.plan(doc)
        target = Path(plan.ffx_job_rows[0].work_dir) / "design.mat"
        target.parent.mkdir(parents=True)
        target.hardlink_to(self.a / "stats/cope1.nii.gz")
        self.invalid(doc)
        target.unlink()
        target.symlink_to(self.root / "absent")
        self.invalid(doc)

    def test_excluded_run_tree_remains_an_input(self):
        self.roots["output-root"] = self.root
        doc = _document()
        ffx = doc["localizer_fixed_effects"]
        ffx["run_exclusions"] = [{"id": "skip", "selectors": {"run": "run-b"}, "reason": "independent check"}]
        (self.b / "design.fsf").unlink()
        plan = self.plan(doc)
        self.assertTrue(plan.valid, plan.errors)
        self.assertEqual(plan.excluded_run_rows[0].reason, "independent check")
        ffx["outputs"]["work_dir_template"] = str(self.b.relative_to(self.root) / "work")
        self.invalid(doc)

    def test_excluded_tree_or_estimate_must_not_contribute(self):
        doc = _document()
        ffx = doc["localizer_fixed_effects"]
        ffx["run_exclusions"] = [{"id": "skip", "run": "run-b"}]
        source = ffx["feat_sources"][0]
        template = source["feat_dir_template"]
        for reverse in (False, True):
            ffx["runs"].reverse()
            source["feat_dir_template"] = str(self.b.relative_to(self.root))
            with self.subTest(reverse=reverse, role="static"), patch.object(
                Path, "read_text", side_effect=AssertionError("read excluded design")
            ):
                self.invalid(doc)
            source["feat_dir_template"] = template
            original = self.a.with_suffix(".original")
            self.a.rename(original)
            self.a.symlink_to(self.b)
            with self.subTest(reverse=reverse, role="directory"):
                self.invalid(doc)
            self.a.unlink()
            original.rename(self.a)
            for name in ("cope1.nii.gz", "VARCOPE9.NII"):
                excluded = self.b / "stats" / name
                excluded.write_text("excluded")
                for field in ("cope1", "varcope1"):
                    active = self.a / f"stats/{field}.nii.gz"
                    for link in (active.symlink_to, active.hardlink_to):
                        active.unlink()
                        link(excluded)
                        with self.subTest(name=name, field=field, link=link, reverse=reverse):
                            self.invalid(doc)
                    active.unlink()
                    active.write_text("synthetic")
        for name in ("design.fsf", "mask.nii.gz"):
            (self.b / name).unlink()
            (self.b / name).symlink_to(self.a / name)
        self.assertTrue(self.plan(doc).valid)

    def test_reserve_links_on_excluded_and_unselected_files(self):
        doc = _document()
        doc["localizer_fixed_effects"]["run_exclusions"] = [{"id": "skip", "run": "run-b"}]
        target = Path(self.plan(doc).ffx_job_rows[0].output_dir) / "stats/cope1.nii.gz"
        for parent, field in ((self.a, "stats/cope99.nii.gz"), (self.b, "stats/cope1.nii.gz"),
                              (self.b, "mask.nii.gz"), (self.b, "design.fsf")):
            link = parent / field
            link.unlink(missing_ok=True)
            link.symlink_to(target)
            with self.subTest(parent=parent, field=field):
                self.invalid(doc)
            link.unlink()
        self.assertTrue(self.plan(doc).valid)
        outside = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        stats = self.b / "stats"
        stats.rename(self.b / "other")
        stats.symlink_to(outside)
        self.invalid(doc)

    def test_mixed_direct_fields_and_section_aliases(self):
        for key, value in (("min_complete_runs", 3), ("outputs", {"root_ref": "other"}),
                           ("feat_sources", []), ("contrast_aliases", {"other": ["wrong"]})):
            with self.subTest(key=key):
                self.invalid({**_document(), key: value})
        for minimum in (True, 1.0):
            doc = _document()
            doc["localizer_ffx"] = {**doc["localizer_fixed_effects"], "min_complete_runs": minimum}
            with self.subTest(minimum=minimum):
                self.invalid(doc)
        doc = _generic_workflow_document()
        doc["analysis_workflow"]["min_complete_runs"] = 2
        self.invalid(doc)
        self.assertTrue(self.plan(_document()["localizer_fixed_effects"], min_complete_runs=2).valid)

    def test_source_and_run_rows_reject_misplaced_selection_settings(self):
        doc = _document()
        ffx = doc["localizer_fixed_effects"]
        source = ffx["feat_sources"][0]
        source.update(assay="task-alpha", id=source["name"], description="example source")
        source["feat_dir_template"] = "{participant_id}/{session_id}/{assay}/{run_id}.{suffix}"
        for run in ffx["runs"]:
            run.update(suffix="feat", run=run["run_id"], note="example observation")
        self.assertTrue(self.plan(doc).valid)
        for section in ("feat_sources", "runs"):
            row = ffx[section][0]
            for key in (
                "selector", "selectors", "cohort", "runs", "session_ids", "tasks", "subjects",
                "participants", "sessions", "run_inventory", "localizer_runs", "run_exclusions",
                "excluded_runs", "exclusions", "exclude", "excluded", "min_complete_runs",
                "case_sensitive", "contrast_aliases", "contrasts", "localizer_contrasts", "pe_mapping_aliases",
            ):
                row[key] = 3 if key == "min_complete_runs" else {"run_id": "other"}
                with self.subTest(section=section, key=key):
                    plan = self.invalid(doc)
                    self.assertIn("localizer_fixed_effects", plan.errors[0])
                    self.assertIn(key, plan.errors[0])
                del row[key]


class LocalizerFfxPlanTests(unittest.TestCase):
    def test_localizer_contrast_aliases_take_priority_over_legacy_pe_fallback(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve(strict=True)
        _write_feat(root, "run-a")
        doc = _generic_workflow_document()
        mvpa = doc["analysis_workflow"]["extensions"]["mvpa"]
        mvpa["pe_mapping_aliases"] = {"mvpa-light": "contrast-beta"}
        ffx = mvpa["localizer_fixed_effects"]
        ffx["contrast_aliases"] = {"localizer-alpha": ["contrast-alpha"]}
        roots = {"feat-root": root, "output-root": root / "out"}
        plan = plan_localizer_fixed_effects(doc, roots=roots)
        self.assertEqual(plan.status, "ok", plan.errors)
        self.assertEqual(plan.inventory_rows[0].contrast_id, "localizer-alpha")
        ffx["contrasts"] = {"other": "contrast-beta"}
        self.assertEqual(plan_localizer_fixed_effects(doc, roots=roots).status, "error")

    def test_invalid_contrast_selectors_cannot_be_simplified_to_one_valid_selector(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for run in ("run-a", "run-b"):
            _write_feat(root, run, design="set fmri(conname_real.1) X\nset fmri(conname_real.2) Y")
        for row in (
            {"name": "other"}, {"contrast_name": "X", "fsl_contrast_name": "Y"},
            {"aliases": ["X", "Y"]}, {"aliases": [False, "X"]}, {"cope_number": 1},
            {"selector": {"contrast_index": 1}}, {"names": "Y"}, {"con_name": "Y"},
        ):
            doc = _document()
            doc["localizer_fixed_effects"]["contrast_aliases"] = [{"id": "a", "aliases": "X", **row}]
            with self.subTest(row=row):
                plan = plan_localizer_fixed_effects(doc, roots={"feat-root": root, "output-root": root / "out"})
                self.assertEqual(plan.status, "error")
        doc["localizer_fixed_effects"]["contrast_aliases"] = {"a": "X"}
        doc["localizer_fixed_effects"]["case_sensitive"] = "false"
        plan = plan_localizer_fixed_effects(doc, roots={"feat-root": root, "output-root": root / "out"})
        self.assertEqual(plan.status, "error")

    def test_complete_run_inventory_plans_subject_level_ffx_job(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            feat_root = root / "feat root with spaces"
            output_root = root / "output root with spaces"
            _write_feat(feat_root, "run-a")
            _write_feat(feat_root, "run-b")
            before = _snapshot(root)

            plan = plan_localizer_fixed_effects(
                _document(),
                roots={"feat-root": feat_root, "output-root": output_root},
            )
            after = _snapshot(root)

        payload = plan.to_dict()
        self.assertEqual(plan.status, "ok")
        self.assertFalse(plan.executed)
        self.assertTrue(payload["plan_only"])
        self.assertEqual(len(plan.inventory_rows), 2)
        self.assertTrue(all(row.complete for row in plan.inventory_rows))
        self.assertEqual(len(plan.ffx_job_rows), 1)
        self.assertEqual(plan.ffx_job_rows[0].complete_run_count, 2)
        self.assertEqual(plan.ffx_job_rows[0].run_ids, ("run-a", "run-b"))
        self.assertEqual(before, after)
        json.dumps(payload, allow_nan=False, sort_keys=True)

    def test_raw_generic_analysis_workflow_document_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            feat_root = root / "feat"
            output_root = root / "output"
            _write_feat(feat_root, "run-a")

            plan = plan_localizer_fixed_effects(
                _generic_workflow_document(),
                roots={"feat-root": feat_root, "output-root": output_root},
            )

        self.assertEqual(plan.status, "ok")
        self.assertEqual(len(plan.inventory_rows), 1)
        self.assertIn("workflow-alpha/runtime-alpha", plan.ffx_job_rows[0].output_dir)

    def test_missing_feat_directory_records_missing_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            plan = plan_localizer_fixed_effects(
                _document(),
                roots={"feat-root": root / "feat", "output-root": root / "output"},
            )

        self.assertEqual(plan.status, "error")
        self.assertTrue(any(row.input_kind == "feat_dir" for row in plan.missing_input_rows))
        self.assertFalse(plan.ffx_job_rows)

    def test_missing_design_fsf_records_missing_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            feat_root = root / "feat"
            (_feat_dir(feat_root, "run-a") / "stats").mkdir(parents=True)
            _write_feat(feat_root, "run-b")

            plan = plan_localizer_fixed_effects(
                _document(),
                roots={"feat-root": feat_root, "output-root": root / "output"},
            )

        self.assertEqual(plan.status, "error")
        self.assertTrue(any(row.input_kind == "design_fsf" for row in plan.missing_input_rows))

    def test_missing_cope_file_records_missing_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            feat_root = root / "feat"
            _write_feat(feat_root, "run-a", cope=False)
            _write_feat(feat_root, "run-b")

            plan = plan_localizer_fixed_effects(
                _document(),
                roots={"feat-root": feat_root, "output-root": root / "output"},
            )

        self.assertEqual(plan.status, "error")
        self.assertTrue(any(row.input_kind == "cope" for row in plan.missing_input_rows))

    def test_missing_varcope_file_records_missing_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            feat_root = root / "feat"
            _write_feat(feat_root, "run-a", varcope=False)
            _write_feat(feat_root, "run-b")

            plan = plan_localizer_fixed_effects(
                _document(),
                roots={"feat-root": feat_root, "output-root": root / "output"},
            )

        self.assertEqual(plan.status, "error")
        self.assertTrue(any(row.input_kind == "varcope" for row in plan.missing_input_rows))

    def test_missing_mask_file_records_missing_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            feat_root = root / "feat"
            _write_feat(feat_root, "run-a", mask=False)
            _write_feat(feat_root, "run-b")

            plan = plan_localizer_fixed_effects(
                _document(),
                roots={"feat-root": feat_root, "output-root": root / "output"},
            )

        self.assertEqual(plan.status, "error")
        self.assertTrue(any(row.input_kind == "mask" for row in plan.missing_input_rows))

    def test_missing_root_ref_records_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            plan = plan_localizer_fixed_effects(
                _document(),
                roots={"output-root": root / "output"},
            )

        self.assertEqual(plan.status, "error")
        self.assertTrue(any(row.input_kind == "root_ref" and row.root_ref == "feat-root" for row in plan.missing_input_rows))

    def test_missing_contrast_alias_records_missing_input(self) -> None:
        document = _document()
        localizer = document["localizer_fixed_effects"]  # type: ignore[index]
        localizer["contrast_aliases"] = [{"id": "localizer-missing", "aliases": ["contrast-missing"]}]  # type: ignore[index]
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            feat_root = root / "feat"
            _write_feat(feat_root, "run-a")
            _write_feat(feat_root, "run-b")

            plan = plan_localizer_fixed_effects(
                document,
                roots={"feat-root": feat_root, "output-root": root / "output"},
            )

        self.assertEqual(plan.status, "error")
        self.assertTrue(any(row.input_kind == "contrast_alias" for row in plan.missing_input_rows))
        self.assertTrue(any("No contrast name match" in error for error in plan.errors))

    def test_ambiguous_contrast_alias_records_missing_input(self) -> None:
        design = textwrap.dedent(
            """
            set fmri(conname_real.1) "contrast-alpha"
            set fmri(conname_real.2) "contrast-alpha"
            """
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            feat_root = root / "feat"
            _write_feat(feat_root, "run-a", design=design)
            _write_feat(feat_root, "run-b", design=design)

            plan = plan_localizer_fixed_effects(
                _document(),
                roots={"feat-root": feat_root, "output-root": root / "output"},
            )

        self.assertEqual(plan.status, "error")
        self.assertTrue(any("ambiguous" in error for error in plan.errors))
        self.assertTrue(any(row.input_kind == "contrast_alias" for row in plan.missing_input_rows))

    def test_explicit_run_exclusion_is_not_used_as_ffx_input(self) -> None:
        document = _document()
        localizer = document["localizer_fixed_effects"]  # type: ignore[index]
        localizer["run_exclusions"] = [  # type: ignore[index]
            {
                "id": "exclude-run-b",
                "reason": "synthetic exclusion",
                "selectors": {"run_id": "run-b"},
            }
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            feat_root = root / "feat"
            run_a = _write_feat(feat_root, "run-a")
            run_b = _write_feat(feat_root, "run-b")

            plan = plan_localizer_fixed_effects(
                document,
                roots={"feat-root": feat_root, "output-root": root / "output"},
            )

        self.assertEqual(plan.status, "ok")
        self.assertEqual(len(plan.excluded_run_rows), 1)
        self.assertEqual(plan.excluded_run_rows[0].run_id, "run-b")
        self.assertEqual(plan.ffx_job_rows[0].run_ids, ("run-a",))
        self.assertIn(str((run_a / "stats" / "cope1.nii.gz").resolve()), plan.ffx_job_rows[0].commands[0])
        self.assertNotIn(str((run_b / "stats" / "cope1.nii.gz").resolve()), plan.ffx_job_rows[0].commands[0])

    def test_insufficient_complete_runs_records_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            feat_root = root / "feat"
            _write_feat(feat_root, "run-a")

            plan = plan_localizer_fixed_effects(
                _document(min_complete_runs=2),
                roots={"feat-root": feat_root, "output-root": root / "output"},
            )

        self.assertEqual(plan.status, "error")
        self.assertTrue(any(row.input_kind == "insufficient_complete_runs" for row in plan.missing_input_rows))
        self.assertFalse(plan.ffx_job_rows)

    def test_planned_output_paths_include_expected_fixed_effects_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            feat_root = root / "feat"
            _write_feat(feat_root, "run-a")
            _write_feat(feat_root, "run-b")

            plan = plan_localizer_fixed_effects(
                _document(),
                roots={"feat-root": feat_root, "output-root": root / "output"},
            )

        kinds = {row.path_kind for row in plan.output_path_rows}
        self.assertEqual(
            kinds,
            {
                "design_file",
                "cov_split_file",
                "merged_cope",
                "merged_varcope",
                "output_cope",
                "output_dir",
                "output_mask",
                "output_varcope",
                "t_contrast_file",
                "work_dir",
            },
        )
        output_paths = {row.path_kind: row.path for row in plan.output_path_rows}
        self.assertTrue(output_paths["output_cope"].endswith("stats/cope1.nii.gz"))
        self.assertTrue(output_paths["output_varcope"].endswith("stats/varcope1.nii.gz"))
        self.assertTrue(output_paths["output_mask"].endswith("mask.nii.gz"))

    def test_shell_safe_command_vectors_keep_paths_with_spaces_single_argv_elements(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            feat_root = root / "feat root with spaces"
            output_root = root / "output root with spaces"
            run_a = _write_feat(feat_root, "run-a")
            _write_feat(feat_root, "run-b")

            plan = plan_localizer_fixed_effects(
                _document(),
                roots={"feat-root": feat_root, "output-root": output_root},
            )

        commands = plan.ffx_job_rows[0].commands
        cope_path = str((run_a / "stats" / "cope1.nii.gz").resolve())
        self.assertIsInstance(commands[0], tuple)
        self.assertEqual(commands[0][0:2], ("fslmerge", "-t"))
        self.assertIn(cope_path, commands[0])
        self.assertTrue(any(arg == "--runmode=fe" for arg in commands[2]))
        self.assertTrue(any(arg.startswith("--cope=") and "output root with spaces" in arg for arg in commands[2]))

    def test_plan_module_imports_no_forbidden_packages(self) -> None:
        script = textwrap.dedent(
            """
            import builtins
            import sys
            from pathlib import Path

            sys.path.insert(0, str(Path("packages/research-neuro/src").resolve()))
            forbidden = {
                "fsl",
                "fslpy",
                "nibabel",
                "nilearn",
                "rsatoolbox",
                "numpy",
                "pandas",
                "polars",
                "scipy",
                "mvpa2",
                "sklearn",
                "research_platform.core",
                "research_platform.bids",
                "research_platform.analysis",
                "research_platform.viz",
                "research_platform.ml",
                "pipelines",
                "ops",
            }
            real_import = builtins.__import__

            def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
                if name in forbidden or any(name.startswith(prefix + ".") for prefix in forbidden):
                    raise RuntimeError(f"forbidden import: {name}")
                return real_import(name, globals, locals, fromlist, level)

            builtins.__import__ = guarded_import
            import research_platform.neuro.localizer_ffx  # noqa: F401
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=WORKSPACE_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
