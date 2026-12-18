from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from research_platform.neuro.localizer_ffx import plan_localizer_fixed_effects
from research_platform.neuro.roi_handoff import inventory_completed_subject_ffx_outputs, plan_loso_roi_handoff
from research_platform.neuro.localizer_ffx_execution import (
    execute_localizer_fixed_effects_plan,
    select_executable_localizer_ffx_jobs,
    validate_localizer_fixed_effects_execution_plan,
)


def _document() -> dict[str, object]:
    return {
        "localizer_fixed_effects": {
            "feat_sources": [
                {
                    "name": "localizer-source",
                    "root_ref": "feat-root",
                    "feat_dir_template": "{participant_id}/{session_id}/{task_id}/{run_id}.feat",
                }
            ],
            "contrast_aliases": [{"id": "localizer-alpha", "aliases": ["contrast-alpha"]}],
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
        }
    }


def _feat_dir(root: Path, run_id: str, session_id: str = "session-a") -> Path:
    return root / "participant-a" / session_id / "task-alpha" / f"{run_id}.feat"


def _image(path, data, *, dtype=np.float32, affine=None, unit="mm"):
    values = np.array(data, dtype=dtype)
    if values.ndim == 1:
        values = values.reshape(2, 2, 1)
    image = nib.Nifti1Image(values, np.eye(4) if affine is None else affine, dtype=dtype)
    image.header.set_xyzt_units(unit)
    nib.save(image, path)


def _write_feat(root: Path, run_id: str, session_id: str = "session-a") -> Path:
    feat_dir = _feat_dir(root, run_id, session_id)
    stats_dir = feat_dir / "stats"
    stats_dir.mkdir(parents=True)
    (feat_dir / "design.fsf").write_text('set fmri(conname_real.1) "contrast-alpha"\n', encoding="utf-8")
    _image(stats_dir / "cope1.nii.gz", [1, 2, 0, 0] if run_id == "run-a" else [9, 7, 0, 0])
    _image(stats_dir / "varcope1.nii.gz", [1, 4, 0, 0] if run_id == "run-a" else [3, 1, 0, 0])
    _image(feat_dir / "mask.nii.gz", [1, 1, 0, 0])
    return feat_dir


def _plan(root: Path, *, spaces: bool = False):
    feat_root = root / ("feat root with spaces" if spaces else "feat")
    output_root = root / ("output root with spaces" if spaces else "output")
    _write_feat(feat_root, "run-a")
    _write_feat(feat_root, "run-b")
    return plan_localizer_fixed_effects(
        _document(),
        roots={"feat-root": feat_root, "output-root": output_root},
    )


def _snapshot(root: Path) -> tuple[tuple[str, str, int | None], ...]:
    rows: list[tuple[str, str, int | None]] = []
    for path in sorted(root.rglob("*")):
        kind = "file" if path.is_file() else "dir"
        size = path.stat().st_size if path.is_file() else None
        rows.append((path.relative_to(root).as_posix(), kind, size))
    return tuple(rows)


def _path_by_kind(plan: object, kind: str) -> Path:
    for row in plan.output_path_rows:
        if row.path_kind == kind:
            return Path(row.path)
    raise AssertionError(f"No planned path kind {kind!r}")


class FakeRunner:
    def __init__(
        self,
        *,
        fail_at: int | None = None,
        fail_returncode: int = 17,
        write_expected_outputs: bool = True,
    ) -> None:
        self.fail_at = fail_at
        self.fail_returncode = fail_returncode
        self.write_expected_outputs = write_expected_outputs
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        self.assert_argv(argv)
        command_index = len(self.calls)
        self.calls.append(list(argv))
        if self.fail_at == command_index:
            return subprocess.CompletedProcess(argv, self.fail_returncode, stdout="failed stdout", stderr="failed stderr")
        if argv[0] == "fslmerge":
            output_path = Path(argv[2])
            output_path.parent.mkdir(parents=True, exist_ok=True)
            _image(output_path, np.stack([nib.load(p).get_fdata() for p in argv[3:]], axis=3))
        if argv[0] == "flameo" and self.write_expected_outputs:
            stats_dir = _flag_path(argv, "--ld")
            stats_dir.mkdir(parents=True, exist_ok=True)
            mask = nib.load(_flag_path(argv, "--mask")).get_fdata() == 1
            estimates = nib.load(_flag_path(argv, "--cope")).get_fdata()[mask]
            variances = nib.load(_flag_path(argv, "--vc")).get_fdata()[mask]
            for flag in ("--dm", "--cs"):
                rows = _flag_path(argv, flag).read_text().split("/Matrix")[1].split()
                if rows != ["1"] * estimates.shape[1]:
                    raise AssertionError("Expected one intercept and one group for every volume.")
            cope = np.zeros(mask.shape)
            varcope = np.zeros(mask.shape)
            varcope[mask] = 1 / np.sum(1 / variances, axis=1)
            cope[mask] = np.sum(estimates / variances, axis=1) * varcope[mask]
            _image(stats_dir / "cope1.nii.gz", cope)
            _image(stats_dir / "varcope1.nii.gz", varcope)
        return subprocess.CompletedProcess(argv, 0, stdout="ok stdout", stderr="")

    @staticmethod
    def assert_argv(argv: object) -> None:
        if not isinstance(argv, list):
            raise AssertionError("runner received a non-list argv")
        if any(not isinstance(part, str) for part in argv):
            raise AssertionError("runner received non-string argv element")


def _flag_path(argv: list[str], name: str) -> Path:
    prefix = f"{name}="
    for arg in argv:
        if arg.startswith(prefix):
            return Path(arg.split("=", 1)[1])
    raise AssertionError(f"Missing {name}= flag")


class LocalizerFfxReplayTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.roots = {"feat-root": self.root / "feat", "output-root": self.root / "output"}
        self.document = _document()
        config = self.document["localizer_fixed_effects"]
        config["runs"] = [
            dict(row, session_id=session)
            for session in ("session-b", "session-a") for row in reversed(config["runs"])
        ]
        for row in config["runs"]:
            run = row["run_id"]
            feat = _write_feat(self.roots["feat-root"], run, row["session_id"])
            if run == "run-b":
                (feat / "design.fsf").write_text(
                    'set fmri(conname_real.1) "other"\nset fmri(conname_real.2) "contrast-alpha"\n'
                )
                for kind in ("cope", "varcope"):
                    (feat / f"stats/{kind}1.nii.gz").rename(feat / f"stats/{kind}2.nii.gz")
                    _image(feat / f"stats/{kind}1.nii.gz", [99, 89, 0, 0])
        self.plan = plan_localizer_fixed_effects(self.document, roots=self.roots, min_complete_runs=2)
        self.assertTrue(self.plan.valid, self.plan.errors)
        self.payload = json.loads(json.dumps(self.plan.to_dict(), sort_keys=True))
        self.second = self.plan.inventory_rows[0]

    def test_verified_jobs_allow_omitted_session_or_task(self):
        for omit in (("session_id",), ("task_id",), ("session_id", "task_id")):
            document = _document()
            config = document["localizer_fixed_effects"]
            source = config["feat_sources"][0]
            source["feat_dir_template"] = "{participant_id}/session-a/task-alpha/{run_id}.feat"
            for run in config["runs"]:
                for field in omit:
                    del run[field]
            config["outputs"].update(output_dir_template="result", work_dir_template="work")
            with self.subTest(omit=omit):
                plan = plan_localizer_fixed_effects(document, roots=self.roots)
                result = execute_localizer_fixed_effects_plan(plan, runner=FakeRunner(), overwrite=True)
                self.assertEqual(result["status"], "ok", result["errors"])
                for options in ({}, {"execution_result": result, "require_verified_execution": True}):
                    rows = inventory_completed_subject_ffx_outputs(plan, **options)
                    self.assertEqual(len(rows), 1)
                    self.assertTrue(rows[0].complete, rows[0].errors)
                    for field in omit:
                        self.assertIsNone(getattr(rows[0], field))

    def test_no_job_can_claim_a_source_or_other_jobs_staging_and_product_paths(self):
        result = execute_localizer_fixed_effects_plan(self.plan, runner=FakeRunner())
        first, other = result["completed_job_rows"]
        source = self.payload["ffx_job_rows"][0]
        for target in (
            source["mask_path"], other["staged_paths"]["output_mask"], other["committed_paths"]["output_mask"],
            source["cope_inputs"][0], other["staged_paths"]["output_cope"], other["committed_paths"]["output_cope"],
        ):
            changed = json.loads(json.dumps(result))
            completed = changed["completed_job_rows"][0]
            roles = ("output_mask",) if target.endswith("mask.nii.gz") else ("output_cope", "output_varcope")
            for role in roles:
                name = Path(first["staged_paths"][role]).name
                new_path = str(Path(target).with_name(name))
                completed["staged_paths"][role] = new_path
                for row in completed["expected_outputs"] + changed["expected_output_check_rows"]:
                    if row["job_id"] == first["job_id"] and row["path_kind"] == role:
                        row["staged_path"] = new_path
            if "output_cope" in roles:
                changed["command_records"][2]["argv"][-1] = f"--ld={Path(target).parent}"
            with self.subTest(target=target):
                rows = inventory_completed_subject_ffx_outputs(self.plan, execution_result=changed)
                self.assertTrue(rows)
                self.assertTrue(all(not row.complete and row.errors for row in rows))

    def test_staged_work_paths_cannot_claim_a_source_tree(self):
        feat = Path(self.plan.inventory_rows[-1].feat_dir)
        source = feat.with_name("resolved")
        feat.rename(source)
        feat.symlink_to(source, target_is_directory=True)
        plan = plan_localizer_fixed_effects(self.document, roots=self.roots)
        result = execute_localizer_fixed_effects_plan(plan, runner=FakeRunner())
        self.assertEqual(result["status"], "ok", result["errors"])
        job = result["completed_job_rows"][0]
        for role in ("merged_cope", "design_file", "cov_split_file", "t_contrast_file"):
            old = job["staged_paths"][role]
            new = str(source / "nested" / Path(old).name)
            job["staged_paths"][role] = new
            for command in result["command_records"]:
                command["argv"] = [token.replace(old, new) for token in command["argv"]]
        rows = inventory_completed_subject_ffx_outputs(plan, execution_result=result)
        self.assertTrue(rows)
        self.assertTrue(all(not row.complete and row.errors for row in rows))

    def test_provenance_record_and_missing_write_warning_are_job_specific(self):
        result = execute_localizer_fixed_effects_plan(self.plan, runner=FakeRunner())
        first, second = result["provenance_rows"]
        for mutate in (
            lambda r: r["provenance_rows"][0].update(path=str(Path(first["work_dir"]) / "design.mat")),
            lambda r: r["provenance_rows"][0].update(errors=["error"]),
            lambda r: r.update(status="warning", warnings=[" "]),
            lambda r: r.update(status="warning", warnings=["staging cleanup"], provenance_rows=[second]),
            lambda r: r.update(status="warning", provenance_rows=[second], warnings=[
                "Could not write execution record for " + second["job_id"] + ": full",
            ]),
        ):
            changed = json.loads(json.dumps(result))
            mutate(changed)
            with self.subTest(line=mutate.__code__.co_firstlineno):
                rows = inventory_completed_subject_ffx_outputs(self.plan, execution_result=changed)
                self.assertTrue(rows)
                self.assertTrue(all(not row.complete and row.errors for row in rows))

    def test_executor_receipt_verifies_consumed_files_without_source_tree(self):
        result = execute_localizer_fixed_effects_plan(self.plan, runner=FakeRunner())
        self.assertEqual(result["plan_sha256"], self.payload["plan_sha256"])
        for row in result["expected_output_check_rows"]:
            self.assertEqual(row["sha256"], sha256(Path(row["path"]).read_bytes()).hexdigest())
        for row in result["provenance_rows"]:
            record = json.loads(Path(row["path"]).read_text())
            self.assertEqual(record["plan_sha256"], result["plan_sha256"])
            self.assertEqual(len(record["outcome"]["committed_paths"]), 8)
        self.roots["feat-root"].rename(self.root / "no-longer-mounted")
        result = json.loads(json.dumps(result, sort_keys=True))
        for key in ("execution_attempt_rows", "completed_job_rows", "command_records", "expected_output_check_rows"):
            result[key].reverse()
        for row in result["completed_job_rows"]:
            row["expected_outputs"].reverse()
        path = Path(result["expected_output_check_rows"][0]["path"])
        path.touch()
        roi_set = {
            "name": "example", "backend": "fsl_flame1", "subjects": ["participant-a"], "model": "localizer",
            "sessions": ["session-a", "session-b"], "task": "task-alpha", "space": "example",
            "fixed_effects_inputs": {
                "root_ref": "output-root", "cope_dir": "{subject_id}/{session_id}/{task_id}/{contrast_id}/ffx.feat",
                "cope_image": "stats/cope1.nii.gz", "varcope_image": "stats/varcope1.nii.gz", "mask_image": "mask.nii.gz",
            },
            "contrasts": [{"id": "localizer-alpha", "cope_number": 1}],
            "rois": [{"label": "example", "family": "loso_group_map", "contrast": "localizer-alpha"}],
        }
        options = dict(
            localizer_ffx_plan=self.payload, localizer_ffx_execution_result=result,
            require_verified_execution=True, check_filesystem=False, preview_existing_roi_build=False,
            roots={"output-root": self.roots["output-root"]}, roi_set_document={"roi_set": roi_set},
        )
        handoff = plan_loso_roi_handoff(**options)
        self.assertTrue(handoff.valid, handoff.errors)
        self.assertEqual(handoff.source_spec.completion_check, "verified_execution")
        self.assertEqual(len(handoff.handoff_rows), 2)
        self.assertEqual([row.status for row in handoff.fixed_effects_input_mapping_rows], ["matched", "matched"])
        _image(path, [3, 4, 0, 0])
        changed = plan_loso_roi_handoff(**options)
        self.assertFalse(changed.valid)
        self.assertIn("sha256", str(changed.errors).lower())
        self.assertFalse(changed.handoff_rows)

    def test_inconsistent_execution_receipt_cannot_mark_jobs_complete(self):
        result = execute_localizer_fixed_effects_plan(self.plan, runner=FakeRunner())
        for mutate in (
            lambda r: r.update(plan_sha256="abc"),
            lambda r: r["validation"].update(valid=False),
            lambda r: r.update(executed=1),
            lambda r: r.update(selected_job_count=True),
            lambda r: r["execution_attempt_rows"].pop(),
            lambda r: r["execution_attempt_rows"].append(r["execution_attempt_rows"][0]),
            lambda r: r["command_records"].pop(),
            lambda r: r["command_records"][0].update(returncode=False),
            lambda r: r["command_records"][1].update(returncode=23),
            lambda r: r["command_records"][2].update(status="failed"),
            lambda r: r["command_records"][0]["argv"].reverse(),
            lambda r: r["command_records"][2]["argv"].__setitem__(-2, "--runmode=flame1"),
            lambda r: r["command_records"][0]["planned_argv"].reverse(),
            lambda r: r["provenance_rows"][0].update(job_id="unknown"),
            lambda r: r.update(provenance_rows=[]),
            lambda r: r.update(subject_id="other"),
            lambda r: r["completed_job_rows"][0]["committed_paths"].update(output_cope="wrong"),
            lambda r: r["completed_job_rows"][0]["expected_outputs"][0].update(published=False),
            lambda r: r["expected_output_check_rows"][0].update(path="other.nii.gz"),
            lambda r: r.pop("validation"),
        ):
            changed = json.loads(json.dumps(result))
            mutate(changed)
            with self.subTest(line=mutate.__code__.co_firstlineno):
                rows = inventory_completed_subject_ffx_outputs(self.plan, execution_result=changed)
                self.assertFalse(any(row.complete for row in rows))

    def assert_rejected(self, payload):
        runner = FakeRunner()
        self.assertFalse(validate_localizer_fixed_effects_execution_plan(payload)["valid"])
        self.assertEqual(select_executable_localizer_ffx_jobs(payload), [])
        result = execute_localizer_fixed_effects_plan(payload, runner=runner, missing_input_policy="skip")
        self.assertEqual(result["status"], "error")
        self.assertIn("regenerate", str(result["errors"]).lower())
        self.assertFalse(result["executed"])
        self.assertFalse(self.roots["output-root"].exists())
        self.assertFalse(runner.calls)

    def reseal(self, payload):
        payload.pop("plan_sha256")
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        payload["plan_sha256"] = sha256(canonical.encode()).hexdigest()

    def test_tuple_rows_report_regenerated_job_and_output_counts(self):
        for key in ("ffx_job_rows", "output_path_rows"):
            self.payload[key] = tuple(self.payload[key])
        report = validate_localizer_fixed_effects_execution_plan(self.payload)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["job_count"], len(select_executable_localizer_ffx_jobs(self.payload)))
        self.assertEqual(report["output_path_count"], len(self.plan.output_path_rows))

    def test_replay_uses_run_specific_indices_in_saved_order(self):
        for plan in (self.plan, self.payload):
            validation = validate_localizer_fixed_effects_execution_plan(plan)
            self.assertTrue(validation["valid"], validation)
            self.assertEqual(select_executable_localizer_ffx_jobs(plan), self.payload["ffx_job_rows"])
        runner = FakeRunner()
        result = execute_localizer_fixed_effects_plan(self.payload, runner=runner)
        self.assertEqual(result["status"], "ok", result["errors"])
        for row in self.plan.output_path_rows:
            if row.path_kind == "output_cope":
                np.testing.assert_allclose(nib.load(row.path).get_fdata().ravel()[:2], [3, 6])
        for offset in (0, 3):
            for index, kind in enumerate(("cope", "varcope")):
                self.assertEqual([Path(p).name for p in runner.calls[offset + index][3:]],
                                 [f"{kind}1.nii.gz", f"{kind}2.nii.gz"])

    def test_preflight_every_visit_before_invocation(self):
        def no_dispatch(plan):
            runner = FakeRunner()
            result = execute_localizer_fixed_effects_plan(plan, runner=runner)
            self.assertEqual(result["status"], "error")
            self.assertFalse(result["executed"])
            self.assertFalse(runner.calls)

        output = Path(self.plan.output_path_rows[-1].path)
        output.parent.mkdir(parents=True)
        output.touch()
        no_dispatch(self.plan)
        output.unlink()
        _image(self.second.varcope_path, [1, 0, 0, 0])
        no_dispatch(plan_localizer_fixed_effects(self.document, roots=self.roots))

    def test_edited_evidence_or_jobs_never_dispatch(self):
        for edit in (
            lambda p: p["inventory_rows"].pop(),
            lambda p: p["inventory_rows"][0].update(cope_number=2.0),
            lambda p: p["ffx_job_rows"][0].update(session_id="another"),
            lambda p: p["output_path_rows"][0].update(status="failed"),
            lambda p: p.update(executed=True),
            lambda p: p.update(min_complete_runs=3),
            lambda p: p.update(run_exclusions=[{"id": "never"}]),
            lambda p: p.update(ffx_job_rows=p["ffx_job_rows"][:1], output_path_rows=p["output_path_rows"][:9]),
        ):
            payload = self.plan.to_dict()
            edit(payload)
            with self.subTest(edit=edit):
                self.assert_rejected(payload)

    def test_relinked_or_replaced_input_is_stale_even_if_metadata_is_copied(self):
        path = Path(self.second.cope_path)
        alias = path.with_name("other.nii.gz")
        path.rename(alias)
        path.symlink_to(alias)
        self.assert_rejected(self.payload)
        path.unlink()
        alias.rename(path)
        fresh = plan_localizer_fixed_effects(self.document, roots=self.roots)
        info = path.stat()
        path.write_bytes(b"x" * info.st_size)
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        self.assert_rejected(fresh)

    def test_recomputed_checksum_does_not_authorize_changed_inputs_or_commands(self):
        for field in ("swapped_roles", "fewer_runs", "float_index", "changed_argv", "output_owner"):
            payload = self.plan.to_dict()
            job = payload["ffx_job_rows"][0]
            if field == "swapped_roles":
                job["cope_inputs"], job["varcope_inputs"] = job["varcope_inputs"], job["cope_inputs"]
                job["commands"][0][3:] = job["cope_inputs"]
                job["commands"][1][3:] = job["varcope_inputs"]
            elif field == "fewer_runs":
                for i, key in enumerate(("cope_inputs", "varcope_inputs")):
                    job[key].pop()
                    job["commands"][i].pop()
                job["run_ids"].pop()
                job["complete_run_count"] = 1
            elif field == "float_index":
                payload["inventory_rows"][0]["contrast_number"] = 2.0
            elif field == "changed_argv":
                job["commands"][2].append("--unexpected")
            else:
                payload["output_path_rows"][0]["subject_id"] = "other"
            self.reseal(payload)
            with self.subTest(field=field):
                self.assert_rejected(payload)

    def test_missing_slot_cannot_have_malformed_revision_even_with_recomputed_checksum(self):
        path = self.second.cope_path
        Path(path).unlink()
        self.payload["input_revisions"][path]["size"] = False
        self.reseal(self.payload)
        self.assert_rejected(self.payload)

    def test_missing_design_suppresses_every_dependent_contrast(self):
        self.document["localizer_fixed_effects"]["contrast_aliases"].append({"id": "beta", "aliases": "other"})
        for row in self.plan.inventory_rows:
            if row.run_id == "run-a":
                fsf = Path(row.design_path)
                fsf.write_text(fsf.read_text() + 'set fmri(conname_real.2) "other"\n')
                for kind in ("cope", "varcope"):
                    _image(fsf.parent / f"stats/{kind}2.nii.gz", [3, 4, 0, 0])
        plan = plan_localizer_fixed_effects(self.document, roots=self.roots)
        self.assertTrue(plan.valid, plan.errors)
        Path(self.second.design_path).unlink()
        runner = FakeRunner()
        result = execute_localizer_fixed_effects_plan(plan, runner=runner, missing_input_policy="skip")
        self.assertEqual(result["status"], "warning", result["errors"])
        self.assertEqual(len(result["skipped_job_rows"]), 2)
        self.assertEqual(len(result["completed_job_rows"]), 2)
        rows = inventory_completed_subject_ffx_outputs(plan, execution_result=result)
        self.assertFalse(any(row.complete for row in rows))
        self.assertTrue(all("session-b" not in str(command) for command in runner.calls))

    def test_output_link_after_planning_invalidates_before_overwrite(self):
        output = _path_by_kind(self.plan, "output_cope")
        output.parent.mkdir(parents=True)
        output.symlink_to(self.second.cope_path)
        runner = FakeRunner()
        result = execute_localizer_fixed_effects_plan(self.plan, runner=runner, overwrite=True)
        self.assertEqual(result["status"], "error")
        self.assertFalse(runner.calls)
        self.assertTrue(output.is_symlink())

    def test_missing_provenance_write_warns_without_claiming_a_failed_execution(self):
        with patch("research_platform.neuro.localizer_ffx_execution._record_provenance", side_effect=OSError("full")):
            result = execute_localizer_fixed_effects_plan(self.plan, runner=FakeRunner())
        self.assertEqual(result["status"], "warning")
        handoff = plan_loso_roi_handoff(
            localizer_ffx_plan=self.plan, localizer_ffx_execution_result=result, require_verified_execution=True,
        )
        self.assertEqual(handoff.status, "warning", handoff.errors)
        self.assertEqual(handoff.source_spec.completion_check, "verified_execution")
        self.assertEqual(handoff.warnings, tuple(result["warnings"]))

    def test_changed_design_is_stale_even_when_titles_still_resolve(self):
        path = Path(self.second.design_path)
        original = path.read_text()
        for text in ("# changed\n" + original, original.replace("other", "unused"),
                     'set fmri(conname_real.1) "contrast-alpha"\nset fmri(conname_real.2) "other"\n'):
            with self.subTest(text=text):
                path.write_text(text)
                self.assert_rejected(self.plan)

    def test_missing_file_fails_before_other_visit_or_skips_whole_job(self):
        for field in ("cope_path", "varcope_path", "mask_path", "design_path"):
            with self.subTest(field=field):
                path = Path(getattr(self.second, field))
                payload = plan_localizer_fixed_effects(self.document, roots=self.roots).to_dict()
                content = path.read_bytes()
                path.unlink()
                runner = FakeRunner()
                failed = execute_localizer_fixed_effects_plan(payload, runner=runner)
                self.assertEqual(failed["status"], "error")
                self.assertEqual(failed["failed_job_rows"][0]["reason"], "missing_inputs")
                self.assertFalse(runner.calls)
                self.assertEqual(select_executable_localizer_ffx_jobs(payload), [])
                skipped = execute_localizer_fixed_effects_plan(
                    payload, runner=runner, missing_input_policy="skip", overwrite=True,
                )
                self.assertEqual(skipped["status"], "warning", skipped["errors"])
                self.assertEqual(len(skipped["skipped_job_rows"]), 1)
                self.assertEqual([r["planned_argv"] for r in skipped["command_records"]],
                                 payload["ffx_job_rows"][0]["commands"])
                path.write_bytes(content)

    def test_skip_still_checks_missing_job_and_surviving_inputs(self):
        Path(self.second.design_path).unlink()
        self.payload["ffx_job_rows"][1]["run_ids"].pop()
        self.assert_rejected(self.payload)
        Path(self.plan.inventory_rows[-1].varcope_path).write_text("changed")
        self.assert_rejected(self.plan)

    def test_missing_directory_does_not_hide_stale_surviving_run(self):
        feat = Path(self.second.feat_dir)
        feat.rename(feat.with_suffix(".absent"))
        runner = FakeRunner()
        result = execute_localizer_fixed_effects_plan(self.plan, runner=runner, missing_input_policy="skip")
        self.assertEqual(result["status"], "warning", result["errors"])
        self.assertEqual([r["planned_argv"] for r in result["command_records"]],
                         self.payload["ffx_job_rows"][0]["commands"])
        before = _snapshot(self.roots["output-root"])
        Path(self.plan.inventory_rows[1].mask_path).write_text("changed")
        runner = FakeRunner()
        result = execute_localizer_fixed_effects_plan(
            self.plan, runner=runner, missing_input_policy="skip", overwrite=True,
        )
        self.assertEqual(result["status"], "error")
        self.assertFalse(result["executed"])
        self.assertFalse(runner.calls)
        self.assertEqual(before, _snapshot(self.roots["output-root"]))

    def test_request_is_detached_and_omits_unused_values(self):
        config = self.document["localizer_fixed_effects"]
        config["feat_sources"][0].update(note="irrelevant", assay="task-alpha")
        config["feat_sources"][0]["feat_dir_template"] = "{subject}/{session}/{assay}/{run}.{suffix}"
        for run in config["runs"]:
            run.update(note="irrelevant", suffix="feat")
        config["contrast_aliases"][0]["comment"] = "irrelevant"
        self.roots["unrelated"] = self.root / "irrelevant"
        plan = plan_localizer_fixed_effects(self.document, roots=self.roots, case_sensitive=False)
        self.assertTrue(plan.valid, plan.errors)
        config["contrast_aliases"][0]["aliases"].append("other")
        config["runs"][0]["suffix"] = "changed"
        self.assertNotIn("irrelevant", json.dumps(plan.to_dict()))
        self.assertTrue(validate_localizer_fixed_effects_execution_plan(plan)["valid"])

    def test_legacy_document_requires_regeneration(self):
        self.payload.pop("request", None)
        self.assert_rejected(self.payload)


class LocalizerImageAndPublicationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.plan = _plan(self.root)
        self.products = {
            row.path_kind: Path(row.path) for row in self.plan.output_path_rows
            if row.path_kind not in ("output_dir", "work_dir")
        }

    def seed_prior(self):
        for kind, path in self.products.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("prior-" + kind)

    def assert_prior(self):
        for kind, path in self.products.items():
            self.assertEqual(path.read_bytes(), ("prior-" + kind).encode())
        self.assertFalse(list(self.root.rglob(".roi-runtime-*")))

    def test_one_run_with_missing_exclusion_and_verified_mapping_status(self):
        doc = _document()
        doc["localizer_fixed_effects"]["run_exclusions"] = [{"id": "skip", "run_id": "run-b"}]
        Path(self.plan.inventory_rows[1].design_path).unlink()
        single = plan_localizer_fixed_effects(
            doc, roots={"feat-root": self.root / "feat", "output-root": self.root / "output"},
        )
        fake = FakeRunner()

        def run(args):
            outcome = fake(args)
            return {"returncode": outcome.returncode, "args": args, "argv": tuple(args)}

        result = execute_localizer_fixed_effects_plan(single, runner=run)
        self.assertEqual(result["status"], "ok", result["errors"])
        self.assertEqual(len(fake.calls[0][3:]), 1)
        self.assertEqual(len(fake.calls[1][3:]), 1)
        self.assertEqual(single.excluded_run_rows[0].exclusion_id, "skip")
        values = nib.load(self.products["output_cope"]).get_fdata()
        np.testing.assert_array_equal(values.ravel(), [1, 2, 0, 0])

    def test_scaled_integer_merge_compares_decoded_voxels_only_on_common_support(self):
        fake = FakeRunner()

        def scaled(args):
            outcome = fake(args)
            if args[0] == "fslmerge":
                data = nib.load(args[2]).get_fdata()
                data[1, :, :, :] = 11
                image = nib.Nifti1Image((2 * data).astype(np.int16), np.eye(4))
                image.header.set_xyzt_units("mm")
                image.header.set_slope_inter(0.5, 0)
                nib.save(image, args[2])
            return outcome

        result = execute_localizer_fixed_effects_plan(self.plan, runner=scaled)
        self.assertEqual(result["status"], "ok", result["errors"])

    def test_bad_input_geometry_support_and_data_fail_before_launch(self):
        second = self.plan.inventory_rows[1]
        for field, data, settings in (
            ("mask_path", [1, 0, 0, 0], {}), ("mask_path", [1, .5, 0, 0], {}),
            ("mask_path", [0, 0, 0, 0], {}), ("mask_path", [1, 1, 0, 0], {"dtype": np.complex64}),
            ("cope_path", [1, 1, 0, 0], {"affine": np.diag([-1, 1, 1, 1])}),
            ("cope_path", [1, 1, 0, 0], {"unit": "meter"}),
            ("cope_path", [1, np.nan, 0, 0], {}), ("cope_path", np.ones((2, 2, 1, 1)), {}),
            ("cope_path", [1, 2**53 + 1, 0, 0], {"dtype": np.int64}),
            ("varcope_path", [0, 1, 0, 0], {}), ("varcope_path", [1, np.inf, 0, 0], {}),
            ("varcope_path", [1, 1, 0, 0], {"dtype": np.complex64}),
        ):
            with self.subTest(field=field, data=data, settings=settings):
                path = Path(getattr(second, field))
                original = path.read_bytes()
                _image(path, data, **settings)
                plan = plan_localizer_fixed_effects(
                    _document(), roots={"feat-root": self.root / "feat", "output-root": self.root / "output"},
                )
                runner = FakeRunner()
                result = execute_localizer_fixed_effects_plan(plan, runner=runner)
                path.write_bytes(original)
                self.assertEqual(result["status"], "error")
                self.assertFalse(runner.calls)
                self.assertFalse(result["executed"])
                self.assertFalse(self.products["design_file"].exists())

    def test_every_command_failure_preserves_prior_products(self):
        self.seed_prior()
        for index in range(3):
            with self.subTest(index=index):
                result = execute_localizer_fixed_effects_plan(self.plan, runner=FakeRunner(fail_at=index), overwrite=True)
                self.assertTrue(result["executed"])
                self.assertEqual(result["failed_job_rows"][0]["failed_command_index"], index)
                self.assert_prior()

    def test_runner_status_and_invocation_must_be_verified(self):
        result = execute_localizer_fixed_effects_plan(self.plan, runner=False)
        self.assertEqual(result["status"], "error")
        self.assertFalse(result["executed"])
        self.assertFalse(result["command_records"])
        for outcome in (False, None, 0.0, "0", object(), {"returncode": 1}, {"returncode": 0, "argv": ["other"]},
                        subprocess.CompletedProcess(["other"], 0), subprocess.CompletedProcess([], False)):
            with self.subTest(outcome=outcome):
                result = execute_localizer_fixed_effects_plan(self.plan, runner=lambda args: outcome, overwrite=True)
                self.assertEqual(result["status"], "error")
                self.assertTrue(result["executed"])
                self.assertEqual(len(result["command_records"]), 1)
                self.assertEqual(result["command_records"][0]["status"], "failed")

    def test_mapping_failure_preserves_diagnostics(self):
        def failure(args):
            return {"returncode": 42, "args": args, "stdout": "starting", "stderr": b"failed"}

        result = execute_localizer_fixed_effects_plan(self.plan, runner=failure)
        record = result["failed_job_rows"][0]["failed_command"]
        self.assertEqual(record["returncode"], 42)
        self.assertEqual(record["stdout_summary"], "starting")
        self.assertEqual(record["stderr_summary"], "failed")

    def test_single_file_masks_required_before_image_loading(self):
        doc = _document()
        roots = {"feat-root": self.root / "feat", "output-root": self.root / "output"}
        source = doc["localizer_fixed_effects"]["feat_sources"][0]
        for row in self.plan.inventory_rows:
            folder = Path(row.feat_dir)
            (folder / "pair.hdr").touch()
            (folder / "linked.nii").symlink_to(folder / "pair.hdr")
            _image(folder / "single.nii", [1, 1, 0, 0])
            (folder / "valid.nii").symlink_to(folder / "single.nii")
        for mask in ("pair.hdr", "linked.nii"):
            with self.subTest(mask=mask), patch.object(nib, "load", side_effect=AssertionError) as load:
                source["mask_file"] = mask
                plan = plan_localizer_fixed_effects(doc, roots=roots)
                self.assertFalse(plan.valid)
                self.assertIn(".nii", str(plan.errors))
                runner = FakeRunner()
                execute_localizer_fixed_effects_plan(plan, runner=runner)
                load.assert_not_called()
                self.assertFalse(runner.calls)
        source["mask_file"] = "valid.nii"
        plan = plan_localizer_fixed_effects(doc, roots=roots)
        result = execute_localizer_fixed_effects_plan(plan, runner=FakeRunner())
        self.assertEqual(result["status"], "ok", result["errors"])

    def test_runner_cannot_change_argv_in_place_or_report_conflicting_evidence(self):
        def change(args):
            args.append("--unexpected")
            return subprocess.CompletedProcess(args, 0)

        def conflict(args):
            return {"argv": ["another"], "args": args, "returncode": 0}

        for runner in (change, conflict):
            result = execute_localizer_fixed_effects_plan(self.plan, runner=runner, overwrite=True)
            self.assertEqual(result["command_records"][0]["status"], "failed")
            self.assertNotIn("--unexpected", result["command_records"][0]["argv"])

    def test_fresh_job_failing_after_writing_results_publishes_no_scientific_files(self):
        fake = FakeRunner()

        def late_failure(args):
            outcome = fake(args)
            if args[0] == "flameo":
                outcome.returncode = 17
            return outcome

        result = execute_localizer_fixed_effects_plan(self.plan, runner=late_failure)
        self.assertTrue(result["executed"])
        self.assertEqual(result["failed_job_rows"][0]["failed_command_index"], 2)
        self.assertEqual(result["completed_job_rows"], [])
        self.assertFalse(any(path.exists() for path in self.products.values()))

    def test_bad_merge_or_output_never_replaces_existing_files(self):
        self.seed_prior()
        for case in ("reverse_cope", "reverse_varcope", "merge_complex", "replace_after_merge",
                     "bad_grid", "link", "hardlink", "empty", "zero_variance", "nan", "complex", "4d"):
            fake = FakeRunner()

            def corrupt(argv):
                outcome = fake(argv)
                if argv[0] == "fslmerge":
                    path = Path(argv[2])
                    if case == "merge_complex":
                        _image(path, np.ones((2, 2, 1, 2)), dtype=np.complex64)
                    elif case == "reverse_" + ("cope" if len(fake.calls) == 1 else "varcope"):
                        _image(path, nib.load(path).get_fdata()[..., ::-1])
                else:
                    stats = _flag_path(argv, "--ld")
                    path = stats / "cope1.nii.gz"
                    if case == "replace_after_merge":
                        _image(_flag_path(argv, "--cope"), np.ones((2, 2, 1, 2)))
                    elif case == "bad_grid":
                        _image(path, [1, 1, 0, 0], unit="meter")
                    elif case in ("link", "hardlink"):
                        path.unlink()
                        other = stats / "varcope1.nii.gz"
                        path.symlink_to(other) if case == "link" else path.hardlink_to(other)
                    elif case == "zero_variance":
                        _image(stats / "varcope1.nii.gz", [1, 0, 0, 0])
                    elif case == "empty":
                        path.write_bytes(b"")
                    elif case == "nan":
                        _image(path, [1, np.nan, 0, 0])
                    elif case == "complex":
                        _image(path, [1, 1, 0, 0], dtype=np.complex64)
                    elif case == "4d":
                        _image(path, np.ones((2, 2, 1, 1)))
                return outcome

            with self.subTest(case=case):
                result = execute_localizer_fixed_effects_plan(self.plan, runner=corrupt, overwrite=True)
                self.assertEqual(result["status"], "error")
                self.assertFalse(result["completed_job_rows"])
                if case.startswith("reverse") or case == "merge_complex":
                    self.assertLess(len(fake.calls), 3)
                self.assert_prior()

    def test_changed_input_after_runner_return_stops_next_command(self):
        fake = FakeRunner()

        def change(args):
            outcome = fake(args)
            Path(self.plan.inventory_rows[1].mask_path).touch()
            return outcome

        result = execute_localizer_fixed_effects_plan(self.plan, runner=change)
        self.assertEqual(result["status"], "error")
        self.assertEqual(len(fake.calls), 1)
        self.assertFalse(any(path.exists() for path in self.products.values()))

    def test_preflight_alternate_suffix_and_strict_overwrite(self):
        self.seed_prior()
        source = Path(self.plan.inventory_rows[0].cope_path)
        for alternate in (source.with_suffix(""), self.products["output_cope"].with_suffix(""), None):
            with self.subTest(alternate=alternate):
                if alternate:
                    alternate.write_text("unrelated")
                runner = FakeRunner()
                result = execute_localizer_fixed_effects_plan(
                    self.plan, runner=runner, overwrite=True if alternate else "false",
                )
                self.assertFalse(runner.calls)
                self.assertFalse(result["executed"])
                self.assert_prior()
                if alternate:
                    self.assertEqual(alternate.read_text(), "unrelated")
                    alternate.unlink()

    def test_promotion_failure_rolls_back_and_dangling_provenance_is_never_followed(self):
        self.seed_prior()
        provenance = self.products["design_file"].parent / "localizer_ffx_execution_provenance.json"
        redirected = self.root / "redirected.json"
        provenance.symlink_to(redirected)
        replace = os.replace

        def injected(source, target):
            if Path(target) == self.products["merged_varcope"] and "candidate" in Path(source).parts:
                raise OSError("promotion test")
            return replace(source, target)

        with patch("os.replace", side_effect=injected):
            result = execute_localizer_fixed_effects_plan(self.plan, runner=FakeRunner(), overwrite=True)
        self.assertEqual(result["status"], "error")
        self.assertIn("promotion test", str(result))
        self.assertTrue(result["expected_output_check_rows"])
        self.assertFalse(any(check["published"] for check in result["expected_output_check_rows"]))
        self.assertFalse(redirected.exists())
        self.assertTrue(provenance.is_symlink())
        self.assert_prior()


class LocalizerFfxExecutionTests(unittest.TestCase):
    def test_existing_plan_mode_still_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            feat_root = root / "feat"
            output_root = root / "output"
            _write_feat(feat_root, "run-a")
            _write_feat(feat_root, "run-b")
            before = _snapshot(root)

            plan = plan_localizer_fixed_effects(
                _document(),
                roots={"feat-root": feat_root, "output-root": output_root},
            )
            after = _snapshot(root)

        self.assertEqual(plan.status, "ok")
        self.assertEqual(before, after)

    def test_successful_mocked_execution_from_plan_dict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            plan = _plan(root)
            runner = FakeRunner()

            result = execute_localizer_fixed_effects_plan(plan.to_dict(), runner=runner)

            output_cope = _path_by_kind(plan, "output_cope")
            output_varcope = _path_by_kind(plan, "output_varcope")
            output_mask = _path_by_kind(plan, "output_mask")
            design_mat = _path_by_kind(plan, "design_file")
            design_con = _path_by_kind(plan, "t_contrast_file")
            self.assertEqual(result["status"], "ok")
            self.assertEqual(len(result["completed_job_rows"]), 1)
            self.assertTrue(all(check["published"] for check in result["expected_output_check_rows"]))
            self.assertEqual([call[0] for call in runner.calls], ["fslmerge", "fslmerge", "flameo"])
            self.assertTrue(output_cope.is_file())
            self.assertTrue(output_varcope.is_file())
            self.assertTrue(output_mask.is_file())
            self.assertIn("/NumPoints 2", design_mat.read_text(encoding="utf-8"))
            self.assertIn("/NumContrasts 1", design_con.read_text(encoding="utf-8"))
            self.assertTrue((design_mat.parent / "design.grp").is_file())
            for path, values in ((output_cope, [3, 6]), (output_varcope, [.75, .8]), (output_mask, [1, 1])):
                np.testing.assert_allclose(nib.load(path).get_fdata().ravel()[:2], values)
            json.dumps(result, allow_nan=False, sort_keys=True)

    def test_command_vectors_are_passed_exactly_as_argv_lists_with_spaces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            plan = _plan(root, spaces=True)
            runner = FakeRunner()

            result = execute_localizer_fixed_effects_plan(plan, runner=runner)

        expected = [list(command) for command in plan.ffx_job_rows[0].commands]
        self.assertEqual([r["argv"] for r in result["command_records"]], runner.calls)
        self.assertEqual([r["planned_argv"] for r in result["command_records"]], expected)
        self.assertTrue(any("output root with spaces" in arg for call in expected for arg in call))
        self.assertNotEqual(runner.calls[0][2], expected[0][2])
        self.assertTrue(any("feat root with spaces" in arg for call in runner.calls for arg in call))

    def test_design_files_are_written_only_during_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            plan = _plan(root)
            design_mat = _path_by_kind(plan, "design_file")
            design_con = _path_by_kind(plan, "t_contrast_file")

            self.assertFalse(design_mat.exists())
            self.assertFalse(design_con.exists())

            execute_localizer_fixed_effects_plan(plan, runner=FakeRunner())

            self.assertTrue(design_mat.is_file())
            self.assertTrue(design_con.is_file())

    def test_existing_outputs_refuse_overwrite_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            plan = _plan(root)
            output_cope = _path_by_kind(plan, "output_cope")
            output_cope.parent.mkdir(parents=True)
            output_cope.write_text("old cope\n", encoding="utf-8")
            runner = FakeRunner()

            result = execute_localizer_fixed_effects_plan(plan, runner=runner)

            self.assertEqual(result["status"], "error")
            self.assertEqual(runner.calls, [])
            self.assertEqual(result["failed_job_rows"][0]["reason"], "overwrite_refused")
            self.assertEqual(result["overwrite_refusal_rows"][0]["paths"][0]["path_kind"], "output_cope")
            self.assertEqual(output_cope.read_text(encoding="utf-8"), "old cope\n")

    def test_overwrite_replaces_only_planned_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            plan = _plan(root)
            output_cope = _path_by_kind(plan, "output_cope")
            output_dir = _path_by_kind(plan, "output_dir")
            work_dir = _path_by_kind(plan, "work_dir")
            output_cope.parent.mkdir(parents=True)
            work_dir.mkdir(parents=True)
            output_cope.write_text("old cope\n", encoding="utf-8")
            extra_output = output_dir / "keep-output.txt"
            extra_work = work_dir / "keep-work.txt"
            extra_output.write_text("keep output\n", encoding="utf-8")
            extra_work.write_text("keep work\n", encoding="utf-8")

            result = execute_localizer_fixed_effects_plan(plan, runner=FakeRunner(), overwrite=True)

            self.assertEqual(result["status"], "ok")
            np.testing.assert_allclose(nib.load(output_cope).get_fdata().ravel()[:2], [3, 6])
            self.assertEqual(extra_output.read_text(encoding="utf-8"), "keep output\n")
            self.assertEqual(extra_work.read_text(encoding="utf-8"), "keep work\n")

    def test_missing_inputs_fail_or_skip_according_to_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            plan = _plan(root)
            Path(plan.ffx_job_rows[0].cope_inputs[0]).unlink()
            fail_runner = FakeRunner()
            skip_runner = FakeRunner()

            failed = execute_localizer_fixed_effects_plan(plan, runner=fail_runner, missing_input_policy="fail")
            skipped = execute_localizer_fixed_effects_plan(plan, runner=skip_runner, missing_input_policy="skip")

        self.assertEqual(failed["status"], "error")
        self.assertEqual(failed["failed_job_rows"][0]["reason"], "missing_inputs")
        self.assertEqual(fail_runner.calls, [])
        self.assertEqual(skipped["status"], "warning")
        self.assertFalse(skipped["executed"])
        self.assertEqual(skipped["skipped_job_rows"][0]["reason"], "missing_inputs")
        self.assertEqual(skip_runner.calls, [])

    def test_failed_first_fslmerge_records_failure_and_skips_downstream(self) -> None:
        result, runner = self._execute_with_failed_command(fail_at=0)

        self.assertEqual(result["status"], "error")
        self.assertEqual(len(runner.calls), 1)
        self.assertEqual(result["failed_job_rows"][0]["failed_command_index"], 0)
        self.assertEqual(result["failed_job_rows"][0]["skipped_command_count"], 2)
        self.assertEqual(result["command_records"][0]["returncode"], 17)

    def test_failed_second_fslmerge_records_failure_and_skips_flameo(self) -> None:
        result, runner = self._execute_with_failed_command(fail_at=1)

        self.assertEqual(result["status"], "error")
        self.assertEqual(len(runner.calls), 2)
        self.assertEqual(result["failed_job_rows"][0]["failed_command_index"], 1)
        self.assertEqual(result["failed_job_rows"][0]["skipped_command_count"], 1)

    def test_failed_flameo_records_failure(self) -> None:
        result, runner = self._execute_with_failed_command(fail_at=2)

        self.assertEqual(result["status"], "error")
        self.assertEqual(len(runner.calls), 3)
        self.assertEqual(result["failed_job_rows"][0]["failed_command_index"], 2)
        self.assertEqual(result["failed_job_rows"][0]["failed_command"]["argv"][0], "flameo")

    def test_successful_commands_with_missing_expected_outputs_mark_job_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            plan = _plan(root)
            runner = FakeRunner(write_expected_outputs=False)

            result = execute_localizer_fixed_effects_plan(plan, runner=runner)

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["failed_job_rows"][0]["reason"], "missing_expected_outputs")
        self.assertTrue(all(row["status"] == "missing" for row in result["expected_output_check_rows"]))

    def test_execution_writes_files_only_under_planned_work_and_output_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            plan = _plan(root)
            before = {path.resolve() for path in root.rglob("*") if path.is_file()}
            work_dir = _path_by_kind(plan, "work_dir").resolve()
            output_dir = _path_by_kind(plan, "output_dir").resolve()

            execute_localizer_fixed_effects_plan(plan, runner=FakeRunner())

            after = {path.resolve() for path in root.rglob("*") if path.is_file()}
            created = after - before

        self.assertTrue(created)
        for path in created:
            self.assertTrue(_is_under(path, work_dir) or _is_under(path, output_dir), str(path))

    def test_validation_and_selection_are_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            plan = _plan(root)
            before = _snapshot(root)

            validation = validate_localizer_fixed_effects_execution_plan(plan)
            selected = select_executable_localizer_ffx_jobs(plan)
            after = _snapshot(root)

        self.assertTrue(validation["valid"])
        self.assertEqual(len(selected), 1)
        self.assertEqual(before, after)

    def test_plan_with_fatal_errors_refuses_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            plan = plan_localizer_fixed_effects(
                _document(),
                roots={"feat-root": root / "missing-feat", "output-root": root / "output"},
            )
            runner = FakeRunner()

            result = execute_localizer_fixed_effects_plan(plan, runner=runner)

        self.assertEqual(plan.status, "error")
        self.assertEqual(result["status"], "error")
        self.assertFalse(result["executed"])
        self.assertEqual(result["execution_attempt_rows"], [])
        self.assertEqual(runner.calls, [])

    def test_malformed_job_rows_refuse_execution(self) -> None:
        payload = {
            "status": "ok",
            "errors": [],
            "ffx_job_rows": [
                {
                    "job_id": "job-alpha",
                    "cope_inputs": ["cope-alpha.nii.gz"],
                    "varcope_inputs": ["varcope-alpha.nii.gz"],
                    "mask_path": "mask-alpha.nii.gz",
                    "output_dir": "output-alpha",
                    "work_dir": "work-alpha",
                    "commands": [["fslmerge"]],
                }
            ],
            "output_path_rows": [],
            "root_ref_rows": [],
        }
        runner = FakeRunner()

        result = execute_localizer_fixed_effects_plan(payload, runner=runner)

        self.assertEqual(result["status"], "error")
        self.assertFalse(result["executed"])
        self.assertTrue(result["validation"]["malformed_job_rows"])
        self.assertEqual(runner.calls, [])

    def test_execution_module_does_not_import_forbidden_packages(self) -> None:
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
            import research_platform.neuro.localizer_ffx_execution  # noqa: F401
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

    def test_execution_module_does_not_reference_loso_roi_or_mvpa_apis(self) -> None:
        source = (
            PACKAGE_ROOT
            / "src"
            / "research_platform"
            / "neuro"
            / "localizer_ffx_execution.py"
        ).read_text(encoding="utf-8")

        forbidden_fragments = (
            "roi_loso",
            "execute_loso",
            "plan_loso",
            "roi_build",
            "roi_execution",
            "research_platform.neuro.mvpa",
            "extract_patterns",
            "compute_distances",
            "crossnobis",
        )
        for fragment in forbidden_fragments:
            self.assertNotIn(fragment, source)

    def test_execution_module_has_no_study_specific_constants(self) -> None:
        source = (
            PACKAGE_ROOT
            / "src"
            / "research_platform"
            / "neuro"
            / "localizer_ffx_execution.py"
        ).read_text(encoding="utf-8")

        for fragment in (
            "confidential-study-marker",
            "private-task-marker",
            "private-cohort-marker",
            "participant-alpha",
            "participant-beta",
        ):
            self.assertNotIn(fragment, source)

    def _execute_with_failed_command(self, *, fail_at: int) -> tuple[dict[str, object], FakeRunner]:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve(strict=True)
            plan = _plan(root)
            runner = FakeRunner(fail_at=fail_at)

            result = execute_localizer_fixed_effects_plan(plan, runner=runner)

        return result, runner


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


if __name__ == "__main__":
    unittest.main()
