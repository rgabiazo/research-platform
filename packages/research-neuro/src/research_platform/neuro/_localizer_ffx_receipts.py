"""Local product checks shared by fixed-effects execution and read-only inventory."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import stat
from typing import Any

from .localizer_ffx import _checked_request, _file_revision, _job_id, _product_paths

IMAGE_ROLES = ("output_cope", "output_mask", "output_varcope")
PROVENANCE_STEM = "localizer_ffx_execution_provenance"
_IDENTITY = ("source_name", "subject_id", "session_id", "task_id", "contrast_id")
_COMPACT = {"status", "executed", "completed_job_rows", "expected_output_check_rows"}
_FULL = _COMPACT | {
    "plan_sha256", "missing_input_policy", "overwrite", "selected_job_count", "validation",
    "errors", "warnings", "execution_attempt_rows", "command_records", "skipped_job_rows",
    "failed_job_rows", "overwrite_refusal_rows", "provenance_rows", "root_ref_rows",
}


def provenance_warning(job_id: str) -> str:
    return f"Could not write execution record for {job_id}: "


def check_suffix(path: Path) -> None:
    if path.name.endswith(".nii.gz"):
        other = path.with_suffix("")
    elif path.suffix == ".nii":
        other = path.with_suffix(".nii.gz")
    else:
        return
    if os.path.lexists(other):
        raise ValueError(f"Remove the ambiguous alternate NIfTI path {other} before using {path}.")


def regular_file(path: Path) -> dict[str, Any]:
    if path.resolve() != path:
        raise ValueError(f"Redirected fixed-effects file: {path}.")
    check_suffix(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_size:
        raise ValueError(f"Expected a nonempty regular file without links at {path}.")
    return _file_revision(path, path, info)


def image_sha256(path: Path) -> str:
    before = regular_file(path)
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
        if before != _file_revision(path, path, os.fstat(stream.fileno())):
            raise ValueError(f"Fixed-effects product changed while hashing {path}.")
    if before != regular_file(path):
        raise ValueError(f"Fixed-effects product replaced while hashing {path}.")
    return digest


def _indexed(rows: Any, *keys: str) -> dict[tuple, Mapping[str, Any]]:
    if not isinstance(rows, (tuple, list)):
        raise ValueError(f"Expected fixed-effects rows keyed by {keys}.")
    result = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(f"Invalid fixed-effects row for {keys}.")
        key = tuple(row[k] for k in keys)
        for name, value in zip(keys, key):
            if name in ("session_id", "task_id") and value is None:
                continue
            if type(value) is not (int if name == "command_index" else str):
                raise ValueError(f"Invalid fixed-effects {name}: {value!r}.")
        if key in result:
            raise ValueError(f"Duplicate or invalid fixed-effects {keys}: {key}.")
        result[key] = row
    return result


def _expect(actual: Any, expected: Any, label: str) -> None:
    # JSON distinguishes true from 1 and 0 from 0.0, unlike Python equality.
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False):
        raise ValueError(f"Inconsistent fixed-effects {label}. Check the saved plan and execution result.")


def planned_products(plan: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Bind job, run and output rows without reopening the source FEAT tree."""
    _checked_request(plan)
    jobs = _indexed(plan["ffx_job_rows"], "job_id")
    if (not jobs or plan["valid"] is not True or plan["status"] not in ("ok", "warning")
            or plan["executed"] is not False or plan["errors"] != [] or plan["missing_input_rows"] != []):
        raise ValueError("Use the original valid localizer fixed-effects plan.")
    runs = _indexed(plan["inventory_rows"], *_IDENTITY, "run_id")
    outputs = _indexed(plan["output_path_rows"], "job_id", "path_kind")
    products = {}
    for (job_id,), job in jobs.items():
        identity = {k: job[k] for k in _IDENTITY}
        if job_id != _job_id(**identity) or job["status"] != "planned" or job["errors"] != []:
            raise ValueError(f"Invalid fixed-effects job identity or status: {job_id}.")
        rows = [runs.pop((*identity.values(), run_id)) for run_id in job["run_ids"]]
        if (not rows or any(row["complete"] is not True for row in rows)
                or job["complete_run_count"] != len(rows) or len(job["commands"]) != 3
                or job["mask_path"] != rows[0]["mask_path"]):
            raise ValueError(f"Missing complete runs for {job_id}.")
        for key in ("cope", "varcope"):
            _expect(job[key + "_inputs"], [row[key + "_path"] for row in rows], f"{job_id} {key} inputs")
        work, output = Path(job["work_dir"]), Path(job["output_dir"])
        paths = _product_paths(work, output)
        for role, path in dict(paths, work_dir=work, output_dir=output).items():
            expected = dict(identity, job_id=job_id, path_kind=role, path=str(path), status="planned")
            _expect(outputs.pop((job_id, role)), expected, f"{job_id} {role} destination")
        products[job_id] = {role: str(path) for role, path in paths.items()}
    if runs or outputs:
        raise ValueError("Unassigned fixed-effects runs or destinations.")
    return products


def _staged_argv(argv: list[str], paths: Mapping[str, str], staged: Mapping[str, str]) -> list[str]:
    # Only planned destinations may change. No result-supplied path is opened.
    replacements = {path: staged[role] for role, path in paths.items()}
    replacements[str(Path(paths["output_cope"]).parent)] = str(Path(staged["output_cope"]).parent)
    actual = []
    for token in argv:
        flag, sep, value = token.partition("=") if token.startswith("--") else ("", "", token)
        actual.append(flag + sep + replacements.get(value, value))
    return actual


def _verify_staging(plan, products, completed):
    """Compare recorded paths only. A private stage may live below an existing output directory."""
    trees = {Path(row["feat_dir"]) for row in plan["inventory_rows"]}
    reserved = {Path(name) for paths in products.values() for name in paths.values()}
    for name, revision in plan["input_revisions"].items():
        source = Path(name)
        reserved.add(source)
        if "resolved" in revision:
            resolved = Path(revision["resolved"])
            reserved.add(resolved)
            if source.parent in trees and "link" not in revision:
                trees.add(resolved.parent)
    reserved.update({p.parent for p in reserved})
    for job_id, paths in products.items():
        staged = completed[(job_id,)]["staged_paths"]
        if set(staged) != set(paths):
            raise ValueError(f"Invalid staging roles for {job_id}.")
        assignments = set()
        for role, name in staged.items():
            path = Path(name)
            if (not path.is_absolute() or str(path) != name or name.startswith("//") or ".." in path.parts
                    or path.name != Path(paths[role]).name or not trees.isdisjoint(path.parents)):
                raise ValueError(f"Invalid staged {role} path for {job_id}: {path}.")
            if (path.parent.name == "stats") != (role in ("output_cope", "output_varcope")):
                raise ValueError(f"Invalid staging directory for {job_id} {role}: {path.parent}.")
            assignments.update((path, path.parent))
        overlap = reserved.intersection(assignments)
        if overlap:
            raise ValueError(f"Staging for {job_id} overlaps another assignment: {min(overlap)}.")
        reserved.update(assignments)
        for roles in (("design_file", "t_contrast_file", "cov_split_file"), ("output_cope", "output_varcope")):
            if len({Path(staged[k]).parent for k in roles}) != 1:
                raise ValueError(f"Conflicting staging paths for {job_id}: {roles}.")


def _verify_attempt(job, paths, completed, attempt, commands, overwrite):
    job_id = job["job_id"]
    _expect(attempt, {
        "job_id": job_id, "status": "attempted", "overwrite": overwrite,
        "work_dir": job["work_dir"], "output_dir": job["output_dir"],
    }, f"{job_id} attempt")
    _expect(completed["committed_paths"], paths, f"{job_id} committed paths")
    staged = completed["staged_paths"]
    for index, argv in enumerate(job["commands"]):
        record = commands.pop((job_id, index))
        summary = {"stdout", "stderr", "stdout_summary", "stderr_summary"}
        _expect({k: v for k, v in record.items() if k not in summary}, {
            "job_id": job_id, "command_index": index, "planned_argv": argv,
            "argv": _staged_argv(argv, paths, staged), "status": "ok", "returncode": 0, "error": "",
        }, f"{job_id} command {index}")


def _verify_batch(plan, result):
    if set(result) != _FULL:
        raise ValueError("Supply an intact fixed-effects execution result, including its plan and product hashes.")
    warnings = result["warnings"]
    if not isinstance(warnings, list) or not all(isinstance(w, str) and w.strip() for w in warnings):
        raise ValueError("Invalid fixed-effects execution warnings.")
    expected = {
        "status": "warning" if warnings else "ok", "plan_sha256": plan["plan_sha256"],
        "selected_job_count": len(plan["ffx_job_rows"]), "errors": [], "failed_job_rows": [],
        "skipped_job_rows": [], "overwrite_refusal_rows": [],
    }
    _expect({k: result[k] for k in expected}, expected, "batch status or plan_sha256")
    if type(result["overwrite"]) is not bool or result["missing_input_policy"] not in ("fail", "skip"):
        raise ValueError("Inconsistent fixed-effects execution settings.")
    validation = result["validation"]
    _expect({k: v for k, v in validation.items() if k != "root_ref_rows"}, {
        "status": "ok", "valid": True, "errors": [], "warnings": [], "malformed_job_rows": [],
        "malformed_output_rows": [], "fatal_error_rows": [], "missing_inputs_by_job": {},
        "job_count": len(plan["ffx_job_rows"]), "output_path_count": len(plan["output_path_rows"]),
    }, "execution validation")
    for row in (result, validation):
        _expect(sorted(row["root_ref_rows"], key=lambda r: r["role"]),
                sorted(plan["root_ref_rows"], key=lambda r: r["role"]), "root references")
    records = _indexed(result["provenance_rows"], "job_id")
    for job in plan["ffx_job_rows"]:
        job_id = job["job_id"]
        record = records.pop((job_id,), None)
        if any(message.startswith(provenance_warning(job_id)) for message in warnings):
            if record is not None:
                raise ValueError(f"Conflicting execution provenance for {job_id}.")
            continue  # A failed provenance write leaves a warning after promotion.
        if record is None:
            raise ValueError(f"Missing execution provenance for {job_id}.")
        name = Path(record["path"]).name
        if not re.fullmatch(PROVENANCE_STEM + r"(?:-[1-9][0-9]{0,3})?\.json", name):
            raise ValueError(f"Inconsistent execution provenance for {job_id}.")
        _expect(record, {
            "job_id": job_id, "status": "written", "work_dir": job["work_dir"],
            "path": str(Path(job["work_dir"]) / name),
        }, f"{job_id} provenance")
    if records:
        raise ValueError("Unknown job in execution provenance.")


def check_receipt(plan, products, result, *, require_verified_execution):
    """Reconcile either the exact legacy four-field form or a complete execution report."""
    compact = set(result) == _COMPACT
    if result["executed"] is not True or (compact and result["status"] != "ok"):
        raise ValueError("Expected successful execution of the complete fixed-effects batch.")
    if compact and require_verified_execution:
        raise ValueError("A compact status cannot verify execution. Supply the full execution result.")
    completed = _indexed(result["completed_job_rows"], "job_id")
    if not compact:
        _verify_batch(plan, result)
        _verify_staging(plan, products, completed)
        attempts = _indexed(result["execution_attempt_rows"], "job_id")
        commands = _indexed(result["command_records"], "job_id", "command_index")
    checks = _indexed(result["expected_output_check_rows"], "job_id", "path_kind")
    digests = {}
    for job in plan["ffx_job_rows"]:
        job_id = job["job_id"]
        paths = products[job_id]
        row = completed.pop((job_id,))
        keys = {"job_id", "status", "expected_outputs"}
        if not compact:
            keys.update(("staged_paths", "committed_paths"))
            _verify_attempt(job, paths, row, attempts.pop((job_id,)), commands, result["overwrite"])
        if set(row) != keys or row["status"] != "completed":
            raise ValueError(f"Invalid fixed-effects completion record for {job_id}.")
        nested = _indexed(row["expected_outputs"], "job_id", "path_kind")
        for role in IMAGE_ROLES:
            key = (job_id, role)
            expected = dict(job_id=job_id, path_kind=role, path=paths[role], status="present")
            if not compact:
                digest = checks[key]["sha256"]
                digests[key] = digest
                expected.update(staged_path=row["staged_paths"][role], published=True, sha256=digest)
            _expect(checks.pop(key), expected, f"{job_id} {role} check")
            _expect(nested.pop(key), expected, f"{job_id} {role} completion")
        if nested:
            raise ValueError(f"Unexpected output evidence for {job_id}.")
    if completed or checks or (not compact and (attempts or commands)):
        raise ValueError("Unexpected fixed-effects execution rows. Supply one result for this entire plan.")
    return digests
