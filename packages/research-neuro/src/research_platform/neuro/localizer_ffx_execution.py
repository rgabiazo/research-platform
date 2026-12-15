"""Execute planned localizer subject-level fixed-effects jobs.

The only mutating public API in this module is
``execute_localizer_fixed_effects_plan``. Validation and selection helpers are
read-only and consume the plan emitted by ``research_platform.neuro.localizer_ffx``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any
import json
import os
import stat
import subprocess

from research_platform.neuro._roi_runtime_outputs import RoiRuntimeOutput, RoiRuntimeOutputTransaction
from research_platform.neuro.fsl._process import process_returncode
from research_platform.neuro.fsl.flame import (
    _fixed_effects_design_files,
    build_fixed_effects_command_plan,
    fixed_effects_design_paths,
)
from research_platform.neuro.localizer_ffx import LocalizerFixedEffectsPlan, _file_revision, _replay_plan


CommandRunner = Callable[[Sequence[str]], Any]

_PLANNED_FILE_PATH_KINDS = frozenset(
    {
        "design_file",
        "t_contrast_file",
        "cov_split_file",
        "merged_cope",
        "merged_varcope",
        "output_cope",
        "output_varcope",
        "output_mask",
    }
)
_EXPECTED_OUTPUT_KINDS = frozenset({"output_cope", "output_varcope", "output_mask"})
_PROVENANCE_BASENAME = "localizer_ffx_execution_provenance.json"


def validate_localizer_fixed_effects_execution_plan(
    plan: LocalizerFixedEffectsPlan | Mapping[str, Any] | Any,
) -> dict[str, Any]:
    """Check a complete plan against its local FEAT inputs without writing."""
    validation, _ = _review_plan(plan)
    return validation


def select_executable_localizer_ffx_jobs(
    plan: LocalizerFixedEffectsPlan | Mapping[str, Any] | Any,
) -> list[dict[str, Any]]:
    """Return regenerated jobs only when the entire plan is current."""
    validation, rebuilt = _review_plan(plan)
    return rebuilt["ffx_job_rows"] if validation["valid"] else []


def _review_plan(plan: Any, *, skip_missing: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    errors = []
    warnings = []
    fatal = []
    payload = {}
    rebuilt = {}
    blocked = {}
    try:
        if isinstance(plan, LocalizerFixedEffectsPlan):
            payload = plan.to_dict()
        elif isinstance(plan, Mapping):
            payload = dict(plan)
        else:
            raise ValueError("Expected a localizer fixed-effects plan or its saved mapping.")
        if payload.get("status") == "error" or payload.get("valid") is False or payload.get("errors"):
            message = "Plan contains fatal errors and cannot be executed."
            plan_errors = payload.get("errors")
            fatal.append({
                "status": "error", "message": message, "plan_status": str(payload.get("status")),
                "plan_errors": [e for e in plan_errors if isinstance(e, str)] if isinstance(plan_errors, list) else [],
            })
            raise ValueError(message)
        rebuilt, blocked = _replay_plan(payload)
    except (ValueError, TypeError, KeyError, AttributeError, OSError, RuntimeError, OverflowError) as exc:
        errors.append(f"{exc} Please regenerate the localizer fixed-effects plan.")

    def row_count(key: str) -> int:
        rows = (rebuilt or payload).get(key)
        return len(rows) if isinstance(rows, list) else 0

    # A damaged batch cannot establish individual rows as safe for dispatch.
    malformed = [{"status": "error", "errors": list(errors)}] if errors and not fatal else []
    for job_id, missing in blocked.items():
        paths = ", ".join(row["path"] for row in missing)
        message = f"Missing inputs for {job_id}: {paths}. Restore inputs and regenerate the plan."
        (warnings if skip_missing else errors).append(message)
    return {
        "status": "error" if errors else "warning" if warnings else "ok",
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "malformed_job_rows": malformed,
        "malformed_output_rows": malformed if row_count("output_path_rows") else [],
        "fatal_error_rows": fatal,
        "job_count": row_count("ffx_job_rows"),
        "output_path_count": row_count("output_path_rows"),
        "root_ref_rows": rebuilt.get("root_ref_rows", []),
        "missing_inputs_by_job": blocked,
    }, rebuilt


def execute_localizer_fixed_effects_plan(
    plan: LocalizerFixedEffectsPlan | Mapping[str, Any] | Any,
    *,
    runner: CommandRunner | None = None,
    missing_input_policy: str = "fail",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute planned subject-level fixed-effects jobs.

    ``runner`` receives the staged command as an argv list. The default runner
    uses ``subprocess.run`` with ``shell=False`` and captures stdout/stderr.
    """

    policy = str(missing_input_policy).strip().casefold()
    validation, payload = _review_plan(plan, skip_missing=policy == "skip")
    result = _empty_execution_result(
        validation=validation,
        missing_input_policy=policy,
        overwrite=overwrite is True,
        root_ref_rows=validation["root_ref_rows"],
    )

    if runner is not None and not callable(runner):
        result["errors"].append("Supply a callable command runner.")
    if not isinstance(overwrite, bool):
        result["errors"].append("overwrite must be a boolean.")
    if policy not in {"fail", "skip"}:
        result["errors"].append("missing_input_policy must be 'fail' or 'skip'.")
    if result["errors"]:
        result["status"] = "error"
        return result

    blocked = validation["missing_inputs_by_job"]
    skip = policy == "skip"
    for job_id, missing in blocked.items():
        result["skipped_job_rows" if skip else "failed_job_rows"].append({
            "job_id": job_id, "status": "skipped" if skip else "failed",
            "reason": "missing_inputs", "missing_inputs": missing,
        })
    if not validation["valid"]:
        result["status"] = "error"
        result["errors"].extend(validation["errors"])
        return result

    products: dict[str, dict[str, Path]] = {}
    for row in payload["output_path_rows"]:
        if row["path_kind"] in _PLANNED_FILE_PATH_KINDS:
            products.setdefault(row["job_id"], {})[row["path_kind"]] = Path(row["path"])
    inventory = {row["cope_path"]: row for row in payload["inventory_rows"]}
    revisions = payload["input_revisions"]
    selected = [job for job in payload["ffx_job_rows"] if job["job_id"] not in blocked]
    result["selected_job_count"] = len(selected)

    # The transaction constructor is read-only. Enter only after the whole batch passes.
    ready = []
    for job in selected:
        job_id = job["job_id"]
        paths = products[job_id]
        inputs = [inventory[path] for path in job["cope_inputs"]]
        try:
            existing = _check_destinations(paths)
            if existing and not overwrite:
                refusal = {
                    "job_id": job_id, "status": "refused", "reason": "planned_outputs_exist", "paths": existing,
                }
                result["overwrite_refusal_rows"].append(refusal)
                result["failed_job_rows"].append({
                    "job_id": job_id, "status": "failed", "reason": "overwrite_refused",
                    "overwrite_refusal": refusal,
                })
                continue
            transaction = RoiRuntimeOutputTransaction(
                [RoiRuntimeOutput(path, kind) for kind, path in paths.items()],
                existing_output="replace" if overwrite else "fail",
            )
            _check_sources(inputs, revisions)
            _validate_images(inputs)
            ready.append((job, inputs, transaction))
        except Exception as exc:
            message = f"Preflight failed for {job_id}: {_exception_summary(exc)}"
            result["errors"].append(message)
            result["failed_job_rows"].append({
                "job_id": job_id, "status": "failed", "reason": "preflight_failed", "error": message,
            })
    if result["failed_job_rows"]:
        result["status"] = "error"
        return result

    command_runner = _subprocess_runner if runner is None else runner
    for job, inputs, transaction in ready:
        job_id = job["job_id"]
        records = []
        checks = []
        attempt = {
            "job_id": job_id, "status": "attempted", "work_dir": job["work_dir"],
            "output_dir": job["output_dir"], "overwrite": overwrite,
        }
        result["execution_attempt_rows"].append(attempt)
        outcome = None
        try:
            with transaction:
                outcome = _stage_job(
                    job, inputs, revisions, products[job_id], transaction, command_runner, records, checks,
                )
        except Exception as exc:
            message = f"Fixed-effects job {job_id}: {_exception_summary(exc)}"
            if outcome and outcome["status"] == "completed":
                result["warnings"].append(f"Products committed but staging cleanup failed. {message}")
            else:
                result["errors"].append(message)
                outcome = {"status": "failed", "reason": "job_failed", "error": message}
        outcome["job_id"] = job_id
        result["command_records"].extend(records)
        result["expected_output_check_rows"].extend(checks)
        result["completed_job_rows" if outcome["status"] == "completed" else "failed_job_rows"].append(outcome)
        try:
            _record_provenance(result, job, attempt, records, checks, outcome)
        except (OSError, RuntimeError, ValueError) as exc:
            result["warnings"].append(f"Could not write execution record for {job_id}: {exc}")

    result["executed"] = bool(result["command_records"])
    result["status"] = _execution_status(result)
    return result


def _empty_execution_result(
    *,
    validation: Mapping[str, Any],
    missing_input_policy: str,
    overwrite: bool,
    root_ref_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "status": "not_run",
        "executed": False,
        "missing_input_policy": missing_input_policy,
        "overwrite": overwrite,
        "selected_job_count": 0,
        "validation": dict(validation),
        "errors": [],
        "warnings": list(validation["warnings"]),
        "execution_attempt_rows": [],
        "command_records": [],
        "skipped_job_rows": [],
        "failed_job_rows": [],
        "completed_job_rows": [],
        "expected_output_check_rows": [],
        "overwrite_refusal_rows": [],
        "provenance_rows": [],
        "root_ref_rows": list(root_ref_rows),
    }


def _check_suffix(path: Path) -> None:
    if path.name.endswith(".nii.gz"):
        other = path.with_suffix("")
    elif path.suffix == ".nii":
        other = path.with_suffix(".nii.gz")
    else:
        return
    if os.path.lexists(other):
        raise ValueError(f"Remove the ambiguous alternate NIfTI path {other} before using {path}.")


def _regular_file(path: Path) -> dict[str, Any]:
    _check_suffix(path)
    info = path.lstat()
    if path.resolve() != path or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_size:
        raise ValueError(f"Expected a nonempty regular file without links at {path}.")
    return _file_revision(path, path, info)


def _require_fresh(path: Path) -> None:
    _check_suffix(path)
    if path.resolve() != path or os.path.lexists(path):
        raise ValueError(f"Expected a fresh, unredirected staging path at {path}.")


def _check_destinations(paths: Mapping[str, Path]) -> list[dict[str, str]]:
    existing = []
    for kind, path in paths.items():
        _check_suffix(path)
        if path.resolve() != path:
            raise ValueError(f"Redirected fixed-effects destination: {path}.")
        if os.path.lexists(path):
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(f"Unsafe fixed-effects destination: {path}.")
            existing.append({"path_kind": kind, "path": str(path), "status": "exists"})
    return existing


def _check_sources(inputs: Sequence[Mapping[str, Any]], revisions: Mapping[str, Any]) -> None:
    for row in inputs:
        for key in ("design_path", "mask_path", "cope_path", "varcope_path"):
            path = Path(row[key])
            resolved = path.resolve()
            previous = revisions[str(path)]
            info = resolved.stat()
            current = _file_revision(path, resolved, info)
            if not stat.S_ISREG(info.st_mode) or previous.get("resolved", str(path)) != str(resolved):
                raise ValueError(f"Replaced localizer input {path}. Regenerate the plan.")
            if key == "design_path":
                current["sha256"] = sha256(path.read_bytes()).hexdigest()
                current["contrasts"] = previous["contrasts"]
            else:
                _check_suffix(path)
                if path != resolved:
                    _check_suffix(resolved)
            if previous != current:
                raise ValueError(f"Changed localizer input {path}. Regenerate the plan.")


def _validate_images(inputs: Sequence[Mapping[str, Any]]) -> None:
    from . import _localizer_ffx_images as images

    reference, support = images.read_mask(Path(inputs[0]["mask_path"]))
    for index, row in enumerate(inputs):
        if index:
            images.check_mask(Path(row["mask_path"]), reference, support)
        images.estimate(Path(row["cope_path"]), reference, support, variance=False)
        images.estimate(Path(row["varcope_path"]), reference, support, variance=True)


def _stage_job(
    job: Mapping[str, Any],
    inputs: Sequence[Mapping[str, Any]],
    revisions: Mapping[str, Any],
    paths: Mapping[str, Path],
    transaction: RoiRuntimeOutputTransaction,
    runner: CommandRunner,
    records: list[dict[str, Any]],
    checks: list[dict[str, Any]],
) -> dict[str, Any]:
    from . import _localizer_ffx_images as images

    candidates = {kind: transaction.candidate_path(path) for kind, path in paths.items()}
    work = candidates["design_file"].parent
    output = candidates["output_cope"].parent
    design = fixed_effects_design_paths(work)
    for path, text in _fixed_effects_design_files(design, len(inputs)).items():
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
    plan = build_fixed_effects_command_plan(
        cope_inputs=job["cope_inputs"], varcope_inputs=job["varcope_inputs"], mask_path=job["mask_path"],
        work_dir=work, output_dir=output, design_file=design.design_mat, t_contrast_file=design.design_con,
        merged_cope_path=candidates["merged_cope"], merged_varcope_path=candidates["merged_varcope"],
    )
    # The design writer and FLAMEO each produce siblings. Promote only named files.
    staged = dict(candidates)
    staged.update(
        t_contrast_file=design.design_con, cov_split_file=design.design_grp,
        output_cope=output / "stats/cope1.nii.gz", output_varcope=output / "stats/varcope1.nii.gz",
    )
    verified = {path: _regular_file(path) for path in (design.design_mat, design.design_con, design.design_grp)}
    _check_sources(inputs, revisions)
    reference, support = images.read_mask(Path(job["mask_path"]))
    targets = (plan.merged_cope_path, plan.merged_varcope_path, output / "stats")
    for index, command in enumerate(plan.commands):
        _require_fresh(targets[index])
        record = _run_command(command, command_index=index, job_id=job["job_id"], runner=runner)
        record["planned_argv"] = job["commands"][index]
        records.append(record)
        if record["status"] != "ok":
            return {
                "status": "failed", "reason": "command_failed", "failed_command_index": index,
                "failed_command": record, "skipped_command_count": len(plan.commands) - index - 1,
            }
        _check_sources(inputs, revisions)
        for path, revision in verified.items():
            if _regular_file(path) != revision:
                raise ValueError(f"Staged file changed after validation: {path}.")
        if index < 2:
            stack = targets[index]
            verified[stack] = _regular_file(stack)
            images.check_stack(stack, command[3:], reference, support, variance=index == 1)

    if all(staged[k].is_file() for k in ("output_cope", "output_varcope")):
        for kind in ("output_cope", "output_varcope"):
            _regular_file(staged[kind])
            images.estimate(staged[kind], reference, support, variance=kind == "output_varcope")
        _require_fresh(staged["output_mask"])
        images.write_mask(staged["output_mask"], reference, support)
        _regular_file(staged["output_mask"])
    for kind in sorted(_EXPECTED_OUTPUT_KINDS):
        checks.append({
            "job_id": job["job_id"], "path_kind": kind, "path": str(paths[kind]),
            "staged_path": str(staged[kind]), "published": False,
            "status": "present" if staged[kind].is_file() else "missing",
        })
    missing = [row for row in checks if row["status"] == "missing"]
    if missing:
        return {"status": "failed", "reason": "missing_expected_outputs", "missing_expected_outputs": missing}

    _check_destinations(paths)
    for kind, path in staged.items():
        if path != candidates[kind]:
            _require_fresh(candidates[kind])
            os.replace(path, candidates[kind])
    transaction.promote()
    for check in checks:
        check["published"] = True
    return {"status": "completed", "expected_outputs": checks}


def _run_command(
    command: Sequence[str],
    *,
    command_index: int,
    job_id: str,
    runner: CommandRunner,
) -> dict[str, Any]:
    argv = list(command)
    returncode = None
    stdout = stderr = error = ""
    try:
        sent = argv.copy()
        outcome = runner(sent)
        if sent != argv:
            raise ValueError("Runner changed the supplied command.")
        returncode = process_returncode(outcome, argv)
        if isinstance(outcome, Mapping):
            stdout = _summary_text(outcome.get("stdout"))
            stderr = _summary_text(outcome.get("stderr"))
        else:
            stdout = _summary_text(getattr(outcome, "stdout", ""))
            stderr = _summary_text(getattr(outcome, "stderr", ""))
        if returncode:
            error = f"Command returned non-zero exit status {returncode}."
    except Exception as exc:
        error = _exception_summary(exc)
    return {
        "job_id": job_id,
        "command_index": command_index,
        "argv": argv,
        "status": "failed" if error else "ok",
        "returncode": returncode,
        "stdout": stdout,
        "stderr": stderr,
        "stdout_summary": stdout,
        "stderr_summary": stderr,
        "error": error,
    }


def _record_provenance(
    result: dict[str, Any],
    job: Mapping[str, Any],
    attempt_row: Mapping[str, Any],
    command_records: Sequence[Mapping[str, Any]],
    output_checks: Sequence[Mapping[str, Any]],
    outcome: Mapping[str, Any],
) -> None:
    work_dir = Path(job["work_dir"])
    if work_dir.resolve() != work_dir:
        raise ValueError(f"Redirected provenance directory {work_dir}.")
    work_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "job": job, "attempt": attempt_row, "commands": command_records,
        "expected_output_checks": output_checks, "outcome": outcome,
    }
    text = json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n"
    base = work_dir / _PROVENANCE_BASENAME
    for index in range(10000):
        path = base if index == 0 else base.with_stem(f"{base.stem}-{index}")
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text)
        except FileExistsError:
            continue
        result["provenance_rows"].append({
            "job_id": job["job_id"], "status": "written", "path": str(path), "work_dir": str(work_dir),
        })
        return
    raise RuntimeError(f"No unused provenance filename in {work_dir}.")


def _execution_status(result: Mapping[str, Any]) -> str:
    if result["errors"] or result["failed_job_rows"] or result["overwrite_refusal_rows"]:
        return "error"
    if result["skipped_job_rows"] or result["warnings"]:
        return "warning"
    if result["completed_job_rows"]:
        return "ok"
    return "not_run"


def _subprocess_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(part) for part in argv],
        text=True,
        capture_output=True,
        check=False,
    )


def _summary_text(value: Any, *, limit: int = 4000) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + "...[truncated]"


def _exception_summary(exc: BaseException) -> str:
    cause = f" ({exc.__cause__})" if exc.__cause__ is not None else ""
    return f"{type(exc).__name__}: {exc}{cause}"


__all__ = [
    "CommandRunner",
    "execute_localizer_fixed_effects_plan",
    "select_executable_localizer_ffx_jobs",
    "validate_localizer_fixed_effects_execution_plan",
]
