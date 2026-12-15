"""Execute planned localizer subject-level fixed-effects jobs.

The only mutating public API in this module is
``execute_localizer_fixed_effects_plan``. Validation and selection helpers are
read-only and consume the plan emitted by ``research_platform.neuro.localizer_ffx``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
import json
import subprocess

from research_platform.neuro.fsl.flame import write_fixed_effects_design
from research_platform.neuro.localizer_ffx import LocalizerFixedEffectsPlan, _replay_plan
from research_platform.utils.text import optional_text as _optional_text


CommandRunner = Callable[[Sequence[str]], Any]

_PLANNED_FILE_PATH_KINDS = frozenset(
    {
        "design_file",
        "t_contrast_file",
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

    ``runner`` receives each planned command as an argv list. The default runner
    uses ``subprocess.run`` with ``shell=False`` and captures stdout/stderr.
    """

    policy = str(missing_input_policy).strip().casefold()
    validation, payload = _review_plan(plan, skip_missing=policy == "skip")
    result = _empty_execution_result(
        validation=validation,
        missing_input_policy=policy,
        overwrite=bool(overwrite),
        root_ref_rows=validation["root_ref_rows"],
    )

    if policy not in {"fail", "skip"}:
        result["status"] = "error"
        result["errors"].append("missing_input_policy must be 'fail' or 'skip'.")
        return _json_safe(result)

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
        return _json_safe(result)

    output_rows_by_job: dict[str, list[dict[str, Any]]] = {}
    for row in payload["output_path_rows"]:
        output_rows_by_job.setdefault(row["job_id"], []).append(row)
    command_runner = runner or _subprocess_runner
    selected_jobs = [job for job in payload["ffx_job_rows"] if job["job_id"] not in blocked]
    result["executed"] = bool(selected_jobs)
    result["selected_job_count"] = len(selected_jobs)

    for job in selected_jobs:
        job_id = str(job["job_id"])
        planned_output_rows = output_rows_by_job.get(job_id, ())
        work_dir = Path(str(job["work_dir"])).resolve()
        output_dir = Path(str(job["output_dir"])).resolve()
        job_command_records: list[dict[str, Any]] = []
        job_output_checks: list[dict[str, Any]] = []
        attempt_row = {
            "job_id": job_id,
            "status": "attempted",
            "work_dir": str(work_dir),
            "output_dir": str(output_dir),
            "overwrite": bool(overwrite),
        }
        result["execution_attempt_rows"].append(attempt_row)

        existing_rows = _existing_planned_file_rows(job, planned_output_rows)
        if existing_rows and not overwrite:
            refusal = {
                "job_id": job_id,
                "status": "refused",
                "reason": "planned_outputs_exist",
                "paths": existing_rows,
            }
            failed = {
                "job_id": job_id,
                "status": "failed",
                "reason": "overwrite_refused",
                "overwrite_refusal": refusal,
            }
            result["overwrite_refusal_rows"].append(refusal)
            result["failed_job_rows"].append(failed)
            _record_provenance(result, job, attempt_row, job_command_records, job_output_checks, failed)
            continue

        if overwrite:
            removal_error = _remove_existing_planned_files(job, planned_output_rows)
            if removal_error is not None:
                failed = {
                    "job_id": job_id,
                    "status": "failed",
                    "reason": "overwrite_failed",
                    "error": removal_error,
                }
                result["failed_job_rows"].append(failed)
                _record_provenance(result, job, attempt_row, job_command_records, job_output_checks, failed)
                continue

        try:
            work_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            write_fixed_effects_design(work_dir, n_inputs=len(job["cope_inputs"]))
        except OSError as exc:
            failed = {
                "job_id": job_id,
                "status": "failed",
                "reason": "design_write_failed",
                "error": _exception_summary(exc),
            }
            result["failed_job_rows"].append(failed)
            _record_provenance(result, job, attempt_row, job_command_records, job_output_checks, failed)
            continue

        failed_command: dict[str, Any] | None = None
        commands = job["commands"]
        for command_index, command in enumerate(commands):
            record = _run_command(
                command,
                command_index=command_index,
                job_id=job_id,
                runner=command_runner,
            )
            job_command_records.append(record)
            result["command_records"].append(record)
            if record["status"] != "ok":
                failed_command = record
                break

        if failed_command is not None:
            failed = {
                "job_id": job_id,
                "status": "failed",
                "reason": "command_failed",
                "failed_command_index": failed_command["command_index"],
                "failed_command": failed_command,
                "skipped_command_count": len(commands) - int(failed_command["command_index"]) - 1,
            }
            result["failed_job_rows"].append(failed)
            _record_provenance(result, job, attempt_row, job_command_records, job_output_checks, failed)
            continue

        job_output_checks = _expected_output_checks(job, planned_output_rows)
        result["expected_output_check_rows"].extend(job_output_checks)
        missing_expected = [row for row in job_output_checks if row["status"] != "present"]
        if missing_expected:
            failed = {
                "job_id": job_id,
                "status": "failed",
                "reason": "missing_expected_outputs",
                "missing_expected_outputs": missing_expected,
            }
            result["failed_job_rows"].append(failed)
            _record_provenance(result, job, attempt_row, job_command_records, job_output_checks, failed)
            continue

        completed = {
            "job_id": job_id,
            "status": "completed",
            "expected_outputs": job_output_checks,
        }
        result["completed_job_rows"].append(completed)
        _record_provenance(result, job, attempt_row, job_command_records, job_output_checks, completed)

    result["status"] = _execution_status(result)
    return _json_safe(result)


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


def _output_rows_by_kind(output_rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in output_rows:
        kind = _optional_text(row.get("path_kind"))
        if kind is not None:
            rows[kind] = dict(row)
    return rows


def _existing_planned_file_rows(
    job: Mapping[str, Any],
    output_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    work_dir = Path(str(job["work_dir"])).resolve()
    output_dir = Path(str(job["output_dir"])).resolve()
    existing: list[dict[str, str]] = []
    for row in output_rows:
        kind = _optional_text(row.get("path_kind"))
        path_text = _optional_text(row.get("path"))
        if kind not in _PLANNED_FILE_PATH_KINDS or path_text is None:
            continue
        path = Path(path_text).resolve()
        if not (_is_relative_to(path, work_dir) or _is_relative_to(path, output_dir)):
            existing.append({"path_kind": str(kind), "path": str(path), "status": "outside_planned_directories"})
        elif path.exists():
            existing.append({"path_kind": str(kind), "path": str(path), "status": "exists"})
    return existing


def _remove_existing_planned_files(
    job: Mapping[str, Any],
    output_rows: Sequence[Mapping[str, Any]],
) -> str | None:
    work_dir = Path(str(job["work_dir"])).resolve()
    output_dir = Path(str(job["output_dir"])).resolve()
    for row in output_rows:
        kind = _optional_text(row.get("path_kind"))
        path_text = _optional_text(row.get("path"))
        if kind not in _PLANNED_FILE_PATH_KINDS or path_text is None:
            continue
        path = Path(path_text).resolve()
        if not (_is_relative_to(path, work_dir) or _is_relative_to(path, output_dir)):
            return f"Refusing to overwrite {path}; it is outside planned work/output directories."
        if path.exists() and not path.is_file() and not path.is_symlink():
            return f"Refusing to overwrite non-file planned path: {path}."
        if path.exists():
            try:
                path.unlink()
            except OSError as exc:
                return _exception_summary(exc)
    return None


def _run_command(
    command: Sequence[str],
    *,
    command_index: int,
    job_id: str,
    runner: CommandRunner,
) -> dict[str, Any]:
    argv = [str(part) for part in command]
    try:
        outcome = runner(argv)
    except Exception as exc:  # pragma: no cover - exercised through tests, not branch-specific.
        return {
            "job_id": job_id,
            "command_index": command_index,
            "argv": argv,
            "status": "failed",
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "stdout_summary": "",
            "stderr_summary": "",
            "error": _exception_summary(exc),
        }

    returncode = _returncode(outcome)
    stdout = _summary_text(getattr(outcome, "stdout", ""))
    stderr = _summary_text(getattr(outcome, "stderr", ""))
    return {
        "job_id": job_id,
        "command_index": command_index,
        "argv": argv,
        "status": "ok" if returncode == 0 else "failed",
        "returncode": returncode,
        "stdout": stdout,
        "stderr": stderr,
        "stdout_summary": stdout,
        "stderr_summary": stderr,
        "error": "" if returncode == 0 else f"Command returned non-zero exit status {returncode}.",
    }


def _expected_output_checks(
    job: Mapping[str, Any],
    output_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    rows_by_kind = _output_rows_by_kind(output_rows)
    checks: list[dict[str, str]] = []
    for kind in sorted(_EXPECTED_OUTPUT_KINDS):
        path = Path(str(rows_by_kind[kind]["path"])).resolve()
        checks.append(
            {
                "job_id": str(job["job_id"]),
                "path_kind": kind,
                "path": str(path),
                "status": "present" if path.is_file() else "missing",
            }
        )
    return checks


def _record_provenance(
    result: dict[str, Any],
    job: Mapping[str, Any],
    attempt_row: Mapping[str, Any],
    command_records: Sequence[Mapping[str, Any]],
    output_checks: Sequence[Mapping[str, Any]],
    outcome: Mapping[str, Any],
) -> None:
    work_dir = Path(str(job["work_dir"])).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    path = _next_provenance_path(work_dir)
    payload = _json_safe(
        {
            "job": dict(job),
            "attempt": dict(attempt_row),
            "commands": list(command_records),
            "expected_output_checks": list(output_checks),
            "outcome": dict(outcome),
        }
    )
    path.write_text(json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result["provenance_rows"].append(
        {
            "job_id": str(job["job_id"]),
            "status": "written",
            "path": str(path),
            "work_dir": str(work_dir),
        }
    )


def _next_provenance_path(work_dir: Path) -> Path:
    base = work_dir / _PROVENANCE_BASENAME
    if not base.exists():
        return base
    stem = base.name.removesuffix(".json")
    for index in range(1, 10000):
        candidate = work_dir / f"{stem}-{index}.json"
        if not candidate.exists():
            return candidate
    raise RuntimeError("Could not allocate a provenance JSON path.")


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


def _returncode(outcome: Any) -> int:
    if outcome is None:
        return 0
    if isinstance(outcome, int):
        return outcome
    value = getattr(outcome, "returncode", 0)
    try:
        return int(value)
    except (TypeError, ValueError):
        return 1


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
    return f"{type(exc).__name__}: {exc}"


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, set):
        return sorted(_json_safe(item) for item in value)
    return value


__all__ = [
    "CommandRunner",
    "execute_localizer_fixed_effects_plan",
    "select_executable_localizer_ffx_jobs",
    "validate_localizer_fixed_effects_execution_plan",
]
