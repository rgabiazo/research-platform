"""Run a fresh local BIDS workflow and verify its terminal evidence."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

from . import runtime_receipts, runtime_review
from .local_status import StatusPersistenceError, check_file, write_status_atomic
from .run_lifecycle import RunReservation
from .runtime_plan import _matches_command


def _launch(command: tuple[str, ...], workspace: Path) -> int:
    issued = list(command)
    result = subprocess.run(issued, cwd=workspace, check=False)
    if not _matches_command(issued, command) or not _matches_command(getattr(result, "args", None), command):
        raise ValueError("Snakemake process arguments are missing or inconsistent.")
    code = getattr(result, "returncode", None)
    if type(code) is not int or not -255 <= code <= 255:
        raise ValueError(f"Invalid Snakemake exit status {code!r}.")
    return code


def execute(reservation: RunReservation, workspace: Path, action: str, command: list[str]) -> tuple[int, str]:
    """Return a process code and diagnostic. Only a verified, durable success returns zero."""
    root = reservation.root
    files = reservation.published
    expected = tuple(command)

    def verify_controls(temporary: Path | None = None) -> None:
        reservation.verify()
        for name, (identity, data) in files.items():
            check_file(root / name, identity, data)

    review = None
    error = ""
    try:
        if shutil.which(expected[0]) is None:
            raise ValueError(f"{expected[0]} not found on PATH. Check your workflow environment.")
        verify_controls()
        run = runtime_review.inspect_run(workspace, action, None, str(root / "run-manifest.yaml"), None, False)
        if run.local_state != "running" or not _matches_command(run.manifest["execution"]["command"], expected):
            raise ValueError("Expected this local running manifest and its exact command.")
        run.verify_inputs()
        for path in (run.review, run.plan, run.preview, run.markers, run.completion):
            runtime_review.require_absent(path)
        verify_controls()
        code = _launch(expected, workspace)
        if code:
            error = f"Snakemake terminated by signal {-code}." if code < 0 else f"Snakemake exited with status {code}."
        else:
            verify_controls()
            review = runtime_review.load_plan_for_review(run)
            runtime_receipts.verify_completion(review)
    except KeyboardInterrupt:
        code, error = 130, "Local workflow interrupted."
    except subprocess.TimeoutExpired:
        code, error = 1, "Snakemake timed out. Check whether the workflow is still running."
    except (OSError, ValueError, TypeError, AttributeError, LookupError, ImportError, RecursionError,
            OverflowError, subprocess.SubprocessError) as exc:
        code, error = 1, f"Cannot verify local workflow completion. {exc}"

    status = {
        "run_id": root.name, "state": "failed" if code else "succeeded",
        "last_updated": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "job_id": "", "mode": "local",
    }
    try:
        write_status_atomic(
            run_root_path=root, root_identity=reservation.directories[root], files=files,
            status=status, verify=verify_controls,
            check_evidence=None if code else lambda: runtime_receipts.verify_completion(review),
        )
        verify_controls()
        if not code:
            # Only the authorized terminal status has changed since the engine finished.
            inputs = run.inputs | {root / "status.yaml": sha256(files["status.yaml"][1]).hexdigest()}
            runtime_receipts.verify_completion(replace(review, run=replace(run, inputs=inputs)))
            verify_controls()
    except (KeyboardInterrupt, StatusPersistenceError, OSError, ValueError, TypeError, AttributeError,
            LookupError, RecursionError, OverflowError) as exc:
        interrupted = isinstance(exc, KeyboardInterrupt) or isinstance(exc.__cause__, KeyboardInterrupt)
        code = 130 if interrupted else (code or 1)
        reason = "interrupted" if interrupted else "uncertain"
        error = f"{error} Terminal status {reason}. Inspect status.yaml and any temporary files. {exc}".strip()
    if error:
        error += " Preserve the run and check processes and outputs before using a fresh run ID."
    return code, error
