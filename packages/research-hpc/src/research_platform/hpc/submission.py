"""Render SLURM submissions and verify the reply from a single invocation."""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import PurePosixPath
from typing import Callable

from .workspace import run_owner


_PARSABLE = "sbatch --parsable submit.sbatch"
_LEGACY = "sbatch submit.sbatch"
_ID = r"([1-9][0-9]{0,9})"
_CLUSTER = r"([A-Za-z0-9][A-Za-z0-9_.-]*)"
_REPLIES = {
    _PARSABLE: re.compile(rf"{_ID}(?:;{_CLUSTER})?\n?"),
    _LEGACY: re.compile(rf"Submitted batch job {_ID}(?: on cluster {_CLUSTER})?\n?"),
}
_CONTRADICTORY_STDERR = re.compile(
    r"Submitted\s+batch\s+job\b|Batch\s+job\s+submission\s+failed\b"
    r"|^[^\S\n]*(?:sbatch:[^\S\n]*)?[0-9]+(?:;[^\n]*)?[^\S\n]*$",
    re.MULTILINE | re.IGNORECASE,
)
_SBATCH_ERROR = re.compile(r"\bsbatch:\s*(?:error:|fatal\b)", re.IGNORECASE)
# Slurm logs these temporary conditions at error level before retrying.
_RETRY_NOTICES = {
    "sbatch: error: Slurm job queue full, sleeping and retrying",
    "sbatch: error: Slurm temporarily unable to accept job, sleeping and retrying",
    "sbatch: error: Job creation temporarily disabled, retrying",
}
_UNCERTAIN = (
    "SLURM submission is uncertain. Do not resubmit. Check scheduler records and the remote run "
    "directory to determine whether the job was accepted."
)


def render_submit_command(remote_root: str, workspace: str | None = None) -> str:
    guard = f"test -d {shlex.quote(str(run_owner(workspace, remote_root)))} && " if workspace else ""
    return f"cd {shlex.quote(remote_root)} && {guard}mkdir .submission-attempt && {_PARSABLE}"


def render_stream_command(remote_root: str, size: int) -> str:
    root = shlex.quote(remote_root)
    parent = shlex.quote(str(PurePosixPath(remote_root).parent))
    return (
        f"mkdir -p {parent} && mkdir {root} && cd {root} && set -C && cat > submit.sbatch "
        f'&& test "$(wc -c < submit.sbatch)" -eq {size} && {_PARSABLE}'
    )


def _invocation(command: tuple[str, ...], stream_root: str | None, stdin: bytes | None) -> str | None:
    """Recognize only the submitted script, directly or in the rendered SSH command."""
    if not command or not all(isinstance(arg, str) and arg and "\0" not in arg for arg in command):
        return None
    if command[0] == "sbatch" and stream_root is None:
        return shlex.join(command)
    if (
        len(command) < 3 or command[0] != "ssh" or command[-2].startswith("-")
        or any(char.isspace() for char in command[-2])
    ):
        return None
    options = command[1:-2]
    if len(options) % 2 or any(option not in {"-p", "-i", "-o"} for option in options[::2]):
        return None
    remote = command[-1]
    if stream_root is not None:
        if not isinstance(stdin, bytes) or not stdin:
            return None
        return _PARSABLE if remote == render_stream_command(stream_root, len(stdin)) else None
    if remote in _REPLIES:
        return remote
    try:
        parts = shlex.split(remote)
    except ValueError:
        return None
    if len(parts) < 5 or parts[0] != "cd" or not parts[1]:
        return None
    workspace = None
    if parts[3:5] == ["test", "-d"] and len(parts) > 5:
        workspace = str(PurePosixPath(parts[5]).parent.parent)
    if remote == render_submit_command(parts[1], workspace):
        return _PARSABLE
    for invocation in _REPLIES:
        if remote == f"cd {shlex.quote(parts[1])} && {invocation}":
            return invocation
    return None


def _allocation(invocation: str, stdout: str, stderr: str) -> tuple[str, str] | None:
    match = _REPLIES[invocation].fullmatch(stdout)
    if not match or _CONTRADICTORY_STDERR.search(stderr):
        return None
    if any(_SBATCH_ERROR.search(line) and line not in _RETRY_NOTICES for line in stderr.splitlines()):
        return None
    job, cluster = match.groups(default="")
    return (job, cluster) if valid_allocation(job, cluster) else None


def valid_allocation(job: str, cluster: str) -> bool:
    if not isinstance(job, str) or not re.fullmatch(_ID, job):
        return False
    if not isinstance(cluster, str) or (cluster and not re.fullmatch(_CLUSTER, cluster)):
        return False
    # The low 26 bits identify the local job. The two largest IDs are reserved.
    number = int(job)
    return number <= 4294967293 and number & ((1 << 26) - 1) != 0 and cluster.lower() != "all"


def checked_submission(plan: dict, execute: Callable, *, raw: bool = False, stream_root: str | None = None) -> dict:
    """Keep the issued argv independent of the executor and recheck any reported allocation."""
    argv = plan.get("submit_command")
    command = tuple(argv) if isinstance(argv, list) else ()
    invocation = _invocation(command, stream_root, plan.get("stdin"))
    result = {
        "command": list(command), "ok": False, "returncode": 1,
        "job_id": "", "cluster": "", "stdout": "", "stderr": "",
    }
    if invocation not in _REPLIES:
        return result | {"executed": False, "error": "Unsupported SLURM submission command. Review the plan before execution."}
    try:
        reply = execute(plan | {"submit_command": list(command)})
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError, TypeError) as exc:
        return result | {"error": _UNCERTAIN, "stderr": str(exc)}
    if not isinstance(reply, dict):
        return result | {"error": _UNCERTAIN}

    code = reply.get("returncode")
    stdout, stderr = reply.get("stdout"), reply.get("stderr")
    result["stdout"] = stdout if isinstance(stdout, str) else ""
    result["stderr"] = stderr if isinstance(stderr, str) else ""
    if type(code) is int and 1 <= code <= 255:
        result["returncode"] = code
    if (
        type(code) is not int or code != 0 or reply.get("command") != result["command"]
        or not isinstance(stdout, str) or not isinstance(stderr, str)
        or reply.get("error") not in (None, "") or reply.get("ok", raw) is not True
        or reply.get("executed", True) is not True
    ):
        return result | {"error": _UNCERTAIN}
    allocation = _allocation(invocation, stdout, stderr)
    if allocation is None or (not raw and (reply.get("job_id"), reply.get("cluster", "")) != allocation):
        return result | {"error": _UNCERTAIN}
    return result | {"ok": True, "returncode": 0, "job_id": allocation[0], "cluster": allocation[1]}
