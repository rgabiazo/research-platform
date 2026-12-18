"""Cooperative exclusion for transfers to a remote workspace."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import PurePosixPath
import shlex
import subprocess
from typing import Callable
from uuid import uuid4

from .exclusions import command_exclusions, read_exclusion, verify_exclusions


def reservation(workspace: str) -> PurePosixPath:
    return PurePosixPath(workspace) / ".rp-workspace-in-use"


def run_owner(workspace: str, run: str) -> PurePosixPath:
    # Run names can repeat under different artifact roots.
    return reservation(workspace) / ("run-" + sha256(run.encode()).hexdigest())


def acquire(owner: PurePosixPath) -> str:
    return (
        f"mkdir -p {shlex.quote(str(owner.parent.parent))} && "
        f"mkdir {shlex.quote(str(owner.parent))} && mkdir {shlex.quote(str(owner))}"
    )


def _check_external_writers(workspace: str, actions: list[dict]) -> str:
    # A data sync may target an external root below another reserved workspace.
    # These observations complement, but cannot replace, coordination across sites.
    guarded = set()
    for action in actions:
        path = PurePosixPath(action.get("destination_path", workspace))
        if path.is_relative_to(workspace):
            continue
        guarded.update(reservation(str(parent)) for parent in (path, *path.parents))
    return "".join(f"test ! -e {shlex.quote(str(path))} && " for path in sorted(guarded))


def run_sync(workspace: str, actions: list[dict], transfer: Callable[[list[dict]], int]) -> int:
    """Hold the same reservation as staged jobs through the last sync transfer."""
    if not actions:
        return 0
    actions = [_review_exclusions(action) for action in actions]
    owner = reservation(workspace) / f"sync-{uuid4().hex}"
    first, *rest = actions
    *ssh, prepare = first["mkdir_command"]
    checks = _check_external_writers(workspace, actions)
    claim = [*ssh, f"{checks}{acquire(owner)} && {prepare}"]
    release = [*ssh, f"rmdir {shlex.quote(str(owner))} && rmdir {shlex.quote(str(owner.parent))}"]
    code = transfer([first | {"mkdir_command": claim}, *rest])
    if not code:
        try:
            reply = subprocess.run(release.copy(), check=False, text=True)
            if reply.args == release and type(reply.returncode) is int and reply.returncode == 0:
                return 0
        except (OSError, subprocess.SubprocessError, AttributeError):
            pass
    print(f"Sync incomplete or workspace release uncertain. Inspect {owner.parent} and active jobs before retrying.")
    return code or 1


@dataclass(frozen=True)
class _SyncFailure:
    operation: str
    destination: str
    reason: str | None
    status: int
    completed: int
    unattempted: int


def _review_exclusions(action: dict) -> dict:
    command = action.get("rsync_command")
    if command is None:
        return action
    evidence = action.get("exclude_evidence")
    if evidence is None:
        if action.get("exclude_files"):
            raise ValueError("Missing reviewed transfer exclusion files. Review the workspace and replan.")
        evidence = [read_exclusion(path) for path in command_exclusions(command)]
    verified = verify_exclusions(command, evidence)
    return action | {"exclude_evidence": verified} if verified else action


def transfer_sync_entries(
    actions: list[dict], *, check_source: Callable[[dict], None],
) -> _SyncFailure | None:
    """Execute guarded sync actions in order and return the first failure."""
    created_targets: set[tuple[str, ...]] = set()
    reviewed = []
    for index, action in enumerate(actions):
        try:
            reviewed.append(_review_exclusions(action))
        except (OSError, ValueError) as exc:
            return _SyncFailure("rsync", action["destination_path"], str(exc), 1, 0, len(actions) - index - 1)
    for index, action in enumerate(reviewed):
        for operation in ("mkdir", "rsync"):
            command = action[f"{operation}_command"]
            if operation == "mkdir" and tuple(command) in created_targets:
                continue
            try:
                if operation == "rsync":
                    evidence = action.get("exclude_evidence", [])
                    if not evidence:
                        verify_exclusions(command, [])
                    check_source(action)
                    if evidence:
                        verify_exclusions(command, evidence)
                result = subprocess.run(command.copy(), check=False, text=True)
                code = getattr(result, "returncode", None)
                if getattr(result, "args", None) != command or type(code) is not int or not 0 <= code <= 255:
                    raise ValueError("incorrect child command or invalid exit status")
                if not code:
                    if operation == "mkdir":
                        created_targets.add(tuple(command))
                    continue
                reason = None
            except (OSError, ValueError) as exc:
                code, reason = 1, str(exc)
            return _SyncFailure(
                operation=operation, destination=action["destination_path"], reason=reason,
                status=code, completed=index, unattempted=len(actions) - index - 1,
            )
    return None
