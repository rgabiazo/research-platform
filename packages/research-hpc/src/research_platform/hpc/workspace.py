"""Cooperative exclusion for transfers to a remote workspace."""

from hashlib import sha256
from pathlib import PurePosixPath
import shlex
import subprocess
from typing import Callable
from uuid import uuid4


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
