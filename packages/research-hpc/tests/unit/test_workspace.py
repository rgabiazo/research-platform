"""Exercise the rendered reservation commands on a synthetic directory tree."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

from research_platform.hpc import remote


def _plan(root: Path, name: str, workspace: str = "shared"):
    manifest = {
        "hpc": {
            "ssh_host": "example-hpc", "remote_run_root": str(root / "runs" / name),
            "remote_workspace_root": str(root / workspace),
        },
        "provision": {"scopes": [{"name": "common", "entries": [
            {"label": "code", "source": "code", "destination": "packages", "kind": "directory"}
        ]}]},
    }
    return remote.render_stage_commands(
        workspace_root=root, run_root=root / name, manifest=manifest, exclude_file=None,
    )


def _prepare(plan):
    command = plan["prepare_commands"][0][-1]
    return subprocess.run(["sh", "-c", command], check=False).returncode


def test_only_one_run_can_stage_to_the_same_workspace(tmp_path):
    plans = [_plan(tmp_path, name) for name in ("first", "second")]
    with ThreadPoolExecutor(2) as workers:
        attempts = list(workers.map(_prepare, plans))
    assert attempts.count(0) == 1
    # The winning transfer may be interrupted, or its reader may still be queued.
    assert _prepare(_plan(tmp_path, "third")) != 0
    assert _prepare(_plan(tmp_path, "fourth", "separate")) == 0


def test_submit_requires_its_original_workspace_reservation(tmp_path):
    plan = _plan(tmp_path, "one")
    assert _prepare(plan) == 0
    # A shell function records a simulated scheduler call without contacting a scheduler.
    submit = "sbatch() { echo issued; }; " + plan["submit_command"][-1]
    claim = tmp_path / "shared/.rp-workspace-in-use"
    owner, = claim.iterdir()
    moved = owner.rename(claim / "other")
    assert subprocess.run(["sh", "-c", submit], capture_output=True).stdout == b""
    moved.rename(owner)
    assert subprocess.run(["sh", "-c", submit], capture_output=True).stdout == b"issued\n"
    assert subprocess.run(["sh", "-c", submit], capture_output=True).stdout == b""


def test_sync_releases_only_its_own_successful_reservation(tmp_path):
    from research_platform.hpc.workspace import run_sync

    shared = str(tmp_path / "shared")
    claim = tmp_path / "shared/.rp-workspace-in-use"
    actions = [{"mkdir_command": ["sh", "-c", "true"]}]

    def transfer(guarded):
        return subprocess.run(guarded[0]["mkdir_command"], check=False).returncode

    assert run_sync(shared, actions, transfer) == 0
    assert not claim.exists()
    assert _prepare(_plan(tmp_path, "one")) == 0
    owner, = claim.iterdir()
    assert run_sync(shared, actions, transfer) != 0
    assert owner.exists()
    external = [actions[0] | {"destination_path": str(tmp_path / "shared/data")}]
    assert run_sync(str(tmp_path / "another"), external, transfer) != 0
    assert owner.exists()
    assert run_sync(str(tmp_path / "other"), actions, lambda entries: transfer(entries) or 23) == 23
    assert _prepare(_plan(tmp_path, "two", "other")) != 0


def test_stage_cannot_write_outside_the_reserved_workspace(tmp_path, monkeypatch):
    source = tmp_path / "code"
    source.mkdir()
    plan = _plan(tmp_path, "one")
    target = str(tmp_path / "another/packages")
    push = plan["push_commands"][1]
    push["destination"] = target
    push["command"][-1] = f"example-hpc:{target}/"
    plan["prepare_commands"][0][-1] = plan["prepare_commands"][0][-1].replace(str(tmp_path / "shared/packages"), target)
    calls = []

    def success(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", success)
    assert not remote.execute_stage_plan(plan)["ok"]
    assert not calls
