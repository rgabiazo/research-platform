"""Exercise the rendered reservation commands on a synthetic directory tree."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from unittest import mock
from uuid import UUID

import pytest

from research_platform.hpc import remote, workspace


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


def test_occupied_workspace_does_not_create_run_directory(tmp_path):
    assert _prepare(_plan(tmp_path, "first")) == 0
    claim = tmp_path / "shared/.rp-workspace-in-use"
    original = list(claim.iterdir())

    assert _prepare(_plan(tmp_path, "second")) != 0
    assert not (tmp_path / "runs/second").exists()
    assert list(claim.iterdir()) == original


def test_dangling_workspace_reservation_does_not_create_run_directory(tmp_path):
    claim = tmp_path / "shared/.rp-workspace-in-use"
    claim.parent.mkdir()
    claim.symlink_to(tmp_path / "missing")

    assert _prepare(_plan(tmp_path, "first")) != 0
    assert not (tmp_path / "runs/first").exists()
    assert claim.is_symlink()


def test_existing_run_does_not_claim_an_idle_workspace(tmp_path):
    run = tmp_path / "runs/first"
    run.mkdir(parents=True)
    (run / "earlier").touch()

    assert _prepare(_plan(tmp_path, "first")) != 0
    assert not (tmp_path / "shared/.rp-workspace-in-use").exists()
    assert (run / "earlier").exists()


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


@pytest.mark.parametrize("operation,offset", [("mkdir", 2), ("rsync", 3)])
@pytest.mark.parametrize("kind", ["nonzero", "exception", "empty-exception", "missing", "boolean", "wrong-argv"])
def test_sync_transfer_reports_partial_child_failures(monkeypatch, capsys, operation, offset, kind):
    actions = [
        {"mkdir_command": ["mkdir", name], "rsync_command": ["push", name], "destination_path": name}
        for name in ("first", "second", "last")
    ]
    commands = [[op, name] for name in ("first", "second") for op in ("mkdir", "push")]
    command = commands[offset]
    malformed = "incorrect child command or invalid exit status"
    failure, status, reason = {
        "nonzero": (subprocess.CompletedProcess(command, 23), 23, None),
        "exception": (OSError("transport lost"), 1, "transport lost"),
        "empty-exception": (OSError(), 1, ""),
        "missing": (None, 1, malformed),
        "boolean": (subprocess.CompletedProcess(command, False), 1, malformed),
        "wrong-argv": (subprocess.CompletedProcess([], 0), 1, malformed),
    }[kind]
    child = mock.Mock(side_effect=[subprocess.CompletedProcess(cmd, 0) for cmd in commands[:offset]] + [failure])
    monkeypatch.setattr(subprocess, "run", child)

    result = workspace.transfer_sync_entries(actions, check_source=lambda action: None)

    assert result is not None
    assert (result.operation, result.destination, result.reason, result.status) == (
        operation, "second", reason, status,
    )
    assert (result.completed, result.unattempted) == (1, 1)
    assert child.call_args_list == [mock.call(cmd, check=False, text=True) for cmd in commands[:offset + 1]]
    assert capsys.readouterr() == ("", "")


def test_sync_transfer_checks_complete_guarded_actions_in_order(monkeypatch):
    actions = [
        {
            "mkdir_command": ["ssh", "mkdir -p /shared"],
            "rsync_command": ["push", "file"],
            "destination_path": "/shared/file",
            "metadata": {"entry": number},
        }
        for number in range(3)
    ]
    owner = "/shared/.rp-workspace-in-use/sync-00000000000000000000000000000001"
    claim = ["ssh", f"mkdir -p /shared && mkdir /shared/.rp-workspace-in-use && mkdir {owner} && mkdir -p /shared"]
    release = ["ssh", f"rmdir {owner} && rmdir /shared/.rp-workspace-in-use"]
    first = actions[0] | {"mkdir_command": claim}
    events = []

    def child(command, **kwargs):
        assert kwargs == {"check": False, "text": True}
        assert all(command is not action[key] for action in actions for key in ("mkdir_command", "rsync_command"))
        events.append(("child", command))
        return subprocess.CompletedProcess(command, 0)

    def transfer(guarded):
        assert guarded == [first, *actions[1:]]
        result = workspace.transfer_sync_entries(
            guarded, check_source=lambda action: events.append(("guard", action))
        )
        assert result is None
        return 0

    monkeypatch.setattr(subprocess, "run", child)
    monkeypatch.setattr(workspace, "uuid4", lambda: UUID(int=1))
    assert workspace.run_sync("/shared", actions, transfer) == 0
    assert events == [
        ("child", claim), ("guard", first), ("child", ["push", "file"]),
        ("child", ["ssh", "mkdir -p /shared"]), ("guard", actions[1]), ("child", ["push", "file"]),
        ("guard", actions[2]), ("child", ["push", "file"]), ("child", release),
    ]
    assert actions[0]["mkdir_command"] == ["ssh", "mkdir -p /shared"]


@pytest.mark.parametrize("error", [ValueError, OSError, RuntimeError, KeyboardInterrupt])
def test_sync_transfer_checks_source_even_after_skipped_mkdir(monkeypatch, capsys, error):
    actions = [
        {"mkdir_command": ["mkdir", "shared"], "rsync_command": ["push", name], "destination_path": name}
        for name in ("first", "second", "last")
    ]
    events = []

    def child(command, **kwargs):
        events.append(command)
        return subprocess.CompletedProcess(command, 0)

    def check_source(action):
        events.append(action)
        if action is actions[1]:
            raise error("source changed")

    monkeypatch.setattr(subprocess, "run", child)
    if error in (ValueError, OSError):
        result = workspace.transfer_sync_entries(actions, check_source=check_source)
        assert result is not None
        assert (result.operation, result.destination, result.reason, result.status) == (
            "rsync", "second", "source changed", 1,
        )
        assert (result.completed, result.unattempted) == (1, 1)
    else:
        with pytest.raises(error, match="source changed"):
            workspace.transfer_sync_entries(actions, check_source=check_source)
    assert events == [["mkdir", "shared"], actions[0], ["push", "first"], actions[1]]
    assert capsys.readouterr() == ("", "")


def test_sync_transfer_rejects_child_mutation_without_changing_action(monkeypatch):
    action = {"mkdir_command": ["mkdir", "shared"], "rsync_command": ["push", "file"], "destination_path": "file"}

    def child(command, **kwargs):
        command.append("extra")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", child)
    check_source = mock.Mock()
    result = workspace.transfer_sync_entries([action], check_source=check_source)
    assert result is not None
    assert result.operation == "mkdir"
    assert result.reason == "incorrect child command or invalid exit status"
    assert action["mkdir_command"] == ["mkdir", "shared"]
    check_source.assert_not_called()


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
