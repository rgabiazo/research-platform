"""Retrieve remote runs through the simulated rsync boundary."""

import os
from pathlib import Path
import subprocess

import pytest

from research_platform.hpc.remote import build_pull_plan, execute_pull_plan


def pull_plan(root, destination):
    return build_pull_plan(
        workspace_root=root,
        run_root=root / "run",
        manifest={"run_id": root.name, "hpc": {"ssh_host": "host", "remote_run_root": "/remote/run"}},
        status={"state": "submitted"},
        exclude_file=None,
        destination=destination,
    )["report"]


def test_failed_pull_does_not_publish_or_merge(tmp_path, monkeypatch):
    destination = tmp_path / "exports" / "run"
    plan = pull_plan(tmp_path, destination)
    calls = []

    def transfer(argv, **kwargs):
        calls.append(argv)
        assert not destination.exists()
        (Path(argv[-1]) / "partial").write_text("partial")
        return subprocess.CompletedProcess(argv, 23)

    monkeypatch.setattr(subprocess, "run", transfer)
    result = execute_pull_plan(plan)
    assert not result["ok"]
    assert result["returncode"] == 23
    assert not destination.exists()
    assert not list(destination.parent.iterdir())

    destination.mkdir()
    old = destination / "earlier"
    old.write_text("keep")
    assert not execute_pull_plan(plan)["ok"]
    assert len(calls) == 1
    assert list(destination.iterdir()) == [old]
    assert old.read_text() == "keep"


@pytest.mark.parametrize("kind", ["empty", "symlink", "fifo", "unbound", "false", "interrupted"])
def test_pull_requires_safe_files_and_verified_transfer(tmp_path, monkeypatch, kind):
    destination = tmp_path / "export"
    plan = pull_plan(tmp_path, destination)

    def transfer(argv, **kwargs):
        target = Path(argv[-1])
        if kind != "empty":
            (target / "result").write_text("some result")
        if kind == "symlink":
            (target / "link").symlink_to("result")
        if kind == "fifo":
            os.mkfifo(target / "pipe")
        if kind == "interrupted":
            raise KeyboardInterrupt
        return subprocess.CompletedProcess([], 0) if kind == "unbound" else subprocess.CompletedProcess(
            argv, False if kind == "false" else 0,
        )

    monkeypatch.setattr(subprocess, "run", transfer)
    result = execute_pull_plan(plan)
    assert not result["ok"]
    assert result["returncode"] != 0
    assert not destination.exists()


def test_pull_publishes_once_and_refuses_busy_or_linked_destination(tmp_path, monkeypatch):
    destination = tmp_path / "export"
    plan = pull_plan(tmp_path, destination)
    destination.symlink_to(tmp_path / "missing")
    calls = []

    def transfer(argv, **kwargs):
        calls.append(argv)
        assert len(calls) == 1
        assert not destination.exists()
        assert not execute_pull_plan(plan)["ok"]
        target = Path(argv[-1])
        (target / "nested").mkdir()
        (target / "nested" / "result").write_text("complete")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", transfer)
    assert not execute_pull_plan(plan)["ok"]
    assert not calls
    destination.unlink()
    result = execute_pull_plan(plan)
    assert result["ok"]
    assert (destination / "nested" / "result").read_text() == "complete"
    assert not execute_pull_plan(plan)["ok"]
    assert len(calls) == 1


@pytest.mark.parametrize("field", ["remote_source", "connection", "destination", "pull_command"])
def test_pull_refuses_changed_plan_before_contacting_host(tmp_path, monkeypatch, field):
    plan = pull_plan(tmp_path, tmp_path / "export")
    replacement = {
        "remote_source": "/remote/different",
        "connection": plan["connection"] | {"target": "another-host"},
        "destination": str(tmp_path / "other"),
        "pull_command": [*plan["pull_command"][:-2], "another-host:/remote/run/", plan["pull_command"][-1]],
    }
    plan[field] = replacement[field]
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("Unexpected remote transfer"))
    result = execute_pull_plan(plan)
    assert not result["ok"]
    assert "changed" in result["error"]
    assert not (tmp_path / "export").exists()


def test_destination_created_during_transfer_is_preserved(tmp_path, monkeypatch):
    destination = tmp_path / "export"
    plan = pull_plan(tmp_path, destination)

    def transfer(argv, **kwargs):
        (Path(argv[-1]) / "result").write_text("new result")
        destination.mkdir()
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", transfer)
    assert not execute_pull_plan(plan)["ok"]
    assert not list(destination.iterdir())


def test_default_pull_refuses_redirected_parent_before_writing(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    target = tmp_path / "somewhere"
    target.mkdir()
    plan = pull_plan(tmp_path, None)
    (run / "hpc").symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("Unexpected remote transfer"))
    assert not execute_pull_plan(plan)["ok"]
    assert not list(target.iterdir())


def test_default_subpath_cannot_extend_a_previous_pull(tmp_path, monkeypatch):
    def transfer(argv, **kwargs):
        (Path(argv[-1]) / "result").write_text("complete")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", transfer)
    first = pull_plan(tmp_path, None)
    assert execute_pull_plan(first)["ok"]
    second = build_pull_plan(
        workspace_root=tmp_path, run_root=tmp_path / "run", status={}, exclude_file=None, subpath="new",
        manifest={"run_id": tmp_path.name, "hpc": {"ssh_host": "host", "remote_run_root": "/remote/run"}},
    )["report"]
    assert not execute_pull_plan(second)["ok"]
    assert not Path(second["destination"]).exists()


def test_nested_subpath_publishes_as_a_single_tree(tmp_path, monkeypatch):
    plan = build_pull_plan(
        workspace_root=tmp_path, run_root=tmp_path / "run", status={}, exclude_file=None, subpath="logs/tool",
        manifest={"run_id": "run", "hpc": {"ssh_host": "host", "remote_run_root": "/remote/run"}},
    )["report"]

    def transfer(argv, **kwargs):
        assert argv[-2] == "host:/remote/run/logs/tool/"
        (Path(argv[-1]) / "log").write_bytes(b"new")
        assert not (tmp_path / "run/hpc/pulled").exists()
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", transfer)
    result = execute_pull_plan(plan)
    assert result["ok"] and result["remote_completeness"] == "unverified"
    assert (tmp_path / "run/hpc/pulled/logs/tool/log").read_bytes() == b"new"
