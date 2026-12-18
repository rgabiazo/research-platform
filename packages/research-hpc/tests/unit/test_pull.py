"""Retrieve remote runs through the simulated rsync boundary."""

import errno
import os
from pathlib import Path
import subprocess

import pytest

from research_platform.hpc import remote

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


@pytest.mark.parametrize("change", ["replacement", "truncation", "missing", "during-prepare"])
def test_pull_rechecks_selected_exclusion_file_and_allows_fresh_plan(tmp_path, monkeypatch, change):
    root = tmp_path.resolve()
    policy = root / "rules.txt"
    policy.write_text("private/\n")
    destination = root / "export"
    options = dict(workspace_root=root, run_root=root / "run", exclude_file=policy, destination=destination,
                   manifest={"run_id": "run", "hpc": {"ssh_host": "host", "remote_run_root": "/remote/run"}}, status={})
    plan = build_pull_plan(**options)["report"]
    calls = _record_transfers(monkeypatch)
    with monkeypatch.context() as patch:
        if change == "replacement":
            replacement = policy.with_suffix(".new")
            replacement.write_text("private/\n")
            replacement.replace(policy)
        elif change == "truncation":
            policy.write_bytes(b"")
        elif change == "missing":
            policy.unlink()
        else:
            probe = remote._probe_pull_publication

            def mutate(scratch):
                probe(scratch)
                policy.write_bytes(b"")

            patch.setattr(remote, "_probe_pull_publication", mutate)
        result = execute_pull_plan(plan)
    assert not result["ok"] and policy.name in result["error"]
    assert not calls and not destination.exists()
    assert not result["local_files_written"]
    assert not list(root.glob(".rp-pull-*"))
    assert not (root / ".export.rp-pull").exists()
    policy.write_text("private/\n")
    fresh = build_pull_plan(**options)["report"]
    assert execute_pull_plan(fresh)["ok"]
    assert len(calls) == 1 and str(policy) in calls[0]
    assert (destination / "result").read_text() == "complete"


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


def test_explicit_pull_cannot_extend_a_prior_export(tmp_path, monkeypatch):
    def transfer(argv, **kwargs):
        (Path(argv[-1]) / "file").write_text("data")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", transfer)
    root = tmp_path / "export"
    assert execute_pull_plan(pull_plan(tmp_path, root))["ok"]
    assert not execute_pull_plan(pull_plan(tmp_path, root / "new" / "subset"))["ok"]
    assert not (root / "new").exists()


@pytest.mark.parametrize("swap", ["ancestor", "parent"])
def test_pull_refuses_redirected_tree(tmp_path, monkeypatch, swap):
    plan = build_pull_plan(
        workspace_root=tmp_path, run_root=tmp_path / "run", status={}, exclude_file=None, subpath="logs/tool",
        manifest={"run_id": "run", "hpc": {"ssh_host": "host", "remote_run_root": "/remote/run"}},
    )["report"]
    root = Path(plan["publication_root"])

    def transfer(argv, **kwargs):
        target = Path(argv[-1])
        (target / "file").write_text("data")
        path = target.parent if swap == "ancestor" else root.parent
        moved = path.rename(tmp_path / "moved")
        path.symlink_to(moved, target_is_directory=True)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", transfer)
    assert not execute_pull_plan(plan)["ok"]
    assert not root.exists()


@pytest.mark.parametrize("source", ["-option", ".", "relative/*", "/remote/*", "/remote/../other"])
def test_pull_requires_a_literal_source(tmp_path, monkeypatch, source):
    plan = build_pull_plan(
        workspace_root=tmp_path, run_root=tmp_path / "run", status={}, exclude_file=None,
        manifest={"run_id": "run", "hpc": {"ssh_host": "host", "remote_run_root": source}},
    )["report"]
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("Unexpected transfer"))
    assert not execute_pull_plan(plan)["ok"]


def test_native_publication_refuses_an_empty_racing_destination_or_missing_backend(tmp_path, monkeypatch):
    from research_platform.hpc.remote import _directory, _publish_pull

    source = tmp_path / "incoming"
    source.mkdir()
    (source / "result").write_text("new")
    destination = tmp_path / "export"
    destination.mkdir()
    previous = _directory(destination)
    with pytest.raises(FileExistsError):
        _publish_pull(source, destination, _directory(tmp_path))
    assert _directory(destination) == previous
    assert not list(destination.iterdir())
    monkeypatch.setattr("ctypes.CDLL", lambda *args, **kwargs: object())
    with pytest.raises(ValueError, match="no-replace"):
        _publish_pull(source, tmp_path / "other", _directory(tmp_path))
    assert (source / "result").read_text() == "new"


def _record_transfers(monkeypatch):
    calls = []

    def transfer(argv, **kwargs):
        calls.append(argv)
        (Path(argv[-1]) / "result").write_text("complete")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", transfer)
    return calls


@pytest.mark.parametrize("condition", ["platform", "symbol", "filesystem", "replace"])
def test_pull_checks_no_replace_before_transfer_and_allows_retry(tmp_path, monkeypatch, condition):
    destination = tmp_path / "export"
    plan = pull_plan(tmp_path, destination)
    calls = _record_transfers(monkeypatch)

    def unsupported(*args):
        raise OSError(errno.ENOTSUP, "unsupported")

    with monkeypatch.context() as patch:
        if condition == "platform":
            patch.setattr("sys.platform", "unsupported")
        elif condition == "symbol":
            patch.setattr("ctypes.CDLL", lambda *args, **kwargs: object())
        elif condition == "filesystem":
            patch.setattr(remote, "_publish_pull", unsupported)
        else:
            # Simulate a filesystem that ignores the no-replace flag.
            patch.setattr(remote, "_publish_pull", lambda source, target, _: source.replace(target))
        result = execute_pull_plan(plan)
    assert not calls
    assert not result["ok"] and "no-replace" in result["error"]
    assert not result["local_files_written"] and not list(tmp_path.iterdir())
    assert execute_pull_plan(plan)["ok"]
    assert len(calls) == 1
    assert (destination / "result").read_text() == "complete"


@pytest.mark.parametrize("reason", [errno.ENOTSUP, errno.EINVAL, errno.EPERM, errno.ENOSYS, errno.EEXIST])
def test_definite_late_refusal_releases_only_this_reservation(tmp_path, monkeypatch, reason):
    destination = tmp_path / "export"
    plan = pull_plan(tmp_path, destination)
    marker = tmp_path / ".export.rp-pull"
    calls = _record_transfers(monkeypatch)
    publish = remote._publish_pull

    monkeypatch.setattr(remote, "local_pull_storage", lambda fd: True)

    def refuse(source, target, identity):
        if target == destination:
            if reason == errno.EEXIST:
                destination.mkdir()
                (destination / "other").write_text("earlier")
            raise OSError(reason, "publication refused")
        publish(source, target, identity)

    with monkeypatch.context() as patch:
        patch.setattr(remote, "_publish_pull", refuse)
        result = execute_pull_plan(plan)
    assert len(calls) == 1 and not result["ok"]
    assert not marker.exists()
    assert "reservation" not in result and not result["local_files_written"]
    if reason == errno.EEXIST:
        assert (destination / "other").read_text() == "earlier"
        assert not execute_pull_plan(plan)["ok"]
        assert len(calls) == 1
    else:
        assert not destination.exists()
        assert execute_pull_plan(plan)["ok"]
        assert len(calls) == 2
        assert marker.is_dir()


@pytest.mark.parametrize("condition", [
    "ambiguous", "after rename", "marker swapped", "marker occupied", "claim replaced", "interrupted",
])
def test_pull_preserves_uncertain_or_replaced_reservation(tmp_path, monkeypatch, condition):
    destination = tmp_path / "export"
    marker = tmp_path / ".export.rp-pull"
    plan = pull_plan(tmp_path, destination)
    calls = _record_transfers(monkeypatch)
    publish = remote._publish_pull

    monkeypatch.setattr(remote, "local_pull_storage", lambda fd: True)

    def uncertain(source, target, identity):
        if target != destination:
            return publish(source, target, identity)
        if condition == "interrupted":
            raise KeyboardInterrupt
        if condition == "after rename":
            publish(source, target, identity)
        elif condition == "marker swapped":
            marker.rename(tmp_path / "original")
            marker.mkdir()
        elif condition == "claim replaced":
            claim = tmp_path / ".export.claim"
            claim.rename(tmp_path / "previous")
            claim.mkdir()
        elif condition == "marker occupied":
            (marker / "other").write_text("preserve")
        raise OSError(errno.EIO if condition == "ambiguous" else errno.ENOTSUP, "late failure")

    monkeypatch.setattr(remote, "_publish_pull", uncertain)
    result = execute_pull_plan(plan)
    assert not result["ok"] and result["reservation"] == str(marker)
    assert marker.is_dir() and result["local_files_written"] == [str(marker)]
    if condition == "after rename":
        assert (destination / "result").read_text() == "complete"
    if condition == "claim replaced":
        assert (tmp_path / ".export.claim").is_dir()
    if condition == "marker occupied":
        assert (marker / "other").read_text() == "preserve"
    assert not execute_pull_plan(plan)["ok"]
    assert len(calls) == 1


def test_pull_explains_legacy_home_relative_root_without_guessing_the_remote_home(tmp_path, monkeypatch):
    calls = _record_transfers(monkeypatch)
    plan = build_pull_plan(
        workspace_root=tmp_path, run_root=tmp_path / "run", status={}, exclude_file=None,
        manifest={"run_id": "run", "hpc": {"ssh_host": "host", "remote_run_root": "~/runs/one"}},
    )["report"]
    result = execute_pull_plan(plan)
    assert not result["ok"] and not calls
    assert "~/" in result["error"] and "absolute" in result["error"] and "manifest" in result["error"]


def test_pull_releases_its_marker_if_native_support_disappears_after_transfer(tmp_path, monkeypatch):
    plan = pull_plan(tmp_path, tmp_path / "export")

    def transfer(argv, **kwargs):
        (Path(argv[-1]) / "result").write_text("complete")
        monkeypatch.setattr("ctypes.CDLL", lambda *args, **kwargs: object())
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", transfer)
    result = execute_pull_plan(plan)
    assert not result["ok"] and len(result["commands"]) == 1
    assert not list(tmp_path.iterdir())
    assert not result["local_files_written"] and "reservation" not in result


def test_network_error_after_committed_rename_keeps_reservation_despite_stale_stat(tmp_path, monkeypatch):
    destination = tmp_path / "export"
    plan = pull_plan(tmp_path, destination)
    calls = _record_transfers(monkeypatch)
    publish, directory = remote._publish_pull, remote._directory

    def lost_reply(source, target, identity):
        if target != destination:
            return publish(source, target, identity)
        staged = directory(source)
        publish(source, target, identity)
        # A retried filesystem operation can see EEXIST while metadata is stale.
        monkeypatch.setattr(remote, "_directory", lambda path: staged if path == source else directory(path))
        raise FileExistsError(errno.EEXIST, "lost acknowledgement")

    monkeypatch.setattr(remote, "_publish_pull", lost_reply)
    monkeypatch.setattr(remote, "local_pull_storage", lambda fd: False)
    result = execute_pull_plan(plan)
    assert not result["ok"] and "uncertain" in result["error"]
    assert (destination / "result").read_text() == "complete"
    assert (tmp_path / ".export.rp-pull").is_dir()
    assert not execute_pull_plan(plan)["ok"] and len(calls) == 1


@pytest.mark.parametrize("kind, local", [(b"ext4", True), (b"nfs4", False), (b"overlay", False), (b"", False)])
def test_linux_cleanup_uses_the_pinned_mount_only(monkeypatch, kind, local):
    from io import BytesIO

    def metadata(path, mode):
        if path == "/proc/self/fdinfo/71":
            return BytesIO(b"pos: 0\nmnt_id:\t24\n")
        assert path == "/proc/self/mountinfo"
        return BytesIO(b"242 15 0:2 / / rw - ext4 dev rw\n24 15 0:3 / /store rw - " + kind + b" dev rw\n")

    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr("builtins.open", metadata)
    assert remote.local_pull_storage(71) is local


def test_unavailable_mount_metadata_prevents_cleanup(monkeypatch):
    monkeypatch.setattr("sys.platform", "linux")
    assert not remote.local_pull_storage(-1)


@pytest.mark.parametrize("kind, flags, expected", [
    (b"apfs", 0x1000, True), (b"apfs", 0, False), (b"virtual", 0x1000, False),
])
def test_darwin_cleanup_requires_known_type_and_local_flag(monkeypatch, kind, flags, expected):
    import ctypes

    def read_attributes(fd, request, reply, size, options):
        assert fd == 18 and request[2] == 0x80104000
        reply[:4] = (16 + len(kind) + 1, flags, 8, len(kind) + 1)
        ctypes.memmove(ctypes.addressof(reply) + 16, kind, len(kind))
        return 0

    class Library:
        fgetattrlist = staticmethod(read_attributes)

    monkeypatch.setattr("sys.platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: Library())
    assert remote.local_pull_storage(18) is expected


@pytest.mark.parametrize("platform, symbol, flag", [("darwin", "renameatx_np", 4), ("linux", "renameat2", 1)])
def test_native_exclusive_flags_and_refusal(monkeypatch, tmp_path, platform, symbol, flag):
    import ctypes
    from types import SimpleNamespace

    calls = []

    def refuse(fd, source, other, target, options):
        assert fd == other
        calls.append((source, target, options))
        ctypes.set_errno(errno.EEXIST)
        return -1

    monkeypatch.setattr("sys.platform", platform)
    library = SimpleNamespace(**{symbol: refuse})
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: library)
    with pytest.raises(FileExistsError):
        remote._publish_pull(tmp_path / "in", tmp_path / "out", remote._directory(tmp_path))
    assert calls == [(b"in", b"out", flag)]
