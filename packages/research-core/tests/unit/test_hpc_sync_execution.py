"""Characterize sync effects through the CLI with every child intercepted."""

from copy import deepcopy
import hashlib
from pathlib import Path
import shlex
import subprocess
from types import SimpleNamespace
from uuid import UUID

import pytest

from research_platform.core import cli
from research_platform.core.hpc_projects import selected_source_identity
from research_platform.hpc import workspace
from research_platform.hpc.ssh_profiles import SshProfile


REMOTE = "/workspace"
RESERVATION = "/workspace/.rp-workspace-in-use"
OWNER = RESERVATION + "/sync-00000000000000000000000000000001"
ACQUIRE = f"mkdir -p /workspace && mkdir {RESERVATION} && mkdir {OWNER}"
SSH = ["ssh", "-o", "BatchMode=no", "-o", "StrictHostKeyChecking=ask"]
HOST = "cluster.example"
RELEASE = [*SSH, HOST, f"rmdir {OWNER} && rmdir {RESERVATION}"]
UNCERTAIN = (
    f"Sync incomplete or workspace release uncertain. Inspect {RESERVATION} "
    "and active jobs before retrying.\n"
)


def mkdir(path):
    return [*SSH, HOST, f"mkdir -p {path}"]


def push(source, destination, *, excludes=(), dry=False):
    command = ["rsync", "-az", "-e", shlex.join(SSH)]
    for path in excludes:
        command.extend(["--exclude-from", str(path)])
    if dry:
        command.append("--dry-run")
    return [*command, "--itemize-changes", str(source), f"{HOST}:{destination}"]


def claim(action, checks=""):
    command = action["mkdir_command"]
    return action | {"mkdir_command": [*command[:-1], f"{checks}{ACQUIRE} && {command[-1]}"]}


def exclusion_evidence(paths):
    result = []
    for path in paths:
        path = Path(path)
        info = path.stat()
        result.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "identity": [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]})
    return result


def transfer(action, *, mkdir_needed=True):
    commands = [("child", action["mkdir_command"])] if mkdir_needed else []
    return [*commands, ("guard", action), ("child", action["rsync_command"])]


def action(entry, destination, prepare, rsync):
    paths = [value for flag, value in zip(rsync, rsync[1:]) if flag == "--exclude-from"]
    return {
        "label": entry["label"], "source": entry["source"], "destination_path": destination,
        "exclude_files": entry.get("exclude_files", []), "mkdir_command": prepare,
        "rsync_command": rsync,
        **({"exclude_evidence": exclusion_evidence(paths)} if paths else {}),
        **({"source_identity": entry["source_identity"]} if "source_identity" in entry else {}),
    }


def project_report(root, kind, actions, *, omissions=()):
    lines = [f"{kind.capitalize()} sync plan for project-example", "",
             "SSH profile: example (login)", f"SSH config: {root / 'profiles.yaml'}", ""]
    if actions:
        lines.extend(["Execution reserves .rp-workspace-in-use until sync succeeds.", "Entries"])
        for item in actions:
            lines.append(f"- {item['label']}: {item['source']} -> {item['destination_path']}")
            if item["exclude_files"]:
                lines.append(f"  excludes: {', '.join(item['exclude_files'])}")
            lines.extend([f"  mkdir: {shlex.join(item['mkdir_command'])}",
                          f"  rsync: {shlex.join(item['rsync_command'])}"])
    else:
        lines.append("No syncable entries were inferred for this project.")
    lines.extend(f"Verification only: {omission}" for omission in omissions)
    return "\n".join(lines) + "\n"


@pytest.fixture
def sync(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    context = {"workspace_root": root, "remote_workspace_root": REMOTE}
    plan = {"entries": []}
    selected = {"entries": [], "omissions": ["example auxiliary path"]}
    git_status = b"?? local-note.txt\0!! cache/\0 M tracked.txt\0"
    auto = root / "temporary-filter" / "exclude.git-auto.txt"
    events = []
    children = []
    effects = {}
    filter_text = []
    auto_evidence = []

    def temporary_directory(*, prefix):
        assert prefix == "rp-workspace-sync-"
        auto.parent.mkdir()
        return str(auto.parent)

    def run(command, **kwargs):
        if command[0] == "git":
            assert kwargs == {"check": False, "capture_output": True}
            events.append(("git", command.copy()))
            return subprocess.CompletedProcess(command, 0, stdout=git_status)
        assert command[0] in {"ssh", "rsync"}, command
        assert kwargs == {"check": False, "text": True}
        index = len(children)
        children.append(command.copy())
        events.append(("child", command.copy()))
        filter_text.append(auto.read_text() if auto.exists() else None)
        auto_evidence.append(exclusion_evidence([auto]) if auto.exists() else [])
        return effects.get(index, lambda argv: subprocess.CompletedProcess(argv, 0))(command)

    real_guard = cli._check_selected_source

    def guard(item):
        events.append(("guard", deepcopy(item)))
        return real_guard(item)

    monkeypatch.setattr(cli, "_load_default_hpc_settings", lambda: None)
    monkeypatch.setattr(cli, "build_workspace_hpc_context", lambda: context)
    monkeypatch.setattr(cli, "build_project_hpc_context", lambda *_args, **_kwargs: context)
    monkeypatch.setattr(cli, "_load_hpc_profile", lambda args: (
        SshProfile(name="example", host=HOST), root / "profiles.yaml", "login"))
    monkeypatch.setattr(cli, "build_project_sync_plan", lambda **kwargs: plan)
    monkeypatch.setattr(cli, "build_project_data_sync_plan", lambda **kwargs: plan)
    monkeypatch.setattr(cli, "_build_selected_data_sync_plan", lambda **kwargs: selected)
    monkeypatch.setattr(cli, "_check_selected_source", guard)
    monkeypatch.setattr(cli, "tempfile", SimpleNamespace(mkdtemp=temporary_directory))
    monkeypatch.setattr(workspace, "uuid4", lambda: UUID(int=1))
    monkeypatch.setattr(subprocess, "run", run)
    assert cli.subprocess.run is workspace.subprocess.run is run
    return SimpleNamespace(root=root, plan=plan, selected=selected, events=events,
                           children=children, effects=effects, auto=auto, filter_text=filter_text,
                           auto_evidence=auto_evidence)


def argv(kind, alias, *flags):
    args = ["hpc", "sync", kind] if alias else ["hpc", f"sync-{kind}"]
    if kind != "workspace":
        args.extend(["--project", "project-example"])
    return [*args, *flags]


@pytest.fixture
def ordinary_actions(sync):
    root = sync.root
    (root / "example-directory").mkdir()
    (root / "filter.txt").write_text("excluded/\n")
    entries = [
        {"label": "first", "source": "one.tsv", "destination": "inputs/one.tsv", "kind": "file"},
        {"label": "second", "source": "two.tsv", "destination": "inputs/two.tsv", "kind": "file"},
        {"label": "nested", "source": "example-directory", "destination": "inputs/nested"},
        {"label": "external", "source": "example-directory", "destination": "/external/nested",
         "exclude_files": ["filter.txt"]},
    ]
    for name in ("one.tsv", "two.tsv"):
        (root / name).write_text("synthetic\n")
    first, second, nested, external = entries
    sync.plan["entries"] = [first, second, second.copy(), nested, external]
    return [
        action(first, "/workspace/inputs/one.tsv", mkdir("/workspace/inputs"),
               push(root / "one.tsv", "/workspace/inputs/one.tsv")),
        action(second, "/workspace/inputs/two.tsv", mkdir("/workspace/inputs"),
               push(root / "two.tsv", "/workspace/inputs/two.tsv")),
        action(second, "/workspace/inputs/two.tsv", mkdir("/workspace/inputs"),
               push(root / "two.tsv", "/workspace/inputs/two.tsv")),
        action(nested, "/workspace/inputs/nested", mkdir("/workspace/inputs/nested"),
               push(f"{root / 'example-directory'}/", "/workspace/inputs/nested/")),
        action(external, "/external/nested", mkdir("/external/nested"),
               push(f"{root / 'example-directory'}/", "/external/nested/", excludes=[root / "filter.txt"])),
    ]


EXTERNAL_CHECKS = (
    "test ! -e /.rp-workspace-in-use && "
    "test ! -e /external/.rp-workspace-in-use && "
    "test ! -e /external/nested/.rp-workspace-in-use && "
)


@pytest.mark.parametrize("kind", ["project", "data"])
@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("mode", ["preview", "--dry-run", "--execute"])
def test_project_and_data_sync_commands(sync, ordinary_actions, capsys, kind, alias, mode):
    first, second, repeated, nested, external = ordinary_actions
    flags = [] if mode == "preview" else [mode]
    assert cli.main(argv(kind, alias, *flags)) == 0
    if mode == "--dry-run":
        for item in ordinary_actions:
            item["rsync_command"].insert(-3, "--dry-run")
    expected = []
    if mode == "--execute":
        expected = [*transfer(claim(first, EXTERNAL_CHECKS)), *transfer(second),
                    *transfer(repeated, mkdir_needed=False), *transfer(nested),
                    *transfer(external), ("child", RELEASE)]
    assert sync.events == expected
    assert capsys.readouterr() == (project_report(sync.root, kind, ordinary_actions), "")


@pytest.mark.parametrize("kind", ["project", "data"])
@pytest.mark.parametrize("alias", [False, True])
def test_empty_plan_does_not_reserve_workspace(sync, capsys, kind, alias):
    assert cli.main(argv(kind, alias, "--execute")) == 0
    assert sync.events == []
    assert capsys.readouterr() == (project_report(sync.root, kind, []), "")


@pytest.mark.parametrize("kind", ["workspace", "project", "data"])
@pytest.mark.parametrize("alias", [False, True])
def test_sync_rejects_conflicting_execution_flags(sync, capsys, kind, alias):
    with pytest.raises(SystemExit) as raised:
        cli.main(argv(kind, alias, "--dry-run", "--execute"))
    assert raised.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err.endswith(": error: argument --execute: not allowed with argument --dry-run\n")
    assert sync.events == []


@pytest.mark.parametrize("alias", [False, True])
def test_batch_requires_selected_only(sync, capsys, alias):
    with pytest.raises(SystemExit) as raised:
        cli.main(argv("data", alias, "--batch", "example", "--execute"))
    assert str(raised.value) == "To limit data sync by --batch or --workflow, use --selected-only with --batch."
    assert capsys.readouterr() == ("", "")
    assert sync.events == []


def workspace_filters(sync):
    path = sync.root / "ops/sync/rsync/exclude.workspace.txt"
    path.parent.mkdir(parents=True)
    path.write_text("temporary/\n")
    (sync.root / "extra.txt").write_text("another/\n")
    return [path, sync.root / "extra.txt"]


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("mode", ["preview", "--dry-run", "--execute"])
@pytest.mark.parametrize("include", [(), ("--include-untracked",), ("--include-ignored",),
                                      ("--include-untracked", "--include-ignored")])
def test_workspace_sync_keeps_filters_through_children(sync, capsys, alias, mode, include):
    excludes = workspace_filters(sync)
    evidence = exclusion_evidence(excludes)
    untracked = "--include-untracked" not in include
    ignored = "--include-ignored" not in include
    active = int(untracked) + int(ignored)
    flags = [] if mode == "preview" else [mode]
    assert cli.main(argv("workspace", alias, *flags, *include, "--extra-exclude-file", "extra.txt")) == 0
    command = push(f"{sync.root}/", "/workspace/", excludes=excludes + ([sync.auto] if active else []),
                   dry=mode == "--dry-run")
    lines = ["Workspace sync plan", "Execution reserves .rp-workspace-in-use until sync succeeds.", "",
             "SSH profile: example (login)", f"SSH config: {sync.root / 'profiles.yaml'}",
             f"Workspace root: {sync.root}", "Remote workspace root: /workspace",
             "Tracked exclude files: ops/sync/rsync/exclude.workspace.txt, extra.txt",
             f"Git-untracked excludes: {'active (1 paths)' if untracked else 'inactive'}",
             f"Git-ignored excludes: {'active (1 paths)' if ignored else 'inactive'}",
             f"Auto-excluded Git paths: {active}"]
    expected = []
    if active:
        expected.append(("git", ["git", "-C", str(sync.root), "status", "--porcelain=v1", "-z",
                                 "--untracked-files=normal", "--ignored=matching"]))
        lines.append(f"Temporary local exclude file (removed after planning): {sync.auto}")
    lines.extend(["", f"Remote mkdir command: {shlex.join(mkdir(REMOTE))}",
                  f"Rsync command: {shlex.join(command)}"])
    if mode == "--execute":
        item = claim({"mkdir_command": mkdir(REMOTE), "rsync_command": command, "destination_path": REMOTE,
                      "exclude_evidence": [*evidence, *sync.auto_evidence[0]],
                      "exclude_files": [str(path) for path in excludes + ([sync.auto] if active else [])]})
        expected.extend([*transfer(item), ("child", RELEASE)])
        text = ("local-note.txt\n" if untracked else "") + ("cache/\n" if ignored else "")
        assert sync.filter_text == [text or None] * 3
    assert sync.events == expected
    assert capsys.readouterr() == ("\n".join(lines) + "\n", "")
    assert not sync.auto.parent.exists()


@pytest.fixture
def selected_actions(sync):
    actions = []
    for name in ("first.tsv", "second.tsv", "third.tsv", "last.tsv"):
        source = sync.root / name
        source.write_text("synthetic\n")
        destination = f"/workspace/selected/{name}"
        entry = {"label": "selected-input", "source": str(source), "kind": "file",
                 "destination": destination, "source_identity": selected_source_identity(source)}
        sync.selected["entries"].append(entry)
        actions.append(action(entry, destination, mkdir("/workspace/selected"), push(source, destination)))
    return actions


def replace_source(source):
    path = Path(source)
    replacement = path.with_suffix(".replacement")
    replacement.write_text("different\n")
    replacement.replace(path)


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("when", ["never", "before-render", "after-claim", "after-partial"])
def test_selected_source_guards_follow_render_and_each_mkdir(sync, selected_actions, capsys, alias, when):
    first, second, third, last = selected_actions
    flags = ("--selected-only", "--batch", "example", "--execute")
    entries = sync.selected["entries"]
    if when == "before-render":
        replace_source(first["source"])
        with pytest.raises(SystemExit) as raised:
            cli.main(argv("data", alias, *flags))
        assert str(raised.value) == f"Selected source changed since planning: {first['source']}"
        assert sync.events == [("guard", entries[0])]
        assert capsys.readouterr() == ("", "")
        return
    failed = claim(first) if when == "after-claim" else third
    if when != "never":
        def replace(command):
            replace_source(failed["source"])
            return subprocess.CompletedProcess(command, 0)
        sync.effects[0 if when == "after-claim" else 3] = replace
    result = cli.main(argv("data", alias, *flags))
    expected = [("guard", item) for item in entries]
    output = project_report(sync.root, "data", selected_actions, omissions=sync.selected["omissions"])
    claimed = claim(first)
    if when == "never":
        expected.extend([*transfer(claimed), *transfer(second), *transfer(third, mkdir_needed=False),
                         *transfer(last, mkdir_needed=False), ("child", RELEASE)])
        assert result == 0
    else:
        if when == "after-claim":
            expected.extend([("child", claimed["mkdir_command"]), ("guard", claimed)])
            counts = "0 earlier rsync commands exited successfully, 3 unattempted actions."
        else:
            expected.extend([*transfer(claimed), *transfer(second), ("guard", third)])
            counts = "2 earlier rsync commands exited successfully, 1 unattempted actions."
        output += (f"rsync failed for {failed['destination_path']} "
                   f"(Selected source changed since planning: {failed['source']}). {counts}\n" + UNCERTAIN)
        assert result == 1
    assert sync.events == expected
    assert capsys.readouterr() == (output, "")


def fail_with(error):
    def fail(_command):
        raise error
    return fail


def wrong_argv(command):
    command.append("unexpected")
    return subprocess.CompletedProcess(command, 0)


@pytest.mark.parametrize("failure,reason,code", [
    (lambda cmd: subprocess.CompletedProcess(cmd, 23), "exit 23", 23),
    (lambda cmd: subprocess.CompletedProcess(cmd, 255), "exit 255", 255),
    (lambda cmd: None, "incorrect child command or invalid exit status", 1),
    (wrong_argv, "incorrect child command or invalid exit status", 1),
    (lambda cmd: subprocess.CompletedProcess(tuple(cmd), 0), "incorrect child command or invalid exit status", 1),
    (lambda cmd: subprocess.CompletedProcess(cmd, False), "incorrect child command or invalid exit status", 1),
    (lambda cmd: subprocess.CompletedProcess(cmd, 0.0), "incorrect child command or invalid exit status", 1),
    (lambda cmd: subprocess.CompletedProcess(cmd, "0"), "incorrect child command or invalid exit status", 1),
    (lambda cmd: subprocess.CompletedProcess(cmd, -1), "incorrect child command or invalid exit status", 1),
    (lambda cmd: subprocess.CompletedProcess(cmd, 256), "incorrect child command or invalid exit status", 1),
    (fail_with(OSError("transport failed")), "transport failed", 1),
    (fail_with(ValueError("invalid child")), "invalid child", 1),
])
@pytest.mark.parametrize("operation", ["mkdir", "rsync"])
def test_partial_transfer_reports_failed_child_and_does_not_release(
    sync, ordinary_actions, capsys, failure, reason, code, operation,
):
    first, second, *_ = ordinary_actions
    sync.effects[2 if operation == "mkdir" else 3] = failure
    assert cli.main(argv("project", True, "--execute")) == code
    expected = [*transfer(claim(first, EXTERNAL_CHECKS)), ("child", second["mkdir_command"])]
    if operation == "rsync":
        expected.extend([("guard", second), ("child", second["rsync_command"])])
    assert sync.events == expected
    diagnostic = (f"{operation} failed for /workspace/inputs/two.tsv ({reason}). "
                  "1 earlier rsync commands exited successfully, 3 unattempted actions.\n")
    assert capsys.readouterr() == (project_report(sync.root, "project", ordinary_actions) + diagnostic + UNCERTAIN, "")


def test_busy_workspace_stops_before_transfer(sync, ordinary_actions, capsys):
    first = claim(ordinary_actions[0], EXTERNAL_CHECKS)
    sync.effects[0] = lambda cmd: subprocess.CompletedProcess(cmd, 1)
    assert cli.main(argv("data", False, "--execute")) == 1
    assert sync.events == [("child", first["mkdir_command"])]
    diagnostic = ("mkdir failed for /workspace/inputs/one.tsv (exit 1). "
                  "0 earlier rsync commands exited successfully, 4 unattempted actions.\n")
    assert capsys.readouterr() == (project_report(sync.root, "data", ordinary_actions) + diagnostic + UNCERTAIN, "")


@pytest.mark.parametrize("exception", [KeyboardInterrupt, RuntimeError, subprocess.SubprocessError])
def test_transfer_propagates_unhandled_exception_and_does_not_release(sync, ordinary_actions, capsys, exception):
    first = claim(ordinary_actions[0], EXTERNAL_CHECKS)
    sync.effects[1] = fail_with(exception("interrupted child"))
    with pytest.raises(exception, match="interrupted child"):
        cli.main(argv("data", True, "--execute"))
    assert sync.events == transfer(first)
    assert capsys.readouterr() == (project_report(sync.root, "data", ordinary_actions), "")


@pytest.mark.parametrize("reply", [
    lambda cmd: subprocess.CompletedProcess(cmd, 1),
    lambda cmd: subprocess.CompletedProcess(cmd, False),
    lambda cmd: subprocess.CompletedProcess(cmd, -1),
    lambda cmd: subprocess.CompletedProcess([], 0),
    lambda cmd: None,
    fail_with(OSError("release lost")),
    fail_with(subprocess.SubprocessError("release lost")),
])
def test_uncertain_release_preserves_successful_transfer_output(sync, ordinary_actions, capsys, reply):
    first = ordinary_actions[0]
    sync.plan["entries"] = sync.plan["entries"][:1]
    sync.effects[2] = reply
    assert cli.main(argv("project", False, "--execute")) == 1
    assert sync.events == [*transfer(claim(first)), ("child", RELEASE)]
    assert capsys.readouterr() == (project_report(sync.root, "project", [first]) + UNCERTAIN, "")


@pytest.mark.parametrize("failure,exception", [(OSError("transfer lost"), None),
                                               (KeyboardInterrupt("interrupted"), KeyboardInterrupt)])
def test_workspace_filters_are_cleaned_after_failed_child(sync, capsys, failure, exception):
    workspace_filters(sync)
    sync.effects[1] = fail_with(failure)
    args = argv("workspace", True, "--execute")
    if exception is None:
        assert cli.main(args) == 1
    else:
        with pytest.raises(exception):
            cli.main(args)
    assert len(sync.children) == 2
    assert sync.children[0] == [*SSH, HOST, f"{ACQUIRE} && mkdir -p /workspace"]
    assert sync.children[1][-2:] == [f"{sync.root}/", f"{HOST}:/workspace/"]
    assert sync.filter_text == ["local-note.txt\ncache/\n"] * 2
    assert not sync.auto.parent.exists()
    output = capsys.readouterr()
    assert output.err == ""
    if exception is None:
        assert output.out.endswith("rsync failed for /workspace (transfer lost). "
                                   "0 earlier rsync commands exited successfully, 0 unattempted actions.\n" + UNCERTAIN)
    else:
        assert output.out.endswith(f"Rsync command: {shlex.join(sync.children[1])}\n")


def _refused_sync(args, capsys, expected):
    try:
        code = cli.main(args)
    except SystemExit as exc:
        assert exc.code != 0 and expected in str(exc)
    else:
        assert code != 0
        output = capsys.readouterr()
        assert expected in output.out + output.err


@pytest.mark.parametrize("kind", ["project", "data"])
@pytest.mark.parametrize("change", ["missing", "before-contact", "after-prepare", "after-transfer", "omit"])
def test_sync_refuses_missing_or_changed_exclusions(sync, ordinary_actions, capsys, monkeypatch, kind, change):
    policy = sync.root / "filter.txt"
    entry = sync.plan["entries"][-1]
    sync.plan["entries"] = [entry, entry | {"destination": "/external/another"}]
    if change == "missing":
        policy.unlink()
    elif change in ("before-contact", "omit"):
        execute = cli._execute_sync_actions

        def changed(actions, workspace):
            if change == "before-contact":
                replace_source(policy)
            else:
                command = actions[0]["rsync_command"]
                index = command.index("--exclude-from")
                del command[index:index + 2]
            return execute(actions, workspace)

        monkeypatch.setattr(cli, "_execute_sync_actions", changed)
    else:
        def mutate(command):
            policy.write_bytes(b"")
            return subprocess.CompletedProcess(command, 0)

        sync.effects[0 if change == "after-prepare" else 1] = mutate
    _refused_sync(argv(kind, False, "--execute"), capsys, "exclu" if change == "omit" else policy.name)
    rsyncs = [command for command in sync.children if command[0] == "rsync"]
    if change in ("missing", "before-contact", "omit"):
        assert not sync.children
    elif change == "after-prepare":
        assert len(sync.children) == 1 and not rsyncs
    else:
        assert len(rsyncs) == 1
    assert RELEASE not in sync.children


def test_workspace_sync_preserves_every_extra_exclusion(sync, capsys):
    tracked, extra = workspace_filters(sync)
    first = sync.root / "earlier.txt"
    args = argv("workspace", False, "--execute", "--include-untracked", "--include-ignored",
                "--extra-exclude-file", str(first), "--extra-exclude-file", str(extra))
    _refused_sync(args, capsys, first.name)
    assert not sync.children
    first.write_text("first/\n")
    assert cli.main(args) == 0
    command = sync.children[1]
    assert [value for flag, value in zip(command, command[1:]) if flag == "--exclude-from"] == [
        str(tracked), str(first), str(extra),
    ]
    assert sync.children[-1] == RELEASE


@pytest.mark.parametrize("target", ["workspace", "extra", "git"])
def test_workspace_sync_rechecks_every_filter_after_preparation(sync, capsys, target):
    tracked, extra = workspace_filters(sync)
    policy = {"workspace": tracked, "extra": extra, "git": sync.auto}[target]

    def change(command):
        policy.unlink()
        return subprocess.CompletedProcess(command, 0)

    sync.effects[0] = change
    assert cli.main(argv("workspace", False, "--execute", "--extra-exclude-file", str(extra))) == 1
    assert len(sync.children) == 1 and sync.children[0][0] == "ssh"
    assert policy.name in capsys.readouterr().out
    assert not sync.auto.parent.exists()


def test_filtered_sync_rechecks_exclusions_after_the_source_guard(sync, ordinary_actions, capsys, monkeypatch):
    sync.plan["entries"] = sync.plan["entries"][-1:]
    guard = cli._check_selected_source

    def change(action):
        guard(action)
        (sync.root / "filter.txt").write_bytes(b"")

    monkeypatch.setattr(cli, "_check_selected_source", change)
    assert cli.main(argv("project", False, "--execute")) == 1
    assert len(sync.children) == 1 and sync.children[0][0] == "ssh"
    assert "filter.txt" in capsys.readouterr().out


def test_raw_sync_action_detects_exclusion_change_after_mkdir(sync):
    policy = sync.root / "rules.txt"
    policy.write_text("private/\n")
    action = {"mkdir_command": mkdir(REMOTE), "rsync_command": push("data/", "/workspace/", excludes=[policy]),
              "destination_path": REMOTE}

    def change(command):
        policy.write_bytes(b"")
        return subprocess.CompletedProcess(command, 0)

    sync.effects[0] = change
    result = workspace.transfer_sync_entries([action], check_source=lambda item: None)
    assert result is not None and result.operation == "rsync"
    assert policy.name in result.reason
    assert sync.children == [action["mkdir_command"]]


def test_workspace_sync_rejects_a_redirected_filter_directory(sync, capsys):
    tracked, extra = workspace_filters(sync)
    original = tracked.parent.rename(sync.root / "outside-policy")
    tracked.parent.symlink_to(original, target_is_directory=True)
    _refused_sync(argv("workspace", False, "--execute", "--extra-exclude-file", str(extra)), capsys, "rsync")
    assert not sync.events


def test_core_run_pull_requires_global_exclusions(sync, capsys, monkeypatch):
    run = sync.root / "run"
    run.mkdir()
    manifest = {"run_id": "example", "hpc": {"ssh_host": HOST, "remote_run_root": "/remote/run"}}
    monkeypatch.setattr(cli, "_workspace_context", lambda: {"workspace_root": sync.root})
    monkeypatch.setattr(cli, "_load_run", lambda *args: (manifest, {}, run))
    for flags in ([], ["--execute"]):
        _refused_sync(["hpc", "pull", "--run-id", "example", *flags], capsys, "exclude.txt")
        assert not sync.events
        assert not (run / "hpc").exists()


@pytest.mark.parametrize("problem", ["missing-git", "failed-status", b"?? #notes\0", b"!! !\0", b"?? path[1]\0",
                                     b"!! newline\npath\0", b"?? bad\xff\0", b"?? - rule\0"])
def test_requested_git_exclusions_fail_closed(sync, capsys, monkeypatch, problem):
    workspace_filters(sync)
    (sync.root / ".git").mkdir()
    child = subprocess.run

    def run(command, **kwargs):
        if command[0] != "git":
            return child(command, **kwargs)
        sync.events.append(("git", command))
        if problem == "missing-git":
            raise FileNotFoundError("git unavailable")
        return subprocess.CompletedProcess(command, 128 if problem == "failed-status" else 0,
                                           stdout=problem if isinstance(problem, bytes) else b"")

    monkeypatch.setattr(subprocess, "run", run)
    _refused_sync(argv("workspace", False, "--execute"), capsys, "Git")
    assert len(sync.events) == 1 and sync.events[0][0] == "git"
    assert not sync.children and not sync.auto.parent.exists()
    assert cli.main(argv("workspace", False, "--execute", "--include-untracked", "--include-ignored")) == 0
    assert [command[0] for command in sync.children] == ["ssh", "rsync", "ssh"]
