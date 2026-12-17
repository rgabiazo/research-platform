"""Separate SLURM staging and handoff using synthetic runs only."""

import contextlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock
import tempfile

from research_platform.hpc.cli import main
from research_platform.hpc._yaml import load_yaml, write_yaml
from research_platform.hpc.manifest import read_status, write_status


class StagingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ, {}, clear=True))
        self.enterContext(mock.patch("subprocess.Popen", side_effect=AssertionError))
        self.process = self.enterContext(mock.patch("subprocess.run", side_effect=self.success))
        self.workspace = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="stage test "))).resolve()

    def test_write_status_creates_and_updates_each_state_atomically(self):
        for state in ("planned", "submitted", "submit-uncertain"):
            with self.subTest(state=state):
                run = self.workspace / state
                status = {"run_id": state, "state": state}
                self.assertEqual(write_status(run, status), run / "status.yaml")
                self.assertEqual(read_status(run), status)
                with mock.patch("os.replace", side_effect=OSError("interrupted")), self.assertRaises(OSError):
                    write_status(run, status | {"last_updated": "changed"})
                self.assertEqual(read_status(run), status)
                write_status(run, status | {"last_updated": "saved"})
                self.assertEqual(read_status(run)["last_updated"], "saved")

    def test_write_status_rejects_linked_and_nonregular_entries(self):
        for case in ("symlink", "broken", "hardlink", "directory"):
            with self.subTest(case=case):
                run = self.workspace / case
                run.mkdir()
                path = run / "status.yaml"
                other = run / "other"
                if case != "broken":
                    other.write_text("preserved")
                if case == "directory":
                    path.mkdir()
                elif case == "hardlink":
                    path.hardlink_to(other)
                else:
                    path.symlink_to(other)
                original = path.lstat()
                for state in ("planned", "submitted", "submit-uncertain"):
                    with self.assertRaises(ValueError):
                        write_status(run, {"state": state})
                self.assertTrue(os.path.samestat(original, path.lstat()))
                if case == "broken":
                    self.assertFalse(other.exists())
                else:
                    self.assertEqual(other.read_text(), "preserved")

    def make_run(self, name="demo"):
        run = self.workspace / name
        (run / "inputs/nested").mkdir(parents=True)
        (run / "inputs/nested/file.txt").write_bytes(b"abc")
        (run / "submit.sbatch").write_text("#!/bin/sh\n")
        write_yaml(run / "run-manifest.yaml", {
            "run_id": name,
            "execution": {"mode": "slurm", "command": ["worker", f"input={name}/inputs/nested/file.txt"]},
            "slurm": {"script_path": f"{name}/submit.sbatch"},
            "hpc": {"ssh_host": "example", "remote_run_root": f"/remote/runs/{name}"},
        })
        write_yaml(run / "status.yaml", {"run_id": name, "state": "planned"})
        return run

    @staticmethod
    def success(argv, **kwargs):
        return SimpleNamespace(args=argv, returncode=0, stdout="517\n", stderr="")

    def cli(self, root, action="stage", *options):
        args = [action, "--run-root", str(root), *options]
        if action == "stage":
            args.extend(["--workspace-root", str(self.workspace)])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(args)
        return code, json.loads(output.getvalue())

    def test_prepared_stage_lists_exact_reviewed_files_then_dispatches_once(self):
        run = self.make_run()
        self.assertEqual(self.cli(run)[0], 0)
        self.process.assert_not_called()
        code, report = self.cli(run, "stage", "--execute")
        self.assertEqual(code, 0, report)
        self.assertEqual(load_yaml(run / "status.yaml")["state"], "staged")
        push = self.process.call_args.args[0]
        self.assertIn("--no-recursive", push)
        self.assertNotIn("--exclude-from", push)
        self.assertEqual(
            {arg.split("/./")[-1] for arg in push if "/./" in arg},
            {"submit.sbatch", "run-manifest.yaml", "inputs/nested/file.txt"},
        )
        self.process.reset_mock()
        self.assertNotEqual(self.cli(run, "stage", "--execute")[0], 0)
        self.process.assert_not_called()
        code, report = self.cli(run, "submit", "--execute")
        self.assertEqual(code, 0, report)
        self.process.assert_called_once()
        self.assertEqual(self.process.call_args.args[0], report["submit_command"])

    def test_submit_rechecks_an_older_transfer_against_the_declared_command(self):
        run = self.make_run()
        manifest = load_yaml(run / "run-manifest.yaml")
        manifest["slurm"]["jobspec"] = {"command": "echo workflow"}
        write_yaml(run / "run-manifest.yaml", manifest)
        with mock.patch("research_platform.hpc.staging.verify_slurm_command"):
            self.assertEqual(self.cli(run, "stage", "--execute")[0], 0)
        self.process.reset_mock()
        code, report = self.cli(run, "submit", "--execute")
        self.assertNotEqual(code, 0)
        self.assertIn("template", report["error"])
        self.process.assert_not_called()

    def test_submit_rejects_older_staged_commands_without_intent_or_dispatch(self):
        run = self.make_run("old-submit")
        with mock.patch(
            "research_platform.hpc.remote.render_submit_command",
            side_effect=lambda root, workspace=None: f"cd {root} && sbatch --parsable submit.sbatch",
        ):
            self.assertEqual(self.cli(run, "stage", "--execute")[0], 0)
        self.assert_older_stage_refused(run)

    def test_submit_rejects_stage_prepared_without_workspace_precheck(self):
        from research_platform.hpc import remote

        run = self.make_run("old-prepare")
        manifest = load_yaml(run / "run-manifest.yaml")
        workspace = manifest["hpc"]["remote_workspace_root"] = "/remote/workspace"
        write_yaml(run / "run-manifest.yaml", manifest)
        current = remote._prepare_run_command
        marker = workspace + "/.rp-workspace-in-use"

        def previous(roots, entries):
            return current(roots, entries).removeprefix(f"test ! -e {marker} && test ! -L {marker} && ")

        with mock.patch.object(remote, "_prepare_run_command", side_effect=previous):
            self.assertEqual(self.cli(run, "stage", "--execute")[0], 0)

        self.assert_older_stage_refused(run)

    def assert_older_stage_refused(self, run):
        self.process.reset_mock()
        controls = {
            path: path.read_bytes() for path in (
                run / "status.yaml", run / "hpc/stage-plan.yaml", run / "hpc/transfer.json",
            )
        }
        for options in ((), ("--execute",)):
            with self.subTest(options=options):
                code, report = self.cli(run, "submit", *options)
                self.assertNotEqual(code, 0)
                self.assertIn("older generated commands", report["error"])
                self.assertIn("before submission", report["error"])
                self.assertIn("fresh run ID", report["error"])
                self.assertNotIn("submit_command", report)
        self.process.assert_not_called()
        self.assertFalse((self.workspace / f".{run.name}.job").exists())
        self.assertFalse((self.workspace / f".{run.name}.claim").exists())
        for path, original in controls.items():
            self.assertEqual(path.read_bytes(), original)

    def test_submission_evidence_blocks_retry_even_after_status_reset(self):
        for name, output, code in (("accepted", "517;site\n", 0), ("uncertain", "ambiguous", 0),
                                   ("failed", "", 23), ("lost", None, 0)):
            with self.subTest(name=name):
                run = self.make_run(name)
                self.process.side_effect = self.success
                self.assertEqual(self.cli(run, "stage", "--execute")[0], 0)
                staged = (run / "status.yaml").read_bytes()
                self.process.reset_mock()

                def dispatch(argv, **kwargs):
                    if output is None:
                        raise KeyboardInterrupt
                    return SimpleNamespace(args=argv, returncode=code, stdout=output, stderr="")

                self.process.side_effect = dispatch
                try:
                    status, _ = self.cli(run, "submit", "--execute")
                except KeyboardInterrupt:
                    self.fail("Interrupted dispatch did not return reconciliation guidance")
                self.assertEqual(status == 0, name == "accepted")
                (run / "status.yaml").write_bytes(staged)
                self.process.side_effect = self.success
                self.assertNotEqual(self.cli(run, "submit", "--execute")[0], 0)
                self.assertNotEqual(self.cli(run, "stage", "--execute")[0], 0)
                self.process.assert_called_once()
                evidence = self.workspace / f".{name}.job"
                intent = json.loads((evidence / "intent.json").read_bytes())
                self.assertEqual(intent["command"], self.process.call_args.args[0])
                self.assertEqual((evidence / "acknowledgement.json").exists(), name == "accepted")

    def test_submit_checks_proof_after_dispatch_and_reports_known_allocation(self):
        for fault in ("script", "status", "claim", "receipt", "root"):
            with self.subTest(fault=fault):
                run = self.make_run(fault)
                self.process.side_effect = self.success
                self.assertEqual(self.cli(run, "stage", "--execute")[0], 0)

                def submit(argv, **kwargs):
                    if fault == "claim":
                        (self.workspace / f".{fault}.claim").rename(self.workspace / "moved")
                    elif fault == "root":
                        run.rename(self.workspace / "renamed")
                        run.mkdir()
                    elif fault == "receipt":
                        (run / "hpc/transfer.json").unlink()
                    elif fault == "script":
                        (run / "submit.sbatch").write_text("altered")
                    else:
                        (run / "status.yaml").write_text("job_id: 72\n")
                    return SimpleNamespace(args=argv, returncode=0, stdout="517;site\n", stderr="")

                self.process.side_effect = submit
                code, report = self.cli(run, "submit", "--execute")
                self.assertNotEqual(code, 0)
                self.assertEqual(report["execution"]["job_id"], "517")
                self.assertEqual(report["execution"]["cluster"], "site")
                self.assertIn("scheduler", report["execution"]["error"])
                if fault == "status":
                    self.assertEqual((run / "status.yaml").read_text(), "job_id: 72\n")

    def test_submission_requires_its_own_synced_intent(self):
        sync = os.fsync
        for fault in ("parent", "file", "directory", "replacement"):
            with self.subTest(fault=fault):
                run = self.make_run(fault)
                self.assertEqual(self.cli(run, "stage", "--execute")[0], 0)
                evidence = self.workspace / f".{fault}.job"
                self.process.reset_mock()

                def persist(fd):
                    if fault == "replacement" and calls.call_count == 1:
                        evidence.rename(self.workspace / "old-evidence")
                        evidence.mkdir()
                    if (fault, calls.call_count) in {("parent", 1), ("file", 2), ("directory", 3)}:
                        raise OSError("sync failed")
                    sync(fd)

                with mock.patch("os.fsync", side_effect=persist) as calls:
                    self.assertNotEqual(self.cli(run, "submit", "--execute")[0], 0)
                self.process.assert_not_called()
                self.assertTrue(evidence.is_dir())
                if fault == "replacement":
                    self.assertEqual(list(evidence.iterdir()), [])
                self.assertNotEqual(self.cli(run, "submit", "--execute")[0], 0)
                self.process.assert_not_called()

    def test_submission_does_not_replace_a_foreign_acknowledgement(self):
        run = self.make_run()
        self.assertEqual(self.cli(run, "stage", "--execute")[0], 0)
        foreign = self.workspace / "original"
        foreign.write_text("untouched")
        evidence = self.workspace / ".demo.job"

        def dispatch(argv, **kwargs):
            (evidence / "acknowledgement.json").symlink_to(foreign)
            return self.success(argv)

        self.process.side_effect = dispatch
        code, report = self.cli(run, "submit", "--execute")
        self.assertNotEqual(code, 0)
        self.assertEqual(report["execution"]["job_id"], "517")
        self.assertTrue((evidence / "acknowledgement.json").is_symlink())
        self.assertEqual(foreign.read_text(), "untouched")

    def test_prepared_stage_rejects_changed_files_controls_and_claims(self):
        for case in ("script", "input", "extra", "staged", "plan", "claim", "job", "copy", "host"):
            with self.subTest(case=case):
                run = self.make_run(case)
                self.assertEqual(self.cli(run)[0], 0)
                self.mutate(run, case)
                self.assertNotEqual(self.cli(run, "stage", "--execute")[0], 0)
                self.process.assert_not_called()

    def mutate(self, run, case):
        paths = {
            "script": "submit.sbatch", "input": "inputs/nested/file.txt", "extra": "hpc/stage/extra",
            "staged": "hpc/stage/submit.sbatch", "plan": "hpc/stage-plan.yaml", "receipt": "hpc/transfer.json",
        }
        if case in paths:
            (run / paths[case]).write_text("changed")
        elif case == "claim":
            run.with_name(f".{run.name}.claim").mkdir()
        elif case == "host":
            path = run / "run-manifest.yaml"
            manifest = load_yaml(path)
            manifest["hpc"]["ssh_host"] = "other.example"
            write_yaml(path, manifest)
        elif case == "copy":
            import shutil
            run.rename(self.workspace / "old")
            shutil.copytree(self.workspace / "old", run)
        else:
            path = run / "status.yaml"
            write_yaml(path, load_yaml(path) | {"job_id": "517"})

    def test_submit_requires_the_transferred_plan(self):
        for case in ("script", "input", "extra", "staged", "plan", "claim", "job", "copy", "host", "receipt", "legacy"):
            with self.subTest(case=case):
                run = self.make_run(case)
                if case == "legacy":
                    write_yaml(run / "status.yaml", {"run_id": case, "state": "staged"})
                else:
                    self.assertEqual(self.cli(run, "stage", "--execute")[0], 0)
                    self.mutate(run, case)
                self.process.reset_mock()
                self.assertNotEqual(self.cli(run, "submit", "--execute")[0], 0)
                self.process.assert_not_called()

    def test_no_follow_for_controls_or_payload_and_no_writes_through_stage_links(self):
        for i, item in enumerate(("submit.sbatch", "run-manifest.yaml", "status.yaml", "inputs", "inputs/nested/file.txt", "hpc")):
            with self.subTest(item=item):
                run = self.make_run(f"links-{i}")
                path = run / item
                other = self.workspace / f"other-{i}"
                if item == "hpc":
                    other.mkdir()
                else:
                    path.rename(other)
                path.symlink_to(other)
                self.assertNotEqual(self.cli(run)[0], 0)
                self.assertFalse((other / "stage").exists())
                self.process.assert_not_called()

    def test_no_nested_stage_submit_or_handoff_after_failed_transfer(self):
        run = self.make_run()

        def competing(argv, **kwargs):
            with mock.patch("subprocess.run", side_effect=AssertionError):
                for command in ("stage", "submit"):
                    self.assertNotEqual(self.cli(run, command, "--execute")[0], 0)
            return SimpleNamespace(args=argv, returncode=23)

        self.process.side_effect = competing
        self.assertEqual(self.cli(run, "stage", "--execute")[0], 23)
        self.assertEqual(load_yaml(run / "status.yaml")["state"], "stage-failed")
        self.process.reset_mock()
        for action in ("stage", "submit"):
            self.assertNotEqual(self.cli(run, action, "--execute")[0], 0)
        self.process.assert_not_called()

    def test_no_handoff_with_conflicting_metadata_or_hardlinked_material(self):
        for case in ("linked", "command", "script", "state", "job", "dry", "extra", "root", "id", "status"):
            with self.subTest(case=case):
                run = self.make_run(case)
                manifest = load_yaml(run / "run-manifest.yaml")
                if case == "linked":
                    (self.workspace / "alias").hardlink_to(run / "submit.sbatch")
                elif case == "command":
                    manifest["hpc"]["submit_command"] = ["ssh", "example", "sbatch other"]
                elif case == "script":
                    manifest["slurm"]["script_path"] = str(self.workspace / "external")
                elif case == "state":
                    write_yaml(run / "status.yaml", {"run_id": case, "state": "submitted"})
                elif case == "job":
                    manifest["slurm"]["job_id"] = "99"
                elif case == "dry":
                    manifest["execution"]["dry_run"] = True
                elif case == "extra":
                    (run / "unexpected").touch()
                elif case == "id":
                    manifest["run_id"] = "other"
                elif case == "status":
                    write_yaml(run / "status.yaml", {"run_id": case, "state": "planned", "last_updated": ""})
                write_yaml(run / "run-manifest.yaml", manifest)
                if case == "root":
                    alias = self.workspace / "alias-dir"
                    alias.symlink_to(run)
                    run = alias
                self.process.reset_mock()
                self.assertNotEqual(self.cli(run, "stage", "--execute")[0], 0)
                self.process.assert_not_called()
                self.assertFalse((run / "hpc").exists())

    def test_changed_stage_during_prepare_stops_before_push(self):
        run = self.make_run()

        def prepare(argv, **kwargs):
            (run / "hpc/stage/submit.sbatch").write_text("changed")
            return self.success(argv)

        self.process.side_effect = prepare
        self.assertNotEqual(self.cli(run, "stage", "--execute")[0], 0)
        self.process.assert_called_once()
        self.assertEqual(load_yaml(run / "status.yaml")["state"], "stage-failed")

    def test_unverified_receipt_or_changed_input_cannot_establish_a_transfer(self):
        for case in ("input", "status", "stage", "incomplete", "wrong", "no-reply"):
            run = self.make_run(case)

            def transfer(plan):
                commands = [*plan["prepare_commands"], *[entry["command"] for entry in plan["push_commands"]]]
                if case == "input":
                    (run / "inputs/nested/file.txt").write_bytes(b"changed")
                if case == "status":
                    write_yaml(run / "status.yaml", {"state": "submitted", "run_id": case, "job_id": "99"})
                if case == "stage":
                    (run / "hpc/stage/submit.sbatch").write_bytes(b"changed")
                if case == "incomplete":
                    commands.pop()
                if case == "wrong":
                    commands[0] = ["ssh", "other"]
                if case == "no-reply":
                    return None
                return {"ok": True, "returncode": 0, "commands": [{"command": cmd, "returncode": 0} for cmd in commands]}

            with self.subTest(case=case), mock.patch("research_platform.hpc.cli.execute_stage_plan", side_effect=transfer):
                self.assertNotEqual(self.cli(run, "stage", "--execute")[0], 0)
                self.assertNotEqual(self.cli(run, "submit", "--execute")[0], 0)
                self.assertNotEqual(load_yaml(run / "status.yaml")["state"], "staged")
                self.process.assert_not_called()

    def test_reject_repeated_or_abbreviated_run_options(self):
        run = self.make_run()
        for action in ("stage", "submit"):
            for options in (("--exec",), ("--run-root", str(run)), ("--profile", "one", "--profile", "two"),
                            ("--execute", "--execute")):
                with self.subTest(action=action, options=options), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        self.cli(run, action, *options)
        self.process.assert_not_called()

    def test_nested_dispatch_and_changed_profile_fail_before_scheduler_contact(self):
        run = self.make_run()
        manifest = load_yaml(run / "run-manifest.yaml")
        manifest["hpc"]["connection"] = {"kind": "ssh-profile", "profile": "site", "config": "site.yaml"}
        write_yaml(run / "run-manifest.yaml", manifest)
        config = self.workspace / "site.yaml"
        write_yaml(config, {"profiles": {"site": {"host": "cluster.example"}, "other": {"host": "other.example"}}})
        original = config.read_bytes()
        self.assertEqual(self.cli(run, "stage", "--execute", "--profile", "site")[0], 0)
        self.process.reset_mock()
        self.assertNotEqual(self.cli(run, "submit", "--execute", "--profile", "other")[0], 0)
        config.write_bytes(original.replace(b"cluster.example", b"new.example"))
        self.assertNotEqual(self.cli(run, "submit", "--execute")[0], 0)
        self.process.assert_not_called()
        config.write_bytes(original)

        def submit(argv, **kwargs):
            with mock.patch("subprocess.run", side_effect=AssertionError):
                self.assertNotEqual(self.cli(run, "submit", "--execute")[0], 0)
                self.assertNotEqual(self.cli(run, "stage", "--execute")[0], 0)
            return self.success(argv)

        self.process.side_effect = submit
        self.assertEqual(self.cli(run, "submit", "--execute")[0], 0)
        self.process.assert_called_once()

    def test_shared_push_rechecks_source_and_filters_regardless_of_scope_name(self):
        policy = self.workspace / "ops/sync/rsync/exclude.txt"
        policy.parent.mkdir(parents=True)
        for scope in ("run", "", "shared"):
            for after in (1, 2):
                for change in ("content", "removed", "redirect", "loop", "unchanged"):
                    name = f"{scope or 'empty'}-{after}-{change}"
                    with self.subTest(name=name):
                        run = self.make_run(name)
                        source = self.workspace / f"source-{name}"
                        source.mkdir()
                        alias = self.workspace / f"alias-{name}"
                        alias.symlink_to(source)
                        policy.write_text("private\n")
                        manifest = load_yaml(run / "run-manifest.yaml")
                        entry = {
                            "source": alias.name, "destination": "shared", "label": "shared-input",
                            "kind": "directory", "exclude_files": [str(policy.relative_to(self.workspace))],
                        }
                        manifest["provision"] = {
                            "remote_workspace_root": "/shared",
                            "scopes": [{"name": scope, "entries": [entry]}],
                        }
                        write_yaml(run / "run-manifest.yaml", manifest)

                        def mutate(argv, **kwargs):
                            if self.process.call_count == after:
                                if change == "content":
                                    policy.write_text("different\n")
                                elif change == "removed":
                                    policy.unlink()
                                elif change in ("redirect", "loop"):
                                    source.rmdir()
                                    source.symlink_to(source if change == "loop" else self.workspace)
                            return self.success(argv)

                        self.process.reset_mock()
                        self.process.side_effect = mutate
                        code, report = self.cli(run, "stage", "--execute")
                        if change == "unchanged":
                            self.assertEqual(code, 0, report)
                            self.assertEqual(self.process.call_count, 3)
                            self.assertEqual(Path(self.process.call_args.args[0][-2]), source)
                        else:
                            self.assertNotEqual(code, 0)
                            self.assertEqual(self.process.call_count, 2)
                            self.assertEqual(load_yaml(run / "status.yaml")["state"], "stage-failed")

    def test_payload_reads_are_bounded_and_scoped_to_one_operation(self):
        run = self.make_run()
        source = run / "inputs/nested/file.txt"
        target = run / "hpc/stage/inputs/nested/file.txt"
        reads = {source: 0, target: 0}
        original = Path.open

        def track(path, mode="r", *args, **kwargs):
            if path in reads and "r" in mode:
                reads[path] += 1
            return original(path, mode, *args, **kwargs)

        with mock.patch.object(Path, "open", track):
            self.assertEqual(self.cli(run, "stage", "--execute")[0], 0)
            self.assertLessEqual(max(reads.values()), 2)
            before = reads.copy()
            self.assertEqual(self.cli(run, "submit", "--execute")[0], 0)
            for path, count in before.items():
                self.assertEqual(reads[path], count + 1)

    def shared_run(self, name, kind):
        run = self.make_run(name)
        source = self.workspace / f"source-{name}"
        entry = {"source": source.name, "destination": "shared", "label": "input", "kind": kind}
        manifest = load_yaml(run / "run-manifest.yaml")
        manifest["provision"] = {
            "remote_workspace_root": "/shared", "scopes": [{"name": "run", "entries": [entry]}],
        }
        write_yaml(run / "run-manifest.yaml", manifest)
        return run, source

    def test_shared_source_kind_is_checked_before_ssh_and_before_each_push(self):
        for kind in ("file", "directory"):
            for change in ("missing", "fifo", "before", "prepared", "ssh", "first-push", "unchanged"):
                with self.subTest(kind=kind, change=change):
                    run, source = self.shared_run(f"{kind}-{change}", kind)
                    if kind == "file":
                        source.touch()
                    else:
                        source.mkdir()

                    def swap():
                        if kind == "file":
                            source.unlink()
                            source.mkdir()
                            (source / "undeclared").touch()
                        else:
                            source.rmdir()
                            source.touch()

                    if change in ("missing", "fifo"):
                        if kind == "file":
                            source.unlink()
                        else:
                            source.rmdir()
                        if change == "fifo":
                            os.mkfifo(source)
                    elif change == "before":
                        swap()
                    if change != "before":
                        self.assertEqual(self.cli(run)[0], 0)
                    if change == "prepared":
                        swap()

                    def mutate(argv, **kwargs):
                        if self.process.call_count == {"ssh": 1, "first-push": 2}.get(change):
                            swap()
                        return self.success(argv)

                    self.process.reset_mock()
                    self.process.side_effect = mutate
                    code, report = self.cli(run, "stage", "--execute")
                    if change == "unchanged":
                        self.assertEqual(code, 0, report)
                        self.assertEqual(self.process.call_count, 3)
                        push = self.process.call_args.args[0]
                        for flag in ("--no-recursive", "--no-links", "--no-devices", "--no-specials"):
                            if kind == "file":
                                self.assertGreater(push.index(flag), push.index("-az"))
                            else:
                                self.assertNotIn(flag, push)
                    else:
                        self.assertNotEqual(code, 0)
                        self.assertEqual(self.process.call_count, 2 if change in ("ssh", "first-push") else 0)

    def test_shared_kind_is_explicit_and_frozen_at_transfer(self):
        from research_platform.hpc.remote import execute_stage_plan

        for index, kind in enumerate((None, "other", "", "FILE")):
            run, source = self.shared_run(f"invalid-{index}", kind)
            source.touch()
            with self.subTest(kind=kind):
                self.assertNotEqual(self.cli(run)[0], 0)
                self.process.assert_not_called()
        run, source = self.shared_run("frozen", "file")
        source.touch()
        write_yaml(self.workspace / "site.yaml", {"profiles": {"site": {"host": "cluster.example"}}})
        manifest = load_yaml(run / "run-manifest.yaml")
        manifest["hpc"]["connection"] = {"kind": "ssh-profile", "profile": "site", "config": "site.yaml"}
        write_yaml(run / "run-manifest.yaml", manifest)
        code, plan = self.cli(run)
        self.assertEqual(code, 0)
        bundle, shared = plan["push_commands"]
        command = shared["command"]
        self.assertGreater(command.index("--no-recursive"), command.index("-az"))
        legacy = shared | {"command": [arg for arg in command if arg != "--no-recursive"]}
        self.assertFalse(execute_stage_plan(plan | {"push_commands": [bundle, legacy]})["ok"])
        self.process.assert_not_called()

        def prepare(argv, **kwargs):
            if self.process.call_count == 1:
                source.unlink()
                source.mkdir()
                plan["push_commands"][1]["kind"] = "directory"
            return self.success(argv)

        self.process.side_effect = prepare
        self.assertFalse(execute_stage_plan(plan)["ok"])
        self.assertEqual(self.process.call_count, 2)
