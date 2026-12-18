from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HPC_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
CORE_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-core"
sys.path.insert(0, str(HPC_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(CORE_PACKAGE_ROOT / "src"))

from research_platform.hpc.remote import build_pull_plan, build_stage_plan, build_submit_plan, render_stage_commands


class ProvisionSyncTests(unittest.TestCase):
    def _filtered_batch(self):
        workspace = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch("subprocess.run", side_effect=AssertionError))
        self.enterContext(mock.patch("subprocess.Popen", side_effect=AssertionError))
        run = workspace / "artifacts/runs/example"
        local = run / "inputs/007-filtered.tsv"
        local.parent.mkdir(parents=True)
        local.write_bytes(b"subject_id\nsub-007\n")
        (run / "run-manifest.yaml").write_text("run_id: example\n")
        remote = workspace / "cluster/runs/example"
        path = remote / "inputs" / local.name
        path.parent.mkdir(parents=True)
        path.write_bytes(b"wrong\n")
        manifest = {
            "run_id": "example",
            "execution": {"command": ["example", f"batch_manifest={path}"]},
            "batch": {
                "name": "007", "source_path": "project/007.tsv", "filters": {"subject_id": ["sub-007"]},
                "path": str(path), "local_path": str(local.relative_to(workspace)),
                "source_sha256": hashlib.sha256(local.read_bytes()).hexdigest(),
            },
            "hpc": {"ssh_host": "example-hpc", "remote_run_root": str(remote)},
        }

        def stage(document):
            return build_stage_plan(
                workspace_root=workspace, run_root=run, manifest=document, status={}, exclude_file=None,
            )["report"]

        return stage, manifest, local, run / "hpc/stage/inputs" / local.name

    def test_remote_submission_quotes_run_directory_in_both_plans(self):
        _, manifest, source, _ = self._filtered_batch()
        manifest["hpc"]["remote_run_root"] = "/cluster/root with spaces"
        reviewed = render_stage_commands(
            workspace_root=source.parents[4], run_root=source.parents[1], manifest=manifest, exclude_file=None,
        )
        submit = build_submit_plan(manifest=manifest, status={})
        self.assertEqual(submit["submit_command"], reviewed["submit_command"])
        self.assertEqual(submit["submit_command"][-1], "cd '/cluster/root with spaces' && mkdir .submission-attempt && sbatch --parsable submit.sbatch")
        self.assertEqual(reviewed["prepare_commands"][0][-1], "mkdir -p /cluster && mkdir '/cluster/root with spaces'")

    def test_stage_connection_requires_one_ssh_and_rsync_host(self):
        _, manifest, local, _ = self._filtered_batch()
        options = dict(workspace_root=local.parents[4], run_root=local.parents[1], manifest=manifest, exclude_file=None)
        for target in ("site.example:22", "site:node", "2001:db8::2", "[2001:db8::2]",
                       "bad host", "-lab", "x@@site", "user@-host", "@host"):
            with self.subTest(target=target):
                manifest["hpc"]["ssh_host"] = target
                with self.assertRaises(ValueError):
                    render_stage_commands(**options)
                with self.assertRaises(ValueError):
                    build_submit_plan(manifest=manifest, status={})
        for target in ("lab_1", "login.cluster.example", "user@site", "192.0.2.10"):
            with self.subTest(target=target):
                manifest["hpc"]["ssh_host"] = target
                plan = render_stage_commands(**options)
                self.assertEqual(plan["prepare_commands"][0][1], target)
                self.assertTrue(plan["push_commands"][0]["command"][-1].startswith(target + ":"))

    def test_stage_reservation_rejects_legacy_and_incomplete_preparation(self):
        from research_platform.hpc.remote import execute_stage_plan

        _, manifest, local, _ = self._filtered_batch()
        options = dict(workspace_root=local.parents[4], run_root=local.parents[1], manifest=manifest, exclude_file=None)
        plan = render_stage_commands(**options)
        legacy = dict(plan)
        del legacy["remote_roots"]
        manifest["hpc"]["remote_run_root"] = "relative"
        preview = render_stage_commands(**options)
        for report in (legacy, plan | {"prepare_commands": []}, preview):
            with self.subTest(report=report["prepare_commands"]):
                self.assertFalse(execute_stage_plan(report)["ok"])

    def test_stage_reservation_rechecks_runtime_paths_on_rendered_previews(self):
        from research_platform.hpc.remote import execute_stage_plan

        _, manifest, local, _ = self._filtered_batch()
        for field, settings in (
            ("work_dir", {"execution": {"work_dir": "relative/work"}}),
            ("log_out", {"slurm": {"jobspec": {"log_out": "/peer/logs/slurm-%j.out"}}}),
        ):
            with self.subTest(field=field):
                preview = render_stage_commands(
                    workspace_root=local.parents[4], run_root=local.parents[1],
                    manifest=manifest | settings, exclude_file=None,
                )
                failure = execute_stage_plan(preview)
                self.assertFalse(failure["ok"])
                self.assertIn(field, failure["error"])

    def test_reviewed_stage_limits_exclusions_to_declared_active_files_in_order(self):
        _, manifest, local, _ = self._filtered_batch()
        run = local.parents[1]
        workspace = run.parents[2]
        root = workspace / "ops/sync/rsync"
        root.mkdir(parents=True)
        names = ["ops/sync/rsync/exclude.txt", "ops/sync/rsync/exclude.common.txt"]
        for name in names:
            (workspace / name).touch()
        entry = {"label": "demo", "kind": "directory", "source": "ops", "destination": "ops", "exclude_files": names}
        manifest["provision"] = {"scopes": [{"name": "common", "entries": [entry]}]}
        options = dict(workspace_root=workspace, run_root=run, manifest=manifest, exclude_file=None,
                       run_files=("run-manifest.yaml",))
        with self.assertRaisesRegex(ValueError, "lacks per-transfer exclusion"):
            render_stage_commands(**options)
        entry["exclude_candidates"] = [*names, "ops/sync/rsync/exclude.optional.txt"]
        for incorrect in (names[:1], names[::-1]):
            entry["exclude_files"] = incorrect
            with self.subTest(incorrect=incorrect), self.assertRaisesRegex(ValueError, "exclusion files changed"):
                render_stage_commands(**options)
        entry["exclude_files"] = entry["exclude_candidates"]
        with self.assertRaisesRegex((OSError, ValueError), "exclude.optional.txt"):
            render_stage_commands(**options)
        entry["exclude_files"] = names
        commands = render_stage_commands(**options)
        self.assertEqual(commands["push_commands"][1]["exclude_files"], names)
        self.assertIn({"path": str(workspace / entry["exclude_candidates"][-1]), "sha256": ""},
                      commands["exclude_policies"])

    def test_reviewed_stage_refuses_orphaned_active_rule_before_preparation(self):
        from research_platform.hpc.remote import execute_stage_plan

        _, manifest, local, _ = self._filtered_batch()
        run = local.parents[1]
        workspace = run.parents[2]
        policy = workspace / "ops/sync/rsync/exclude.txt"
        policy.parent.mkdir(parents=True)
        policy.write_text("private/\n")
        name = str(policy.relative_to(workspace))
        entry = {"label": "shared", "source": "ops", "destination": "ops", "kind": "directory",
                 "exclude_candidates": [name], "exclude_files": [name]}
        manifest["hpc"]["remote_run_root"] = "/remote/runs/example"
        manifest["provision"] = {"remote_workspace_root": "/remote", "scopes": [{"name": "shared", "entries": [entry]}]}
        plan = render_stage_commands(workspace_root=workspace, run_root=run, manifest=manifest, exclude_file=None,
                                     run_files=("run-manifest.yaml",))
        with mock.patch("subprocess.run", side_effect=lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0)) as child:
            self.assertTrue(execute_stage_plan(plan)["ok"])
            self.assertEqual(child.call_count, 3)
            child.reset_mock()
            shared = plan["push_commands"][1]
            shared["exclude_files"] = []
            command = shared["command"]
            index = command.index("--exclude-from")
            del command[index:index + 2]
            result = execute_stage_plan(plan)
            self.assertFalse(result["ok"], result)
            self.assertIn("exclusion files", result["error"])
            child.assert_not_called()

    def test_explicit_stage_exclusions_are_required_and_bound_to_the_issued_command(self):
        _, manifest, local, _ = self._filtered_batch()
        run = local.parents[1]
        workspace = run.parents[2]
        source = workspace / "source"
        source.mkdir()
        policy = workspace / "rules.txt"
        entry = {"label": "shared", "kind": "directory", "source": "source", "destination": "shared",
                 "exclude_files": [policy.name]}
        manifest["hpc"]["remote_run_root"] = "/remote/runs/example"
        manifest["provision"] = {"remote_workspace_root": "/remote", "scopes": [{"name": "shared", "entries": [entry]}]}
        options = dict(workspace_root=workspace, run_root=run, manifest=manifest, exclude_file=None)
        from research_platform.hpc.remote import execute_stage_plan

        with self.subTest(change="missing"), self.assertRaisesRegex((OSError, ValueError), policy.name):
            render_stage_commands(**options)
        for change in ("replacement", "truncation", "omission", "after-prepare", "after-run", "unchanged"):
            with self.subTest(change=change):
                policy.write_text("private/\n")
                plan = render_stage_commands(**options)
                command = plan["push_commands"][1]["command"]
                self.assertIn(str(policy), command)
                if change == "replacement":
                    replacement = policy.with_suffix(".new")
                    replacement.write_text("private/\n")
                    replacement.replace(policy)
                elif change == "truncation":
                    policy.write_bytes(b"")
                elif change == "omission":
                    index = command.index("--exclude-from")
                    del command[index:index + 2]
                calls = []

                def child(argv, **kwargs):
                    calls.append(argv)
                    if (change == "after-prepare" and len(calls) == 1) or (change == "after-run" and len(calls) == 2):
                        policy.write_bytes(b"")
                    return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

                with mock.patch("subprocess.run", side_effect=child):
                    result = execute_stage_plan(plan)
                if change == "unchanged":
                    self.assertTrue(result["ok"], result)
                    self.assertEqual(calls[-1], command)
                    self.assertEqual(len(calls), 3)
                else:
                    self.assertFalse(result["ok"], result)
                    self.assertIn("recovery", result)
                    self.assertNotIn(command, calls)
                    if change in ("replacement", "truncation", "omission"):
                        self.assertEqual(calls, [])

    def test_reviewed_stage_limits_sources_and_exclusion_paths(self):
        _, manifest, local, _ = self._filtered_batch()
        run = local.parents[1]
        workspace = run.parents[2]
        options = dict(workspace_root=workspace, run_root=run, manifest=manifest, exclude_file=None)
        for names in ((), ("../file",), ("/absolute",), (".",)):
            with self.subTest(names=names), self.assertRaises(ValueError):
                render_stage_commands(**options, run_files=names)
        directory = workspace / "ops/sync"
        directory.mkdir(parents=True)
        (directory / "rsync").symlink_to(workspace, target_is_directory=True)
        for path in ("../exclude.txt", "settings.yaml", "ops/sync/rsync/exclude.txt"):
            entry = {"label": "demo", "destination": "demo", "exclude_candidates": [path], "exclude_files": []}
            manifest["provision"] = {"scopes": [{"name": "common", "entries": [entry]}]}
            with self.subTest(path=path), self.assertRaises((ValueError, OSError)):
                render_stage_commands(**options, run_files=("run-manifest.yaml",))

    def test_stage_command_review_is_read_only_and_new_stage_rejects_residue(self):
        _, manifest, source, target = self._filtered_batch()
        run = source.parents[1]
        options = dict(workspace_root=run.parents[2], run_root=run, manifest=manifest, exclude_file=None)
        commands = render_stage_commands(**options)
        self.assertFalse((run / "hpc").exists())
        report = build_stage_plan(**options, status={}, require_new_stage=True)["report"]
        self.assertEqual({key: report[key] for key in commands}, commands)
        target.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            build_stage_plan(**options, status={}, require_new_stage=True)
        self.assertEqual(target.read_bytes(), b"keep")

    def test_filtered_input_is_staged_without_probing_the_remote_path(self):
        stage, manifest, source, target = self._filtered_batch()
        remote = Path(manifest["batch"]["path"])
        stat = Path.stat

        def local_only(path, *args, **kwargs):
            self.assertNotEqual(path, remote)
            return stat(path, *args, **kwargs)

        with mock.patch.object(Path, "stat", local_only):
            for _ in range(2):
                self.assertIn(str(target), stage(manifest)["staged_files"])
        self.assertEqual(target.read_bytes(), source.read_bytes())
        self.assertEqual(remote.read_bytes(), b"wrong\n")

    def test_filtered_input_requires_consistent_paths_command_and_digest(self):
        stage, manifest, source, target = self._filtered_batch()
        for key, value in (
            ("name", "other"), ("path", "wrong"), ("local_path", "wrong"),
            ("source_sha256", None), ("source_sha256", "0" * 64),
        ):
            changed = deepcopy(manifest)
            changed["batch"][key] = value
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "batch"):
                stage(changed)
        for key in ("local_path", "path", "source_sha256", "source_path", "filters"):
            changed = deepcopy(manifest)
            del changed["batch"][key]
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, "batch"):
                stage(changed)
        command = manifest["execution"]["command"]
        for values in ([], command * 2, ["batch_manifest=wrong"]):
            changed = deepcopy(manifest)
            changed["execution"]["command"] = values
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "batch"):
                stage(changed)
        source.write_bytes(b"changed\n")
        with self.assertRaisesRegex(ValueError, "batch"):
            stage(manifest)
        source.rename(source.with_name("missing.tsv"))
        with self.assertRaisesRegex(ValueError, "batch"):
            stage(manifest)
        self.assertFalse(target.exists())

    def test_filtered_input_rejects_edited_stage_on_repeat(self):
        stage, manifest, _, target = self._filtered_batch()
        stage(manifest)
        target.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "batch"):
            stage(manifest)
        self.assertEqual(target.read_bytes(), b"changed")

    def test_remote_filtered_argument_requires_batch_even_if_mapping_is_removed(self):
        stage, manifest, _, target = self._filtered_batch()
        for removed in (
            ("local_path", "source_path"), ("local_path", "filters"), ("source_path", "filters"),
            ("local_path", "source_path", "filters"), ("local_path", "source_path", "filters", "path"),
            tuple(manifest["batch"]),
        ):
            changed = deepcopy(manifest)
            for key in removed:
                del changed["batch"][key]
            if not changed["batch"]:
                del changed["batch"]
            with self.subTest(removed=removed), self.assertRaisesRegex(ValueError, "batch"):
                stage(changed)
        self.assertFalse(target.exists())

    def test_legacy_local_filtered_argument_requires_replanning(self):
        stage, manifest, _, target = self._filtered_batch()
        batch = manifest["batch"]
        batch["path"] = batch.pop("local_path")
        manifest["execution"]["command"] = ["example", f"batch_manifest={batch['path']}"]
        with self.assertRaisesRegex(ValueError, "batch"):
            stage(manifest)
        self.assertFalse(target.exists())

    def test_filtered_input_in_manifest_requires_matching_command(self):
        stage, manifest, _, target = self._filtered_batch()
        for field in ("path", "local_path"):
            for command in (["example"], ["example", "batch_manifest=sheet.csv"]):
                changed = deepcopy(manifest)
                changed["batch"] = {field: manifest["batch"][field]}
                changed["execution"]["command"] = command
                with self.subTest(field=field, command=command), self.assertRaisesRegex(ValueError, "batch"):
                    stage(changed)
        self.assertFalse(target.exists())

    def test_unrelated_batch_metadata_does_not_add_a_transfer(self):
        stage, manifest, source, target = self._filtered_batch()
        for batch in (
            {"local_path": str(source)}, {"source_path": "unrelated", "filters": {"x": 1}},
            {"local_path": "sheet.csv", "filters": {"x": 1}},
            {"local_path": "sheet.csv", "source_path": "data.csv"},
        ):
            manifest["batch"] = batch
            manifest["execution"]["command"] = ["example"]
            with self.subTest(batch=batch):
                self.assertNotIn(str(target), stage(manifest)["staged_files"])
        self.assertFalse(target.exists())

    def test_filtered_input_rejects_linked_sources_and_destinations(self):
        for location in ("source", "target"):
            for kind in ("link", "parent", "hardlink"):
                stage, manifest, source, target = self._filtered_batch()
                path = source if location == "source" else target
                external = source.parents[2] / "other"
                external.mkdir()
                sentinel = external / path.name
                sentinel.write_bytes(source.read_bytes() if location == "source" else b"preserve")
                original = sentinel.read_bytes()
                if location == "source":
                    source.rename(external / "original")
                path.parent.parent.mkdir(parents=True, exist_ok=True)
                if kind == "parent":
                    if path.parent.exists():
                        path.parent.rename(external / "previous")
                    path.parent.symlink_to(external, target_is_directory=True)
                else:
                    path.parent.mkdir(exist_ok=True)
                    if kind == "link":
                        path.symlink_to(sentinel)
                    else:
                        path.hardlink_to(sentinel)
                with self.subTest(location=location, kind=kind), self.assertRaisesRegex(ValueError, "batch"):
                    stage(manifest)
                self.assertEqual(sentinel.read_bytes(), original)

    def test_stage_plan_renders_push_commands_per_scope_with_scope_excludes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir).resolve()
            run_root = workspace_root / "artifacts" / "runs" / "unit"
            (workspace_root / "project" / "demo").mkdir(parents=True, exist_ok=True)
            (workspace_root / "packages" / "research-core").mkdir(parents=True, exist_ok=True)
            (workspace_root / "ops" / "sync" / "rsync").mkdir(parents=True, exist_ok=True)
            (workspace_root / "ops" / "sync" / "rsync" / "exclude.txt").write_text(".git/\n", encoding="utf-8")
            (workspace_root / "ops" / "sync" / "rsync" / "exclude.common.txt").write_text("tests/\n", encoding="utf-8")
            run_root.mkdir(parents=True, exist_ok=True)
            (run_root / "run-manifest.yaml").write_text("run_id: unit\n", encoding="utf-8")
            (run_root / "submit.sbatch").write_text("#!/bin/bash\n", encoding="utf-8")

            manifest = {
                "run_id": "unit",
                "execution": {"command": ["bash", "artifacts/runs/unit/execute.sh"]},
                "slurm": {"script_path": "artifacts/runs/unit/submit.sbatch"},
                "hpc": {
                    "ssh_host": "example-hpc",
                    "remote_workspace_root": "remote/workspace",
                    "remote_run_root": "remote/workspace/artifacts/runs/unit",
                },
                "provision": {
                    "remote_workspace_root": "remote/workspace",
                    "scopes": [
                        {
                            "name": "common",
                            "entries": [
                                {
                                    "label": "project-overlay",
                                    "kind": "directory",
                                    "source": "project/demo",
                                    "destination": "project/demo",
                                    "exclude_files": ["ops/sync/rsync/exclude.txt", "ops/sync/rsync/exclude.common.txt"],
                                }
                            ],
                        }
                    ],
                },
            }
            (run_root / "execute.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            plan = build_stage_plan(
                workspace_root=workspace_root,
                run_root=run_root,
                manifest=manifest,
                status={"state": "planned"},
                exclude_file=workspace_root / "ops" / "sync" / "rsync" / "exclude.txt",
            )["report"]

        self.assertIn("--exclude-from", plan["push_command"])
        self.assertNotIn("--relative", plan["push_command"])
        self.assertEqual(len(plan["push_commands"]), 2)
        scope_push = next(push for push in plan["push_commands"] if push["scope"] == "common")
        rendered = " ".join(scope_push["command"])
        self.assertIn("--exclude-from", rendered)
        self.assertIn("ops/sync/rsync/exclude.common.txt", rendered)

    def test_stage_plan_preserves_run_local_command_file_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            run_root = workspace_root / "artifacts" / "runs" / "unit"
            batch_path = run_root / "inputs" / "filtered.tsv"
            batch_path.parent.mkdir(parents=True, exist_ok=True)
            run_root.mkdir(parents=True, exist_ok=True)
            (run_root / "run-manifest.yaml").write_text("run_id: unit\n", encoding="utf-8")
            (run_root / "submit.sbatch").write_text("#!/bin/bash\n", encoding="utf-8")
            batch_path.write_text("subject_id\nsub-001\n", encoding="utf-8")

            manifest = {
                "run_id": "unit",
                "execution": {
                    "command": [
                        "snakemake",
                        "--config",
                        "batch_manifest=artifacts/runs/unit/inputs/filtered.tsv",
                    ]
                },
                "slurm": {"script_path": "artifacts/runs/unit/submit.sbatch"},
                "hpc": {
                    "ssh_host": "example-hpc",
                    "remote_workspace_root": "remote/workspace",
                    "remote_run_root": "remote/workspace/artifacts/runs/unit",
                },
            }

            plan = build_stage_plan(
                workspace_root=workspace_root,
                run_root=run_root,
                manifest=manifest,
                status={"state": "planned"},
                exclude_file=None,
            )["report"]
            staged_exists = (run_root / "hpc" / "stage" / "inputs" / "filtered.tsv").exists()
            local_files_exist = all(Path(path).is_file() for path in plan["local_files_written"])

        staged_files = [Path(path).relative_to(run_root / "hpc" / "stage") for path in plan["staged_files"]]
        self.assertIn(Path("inputs/filtered.tsv"), staged_files)
        self.assertTrue(staged_exists)
        self.assertEqual(
            plan["local_files_written"],
            [*plan["staged_files"], str(run_root / "hpc" / "stage-plan.yaml")],
        )
        self.assertTrue(local_files_exist)

    def test_stage_plan_preserves_workspace_relative_destinations_for_file_and_directory_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir).resolve()
            run_root = workspace_root / "artifacts" / "runs" / "unit"
            (workspace_root / "WORKSPACE.yaml").write_text("workspace:\n  name: demo\n", encoding="utf-8")
            (workspace_root / "packages" / "research-ml").mkdir(parents=True, exist_ok=True)
            (workspace_root / "ops" / "sync" / "rsync").mkdir(parents=True, exist_ok=True)
            (workspace_root / "ops" / "sync" / "rsync" / "exclude.txt").write_text(".git/\n", encoding="utf-8")
            run_root.mkdir(parents=True, exist_ok=True)
            (run_root / "run-manifest.yaml").write_text("run_id: unit\n", encoding="utf-8")

            manifest = {
                "run_id": "unit",
                "execution": {"command": ["python3", "-m", "module"]},
                "hpc": {
                    "ssh_host": "example-hpc",
                    "remote_workspace_root": "remote/workspace",
                    "remote_run_root": "remote/workspace/artifacts/runs/unit",
                },
                "provision": {
                    "remote_workspace_root": "remote/workspace",
                    "scopes": [
                        {
                            "name": "common",
                            "entries": [
                                {
                                    "label": "workspace-config",
                                    "kind": "file",
                                    "source": "WORKSPACE.yaml",
                                    "destination": "WORKSPACE.yaml",
                                    "exclude_files": ["ops/sync/rsync/exclude.txt"],
                                },
                                {
                                    "label": "research-ml",
                                    "kind": "directory",
                                    "source": "packages/research-ml",
                                    "destination": "packages/research-ml",
                                    "exclude_files": ["ops/sync/rsync/exclude.txt"],
                                },
                            ],
                        }
                    ],
                },
            }

            plan = build_stage_plan(
                workspace_root=workspace_root,
                run_root=run_root,
                manifest=manifest,
                status={"state": "planned"},
                exclude_file=workspace_root / "ops" / "sync" / "rsync" / "exclude.txt",
            )["report"]

        file_push = next(push for push in plan["push_commands"] if push["label"] == "workspace-config")
        directory_push = next(push for push in plan["push_commands"] if push["label"] == "research-ml")
        self.assertEqual(file_push["destination"], "WORKSPACE.yaml")
        self.assertTrue(file_push["command"][-1].endswith("remote/workspace/WORKSPACE.yaml"))
        self.assertEqual(directory_push["destination"], "packages/research-ml")
        self.assertTrue(directory_push["command"][-1].endswith("remote/workspace/packages/research-ml/"))

    def test_stage_plan_renders_push_commands_for_ops_root_and_research_hpc_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir).resolve()
            run_root = workspace_root / "artifacts" / "runs" / "unit"
            (workspace_root / "ops" / "envs" / "dev").mkdir(parents=True, exist_ok=True)
            (workspace_root / "ops" / "scripts").mkdir(parents=True, exist_ok=True)
            (workspace_root / "packages" / "research-hpc").mkdir(parents=True, exist_ok=True)
            (workspace_root / "ops" / "sync" / "rsync").mkdir(parents=True, exist_ok=True)
            (workspace_root / "ops" / "sync" / "rsync" / "exclude.txt").write_text(".git/\n", encoding="utf-8")
            (workspace_root / "ops" / "sync" / "rsync" / "exclude.common.txt").write_text("tests/\n", encoding="utf-8")
            run_root.mkdir(parents=True, exist_ok=True)
            (run_root / "run-manifest.yaml").write_text("run_id: unit\n", encoding="utf-8")

            manifest = {
                "run_id": "unit",
                "execution": {"command": ["python3", "-m", "module"]},
                "hpc": {
                    "ssh_host": "example-hpc",
                    "remote_workspace_root": "remote/workspace",
                    "remote_run_root": "remote/workspace/artifacts/runs/unit",
                },
                "provision": {
                    "remote_workspace_root": "remote/workspace",
                    "scopes": [
                        {
                            "name": "common",
                            "entries": [
                                {
                                    "label": "ops-root",
                                    "kind": "directory",
                                    "source": "ops",
                                    "destination": "ops",
                                    "exclude_files": ["ops/sync/rsync/exclude.txt", "ops/sync/rsync/exclude.common.txt"],
                                },
                                {
                                    "label": "research-hpc",
                                    "kind": "directory",
                                    "source": "packages/research-hpc",
                                    "destination": "packages/research-hpc",
                                    "exclude_files": ["ops/sync/rsync/exclude.txt", "ops/sync/rsync/exclude.common.txt"],
                                },
                            ],
                        }
                    ],
                },
            }

            plan = build_stage_plan(
                workspace_root=workspace_root,
                run_root=run_root,
                manifest=manifest,
                status={"state": "planned"},
                exclude_file=workspace_root / "ops" / "sync" / "rsync" / "exclude.txt",
            )["report"]

        labels = {push["label"] for push in plan["push_commands"]}
        self.assertIn("ops-root", labels)
        self.assertIn("research-hpc", labels)
        ops_push = next(push for push in plan["push_commands"] if push["label"] == "ops-root")
        hpc_push = next(push for push in plan["push_commands"] if push["label"] == "research-hpc")
        self.assertTrue(ops_push["command"][-1].endswith("remote/workspace/ops/"))
        self.assertTrue(hpc_push["command"][-1].endswith("remote/workspace/packages/research-hpc/"))
        self.assertIn("ops/sync/rsync/exclude.common.txt", " ".join(ops_push["command"]))
        self.assertIn("ops/sync/rsync/exclude.common.txt", " ".join(hpc_push["command"]))

    def test_pull_plan_remains_artifact_only_for_phase_2a(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir).resolve()
            run_root = workspace_root / "artifacts" / "runs" / "unit"
            (workspace_root / "ops" / "sync" / "rsync").mkdir(parents=True, exist_ok=True)
            (workspace_root / "ops" / "sync" / "rsync" / "exclude.txt").write_text(".git/\n", encoding="utf-8")
            run_root.mkdir(parents=True, exist_ok=True)

            manifest = {
                "run_id": "unit",
                "hpc": {"ssh_host": "example-hpc", "remote_run_root": "remote/workspace/artifacts/runs/unit"},
            }
            plan = build_pull_plan(
                workspace_root=workspace_root,
                run_root=run_root,
                manifest=manifest,
                status={"state": "planned"},
                exclude_file=workspace_root / "ops" / "sync" / "rsync" / "exclude.txt",
            )["report"]
            local_files_exist = all(Path(path).is_file() for path in plan["local_files_written"])

        self.assertEqual(plan["pull_scope"], "artifacts")
        self.assertEqual(plan["subpath"], "")
        self.assertEqual(plan["remote_source"], "remote/workspace/artifacts/runs/unit")
        self.assertEqual(plan["destination"], str(run_root / "hpc" / "pulled"))
        self.assertTrue(plan["progress"])
        self.assertEqual(plan["pull_command"][0], "rsync")
        self.assertIn("--progress", plan["pull_command"])
        self.assertEqual(plan["local_files_written"], [])
        self.assertTrue(local_files_exist)

    def test_pull_plan_with_subpath_defaults_destination_under_pulled_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            run_root = workspace_root / "artifacts" / "runs" / "unit"
            run_root.mkdir(parents=True, exist_ok=True)

            manifest = {
                "run_id": "unit",
                "hpc": {"ssh_host": "example-hpc", "remote_run_root": "remote/workspace/artifacts/runs/unit"},
            }
            plan = build_pull_plan(
                workspace_root=workspace_root,
                run_root=run_root,
                manifest=manifest,
                status={"state": "planned"},
                exclude_file=None,
                subpath="outputs/fmripost_aroma",
            )["report"]

        expected_destination = run_root / "hpc" / "pulled" / "outputs" / "fmripost_aroma"
        self.assertEqual(plan["subpath"], "outputs/fmripost_aroma")
        self.assertEqual(plan["remote_source"], "remote/workspace/artifacts/runs/unit/outputs/fmripost_aroma")
        self.assertEqual(plan["destination"], str(expected_destination))
        self.assertTrue(plan["pull_command"][-2].endswith(":remote/workspace/artifacts/runs/unit/outputs/fmripost_aroma/"))
        self.assertEqual(plan["pull_command"][-1], f"{expected_destination}/")

    def test_pull_plan_with_subpath_and_explicit_destination_syncs_contents_into_destination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            run_root = workspace_root / "artifacts" / "runs" / "unit"
            run_root.mkdir(parents=True, exist_ok=True)
            destination = Path(tmp_dir) / "exports" / "fmripost_aroma"

            manifest = {
                "run_id": "unit",
                "hpc": {"ssh_host": "example-hpc", "remote_run_root": "remote/workspace/artifacts/runs/unit"},
            }
            plan = build_pull_plan(
                workspace_root=workspace_root,
                run_root=run_root,
                manifest=manifest,
                status={"state": "planned"},
                exclude_file=None,
                subpath="outputs/fmripost_aroma",
                destination=destination,
            )["report"]

        self.assertEqual(plan["destination"], str(destination.resolve()))
        self.assertTrue(plan["pull_command"][-2].endswith(":remote/workspace/artifacts/runs/unit/outputs/fmripost_aroma/"))
        self.assertEqual(plan["pull_command"][-1], f"{destination.resolve()}/")

    def test_pull_plan_rejects_invalid_subpaths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            run_root = workspace_root / "artifacts" / "runs" / "unit"
            run_root.mkdir(parents=True, exist_ok=True)
            manifest = {
                "run_id": "unit",
                "hpc": {"ssh_host": "example-hpc", "remote_run_root": "remote/workspace/artifacts/runs/unit"},
            }

            with self.assertRaisesRegex(ValueError, "relative directory|relative to the remote run root|must stay within"):
                build_pull_plan(
                    workspace_root=workspace_root,
                    run_root=run_root,
                    manifest=manifest,
                    status={"state": "planned"},
                    exclude_file=None,
                    subpath="../outputs",
                )


if __name__ == "__main__":
    unittest.main()
