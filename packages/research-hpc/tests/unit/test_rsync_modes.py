from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from research_platform.hpc.ssh_profiles import SshProfile
from research_platform.hpc.sync import build_rsync_pull_command as build_host_rsync_pull_command
from research_platform.hpc.sync import build_rsync_push_command as build_host_rsync_push_command
from research_platform.hpc.transfers import build_rsync_pull_command, build_rsync_push_command, run_rsync_command


class RsyncModeTests(unittest.TestCase):
    def test_push_and_pull_recheck_ordered_exclude_files_for_host_and_profile(self) -> None:
        profile = SshProfile(name="automation", host="cluster.example", user="runner")
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve()
            primary = root / "primary exclude.txt"
            zebra = root / "zebra.txt"
            alpha = root / "alpha.txt"
            missing = root / "missing.txt"
            primary.write_text("scratch/\n", encoding="utf-8")
            zebra.write_text("# comment only\n", encoding="utf-8")
            alpha.touch()

            exclusions = {
                "exclude_file": primary,
                "exclude_files": [str(zebra), missing, str(primary), alpha, zebra],
            }
            flags = dict(dry_run=True, progress=True, itemize_changes=True, delete=True)
            profile_flags = ["--dry-run", "--progress", "--itemize-changes", "--delete"]
            push_paths = ["local/run/", "runner@cluster.example:remote/run/"]
            pull_paths = ["runner@cluster.example:remote/run", "local/run"]
            cases = (
                (
                    build_host_rsync_push_command,
                    dict(ssh_host="runner@cluster.example", source=Path("local/run"), destination="remote/run"),
                    ["rsync", "-az"],
                    push_paths,
                ),
                (
                    build_host_rsync_pull_command,
                    dict(
                        ssh_host="runner@cluster.example", source="remote/run", destination=Path("local/run"),
                        progress=True, source_is_directory=False,
                    ),
                    ["rsync", "-az", "--progress"],
                    pull_paths,
                ),
                (
                    build_rsync_push_command,
                    dict(profile=profile, source=Path("local/run"), destination="remote/run", mode="batch", **flags),
                    ["rsync", "-az", "-e", "ssh -o BatchMode=yes -o StrictHostKeyChecking=yes", *profile_flags],
                    push_paths,
                ),
                (
                    build_rsync_pull_command,
                    dict(
                        profile=profile, source="remote/run", destination=Path("local/run"),
                        mode="interactive", source_is_directory=False, **flags,
                    ),
                    ["rsync", "-az", "-e", "ssh -o BatchMode=no -o StrictHostKeyChecking=ask", *profile_flags],
                    pull_paths,
                ),
            )
            original_filters = ["--exclude-from", str(primary), "--exclude-from", str(zebra), "--exclude-from", str(alpha)]
            for builder, arguments, prefix, endpoints in cases:
                with self.subTest(builder=builder, state="original"):
                    with self.assertRaises((OSError, ValueError)):
                        builder(**arguments, **exclusions)
                    valid = exclusions | {"exclude_files": [str(zebra), str(primary), alpha, zebra]}
                    self.assertEqual(builder(**arguments, **valid), [*prefix, *original_filters, *endpoints])
                    self.assertEqual(builder(**arguments, exclude_file=None, exclude_files=[]), [*prefix, *endpoints])

            primary.unlink()
            missing.write_text("generated/\n", encoding="utf-8")
            updated_filters = ["--exclude-from", str(primary), "--exclude-from", str(zebra),
                               "--exclude-from", str(missing), "--exclude-from", str(alpha)]
            for builder, arguments, prefix, endpoints in cases:
                with self.subTest(builder=builder, state="updated"):
                    with self.assertRaises((OSError, ValueError)):
                        builder(**arguments, **exclusions)
            primary.write_text("protected/\n", encoding="utf-8")
            for builder, arguments, prefix, endpoints in cases:
                with self.subTest(builder=builder, state="restored"):
                    self.assertEqual(builder(**arguments, **exclusions), [*prefix, *updated_filters, *endpoints])

    def test_explicit_exclusion_requires_an_accessible_regular_file(self) -> None:
        profile = SshProfile(name="automation", host="cluster.example", user="runner")
        arguments = dict(source="source", destination="destination")
        cases = (
            (build_host_rsync_push_command, arguments | {"ssh_host": "example"}),
            (build_host_rsync_pull_command, arguments | {"ssh_host": "example"}),
            (build_rsync_push_command, arguments | {"profile": profile, "mode": "batch"}),
            (build_rsync_pull_command, arguments | {"profile": profile, "mode": "batch"}),
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir).resolve()
            valid = root / "valid.txt"
            valid.write_text("private/\n")
            link = root / "link.txt"
            link.symlink_to(valid)
            fifo = root / "fifo.txt"
            os.mkfifo(fifo)
            nul = root / "bad.txt"
            nul.write_bytes(b"private/\x00\n")
            restricted = root / "restricted.txt"
            restricted.touch(mode=0o000)
            redirected = root / "redirected"
            redirected.symlink_to(root, target_is_directory=True)
            invalid = [root / "missing.txt", root, valid / "child", link, fifo, nul,
                       redirected / valid.name, "-", "bad\x00path", ""]
            if not os.access(restricted, os.R_OK):
                invalid.append(restricted)
            for builder, kwargs in cases:
                for path in invalid:
                    for filters in ({"exclude_file": path}, {"exclude_file": valid, "exclude_files": [path]}):
                        with self.subTest(builder=builder, filters=filters), self.assertRaises((OSError, ValueError)):
                            builder(**kwargs, **filters)

    def test_alias_plus_user_is_preserved_in_push_and_pull_remote_endpoints(self) -> None:
        profile = SshProfile(
            name="alias",
            ssh_config_host="configured-alias",
            user="configured-user",
        )

        push = build_rsync_push_command(
            source="artifacts/runs/unit",
            profile=profile,
            destination="remote/run",
            mode="batch",
        )
        pull = build_rsync_pull_command(
            profile=profile,
            source="remote/run",
            destination="artifacts/pulled",
            mode="batch",
        )

        self.assertEqual(push[-1], "configured-user@configured-alias:remote/run/")
        self.assertEqual(pull[-2], "configured-user@configured-alias:remote/run/")

    def test_raw_runner_checks_exclusion_arguments_before_starting_child(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            policy = Path(tmp_dir).resolve() / "rules.txt"
            command = ["rsync", "-az", "--delete", f"--exclude-from={policy}", "source/", "host:destination/"]
            with mock.patch("subprocess.run") as child:
                with self.assertRaises((OSError, ValueError)):
                    run_rsync_command(command)
                child.assert_not_called()
                policy.write_text("private/\n")
                run_rsync_command(command)
                child.assert_called_once_with(command, check=False, text=True)

    def test_batch_push_command_uses_batch_safe_ssh_shell_and_excludes(self) -> None:
        profile = SshProfile(name="automation", host="cluster.example", user="runner", options={"ConnectTimeout": "10"})
        with tempfile.TemporaryDirectory() as tmp_dir:
            exclude_path = Path(tmp_dir).resolve() / "exclude.txt"
            exclude_path.write_text("scratch/\n", encoding="utf-8")

            command = build_rsync_push_command(
                source="artifacts/runs/unit",
                profile=profile,
                destination="remote/run",
                mode="batch",
                exclude_file=exclude_path,
            )

        rendered = " ".join(command)
        self.assertIn("rsync -az -e", rendered)
        self.assertIn("BatchMode=yes", rendered)
        self.assertIn("StrictHostKeyChecking=yes", rendered)
        self.assertIn("--exclude-from", command)
        self.assertEqual(command[-1], "runner@cluster.example:remote/run/")

    def test_interactive_pull_command_uses_mfa_friendly_ssh_shell(self) -> None:
        profile = SshProfile(name="interactive", host="cluster.example", user="alice")
        command = build_rsync_pull_command(
            profile=profile,
            source="remote/run",
            destination="artifacts/pulled",
            mode="interactive",
        )

        rendered = " ".join(command)
        self.assertIn("BatchMode=no", rendered)
        self.assertIn("StrictHostKeyChecking=ask", rendered)
        self.assertEqual(command[-2], "alice@cluster.example:remote/run/")
        self.assertEqual(command[-1], "artifacts/pulled/")

    def test_pull_command_renders_optional_progress_flag(self) -> None:
        profile = SshProfile(name="interactive", host="cluster.example", user="alice")
        command = build_rsync_pull_command(
            profile=profile,
            source="remote/run",
            destination="artifacts/pulled",
            mode="interactive",
            progress=True,
        )

        self.assertIn("--progress", command)

    def test_push_command_renders_optional_dry_run_progress_and_delete_flags(self) -> None:
        profile = SshProfile(name="automation", host="cluster.example", user="runner")
        command = build_rsync_push_command(
            source="artifacts/runs/unit",
            profile=profile,
            destination="remote/run",
            mode="batch",
            dry_run=True,
            progress=True,
            itemize_changes=True,
            delete=True,
        )

        self.assertIn("--dry-run", command)
        self.assertIn("--progress", command)
        self.assertIn("--itemize-changes", command)
        self.assertIn("--delete", command)


if __name__ == "__main__":
    unittest.main()
