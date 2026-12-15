from __future__ import annotations

from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from research_platform.hpc.connection import ResolvedHpcConnection
from research_platform.hpc.remote import verify_remote_paths


class RemoteVerifyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch("subprocess.run", side_effect=AssertionError))
        self.enterContext(mock.patch("subprocess.Popen", side_effect=AssertionError))

    def _connection(self):
        return self.enterContext(mock.patch(
            "research_platform.hpc.remote.resolve_hpc_connection",
            return_value=ResolvedHpcConnection(kind="ssh-host", ssh_target="example", mode="batch"),
        ))

    def test_invalid_requests_stop_before_connection(self):
        connection = self._connection()
        for paths in (None, [], "", "/remote", b"data", [None], [False], [42], [b"x"], [""], ["."],
                      [".."], ["a/../b"], ["a/./b"], [" x"], ["x "], ["x\ty"], ["x\ny"], ["x\ry"],
                      ["x\x00y"], ["x\x7fy"], ["x\u2028y"]):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                verify_remote_paths(paths=paths, runner=mock.Mock(side_effect=AssertionError))
        connection.assert_not_called()

    def test_literal_requests_are_quoted_once_and_reported_in_request_order(self):
        connection = self._connection()
        paths = ["résultats/a b", "/root//a/", "/root/a", "/x/'shell$*", "file"]
        output = "Welcome to the cluster\n" + "".join(f"present\t{path}\n" for path in reversed(paths))
        runner = mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout=output, stderr=""))
        report = verify_remote_paths(paths=[*paths, Path("file"), paths[0]], runner=runner)
        self.assertTrue(report["ok"])
        self.assertEqual(report["paths"], [{"path": path, "exists": True} for path in paths])
        self.assertIn(shlex.join(paths), report["command"][-1])
        self.assertEqual(report["command"][-1].count("résultats"), 1)
        connection.assert_called_once()
        runner.assert_called_once()

    def test_rejects_incomplete_duplicate_foreign_or_malformed_responses(self):
        self._connection()
        a, b = "present\t/A\n", "present\t/B\n"
        for stdout in ("", a, a + b + a, "missing\t/A\n" + a + b, a + b + "present\t/C\n",
                       a + b + "other\t/A\n", a + b + "missing /A\n", " " + a + b,
                       a + "present\t/B \n", a + b + "missing\t\n", a + b + "Present\t/A\n"):
            runner = mock.Mock(return_value=subprocess.CompletedProcess([], 0, stdout=stdout, stderr=""))
            with self.subTest(stdout=stdout), self.assertRaisesRegex(ValueError, "verification"):
                verify_remote_paths(paths=["/A", "/B"], runner=runner)

    def test_transport_failure_has_no_path_conclusions(self):
        self._connection()
        for stdout in ("present\t/A\n", None):
            runner = mock.Mock(return_value=subprocess.CompletedProcess([], 255, stdout=stdout, stderr="lost"))
            report = verify_remote_paths(paths=["/A", "/B"], runner=runner)
            self.assertEqual(report["returncode"], 255)
            self.assertFalse(report["ok"])
            self.assertEqual(report["paths"], [])

    def test_malformed_transport_and_launch_errors_are_actionable(self):
        self._connection()
        for response in (None, subprocess.CompletedProcess([], False, "present\t/A\n", ""),
                         subprocess.CompletedProcess([], 0.0, "present\t/A\n", ""),
                         subprocess.CompletedProcess([], 0, None, ""), subprocess.CompletedProcess([], 0, b"bytes", "")):
            with self.subTest(response=response), self.assertRaisesRegex(ValueError, "verification"):
                verify_remote_paths(paths=["/A"], runner=mock.Mock(return_value=response))
        with self.assertRaisesRegex(ValueError, "SSH"):
            verify_remote_paths(paths=["/A"], runner=mock.Mock(side_effect=OSError("launch failed")))

    def test_verify_remote_paths_resolves_profile_role_and_parses_statuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "ssh.yaml"
            config_path.write_text(
                "\n".join(
                    [
                        "profiles:",
                        "  site:",
                        "    defaults:",
                        "      host: cluster.example",
                        "    roles:",
                        "      login:",
                        "        user: analyst",
                        "      robot:",
                        "        user: robot-user",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            calls: list[list[str]] = []

            def runner(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
                calls.append(command)
                return subprocess.CompletedProcess(
                    command,
                    0,
                    stdout="present\t/remote/a\nmissing\t/remote/b\n",
                    stderr="",
                )

            report = verify_remote_paths(
                paths=["/remote/a", "/remote/b", "/remote/a"],
                profile_name="site",
                role="robot",
                config_path=config_path,
                runner=runner,
            )

        self.assertEqual(report["returncode"], 0)
        self.assertFalse(report["ok"])
        self.assertEqual(
            report["paths"],
            [
                {"path": "/remote/a", "exists": True},
                {"path": "/remote/b", "exists": False},
            ],
        )
        self.assertEqual(report["connection"]["profile"], "site")
        self.assertEqual(report["connection"]["role"], "robot")
        self.assertEqual(report["connection"]["target"], "robot-user@cluster.example")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "ssh")
        self.assertIn("BatchMode=yes", " ".join(calls[0]))


if __name__ == "__main__":
    unittest.main()
