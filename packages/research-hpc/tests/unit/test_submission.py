"""SLURM acknowledgements at the mocked submission boundary."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from research_platform.hpc.remote import build_submit_plan, execute_submit_plan
from research_platform.hpc.ssh import build_ssh_command
from research_platform.hpc.ssh_profiles import SshProfile
from research_platform.hpc.submission import checked_submission, render_stream_command


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.child = self.enterContext(mock.patch("subprocess.run"))
        self.enterContext(mock.patch("subprocess.Popen", side_effect=AssertionError))
        self.command = ["ssh", "host", "cd /run && mkdir .submission-attempt && sbatch --parsable submit.sbatch"]

    def submit(self, stdout, stderr="", code=0, command=None):
        self.child.reset_mock()
        issued = self.command if command is None else command
        self.child.return_value = subprocess.CompletedProcess(issued, code, stdout=stdout, stderr=stderr)
        result = execute_submit_plan({"submit_command": issued})
        self.child.assert_called_once()
        return result

    def assert_uncertain(self, result, code=1):
        self.assertFalse(result["ok"])
        self.assertEqual(result["returncode"], code)
        self.assertEqual(result["job_id"], "")
        self.assertEqual(result["cluster"], "")
        self.assertIn("scheduler", result["error"])

    def test_streamed_script_must_match_the_reviewed_byte_length(self):
        script = "echo café\n".encode()
        command = ["ssh", "host", render_stream_command("/run", len(script))]
        for value in (None, b"", script[:-1], script + b"\n"):
            with self.subTest(value=value):
                result = checked_submission(
                    {"submit_command": command, "stdin": value}, self.child, stream_root="/run", raw=True,
                )
                self.assertFalse(result["executed"])
        self.child.assert_not_called()

    def test_accepts_exact_reply_for_the_issued_format(self):
        plan = build_submit_plan(manifest={"run_id": "run", "hpc": {"ssh_host": "host", "remote_run_root": "/run"}}, status={})
        self.assertEqual(plan["submit_command"], self.command)
        profile = SshProfile(name="site", host="example", user="analyst", port=2222)
        ssh = build_ssh_command(profile, mode="batch", remote_command=self.command[-1])
        legacy = ["ssh", "host", "cd /run && sbatch submit.sbatch"]
        for command, stdout, job, cluster in (
            (self.command, "1", "1", ""),
            (ssh, "4294967293;Site_1.a-b\n", "4294967293", "Site_1.a-b"),
            (["sbatch", "--parsable", "submit.sbatch"], "67108865\n", "67108865", ""),
            (legacy, "Submitted batch job 45\n", "45", ""),
            (legacy, "Submitted batch job 517 on cluster demo", "517", "demo"),
        ):
            with self.subTest(stdout=stdout):
                result = self.submit(stdout, "sbatch: notice: allocated account 123\n", command=command)
                self.assertTrue(result["ok"])
                self.assertEqual(result["command"], command)
                self.assertEqual((result["job_id"], result["cluster"]), (job, cluster))

    def test_rejects_noncanonical_ambiguous_or_wrong_format(self):
        for stdout in ("", None, b"517", "0", "001", "-2", "+5", "٥", "67108864", "134217728",
                       "4294967294", "4294967295", "4294967296", "9" * 4500, "517.batch", "517_1",
                       "517;", "517;all", "517;ALL", "517;_site", "517;demo;two", "517;demo/x",
                       " 517", "517 ", "517\n\n", "517\n517", "Welcome\n517\n",
                       "Submitted batch job 517\n"):
            with self.subTest(stdout=str(stdout)[:30]):
                self.assert_uncertain(self.submit(stdout))
        legacy = ["ssh", "host", "cd /run && sbatch submit.sbatch"]
        for stdout in ("517", "prefix Submitted batch job 517", "Submitted batch job 517 on cluster all"):
            with self.subTest(legacy=stdout):
                self.assert_uncertain(self.submit(stdout, command=legacy))

    def test_submission_checks_reported_process_arguments(self):
        completed = subprocess.CompletedProcess(self.command, 0, stdout="517\n", stderr="")
        del completed.args
        self.child.return_value = completed
        self.assert_uncertain(execute_submit_plan({"submit_command": self.command}))
        self.child.assert_called_once()
        for args in ([], None, " ".join(self.command), ["ssh", "other", self.command[-1]],
                     ["ssh", "host", "cd /run && sbatch submit.sbatch"],
                     ["ssh", "host", "cd /other && sbatch --parsable submit.sbatch"]):
            with self.subTest(args=args):
                self.child.reset_mock()
                self.child.return_value = subprocess.CompletedProcess(args, 0, stdout="517\n", stderr="")
                result = execute_submit_plan({"submit_command": self.command})
                self.child.assert_called_once()
                self.assert_uncertain(result)
                self.assertEqual(result["command"], self.command)

    def test_submission_allows_temporary_scheduler_retries(self):
        retries = (
            "sbatch: error: Slurm job queue full, sleeping and retrying\n"
            "sbatch: error: Slurm temporarily unable to accept job, sleeping and retrying\n"
            "sbatch: error: Job creation temporarily disabled, retrying\n"
        )
        self.assertTrue(self.submit("517\n", retries + "sbatch: warning: using default account")["ok"])
        for error in ("sbatch: error: Invalid directive", "SBATCH: ERROR: Unable to open file",
                      "sbatch: error: Job creation temporarily disabled, retrying failed"):
            with self.subTest(error=error):
                self.assert_uncertain(self.submit("517\n", retries + error))

    def test_rejects_conflicting_stderr_or_bad_status(self):
        for stderr in (None, b"", "Submitted batch job 517", "warning: Submitted batch job 888\n",
                       "sbatch: 517\n", "notice\n  SBATCH: 619;south \n", "sbatch: fatal: controller lost",
                       "sbatch: error: Batch job submission failed: Invalid account\n",
                       "Batch job submission failed: Invalid account\n",
                       "notice\n517\n", " 123;south \n", "517;site\nnotice"):
            with self.subTest(stderr=stderr):
                self.assert_uncertain(self.submit("517\n", stderr))
        for code in (False, 0.0, None, -1, 256, "0", 1, 37, 255):
            with self.subTest(code=code):
                self.assert_uncertain(self.submit("517\n", code=code), code if code in (1, 37, 255) else 1)
        self.child.reset_mock()
        self.child.side_effect = OSError("connection lost")
        self.assert_uncertain(execute_submit_plan({"submit_command": self.command}))
        self.child.assert_called_once()

    def test_unrelated_commands_cannot_produce_an_acknowledgement(self):
        self.child.side_effect = AssertionError
        for command in ([], ["echo", "sbatch --parsable submit.sbatch"], ["ssh", "host", "echo sbatch --parsable submit.sbatch"],
                        ["ssh", "host", self.command[-1] + " && true"], ["ssh", "host", "cd /run; true && sbatch --parsable submit.sbatch"]):
            with self.subTest(command=command):
                result = execute_submit_plan({"submit_command": command})
                self.assertFalse(result["ok"])
                self.assertEqual(result["job_id"], "")
                self.assertIn("Unsupported", result["error"])
        self.child.assert_not_called()

    def test_generated_remote_plan_cannot_submit_twice_after_lost_reply(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        plan = build_submit_plan(
            manifest={"run_id": "run", "hpc": {"ssh_host": "host", "remote_run_root": str(root)}},
            status={},
        )
        launches = []

        def ssh(argv, **kwargs):
            parts = argv[-1].split(" && ")
            self.assertEqual(parts[0], f"cd {root}")
            self.assertEqual(parts[-1], "sbatch --parsable submit.sbatch")
            if len(parts) == 3:
                self.assertEqual(parts[1], "mkdir .submission-attempt")
                try:
                    (root / ".submission-attempt").mkdir()
                except FileExistsError:
                    return subprocess.CompletedProcess(argv, 1, stdout="", stderr="already attempted")
            else:
                self.assertEqual(len(parts), 2)
            launches.append(argv)
            raise OSError("lost reply")

        self.child.side_effect = ssh
        self.assert_uncertain(execute_submit_plan(plan))
        self.assert_uncertain(execute_submit_plan(plan))
        self.assertEqual(len(launches), 1)
