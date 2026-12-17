"""BIDS project setup using only synthetic workspaces."""

from contextlib import chdir, redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest import mock

for package in ("research-core", "research-hpc", "research-neuro"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / package / "src"))

from research_platform.core import cli
from research_platform.core.config import load_yaml, write_yaml
from research_platform.core.run_lifecycle import validate_run_id


class BidsProjectInitTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.projects = self.root / "project"
        self.study = self.root / "raw #1"
        self.derivative = self.root / "derived"
        self.study.mkdir()
        self.derivative.mkdir()
        write_yaml(self.root / "WORKSPACE.yaml", {"repos": {"project_root": "project"}})
        self.enterContext(mock.patch.dict(os.environ, {"RESEARCH_PLATFORM_ROOT": str(self.root)}, clear=True))
        self.env = self.enterContext(mock.patch.object(cli, "load_local_hpc_env_defaults"))
        self.target = self.enterContext(mock.patch.object(cli, "apply_hpc_target_defaults", return_value=None))
        self.enterContext(redirect_stderr(io.StringIO()))

    def command(self, tool="deepprep", project="demo"):
        subtype = "bids-analysis" if tool == "feat" else "bids-preprocess"
        return ["project", "init", subtype, "--tool", tool, "--project", project,
                "--study-root", str(self.study), "--derivative-root", str(self.derivative)]

    def onboard(self, tool, project, task):
        answers = [project, str(self.study), str(self.derivative)]
        workflow = "analysis" if tool == "feat" else "preprocess"
        answers.insert(3 if tool == "feat" else 0, tool)
        with mock.patch("builtins.input", side_effect=["", *answers, task, "/remote/raw #1", ""]):
            return cli.main(["onboard", workflow])

    def test_preprocess_options_are_single_explicit_values(self):
        for extra in (["--tool", "deepprep"], ["--study-root", "."], ["--task-id", "01", "--task-id", "02"],
                      ["--remote-study-root", "/data "], ["--task", "01"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                cli.main(self.command(project=extra[0][2:]) + extra)
        args = self.command()
        args[args.index("--study-root") + 1] = ""
        with self.assertRaises(SystemExit):
            cli.main(args)
        self.assertFalse(self.projects.exists())

    def test_explicit_roots_and_names_must_survive_reload(self):
        unsafe = self.root / "raw${EXAMPLE:-1}"
        unsafe.mkdir()
        (self.root / "my data").symlink_to(unsafe, target_is_directory=True)
        multiline = self.root / "raw\ninsert"
        multiline.mkdir()
        (self.root / "my events").symlink_to(multiline, target_is_directory=True)
        for tool, option, value in (
            ("deepprep", "--remote-study-root", "/raw\tdata"),
            ("fmripost_aroma", "--remote-derivative-root", "/raw/../derived"),
            ("feat", "--remote-events-root", "/raw\ndata"),
            ("feat", "--remote-confounds-root", "/remote/${EXAMPLE}"),
            ("feat", "--project", "demo${EXAMPLE}"),
            ("deepprep", "--study-root", str(unsafe)),
            ("fmripost_aroma", "--study-root", str(self.root / "my data")),
            ("feat", "--events-root", str(self.root / "my events")),
        ):
            args = self.command(tool, tool + option)
            if option in ("--remote-events-root", "--remote-confounds-root"):
                args += ["--events-root", str(self.study), "--confounds-root", str(self.study)]
            if option not in args:
                args += [option, value]
            else:
                args[args.index(option) + 1] = value
            with self.subTest(option=option), self.assertRaises(SystemExit):
                cli.main(args)
        self.assertFalse(self.projects.exists())

    def test_guided_rejects_invalid_values_and_interrupted_prompts(self):
        for tool in ("feat", "deepprep", "fmripost_aroma"):
            for index, task in enumerate(("bad task", "rest ", "${TASK}", EOFError())):
                with self.subTest(tool=tool, task=task), self.assertRaises(SystemExit):
                    self.onboard(tool, f"{tool}-{index}", task)
        self.assertFalse(self.projects.exists())

    def test_guided_literals_and_next_commands(self):
        parser = cli._build_parser()
        for tool, project, task in (("feat", "Amy's lab #1", "0102"), ("deepprep", "-study", "true"),
                                    ("fmripost_aroma", "001", "task-rest+1"), ("feat", "{}", "01")):
            with self.subTest(tool=tool), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(self.onboard(tool, project, task), 0)
                folder = self.projects / project
                self.assertEqual(load_yaml(folder / "project.yaml")["name"], project)
                dataset = load_yaml(folder / "config/dataset.yaml")["dataset"]
                self.assertEqual(dataset["primary"], project)
                self.assertEqual(dataset["bids_root"], str(self.study))
                self.assertEqual(dataset["remote_bids_root"], "/remote/raw #1")
                if tool == "feat":
                    settings = load_yaml(folder / "config/analysis.yaml")["analysis"]["stages"]["first_level"]
                else:
                    settings = load_yaml(folder / "config/preprocessing.yaml")["preprocessing"]
                self.assertEqual(settings["task_id"], task)
                commands = [line[2:] for line in output.getvalue().splitlines() if line.startswith("- rp ")]
                self.assertTrue(commands)
                for command in commands:
                    parts = shlex.split(command)
                    args = parser.parse_args(parts[1:])
                    self.assertEqual(args.project, project)
                    if tool != "feat" and parts[1] in ("hpc", "run"):
                        self.assertEqual(args.profile, "example-profile")
                    if "--run-id" in parts:
                        validate_run_id(args.run_id)
        self.env.assert_not_called()
        self.target.assert_not_called()

    def test_project_destination_must_be_direct(self):
        self.projects.mkdir()
        empty = self.projects / "other"
        empty.mkdir()
        (self.projects / "alias").symlink_to(empty, target_is_directory=True)
        (self.projects / "file").touch()
        for project in ("alias", "file"):
            with self.subTest(project=project), self.assertRaises(SystemExit):
                cli.main(self.command("feat", project))
        if (self.projects / "OTHER").exists():
            with self.assertRaises(SystemExit):
                cli.main(self.command(project="OTHER"))
        self.assertEqual(list(empty.iterdir()), [])

    def test_project_parent_must_be_a_directory(self):
        self.projects.touch()
        with self.assertRaises(SystemExit):
            cli.main(self.command())
        self.assertEqual(self.projects.read_bytes(), b"")

    def test_project_root_traversal_cannot_write_through_missing_or_existing_parents(self):
        for tool, prefix, project in (
            ("feat", "missing", "existing"),
            ("deepprep", "derived", "new"),
            ("fmripost_aroma", "absent", "new"),
        ):
            with self.subTest(tool=tool):
                occupied = self.root / tool / "existing"
                occupied.mkdir(parents=True)
                original = occupied / "project.yaml"
                original.write_bytes(b"name: existing\n")
                write_yaml(self.root / "WORKSPACE.yaml", {"repos": {"project_root": f"{prefix}/../{tool}"}})
                with self.assertRaises(SystemExit):
                    cli.main(self.command(tool, project))
                self.assertEqual(original.read_bytes(), b"name: existing\n")
                self.assertEqual(list(occupied.iterdir()), [original])
                self.assertEqual(list(occupied.parent.iterdir()), [occupied])
                self.assertEqual((self.root / prefix).exists(), prefix == "derived")

    def test_project_cannot_replace_its_input_directory(self):
        project = self.projects / "demo"
        project.mkdir(parents=True)
        alias = self.root / "input"
        alias.symlink_to(project, target_is_directory=True)
        args = self.command("feat")
        args[args.index("--derivative-root") + 1] = str(alias)
        with self.assertRaisesRegex(SystemExit, "--derivative-root"):
            cli.main(args)
        self.assertEqual(list(project.iterdir()), [])
        self.assertEqual(cli.main(self.command()), 0)

    def test_explicit_dot_and_remote_only_derivative_are_preserved(self):
        with chdir(self.study):
            self.assertEqual(cli.main([
                "project", "init", "bids-preprocess", "--tool", "deepprep", "--project", "demo",
                "--study-root", ".", "--remote-derivative-root", "/derived",
            ]), 0)
        folder = self.projects / "demo/config"
        data = load_yaml(folder / "dataset.yaml")["dataset"]
        self.assertEqual(data["bids_root"], str(self.study))
        self.assertEqual(data["remote_input_derivative_root"], "/derived")
        self.assertNotIn("task_id", load_yaml(folder / "preprocessing.yaml")["preprocessing"])
        os.environ["RP_HPC_HOST"] = "example"
        self.assertEqual(load_yaml(folder / "compute.yaml")["compute"]["slurm"]["ssh_host"], "example")

    def test_configured_external_projects_directory_must_be_direct(self):
        with tempfile.TemporaryDirectory() as external:
            target = Path(external).resolve()
            self.projects.symlink_to(target, target_is_directory=True)
            with self.assertRaises(SystemExit):
                cli.main(self.command())
            self.assertEqual(list(target.iterdir()), [])
            write_yaml(self.root / "WORKSPACE.yaml", {"repos": {"project_root": str(target)}})
            self.assertEqual(cli.main(self.command()), 0)
            self.assertTrue((target / "demo/project.yaml").is_file())

    def test_one_input_directory_cannot_have_two_remote_destinations(self):
        args = self.command("fmripost_aroma")
        args += ["--remote-study-root", "/raw", "--remote-derivative-root", "/derived"]
        for alias in (self.study, self.root / self.study.name.upper()):
            if alias.exists():
                args[args.index("--derivative-root") + 1] = str(alias)
                with self.subTest(alias=alias), self.assertRaisesRegex(SystemExit, "conflicting remote_root"):
                    cli.main(args)
        self.assertFalse(self.projects.exists())
        args[-1] = "/raw"
        self.assertEqual(cli.main(args), 0)

    def test_missing_target_stops_before_writing_a_project(self):
        for project, error in (("missing", None), ("invalid", ValueError("private-target-details"))):
            self.target.side_effect = error
            with self.subTest(project=project), redirect_stdout(io.StringIO()) as output:
                with self.assertRaisesRegex(SystemExit, "omit --hpc-target") as caught:
                    cli.main(self.command("feat", project) + ["--hpc-target", "site"])
                self.assertNotIn("private-target-details", str(caught.exception))
                self.assertFalse((self.projects / project).exists())
                self.assertNotIn("Next commands", output.getvalue())

    def test_direct_setup_uses_only_requested_target(self):
        self.assertEqual(cli.main(self.command()), 0)
        self.env.assert_not_called()
        self.target.assert_not_called()
        site = "Amy's lab #1"
        self.target.return_value = {"ssh_profile": "private-profile", "slurm": {"account": "private-account"}}
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(self.command("feat", "analysis") + ["--hpc-target", site]), 0)
        self.target.assert_called_once_with(project_name="analysis", target_name=site, root=self.root)
        compute = load_yaml(self.projects / "analysis/config/compute.yaml")["compute"]
        self.assertEqual(compute["slurm"]["account"], "private-account")
        summary = output.getvalue()
        self.assertNotIn("private-", summary)
        self.assertIn("SSH profile", summary)
        self.assertIn("remote paths", summary)
        commands = [line[2:] for line in summary.splitlines() if line.startswith("- RESEARCH_HPC_TARGET=")]
        self.assertEqual(len(commands), 4)
        parser = cli._build_parser()
        for command in commands:
            assignment, program, *args = shlex.split(command)
            self.assertEqual(assignment, f"RESEARCH_HPC_TARGET={site}")
            self.assertEqual(program, "rp")
            self.assertEqual(parser.parse_args(args).project, "analysis")
            self.assertNotIn("--profile", args)
