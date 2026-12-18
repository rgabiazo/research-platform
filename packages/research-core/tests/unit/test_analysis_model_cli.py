from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

CORE_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
HPC_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-hpc"
NEURO_PACKAGE_ROOT = WORKSPACE_ROOT / "packages" / "research-neuro"
sys.path.insert(0, str(CORE_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(HPC_PACKAGE_ROOT / "src"))
sys.path.insert(0, str(NEURO_PACKAGE_ROOT / "src"))

from research_platform.core.cli import main
from research_platform.core.config import load_yaml, write_yaml


class AnalysisModelCliTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ, {}, clear=True))
        self.defaults = [
            self.enterContext(mock.patch("research_platform.core." + name, return_value=None))
            for name in ("cli.load_local_hpc_env_defaults", "cli.apply_hpc_target_defaults", "config.apply_hpc_target_defaults")
        ]

    def _model_fixture(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self._write_workspace(root)
        project = self._write_analysis_project(root)
        self._write_model(project)
        return root, project / "config/analysis/models/task_glm.yaml"

    def test_model_commands_do_not_load_site_defaults(self):
        root, _ = self._model_fixture()
        for options in ([], ["--project", "project-default"]):
            for command in (
                ["init", "example", "--template", "basic", "--force"], ["copy", "example", "copied", "--force"],
                ["show", "example"], ["validate", "--all"],
            ):
                with self.subTest(options=options, command=command):
                    self.assertEqual(self._run_cli(["analysis", "model", *command, *options], workspace_root=root)[0], 0)
                    for loader in self.defaults:
                        loader.assert_not_called()

    def test_model_commands_reject_aliased_inputs(self):
        for field in ("workspace", "project", "project.yaml", "config", "analysis.yaml", "models", "model", "hardlink"):
            root, path = self._model_fixture()
            project = path.parents[3]
            alias = {
                "workspace": root / "WORKSPACE.yaml",
                "project": project, "project.yaml": project / "project.yaml", "config": project / "config",
                "analysis.yaml": project / "config/analysis.yaml", "models": path.parent,
            }.get(field, path)
            target = root / "separate"
            alias.rename(target)
            if field == "hardlink":
                alias.hardlink_to(target)
            else:
                alias.symlink_to(target)
            for command in (
                ["show", "task_glm"], ["show", "task_glm", "--format", "yaml"],
                ["validate", "task_glm"], ["validate", "--all"], ["copy", "task_glm", "other"],
                ["init", "task_glm", "--template", "blank", "--force"],
            ):
                with self.subTest(field=field, command=command):
                    error = self._run_cli_system_exit(["analysis", "model", *command], workspace_root=root)
                    self.assertIn("link", error)

    def test_model_read_errors_are_actionable(self):
        root, path = self._model_fixture()
        config = path.parents[2] / "analysis.yaml"
        for target in (path, config):
            initial = target.read_bytes()
            for data in (b"\xff", b"bad mapping", b"[]"):
                with self.subTest(target=target, data=data):
                    target.write_bytes(data)
                    error = self._run_cli_system_exit(["analysis", "model", "validate", "--all"], workspace_root=root)
                    self.assertIn(target.name, error)
            target.write_bytes(initial)
        path.with_name("directory.yaml").mkdir()
        for name in ("missing", "directory"):
            for suffix in ([], ["--format", "yaml"]):
                with self.subTest(name=name, suffix=suffix):
                    error = self._run_cli_system_exit(["analysis", "model", "show", name, *suffix], workspace_root=root)
                    self.assertIn(name, error)

    def test_model_copy_preserves_raw_templates_and_validates_effective_fields(self):
        root, source = self._model_fixture()
        destination = source.with_name("copy.yaml")
        destination.write_text("previous")
        destination.chmod(0o640)
        os.environ.update(LABEL="unpublished", WEIGHT="-0.125")
        document = load_yaml(source)
        document["trace"] = {"label": "${LABEL}", "details": ["a: b", "1", 0.10000000000000002]}
        document["model"]["contrasts"] = [{"name": "a + ${LABEL}", "weights": ["${WEIGHT}", 0, 0]}]
        source.write_text(json.dumps(document))
        copy = ["analysis", "model", "copy", "task_glm", "copy", "--force"]
        for command in (copy, ["analysis", "model", "show", "copy"], ["analysis", "model", "validate", "--all"]):
            status, output = self._run_cli(command, workspace_root=root)
            self.assertEqual(status, 0, output)
            self.assertNotIn("unpublished", output)
        document["model"]["name"] = "copy"
        self.assertEqual(load_yaml(destination, resolve_env=False), document)
        self.assertEqual(destination.stat().st_mode & 0o777, 0o640)
        saved = destination.read_bytes()
        os.environ["WEIGHT"] = "unpublished"
        self.assertNotIn("unpublished", self._run_cli_system_exit(copy, workspace_root=root))
        self.assertEqual(destination.read_bytes(), saved)

    def test_model_copy_rejects_unrepresentable_metadata_or_malformed_templates(self):
        root, path = self._model_fixture()
        document = load_yaml(path)
        for trace in ({"a:b": "label"}, {"label": "line\nbreak"}, {"label": "${BAD"}, {"label": "${BAD VAR}"}):
            with self.subTest(trace=trace):
                path.write_text(json.dumps(document | {"trace": trace}))
                self._run_cli_system_exit(["analysis", "model", "copy", "task_glm", "new", "--force"], workspace_root=root)
                self.assertFalse(path.with_name("new.yaml").exists())

    def test_model_destinations_cannot_be_aliases_or_self_copy(self):
        root, path = self._model_fixture()
        with self.subTest(name="self"):
            self._run_cli_system_exit(["analysis", "model", "copy", "task_glm", "task_glm", "--force"], workspace_root=root)
        for kind in ("hardlink", "symlink", "dangling", "directory"):
            for mode in ("init", "copy"):
                with self.subTest(kind=kind, mode=mode):
                    name = kind + mode
                    destination = path.with_name(name + ".yaml")
                    unrelated = root / name
                    if kind != "dangling":
                        unrelated.write_text("notes")
                    if kind == "hardlink":
                        destination.hardlink_to(unrelated)
                    elif kind == "directory":
                        destination.mkdir()
                    else:
                        destination.symlink_to(unrelated)
                    args = ["init", name, "--template", "basic"] if mode == "init" else ["copy", "task_glm", name]
                    if kind != "dangling":
                        args.append("--force")
                    self._run_cli_system_exit(["analysis", "model", *args], workspace_root=root)
                    if kind == "dangling":
                        self.assertFalse(unrelated.exists())
                    else:
                        self.assertEqual(unrelated.read_text(), "notes")

    def test_model_commands_use_exact_names_on_the_local_filesystem(self):
        root, source = self._model_fixture()
        upper = source.with_name("TASK_GLM.yaml")
        original = source.read_bytes()
        init = ["analysis", "model", "init", "TASK_GLM", "--template", "basic", "--force"]
        if upper.exists():
            self._write_model(source.parents[3], "other")
            for command in (
                ["analysis", "model", "show", "TASK_GLM"],
                ["analysis", "model", "validate", "TASK_GLM"],
                ["analysis", "model", "copy", "TASK_GLM", "other"],
                ["analysis", "model", "copy", "other", "TASK_GLM", "--force"],
                init,
            ):
                with self.subTest(command=command):
                    error = self._run_cli_system_exit(command, workspace_root=root)
                    self.assertIn("exact", error)
                    self.assertEqual(source.read_bytes(), original)
        else:
            self.assertEqual(self._run_cli(init, workspace_root=root)[0], 0)
            self.assertEqual(load_yaml(upper)["model"]["name"], "TASK_GLM")
            self.assertEqual(source.read_bytes(), original)
        self.assertEqual(self._run_cli(["analysis", "model", "validate", "--all"], workspace_root=root)[0], 0)

    def test_analysis_commands_use_exact_project_names(self):
        root, source = self._model_fixture()
        other = source.parents[3].with_name("PROJECT-DEFAULT")
        if not other.exists():
            self._write_analysis_project(root, project_name=other.name)
            self.assertEqual(self._run_cli(
                ["analysis", "model", "init", "new", "--template", "basic", "--project", other.name],
                workspace_root=root,
            )[0], 0)
            self.assertFalse(source.with_name("new.yaml").exists())
            return
        config = source.parents[2] / "analysis.yaml"
        before = config.read_bytes()
        for command in (
            ["analysis", "model", "init", "new", "--template", "basic"],
            ["analysis", "model", "copy", "task_glm", "new"],
            ["analysis", "design", "configure", "first-level", "--tr", "1.5"],
        ):
            with self.subTest(command=command):
                error = self._run_cli_system_exit([*command, "--project", other.name], workspace_root=root)
                self.assertIn("exact", error)
                self.assertFalse(source.with_name("new.yaml").exists())
                self.assertEqual(config.read_bytes(), before)

    def test_model_link_cleanup_retries_and_protects_replacements(self):
        unlink = os.unlink
        for operation in (["init", "new", "--template", "basic"], ["copy", "task_glm", "new"]):
            for failure in ("once", "temporary", "both", "scratch replaced", "model replaced", "edited"):
                root, source = self._model_fixture()
                target = source.with_name("new.yaml")
                attempts = []

                def fail(path):
                    path = Path(path)
                    attempts.append(path)
                    if failure == "once" and len(attempts) > 1:
                        return unlink(path)
                    if failure == "temporary" and path == target:
                        return unlink(path)
                    if len(attempts) == 1:
                        if failure.endswith("replaced"):
                            replacement = root / "notes"
                            replacement.write_text("notes")
                            replacement.replace(path if failure == "scratch replaced" else target)
                        elif failure == "edited":
                            target.write_text("notes")
                    if len(attempts) > 1 and failure in ("scratch replaced", "model replaced", "edited"):
                        return unlink(path)
                    raise OSError("simulated cleanup failure")

                args = ["analysis", "model", *operation]
                with self.subTest(operation=operation, failure=failure), mock.patch("os.unlink", side_effect=fail):
                    if failure == "once":
                        self.assertEqual(self._run_cli(args, workspace_root=root)[0], 0)
                        self.assertEqual(target.stat().st_nlink, 1)
                        self.assertFalse(attempts[0].exists())
                        continue
                    error = self._run_cli_system_exit(args, workspace_root=root)
                    self.assertIn("inspect", error.lower())
                    self.assertIn(attempts[0].name, error)
                    if failure == "temporary":
                        self.assertFalse(target.exists())
                    elif failure == "both":
                        self.assertTrue(target.exists())
                    else:
                        changed = attempts[0] if failure == "scratch replaced" else target
                        self.assertEqual(changed.read_text(), "notes")

    def test_model_init_checks_destination_after_staging(self):
        root, path = self._model_fixture()
        original = path.read_bytes()
        name = ["analysis", "model", "init", "task_glm", "--template", "blank", "--force"]
        with self.subTest(change="padded name"):
            self._run_cli_system_exit([*name[:3], " task_glm ", *name[4:]], workspace_root=root)
            self.assertEqual(path.read_bytes(), original)
        for change in ("destination", "temporary", "replace"):
            with self.subTest(change=change):
                path.write_bytes(original)

                def change_file(_):
                    target = path if change == "destination" else next(path.parent.glob("*.tmp"))
                    target.write_text("updated elsewhere")

                failure = mock.patch("os.replace", side_effect=OSError("failed replacement"))
                mutation = mock.patch("os.fsync", side_effect=change_file)
                with failure if change == "replace" else mutation:
                    self._run_cli_system_exit(name, workspace_root=root)
                self.assertEqual(path.read_bytes(), b"updated elsewhere" if change == "destination" else original)
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_model_init_cannot_replace_late_arrival_or_invalid_utf8(self):
        root, source = self._model_fixture()
        path = source.with_name("new.yaml")
        command = ["analysis", "model", "init", "new", "--template", "basic", "--force"]
        link = os.link

        def arrive(scratch, destination):
            path.write_text("arrived")
            return link(scratch, destination)

        with mock.patch("os.link", side_effect=arrive):
            self._run_cli_system_exit(command, workspace_root=root)
        self.assertEqual(path.read_text(), "arrived")
        path.write_bytes(b"\xff")
        self._run_cli_system_exit(command, workspace_root=root)
        self.assertEqual(path.read_bytes(), b"\xff")

    def test_model_diagnostics_do_not_expand_config_secrets(self):
        root, path = self._model_fixture()
        config = path.parents[2] / "analysis.yaml"
        document = load_yaml(config)
        document["analysis"]["defaults"]["tool"] = "${SELECTED_TOOL}"
        write_yaml(config, document)
        os.environ["SELECTED_TOOL"] = "unpublished"
        error = self._run_cli_system_exit(["analysis", "model", "validate", "--all"], workspace_root=root)
        self.assertNotIn("unpublished", error)

    def test_model_publication_rechecks_files_after_adapter_edits(self):
        from research_platform.neuro.fsl.feat.adapter import FeatAnalysisAdapter

        method = FeatAnalysisAdapter.rename_model_document
        for change in ("arrived", "changed", "source", "symlink", "hardlink", "parent", "project case"):
            root, source = self._model_fixture()
            destination = source.with_name("copy.yaml")
            notes = root / "notes"
            notes.write_text("notes")
            if change in ("source", "changed"):
                destination.write_text("previous")

            def rename(adapter, **kwargs):
                if change == "source":
                    source.write_text("new source")
                elif change == "symlink":
                    destination.symlink_to(notes)
                elif change == "hardlink":
                    destination.hardlink_to(notes)
                elif change == "parent":
                    destination.parent.rename(root / "other")
                    destination.parent.symlink_to(root / "other")
                elif change == "project case":
                    source.parents[3].rename(root / "project/PROJECT-DEFAULT")
                else:
                    destination.write_text("new contents")
                return method(adapter, **kwargs)

            with self.subTest(change=change), mock.patch.object(FeatAnalysisAdapter, "rename_model_document", rename):
                self._run_cli_system_exit(
                    ["analysis", "model", "copy", "task_glm", "copy", "--force"], workspace_root=root,
                )
                self.assertEqual(notes.read_text(), "notes")
                if change in ("arrived", "changed", "source"):
                    self.assertEqual(destination.read_text(), "previous" if change == "source" else "new contents")
                if change == "parent":
                    self.assertFalse((root / "other/copy.yaml").exists())
                if change == "project case":
                    self.assertFalse((root / "project/PROJECT-DEFAULT/config/analysis/models/copy.yaml").exists())

    def _write_workspace(self, workspace_root: Path) -> None:
        write_yaml(
            workspace_root / "WORKSPACE.yaml",
            {
                "paths": {
                    "artifacts_root": "./artifacts",
                    "datasets_root": "./datasets",
                    "ops_root": "./ops",
                },
                "repos": {
                    "project_root": "./project",
                    "pipelines_root": "./pipelines",
                },
                "projects": {"default": "project-default"},
            },
        )

    def _write_analysis_project(self, workspace_root: Path, *, project_name: str = "project-default") -> Path:
        project_root = workspace_root / "project" / project_name
        write_yaml(
            project_root / "project.yaml",
            {
                "name": project_name,
                "version": "0.1.0",
            },
        )
        write_yaml(
            project_root / "config" / "dataset.yaml",
            {
                "dataset": {
                    "primary": project_name,
                    "bids_root": str((workspace_root / "datasets" / project_name).resolve()),
                    "input_derivative": "fmriprep",
                    "input_derivative_root": str((workspace_root / "datasets" / project_name / "derivatives" / "fmriprep").resolve()),
                }
            },
        )
        write_yaml(project_root / "config" / "compute.yaml", {"compute": {"default_profile": "local", "local": {"jobs": 1}}})
        write_yaml(
            project_root / "config" / "analysis.yaml",
            {
                "analysis": {
                    "slice": "bids",
                    "pipeline": "analysis-bids",
                    "local_profile": "local",
                    "slurm_profile": "slurm",
                    "defaults": {
                        "tool": "feat",
                        "stage": "first_level",
                        "model_ref": "task_glm",
                    },
                    "tools": {
                        "feat": {
                            "adapter": "research_platform.neuro.fsl.feat.adapter:FeatAnalysisAdapter",
                            "runtime_profile": "fsl",
                        }
                    },
                    "inputs": {},
                    "stages": {
                        "first_level": {
                            "tool": "feat",
                            "default_batch": "feat_first_level",
                        }
                    },
                }
            },
        )
        return project_root

    def _write_model(self, project_root: Path, name: str = "task_glm") -> None:
        write_yaml(
            project_root / "config" / "analysis" / "models" / f"{name}.yaml",
            {
                "model": {
                    "name": name,
                    "ev_order": ["condition_a", "condition_b", "button_press"],
                    "derivative_on": ["condition_a", "condition_b"],
                    "nonconvolved": ["button_press"],
                    "contrasts": [{"name": "condition_a_gt_baseline", "weights": [1, 0, 0]}],
                }
            },
        )

    def _run_cli(
        self,
        args: list[str],
        *,
        workspace_root: Path,
        extra_env: dict[str, str | None] | None = None,
        input_values: list[str] | None = None,
    ) -> tuple[int, str]:
        env = {"RESEARCH_PLATFORM_ROOT": str(workspace_root)}
        unset_keys: list[str] = []
        if extra_env:
            for key, value in extra_env.items():
                if value is None:
                    env.pop(key, None)
                    unset_keys.append(key)
                else:
                    env[key] = value
        buffer = io.StringIO()
        input_iter = iter(input_values or [])
        with mock.patch.dict(os.environ, env, clear=False):
            for key in unset_keys:
                os.environ.pop(key, None)
            with redirect_stdout(buffer):
                with mock.patch("builtins.input", side_effect=lambda prompt="": next(input_iter)):
                    exit_code = main(args)
        return exit_code, buffer.getvalue()

    def _run_cli_system_exit(
        self,
        args: list[str],
        *,
        workspace_root: Path,
        input_values: list[str] | None = None,
    ) -> str:
        buffer = io.StringIO()
        input_iter = iter(input_values or [])
        with mock.patch.dict(os.environ, {"RESEARCH_PLATFORM_ROOT": str(workspace_root)}, clear=False):
            with redirect_stdout(buffer):
                with mock.patch("builtins.input", side_effect=lambda prompt="": next(input_iter)):
                    with self.assertRaises(SystemExit) as exc_info:
                        main(args)
        return str(exc_info.exception)

    def test_invalid_init_or_copy_never_replaces_existing_model(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self._write_workspace(root)
        project = self._write_analysis_project(root)
        self._write_model(project)
        destination = project / "config/analysis/models/task_glm.yaml"
        original = destination.read_bytes()
        init = ["analysis", "model", "init", "task_glm", "--force"]
        for weight in ("1e-901", "1e+800", "NaN", "1_0", "１", "9007199254740993", "", "bad", "0"):
            with self.subTest(weight=weight):
                error = self._run_cli_system_exit(
                    [*init, "--ev-order", "a", "b", "--contrast", f"effect:{weight},0"], workspace_root=root,
                )
                self.assertIn("weight", error)
                self.assertEqual(destination.read_bytes(), original)

        for answers, field in (
            (["a a", "", "", "effect:1,0", ""], "ev_order"),
            (["a", "b", "", "effect:1", ""], "derivative_on"),
            (["a", "", "b", "effect:1", ""], "nonconvolved"),
            (["a", "", "", "effect:1", "effect:2", ""], "contrasts"),
            (["a b", "", "", "effect:1", ""], "weights"),
            (["a", "", "", "effect:bad", "effect:1", ""], "weight"),
        ):
            with self.subTest(answers=answers):
                error = self._run_cli_system_exit([*init, "--interactive"], workspace_root=root, input_values=answers)
                self.assertIn(field, error)
                self.assertEqual(destination.read_bytes(), original)

        source = destination.with_name("source.yaml")
        for name, weights, field in (("other", [1, 0, 0], "model.name"), ("source", [0, 0, 0], "weights")):
            with self.subTest(name=name):
                document = load_yaml(destination)
                document["model"]["name"] = name
                document["model"]["contrasts"][0]["weights"] = weights
                write_yaml(source, document)
                error = self._run_cli_system_exit(
                    ["analysis", "model", "copy", "source", "task_glm", "--force"], workspace_root=root,
                )
                self.assertIn(field, error)
                self.assertEqual(destination.read_bytes(), original)

    def test_explicit_model_options_cannot_disappear(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self._write_workspace(root)
        project = self._write_analysis_project(root)
        init = ["analysis", "model", "init", "task_glm", "--force", "--contrast", "diff:1,-1", "--ev-order", "a", "b"]
        for extra in (
            [""], ["--derivative-on", ""], ["--nonconvolved", " "], ["--contrast", ""], ["--contrast", "a\nb:1,0"],
        ):
            with self.subTest(extra=extra):
                error = self._run_cli_system_exit([*init, *extra], workspace_root=root)
                self.assertTrue("model." in error or "Contrast" in error, error)
                self.assertFalse((project / "config/analysis/models/task_glm.yaml").exists())

    def test_repeated_template_or_project_cannot_overwrite_model(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self._write_workspace(root)
        project = self._write_analysis_project(root)
        self._write_model(project)
        path = project / "config/analysis/models/task_glm.yaml"
        original = path.read_bytes()
        for flags in (
            ["--template", "basic", "--template", "blank"],
            ["--project", "other", "--project", "project-default", "--template", "blank"],
        ):
            with self.subTest(flags=flags):
                self._run_cli_system_exit(
                    ["analysis", "model", "init", "task_glm", "--force", *flags], workspace_root=root,
                )
                self.assertEqual(path.read_bytes(), original)

    def test_indented_first_level_model_validates(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self._write_workspace(root)
        project = self._write_analysis_project(root)
        path = project / "config/analysis/models/task_glm.yaml"
        path.parent.mkdir(parents=True)
        path.write_text(
            "model:\n"
            "  name: task_glm\n"
            "  ev_order:\n"
            "    - condition_a\n"
            "    - condition_b\n"
            "  contrasts:\n"
            "    -\n"
            "      name: a_minus_b\n"
            "      weights:\n"
            "        - 1\n"
            "        - -1\n"
        )
        code, output = self._run_cli(["analysis", "model", "validate", "task_glm"], workspace_root=root)
        self.assertEqual(code, 0, output)

    def test_model_init_accepts_repeated_contrasts_only(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self._write_workspace(root)
        project = self._write_analysis_project(root)
        path = project / "config/analysis/models/task_glm.yaml"
        init = ["analysis", "model", "init", "task_glm"]
        values = ["--ev-order", "a, b", "--contrast", "diff:1,-1", "--contrast", "neg:-5e-324,0"]
        for flag in ("--ev-order", "--derivative-on", "--nonconvolved"):
            with self.subTest(flag=flag):
                self._run_cli_system_exit([*init, "--force", flag, "a", flag, "b", *values], workspace_root=root)
                self.assertFalse(path.exists())
        self.assertEqual(self._run_cli([*init, *values], workspace_root=root)[0], 0)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        model = load_yaml(path)["model"]
        self.assertEqual(model["ev_order"], ["a", "b"])
        self.assertEqual([c["weights"] for c in model["contrasts"]], [[1, -1], [-5e-324, 0]])
        for template, status in (("blank", 1), ("basic", 0)):
            self.assertEqual(self._run_cli([*init, "--template", template, "--force"], workspace_root=root)[0], 0)
            self.assertEqual(self._run_cli(["analysis", "model", "validate", "task_glm"], workspace_root=root)[0], status)

    def test_init_writes_yaml_with_inferred_tool(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            self._write_workspace(workspace_root)
            project_root = self._write_analysis_project(workspace_root)

            exit_code, output = self._run_cli(
                [
                    "analysis",
                    "model",
                    "init",
                    "example_glm",
                    "--project",
                    "project-default",
                    "--ev-order",
                    "face_enc_hit",
                    "place_enc_hit",
                    "instr_all",
                    "--derivative-on",
                    "face_enc_hit",
                    "place_enc_hit",
                    "--nonconvolved",
                    "instr_all",
                    "--contrast",
                    "encoding_gt_baseline:1,1,0",
                ],
                workspace_root=workspace_root,
            )
            document = load_yaml(project_root / "config" / "analysis" / "models" / "example_glm.yaml")
            payload = json.loads(output)

        self.assertEqual(exit_code, 0)
        self.assertEqual(document["model"]["name"], "example_glm")
        self.assertEqual(document["model"]["ev_order"], ["face_enc_hit", "place_enc_hit", "instr_all"])
        self.assertEqual(document["model"]["nonconvolved"], ["instr_all"])
        self.assertEqual(payload["tool"], "feat")

    def test_missing_project_reports_overlay_path_and_init_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            self._write_workspace(workspace_root)

            message = self._run_cli_system_exit(
                [
                    "analysis",
                    "model",
                    "show",
                    "example_glm",
                    "--project",
                    "project-missing-neutral",
                ],
                workspace_root=workspace_root,
            )

        self.assertIn("Project overlay 'project-missing-neutral' was not found", message)
        self.assertIn("project/project-missing-neutral", message)
        self.assertIn("rp project init project-missing-neutral", message)
        self.assertNotIn("config/analysis.yaml", message)
        self.assertNotIn("Traceback", message)

    def test_init_interactive_writes_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            self._write_workspace(workspace_root)
            project_root = self._write_analysis_project(workspace_root)

            exit_code, _ = self._run_cli(
                [
                    "analysis",
                    "model",
                    "init",
                    "wizard_glm",
                    "--project",
                    "project-default",
                    "--interactive",
                ],
                workspace_root=workspace_root,
                input_values=[
                    "condition_a condition_b button_press",
                    "condition_a condition_b",
                    "button_press",
                    "condition_a_gt_baseline:1,0,0",
                    "",
                ],
            )
            document = load_yaml(project_root / "config" / "analysis" / "models" / "wizard_glm.yaml")

        self.assertEqual(exit_code, 0)
        self.assertEqual(document["model"]["name"], "wizard_glm")
        self.assertEqual(document["model"]["contrasts"][0]["name"], "condition_a_gt_baseline")

    def test_init_requires_complete_non_interactive_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            self._write_workspace(workspace_root)
            self._write_analysis_project(workspace_root)

            error = self._run_cli_system_exit(
                [
                    "analysis",
                    "model",
                    "init",
                    "broken_glm",
                    "--project",
                    "project-default",
                    "--ev-order",
                    "condition_a",
                    "condition_b",
                ],
                workspace_root=workspace_root,
            )

        self.assertIn("Incomplete FEAT model input", error)
        self.assertIn("--interactive", error)
        self.assertIn("--template", error)

    def test_copy_show_and_validate_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            self._write_workspace(workspace_root)
            project_root = self._write_analysis_project(workspace_root)
            self._write_model(project_root, "task_glm")
            write_yaml(
                project_root / "config" / "analysis" / "models" / "broken_glm.yaml",
                {
                    "model": {
                        "name": "wrong_name",
                        "ev_order": ["condition_a", "condition_b"],
                        "derivative_on": ["missing_ev"],
                        "nonconvolved": [],
                        "contrasts": [{"name": "bad", "weights": [1]}],
                    }
                },
            )

            copy_exit, copy_output = self._run_cli(
                [
                    "analysis",
                    "model",
                    "copy",
                    "task_glm",
                    "task_glm_copy",
                    "--project",
                    "project-default",
                ],
                workspace_root=workspace_root,
            )
            show_summary_exit, show_summary_output = self._run_cli(
                [
                    "analysis",
                    "model",
                    "show",
                    "task_glm_copy",
                    "--project",
                    "project-default",
                    "--format",
                    "summary",
                ],
                workspace_root=workspace_root,
            )
            show_yaml_exit, show_yaml_output = self._run_cli(
                [
                    "analysis",
                    "model",
                    "show",
                    "task_glm_copy",
                    "--project",
                    "project-default",
                    "--format",
                    "yaml",
                ],
                workspace_root=workspace_root,
            )
            validate_single_exit, validate_single_output = self._run_cli(
                [
                    "analysis",
                    "model",
                    "validate",
                    "task_glm_copy",
                    "--project",
                    "project-default",
                ],
                workspace_root=workspace_root,
            )
            validate_all_exit, validate_all_output = self._run_cli(
                [
                    "analysis",
                    "model",
                    "validate",
                    "--all",
                    "--project",
                    "project-default",
                ],
                workspace_root=workspace_root,
            )
            copied_document = load_yaml(project_root / "config" / "analysis" / "models" / "task_glm_copy.yaml")

        self.assertEqual(copy_exit, 0)
        self.assertEqual(json.loads(copy_output)["dest"], "task_glm_copy")
        self.assertEqual(copied_document["model"]["name"], "task_glm_copy")
        self.assertEqual(show_summary_exit, 0)
        self.assertIn("FEAT first-level model: task_glm_copy", show_summary_output)
        self.assertIn("EV order (3)", show_summary_output)
        self.assertEqual(show_yaml_exit, 0)
        self.assertIn("model:", show_yaml_output)
        self.assertIn("task_glm_copy", show_yaml_output)
        self.assertEqual(validate_single_exit, 0)
        self.assertTrue(json.loads(validate_single_output)["valid"])
        self.assertEqual(validate_all_exit, 1)
        validate_all_payload = json.loads(validate_all_output)
        self.assertFalse(validate_all_payload["valid"])
        broken = next(item for item in validate_all_payload["models"] if item["model"] == "broken_glm")
        self.assertFalse(broken["valid"])

    def test_show_can_use_explicit_tool(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            self._write_workspace(workspace_root)
            project_root = self._write_analysis_project(workspace_root)
            self._write_model(project_root, "task_glm")

            exit_code, output = self._run_cli(
                [
                    "analysis",
                    "model",
                    "show",
                    "task_glm",
                    "--project",
                    "project-default",
                    "--tool",
                    "feat",
                    "--format",
                    "summary",
                ],
                workspace_root=workspace_root,
            )

        self.assertEqual(exit_code, 0)
        self.assertIn("FEAT first-level model: task_glm", output)

    def test_clear_error_when_tool_lacks_authoring_capability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir)
            self._write_workspace(workspace_root)
            project_root = self._write_analysis_project(workspace_root)
            self._write_model(project_root, "task_glm")

            with mock.patch(
                "research_platform.core.cli.require_bids_analysis_model_authoring_adapter",
                side_effect=ValueError("Analysis tool 'feat' does not expose model authoring support."),
            ):
                error = self._run_cli_system_exit(
                    [
                        "analysis",
                        "model",
                        "show",
                        "task_glm",
                        "--project",
                        "project-default",
                    ],
                    workspace_root=workspace_root,
                )

        self.assertIn("does not expose model authoring support", error)


if __name__ == "__main__":
    unittest.main()
