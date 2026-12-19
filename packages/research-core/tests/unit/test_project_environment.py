"""Project selection, substitution and target precedence within one process."""

from contextvars import copy_context
from copy import deepcopy
import json
import os
from pathlib import Path
from unittest import mock

import pytest

import test_cli as cli_fixtures

from research_platform.core import config, hpc_projects
from research_platform.core.config_values import scalar_environment
from research_platform.core.hpc_projects import build_project_hpc_context, build_workspace_hpc_context


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_LOCAL_HPC_ENV_DEFAULT_VALUES", {})
    monkeypatch.setattr(config, "_HPC_TARGET_ENV_DEFAULT_VALUES", {})
    with mock.patch.dict(os.environ, {}, clear=True):
        (tmp_path / "WORKSPACE.yaml").write_text('{"projects":{"default":"${SELECTED:-b}"}}')
        targets = {
            "default": "site",
            "targets": {"site": {
                "env": {"SELECTED": "a", "LABEL": "site", "RP_REMOTE_WORKSPACE_ROOT": "/remote"},
                "projects": {p: {"env": {"LABEL": p}} for p in ("a", "b")},
            }},
        }
        (tmp_path / "targets.json").write_text(json.dumps(targets))
        for project in ("a", "b"):
            root = tmp_path / "project" / project
            (root / "config").mkdir(parents=True)
            (root / "project.yaml").write_text('name: "${LABEL:-unset}"\n')
            (root / "config/dataset.yaml").write_text('{"dataset":{"label":"${LABEL:-unset}"}}')
            (root / "config/compute.yaml").write_text('{"compute":{}}')
        yield tmp_path


def test_loaders_use_root_and_detached_request_values(workspace):
    options = {"RESEARCH_HPC_TARGETS_CONFIG": "targets.json", "RESEARCH_PLATFORM_ROOT": "/unused"}
    os.environ["LABEL"] = "ambient"
    before = dict(os.environ)
    with mock.patch.object(os, "putenv", side_effect=AssertionError), mock.patch.object(os, "unsetenv", side_effect=AssertionError):
        assert config.load_project_record(root=workspace, environment=options)["project"]["name"] == "a"
        assert config.load_project_bundle("b", workspace, environment=options)["dataset"]["dataset"]["label"] == "b"
        assert build_workspace_hpc_context(root=workspace, environment=options)["project_name"] == "a"
        with pytest.raises(config.ProjectOverlayNotFoundError):
            build_project_hpc_context("absent", root=workspace, environment=options)
        assert build_project_hpc_context("b", root=workspace, environment={})["project"]["name"] == "unset"
        for value in ("", "site", "a"):
            record = config.load_project_record("b", workspace, environment={**options, "LABEL": value})
            assert record["project"]["name"] == value
    assert set(options) == {"RESEARCH_HPC_TARGETS_CONFIG", "RESEARCH_PLATFORM_ROOT"}
    assert dict(os.environ) == before


def test_nested_load_restores_outer_scalar_expansion(workspace, monkeypatch):
    original = config.load_yaml
    calls = []

    def nested(path, **kwargs):
        if Path(path).name == "project.yaml" and not calls:
            calls.append(copy_context())
            assert config.load_project_record("b", workspace, environment={})["project"]["name"] == "unset"
        return original(path, **kwargs)

    monkeypatch.setattr(config, "load_yaml", nested)
    assert config.load_project_record("a", workspace, environment={"LABEL": "outer"})["project"]["name"] == "outer"
    assert calls[0].run(config.resolve_env_value, "${LABEL:-unset}") == "unset"


def test_initialized_target_preserves_shadowed_local_default(workspace):
    local = workspace / "secrets"
    local.mkdir()
    env_file = local / ".env"
    env_file.write_text("RP_REMOTE_WORKSPACE_ROOT=/local\n")
    config.load_local_hpc_env_defaults(workspace)
    config.apply_hpc_target_defaults(root=workspace, project_name="a", config_path="targets.json")
    config.load_local_hpc_env_defaults(workspace)
    assert os.environ["RP_REMOTE_WORKSPACE_ROOT"] == "/remote"
    assert build_workspace_hpc_context("b", root=workspace)["remote_workspace_root"] == "/local"
    os.environ["RP_REMOTE_WORKSPACE_ROOT"] = "/caller"
    assert build_workspace_hpc_context("b", root=workspace)["remote_workspace_root"] == "/caller"


def test_standalone_bundle_retains_validation_settings_and_root(tmp_path, monkeypatch):
    fixture = cli_fixtures.CoreCliTests()._write_bids_validation_fixture(tmp_path, derivative_name="synthetic")
    project = fixture["project_root"]
    config.write_yaml(tmp_path / "WORKSPACE.yaml", fixture["workspace"])
    config.write_yaml(project / "project.yaml", fixture["project"])
    fixture["dataset"]["dataset"]["remote_bids_root"] = "${REMOTE_EXPRESSION}"
    for name in ("dataset", "compute", "preprocessing"):
        config.write_yaml(project / "config" / f"{name}.yaml", fixture[name])
    defaults = tmp_path / "pipelines/preprocess-bids/config/defaults.yaml"
    config.write_yaml(defaults, {"marker": "${SITE_MARKER:-fallback}"})
    target = {"env": {"SITE_MARKER": "selected"}}
    config.write_yaml(tmp_path / "targets.yaml", {"default": "site", "targets": {"site": {"projects": {"test-bids": target}}}})
    selector = {"RESEARCH_HPC_TARGETS_CONFIG": "targets.yaml"}
    with mock.patch.dict(os.environ, selector, clear=True):
        implicit = config.load_project_bundle("test-bids", tmp_path)
        empty = config.load_project_bundle("test-bids", tmp_path, environment={})
        explicit = config.load_project_bundle("test-bids", tmp_path, environment={
            **selector, "SITE_MARKER": "override", "UNUSED": "request-only-marker",
            "REMOTE_EXPRESSION": "${REMOTE_ROOT}", "REMOTE_ROOT": "/request/dataset",
        })
        monkeypatch.setenv("SITE_MARKER", "ambient")
        monkeypatch.setenv("RESEARCH_PLATFORM_ROOT", str(tmp_path / "missing"))
        monkeypatch.setenv("REMOTE_ROOT", "/other")
        adapter = mock.Mock()
        adapter.requires_input_derivative.return_value = True
        monkeypatch.setattr(config, "load_bids_tool_adapter", lambda *_: adapter)
        adapter.validate_project.side_effect = ValueError("synthetic rejection")
        with pytest.raises(ValueError, match="synthetic rejection"):
            config.validate_project_bundle(explicit)
        assert config.resolve_env_value("${SITE_MARKER}") == "ambient"

        adapter.validate_project.side_effect = None
        adapter.validate_project.return_value = []
        for bundle, marker in ((implicit, "selected"), (deepcopy(explicit), "override"), (dict(empty), "fallback")):
            assert config.validate_project_bundle(bundle) == []
            assert adapter.validate_project.call_args.kwargs["pipeline_defaults"]["marker"] == marker
            summary = config.summarize_bundle(bundle)
            assert summary["workspace_root"] == str(tmp_path)
            assert "request-only-marker" not in json.dumps(summary)
            assert config.resolve_bids_dataset_root(bundle) == tmp_path / "datasets/ds-bids-fixture"
        assert config.resolve_bids_remote_dataset_root(explicit) == "/request/dataset"
        assert config.resolve_bids_remote_input_derivative_root(explicit) == "/request/dataset/derivatives/synthetic"


@pytest.mark.parametrize("mode,expected", [
    ("explicit", ("request", "/request")),
    ("empty", ("fallback", "/fallback")),
    ("implicit", ("b", "/later")),
    ("unbound", ("fallback", "/outer")),
])
def test_held_adapter_roots_expand_hook_and_destination(workspace, monkeypatch, mode, expected):
    monkeypatch.setenv("RESEARCH_HPC_TARGETS_CONFIG", "targets.json")
    monkeypatch.setenv("DEST", "/initial")
    values = {"LABEL": "request", "DEST": "/request", "UNUSED": "unrelated-marker"}
    environment = {"explicit": values, "empty": {}, "implicit": None, "unbound": {}}[mode]
    context = build_project_hpc_context("b", root=workspace, environment=environment)
    held = dict(context)
    if mode == "unbound":
        del held["_project_environment"]
    adapter = mock.Mock()
    held["tool_adapter"] = adapter

    def entries(*, workspace_root, context):
        assert context is held
        return [{"sync_scope": "data", "label": config.resolve_env_value("${LABEL:-fallback}"),
                 "source": "inputs", "destination": "${DEST:-/fallback}"}]

    adapter.sync_entries.side_effect = entries
    values["DEST"] = "/changed"
    monkeypatch.setenv("LABEL", "ambient")
    monkeypatch.setenv("DEST", "/later")
    with scalar_environment({"DEST": "/outer"}):
        root, = hpc_projects.adapter_data_root_declarations(context=held)
        assert (root["label"], root["remote_root"]) == expected
        assert config.resolve_env_value("${DEST}") == "/outer"
    assert "unrelated-marker" not in repr((root, held["validation_errors"]))


def test_adapter_failure_restores_outer_scope(workspace, monkeypatch):
    held = build_project_hpc_context("a", root=workspace, environment={"DEST": "/request"})
    adapter = mock.Mock()
    held["tool_adapter"] = adapter
    seen = []

    def fail(*args, **kwargs):
        seen.append(config.resolve_env_value("${DEST}"))
        raise ValueError("synthetic rejection")

    with scalar_environment({"DEST": "/outer"}):
        adapter.sync_entries.side_effect = fail
        assert hpc_projects.adapter_data_root_declarations(context=held) == []
        assert config.resolve_env_value("${DEST}") == "/outer"
        adapter.sync_entries.side_effect = None
        adapter.sync_entries.return_value = [{"sync_scope": "data", "source": "inputs"}]
        monkeypatch.setattr(hpc_projects, "build_data_root_spec", fail)
        with pytest.raises(ValueError, match="synthetic rejection"):
            hpc_projects.adapter_data_root_declarations(context=held)
        assert config.resolve_env_value("${DEST}") == "/outer"
    assert seen == ["/request", "/request"]


def test_invalid_adapter_binding_is_reported_before_hook(workspace):
    adapter = mock.Mock()
    context = {"workspace_root": workspace, "tool_adapter": adapter,
               "_project_environment": "unrelated-marker"}
    with pytest.raises(config.ConfigurationParseError, match="Invalid project environment") as exc:
        hpc_projects.adapter_data_root_declarations(context=context)
    assert "unrelated-marker" not in str(exc.value)
    adapter.sync_entries.assert_not_called()


def test_workspace_owns_local_defaults_at_load_and_late_expansion(workspace):
    other = workspace / "other"
    for root, key, value in (
        (workspace, "RP_REMOTE_WORKSPACE_ROOT", "/workspace-a"),
        (other, "RP_REMOTE_ARTIFACTS_ROOT", "/outputs-b"),
    ):
        config_dir = root / "project/b/config"
        config_dir.mkdir(parents=True, exist_ok=True)
        (root / "WORKSPACE.yaml").write_text('{"projects":{"default":"b"}}')
        (config_dir.parent / "project.yaml").write_text('name: "${RP_REMOTE_WORKSPACE_ROOT:-unset}"\n')
        (config_dir / "compute.yaml").write_text('{"compute":{}}')
        (config_dir / "dataset.yaml").write_text('{"dataset":{"remote_bids_root":"${LATE_ROOT}"}}')
        (root / "secrets").mkdir()
        (root / "secrets/.env").write_text(f"{key}={value}\n")
    os.environ["LATE_ROOT"] = "${RP_REMOTE_WORKSPACE_ROOT:-/missing}"
    a = config.load_project_bundle(root=workspace)
    b = config.load_project_bundle(root=other)
    config.load_local_hpc_env_defaults(workspace)
    config.load_local_hpc_env_defaults(other)

    def roots():
        return tuple(config.resolve_bids_remote_dataset_root(bundle) for bundle in (a, b))

    assert roots() == ("/workspace-a", "/missing")
    assert config.load_project_record(root=workspace)["project"]["name"] == "/workspace-a"
    assert config.load_project_record(root=other)["project"]["name"] == "unset"
    assert build_project_hpc_context("b", root=other)["remote_artifacts_root"] == "/outputs-b"
    assert build_project_hpc_context("b", root=workspace)["remote_artifacts_root"] is None

    config.apply_hpc_target_defaults(root=workspace, config_path="targets.json")
    assert roots() == ("/workspace-a", "/missing")
    for value, expected in (("/caller", "/caller"), ("", None)):
        os.environ["RP_REMOTE_WORKSPACE_ROOT"] = value
        assert roots() == (expected, expected)
    del os.environ["RP_REMOTE_WORKSPACE_ROOT"]
    config.apply_hpc_target_defaults(root=other, config_path=workspace / "targets.json")
    assert roots() == ("/missing", "/missing")
    assert config.load_project_record(root=workspace)["project"]["name"] == "unset"


@pytest.mark.parametrize("explicit", [True, False])
def test_target_cannot_redirect_workspace_or_disclose_unused_overrides(workspace, monkeypatch, explicit):
    other = workspace / "other"
    other.mkdir()
    (other / "WORKSPACE.yaml").write_text('{"projects":{"default":"absent"}}')
    path = workspace / "targets.json"
    targets = json.loads(path.read_text())
    target_env = targets["targets"]["site"]["env"]
    del target_env["RP_REMOTE_WORKSPACE_ROOT"]
    target_env.update(RESEARCH_PLATFORM_ROOT=str(other), UNUSED_OPTION="default")
    path.write_text(json.dumps(targets))
    options = {"RESEARCH_HPC_TARGETS_CONFIG": "targets.json", "UNUSED_OPTION": "unused-override-marker"}
    monkeypatch.chdir(workspace)
    if explicit:
        kwargs = {"environment": options}
    else:
        os.environ.update(options)
        kwargs = {}
    record = config.load_project_record(**kwargs)
    bundle = config.load_project_bundle(**kwargs)
    context = build_project_hpc_context("a", **kwargs)
    site = build_workspace_hpc_context(**kwargs)
    assert record["workspace_root"] == site["workspace_root"] == context["workspace_root"] == workspace
    assert bundle["project_root"] == context["project_root"] == workspace / "project/a"
    for result in (record, bundle, context, site):
        assert result["hpc_target"]["skipped_env"] == {}
        assert "unused-override-marker" not in repr(result)
