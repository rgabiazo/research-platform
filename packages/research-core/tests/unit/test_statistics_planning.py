from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import test_cli as cli_fixtures

from research_platform.core import _run_planning, cli, statistics_planning
from research_platform.core.config import load_yaml, write_yaml
from research_platform.core.hpc_projects import build_project_hpc_context
from research_platform.core.paths import ScaffoldNameError
from research_platform.core.remote_run import ReviewedTable
from research_platform.core.run_lifecycle import RunLifecycleError, build_plan_identity
from research_platform.core.statistics_planning import StatisticsRequest, plan_configured_statistics


@pytest.fixture
def configured_workspace():
    harness = cli_fixtures.CoreCliTests()
    try:
        runs, table, spec, _ = harness._tabular_submit_fixture()
        workspace = runs.parents[1]
        environment = {
            "RESEARCH_PLATFORM_ROOT": str(workspace),
            "ARTIFACTS_ROOT": str(runs.parent),
            "RP_HPC_HOST": "example-hpc",
            **cli_fixtures.SLURM_ROOTS,
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            context = build_project_hpc_context("test-tabular")
            yield harness, context, runs, table, spec
    finally:
        harness.doCleanups()


@pytest.mark.parametrize("mode,dry_run", [("plan", False), ("local", False), ("local", True), ("slurm", False)])
def test_configured_plan_matches_cli_publication(configured_workspace, mode, dry_run):
    harness, context, runs, table, _ = configured_workspace
    workspace = runs.parents[1]
    options = {}
    flags = ["--dry-run"] if dry_run else []
    if mode == "slurm":
        write_yaml(workspace / "site.yaml", {"profiles": {"site": {"host": "cluster.example"}}})
        options = {"profile": "site", "role": "login", "config": "site.yaml"}
        flags.extend(["--profile", "site", "--role", "login", "--config", "site.yaml"])
    request = StatisticsRequest("summary", mode, "review", dry_run, **options)
    context_before = deepcopy(context)
    before = cli_fixtures._filesystem_snapshot(workspace)

    with (
        mock.patch.object(statistics_planning, "stable_regular_file_bytes", wraps=statistics_planning.stable_regular_file_bytes) as read,
        mock.patch.object(statistics_planning.remote_run.ReviewedTable, "read", side_effect=AssertionError),
        mock.patch.object(cli, "main", side_effect=AssertionError),
        mock.patch.object(cli, "_finalize_tabular_run", side_effect=AssertionError),
        mock.patch.object(Path, "mkdir", side_effect=AssertionError),
        mock.patch.object(Path, "write_bytes", side_effect=AssertionError),
        mock.patch.object(Path, "write_text", side_effect=AssertionError),
    ):
        plan = plan_configured_statistics(request, context=context)
        read.assert_called_once_with(table, label="Tabular input table")

    assert context == context_before
    assert cli_fixtures._filesystem_snapshot(workspace) == before
    assert plan.run_root == runs / "review"
    assert plan.input_table_path == table
    assert plan.input_table_digest == hashlib.sha256(table.read_bytes()).hexdigest()
    assert plan.command == plan.manifest["execution"]["command"]
    assert plan.manifest["execution"]["dry_run"] is (dry_run or mode == "plan")

    with mock.patch.object(statistics_planning, "plan_configured_statistics", wraps=plan_configured_statistics) as operation:
        code, output = harness._run_cli_for_workspace(
            ["run", mode, "analysis", "tabular", "--analysis", "summary", "--run-id", "review", *flags],
            workspace_root=workspace, artifact_root=runs.parent, extra_env=cli_fixtures.SLURM_ROOTS,
        )
        operation.assert_called_once()
        assert operation.call_args.args[0] == request

    assert code == 0
    assert json.loads(output)["command"] == plan.command
    assert (plan.run_root / "execute.sh").read_bytes() == plan.execute_script
    slurm_file = plan.run_root / "submit.sbatch"
    if mode == "slurm":
        assert slurm_file.read_bytes() == plan.slurm_script
    else:
        assert plan.slurm_script is None
        assert not slurm_file.exists()
    actual = load_yaml(plan.run_root / "run-manifest.yaml", resolve_env=False)
    identity = build_plan_identity(plan.manifest, execute_script=plan.execute_script, slurm_script=plan.slurm_script)
    assert actual == {**plan.manifest, "created_at": actual["created_at"], "plan_identity": identity}


@pytest.mark.parametrize("submit", [False, True])
def test_table_replaced_before_open_binds_snapshot_or_refuses_submission(configured_workspace, submit):
    harness, context, runs, table, _ = configured_workspace
    workspace = runs.parents[1]
    original = table.read_bytes()
    content = original if submit else original.replace(b"\t1\t0\n", b"\t8\t0\n")
    if not submit:
        assert content != original
    replacement = table.with_suffix(".new")
    replacement.write_bytes(content)
    before_inode = table.stat().st_ino
    expected = cli_fixtures._filesystem_snapshot(workspace)
    expected[str(table.relative_to(workspace))] = expected.pop(str(replacement.relative_to(workspace)))
    real_open = os.open
    replaced = False

    def replace_then_open(path, *args, **kwargs):
        nonlocal replaced
        if path == table and not replaced:
            replacement.replace(table)
            replaced = True
        return real_open(path, *args, **kwargs)

    with (
        mock.patch.object(os, "open", side_effect=replace_then_open),
        mock.patch.object(cli, "acquire_execution_claim", side_effect=AssertionError) as claim,
        mock.patch.object(cli, "execute_stage_plan", side_effect=AssertionError) as stage,
        mock.patch.object(cli, "execute_submit_plan", side_effect=AssertionError) as dispatch,
    ):
        if submit:
            with pytest.raises(SystemExit, match="The input table changed during submission review"):
                harness._run_cli_for_workspace(
                    ["run", "submit", "analysis", "tabular", "--analysis", "summary", "--run-id", "review", "--execute"],
                    workspace_root=workspace, artifact_root=runs.parent, extra_env=cli_fixtures.SLURM_ROOTS,
                )
        else:
            plan = plan_configured_statistics(StatisticsRequest("summary", "plan", "review"), context=context)
            digest = hashlib.sha256(content).hexdigest()
            assert plan.input_table_digest == digest
            assert plan.manifest["source_digests"]["input_table_sha256"] == digest
            command, = plan.manifest["plan"]["commands"]
            assert command[command.index("--expected-table-sha256") + 1] == digest
        claim.assert_not_called()
        stage.assert_not_called()
        dispatch.assert_not_called()

    assert replaced
    assert table.stat().st_ino != before_inode
    assert cli_fixtures._filesystem_snapshot(workspace) == expected
    assert not runs.exists()


def test_configured_plan_checks_names_and_mode_before_loading_spec(configured_workspace):
    _, context, runs, _, _ = configured_workspace
    before = cli_fixtures._filesystem_snapshot(runs.parents[1])
    for name in ("", "../summary", None, "transaction-manifest", " summary", "summary "):
        with pytest.raises(ScaffoldNameError):
            plan_configured_statistics(StatisticsRequest(name, "plan"), context=context)
    for mode in ("submit", None, []):
        with pytest.raises(RunLifecycleError, match="Unsupported statistics planning mode"):
            plan_configured_statistics(StatisticsRequest("../summary", mode), context=context)
    assert cli_fixtures._filesystem_snapshot(runs.parents[1]) == before
    assert not runs.exists()


def test_configured_plan_rejects_invalid_explicit_options(configured_workspace):
    _, context, runs, _, _ = configured_workspace
    workspace = runs.parents[1]
    write_yaml(workspace / "site.yaml", {"profiles": {"site": {"host": "cluster.example"}}})
    before = cli_fixtures._filesystem_snapshot(workspace)
    for options, message in (
        ({"profile": " site"}, "--profile must be nonempty text"),
        ({"profile": ""}, "--profile must be nonempty text"),
        ({"profile": 1}, "--profile must be nonempty text"),
        ({"profile": "site", "config": "site.yaml "}, "--config must be nonempty text"),
        ({"config": ""}, "--config must be nonempty text"),
        ({"config": Path("site.yaml")}, "--config must be nonempty text"),
        ({"role": " login"}, "--role must be nonempty text"),
        ({"role": ""}, "--role must be nonempty text"),
        ({"role": 1}, "--role must be nonempty text"),
        ({"profile": "site", "config": "site.yaml", "role": "compute"}, "--role must be login or robot"),
        ({"mode": "plan", "profile": "site", "config": "site.yaml", "role": "login"}, "only in SLURM planning"),
        ({"mode": "local", "profile": "site"}, "only in SLURM planning"),
        ({"mode": "local", "config": "site.yaml"}, "only in SLURM planning"),
        ({"mode": "plan", "role": "login"}, "only in SLURM planning"),
        ({"dry_run": "false"}, "dry_run must be a boolean"),
        ({"dry_run": 1}, "dry_run must be a boolean"),
    ):
        request = StatisticsRequest("summary", **({"mode": "slurm"} | options))
        with pytest.raises(RunLifecycleError, match=message):
            plan_configured_statistics(request, context=context)
    assert cli_fixtures._filesystem_snapshot(workspace) == before
    assert not runs.exists()


def test_configured_plan_preserves_input_and_option_validation_order(configured_workspace):
    _, context, runs, table, spec = configured_workspace
    valid = load_yaml(spec, resolve_env=False)["analysis"]
    with pytest.raises(RunLifecycleError, match="Analysis spec was not found"):
        plan_configured_statistics(StatisticsRequest("missing", "slurm", "../bad", role="login"), context=context)

    for invalid, message in (
        ({"input_table": " ${TABLE_PATH}"}, "Set TABLE_PATH to a nonempty, unpadded path"),
        ({"input_table": "missing.tsv"}, "Cannot open analysis.input_table"),
        ({"input_table": "${MISSING_TABLE_PATH}"}, "Set MISSING_TABLE_PATH"),
        ({"columns": ["missing"]}, "Unknown column"),
    ):
        write_yaml(spec, {"analysis": {**valid, **invalid}})
        with pytest.raises(RunLifecycleError, match=message):
            plan_configured_statistics(StatisticsRequest("summary", "slurm", "../bad", role="login"), context=context)

    with mock.patch.dict(os.environ, {"TABLE_PATH": str(table), "FEATURE_COLUMN": "feature_a"}):
        write_yaml(spec, {"analysis": {**valid, "input_table": "${TABLE_PATH}", "columns": ["${FEATURE_COLUMN}"]}})
        with pytest.raises(RunLifecycleError, match="Use literal column names without environment placeholders"):
            plan_configured_statistics(StatisticsRequest("summary", "plan"), context=context)
        write_yaml(spec, {"analysis": {**valid, "input_table": "${TABLE_PATH}"}})
        with pytest.raises(RunLifecycleError, match="Run id"):
            plan_configured_statistics(StatisticsRequest("summary", "slurm", "../bad", role="login"), context=context)
        with pytest.raises(RunLifecycleError, match="--role and --config require --profile"):
            plan_configured_statistics(StatisticsRequest("summary", "slurm", "valid", role="login"), context=context)
        plan = plan_configured_statistics(StatisticsRequest("summary", "plan", "valid"), context=context)
        assert plan.input_table_path == table
        assert plan.manifest["analysis"]["config"]["input_table"] == table.relative_to(context["workspace_root"]).as_posix()
    assert not runs.exists()


def test_configured_plan_uses_default_run_id_before_manifest_timestamp(configured_workspace):
    _, context, runs, _, _ = configured_workspace
    first = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    second = datetime(2026, 1, 2, 3, 4, 6, tzinfo=timezone.utc)
    with mock.patch.object(_run_planning, "datetime", wraps=datetime) as clock:
        clock.now.side_effect = [first, second]
        plan = plan_configured_statistics(StatisticsRequest("summary", "plan"), context=context)
    assert plan.run_root == runs / "20260102T030405Z-plan-analysis-tabular"
    assert plan.manifest["created_at"] == second.isoformat()
    assert not runs.exists()


def _render_request(request, context, *, submission=False, reviewed=None):
    if submission:
        plan, _ = statistics_planning._plan_submission_statistics(request, context=context, reviewed=reviewed)
        return plan
    return plan_configured_statistics(request, context=context)


@pytest.mark.parametrize("submission", [False, True])
@pytest.mark.parametrize("changes,error", [
    ({"analysis": "sum\x00mary"}, ScaffoldNameError),
    ({"analysis": "sum\nmary"}, ScaffoldNameError),
    ({"analysis": "sum\x7fmary"}, ScaffoldNameError),
    ({"analysis": " summary"}, ScaffoldNameError),
    ({"analysis": None}, ScaffoldNameError),
    ({"mode": []}, RunLifecycleError),
    ({"mode": "submit"}, RunLifecycleError),
    ({"dry_run": 1}, RunLifecycleError),
    ({"profile": " site"}, RunLifecycleError),
    ({"profile": "si\x00te"}, RunLifecycleError),
    ({"role": 1}, RunLifecycleError),
    ({"role": "compute"}, RunLifecycleError),
    ({"config": Path("site.yaml")}, RunLifecycleError),
    ({"config": "si\x00te.yaml"}, RunLifecycleError),
])
def test_statistics_entrypoints_reject_invalid_request_options(configured_workspace, submission, changes, error):
    _, context, runs, _, _ = configured_workspace
    request = StatisticsRequest(**({"analysis": "summary", "mode": "slurm", "run_id": "review"} | changes))
    with (
        mock.patch.object(statistics_planning, "_load_tabular_analysis_spec", side_effect=AssertionError),
        mock.patch.object(ReviewedTable, "read", side_effect=AssertionError),
        pytest.raises(error),
    ):
        _render_request(request, context, submission=submission)
    assert not runs.exists()


@pytest.mark.parametrize("submission", [False, True])
def test_statistics_entrypoints_require_typed_request(configured_workspace, submission):
    _, context, runs, _, _ = configured_workspace
    untyped = vars(StatisticsRequest("summary", "slurm", "review"))
    with mock.patch.object(statistics_planning, "_load_tabular_analysis_spec", side_effect=AssertionError):
        for request in (None, untyped, SimpleNamespace(**untyped)):
            with pytest.raises(RunLifecycleError):
                _render_request(request, context, submission=submission)
    assert not runs.exists()


def test_submission_requires_slurm_mode_and_typed_review(configured_workspace):
    _, context, runs, _, _ = configured_workspace
    with mock.patch.object(statistics_planning, "_load_tabular_analysis_spec", side_effect=AssertionError):
        for mode in ("plan", "local"):
            with pytest.raises(RunLifecycleError):
                _render_request(StatisticsRequest("summary", mode), context, submission=True)
        with pytest.raises(RunLifecycleError):
            _render_request(StatisticsRequest("summary", "slurm"), context, submission=True, reviewed={})
    assert not runs.exists()


@pytest.mark.parametrize("route", ["plan", "slurm", "submit"])
@pytest.mark.parametrize("field,value", [
    (("workspace_root",), None),
    (("workspace_root",), Path("relative")),
    (("workspace_root",), str),
    (("project_root",), str),
    (("project_root",), Path("relative")),
    (("paths",), []),
    (("paths", "artifacts_root"), str),
    (("paths", "artifacts_root"), Path("relative")),
    (("project",), None),
    (("project", "name"), " "),
    (("project", "name"), 1),
    (("compute",), []),
    (("compute", "local"), "invalid"),
    (("compute", "slurm"), []),
    (("compute", "policy"), 42),
    (("compute", "local", "jobs"), []),
    (("compute", "local", "jobs"), float("inf")),
    (("compute", "slurm", "mem"), "invalid"),
    (("analysis",), None),
    (("preprocessing",), "invalid"),
    (("preprocessing", "publish_back"), 42),
])
def test_statistics_entrypoints_reject_malformed_context(configured_workspace, route, field, value):
    _, context, runs, _, _ = configured_workspace
    invalid = deepcopy(context)
    section = invalid
    for key in field[:-1]:
        section = section.setdefault(key, {})
    section[field[-1]] = str(section[field[-1]]) if value is str else value
    request = StatisticsRequest("summary", "slurm" if route == "submit" else route, "review")
    with pytest.raises(RunLifecycleError):
        _render_request(request, invalid, submission=route == "submit")
    assert not runs.exists()


@pytest.mark.parametrize("submission", [False, True])
def test_slurm_statistics_requires_valid_used_context_sections(configured_workspace, submission):
    _, context, runs, _, _ = configured_workspace
    request = StatisticsRequest("summary", "slurm", "review")
    for changes in (
        {"paths": context["paths"] | {"ops_root": Path("relative")}},
        {"paths": context["paths"] | {"ops_root": str(context["paths"]["ops_root"])}},
        {"hpc_target": "invalid"},
        {"compute": context["compute"] | {"slurm": {}}},
        {"compute": context["compute"] | {"slurm": context["compute"]["slurm"] | {"remote_workspace_root": []}}},
        {"compute": context["compute"] | {"slurm": context["compute"]["slurm"] | {"bootstrap": {"enabled": True, "hooks": "invalid"}}}},
    ):
        with pytest.raises(RunLifecycleError):
            _render_request(request, context | changes, submission=submission)
    assert not runs.exists()


@pytest.mark.parametrize("submission", [False, True])
def test_statistics_requires_context_mapping_and_required_keys(configured_workspace, submission):
    _, context, runs, _, _ = configured_workspace
    request = StatisticsRequest("summary", "slurm", "review")
    for invalid in (None, []):
        with pytest.raises(RunLifecycleError):
            _render_request(request, invalid, submission=submission)
    for field in ("workspace_root", "project_root", "project", "paths", "compute"):
        incomplete = dict(context)
        incomplete.pop(field)
        with pytest.raises(RunLifecycleError):
            _render_request(request, incomplete, submission=submission)
    for section, key in (("project", "name"), ("paths", "artifacts_root"), ("paths", "ops_root")):
        incomplete = deepcopy(context)
        incomplete[section].pop(key)
        with pytest.raises(RunLifecycleError):
            _render_request(request, incomplete, submission=submission)
    assert not runs.exists()


@pytest.mark.parametrize("mode", ["plan", "local", "slurm"])
def test_configured_plan_accepts_sparse_resolved_context(configured_workspace, mode):
    _, context, runs, _, _ = configured_workspace
    sparse = {key: context[key] for key in ("workspace_root", "project_root", "project", "paths")}
    if mode == "slurm":
        sparse["compute"] = {"slurm": {"remote_workspace_root": context["compute"]["slurm"]["remote_workspace_root"]}}
    else:
        sparse["paths"] = {"artifacts_root": context["paths"]["artifacts_root"]}
        sparse["compute"] = {"local": {"jobs": 1}}
    plan = plan_configured_statistics(StatisticsRequest("summary", mode, "review"), context=sparse)
    assert plan.run_root == runs / "review"
    assert plan.manifest["execution"]["mode"] == mode
    assert not runs.exists()


def test_submission_preserves_spec_then_run_id_then_connection_validation(configured_workspace):
    _, context, runs, table, spec = configured_workspace
    review = ReviewedTable.read(table)
    for reviewed in (None, review):
        request = StatisticsRequest("missing", "slurm", "../bad", role="login")
        with pytest.raises(RunLifecycleError, match="Analysis spec was not found"):
            _render_request(request, context, submission=True, reviewed=reviewed)
        request = StatisticsRequest("summary", "slurm", "../bad", role="login")
        with pytest.raises(RunLifecycleError, match="Run id"):
            _render_request(request, context, submission=True, reviewed=reviewed)
        request = StatisticsRequest("summary", "slurm", "review", role="login")
        with pytest.raises(RunLifecycleError, match="--role and --config require --profile"):
            _render_request(request, context, submission=True, reviewed=reviewed)
    valid = load_yaml(spec, resolve_env=False)["analysis"]
    write_yaml(spec, {"analysis": {**valid, "columns": ["unknown"]}})
    with pytest.raises(RunLifecycleError, match="Unknown column"):
        _render_request(StatisticsRequest("summary", "slurm", "../bad", role="login"), context, submission=True)
    assert not runs.exists()


@pytest.mark.parametrize("submission", [False, True])
def test_statistics_entrypoints_preserve_unexpected_errors(configured_workspace, submission):
    _, context, _, _, _ = configured_workspace
    with (
        mock.patch.object(statistics_planning, "_complete_run_manifest", side_effect=RuntimeError("unexpected failure")),
        pytest.raises(RuntimeError, match="unexpected failure"),
    ):
        _render_request(StatisticsRequest("summary", "slurm", "review"), context, submission=submission)


def _mutate_plan_views(plan):
    manifest = plan.manifest
    command = plan.command
    assert isinstance(manifest, dict)
    assert isinstance(command, list)
    manifest["project"]["name"] = "changed"
    manifest["analysis"]["config"]["columns"].append("changed")
    manifest["plan"]["commands"][0].append("changed")
    manifest["execution"]["command"].append("changed")
    command.append("changed")


@pytest.mark.parametrize("route", ["plan", "local", "slurm", "submit"])
def test_statistics_plan_returns_detached_views(configured_workspace, route):
    _, context, runs, table, _ = configured_workspace
    item = {"source": "example.json", "destination": "copy.json"}
    context["preprocessing"]["publish_back"] = {"items": [item]}
    request = StatisticsRequest("summary", "slurm" if route == "submit" else route, "review")
    plan = _render_request(request, context, submission=route == "submit")
    expected_manifest = deepcopy(plan.manifest)
    expected_command = list(plan.command)
    identity = build_plan_identity(expected_manifest, plan.execute_script, plan.slurm_script)
    scripts = plan.execute_script, plan.slurm_script
    assert plan.manifest is not plan.manifest
    assert plan.command is not plan.command
    _mutate_plan_views(plan)
    item["source"] = "changed"
    plan.manifest["publish_back"]["items"][0]["destination"] = "changed"
    assert plan.manifest == expected_manifest
    assert plan.command == expected_command == expected_manifest["execution"]["command"]
    assert build_plan_identity(plan.manifest, plan.execute_script, plan.slurm_script) == identity
    assert (plan.execute_script, plan.slurm_script) == scripts
    assert isinstance(plan.execute_script, bytes)
    assert plan.slurm_script is None or isinstance(plan.slurm_script, bytes)
    assert plan.input_table_path == table
    assert plan.input_table_digest == hashlib.sha256(table.read_bytes()).hexdigest()
    assert not runs.exists()


@pytest.mark.parametrize("mode,dry_run", [("plan", False), ("local", False), ("local", True), ("slurm", False)])
def test_statistics_cli_publishes_unmodified_plan(configured_workspace, mode, dry_run):
    harness, context, runs, _, _ = configured_workspace
    request = StatisticsRequest("summary", mode, "review", dry_run)
    expected = plan_configured_statistics(request, context=context)
    identity = build_plan_identity(expected.manifest, expected.execute_script, expected.slurm_script)

    def intermediate(*args, **kwargs):
        plan = plan_configured_statistics(*args, **kwargs)
        _mutate_plan_views(plan)
        return plan

    flags = ["--dry-run"] if dry_run else []
    with mock.patch.object(statistics_planning, "plan_configured_statistics", side_effect=intermediate):
        code, output = harness._run_cli_for_workspace(
            ["run", mode, "analysis", "tabular", "--analysis", "summary", "--run-id", "review", *flags],
            workspace_root=runs.parents[1], artifact_root=runs.parent, extra_env=cli_fixtures.SLURM_ROOTS,
        )
    assert code == 0
    actual = load_yaml(expected.run_root / "run-manifest.yaml", resolve_env=False)
    assert actual == {**expected.manifest, "created_at": actual["created_at"], "plan_identity": identity}
    assert json.loads(output)["command"] == expected.command


@pytest.mark.parametrize("reuse", [False, True])
def test_statistics_submission_cli_keeps_reviewed_identity(configured_workspace, reuse):
    harness, context, runs, table, _ = configured_workspace
    request = StatisticsRequest("summary", "slurm", "review")
    plan_operation = statistics_planning._plan_submission_statistics
    expected, _ = plan_operation(request, context=context, reviewed=None)
    identity = build_plan_identity(expected.manifest, expected.execute_script, expected.slurm_script)
    args = ["run", "submit", "analysis", "tabular", "--analysis", "summary", "--run-id", "review"]

    def run(*flags):
        return harness._run_cli_for_workspace(
            [*args, *flags], workspace_root=runs.parents[1], artifact_root=runs.parent, extra_env=cli_fixtures.SLURM_ROOTS,
        )

    def intermediate(*args, **kwargs):
        plan, reviewed = plan_operation(*args, **kwargs)
        _mutate_plan_views(plan)
        return plan, reviewed

    if reuse:
        assert run()[0] == 0
    with (
        mock.patch.object(statistics_planning, "_plan_submission_statistics", side_effect=intermediate) as rendered,
        mock.patch.object(ReviewedTable, "read", wraps=ReviewedTable.read) as hashed,
        mock.patch.object(cli, "execute_stage_plan", side_effect=cli_fixtures._successful_stage) as stage,
        mock.patch.object(cli, "execute_submit_plan", side_effect=cli_fixtures._successful_submit) as dispatch,
    ):
        assert run(*(["--execute"] if reuse else []))[0] == 0
        assert rendered.call_count > 1
        hashed.assert_called_once_with(table)
        assert stage.call_count == dispatch.call_count == int(reuse)
    actual = load_yaml(expected.run_root / "run-manifest.yaml", resolve_env=False)
    assert actual["plan_identity"] == identity
    assert actual["analysis"] == expected.manifest["analysis"]
    assert actual["execution"]["command"] == expected.command


@pytest.mark.parametrize("submission", [False, True])
def test_statistics_request_owns_table_and_profile_settings(configured_workspace, submission):
    _, _, runs, table, spec = configured_workspace
    workspace = runs.parents[1]
    analysis = load_yaml(spec)["analysis"]
    write_yaml(spec, {"analysis": {**analysis, "input_table": "${TABLE_PATH}"}})
    write_yaml(workspace / "site.yaml", {"profiles": {"example": {"host": "${SITE_HOST}"}}})
    settings = {
        **cli_fixtures.SLURM_ROOTS, "TABLE_PATH": str(table), "SITE_HOST": "a.example",
        "RP_HPC_PROFILE": "example", "RP_SSH_CONFIG": "site.yaml", "UNUSED": "request-only-marker",
    }
    context = build_project_hpc_context("test-tabular", root=workspace, environment=settings)
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(context)
    with pytest.raises(RunLifecycleError, match="Invalid project environment"):
        plan_configured_statistics(StatisticsRequest("summary", "plan"), context={**context, "_project_environment": None})
    request = StatisticsRequest("summary", "slurm", "review")
    expected = _render_request(request, context, submission=submission)
    settings["SITE_HOST"] = "b.example"
    second = build_project_hpc_context("test-tabular", root=workspace, environment=settings)
    changed = _render_request(request, second, submission=submission)
    assert expected.manifest["hpc"]["commands_sha256"] != changed.manifest["hpc"]["commands_sha256"]
    with mock.patch.dict(os.environ, {"TABLE_PATH": "missing", "RP_SSH_CONFIG": "missing", "SITE_HOST": "b.example"}):
        for copied in (dict(context), {**context}, deepcopy(context)):
            repeated = _render_request(request, copied, submission=submission)
            assert repeated.input_table_path == table
            assert repeated.manifest["hpc"] == expected.manifest["hpc"]
            assert "request-only-marker" not in repr(copied) + repr(repeated.manifest)
        empty = build_project_hpc_context("test-tabular", root=workspace, environment={})
        with pytest.raises(RunLifecycleError, match="Set TABLE_PATH"):
            plan_configured_statistics(StatisticsRequest("summary", "plan"), context=deepcopy(empty))


def test_held_context_excludes_later_target_settings(configured_workspace, monkeypatch):
    from research_platform.core import config

    _, context, runs, table, spec = configured_workspace
    workspace = runs.parents[1]
    monkeypatch.setattr(config, "_HPC_TARGET_ENV_DEFAULT_VALUES", {})
    analysis = load_yaml(spec)["analysis"]
    write_yaml(spec, {"analysis": {**analysis, "input_table": "${TABLE_PATH:-" + str(table) + "}"}})
    request = StatisticsRequest("summary", "slurm", "review")
    before = plan_configured_statistics(request, context=context)
    write_yaml(workspace / "targets.yaml", {"default": "other", "targets": {"other": {"env": {
        "TABLE_PATH": "other.tsv", "RP_HPC_PROFILE": "other",
    }}}})
    config.apply_hpc_target_defaults(root=workspace, config_path="targets.yaml")
    after = plan_configured_statistics(request, context=dict(context))
    assert after.input_table_digest == before.input_table_digest
    assert after.manifest["hpc"] == before.manifest["hpc"]
    os.environ["TABLE_PATH"] = ""
    with pytest.raises(RunLifecycleError, match="Set TABLE_PATH"):
        plan_configured_statistics(request, context=context)
