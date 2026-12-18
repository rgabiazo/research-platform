from __future__ import annotations

import ast
from decimal import Decimal, localcontext
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import pytest

import research_platform.analysis.tabular_associations as tabular_associations
from research_platform.analysis.tabular_associations import (
    CorrelationAssociationResultRow,
    TabularSourceInventorySpec,
    plan_tabular_association_correlations,
    plan_tabular_association_qc,
    run_tabular_association_correlations,
    run_tabular_association_qc,
)


def _source_alpha(
    *,
    backend: str = "records",
    path: str | None = None,
    source_format: str | None = None,
    numeric_policy: str = "declare",
) -> dict[str, object]:
    source: dict[str, object] = {
        "source_id": "source-alpha",
        "backend": backend,
        "schema": {
            "subject_id_column": "participant-id",
            "session_column": "session-label",
            "timepoint_column": "timepoint-label",
            "columns": [
                {"column_name": "participant-id", "value_type": "categorical", "role": "subject_identifier"},
                {"column_name": "session-label", "value_type": "categorical", "role": "session_identifier"},
                {"column_name": "timepoint-label", "value_type": "categorical", "role": "timepoint_identifier"},
                {"column_name": "outcome-alpha", "value_type": "numeric", "role": "outcome"},
                {"column_name": "outcome-beta", "value_type": "numeric", "role": "outcome"},
                {"column_name": "predictor-alpha", "value_type": "numeric", "role": "predictor"},
                {"column_name": "predictor-beta", "value_type": "numeric", "role": "predictor"},
                {"column_name": "covariate-alpha", "value_type": "numeric", "role": "covariate"},
                {"column_name": "group-alpha", "value_type": "categorical", "role": "grouping"},
            ],
            "numeric_validation": {"policy": numeric_policy},
        },
    }
    if path is not None:
        source["path"] = path
    if source_format is not None:
        source["format"] = source_format
    return source


def _source_beta() -> dict[str, object]:
    return {
        "source_id": "source-beta",
        "schema": {
            "subject_id_column": "participant-id",
            "columns": [
                {"column_name": "participant-id", "value_type": "categorical", "role": "subject_identifier"},
                {"column_name": "outcome-beta", "value_type": "numeric", "role": "outcome"},
            ],
        },
    }


def _workflow_doc(
    *,
    backend: str = "records",
    methods: list[dict[str, object]] | None = None,
    missing_strategy: str = "pairwise",
    nonfinite_strategy: str = "drop_rows",
    numeric_policy: str = "declare",
    source_path: str | None = None,
    source_format: str | None = None,
) -> dict[str, object]:
    return {
        "workflow_id": "workflow-alpha",
        "backend": backend,
        "sources": [
            _source_alpha(
                backend=backend,
                path=source_path,
                source_format=source_format,
                numeric_policy=numeric_policy,
            )
        ],
        "outcomes": [
            {"variable_id": "outcome-alpha", "source_id": "source-alpha", "column_name": "outcome-alpha"},
            {"variable_id": "outcome-beta", "source_id": "source-alpha", "column_name": "outcome-beta"},
        ],
        "predictors": [
            {"variable_id": "predictor-alpha", "source_id": "source-alpha", "column_name": "predictor-alpha"},
            {"variable_id": "predictor-beta", "source_id": "source-alpha", "column_name": "predictor-beta"},
        ],
        "covariates": [
            {"variable_id": "covariate-alpha", "source_id": "source-alpha", "column_name": "covariate-alpha"}
        ],
        "groupings": [
            {"variable_id": "group-alpha", "source_id": "source-alpha", "column_name": "group-alpha"}
        ],
        "missing_data_policy": {"strategy": missing_strategy},
        "nonfinite_policy": {"strategy": nonfinite_strategy},
        "methods": methods
        if methods is not None
        else [
            {
                "method_id": "pearson-alpha",
                "method": "pearson",
                "outcome_ids": ["outcome-alpha"],
                "predictor_ids": ["predictor-alpha"],
                "family_id": "family-alpha",
            }
        ],
        "families": [{"family_id": "family-alpha", "method_ids": [
            method["method_id"] for method in methods
        ] if methods is not None else ["pearson-alpha"]}],
    }


def test_inline_qc_requires_selected_key_components_outside_schema():
    doc = _workflow_doc(missing_strategy="allow")
    doc["duplicate_subject_policy"] = {"strategy": "allow", "key_columns": ["participant-id", "trial"]}
    result = run_tabular_association_correlations(doc, source_rows_by_id={"source-alpha": _clean_rows()})
    summary = result.input_qc_summary_rows[0]
    assert summary["status"] == "error" and summary["missingness_error_count"] == 1
    assert any("trial" in error for error in summary["errors"])
    assert result.result_rows[0]["statistic_value"] is None


def test_inline_qc_checks_exact_numeric_participant_keys():
    rows = _clean_rows()
    for i, row in enumerate(rows):
        row["participant-id"] = 1.0 if i == 0 else i
    result = run_tabular_association_correlations(_workflow_doc(), source_rows_by_id={"source-alpha": rows})
    assert result.input_qc_summary_rows[0]["duplicate_error_count"] >= 1
    assert result.result_rows[0]["status"] == "error" and result.result_rows[0]["statistic_value"] is None


@pytest.mark.parametrize("strategy", ["error", "first", "last", "aggregate_deferred", "allow"])
def test_duplicate_policy_applies_only_to_active_observations(strategy):
    doc = _workflow_doc()
    doc["duplicate_subject_policy"] = {"strategy": strategy, "key_columns": ["participant-id", "trial"]}
    rows = [dict(row, trial=i) for i, row in enumerate(_clean_rows())]
    for name in ("participant-id", "session-label", "timepoint-label"):
        rows[1][name] = rows[0][name]
    for ordered in (rows, rows[::-1]):
        control = run_tabular_association_correlations(doc, source_rows_by_id={"source-alpha": ordered})
        assert control.valid and control.result_rows[0]["statistic_value"] == pytest.approx(1)
    rows[1]["trial"] = rows[0]["trial"]
    result = run_tabular_association_correlations(doc, source_rows_by_id={"source-alpha": rows})
    row = result.result_rows[0]
    assert row["n_used"] == row["n_total"] == 4
    if strategy == "allow":
        assert result.valid and row["statistic_value"] == pytest.approx(1)
        assert "observation" in " ".join(row["warnings"])
    else:
        assert not result.valid and row["status"] == "error" and row["statistic_value"] is None
        assert strategy in " ".join(row["errors"])


@pytest.mark.parametrize("problem", ["missing", "drop_rows", "listwise", "pairwise", "strict", "nonfinite", "key"])
def test_only_hard_failures_on_relevant_columns_prevent_estimates(problem):
    strategy = problem if problem in {"drop_rows", "listwise", "pairwise"} else "error"
    doc = _workflow_doc(missing_strategy=strategy)
    doc["methods"][0]["outcome_ids"] = ["outcome-alpha", "outcome-beta"]
    rows = _clean_rows()
    if problem == "strict":
        doc["sources"][0]["schema"]["numeric_validation"] = {"policy": "strict"}
        doc["sources"][0]["schema"]["columns"][3]["metadata"] = {"min_value": 2}
    elif problem == "nonfinite":
        doc["nonfinite_policy"]["strategy"] = "error"
        rows[0]["outcome-alpha"] = "inf"
    else:
        rows[0]["participant-id" if problem == "key" else "outcome-alpha"] = None
    result = run_tabular_association_correlations(doc, source_rows_by_id={"source-alpha": rows})
    failed, other = result.result_rows
    assert not result.valid and failed["status"] == "error" and failed["statistic_value"] is None
    assert failed["n_used"] == (4 if problem in {"strict", "key"} else 3)
    assert result.computation_qc_rows[0]["code"] != "correlation_computed"
    if problem == "key":
        assert other["statistic_value"] is None
    else:
        assert other["statistic_value"] == pytest.approx(-1)


@pytest.mark.parametrize("problem", ["method", "family", "repeated_variable", "subject", "ambiguous_family"])
def test_invalid_workflows_do_not_emit_successful_correlations(problem):
    doc = _workflow_doc()
    if problem == "method":
        doc["methods"] *= 2
    elif problem == "family":
        doc["families"][0]["method_ids"].append("missing")
    elif problem == "subject":
        doc["sources"][0]["schema"]["columns"].pop(0)
    elif problem == "ambiguous_family":
        doc["methods"][0].pop("family_id")
        doc["families"].append({"family_id": "extra", "method_ids": ["pearson-alpha"]})
    else:
        doc["methods"][0]["outcome_ids"] *= 2
    plan = plan_tabular_association_correlations(doc)
    assert not plan.valid and not any(pair["executable"] for pair in plan.pair_plan_rows)
    result = run_tabular_association_correlations(doc, source_rows_by_id={"source-alpha": _clean_rows()})
    assert not result.valid and result.errors
    assert not any(pair["executable"] for pair in result.pair_plan_rows)
    assert all(row["status"] == "error" and row["statistic_value"] is None for row in result.result_rows)


@pytest.mark.parametrize("evidence", ["plan", "foreign_workflow"])
def test_supplied_qc_provenance_must_support_completed_checks_for_this_workflow(evidence):
    doc = _workflow_doc()
    args = {"source_rows_by_id": {"source-alpha": _clean_rows()}}
    completed = run_tabular_association_qc(doc, **args).to_dict()
    if evidence == "plan":
        rows = plan_tabular_association_qc(doc).to_dict()["provenance_rows"]
    else:
        rows = [
            dict(row, value="other") if row["key"] == "workflow_id" else row
            for row in completed["provenance_rows"]
        ]
    for supplied in ({"status": "ok"}, completed):
        result = run_tabular_association_correlations(doc, qc_result=dict(supplied, provenance_rows=rows), **args)
        assert not result.valid and result.errors and not result.result_rows


def test_qc_is_advisory_only_and_requires_success():
    doc = _workflow_doc()
    rows = _clean_rows()
    args = {"source_rows_by_id": {"source-alpha": rows}}
    qc = run_tabular_association_qc(doc, **args)
    assert qc.valid and not qc.executed
    for value in (qc, qc.to_dict(), {"status": "ok"}, {"status": "warning", "valid": True}):
        assert run_tabular_association_correlations(doc, qc_result=value, **args).valid
    for value in (
        {}, "ok", {"status": "unknown"}, {"valid": 1}, {"status": "ok", "valid": False},
        {"status": "ok", "workflow_id": "other"}, {"status": "ok", "plan_only": "false"},
        {"status": "ok", "errors": ["failed"]}, {"status": "ok", "executed": 0},
        {"status": "ok", "numeric_qc_rows": [{"status": "error"}]},
        {"status": "ok", "source_load_rows": [{"load_status": "error"}]},
        plan_tabular_association_qc(doc), plan_tabular_association_qc(doc).to_dict(),
    ):
        result = run_tabular_association_correlations(doc, qc_result=value, **args)
        assert not result.valid and result.errors and all(row["statistic_value"] is None for row in result.result_rows)
    rows[0]["participant-id"] = None
    result = run_tabular_association_correlations(doc, qc_result=qc, **args)
    assert not result.valid and result.result_rows[0]["statistic_value"] is None


@pytest.mark.parametrize("change", [
    {"column": "outcome-beta"}, {"column_name": " outcome-alpha"},
    {"source": "another-source"}, {"id": "another-outcome"},
])
def test_ambiguous_variable_does_not_select_one_of_two_opposite_estimates(change):
    doc = _workflow_doc()
    doc["outcomes"][0].update(change)
    result = run_tabular_association_correlations(doc, source_rows_by_id={"source-alpha": _clean_rows()})
    assert not result.valid and result.errors and not result.result_rows


@pytest.mark.parametrize("policy", ["duplicate", "missing"])
def test_scalar_policy_selections_are_not_split_into_characters(policy):
    doc = _workflow_doc()
    rows = [dict(row, id=1, i=index, d=index) for index, row in enumerate(_clean_rows())]
    if policy == "duplicate":
        doc["duplicate_subject_policy"] = {"key_columns": "id"}
    else:
        doc["missing_data_policy"]["required_roles"] = "outcome"
        rows[0]["outcome-alpha"] = None
    result = run_tabular_association_correlations(doc, source_rows_by_id={"source-alpha": rows})
    assert not result.valid and result.result_rows[0]["statistic_value"] is None


@pytest.mark.parametrize("name", ["participant-id", "outcome-alpha", "group-alpha"])
def test_strict_categories_apply_to_keys_and_relevant_measurements(name):
    doc = _workflow_doc()
    doc["methods"][0]["outcome_ids"] = ["outcome-alpha", "outcome-beta"]
    schema = doc["sources"][0]["schema"]
    schema["categorical_validation"] = {"policy": "strict", "allowed_values": {name: ["absent"]}}
    args = {"source_rows_by_id": {"source-alpha": _clean_rows()}}
    assert not run_tabular_association_qc(doc, **args).valid
    result = run_tabular_association_correlations(doc, **args)
    first, second = result.result_rows
    assert result.valid is (name == "group-alpha")
    assert (first["statistic_value"] is None) == (name != "group-alpha")
    assert (second["statistic_value"] is None) == (name == "participant-id")


def test_explicit_levels_also_apply_to_selected_keys_outside_the_column_inventory():
    doc = _workflow_doc()
    doc["duplicate_subject_policy"] = {"key_columns": ["participant-id", "visit"]}
    doc["sources"][0]["schema"]["categorical_validation"] = {"policy": "strict", "allowed_values": {"visit": ["A"]}}
    args = {"source_rows_by_id": {"source-alpha": [dict(row, visit="B") for row in _clean_rows()]}}
    assert not run_tabular_association_qc(doc, **args).valid
    result = run_tabular_association_correlations(doc, **args)
    assert not result.valid and result.result_rows[0]["statistic_value"] is None


@pytest.mark.parametrize("failure", [
    {"level": "error"}, {"error_count": 1}, {"missingness_error_count": 1},
    {"plan_only": True}, {"load_status": "planned"}, {"required": True, "load_status": "missing"},
    {"required": 0, "load_status": "error"},
])
def test_supplied_success_cannot_hide_failed_checks(failure):
    for qc in ({"status": "ok", **failure}, {"status": "ok", "source_load_rows": [failure]}):
        result = run_tabular_association_correlations(
            _workflow_doc(), source_rows_by_id={"source-alpha": _clean_rows()}, qc_result=qc
        )
        assert not result.valid and result.errors and not result.result_rows


def test_optional_missing_source_warning_in_supplied_qc_is_advisory():
    qc = {"status": "warning", "executed": False, "source_load_rows": [
        {"source_id": "optional", "required": False, "load_status": "missing", "error_count": 0}
    ]}
    qc["source_inventory_rows"] = [{"source_id": "optional", "load_status": "missing", "warnings": ["absent"]}]
    result = run_tabular_association_correlations(
        _workflow_doc(), source_rows_by_id={"source-alpha": _clean_rows()}, qc_result=qc
    )
    assert result.valid and result.result_rows[0]["statistic_value"] == pytest.approx(1)


def test_requested_measurements_are_checked_even_without_a_numeric_type():
    doc = _workflow_doc(numeric_policy="strict")
    doc["sources"][0]["schema"]["columns"][3].update(value_type="unspecified", metadata={"max_value": 3})
    rows = _clean_rows()
    rows[0]["session-label"] = {"unused": True}
    result = run_tabular_association_correlations(doc, source_rows_by_id={"source-alpha": rows})
    assert result.source_load_rows[0]["load_status"] == "loaded"
    assert result.input_qc_summary_rows[0]["numeric_error_count"] == 1
    assert not result.valid and result.result_rows[0]["statistic_value"] is None


def test_custom_key_does_not_replace_the_required_legacy_subject_column():
    doc = _workflow_doc(missing_strategy="allow")
    schema = doc["sources"][0]["schema"]
    schema["subject_column"] = schema.pop("subject_id_column")
    doc["duplicate_subject_policy"] = {"strategy": "error", "key_columns": ["trial"]}
    rows = [dict(row, trial=index) for index, row in enumerate(_clean_rows())]
    rows[0]["participant-id"] = "01"
    rows[1]["participant-id"] = "1"
    args = {"source_rows_by_id": {"source-alpha": rows}}
    assert run_tabular_association_correlations(doc, **args).valid
    rows[1]["trial"] = 0
    assert run_tabular_association_correlations(doc, **args).result_rows[0]["statistic_value"] is None
    rows[1]["trial"] = 1
    rows[1]["participant-id"] = " "
    result = run_tabular_association_correlations(doc, **args)
    assert result.computation_qc_rows[0]["code"] == "missing_observation_key"
    assert result.result_rows[0]["statistic_value"] is None


@pytest.mark.parametrize("field,value", [
    ("method_name", "spearman"), ("correlation", "spearman"), ("id", "other"),
    ("outcome_id", "outcome-beta"), ("predictors", ["predictor-beta"]),
    ("family", "another"), ("predictor_id", " predictor-alpha"),
])
def test_method_alias_conflicts_block_planning_and_estimation(field, value):
    doc = _workflow_doc()
    doc["methods"][0][field] = value
    plan = plan_tabular_association_correlations(doc)
    result = run_tabular_association_correlations(doc, source_rows_by_id={"source-alpha": _clean_rows()})
    assert not plan.valid and not plan.pair_plan_rows and field in str(plan.errors)
    assert not result.valid and not result.result_rows and field in str(result.errors)


@pytest.mark.parametrize("key", ["rank", "partial_spearman", "spearman", "robust_se", "cluster", "glm"])
def test_pearson_cannot_ignore_adjusted_model_directives(key):
    doc = _workflow_doc()
    options = {key: "participant-id" if key == "cluster" else True}
    for placement in (options, {"metadata": options}):
        trial = dict(doc, methods=[{**doc["methods"][0], **placement}])
        plan = plan_tabular_association_correlations(trial)
        result = run_tabular_association_correlations(trial, source_rows_by_id={"source-alpha": _clean_rows()})
        assert not plan.pair_plan_rows[0]["executable"] and key in str(plan.pair_plan_rows[0]["warnings"])
        assert result.result_rows[0]["status"] == "deferred"
        assert result.result_rows[0]["statistic_value"] is None


def test_native_spearman_and_inactive_flags_keep_the_declared_estimator():
    doc = _workflow_doc()
    doc["methods"][0].update(method="spearman", rank=True, spearman=True, robust_se=False)
    result = run_tabular_association_correlations(doc, source_rows_by_id={"source-alpha": _clean_rows()})
    assert result.result_rows[0]["statistic_value"] == pytest.approx(1)


def test_grouping_must_not_be_ignored_or_masked_by_metadata():
    rows = [
        {"participant-id": str(i), "predictor-alpha": x, "outcome-alpha": y, "group-alpha": i // 3}
        for i, (x, y) in enumerate(zip([0, 1, 2, 4, 5, 6], [10, 8, 7, 14, 12, 11]))
    ]
    doc = _workflow_doc()
    method = doc["methods"][0]
    method.update(method_name="PEARSON", outcome_id="outcome-alpha", metadata={"group_by": False})
    result = run_tabular_association_correlations(doc, source_rows_by_id={"source-alpha": rows})
    assert result.result_rows[0]["statistic_value"] == pytest.approx(18 / math.sqrt(2800 / 3))
    # Each group's association is negative despite a positive pooled estimate.
    method["group_by"] = "group-alpha"
    for metadata in ({"group_by": False}, {}, {"group_by": "group-alpha"}):
        method["metadata"] = metadata
        plan = plan_tabular_association_correlations(doc)
        result = run_tabular_association_correlations(doc, source_rows_by_id={"source-alpha": rows[::-1]})
        if metadata.get("group_by") is False:
            assert not plan.valid and "group_by" in str(plan.errors)
            assert not result.valid and not result.result_rows
        else:
            assert not plan.pair_plan_rows[0]["executable"]
            assert result.result_rows[0]["status"] == "deferred"
            assert result.result_rows[0]["statistic_value"] is None


@pytest.mark.parametrize("key", [
    "group_by", "stratification_ids", "random_intercepts", "grouping_factors", "cluster_terms",
    "repeated_factors", "cluster_ids", "factor_column",
])
@pytest.mark.parametrize("label", ["0", "no"])
def test_grouping_labels_are_not_boolean_flags(key, label):
    doc = _workflow_doc()
    doc["groupings"][0]["variable_id"] = label
    doc["methods"][0][key] = label
    for metadata in ({}, {key: [label]}):
        doc["methods"][0]["metadata"] = metadata
        plan = plan_tabular_association_correlations(doc)
        assert plan.pair_plan_rows[0]["deferred"]


@pytest.mark.parametrize("targets", ["predictor-alpha", [], ["unknown"]])
def test_transformations_defer_affected_or_unresolved_pairs(targets):
    doc = _workflow_doc()
    doc["methods"][0]["predictor_ids"].append("predictor-beta")
    doc["transformation_policy"] = {"method": "log", "variable_ids": targets}
    workflow = tabular_associations.parse_tabular_association_workflow_document(doc)
    plan = plan_tabular_association_correlations(workflow)
    result = run_tabular_association_correlations(workflow, source_rows_by_id={"source-alpha": _clean_rows()})
    assert not plan.pair_plan_rows[0]["executable"]
    assert "transformation" in str(plan.pair_plan_rows[0]["warnings"])
    assert result.result_rows[0]["statistic_value"] is None
    assert (result.result_rows[1]["statistic_value"] is not None) == (targets == "predictor-alpha")


def _clean_rows() -> list[dict[str, object]]:
    return [
        {
            "participant-id": "participant-a",
            "session-label": "session-alpha",
            "timepoint-label": "timepoint-alpha",
            "outcome-alpha": "1",
            "outcome-beta": "10",
            "predictor-alpha": "2",
            "predictor-beta": "4",
            "covariate-alpha": "1",
            "group-alpha": "group-alpha",
        },
        {
            "participant-id": "participant-b",
            "session-label": "session-alpha",
            "timepoint-label": "timepoint-beta",
            "outcome-alpha": "2",
            "outcome-beta": "8",
            "predictor-alpha": "4",
            "predictor-beta": "3",
            "covariate-alpha": "2",
            "group-alpha": "group-alpha",
        },
        {
            "participant-id": "participant-c",
            "session-label": "session-beta",
            "timepoint-label": "timepoint-alpha",
            "outcome-alpha": "3",
            "outcome-beta": "6",
            "predictor-alpha": "6",
            "predictor-beta": "2",
            "covariate-alpha": "3",
            "group-alpha": "group-alpha",
        },
        {
            "participant-id": "participant-d",
            "session-label": "session-beta",
            "timepoint-label": "timepoint-beta",
            "outcome-alpha": "4",
            "outcome-beta": "4",
            "predictor-alpha": "8",
            "predictor-beta": "1",
            "covariate-alpha": "4",
            "group-alpha": "group-alpha",
        },
    ]


def _result_row(payload: dict[str, object], *, pair_id: str | None = None) -> dict[str, object]:
    rows = payload["result_rows"]  # type: ignore[index]
    if pair_id is None:
        assert len(rows) == 1
        return rows[0]  # type: ignore[index]
    return next(row for row in rows if row["pair_id"] == pair_id)  # type: ignore[index]


def _provenance(payload: dict[str, object]) -> dict[str, object]:
    return {str(row["key"]): row["value"] for row in payload["provenance_rows"]}  # type: ignore[index]


@pytest.mark.parametrize("xs, ys, expected", [
    ([1e15 - .125, 1e15], [1e15 - .375, 1e15], 1),
    ([1e-100, 2e-100], [2e-100, 1e-100], -1),
    ([-1e308, 0, 1e308], [1e-300, 0, -1e-300], -1),
    ([-1e308, 0, 1e308], [1, -1, 1], 0),
    ([1e308] * 3, [1, 2, 3], "zero_variance_outcome"),
    ([1, -1, 0, 0], [1e-300, -1e-300, 1e308, -1e308], "correlation_not_representable"),
    ([2, -2, 5e-324, -5e-324, 5e-324, -5e-324], [0, 0, 1, -1, 2**-200, -2**-200], 5e-324),
])
def test_pearson_binary64_limits(xs, ys, expected):
    rows = [{"participant-id": i, "outcome-alpha": x, "predictor-alpha": y}
            for i, (x, y) in enumerate(zip(xs, ys, strict=True))]
    result = run_tabular_association_correlations(_workflow_doc(), source_rows_by_id={"source-alpha": rows})
    row, qc = result.result_rows[0], result.computation_qc_rows[0]
    assert row["n_used"] == qc["n_used"] == len(xs)
    if isinstance(expected, str):
        assert row["status"] == "error" and row["statistic_value"] is None
        assert qc["code"] == expected
    else:
        assert result.valid and row["statistic_value"] == expected
    json.dumps(result.to_dict(), allow_nan=False)


def _rank_workflow(**kwargs):
    method = {"method_id": "ranks", "method": "spearman",
              "outcome_ids": ["outcome-alpha"], "predictor_ids": ["predictor-alpha"]}
    return _workflow_doc(methods=[method], missing_strategy="allow", **kwargs)


@pytest.mark.parametrize("source", ["records", "tsv", "json", "json-text"])
def test_spearman_ranks_exact_complete_pairs(tmp_path, source):
    xs = ["0.3", "0.30", "0.30000000000000001", "0.1", "-0.1", "2", "0.2"]
    rows = [{"participant-id": i, "outcome-alpha": x, "predictor-alpha": i if i < 6 else None}
            for i, x in enumerate(xs)]
    if source == "records":
        result = run_tabular_association_correlations(_rank_workflow(), source_rows_by_id={"source-alpha": rows})
    else:
        path = tmp_path / "source.data"
        if source == "tsv":
            path.write_text("participant-id\toutcome-alpha\tpredictor-alpha\n" +
                            "".join(f"{i}\t{x}\t{i if i < 6 else ''}\n" for i, x in enumerate(xs)))
        elif source == "json":
            path.write_text("[" + ",".join(
                f'{{"participant-id":{i},"outcome-alpha":{x},"predictor-alpha":{i if i < 6 else "null"}}}'
                for i, x in enumerate(xs)
            ) + "]")
        else:
            path.write_text(json.dumps(rows))
        fmt = "tsv" if source == "tsv" else "json"
        result = run_tabular_association_correlations(_rank_workflow(source_path=str(path), source_format=fmt))
    # Outcome ranks for the six complete pairs are 3.5, 3.5, 5, 2, 1, 6.
    for row in (result.result_rows[0], result.computation_qc_rows[0]):
        assert row["n_used"] == 6 and row["n_missing_pairwise"] == 1
        assert row["tie_count_outcome"] == 2 and row["tie_group_count_outcome"] == 1
    assert result.result_rows[0]["statistic_value"] == pytest.approx(1 / math.sqrt(17 * 17.5))


def test_spearman_preserves_numeric_order_and_ties_across_record_types():
    xs = [-0.0, "0", "4e-324", "5e-324", 0.3, Decimal("0.30"), "0.30000000000000001", 2**53, 2**53 + 1]
    ys = [1, 1, 2, 3, 4, 4, 5, 6, 7]
    rows = [{"participant-id": i, "outcome-alpha": x, "predictor-alpha": y}
            for i, (x, y) in enumerate(zip(xs, ys, strict=True))]
    rows.append({"participant-id": 10, "outcome-alpha": "1e-900", "predictor-alpha": 9})
    with localcontext() as context:
        context.prec = 4
        result = run_tabular_association_correlations(_rank_workflow(), source_rows_by_id={"source-alpha": rows})
    row = result.result_rows[0]
    assert row["n_used"] == 9 and row["n_invalid_numeric"] == row["n_nonfinite"] == 1
    assert row["tie_count_outcome"] == 4 and row["tie_group_count_outcome"] == 2
    assert row["statistic_value"] == 1


def test_valid_pearson_correlation_from_in_memory_one_source_rows() -> None:
    before_modules = set(sys.modules)
    result = run_tabular_association_correlations(
        _workflow_doc(backend="pandas"),
        source_rows_by_id={"source-alpha": _clean_rows()},
    )
    payload = result.to_dict()
    imported_during_run = set(sys.modules) - before_modules
    row = _result_row(payload)
    provenance = _provenance(payload)

    assert payload["executed"] is True
    assert payload["plan_only"] is False
    assert payload["will_write"] is False
    assert payload["output_written"] is False
    assert row["statistic_name"] == "r"
    assert row["statistic_value"] == pytest.approx(1.0)
    assert row["n_total"] == 4
    assert row["n_used"] == 4
    assert row["family_id"] == "family-alpha"
    assert row["source_id"] == "source-alpha"
    assert row["outcome_id"] == "outcome-alpha"
    assert row["outcome_column"] == "outcome-alpha"
    assert row["predictor_id"] == "predictor-alpha"
    assert row["predictor_column"] == "predictor-alpha"
    assert provenance["requested_backend"] == "pandas"
    assert provenance["runtime_backend"] == "records"
    assert "pandas" not in imported_during_run
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_valid_spearman_correlation_from_in_memory_one_source_rows() -> None:
    methods = [
        {
            "method_id": "spearman-alpha",
            "method": "spearman",
            "outcome_ids": ["outcome-alpha"],
            "predictor_ids": ["predictor-alpha"],
            "family_id": "family-alpha",
        }
    ]

    payload = run_tabular_association_correlations(
        _workflow_doc(methods=methods),
        source_rows_by_id={"source-alpha": _clean_rows()},
    ).to_dict()
    row = _result_row(payload)

    assert row["statistic_name"] == "rho"
    assert row["statistic_value"] == pytest.approx(1.0)
    assert row["tie_count_outcome"] == 0
    assert row["tie_count_predictor"] == 0


def test_spearman_ties_use_average_ranks() -> None:
    methods = [
        {
            "method_id": "spearman-alpha",
            "method": "spearman",
            "outcome_ids": ["outcome-alpha"],
            "predictor_ids": ["predictor-alpha"],
        }
    ]
    rows = [
        {"participant-id": "participant-a", "outcome-alpha": "1", "predictor-alpha": "1"},
        {"participant-id": "participant-b", "outcome-alpha": "1", "predictor-alpha": "2"},
        {"participant-id": "participant-c", "outcome-alpha": "2", "predictor-alpha": "2"},
        {"participant-id": "participant-d", "outcome-alpha": "3", "predictor-alpha": "3"},
    ]

    payload = run_tabular_association_correlations(
        _workflow_doc(methods=methods),
        source_rows_by_id={"source-alpha": rows},
    ).to_dict()
    row = _result_row(payload)

    assert row["statistic_value"] == pytest.approx(0.8333333333333334)
    assert row["tie_count_outcome"] == 2
    assert row["tie_count_predictor"] == 2
    assert row["tie_group_count_outcome"] == 1
    assert row["tie_group_count_predictor"] == 1


def test_multiple_pairs_methods_family_and_column_propagation() -> None:
    methods = [
        {"method_id": "pearson-alpha", "method": "pearson", "family_id": "family-alpha"},
        {"method_id": "spearman-alpha", "method": "spearman", "family_id": "family-alpha"},
    ]

    plan_payload = plan_tabular_association_correlations(_workflow_doc(methods=methods)).to_dict()
    run_payload = run_tabular_association_correlations(
        _workflow_doc(methods=methods),
        source_rows_by_id={"source-alpha": _clean_rows()},
    ).to_dict()

    assert plan_payload["executed"] is False
    assert plan_payload["plan_only"] is True
    assert len(plan_payload["pair_plan_rows"]) == 8
    assert len(run_payload["result_rows"]) == 8
    assert {row["method_id"] for row in run_payload["method_summary_rows"]} == {"pearson-alpha", "spearman-alpha"}
    assert all(row["family_id"] == "family-alpha" for row in run_payload["result_rows"])
    assert all(row["source_id"] == "source-alpha" for row in run_payload["result_rows"])
    assert {
        (row["outcome_id"], row["outcome_column"], row["predictor_id"], row["predictor_column"])
        for row in run_payload["result_rows"]
    } >= {
        ("outcome-alpha", "outcome-alpha", "predictor-alpha", "predictor-alpha"),
        ("outcome-beta", "outcome-beta", "predictor-beta", "predictor-beta"),
    }


@pytest.mark.parametrize(
    ("missing_strategy", "expected_status", "expected_fragment"),
    [
        ("error", "error", "missing_data_policy_error"),
        ("pairwise", "warning", "pairwise_missing_values_dropped"),
        ("listwise", "warning", "missing_data_policy_deferred"),
    ],
)
def test_pairwise_missing_value_counts_and_policy_status(
    missing_strategy: str,
    expected_status: str,
    expected_fragment: str,
) -> None:
    rows = [
        {"participant-id": "participant-a", "outcome-alpha": "1", "predictor-alpha": "2"},
        {"participant-id": "participant-b", "outcome-alpha": "", "predictor-alpha": "4"},
        {"participant-id": "participant-c", "outcome-alpha": "3", "predictor-alpha": None},
        {"participant-id": "participant-d", "outcome-alpha": "4", "predictor-alpha": "8"},
    ]

    doc = _workflow_doc(missing_strategy=missing_strategy)
    # Complete-pair exclusion requires nullable measurements.
    for column in doc["sources"][0]["schema"]["columns"]:
        if column["role"] in ("outcome", "predictor"):
            column["required"] = False
    payload = run_tabular_association_correlations(
        doc,
        source_rows_by_id={"source-alpha": rows},
    ).to_dict()
    row = _result_row(payload)
    messages = " ".join(row["warnings"] + row["errors"])  # type: ignore[operator]

    assert row["n_total"] == 4
    assert row["n_used"] == 2
    assert row["n_missing_outcome"] == 1
    assert row["n_missing_predictor"] == 1
    assert row["n_missing_pairwise"] == 2
    assert row["status"] == expected_status
    assert (row["statistic_value"] is None) == (expected_status == "error")
    assert payload["input_qc_summary_rows"][0]["missingness_error_count"] == (2 if missing_strategy == "error" else 0)
    assert expected_fragment in messages


def test_nonfinite_invalid_and_bool_numeric_counts_are_reported() -> None:
    rows = [
        {"participant-id": "participant-a", "outcome-alpha": "1", "predictor-alpha": "2"},
        {"participant-id": "participant-b", "outcome-alpha": "2", "predictor-alpha": "4"},
        {"participant-id": "participant-c", "outcome-alpha": float("nan"), "predictor-alpha": "4"},
        {"participant-id": "participant-d", "outcome-alpha": "5", "predictor-alpha": "inf"},
        {"participant-id": "participant-e", "outcome-alpha": "nan", "predictor-alpha": "-infinity"},
        {"participant-id": "participant-f", "outcome-alpha": "7", "predictor-alpha": "not-numeric"},
        {"participant-id": "participant-g", "outcome-alpha": "8", "predictor-alpha": True},
    ]

    payload = run_tabular_association_correlations(
        _workflow_doc(),
        source_rows_by_id={"source-alpha": rows},
    ).to_dict()
    row = _result_row(payload)

    assert row["n_total"] == 7
    assert row["n_used"] == 2
    assert row["n_nonfinite"] == 4
    assert row["n_invalid_numeric"] == 6
    assert row["n_bool_numeric"] == 1
    assert row["statistic_value"] == pytest.approx(1.0)
    assert row["status"] == "warning"
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_too_few_valid_pairs_and_zero_variance_cases_return_no_statistic() -> None:
    too_few_payload = run_tabular_association_correlations(
        _workflow_doc(),
        source_rows_by_id={"source-alpha": [{"participant-id": "participant-a", "outcome-alpha": "1", "predictor-alpha": "2"}]},
    ).to_dict()
    zero_outcome_payload = run_tabular_association_correlations(
        _workflow_doc(),
        source_rows_by_id={
            "source-alpha": [
                {"participant-id": "participant-a", "outcome-alpha": "1", "predictor-alpha": "2"},
                {"participant-id": "participant-b", "outcome-alpha": "1", "predictor-alpha": "3"},
                {"participant-id": "participant-c", "outcome-alpha": "1", "predictor-alpha": "4"},
            ]
        },
    ).to_dict()
    zero_predictor_payload = run_tabular_association_correlations(
        _workflow_doc(),
        source_rows_by_id={
            "source-alpha": [
                {"participant-id": "participant-a", "outcome-alpha": "1", "predictor-alpha": "2"},
                {"participant-id": "participant-b", "outcome-alpha": "2", "predictor-alpha": "2"},
                {"participant-id": "participant-c", "outcome-alpha": "3", "predictor-alpha": "2"},
            ]
        },
    ).to_dict()

    assert _result_row(too_few_payload)["statistic_value"] is None
    assert _result_row(too_few_payload)["status"] == "error"
    assert too_few_payload["computation_qc_rows"][0]["code"] == "too_few_valid_pairs"
    assert _result_row(zero_outcome_payload)["statistic_value"] is None
    assert zero_outcome_payload["computation_qc_rows"][0]["code"] == "zero_variance_outcome"
    assert _result_row(zero_predictor_payload)["statistic_value"] is None
    assert zero_predictor_payload["computation_qc_rows"][0]["code"] == "zero_variance_predictor"


def test_spearman_zero_variance_rank_cases_return_no_statistic() -> None:
    methods = [
        {
            "method_id": "spearman-alpha",
            "method": "spearman",
            "outcome_ids": ["outcome-alpha"],
            "predictor_ids": ["predictor-alpha"],
        }
    ]
    payload = run_tabular_association_correlations(
        _workflow_doc(methods=methods),
        source_rows_by_id={
            "source-alpha": [
                {"participant-id": "participant-a", "outcome-alpha": "1", "predictor-alpha": "2"},
                {"participant-id": "participant-b", "outcome-alpha": "2", "predictor-alpha": "2"},
                {"participant-id": "participant-c", "outcome-alpha": "3", "predictor-alpha": "2"},
            ]
        },
    ).to_dict()

    assert _result_row(payload)["statistic_value"] is None
    assert payload["computation_qc_rows"][0]["code"] == "zero_variance_predictor_ranks"


def test_deferred_cross_source_and_covariate_adjusted_correlation_pairs() -> None:
    doc = _workflow_doc(
        methods=[
            {
                "method_id": "pearson-alpha",
                "method": "pearson",
                "outcome_ids": ["outcome-beta"],
                "predictor_ids": ["predictor-alpha"],
            },
            {
                "method_id": "pearson-adjusted-alpha",
                "method": "pearson",
                "outcome_ids": ["outcome-alpha"],
                "predictor_ids": ["predictor-alpha"],
                "covariate_ids": ["covariate-alpha"],
            },
        ]
    )
    doc["sources"] = [doc["sources"][0], _source_beta()]  # type: ignore[index]
    doc["outcomes"] = [
        {"variable_id": "outcome-alpha", "source_id": "source-alpha", "column_name": "outcome-alpha"},
        {"variable_id": "outcome-beta", "source_id": "source-beta", "column_name": "outcome-beta"},
    ]

    plan_payload = plan_tabular_association_correlations(doc).to_dict()
    run_payload = run_tabular_association_correlations(
        doc,
        source_rows_by_id={
            "source-alpha": _clean_rows(),
            "source-beta": [{"participant-id": "participant-a", "outcome-beta": "1"}],
        },
    ).to_dict()
    plan_codes = {row["code"] for row in plan_payload["pair_plan_rows"]}
    result_status_by_pair = {row["pair_id"]: row["status"] for row in run_payload["result_rows"]}

    assert "cross_source_correlation_deferred" in plan_codes
    assert "covariate_adjusted_correlation_deferred" in plan_codes
    assert all(status == "deferred" for status in result_status_by_pair.values())
    assert all(row["statistic_value"] is None for row in run_payload["result_rows"])


def test_stratified_repeated_and_mixed_model_correlation_metadata_are_deferred() -> None:
    methods = [
        {
            "method_id": "pearson-alpha",
            "method": "pearson",
            "outcome_ids": ["outcome-alpha"],
            "predictor_ids": ["predictor-alpha"],
            "metadata": {"stratification": ["group-alpha"], "repeated_measures": True, "mixed_model": True},
        }
    ]

    payload = plan_tabular_association_correlations(_workflow_doc(methods=methods)).to_dict()
    row = payload["pair_plan_rows"][0]
    warning_text = " ".join(row["warnings"])

    assert row["status"] == "deferred"
    assert "stratified_correlation_deferred" in warning_text
    assert "repeated_measures_correlation_deferred" in warning_text
    assert "mixed_model_correlation_deferred" in warning_text


def test_tsv_source_loading_path_is_supported_without_writing_outputs(tmp_path: Path) -> None:
    source_path = tmp_path / "source-alpha.tsv"
    source_path.write_text(
        "participant-id\toutcome-alpha\tpredictor-alpha\n"
        "participant-a\t1\t2\n"
        "participant-b\t2\t4\n"
        "participant-c\t3\t6\n",
        encoding="utf-8",
    )

    payload = run_tabular_association_correlations(
        _workflow_doc(source_path=str(source_path), source_format="tsv"),
        source_inventory_specs=[{"source_id": "source-alpha", "path": str(source_path), "source_format": "tsv"}],
    ).to_dict()

    assert _result_row(payload)["statistic_value"] == pytest.approx(1.0)
    assert payload["source_load_rows"][0]["load_status"] == "loaded"
    assert payload["will_write"] is False
    assert payload["output_written"] is False
    assert source_path.exists()


@pytest.mark.parametrize("inventory", [False, True])
@pytest.mark.parametrize("as_path", [False, True])
def test_padded_file_names_never_select_a_sibling(tmp_path: Path, inventory: bool, as_path: bool) -> None:
    path = tmp_path / "source data.json"
    padded = tmp_path / "source data.json "
    for target, sign in ((path, 1), (padded, -1)):
        rows = [{"participant-id": n, "outcome-alpha": n, "predictor-alpha": sign * n} for n in range(6)]
        target.write_text(json.dumps(rows), encoding="utf-8")
    workflow = _workflow_doc(source_path=str(path), source_format="json")
    baseline = run_tabular_association_correlations(workflow).to_dict()
    assert _result_row(baseline)["statistic_value"] == pytest.approx(1)
    assert baseline["source_load_rows"][0]["path"] == str(path)
    for candidate in (padded, tmp_path / "source data.json  "):
        override = candidate if as_path else str(candidate)
        specs = {}
        if inventory:
            specs = {"source-alpha": {"source_path": override}}
        else:
            workflow["sources"][0]["path"] = override
        result = run_tabular_association_correlations(workflow, source_inventory_specs=specs)
        assert not result.valid and not result.source_load_rows and not result.result_rows
        assert "whitespace" in result.errors[0]


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_inventory_specs": TabularSourceInventorySpec("sourc-alpha")},
        {"source_inventory_specs": {"sourc-alpha": {"path": "other.json"}}},
        {"source_inventory_specs": [{"id": "source-alpha"}, {"id": "sourc-alpha"}]},
        {"source_rows_by_id": {"sourc-alpha": [{"predictor-alpha": -n, "outcome-alpha": n} for n in range(6)]}},
        {"source_rows_by_id": {"source-alpha": [], "sourc-alpha": []}},
    ],
)
def test_unknown_runtime_ids_fail_before_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides) -> None:
    path = tmp_path / "source.json"
    path.write_text(json.dumps(_clean_rows()), encoding="utf-8")
    workflow = _workflow_doc(source_path=str(path), source_format="json")
    monkeypatch.setattr(Path, "open", lambda *args: pytest.fail("unexpected file access"))
    result = run_tabular_association_correlations(workflow, **overrides)
    assert not result.valid and not result.source_load_rows and not result.result_rows
    assert "sourc-alpha" in result.errors[0]


def test_json_selection_is_unambiguous_and_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "source.json"
    asc = [{"participant-id": n, "outcome-alpha": n, "predictor-alpha": n} for n in range(6)]
    desc = [dict(row, **{"predictor-alpha": -row["predictor-alpha"]}) for row in asc]
    data = json.dumps({"asc": asc, " asc ": desc, "desc": desc}).encode()
    path.write_bytes(data)
    workflow = _workflow_doc(source_path=str(path), source_format="json")
    workflow["sources"][0]["row_key"] = "asc"
    override = {"source": "source-alpha", "rows_key": "desc", "format": "JSON", "source_format": "json"}
    for specs, key, expected in [((), "asc", 1), ([override], "desc", -1)]:
        result = run_tabular_association_correlations(workflow, source_inventory_specs=specs).to_dict()
        assert _result_row(result)["statistic_value"] == pytest.approx(expected)
        for name in ("source_inventory_rows", "source_load_rows"):
            provenance = result[name][0]["provenance"]
            assert provenance["row_key"] == key
            assert provenance["sha256"] == hashlib.sha256(data).hexdigest()

    def unexpected_open(*args, **kwargs):
        pytest.fail("Ambiguous declarations must fail before opening a file")

    monkeypatch.setattr(Path, "open", unexpected_open)
    first = {"id": "source-alpha", "row_key": "asc"}
    padded = {"id": "source-alpha", "row_key": " asc "}
    for specs in ([first, override], [override, first], [padded]):
        invalid = run_tabular_association_correlations(workflow, source_inventory_specs=specs)
        assert not invalid.valid and invalid.errors and not invalid.result_rows
    workflow["sources"][0]["metadata"] = {"row_key": "desc"}
    invalid = run_tabular_association_correlations(workflow)
    assert not invalid.valid and invalid.errors and not invalid.result_rows


@pytest.mark.parametrize("fail_first", [False, True])
def test_source_hash_and_correlation_use_the_same_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_first: bool
) -> None:
    path = tmp_path / "source.tsv"
    header = "participant-id,outcome-alpha,predictor-alpha\r\n"
    original = (header + '"ún,\r\nuno",1,1\r\nb,2,2\r\nc,3,3\r\n').encode()
    path.write_bytes(original)
    real_open = Path.open
    reads = 0

    def changing_open(self, *args, **kwargs):
        nonlocal reads
        if self == path:
            reads += 1
            if fail_first and reads == 1:
                raise OSError("read failure")
            if reads == 2:
                with real_open(path, "w") as stream:
                    stream.write(header + "a,1,3\nb,2,2\nc,3,1\n")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", changing_open)
    payload = run_tabular_association_correlations(
        _workflow_doc(source_path=str(path), source_format="csv")
    ).to_dict()
    load = payload["source_load_rows"][0]
    result = _result_row(payload)
    if fail_first:
        assert load["load_status"] == "error" and "sha256" not in load["provenance"]
        assert result["status"] == "error" and result["statistic_value"] is None
    else:
        assert load["provenance"]["sha256"] == hashlib.sha256(original).hexdigest()
        assert result["statistic_value"] == pytest.approx(1.0)
    assert reads == 1


@pytest.mark.parametrize("number", ["1.5", "1e400", "1e-400"])
def test_json_decimal_measurements_require_finite_float_range(tmp_path: Path, number: str) -> None:
    path = tmp_path / "source.data"
    path.write_text(
        '[{"participant-id":1,"outcome-alpha":1,"predictor-alpha":1.0},'
        '{"participant-id":2,"outcome-alpha":2,"predictor-alpha":2.0},'
        '{"participant-id":3,"outcome-alpha":3,"predictor-alpha":3.0},'
        '{"participant-id":4,"outcome-alpha":1.5,"predictor-alpha":' + number + "}]",
        encoding="utf-8",
    )
    payload = run_tabular_association_correlations(
        _workflow_doc(source_path=str(path), source_format="json")
    ).to_dict()
    result = _result_row(payload)
    assert result["n_used"] == (4 if number == "1.5" else 3)
    assert result["statistic_value"] == pytest.approx(1.0)
    json.dumps(payload, allow_nan=False)


def test_supplied_qc_result_marks_provenance_mode_without_dataframe_backend() -> None:
    payload = run_tabular_association_correlations(
        _workflow_doc(),
        source_rows_by_id={"source-alpha": _clean_rows()},
        qc_result={"workflow_id": "workflow-alpha", "status": "ok"},
    ).to_dict()
    provenance = _provenance(payload)

    assert _result_row(payload)["statistic_value"] == pytest.approx(1.0)
    assert provenance["qc_mode"] == "supplied"
    assert provenance["runtime_backend"] == "records"


def test_result_rows_are_json_safe_tsv_safe_and_omit_future_statistics_fields() -> None:
    result = run_tabular_association_correlations(
        _workflow_doc(),
        source_rows_by_id={"source-alpha": _clean_rows()},
    )
    payload = result.to_dict()
    row = _result_row(payload)
    forbidden_fields = {
        "p_value",
        "q_value",
        "ci_low",
        "ci_high",
        "confidence_interval",
        "fdr",
        "regression_slope",
        "regression_intercept",
        "model_estimate",
        "diagnostic",
        "mixed_model",
    }
    tsv_row = CorrelationAssociationResultRow(
        workflow_id="workflow-alpha",
        pair_id="pearson-alpha::outcome-alpha::predictor-alpha",
        method_id="pearson-alpha",
        method_kind="correlation",
        method_name="pearson",
        correlation_method="pearson",
        family_id="family-alpha",
        source_id="source-alpha",
        outcome_id="outcome-alpha",
        outcome_source_id="source-alpha",
        outcome_column="outcome-alpha",
        predictor_id="predictor-alpha",
        predictor_source_id="source-alpha",
        predictor_column="predictor-alpha",
        n_total=4,
        n_used=4,
        n_missing_outcome=0,
        n_missing_predictor=0,
        n_missing_pairwise=0,
        n_nonfinite=0,
        n_invalid_numeric=0,
        n_bool_numeric=0,
        statistic_name="r",
        statistic_value=1.0,
    ).to_tsv_row()

    json.dumps(payload, sort_keys=True, allow_nan=False)
    assert forbidden_fields.isdisjoint(row)
    assert all(forbidden_fields.isdisjoint(result_row) for result_row in payload["result_rows"])
    assert all(isinstance(value, str) for value in tsv_row.values())
    assert tsv_row["executed"] == "true"
    assert tsv_row["output_written"] == "false"


def test_correlation_mode_writes_nothing(tmp_path: Path) -> None:
    declared_path = tmp_path / "declared-source-alpha.tsv"
    payload = run_tabular_association_correlations(
        _workflow_doc(source_path=str(declared_path), source_format="tsv"),
        source_rows_by_id={"source-alpha": _clean_rows()},
    ).to_dict()
    provenance = _provenance(payload)

    assert payload["will_write"] is False
    assert payload["output_written"] is False
    assert provenance["output_paths_written"] == []
    assert provenance["no_output_paths_written"] is True
    assert not declared_path.exists()


def test_tabular_association_correlations_have_no_forbidden_imports_or_study_specific_constants() -> None:
    forbidden_modules = (
        "numpy",
        "pandas",
        "polars",
        "scipy",
        "sklearn",
        "statsmodels",
        "research_platform.neuro",
        "research_platform.core",
        "research_platform.viz",
        "research_platform.io",
        "pipelines",
        "ops",
    )
    forbidden_production_text = (
        "confidential-study-marker",
        "private-task-marker",
        "private-cohort-marker",
        "participant-alpha",
        "participant-beta",
    )
    imported_modules: list[str] = []
    combined_text = ""
    production_text = Path(tabular_associations.__file__).read_text(encoding="utf-8")
    for path in (Path(tabular_associations.__file__), Path(__file__)):
        source_text = path.read_text(encoding="utf-8")
        combined_text += source_text
        tree = ast.parse(source_text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_modules.append(node.module)

    for imported_module in imported_modules:
        assert not any(
            imported_module == forbidden or imported_module.startswith(f"{forbidden}.")
            for forbidden in forbidden_modules
        )
    for text in forbidden_production_text:
        assert text not in production_text
    assert re.search("sub-" + r"\d{3}", combined_text) is None
    assert math.isfinite(1.0)


def test_longitudinal_observations_are_counted_after_pairwise_exclusions():
    doc = _workflow_doc()
    for column in doc["sources"][0]["schema"]["columns"]:
        if column["column_name"] == "predictor-alpha":
            column["required"] = False
    doc["duplicate_subject_policy"] = {"key_columns": ["participant-id", "visit"]}
    rows = [
        {**_clean_rows()[0], "participant-id": f"person-{i}", "visit": j,
         "outcome-alpha": i + j, "predictor-alpha": i}
        for i in range(6) for j in range(2)
    ]
    for n, people in [(12, 6), (11, 6), (10, 5)]:
        result = run_tabular_association_correlations(doc, source_rows_by_id={"source-alpha": rows})
        row = result.result_rows[0]
        assert result.valid and row["status"] == "warning" and row["statistic_value"] is not None
        assert row["n_total"] == 12 and row["n_used"] == n
        assert row["participant_count"] == people and row["repeated_observation_count"] == n - people
        assert row["weighting"] == "observation" and row["independence_assessed"] is False
        assert "repeated_observations" in str(result.warnings)
        rows[12 - n]["predictor-alpha"] = None
    rows[4]["participant-id"] = None
    failed = run_tabular_association_correlations(doc, source_rows_by_id={"source-alpha": rows})
    assert not failed.valid and failed.result_rows[0]["participant_count"] is None
