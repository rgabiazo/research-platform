from __future__ import annotations

import ast
import json
import math
import re
import sys
from pathlib import Path

import pytest

import research_platform.analysis.tabular_associations as tabular_associations
from research_platform.analysis.tabular_associations import (
    RegressionAssociationResultRow,
    plan_tabular_association_adjusted,
    run_tabular_association_adjusted,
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
                {"column_name": "covariate-beta", "value_type": "numeric", "role": "covariate"},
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
                {"column_name": "covariate-beta", "value_type": "numeric", "role": "covariate"},
            ],
        },
    }


def _methods() -> list[dict[str, object]]:
    return [
        {
            "method_id": "partial-alpha",
            "method": "partial_correlation",
            "outcome_ids": ["outcome-alpha"],
            "predictor_ids": ["predictor-alpha"],
            "covariate_ids": ["covariate-alpha"],
            "family_id": "family-alpha",
        },
        {
            "method_id": "regression-alpha",
            "method": "regression",
            "outcome_ids": ["outcome-alpha"],
            "predictor_ids": ["predictor-alpha"],
            "covariate_ids": ["covariate-alpha"],
            "family_id": "family-alpha",
        },
    ]


def _workflow_doc(
    *,
    backend: str = "records",
    methods: list[dict[str, object]] | None = None,
    missing_strategy: str = "listwise",
    nonfinite_strategy: str = "drop_rows",
    numeric_policy: str = "declare",
    source_path: str | None = None,
    source_format: str | None = None,
) -> dict[str, object]:
    method_rows = methods if methods is not None else _methods()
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
            {"variable_id": "covariate-alpha", "source_id": "source-alpha", "column_name": "covariate-alpha"},
            {"variable_id": "covariate-beta", "source_id": "source-alpha", "column_name": "covariate-beta"},
        ],
        "groupings": [
            {"variable_id": "group-alpha", "source_id": "source-alpha", "column_name": "group-alpha"}
        ],
        "missing_data_policy": {"strategy": missing_strategy},
        "nonfinite_policy": {"strategy": nonfinite_strategy},
        "methods": method_rows,
        "families": [{"family_id": "family-alpha", "method_ids": [str(method["method_id"]) for method in method_rows]}],
    }


def test_inline_adjusted_qc_requires_participants_without_requiring_finer_keys():
    doc = _workflow_doc(missing_strategy="allow")
    rows = _partial_rows()
    rows[0]["participant-id"] = None
    result = run_tabular_association_adjusted(doc, source_rows_by_id={"source-alpha": rows})
    summary = result.input_qc_summary_rows[0]
    assert summary["status"] == "error" and summary["missingness_error_count"] == 1
    assert any("participant-id" in error for error in summary["errors"])


def test_adjusted_qc_rejects_invalid_custom_key_regardless_of_duplicate_policy():
    doc = _workflow_doc()
    doc["duplicate_subject_policy"] = {"strategy": "allow", "key_columns": ["group-alpha"]}
    rows = _partial_rows()
    rows[0]["group-alpha"] = {"ambiguous": True}
    result = run_tabular_association_adjusted(doc, source_rows_by_id={"source-alpha": rows})
    assert result.input_qc_summary_rows[0]["load_status"] == "error"
    assert any("group-alpha" in message for message in result.errors)
    assert not result.valid


@pytest.mark.parametrize("index,key,value", [
    (0, "partial_spearman", True), (0, "group_by", "group-alpha"),
    (1, "model_type", "logistic"), (1, "model_family", "binomial"),
    (1, "link_function", "logit"), (1, "random_intercepts", ["group-alpha"]),
    (1, "random_slopes", ["group-alpha"]), (0, "formula_like", "y ~ x + (1|group)"),
    (0, "formula", "y ~ x + (1|group)"), (1, "model_formula", "y ~ x + (1|group)"),
    (1, "cluster_column", "group-alpha"), (0, "repeated_factor_columns", ["group-alpha"]),
    (0, "fixed_effect_terms", "none"), (1, "between_subject_factors", "false"),
    (1, "interactions", True), (1, "robust_se", True),
])
def test_unsupported_directives_apply_equally_in_metadata_and_at_method_level(index, key, value):
    method = _methods()[index]
    for options in ({key: value}, {"metadata": {key: value}}, {key: value, "metadata": {key: value}}):
        doc = _workflow_doc(methods=[{**method, **options}])
        plan = plan_tabular_association_adjusted(doc)
        result = run_tabular_association_adjusted(doc, source_rows_by_id={"source-alpha": _regression_rows()})
        assert not plan.pair_plan_rows[0]["executable"]
        assert result.result_rows[0]["status"] == "deferred"
        assert result.result_rows[0]["statistic_value"] is None
    inactive = "ols" if key == "model_type" else False
    for direct, nested in ((inactive, value), (value, inactive)):
        doc = _workflow_doc(methods=[{**method, key: direct, "metadata": {key: nested}}])
        plan = plan_tabular_association_adjusted(doc)
        result = run_tabular_association_adjusted(doc, source_rows_by_id={"source-alpha": _regression_rows()})
        assert not plan.valid and key in str(plan.errors)
        assert not result.valid and not result.result_rows


def test_method_family_selects_correction_but_metadata_family_selects_model():
    method = _methods()[1]
    method["family"] = method.pop("family_id")
    doc = _workflow_doc(methods=[method])
    for metadata in ({"model_label": "A"}, {"family": "gaussian", "link_function": "identity"}):
        method["metadata"] = metadata
        result = run_tabular_association_adjusted(doc, source_rows_by_id={"source-alpha": _regression_rows()})
        assert result.result_rows[0]["family_id"] == "family-alpha"
        assert result.result_rows[0]["statistic_value"] == pytest.approx(2)
    method["metadata"] = {"family": "binomial"}
    workflow = tabular_associations.parse_tabular_association_workflow_document(doc)
    plan = plan_tabular_association_adjusted(workflow)
    result = run_tabular_association_adjusted(workflow, source_rows_by_id={"source-alpha": _regression_rows()})
    assert plan.pair_plan_rows[0]["deferred"]
    assert result.result_rows[0]["statistic_value"] is None


def test_regression_must_not_use_the_pooled_slope_when_adjustment_requested():
    rows = [
        {"participant-id": str(i), "predictor-alpha": x, "outcome-alpha": y, "covariate-alpha": i // 3}
        for i, (x, y) in enumerate(zip([0, 1, 2, 4, 5, 6], [10, 8, 7, 14, 12, 11]))
    ]
    method = _methods()[1]
    args = {"source_rows_by_id": {"source-alpha": rows}}
    adjusted = run_tabular_association_adjusted(_workflow_doc(methods=[method]), **args)
    assert adjusted.result_rows[0]["statistic_value"] == pytest.approx(-1.5)
    method.pop("covariate_ids")
    pooled = run_tabular_association_adjusted(_workflow_doc(methods=[method]), **args)
    assert pooled.result_rows[0]["statistic_value"] == pytest.approx(18 / 28)
    options = {"adjustment_ids": ["covariate-alpha"]}
    for placement in (options, {"metadata": options}):
        doc = _workflow_doc(methods=[{**method, **placement}])
        plan = plan_tabular_association_adjusted(doc)
        result = run_tabular_association_adjusted(doc, **args)
        assert not plan.pair_plan_rows[0]["executable"]
        assert result.result_rows[0]["statistic_value"] is None
        assert "adjustment_ids" in str(result.result_rows[0]["warnings"])
    method.update(covariate_ids=["covariate-alpha"], adjustment_ids=["covariate-beta"])
    result = run_tabular_association_adjusted(_workflow_doc(methods=[method]), **args)
    assert result.result_rows[0]["statistic_value"] is None


def test_duplicate_methods_are_not_executable_in_adjusted_plans():
    plan = plan_tabular_association_adjusted(_workflow_doc(methods=_methods() * 2))
    assert not plan.valid and not any(pair["executable"] for pair in plan.pair_plan_rows)


def test_compatible_partial_and_linear_regression_options_remain_executable():
    doc = _workflow_doc()
    doc["methods"][0].update(partial=True)
    doc["methods"][1].update(
        model_type="ols", metadata={"model_type": "linear"}, adjusted=True, adjustment_ids="covariate-alpha"
    )
    result = run_tabular_association_adjusted(doc, source_rows_by_id={"source-alpha": _regression_rows()})
    assert len(result.result_rows) == 2 and all(row["statistic_value"] is not None for row in result.result_rows)


def test_nested_covariates_cannot_contradict_or_replace_model_variables():
    method = _methods()[1]
    method["metadata"] = {"covariates": "covariate-beta"}
    doc = _workflow_doc(methods=[method])
    result = run_tabular_association_adjusted(doc, source_rows_by_id={"source-alpha": _regression_rows()})
    assert not result.valid and "covariate" in str(result.errors)
    method["metadata"]["covariates"] = "covariate-alpha"
    result = run_tabular_association_adjusted(doc, source_rows_by_id={"source-alpha": _regression_rows()})
    assert result.result_rows[0]["statistic_value"] == pytest.approx(2)
    method.pop("covariate_ids")
    assert plan_tabular_association_adjusted(doc).pair_plan_rows[0]["deferred"]


def test_nested_grouping_ids_defer_adjusted_models():
    doc = _workflow_doc()
    for method in doc["methods"]:
        method["metadata"] = {"grouping_ids": "group-alpha"}
    plan = plan_tabular_association_adjusted(doc)
    assert all(pair["deferred"] for pair in plan.pair_plan_rows)


@pytest.mark.parametrize("target", ["outcome-alpha", "covariate-alpha", "covariate-beta"])
def test_scaling_applies_only_to_active_model_variables(target):
    doc = _workflow_doc()
    doc["methods"][1].update(model_type="OLS", metadata={"model_type": "ols", "label": "A"})
    doc["scaling_policy"] = {"method": "z_score", "variable_ids": target}
    workflow = tabular_associations.parse_tabular_association_workflow_document(doc)
    plan = plan_tabular_association_adjusted(workflow)
    result = run_tabular_association_adjusted(workflow, source_rows_by_id={"source-alpha": _regression_rows()})
    assert len(result.result_rows) == 2
    for pair, row in zip(plan.pair_plan_rows, result.result_rows):
        assert pair["executable"] == (target == "covariate-beta")
        assert (row["statistic_value"] is not None) == pair["executable"]
        if not pair["executable"]:
            assert "standardization" in str(pair["warnings"])


def _partial_rows() -> list[dict[str, object]]:
    return [
        {"participant-id": "participant-a", "outcome-alpha": "12", "predictor-alpha": "-4", "covariate-alpha": "0"},
        {"participant-id": "participant-b", "outcome-alpha": "12", "predictor-alpha": "-5", "covariate-alpha": "1"},
        {"participant-id": "participant-c", "outcome-alpha": "14", "predictor-alpha": "1", "covariate-alpha": "2"},
        {"participant-id": "participant-d", "outcome-alpha": "18", "predictor-alpha": "-1", "covariate-alpha": "3"},
        {"participant-id": "participant-e", "outcome-alpha": "24", "predictor-alpha": "4", "covariate-alpha": "4"},
    ]


def _regression_rows() -> list[dict[str, object]]:
    return [
        {"participant-id": "participant-a", "outcome-alpha": "3", "predictor-alpha": "1", "covariate-alpha": "0"},
        {"participant-id": "participant-b", "outcome-alpha": "4", "predictor-alpha": "0", "covariate-alpha": "1"},
        {"participant-id": "participant-c", "outcome-alpha": "11", "predictor-alpha": "2", "covariate-alpha": "2"},
        {"participant-id": "participant-d", "outcome-alpha": "12", "predictor-alpha": "1", "covariate-alpha": "3"},
        {"participant-id": "participant-e", "outcome-alpha": "19", "predictor-alpha": "3", "covariate-alpha": "4"},
    ]


def _result_row(payload: dict[str, object], *, method_id: str | None = None) -> dict[str, object]:
    rows = payload["result_rows"]  # type: ignore[index]
    if method_id is None:
        assert len(rows) == 1
        return rows[0]  # type: ignore[index]
    return next(row for row in rows if row["method_id"] == method_id)  # type: ignore[index]


def _provenance(payload: dict[str, object]) -> dict[str, object]:
    return {str(row["key"]): row["value"] for row in payload["provenance_rows"]}  # type: ignore[index]


@pytest.mark.parametrize("failure", ["duplicate", "missing", "invalid", "nonfinite", "supplied"])
def test_adjusted_errors_withhold_both_statistics(failure):
    doc = _workflow_doc(missing_strategy="error", numeric_policy="strict", nonfinite_strategy="error")
    rows = _partial_rows()
    qc = None
    if failure == "duplicate":
        rows[1]["participant-id"] = rows[0]["participant-id"]
    elif failure == "supplied":
        qc = {"valid": False, "status": "error"}
    else:
        rows[0]["covariate-alpha"] = {"missing": None, "invalid": "bad", "nonfinite": "inf"}[failure]
    result = run_tabular_association_adjusted(doc, source_rows_by_id={"source-alpha": rows}, qc_result=qc)
    assert not result.valid and result.errors
    if failure != "supplied":
        assert len(result.result_rows) == 2
    for row in (*result.result_rows, *result.adjusted_result_rows, *result.regression_result_rows):
        assert row["status"] == "error" and row["statistic_value"] is None
        assert row["n_used"] == (5 if failure == "duplicate" else 4)


@pytest.mark.parametrize("strategy", ["listwise", "pairwise", "drop_rows"])
def test_required_measurements_block_only_the_models_using_them(strategy):
    doc = _workflow_doc(missing_strategy=strategy)
    doc["methods"][0]["outcome_ids"] = ["outcome-beta"]
    rows = _regression_rows()
    for index, row in enumerate(rows):
        row["outcome-beta"] = index if index else None
    result = run_tabular_association_adjusted(doc, source_rows_by_id={"source-alpha": rows})
    failed, valid = result.result_rows
    assert not result.valid and failed["statistic_value"] is None
    assert failed["n_used"] == len(rows) - 1
    assert result.computation_qc_rows[0]["code"] == "required_missing_values"
    assert valid["status"] == "ok" and valid["n_used"] == len(rows)
    assert valid["statistic_value"] == pytest.approx(2.0)


def test_strict_numeric_key_bounds_prevent_adjusted_estimates():
    doc = _workflow_doc(numeric_policy="strict")
    schema = doc["sources"][0]["schema"]
    schema["columns"][0].update(value_type="numeric", metadata={"min_value": 1})
    rows = [dict(row, **{"participant-id": i}) for i, row in enumerate(_partial_rows())]
    result = run_tabular_association_adjusted(doc, source_rows_by_id={"source-alpha": rows})
    assert not result.valid and result.input_qc_summary_rows[0]["numeric_error_count"] == 1
    assert all(row["statistic_value"] is None for row in result.result_rows)


def test_valid_partial_association_from_in_memory_rows_has_known_value_and_propagation() -> None:
    methods = [_methods()[0]]
    before_modules = set(sys.modules)

    result = run_tabular_association_adjusted(
        _workflow_doc(backend="pandas", methods=methods),
        source_rows_by_id={"source-alpha": _partial_rows()},
    )
    payload = result.to_dict()
    imported_during_run = set(sys.modules) - before_modules
    row = _result_row(payload)
    provenance = _provenance(payload)

    assert payload["executed"] is True
    assert payload["plan_only"] is False
    assert payload["will_write"] is False
    assert payload["output_written"] is False
    assert row["method_kind"] == "partial_correlation"
    assert row["statistic_name"] == "partial_r"
    assert row["statistic_value"] == pytest.approx(2.0 / 7.0)
    assert row["n_total"] == 5
    assert row["n_used"] == 5
    assert row["family_id"] == "family-alpha"
    assert row["source_id"] == "source-alpha"
    assert row["outcome_id"] == "outcome-alpha"
    assert row["outcome_column"] == "outcome-alpha"
    assert row["predictor_id"] == "predictor-alpha"
    assert row["predictor_column"] == "predictor-alpha"
    assert row["covariate_ids"] == ["covariate-alpha"]
    assert row["covariate_columns"] == ["covariate-alpha"]
    assert row["covariate_count"] == 1
    assert provenance["requested_backend"] == "pandas"
    assert provenance["runtime_backend"] == "records"
    assert provenance["adjusted_regression_method_count"] == 1
    assert "pandas" not in imported_during_run
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_valid_regression_association_from_in_memory_rows_has_known_primary_coefficient() -> None:
    methods = [_methods()[1]]

    payload = run_tabular_association_adjusted(
        _workflow_doc(methods=methods),
        source_rows_by_id={"source-alpha": _regression_rows()},
    ).to_dict()
    row = _result_row(payload)

    assert row["method_kind"] == "regression"
    assert row["statistic_name"] == "regression_coefficient"
    assert row["statistic_value"] == pytest.approx(2.0)
    assert row["model_parameter_count"] == 3
    assert row["residual_degrees_of_freedom"] == 2
    assert row["covariate_ids"] == ["covariate-alpha"]
    assert row["covariate_columns"] == ["covariate-alpha"]


def test_multiple_declarations_expand_plans_and_preserve_family_source_variable_and_covariate_columns() -> None:
    methods = [
        {"method_id": "partial-alpha", "method": "partial_correlation", "family_id": "family-alpha"},
        {"method_id": "regression-alpha", "method": "regression", "family_id": "family-alpha"},
    ]

    plan_payload = plan_tabular_association_adjusted(_workflow_doc(methods=methods)).to_dict()
    partial_rows = [row for row in plan_payload["pair_plan_rows"] if row["method_id"] == "partial-alpha"]
    regression_rows = [row for row in plan_payload["pair_plan_rows"] if row["method_id"] == "regression-alpha"]

    assert plan_payload["executed"] is False
    assert plan_payload["plan_only"] is True
    assert len(partial_rows) == 4
    assert len(regression_rows) == 4
    assert all(row["covariate_ids"] == ["covariate-alpha", "covariate-beta"] for row in partial_rows)
    assert all(row["covariate_columns"] == ["covariate-alpha", "covariate-beta"] for row in partial_rows)
    assert all(row["covariate_count"] == 0 for row in regression_rows)
    assert all(row["family_id"] == "family-alpha" for row in plan_payload["pair_plan_rows"])
    assert all(row["source_id"] == "source-alpha" for row in plan_payload["pair_plan_rows"])
    assert {
        (row["outcome_id"], row["outcome_column"], row["predictor_id"], row["predictor_column"])
        for row in plan_payload["pair_plan_rows"]
    } >= {
        ("outcome-alpha", "outcome-alpha", "predictor-alpha", "predictor-alpha"),
        ("outcome-beta", "outcome-beta", "predictor-beta", "predictor-beta"),
    }


@pytest.mark.parametrize(
    ("missing_strategy", "expected_status", "expected_fragment"),
    [
        ("error", "error", "missing_data_policy_error"),
        ("listwise", "warning", "missing_data_policy_deferred"),
        ("allow", "warning", "missing_values_allowed"),
    ],
)
def test_listwise_missing_value_counts_and_policy_status(
    missing_strategy: str,
    expected_status: str,
    expected_fragment: str,
) -> None:
    methods = [_methods()[0]]
    rows = [
        {"participant-id": "participant-a", "outcome-alpha": "12", "predictor-alpha": "-4", "covariate-alpha": "0"},
        {"participant-id": "participant-b", "outcome-alpha": "", "predictor-alpha": "-5", "covariate-alpha": "1"},
        {"participant-id": "participant-c", "outcome-alpha": "14", "predictor-alpha": None, "covariate-alpha": "2"},
        {"participant-id": "participant-d", "outcome-alpha": "18", "predictor-alpha": "-1", "covariate-alpha": ""},
        {"participant-id": "participant-e", "outcome-alpha": "24", "predictor-alpha": "4", "covariate-alpha": "4"},
        {"participant-id": "participant-f", "outcome-alpha": "29", "predictor-alpha": "5", "covariate-alpha": "5"},
    ]

    doc = _workflow_doc(methods=methods, missing_strategy=missing_strategy)
    if missing_strategy == "listwise":
        for column in doc["sources"][0]["schema"]["columns"]:
            if column["role"] in ("outcome", "predictor", "covariate"):
                column["required"] = False
    payload = run_tabular_association_adjusted(
        doc,
        source_rows_by_id={"source-alpha": rows},
    ).to_dict()
    row = _result_row(payload)
    messages = " ".join(row["warnings"] + row["errors"])  # type: ignore[operator]

    assert row["n_total"] == 6
    assert row["n_used"] == 3
    assert row["n_missing_outcome"] == 1
    assert row["n_missing_predictor"] == 1
    assert row["n_missing_covariates"] == 1
    assert row["n_missing_listwise"] == 3
    assert row["status"] == expected_status
    assert (row["statistic_value"] is None) == (expected_status == "error")
    assert expected_fragment in messages


def test_nonfinite_invalid_and_bool_numeric_counts_are_reported_without_raw_nonfinite_output() -> None:
    methods = [_methods()[1]]
    rows = [
        {"participant-id": "participant-a", "outcome-alpha": "3", "predictor-alpha": "1", "covariate-alpha": "0"},
        {"participant-id": "participant-b", "outcome-alpha": "4", "predictor-alpha": "0", "covariate-alpha": "1"},
        {"participant-id": "participant-h", "outcome-alpha": "11", "predictor-alpha": "2", "covariate-alpha": "2"},
        {"participant-id": "participant-c", "outcome-alpha": float("nan"), "predictor-alpha": "2", "covariate-alpha": "2"},
        {"participant-id": "participant-d", "outcome-alpha": "12", "predictor-alpha": "inf", "covariate-alpha": "3"},
        {"participant-id": "participant-e", "outcome-alpha": "nan", "predictor-alpha": "-infinity", "covariate-alpha": "4"},
        {"participant-id": "participant-f", "outcome-alpha": "13", "predictor-alpha": "bad-value", "covariate-alpha": "5"},
        {"participant-id": "participant-g", "outcome-alpha": "14", "predictor-alpha": True, "covariate-alpha": "6"},
    ]

    payload = run_tabular_association_adjusted(
        _workflow_doc(methods=methods),
        source_rows_by_id={"source-alpha": rows},
    ).to_dict()
    row = _result_row(payload)

    assert row["n_total"] == 8
    assert row["n_used"] == 3
    assert row["n_nonfinite"] == 4
    assert row["n_invalid_numeric"] == 6
    assert row["n_bool_numeric"] == 1
    assert row["status"] == "warning"
    json.dumps(payload, sort_keys=True, allow_nan=False)


@pytest.mark.parametrize("xs, ys, expected", [
    ([1e-300, -1e-300, 0, 0], [-1, 1, 0, 0], -1),
    ([1, -1, 0, 0], [1e-300, -1e-300, 1e308, -1e308], "scaling_precision_loss"),
    ([1e308, 1e308, 0, 0], [-1, 1, 0, 0], "zero_residual_variance_outcome"),
])
def test_partial_correlation_binary64_limits(xs, ys, expected):
    rows = [{"participant-id": i, "outcome-alpha": x, "predictor-alpha": y, "covariate-alpha": i // 2}
            for i, (x, y) in enumerate(zip(xs, ys, strict=True))]
    result = run_tabular_association_adjusted(
        _workflow_doc(methods=_methods()[:1]), source_rows_by_id={"source-alpha": rows},
    )
    row, qc = result.result_rows[0], result.computation_qc_rows[0]
    assert row["n_used"] == qc["n_used"] == 4
    if isinstance(expected, str):
        assert row["status"] == "error" and row["statistic_value"] is None
        assert qc["code"] == expected
    else:
        assert result.valid and row["statistic_value"] == expected
    json.dumps(result.to_dict(), allow_nan=False)


def _adjusted(rows, methods=None):
    return run_tabular_association_adjusted(
        _workflow_doc(methods=methods), source_rows_by_id={"source-alpha": rows},
    )


@pytest.mark.parametrize("t", [2.0**-60, -2.0**-100])
def test_small_adjusted_contrast_is_resolved_in_input_units(t):
    rows = [{"participant-id": i, "predictor-alpha": x, "covariate-alpha": z, "outcome-alpha": y}
            for i, (x, z, y) in enumerate(zip([t, -t, t, -t], [1, -1, -1, 1], [1, 1, t, -t], strict=True))]
    row = _adjusted(rows, _methods()[1:]).result_rows[0]
    assert row["statistic_value"] == .5
    assert row["residual_degrees_of_freedom"] == 1


@pytest.mark.parametrize("slope", [0, 2**-42, 2])
def test_zero_primary_slope_with_correlated_controls(slope):
    errors = [1, -2, 0, 2, -1]
    rows = [{"participant-id": i, "predictor-alpha": i%2, "covariate-alpha": i,
             "covariate-beta": i*i, "outcome-alpha": 1 + 3*i + slope*i*i + e}
            for i, e in enumerate(errors)]
    method = _methods()[1]
    method["covariate_ids"].append("covariate-beta")
    result = _adjusted(rows, [method])
    assert result.result_rows[0]["statistic_value"] == 0
    assert result.computation_qc_rows[0]["residual_degrees_of_freedom"] == 1


@pytest.mark.parametrize("extreme_primary", [True, False])
def test_only_the_requested_slope_must_fit_in_binary64(extreme_primary):
    rows = []
    for index in range(8):
        i, j, k = (1 if index & mask else -1 for mask in (4, 2, 1))
        x, z = i * 2.0**-512, j
        rows.append({"participant-id": index, "predictor-alpha": x if extreme_primary else z,
                     "covariate-alpha": z if extreme_primary else x, "covariate-beta": k,
                     "outcome-alpha": (i+j+k) * 2.0**512})
    method = _methods()[1]
    method["covariate_ids"].append("covariate-beta")
    result = _adjusted(rows, [method])
    row = result.result_rows[0]
    if extreme_primary:
        assert row["statistic_value"] is None and row["residual_degrees_of_freedom"] is None
        assert "rescale" in " ".join(row["errors"])
    else:
        assert row["statistic_value"] == pytest.approx(2.0**512)
        assert row["residual_degrees_of_freedom"] == 4


def test_only_reported_primary_coefficient_must_resolve(monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(np.linalg, "solve", lambda r, rhs: np.zeros_like(rhs))
    t = 2.0**-900
    rows = [{"participant-id": i, "predictor-alpha": z, "covariate-alpha": x,
             "covariate-beta": 1 if i < 4 else -1, "outcome-alpha": y}
            for i, (x, z, y) in enumerate(zip([t, -t]*4, [2, -2, 0, 0]*2, [3, -1, t, -t]*2, strict=True))]
    method = _methods()[1]
    method["covariate_ids"].append("covariate-beta")
    result = _adjusted(rows, [method])
    assert result.result_rows[0]["statistic_value"] == pytest.approx(1)
    for row in rows:
        row["predictor-alpha"], row["covariate-alpha"] = row["covariate-alpha"], row["predictor-alpha"]
    result = _adjusted(rows, [method])
    assert result.result_rows[0]["statistic_value"] is None
    assert result.result_rows[0]["residual_degrees_of_freedom"] is None
    assert result.computation_qc_rows[0]["code"] == "unstable_coefficients"


@pytest.mark.parametrize("role", ["predictors", "covariates", "aliased_controls"])
def test_adjusted_fits_require_distinct_measurement_columns(role):
    doc = _workflow_doc()
    if role == "aliased_controls":
        doc["covariates"][1]["column_name"] = "covariate-alpha"
        for method in doc["methods"]:
            method["covariate_ids"].append("covariate-beta")
    else:
        doc[role][0]["column_name"] = "outcome-alpha"
    plan = plan_tabular_association_adjusted(doc)
    assert all(pair["code"] == "duplicate_adjusted_columns" for pair in plan.pair_plan_rows)
    result = run_tabular_association_adjusted(doc, source_rows_by_id={"source-alpha": _regression_rows()})
    assert [r["statistic_value"] for r in result.result_rows] == [None, None]
    assert all(r["status"] == "deferred" for r in result.result_rows)


def test_identical_values_in_distinct_columns_are_allowed():
    rows = _regression_rows()
    for row in rows:
        row["outcome-alpha"] = row["predictor-alpha"]
    result = _adjusted(rows)
    assert [item["statistic_value"] for item in result.result_rows] == pytest.approx([1, 1])


def test_shifted_covariates_keep_weak_signal_in_both_fits():
    rows = []
    for i in range(16):
        z, u, v = (1 if i & bit else -1 for bit in (1, 2, 4))
        rows.append({"participant-id": i, "covariate-alpha": 2**28 + z,
                     "predictor-alpha": 5 + 2*z + u, "outcome-alpha": 7 - z + (u + 2*v)*2**-23})
    result = _adjusted(rows)
    partial, regression = result.result_rows
    assert partial["statistic_value"] == pytest.approx(1/math.sqrt(5), rel=2e-11)
    assert regression["statistic_value"] == pytest.approx(2**-23, abs=1e-13)
    assert regression["residual_degrees_of_freedom"] == 13
    assert _provenance(result.to_dict())["runtime_backend"] == "records"


@pytest.mark.parametrize("k, h, expected", [
    (22, 1, "ok"), (24, 2**-18, "warning"), (24, 2**-23, "error"),
    (22, 0, "error"), (28, 1, "error"), (2, 1, "ok"),
])
def test_partial_checks_both_residual_norms_and_scaled_condition(k, h, expected):
    method = _methods()[0]
    method["covariate_ids"].append("covariate-beta")
    rows = []
    for i in range(16):
        a, b, c, d = (1 if i & bit else -1 for bit in (1, 2, 4, 8))
        rows.append({"participant-id": i, "covariate-alpha": a, "covariate-beta": a + b*2**-k,
                     "predictor-alpha": b + h*c, "outcome-alpha": a - 2*b + h*(c + 2*d)})
    result = _adjusted(rows, [method])
    row, qc = result.result_rows[0], result.computation_qc_rows[0]
    assert row["status"] == qc["status"] == expected
    if expected == "error":
        assert row["statistic_value"] is None
        assert ("ill-conditioned" if k == 28 else "residual") in " ".join(qc["errors"])
    else:
        # Close to the roundoff threshold, tiny residuals have limited relative accuracy.
        assert row["statistic_value"] == pytest.approx(1/math.sqrt(5), abs=1e-4 if expected == "warning" else 1e-12)
        if expected == "warning":
            assert any("roundoff" in warning for warning in qc["warnings"])


def test_saturated_regression_and_one_dimensional_residuals_warn():
    result = _adjusted(_regression_rows()[:3])
    partial, regression = result.result_rows
    assert abs(partial["statistic_value"]) == pytest.approx(1)
    assert regression["statistic_value"] == pytest.approx(2)
    assert regression["residual_degrees_of_freedom"] == 0
    for row, qc, message in zip(result.result_rows, result.computation_qc_rows, ("one-dimensional", "variance"), strict=True):
        assert row["status"] == qc["status"] == "warning"
        assert message in " ".join(row["warnings"]) and message in " ".join(qc["warnings"])


@pytest.mark.parametrize("failure", ["missing", "convergence"])
def test_adjustment_needs_working_numerical_library(monkeypatch, failure):
    if failure == "missing":
        monkeypatch.setitem(sys.modules, "numpy", None)
    else:
        np = pytest.importorskip("numpy")

        def fail(*args, **kwargs):
            raise np.linalg.LinAlgError("raw backend message")

        monkeypatch.setattr(np.linalg, "lstsq", fail)
    result = _adjusted(_regression_rows())
    assert len(result.result_rows) == 2
    for row in result.result_rows:
        assert row["statistic_value"] is None and "NumPy" in " ".join(row["errors"])
    assert "raw backend message" not in json.dumps(result.to_dict())


@pytest.mark.parametrize("failure", ["singular", "too_few", "unloaded", "deferred"])
def test_withheld_regression_has_no_residual_df(failure):
    rows, method = _regression_rows(), _methods()[1]
    if failure == "singular":
        for row in rows:
            row["covariate-alpha"] = row["predictor-alpha"]
    if failure == "deferred":
        method.update(model_type="logistic")
    if failure == "unloaded":
        result = run_tabular_association_adjusted(_workflow_doc(methods=[method]))
    else:
        result = _adjusted(rows[:2] if failure == "too_few" else rows, [method])
    assert result.result_rows[0]["statistic_value"] is None
    for item in (result.result_rows[0], result.computation_qc_rows[0]):
        assert item["model_parameter_count"] == 3
        assert item["residual_degrees_of_freedom"] is None
        kind = RegressionAssociationResultRow if "statistic_value" in item else tabular_associations.AdjustedAssociationComputationQcRow
        assert kind(**item).to_tsv_row()["residual_degrees_of_freedom"] == ""


def test_partial_failure_modes_cover_too_few_singular_and_zero_residual_variance() -> None:
    methods = [_methods()[0]]
    too_few_payload = run_tabular_association_adjusted(
        _workflow_doc(methods=methods),
        source_rows_by_id={
            "source-alpha": [
                {"participant-id": "participant-a", "outcome-alpha": "1", "predictor-alpha": "2", "covariate-alpha": "3"}
            ]
        },
    ).to_dict()
    singular_payload = run_tabular_association_adjusted(
        _workflow_doc(methods=methods),
        source_rows_by_id={
            "source-alpha": [
                {"participant-id": "participant-a", "outcome-alpha": "1", "predictor-alpha": "2", "covariate-alpha": "1"},
                {"participant-id": "participant-b", "outcome-alpha": "2", "predictor-alpha": "3", "covariate-alpha": "1"},
                {"participant-id": "participant-c", "outcome-alpha": "3", "predictor-alpha": "5", "covariate-alpha": "1"},
            ]
        },
    ).to_dict()
    zero_outcome_payload = run_tabular_association_adjusted(
        _workflow_doc(methods=methods),
        source_rows_by_id={
            "source-alpha": [
                {"participant-id": "participant-a", "outcome-alpha": "0", "predictor-alpha": "0", "covariate-alpha": "0"},
                {"participant-id": "participant-b", "outcome-alpha": "1", "predictor-alpha": "2", "covariate-alpha": "1"},
                {"participant-id": "participant-c", "outcome-alpha": "2", "predictor-alpha": "1", "covariate-alpha": "2"},
                {"participant-id": "participant-d", "outcome-alpha": "3", "predictor-alpha": "3", "covariate-alpha": "3"},
            ]
        },
    ).to_dict()
    zero_predictor_payload = run_tabular_association_adjusted(
        _workflow_doc(methods=methods),
        source_rows_by_id={
            "source-alpha": [
                {"participant-id": "participant-a", "outcome-alpha": "0", "predictor-alpha": "0", "covariate-alpha": "0"},
                {"participant-id": "participant-b", "outcome-alpha": "2", "predictor-alpha": "1", "covariate-alpha": "1"},
                {"participant-id": "participant-c", "outcome-alpha": "1", "predictor-alpha": "2", "covariate-alpha": "2"},
                {"participant-id": "participant-d", "outcome-alpha": "3", "predictor-alpha": "3", "covariate-alpha": "3"},
            ]
        },
    ).to_dict()

    assert _result_row(too_few_payload)["statistic_value"] is None
    assert too_few_payload["computation_qc_rows"][0]["code"] == "too_few_valid_rows"
    assert _result_row(singular_payload)["statistic_value"] is None
    assert singular_payload["computation_qc_rows"][0]["code"] == "singular_covariate_design"
    assert _result_row(zero_outcome_payload)["statistic_value"] is None
    assert zero_outcome_payload["computation_qc_rows"][0]["code"] == "zero_residual_variance_outcome"
    assert _result_row(zero_predictor_payload)["statistic_value"] is None
    assert zero_predictor_payload["computation_qc_rows"][0]["code"] == "zero_residual_variance_predictor"


def test_regression_failure_modes_cover_too_few_singular_and_zero_variance() -> None:
    methods = [_methods()[1]]
    too_few_payload = run_tabular_association_adjusted(
        _workflow_doc(methods=methods),
        source_rows_by_id={
            "source-alpha": [
                {"participant-id": "participant-a", "outcome-alpha": "1", "predictor-alpha": "2", "covariate-alpha": "3"}
            ]
        },
    ).to_dict()
    singular_payload = run_tabular_association_adjusted(
        _workflow_doc(methods=methods),
        source_rows_by_id={
            "source-alpha": [
                {"participant-id": "participant-a", "outcome-alpha": "1", "predictor-alpha": "1", "covariate-alpha": "1"},
                {"participant-id": "participant-b", "outcome-alpha": "2", "predictor-alpha": "2", "covariate-alpha": "2"},
                {"participant-id": "participant-c", "outcome-alpha": "4", "predictor-alpha": "3", "covariate-alpha": "3"},
            ]
        },
    ).to_dict()
    zero_outcome_payload = run_tabular_association_adjusted(
        _workflow_doc(methods=methods),
        source_rows_by_id={
            "source-alpha": [
                {"participant-id": "participant-a", "outcome-alpha": "1", "predictor-alpha": "0", "covariate-alpha": "0"},
                {"participant-id": "participant-b", "outcome-alpha": "1", "predictor-alpha": "1", "covariate-alpha": "1"},
                {"participant-id": "participant-c", "outcome-alpha": "1", "predictor-alpha": "3", "covariate-alpha": "2"},
            ]
        },
    ).to_dict()
    zero_predictor_payload = run_tabular_association_adjusted(
        _workflow_doc(methods=methods),
        source_rows_by_id={
            "source-alpha": [
                {"participant-id": "participant-a", "outcome-alpha": "1", "predictor-alpha": "2", "covariate-alpha": "0"},
                {"participant-id": "participant-b", "outcome-alpha": "2", "predictor-alpha": "2", "covariate-alpha": "1"},
                {"participant-id": "participant-c", "outcome-alpha": "3", "predictor-alpha": "2", "covariate-alpha": "2"},
            ]
        },
    ).to_dict()

    assert _result_row(too_few_payload)["statistic_value"] is None
    assert too_few_payload["computation_qc_rows"][0]["code"] == "too_few_valid_rows"
    assert _result_row(singular_payload)["statistic_value"] is None
    assert singular_payload["computation_qc_rows"][0]["code"] == "singular_design_matrix"
    assert _result_row(zero_outcome_payload)["statistic_value"] is None
    assert zero_outcome_payload["computation_qc_rows"][0]["code"] == "zero_variance_outcome"
    assert _result_row(zero_predictor_payload)["statistic_value"] is None
    assert zero_predictor_payload["computation_qc_rows"][0]["code"] == "zero_variance_predictor"


def test_tsv_source_loading_path_is_supported_without_writing_outputs(tmp_path: Path) -> None:
    source_path = tmp_path / "source-alpha.tsv"
    source_path.write_text(
        "participant-id\toutcome-alpha\tpredictor-alpha\tcovariate-alpha\n"
        "participant-a\t3\t1\t0\n"
        "participant-b\t4\t0\t1\n"
        "participant-c\t11\t2\t2\n"
        "participant-d\t12\t1\t3\n"
        "participant-e\t19\t3\t4\n",
        encoding="utf-8",
    )
    methods = [_methods()[1]]

    payload = run_tabular_association_adjusted(
        _workflow_doc(methods=methods, source_path=str(source_path), source_format="tsv"),
        source_inventory_specs=[{"source_id": "source-alpha", "path": str(source_path), "source_format": "tsv"}],
    ).to_dict()

    assert _result_row(payload)["statistic_value"] == pytest.approx(2.0)
    assert payload["source_load_rows"][0]["load_status"] == "loaded"
    assert payload["will_write"] is False
    assert payload["output_written"] is False
    assert source_path.exists()


def test_repeated_inventory_specs_prevent_adjusted_statistics() -> None:
    result = run_tabular_association_adjusted(
        _workflow_doc(methods=[_methods()[0]]),
        source_rows_by_id={"source-alpha": _partial_rows()},
        source_inventory_specs=[{"source": "source-alpha"}, {"source_id": "source-alpha"}],
    )
    assert not result.valid and result.errors and not result.source_load_rows and not result.result_rows


def test_duplicate_covariate_header_prevents_adjusted_statistics(tmp_path: Path) -> None:
    path = tmp_path / "source.tsv"
    path.write_text(
        "outcome-alpha\tpredictor-alpha\tcovariate-alpha\tcovariate-alpha\n"
        "12\t-4\t9\t0\n12\t-5\t8\t1\n14\t1\t7\t2\n18\t-1\t6\t3\n24\t4\t5\t4\n",
        encoding="utf-8",
    )
    payload = run_tabular_association_adjusted(
        _workflow_doc(methods=[_methods()[0]], source_path=str(path))
    ).to_dict()
    assert payload["source_load_rows"][0]["load_status"] == "error"
    assert not payload["valid"] and _result_row(payload)["statistic_value"] is None


def test_deferred_cross_source_and_unsupported_adjusted_regression_behavior() -> None:
    methods = [
        {
            "method_id": "partial-alpha",
            "method": "partial_correlation",
            "outcome_ids": ["outcome-beta"],
            "predictor_ids": ["predictor-alpha"],
            "covariate_ids": ["covariate-alpha"],
        },
        {
            "method_id": "partial-rank-alpha",
            "method": "partial_correlation",
            "outcome_ids": ["outcome-alpha"],
            "predictor_ids": ["predictor-alpha"],
            "covariate_ids": ["covariate-alpha"],
            "metadata": {"partial_spearman": True},
        },
        {
            "method_id": "regression-group-alpha",
            "method": "regression",
            "outcome_ids": ["outcome-alpha"],
            "predictor_ids": ["predictor-alpha"],
            "grouping_ids": ["group-alpha"],
            "metadata": {"interaction": True, "model_type": "generalized-alpha"},
        },
    ]
    doc = _workflow_doc(methods=methods)
    doc["sources"] = [doc["sources"][0], _source_beta()]  # type: ignore[index]
    doc["outcomes"] = [
        {"variable_id": "outcome-alpha", "source_id": "source-alpha", "column_name": "outcome-alpha"},
        {"variable_id": "outcome-beta", "source_id": "source-beta", "column_name": "outcome-beta"},
    ]

    plan_payload = plan_tabular_association_adjusted(doc).to_dict()
    run_payload = run_tabular_association_adjusted(
        doc,
        source_rows_by_id={
            "source-alpha": _partial_rows(),
            "source-beta": [{"participant-id": "participant-a", "outcome-beta": "1", "covariate-beta": "2"}],
        },
    ).to_dict()
    warning_text = " ".join(" ".join(row["warnings"]) for row in plan_payload["pair_plan_rows"])

    assert "cross_source_adjusted_association_deferred" in {row["code"] for row in plan_payload["pair_plan_rows"]}
    assert "rank_adjusted_association_deferred" in warning_text
    assert "grouped_adjusted_association_deferred" in warning_text
    assert "interaction_model_deferred" in warning_text
    assert "unsupported_regression_model_deferred" in warning_text
    assert all(row["status"] == "deferred" for row in run_payload["result_rows"])
    assert all(row["statistic_value"] is None for row in run_payload["result_rows"])


def test_result_rows_are_json_safe_tsv_safe_omit_future_statistics_and_write_nothing(tmp_path: Path) -> None:
    declared_path = tmp_path / "declared-source-alpha.tsv"
    payload = run_tabular_association_adjusted(
        _workflow_doc(methods=[_methods()[1]], source_path=str(declared_path), source_format="tsv"),
        source_rows_by_id={"source-alpha": _regression_rows()},
        qc_result={"workflow_id": "workflow-alpha", "status": "ok"},
    ).to_dict()
    row = _result_row(payload)
    provenance = _provenance(payload)
    forbidden_fields = {
        "p_value",
        "q_value",
        "ci_low",
        "ci_high",
        "confidence_interval",
        "fdr",
        "standard_error",
        "r_squared",
        "bootstrap",
        "permutation",
        "mixed_model",
        "diagnostic",
        "regression_slope",
        "regression_intercept",
        "model_fit",
    }
    tsv_row = RegressionAssociationResultRow(
        workflow_id="workflow-alpha",
        pair_id="regression-alpha::outcome-alpha::predictor-alpha",
        method_id="regression-alpha",
        method_kind="regression",
        method_name="regression",
        family_id="family-alpha",
        source_id="source-alpha",
        outcome_id="outcome-alpha",
        outcome_source_id="source-alpha",
        outcome_column="outcome-alpha",
        predictor_id="predictor-alpha",
        predictor_source_id="source-alpha",
        predictor_column="predictor-alpha",
        covariate_ids=("covariate-alpha",),
        covariate_columns=("covariate-alpha",),
        covariate_count=1,
        model_parameter_count=3,
        residual_degrees_of_freedom=2,
        n_total=5,
        n_used=5,
        n_missing_outcome=0,
        n_missing_predictor=0,
        n_missing_covariates=0,
        n_missing_listwise=0,
        n_nonfinite=0,
        n_invalid_numeric=0,
        n_bool_numeric=0,
        statistic_name="regression_coefficient",
        statistic_value=2.0,
    ).to_tsv_row()

    json.dumps(payload, sort_keys=True, allow_nan=False)
    assert forbidden_fields.isdisjoint(row)
    assert all(forbidden_fields.isdisjoint(result_row) for result_row in payload["result_rows"])
    assert all(isinstance(value, str) for value in tsv_row.values())
    assert tsv_row["executed"] == "true"
    assert tsv_row["output_written"] == "false"
    assert payload["will_write"] is False
    assert payload["output_written"] is False
    assert provenance["qc_mode"] == "supplied"
    assert provenance["output_paths_written"] == []
    assert provenance["no_output_paths_written"] is True
    assert not declared_path.exists()


def test_tabular_association_adjusted_has_no_forbidden_imports_or_study_specific_constants() -> None:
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


def test_repeated_school_observations_use_complete_model_rows():
    doc = _workflow_doc()
    doc["duplicate_subject_policy"] = {"key_columns": ["participant-id", "term"]}
    rows = [{**row, "participant-id": f"school-{i}", "term": term}
            for i, row in enumerate(_partial_rows()) for term in ("fall", "spring")]
    rows[0]["covariate-alpha"] = None
    result = run_tabular_association_adjusted(doc, source_rows_by_id={"source-alpha": rows})
    assert result.valid and len(result.result_rows) == 2
    for row in result.result_rows:
        assert row["n_total"] == 10 and row["n_used"] == 9
        assert row["participant_count"] == 5 and row["repeated_observation_count"] == 4
        assert row["weighting"] == "observation" and row["independence_assessed"] is False
        assert "repeated_observations" in str(row["warnings"]) and row["statistic_value"] is not None
