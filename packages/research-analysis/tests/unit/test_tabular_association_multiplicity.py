from __future__ import annotations

import ast
from fractions import Fraction
import json
import math
import re
import sys
from pathlib import Path

import pytest

import research_platform.analysis.tabular_associations as tabular_associations
from research_platform.analysis.tabular_associations import (
    AssociationMultiplicityResultRow,
    plan_tabular_association_multiplicity,
    run_tabular_association_multiplicity,
)


def _source_alpha(backend: str = "records") -> dict[str, object]:
    return {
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
        },
    }


def _methods() -> list[dict[str, object]]:
    return [
        {
            "method_id": "method-alpha",
            "method": "pearson",
            "outcome_ids": ["outcome-alpha", "outcome-beta"],
            "predictor_ids": ["predictor-alpha", "predictor-beta"],
            "family_id": "family-alpha",
        },
        {
            "method_id": "method-beta",
            "method": "regression",
            "outcome_ids": ["outcome-beta"],
            "predictor_ids": ["predictor-beta"],
            "covariate_ids": ["covariate-beta"],
            "family_id": "family-beta",
        },
    ]


def _workflow_doc(
    *,
    backend: str = "records",
    families: list[dict[str, object]] | None = None,
    multiple_testing: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    return {
        "workflow_id": "workflow-alpha",
        "backend": backend,
        "sources": [_source_alpha(backend=backend)],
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
        "methods": _methods(),
        "families": families
        if families is not None
        else [
            {"family_id": "family-alpha", "method_ids": ["method-alpha"]},
            {"family_id": "family-beta", "method_ids": ["method-beta"]},
        ],
        "multiple_testing": multiple_testing
        if multiple_testing is not None
        else [
            {"family_id": "family-alpha", "method": "benjamini_hochberg"},
            {"family_id": "family-beta", "method": "fdr_bh"},
        ],
    }


@pytest.mark.parametrize("section,alias,value", [
    ("families", "id", "family-beta"), ("families", "method_id", "method-beta"),
    ("multiple_testing", "id", "family-beta"), ("multiple_testing", "correction", "none"),
])
def test_competing_family_declarations_block_correction(section, alias, value):
    doc = _workflow_doc()
    doc[section][0][alias] = value
    rows = [
        {"pair_id": name, "method_id": "method-alpha", "family_id": "family-alpha", "p_value": p}
        for name, p in (("A", 0.01), ("B", 0.8))
    ]
    plan = plan_tabular_association_multiplicity(doc)
    result = run_tabular_association_multiplicity(doc, result_rows=rows)
    assert not plan.valid and alias in str(plan.errors)
    assert not result.valid and not result.result_rows


@pytest.mark.parametrize("section,code", [
    ("multiple_testing", "duplicate_multiple_testing_family_id"),
    ("methods", "duplicate_method_id"),
    ("families", "duplicate_family_id"),
    ("member", "unknown_family_method"),
])
def test_invalid_workflow_cannot_plan_or_adjust_any_family(section, code):
    doc = _workflow_doc()
    if section == "member":
        doc["families"][0]["method_ids"].append("absent")
    else:
        duplicate = dict(doc[section][0])
        if section == "multiple_testing":
            duplicate["method"] = "none"
        doc[section].append(duplicate)
    rows = [{"pair_id": "A", "method_id": "method-alpha", "family_id": "family-alpha", "p_value": 0.01}]
    for _ in range(2):
        plan = plan_tabular_association_multiplicity(doc)
        result = run_tabular_association_multiplicity(doc, result_rows=rows)
        for payload in (plan, result):
            assert not payload.valid and code in {row["code"] for row in payload.workflow_validation_rows}
            assert not any(row["executable"] for row in payload.family_plan_rows)
        assert not result.result_rows
        assert _provenance(result.to_dict())["adjusted_row_count"] == 0
        if section != "member":
            doc[section].reverse()


def test_workflow_testing_aliases_compare_bh_meaning_while_retaining_spelling():
    doc = _workflow_doc()
    doc["fdr_families"] = [
        {"family_id": "family-alpha", "correction": "fdr_bh"},
        {"family_id": "family-beta", "correction": "benjamini_hochberg"},
    ]
    plan = plan_tabular_association_multiplicity(doc)
    assert plan.valid, plan.errors
    assert [row["multiple_testing_method"] for row in plan.family_plan_rows] == ["benjamini_hochberg", "fdr_bh"]
    doc["fdr_families"][0]["correction"] = "none"
    assert not plan_tabular_association_multiplicity(doc).valid


def test_known_method_cannot_enter_a_family_that_lists_only_other_methods():
    doc = _workflow_doc()
    doc["methods"][0].update(outcome_ids=["outcome-alpha"], predictor_ids=["predictor-alpha"])
    doc["methods"].append({"method_id": "outside", "method": "pearson",
                           "outcome_ids": ["outcome-beta"], "predictor_ids": ["predictor-beta"]})
    rows = [
        {"pair_id": "A", "method_id": "method-alpha", "family_id": "family-alpha", "p_value": 0.04},
        {"pair_id": "B", "method_id": "outside", "family_id": "family-alpha", "p_value": 0.9},
    ]
    for row, name in zip(rows, ("alpha", "beta")):
        row.update(outcome_id=f"outcome-{name}", predictor_id=f"predictor-{name}")
    for check in (plan_tabular_association_multiplicity, run_tabular_association_multiplicity):
        rejected = check(doc, result_rows=rows)
        assert not rejected.valid and "family" in str(rejected.errors)
    doc["methods"][-1]["family_id"] = "family-alpha"
    assert not plan_tabular_association_multiplicity(doc).valid
    doc["families"][0]["method_ids"] = []
    assert run_tabular_association_multiplicity(doc, result_rows=rows).valid
    for family in doc["families"]:
        family["method_ids"].append("outside")
    doc["families"][0]["method_ids"].append("method-alpha")
    del rows[1]["family_id"]
    result = run_tabular_association_multiplicity(doc, result_rows=rows)
    assert [row["q_value"] for row in result.result_rows] == [0.08, 0.9]


def _external_families():
    doc = _workflow_doc(families=[])
    doc["methods"] = []
    return doc


def test_correction_receipts_cannot_be_reused_as_uncorrected_hypotheses():
    doc = _external_families()
    rows = [
        {"pair_id": label, "family_id": "family-alpha", "p_value": p, "q_value": 0.6}
        for label, p in (("A", 0.01), ("B", 0.8))
    ]
    receipts = run_tabular_association_multiplicity(doc, result_rows=rows).result_rows
    assert receipts[0]["q_value"] == 0.02
    for evidence in (receipts, json.loads(json.dumps(receipts[:1])),
                     [rows[0] | {"n_adjusted": 2}], [rows[0] | {"code": "benjamini_hochberg_adjusted"}]):
        for check in (plan_tabular_association_multiplicity, run_tabular_association_multiplicity):
            result = check(doc, result_rows=evidence)
            assert not result.valid and "uncorrected" in str(result.errors)


def test_testing_only_families_remain_usable_with_workflow_warnings():
    doc = _workflow_doc(families=[])
    doc["methods"] = []
    rows = [{"pair_id": "A", "family_id": "family-alpha", "p_value": 0.01}]
    result = run_tabular_association_multiplicity(doc, result_rows=rows)
    assert result.valid and result.warnings
    assert result.result_rows[0]["q_value"] == 0.01


def _provenance(payload: dict[str, object]) -> dict[str, object]:
    return {str(row["key"]): row["value"] for row in payload["provenance_rows"]}  # type: ignore[index]


def _q_values(payload: dict[str, object]) -> list[object]:
    return [row["q_value"] for row in payload["result_rows"]]  # type: ignore[index]


@pytest.mark.parametrize("probabilities", [
    [math.ulp(0.0)],
    [0.7] * 3,
    [0.2, 0.0, 0.7, math.ulp(0.0), 1.0, 0.2, 0.7],
])
def test_bh_matches_exact_minimum_in_input_order(probabilities: list[float]) -> None:
    # A tied value contributes its smallest ratio at the last rank of the tie.
    ratios = {
        p: Fraction(p) * len(probabilities) / sum(x <= p for x in probabilities)
        for p in probabilities
    }
    for values in (probabilities, probabilities[::-1]):
        rows = [
            {"result_row_id": f"r{i}", "family_id": "family-alpha", "p_value": p}
            for i, p in enumerate(values)
        ]
        result = run_tabular_association_multiplicity(_external_families(), result_rows=rows)
        assert result.valid, result.errors
        assert "supplied_family_only" in str(result.warnings)
        expected = [float(min(ratio for x, ratio in ratios.items() if x >= p)) for p in values]
        assert [row["q_value"] for row in result.result_rows] == expected


def test_benjamini_hochberg_q_values_and_metadata_propagation_without_mutating_rows() -> None:
    rows = [
        {
            "workflow_id": "workflow-alpha",
            "result_row_id": "result-alpha",
            "multiple_testing_family_id": "family-alpha",
            "method_id": "method-alpha",
            "method_kind": "partial_correlation",
            "method_name": "partial_correlation",
            "source_id": "source-alpha",
            "outcome_id": "outcome-alpha",
            "predictor_id": "predictor-alpha",
            "covariate_ids": ["covariate-alpha"],
            "statistic_name": "r",
            "statistic_value": 0.10,
            "p_value": 0.01,
        },
        {
            "workflow_id": "workflow-alpha",
            "result_row_id": "result-beta",
            "comparison_family_id": "family-alpha",
            "method_id": "method-alpha",
            "source_id": "source-alpha",
            "outcome_id": "outcome-alpha",
            "predictor_id": "predictor-beta",
            "covariate_ids": ["covariate-alpha"],
            "statistic_name": "r",
            "statistic_value": 0.20,
            "p_value": 0.04,
        },
        {
            "workflow_id": "workflow-alpha",
            "result_row_id": "result-gamma",
            "family_id": "family-alpha",
            "method_id": "method-alpha",
            "source_id": "source-alpha",
            "outcome_id": "outcome-beta",
            "predictor_id": "predictor-alpha",
            "covariate_ids": ["covariate-alpha"],
            "statistic_name": "r",
            "statistic_value": 0.30,
            "p_value": "0.03",
        },
        {
            "workflow_id": "workflow-alpha",
            "result_row_id": "result-delta",
            "method_id": "method-alpha",
            "source_id": "source-alpha",
            "outcome_id": "outcome-beta",
            "predictor_id": "predictor-beta",
            "covariate_ids": ["covariate-alpha"],
            "statistic_name": "r",
            "statistic_value": 0.40,
            "p_value": 0.20,
        },
    ]
    doc = _workflow_doc(backend="pandas")
    doc["methods"][0].update(method="partial_correlation", covariate_ids=["covariate-alpha"])
    original_rows = [dict(row) for row in rows]
    before_modules = set(sys.modules)

    payload = run_tabular_association_multiplicity(
        doc,
        result_rows=rows,
    ).to_dict()
    imported_during_run = set(sys.modules) - before_modules
    first_row = payload["result_rows"][0]
    provenance = _provenance(payload)

    assert payload["executed"] is True
    assert payload["plan_only"] is False
    assert payload["will_write"] is False
    assert payload["output_written"] is False
    assert payload["status"] == "ok"
    assert _q_values(payload) == pytest.approx([0.04, 0.05333333333333334, 0.05333333333333334, 0.20])
    assert first_row["workflow_id"] == "workflow-alpha"
    assert first_row["family_id"] == "family-alpha"
    assert first_row["multiple_testing_method"] == "benjamini_hochberg"
    assert first_row["correction_method"] == "benjamini_hochberg"
    assert first_row["result_row_id"] == "result-alpha"
    assert first_row["input_row_index"] == 0
    assert first_row["method_id"] == "method-alpha"
    assert first_row["method_kind"] == "partial_correlation"
    assert first_row["method_name"] == "partial_correlation"
    assert first_row["source_id"] == "source-alpha"
    assert first_row["outcome_id"] == "outcome-alpha"
    assert first_row["predictor_id"] == "predictor-alpha"
    assert first_row["covariate_ids"] == ["covariate-alpha"]
    assert first_row["statistic_name"] == "r"
    assert first_row["statistic_value"] == pytest.approx(0.10)
    assert first_row["p_value"] == pytest.approx(0.01)
    assert first_row["n_family_total"] == 4
    assert first_row["n_valid_p"] == 4
    assert first_row["n_adjusted"] == 4
    assert rows == original_rows
    assert provenance["requested_backend"] == "pandas"
    assert provenance["runtime_backend"] == "records"
    assert provenance["adjusted_row_count"] == 4
    assert provenance["output_paths_written"] == []
    assert provenance["no_output_paths_written"] is True
    assert "pandas" not in imported_during_run
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_producer_preserves_identifier_names_and_binds_the_complete_family() -> None:
    ids = ("result_row_id", "pair_id", "row_id", "association_id")
    rows = [
        {key: "same-text", "family_id": "family-alpha", "p_value": p}
        for key, p in zip(ids, (0.01, 0.02, 0.03, 0.04))
    ]
    result = run_tabular_association_multiplicity(_external_families(), result_rows=rows)
    reversed_result = run_tabular_association_multiplicity(_external_families(), result_rows=rows[::-1])
    for output in (result.input_rows, result.result_rows):
        for original, supplied in zip(rows, output):
            assert all(original.get(key) == supplied[key] for key in ids)
    digests = {row["family_digest"] for row in (*result.result_rows, *reversed_result.result_rows)}
    assert len(digests) == 1 and None not in digests


@pytest.mark.parametrize("change", [
    {"comparison_family_id": "family-beta"},
    {"workflow_id": "workflow-beta"},
    {"method": "spearman", "method_name": "pearson"},
    {"method_id": "method-alpha", "method_kind": "regression"},
    {"method_id": "method-alpha", "method_name": "spearman"},
    {"method_id": "method-beta"},
    {"method_id": "unknown"},
])
def test_producer_rejects_conflicting_inputs_before_adjustment(change) -> None:
    row = {"pair_id": "A", "family_id": "family-alpha", "p_value": 0.01}
    result = run_tabular_association_multiplicity(_workflow_doc(), result_rows=[row | change])
    assert not result.valid
    assert result.workflow_validation_rows[0]["code"] == "invalid_association_identity"
    assert not result.result_rows


@pytest.mark.parametrize("change", [
    {"outcome_id": "absent"}, {"predictor_id": "absent"}, {"predictor_id": "predictor-alpha"},
    {"outcome_id": "outcome-alpha"}, {"source_id": "other"}, {"outcome_source_id": "other"},
    {"predictor_source_id": "other"}, {"outcome_column": "other"}, {"predictor_column": "other"},
    {"covariate_columns": ["other"]}, {"covariate_source_ids": ["other"]},
    {"covariate_ids": ["covariate-alpha"]},
    {"covariate_ids": ["covariate-alpha", "unknown"], "method_id": None},
])
def test_producer_checks_declared_variables_and_sources_before_adjustment(change) -> None:
    row = {
        "method_id": "method-beta", "pair_id": "B", "outcome_id": "outcome-beta",
        "predictor_id": "predictor-beta", "covariate_ids": ["covariate-beta"], "p_value": 0.01,
    }
    result = run_tabular_association_multiplicity(_workflow_doc(), result_rows=[row | change])
    assert not result.valid
    assert not result.result_rows
    assert next(iter(change)) in result.errors[0]


def test_producer_allows_sparse_rows_and_uses_declared_column_names() -> None:
    workflow = _workflow_doc()
    workflow["predictors"][1]["column_name"] = "predictor-alpha"
    row = {"method_id": "method-beta", "pair_id": "B", "p_value": 0.01}
    assert run_tabular_association_multiplicity(workflow, result_rows=[row]).valid
    supplied = dict(row, predictor_id="predictor-beta", predictor_column="predictor-alpha")
    assert run_tabular_association_multiplicity(workflow, result_rows=[supplied]).valid


def test_producer_rejects_inconsistent_declared_p_values() -> None:
    row = {
        "result_row_id": "A", "family_id": "family-alpha",
        "p_value_field": "raw_p", "raw_p": 0.60, "p_value": 0.01,
    }
    result = run_tabular_association_multiplicity(_workflow_doc(), result_rows=[row])
    assert not result.valid
    assert not result.result_rows


@pytest.mark.parametrize("field", ["q_value", " raw_p ", "", False])
def test_p_value_argument_must_select_a_valid_raw_field(field):
    rows = [{"pair_id": "A", "family_id": "family-alpha", "q_value": 0.01, "raw_p": 0.04}]
    for check in (plan_tabular_association_multiplicity, run_tabular_association_multiplicity):
        assert not check(_workflow_doc(), result_rows=rows, p_value_field=field).valid


def test_producer_rejects_duplicate_pairs_in_the_same_scope() -> None:
    row = {"pair_id": "A", "family_id": "family-alpha", "p_value": 0.01}
    result = run_tabular_association_multiplicity(_workflow_doc(), result_rows=[row, dict(row, p_value=0.03)])
    assert not result.valid
    assert result.workflow_validation_rows[0]["code"] == "duplicate_identity"
    assert not result.result_rows


def test_multiple_families_are_adjusted_independently_and_tied_p_values_keep_input_order() -> None:
    rows = [
        {"result_row_id": "result-alpha", "family_id": "family-alpha", "p_value": 0.02},
        {"result_row_id": "result-beta", "family_id": "family-alpha", "p_value": 0.01},
        {"result_row_id": "result-gamma", "family_id": "family-beta", "p_value": 0.04},
        {"result_row_id": "result-delta", "family_id": "family-beta", "p_value": 0.04},
    ]

    payload = run_tabular_association_multiplicity(_external_families(), result_rows=rows).to_dict()
    q_by_id = {row["result_row_id"]: row["q_value"] for row in payload["result_rows"]}

    assert [row["result_row_id"] for row in payload["result_rows"]] == [
        "result-alpha",
        "result-beta",
        "result-gamma",
        "result-delta",
    ]
    assert q_by_id == pytest.approx(
        {
            "result-alpha": 0.02,
            "result-beta": 0.02,
            "result-gamma": 0.04,
            "result-delta": 0.04,
        }
    )
    assert {row["family_id"] for row in payload["method_summary_rows"]} == {"family-alpha", "family-beta"}
    assert all(row["n_adjusted"] == 2 for row in payload["result_rows"])


def test_missing_p_value_rows_are_reported_without_inventing_p_or_q_values() -> None:
    rows = [
        {
            "result_row_id": "result-alpha",
            "family_id": "family-alpha",
            "method_id": "method-alpha",
            "source_id": "source-alpha",
            "outcome_id": "outcome-alpha",
            "predictor_id": "predictor-alpha",
            "statistic_name": "r",
            "statistic_value": 1.0,
        },
        {
            "result_row_id": "result-beta",
            "family_id": "family-alpha",
            "method_id": "method-alpha",
            "source_id": "source-alpha",
            "outcome_id": "outcome-alpha",
            "predictor_id": "predictor-beta",
            "statistic_name": "r",
            "statistic_value": 0.5,
            "p_value": "",
        },
    ]

    payload = run_tabular_association_multiplicity(_workflow_doc(), result_rows=rows).to_dict()

    assert payload["valid"] is True
    assert payload["status"] == "warning"
    assert {row["code"] for row in payload["result_rows"]} == {"missing_p_value"}
    assert all(row["p_value"] is None for row in payload["result_rows"])
    assert all(row["q_value"] is None for row in payload["result_rows"])
    assert all(row["status"] == "warning" for row in payload["result_rows"])
    assert {row["code"] for row in payload["qc_rows"]} >= {"missing_p_value", "no_valid_p_values"}
    json.dumps(payload, sort_keys=True, allow_nan=False)


@pytest.mark.parametrize("policy", ["warn", "error"])
@pytest.mark.parametrize("bad", [
    {"p_value": None}, {"p_value": -1}, {"p_value": "1e-800"}, {"p_value": "1.00000000000000001"},
    {"status": "error"},
])
def test_planning_and_execution_withhold_only_the_incomplete_family(policy, bad):
    doc = _workflow_doc(families=[])
    rows = [
        {"pair_id": letter, "method_id": "method-alpha" if letter in "AB" else "method-beta", "p_value": p}
        for letter, p in zip("ABCD", (0.04, 0.90, 0.03, 0.75))
    ]
    doc["methods"][0]["outcome_ids"] = ["outcome-alpha"]
    doc["methods"][1]["predictor_ids"] = ["predictor-alpha", "predictor-beta"]
    for row, predictor in zip(rows, ["alpha", "beta"] * 2):
        adjusted = row["method_id"] == "method-beta"
        row.update(outcome_id="outcome-beta" if adjusted else "outcome-alpha",
                   predictor_id=f"predictor-{predictor}", covariate_ids=["covariate-beta"] if adjusted else [])
    valid = run_tabular_association_multiplicity(doc, result_rows=rows)
    assert [row["q_value"] for row in valid.result_rows] == pytest.approx([0.08, 0.90, 0.06, 0.75])
    rows[1].update(bad)
    for ordered in (rows, rows[::-1]):
        plan = plan_tabular_association_multiplicity(doc, result_rows=ordered, p_value_policy=policy)
        result = run_tabular_association_multiplicity(doc, result_rows=ordered, p_value_policy=policy)
        assert result.status == plan.status == ("error" if policy == "error" or "status" in bad else "warning")
        assert plan.plan_only and not plan.executed
        assert all(not row["executed"] and row["plan_only"] for row in plan.qc_rows)
        assert _provenance(plan.to_dict())["adjusted_row_count"] == 0
        for output in (plan, result):
            assert [row["executable"] for row in output.family_plan_rows] == [False, True]
            assert output.method_summary_rows[0]["n_family_total"] == 2
            assert output.method_summary_rows[0]["n_adjusted"] == 0
            assert "incomplete_family" in {row["code"] for row in output.qc_rows}
        observed = {row["pair_id"]: row for row in result.result_rows}
        assert observed["A"]["code"] == "incomplete_family"
        assert observed["A"]["p_value"] == 0.04
        assert observed["A"]["q_value"] is observed["B"]["q_value"] is None
        if "status" in bad:
            assert observed["B"]["status"] == "error"
        assert [observed[key]["q_value"] for key in "CD"] == pytest.approx([0.06, 0.75])
        assert observed["C"]["family_digest"]


def test_supplied_plan_validates_identities_counts_and_membership_without_adjustment(monkeypatch):
    def unexpected(*args):
        pytest.fail("A plan must not compute q-values.")

    monkeypatch.setattr(tabular_associations, "benjamini_hochberg", unexpected)
    doc = _workflow_doc()
    row = {"pair_id": "A", "method_id": "method-alpha", "p_value": 0.04}
    assert plan_tabular_association_multiplicity(doc).family_plan_rows[0]["executable"]
    empty = plan_tabular_association_multiplicity(doc, result_rows=[])
    assert empty.warnings and not any(item["executable"] for item in empty.family_plan_rows)
    assert not plan_tabular_association_multiplicity(doc, result_rows=[row, row]).valid
    plan = plan_tabular_association_multiplicity(doc, result_rows=[row])
    assert plan.method_summary_rows[0]["n_valid_p"] == 1
    assert _provenance(plan.to_dict())["input_row_count"] == 1


@pytest.mark.parametrize("unresolved", [{}, {"family_id": "unknown"}])
def test_unassignable_rows_block_adjustment_but_explicitly_deferred_families_do_not(unresolved):
    doc = _workflow_doc()
    doc["multiple_testing"][1]["method"] = "none"
    doc["methods"][0].update(outcome_ids=["outcome-alpha"], predictor_ids=["predictor-alpha"])
    row = dict(_planned_pairs()[0], pair_id="A", p_value=0.04)
    other = {"pair_id": "B", "p_value": 0.9}
    result = run_tabular_association_multiplicity(doc, result_rows=[row, other | unresolved])
    assert result.result_rows[0]["q_value"] is None
    resolved = run_tabular_association_multiplicity(doc, result_rows=[row, other | {"method_id": "method-beta"}])
    assert resolved.result_rows[0]["q_value"] == 0.04


def test_invalid_p_values_withhold_the_full_family_and_are_reported_json_safely() -> None:
    rows = [
        {"result_row_id": "result-valid", "family_id": "family-alpha", "p_value": 0.05},
        {"result_row_id": "result-negative", "family_id": "family-alpha", "p_value": -0.01},
        {"result_row_id": "result-large", "family_id": "family-alpha", "p_value": 1.01},
        {"result_row_id": "result-bool", "family_id": "family-alpha", "p_value": True},
        {"result_row_id": "result-text", "family_id": "family-alpha", "p_value": "not-numeric"},
        {"result_row_id": "result-blank", "family_id": "family-alpha", "p_value": " "},
        {"result_row_id": "result-nan", "family_id": "family-alpha", "p_value": math.nan},
        {"result_row_id": "result-inf", "family_id": "family-alpha", "p_value": math.inf},
        {"result_row_id": "result-neg-inf", "family_id": "family-alpha", "p_value": -math.inf},
    ]

    payload = run_tabular_association_multiplicity(_workflow_doc(), result_rows=rows).to_dict()
    result_by_id = {row["result_row_id"]: row for row in payload["result_rows"]}

    assert result_by_id["result-valid"]["q_value"] is None
    assert result_by_id["result-valid"]["n_adjusted"] == 0
    assert result_by_id["result-valid"]["code"] == "incomplete_family"
    assert result_by_id["result-blank"]["code"] == "missing_p_value"
    for result_id in (
        "result-negative",
        "result-large",
        "result-bool",
        "result-text",
        "result-nan",
        "result-inf",
        "result-neg-inf",
    ):
        assert result_by_id[result_id]["code"] == "invalid_p_value"
        assert result_by_id[result_id]["p_value"] is None
        assert result_by_id[result_id]["q_value"] is None
    assert result_by_id["result-valid"]["n_valid_p"] == 1
    assert result_by_id["result-valid"]["n_missing_p"] == 1
    assert result_by_id["result-valid"]["n_invalid_p"] == 7
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_p_value_policy_error_marks_missing_and_invalid_p_values_as_errors() -> None:
    payload = run_tabular_association_multiplicity(
        _workflow_doc(),
        result_rows=[
            {"result_row_id": "result-alpha", "family_id": "family-alpha"},
            {"result_row_id": "result-beta", "family_id": "family-alpha", "p_value": "bad-value"},
        ],
        p_value_policy="error",
    ).to_dict()

    assert payload["valid"] is False
    assert payload["status"] == "error"
    assert {row["status"] for row in payload["result_rows"]} == {"error"}
    assert {row["status"] for row in payload["qc_rows"] if row["code"] in {"missing_p_value", "invalid_p_value"}} == {
        "error"
    }


def test_missing_undeclared_and_missing_multiple_testing_family_cases_are_deferred() -> None:
    payload = run_tabular_association_multiplicity(
        _workflow_doc(multiple_testing=[{"family_id": "family-alpha", "method": "benjamini_hochberg"}]),
        result_rows=[
            {"result_row_id": "result-missing-family", "p_value": 0.01},
            {"result_row_id": "result-unknown-family", "family_id": "family-gamma", "p_value": 0.02},
            {"result_row_id": "result-missing-spec", "family_id": "family-beta", "p_value": 0.03},
        ],
    ).to_dict()
    result_by_id = {row["result_row_id"]: row for row in payload["result_rows"]}
    codes = {row["code"] for row in payload["qc_rows"]}

    assert result_by_id["result-missing-family"]["code"] == "missing_family_id"
    assert result_by_id["result-unknown-family"]["code"] == "undeclared_family_id"
    assert result_by_id["result-missing-spec"]["code"] == "missing_multiple_testing_spec"
    assert all(row["q_value"] is None for row in payload["result_rows"])
    assert {"missing_family_id", "undeclared_family_id", "missing_multiple_testing_spec"}.issubset(codes)


def test_declared_non_bh_multiple_testing_methods_are_deferred_without_q_values() -> None:
    plan_payload = plan_tabular_association_multiplicity(
        {
            "tabular_association_workflow": _workflow_doc(
                multiple_testing=[
                    {"family_id": "family-alpha", "method": "bonferroni"},
                    {"family_id": "family-beta", "method": "holm"},
                ]
            )
        }
    ).to_dict()
    run_payload = run_tabular_association_multiplicity(
        _workflow_doc(
            multiple_testing=[
                {"family_id": "family-alpha", "method": "none"},
                {"family_id": "family-beta", "method": "benjamini_yekutieli"},
            ]
        ),
        result_rows=[
            {"result_row_id": "result-alpha", "family_id": "family-alpha", "p_value": 0.01},
            {"result_row_id": "result-beta", "family_id": "family-beta", "p_value": 0.02},
        ],
    ).to_dict()

    assert plan_payload["executed"] is False
    assert plan_payload["plan_only"] is True
    assert {row["code"] for row in plan_payload["qc_rows"]} == {"multiple_testing_method_deferred"}
    assert {row["code"] for row in run_payload["result_rows"]} == {"multiple_testing_method_deferred"}
    assert all(row["q_value"] is None for row in run_payload["result_rows"])


def test_result_rows_are_tsv_safe_and_omit_generation_model_interval_and_publication_fields() -> None:
    result = run_tabular_association_multiplicity(
        _workflow_doc(),
        result_rows=[{"result_row_id": "result-alpha", "family_id": "family-alpha", "p_value": 0.01}],
    )
    payload = result.to_dict()
    row = payload["result_rows"][0]
    forbidden_fields = {
        "computed_p_value",
        "p_value_generated",
        "confidence_interval",
        "ci_low",
        "ci_high",
        "bootstrap",
        "permutation",
        "model_parameter_count",
        "standard_error",
        "publication_table",
        "figure_path",
    }
    tsv_row = AssociationMultiplicityResultRow(
        workflow_id="workflow-alpha",
        family_id="family-alpha",
        multiple_testing_method="benjamini_hochberg",
        correction_method="benjamini_hochberg",
        result_row_id="result-alpha",
        input_row_index=0,
        method_id="method-alpha",
        method_kind="correlation",
        method_name="pearson",
        source_id="source-alpha",
        outcome_id="outcome-alpha",
        predictor_id="predictor-alpha",
        covariate_ids=("covariate-alpha",),
        statistic_name="r",
        statistic_value=0.5,
        p_value=0.01,
        q_value=0.01,
        n_family_total=1,
        n_valid_p=1,
        n_missing_p=0,
        n_invalid_p=0,
        n_adjusted=1,
        status="ok",
        code="benjamini_hochberg_adjusted",
    ).to_tsv_row()

    # A supplied estimate can identify a stale correction. Multiplicity never generates one.
    assert all(item["effect_size"] is None for item in payload["result_rows"])
    supplied = run_tabular_association_multiplicity(
        _workflow_doc(), result_rows=[{"result_row_id": "result-alpha", "family_id": "family-alpha",
                                       "p_value": 0.01, "effect_size": -0.50}]
    )
    assert supplied.result_rows[0]["effect_size"] == -0.50
    assert forbidden_fields.isdisjoint(row)
    assert all(forbidden_fields.isdisjoint(result_row) for result_row in payload["result_rows"])
    assert all(isinstance(value, str) for value in tsv_row.values())
    assert tsv_row["executed"] == "true"
    assert tsv_row["output_written"] == "false"
    assert payload["will_write"] is False
    assert payload["output_written"] is False
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_plan_rejects_unknown_p_value_policy_without_writing() -> None:
    payload = plan_tabular_association_multiplicity(_workflow_doc(), p_value_policy="unsupported").to_dict()

    assert payload["valid"] is False
    assert payload["status"] == "error"
    assert payload["will_write"] is False
    assert payload["output_written"] is False
    assert payload["workflow_validation_rows"][0]["code"] == "workflow_parse_error"


def test_tabular_association_multiplicity_has_no_forbidden_imports_or_study_specific_constants() -> None:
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


def _planned_pairs():
    return [
        {"pair_id": f"test-{i}", "method_id": "method-alpha", "outcome_id": f"outcome-{y}",
         "predictor_id": f"predictor-{x}", "p_value": p}
        for i, (y, x, p) in enumerate([
            ("alpha", "alpha", .01), ("alpha", "beta", .08),
            ("beta", "alpha", .03), ("beta", "beta", .9),
        ])
    ]


def _mixed_scope_workflow():
    doc = _workflow_doc()
    doc["repeated_measures"] = {
        "source_id": "source-alpha",
        "subject_id_column": "participant-id",
        "timepoint_column": "timepoint-label",
    }
    doc["methods"].append({
        "method_id": "method-external", "method": "mixed_model", "family_id": "family-alpha",
        "outcome_ids": ["outcome-alpha"], "predictor_ids": ["predictor-alpha"],
    })
    doc["families"][0]["method_ids"].append("method-external")
    return doc


@pytest.mark.parametrize("policy", ["warn", "error"])
@pytest.mark.parametrize("blocker", ["unresolved", "invalid", "ineligible", "missing_method", "mixed_scope"])
def test_competing_family_eligibility_blockers_have_stable_priority(policy, blocker):
    doc = _mixed_scope_workflow()
    rows = _planned_pairs()
    code = "incomplete_family"
    error = policy == "error"
    if blocker in {"unresolved", "invalid"}:
        rows[-1]["p_value"] = -1
    if blocker == "unresolved":
        rows.append({"pair_id": "unassigned", "p_value": 0.5})
        code, error = "unresolved_membership", False
        message = "unresolved_membership: resolve every supplied family ID before adjusting family 'family-alpha'."
    elif blocker in {"invalid", "ineligible"}:
        if blocker == "ineligible":
            rows[-1]["status"] = "error"
            error = True
        message = "incomplete_family: supply successful results and valid p-values for every member of 'family-alpha'."
    elif blocker == "missing_method":
        message = "incomplete_family: 'family-alpha' has no identified results for declared methods 'method-external'."
    else:
        rows.append(dict(rows[0], pair_id="external", method_id="method-external"))
        message = (
            "incomplete_family: 'family-alpha' matched 4 of 4 planned pairs across 5 supplied results. "
            "Supply each method, outcome, predictor and adjustment exactly once. Separate externally defined families."
        )
    for check in (plan_tabular_association_multiplicity, run_tabular_association_multiplicity):
        output = check(doc, result_rows=rows, p_value_policy=policy)
        family = output.family_plan_rows[0]
        assert family["family_id"] == "family-alpha"
        assert family["code"] == code and family["status"] == ("error" if error else "deferred")
        assert family["deferred"] and not family["executable"]
        assert tuple(family["errors"]) == ((message,) if error else ())
        assert tuple(family["warnings"]) == (() if error else (message,))
        assert message in (output.errors if error else output.warnings)
        if check is run_tabular_association_multiplicity:
            assert all(row["q_value"] is None and row["n_adjusted"] == 0 for row in output.result_rows)
            assert output.result_rows[0]["p_value"] == 0.01
            assert output.result_rows[0]["code"] == code
            if blocker == "ineligible":
                assert output.result_rows[3]["p_value"] == 0.9
                assert output.result_rows[3]["code"] == "ineligible_result"


@pytest.mark.parametrize("policy", ["warn", "error"])
def test_mixed_family_preview_distinguishes_omitted_and_empty_evidence(policy):
    doc = _mixed_scope_workflow()
    preview = plan_tabular_association_multiplicity(doc, p_value_policy=policy).family_plan_rows[0]
    message = (
        "incomplete_family: 'family-alpha' matched 0 of 4 planned pairs across 0 supplied results. "
        "Supply each method, outcome, predictor and adjustment exactly once. Separate externally defined families."
    )
    assert preview["code"] == "incomplete_family" and preview["n_matched"] is None
    assert preview["status"] == ("error" if policy == "error" else "deferred")
    assert tuple(preview["errors"]) == ((message,) if policy == "error" else ())
    assert tuple(preview["warnings"]) == ((message,) if policy == "warn" else ())
    assert not preview["executable"]
    for check in (plan_tabular_association_multiplicity, run_tabular_association_multiplicity):
        empty = check(doc, result_rows=[], p_value_policy=policy).family_plan_rows[0]
        assert empty["code"] == "no_supplied_rows" and empty["n_matched"] == 0
        assert empty["status"] == "deferred" and not empty["executable"] and not empty["errors"]
        assert tuple(empty["warnings"]) == ("no_supplied_rows: supply the intended results for family 'family-alpha'.",)


@pytest.mark.parametrize("problem", ["omitted", "duplicate", "missing", "failed", "excluded", "ambiguous", "flag", "ineligible"])
def test_planned_membership_blocks_only_the_affected_family(problem):
    doc = _workflow_doc()
    rows = _planned_pairs()
    if problem == "omitted":
        rows = rows[:2]
    elif problem == "duplicate":
        rows[-1] = dict(rows[0], pair_id="alias")
    elif problem == "ambiguous":
        del rows[-1]["predictor_id"]
    elif problem == "missing":
        rows[-1]["p_value"] = None
    elif problem == "flag":
        rows[-1]["excluded"] = True
    elif problem == "ineligible":
        rows[-1]["eligible"] = False
    else:
        rows[-1]["status"] = problem
    rows.append(dict(_planned_pairs()[-1], method_id="method-beta", covariate_ids=["covariate-beta"]))
    for ordered in (rows, rows[::-1]):
        for check in (plan_tabular_association_multiplicity, run_tabular_association_multiplicity):
            result = check(doc, result_rows=ordered)
            first, second = result.family_plan_rows
            assert not first["executable"] and first["n_planned"] == 4 and second["executable"]
            assert result.warnings or result.errors
            summary = result.method_summary_rows[0]
            assert summary["n_planned"] == 4 and summary["n_family_total"] == len(rows) - 1
            assert summary["n_matched"] == (2 if problem == "omitted" else
                                             3 if problem in ("ambiguous", "duplicate") else 4)
            if check is run_tabular_association_multiplicity:
                assert all(r["q_value"] is None and r["n_adjusted"] == 0 for r in result.result_rows
                           if r["family_id"] == "family-alpha")
                assert [r["q_value"] for r in result.result_rows if r["family_id"] == "family-beta"] == [.9]
                publication = tabular_associations.build_tabular_association_publication_tables(
                    ordered, multiplicity_rows=result.result_rows
                )
                assert not publication.valid


def test_complete_and_prespecified_smaller_families_are_distinct():
    doc = _workflow_doc()
    for n, expected in [(4, [.04, .08 * 4 / 3, .06, .9]), (2, [.02, .08])]:
        rows = _planned_pairs()[:n]
        for ordered in (rows, rows[::-1]):
            result = run_tabular_association_multiplicity(doc, result_rows=ordered)
            assert result.valid and result.family_plan_rows[0]["n_planned"] == n
            assert [r["q_value"] for r in sorted(result.result_rows, key=lambda r: r["pair_id"])] == pytest.approx(expected)
        doc["methods"][0]["outcome_ids"] = ["outcome-alpha"]


def test_incomplete_family_cannot_be_relabelled_or_shrunk_by_sparse_evidence():
    doc = _workflow_doc()
    del doc["methods"][0]["family_id"]
    del doc["methods"][0]["predictor_ids"]
    rows = _planned_pairs()
    for evidence in (rows[:2], [dict(row, outcome_id=None, predictor_id=None) for row in rows],
                     rows + [dict(rows[0], pair_id="extra")]):
        result = run_tabular_association_multiplicity(doc, result_rows=evidence, p_value_policy="error")
        assert not result.valid and "incomplete_family" in str(result.errors)
        assert all(r["q_value"] is None for r in result.result_rows)
    result = run_tabular_association_multiplicity(doc, result_rows=rows)
    assert result.valid and all(r["n_adjusted"] == 4 for r in result.result_rows)


@pytest.mark.parametrize("method", ["pearson", "spearman", "regression"])
@pytest.mark.parametrize("field", ["covariate_ids", "covariate_columns", "covariate_source_ids"])
def test_unplanned_adjustment_cannot_fill_a_missing_unadjusted_pair(method, field):
    doc = _workflow_doc()
    doc["methods"][0]["method"] = method
    rows = _planned_pairs()
    rows[0][field] = ["source-alpha" if field == "covariate_source_ids" else "covariate-alpha"]
    result = run_tabular_association_multiplicity(doc, result_rows=rows)
    assert result.family_plan_rows[0]["n_matched"] == 3
    assert all(row["q_value"] is None for row in result.result_rows)
