from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
from decimal import localcontext
from pathlib import Path

import pytest

import research_platform.analysis.tabular_associations as tabular_associations
from research_platform.analysis.tabular_associations import (
    ContrastMetadataSpec,
    FixedEffectTermSpec,
    ModelContrastResultRow,
    ModelDesignMetadataSpec,
    ModelFitSummaryRow,
    ModelFixedEffectResultRow,
    ModelPlannedComparisonResultRow,
    ModelRandomEffectResultRow,
    ModelResultQcRow,
    ModelVarianceComponentResultRow,
    PlannedComparisonSpec,
    RandomEffectTermSpec,
    build_tabular_association_publication_tables,
    normalize_tabular_association_model_result_rows,
    plan_tabular_association_model_results,
    plan_tabular_association_multiplicity,
    run_tabular_association_multiplicity,
    validate_tabular_association_model_result_rows,
)


def _model_result_row(**updates: object) -> dict[str, object]:
    row: dict[str, object] = {
        "workflow_id": "workflow-alpha",
        "result_row_id": "row-alpha",
        "result_id": "result-alpha",
        "result_kind": "fixed_effect",
        "model_id": "model-alpha",
        "model_plan_id": "model-plan-alpha",
        "method_id": "method-alpha",
        "method_name": "mixed_model",
        "method_kind": "mixed_model",
        "family_id": "family-alpha",
        "source_id": "source-alpha",
        "outcome_id": "outcome-alpha",
        "outcome_column": "outcome-alpha",
        "predictor_id": "predictor-alpha",
        "predictor_column": "predictor-alpha",
        "covariate_ids": ["covariate-alpha"],
        "covariate_columns": ["covariate-alpha"],
        "term_id": "term-alpha",
        "term_label": "term-alpha",
        "statistic_name": "coefficient",
        "statistic_value": 0.25,
        "coefficient": 0.25,
        "standard_error": 0.10,
        "p_value": 0.02,
        "q_value": 0.03,
        "ci_low": 0.05,
        "ci_high": 0.45,
        "confidence_level": 0.95,
        "effect_size": 0.50,
        "effect_size_name": "effect-alpha",
        "degrees_of_freedom": 4,
        "observation_count": 8,
        "participant_count": 4,
        "cluster_count": 2,
        "status": "supplied",
        "warnings": ["warning-alpha"],
        "errors": [],
        "metadata": {"metadata-alpha": "preserved"},
    }
    row.update(updates)
    return row


@pytest.mark.parametrize("changes", [
    {"standard_error": -0.001}, {"degrees_of_freedom": "-0.1"},
    {"ci_low": "0.30000000000000001", "ci_high": "0.30"},
    {"ci_low": 2**53 + 1, "ci_high": 2**53},
    {"p_value": "1.00000000000000001"}, {"q_value": "1.00000000000000001"},
    {"confidence_level": "1.00000000000000001"}, {"effect_size": "1e-800"},
    {"coefficient": "1e999999999"}, {"p_value_field": "q_value"},
])
def test_model_receipt_checks_original_numeric_bounds(changes):
    row = _model_result_row(**changes)
    with localcontext() as ctx:
        ctx.prec = 6
        assert not normalize_tabular_association_model_result_rows([row]).valid
        with pytest.raises(ValueError):
            ModelFixedEffectResultRow(**row)


def test_model_receipt_preserves_large_integral_text_and_subnormal_probabilities():
    value = 2**53 + 1
    row = _model_result_row(
        ci_low=f"-{value}.0", ci_high=str(value), coefficient=f"{value}.0",
        p_value="-0e-800", q_value="5e-324", confidence_level="0.99999999999999999",
        standard_error=0, degrees_of_freedom="0.5",
    )
    for output in (ModelFixedEffectResultRow(**row).to_dict(),
                   normalize_tabular_association_model_result_rows([row]).model_result_rows[0]):
        assert output["ci_low"] == -value and output["ci_high"] == output["coefficient"] == value
        assert math.copysign(1, output["p_value"]) == -1
        assert output["q_value"] == math.ulp(0.0)
        assert output["degrees_of_freedom"] == 0.5 and output["standard_error"] == 0


def _workflow_doc(method: str = "mixed_model") -> dict[str, object]:
    return {
        "workflow_id": "workflow-alpha",
        "sources": [
            {
                "source_id": "source-alpha",
                "schema": {
                    "subject_id_column": "participant-alpha",
                    "columns": [
                        {"column_name": "participant-alpha", "value_type": "categorical"},
                        {"column_name": "outcome-alpha", "value_type": "numeric"},
                        {"column_name": "predictor-alpha", "value_type": "numeric"},
                        {"column_name": "covariate-alpha", "value_type": "numeric"},
                        {"column_name": "visit", "value_type": "categorical"},
                    ],
                },
            }
        ],
        "outcomes": [{"variable_id": "outcome-alpha", "source_id": "source-alpha", "column_name": "outcome-alpha"}],
        "predictors": [
            {"variable_id": "predictor-alpha", "source_id": "source-alpha", "column_name": "predictor-alpha"}
        ],
        "covariates": [
            {"variable_id": "covariate-alpha", "source_id": "source-alpha", "column_name": "covariate-alpha"}
        ],
        "repeated_measures": {
            "source_id": "source-alpha",
            "subject_id_column": "participant-alpha",
            "timepoint_column": "visit",
            "unit_columns": ["participant-alpha", "visit"],
        },
        "methods": [
            {
                "method_id": "method-alpha",
                "method": method,
                "outcome_ids": ["outcome-alpha"],
                "predictor_ids": ["predictor-alpha"],
                "covariate_ids": ["covariate-alpha"],
                "family_id": "family-alpha",
            }
        ],
        "families": [{"family_id": "family-alpha", "method_ids": ["method-alpha"]}],
        "multiple_testing": [{"family_id": "family-alpha", "method": "benjamini_hochberg"}],
    }


def _codes(payload: dict[str, object]) -> set[str]:
    return {str(row["code"]) for row in payload["qc_rows"]}  # type: ignore[index]


@pytest.mark.parametrize(
    ("row_class", "result_kind", "updates"),
    [
        (ModelFitSummaryRow, "model_fit_summary", {"model_fit_metric_name": "aic", "model_fit_metric_value": 10.5}),
        (ModelFixedEffectResultRow, "fixed_effect", {"term_id": "term-alpha"}),
        (ModelRandomEffectResultRow, "random_effect", {"term_id": "term-alpha", "grouping_id": "group-alpha"}),
        (ModelVarianceComponentResultRow, "variance_component", {"term_id": "term-alpha", "cluster_id": "cluster-alpha"}),
        (ModelPlannedComparisonResultRow, "planned_comparison", {"comparison_id": "comparison-alpha"}),
        (ModelContrastResultRow, "contrast", {"contrast_id": "contrast-alpha"}),
    ],
)
def test_model_result_kind_rows_serialize_as_supplied_only_and_no_write(
    row_class: type[ModelFitSummaryRow],
    result_kind: str,
    updates: dict[str, object],
) -> None:
    payload = normalize_tabular_association_model_result_rows([_model_result_row(result_kind=result_kind, **updates)]).to_dict()
    row = payload["model_result_rows"][0]
    direct_row = row_class(
        workflow_id="workflow-alpha",
        result_row_id="row-alpha",
        result_id="result-alpha",
        model_id="model-alpha",
        model_plan_id="model-plan-alpha",
        method_id="method-alpha",
        family_id="family-alpha",
        p_value=0.02,
        **updates,
    )
    tsv_row = direct_row.to_tsv_row()

    assert row["result_kind"] == result_kind
    assert row["supplied_only"] is True
    assert row["computed_by_research_analysis"] is False
    assert row["model_fitting_performed"] is False
    assert row["runtime_backend"] == "records"
    assert row["will_write"] is False
    assert row["output_written"] is False
    assert row["no_output_written"] is True
    assert row["output_paths_written"] == []
    assert payload["will_write"] is False
    assert payload["output_written"] is False
    assert payload["no_output_written"] is True
    assert payload["output_paths_written"] == []
    assert all(isinstance(value, str) for value in tsv_row.values())
    assert tsv_row["supplied_only"] == "true"
    assert tsv_row["computed_by_research_analysis"] == "false"
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_supplied_statistics_are_preserved_without_computation() -> None:
    payload = normalize_tabular_association_model_result_rows([_model_result_row()]).to_dict()
    row = payload["model_result_rows"][0]
    provenance = {str(item["key"]): item["value"] for item in payload["provenance_rows"]}  # type: ignore[index]

    assert row["p_value"] == pytest.approx(0.02)
    assert row["q_value"] == pytest.approx(0.03)
    assert row["ci_low"] == pytest.approx(0.05)
    assert row["ci_high"] == pytest.approx(0.45)
    assert row["confidence_level"] == pytest.approx(0.95)
    assert row["coefficient"] == pytest.approx(0.25)
    assert row["standard_error"] == pytest.approx(0.10)
    assert row["effect_size"] == pytest.approx(0.50)
    assert row["metadata"] == {"metadata-alpha": "preserved"}
    assert provenance["model_results_contract_version"] == (
        tabular_associations.TABULAR_ASSOCIATION_MODEL_RESULTS_CONTRACT_VERSION
    )
    assert provenance["supplied_only"] is True
    assert provenance["computed_by_research_analysis"] is False
    assert provenance["model_fitting_performed"] is False
    assert provenance["will_write"] is False
    assert provenance["output_written"] is False
    assert provenance["no_output_written"] is True
    assert provenance["output_paths_written"] == []
    assert "supplied_only_model_result" in _codes(payload)
    assert "model_fitting_not_performed" in _codes(payload)
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_malformed_numeric_p_q_and_interval_fields_emit_qc_errors() -> None:
    payload = validate_tabular_association_model_result_rows(
        [
            _model_result_row(result_row_id="row-alpha", statistic_value="not-numeric"),
            _model_result_row(result_row_id="row-beta", p_value=1.01),
            _model_result_row(result_row_id="row-gamma", q_value=-0.01),
            _model_result_row(result_row_id="row-delta", ci_low=2.0, ci_high=1.0),
            _model_result_row(result_row_id="row-epsilon", confidence_level=2.0),
            _model_result_row(result_row_id="row-zeta", standard_error=math.inf),
        ]
    ).to_dict()

    assert payload["valid"] is False
    assert payload["status"] == "error"
    assert payload["valid_row_count"] == 0
    assert payload["invalid_row_count"] == 6
    assert {
        "malformed_supplied_numeric_field",
        "invalid_supplied_p_value",
        "invalid_supplied_q_value",
        "invalid_supplied_confidence_interval",
    }.issubset(_codes(payload))
    json.dumps(payload, sort_keys=True, allow_nan=False)


@pytest.mark.parametrize("field", ["p_value", "q_value"])
def test_oversized_supplied_probabilities_are_reported_as_errors(field) -> None:
    row = _model_result_row(**{field: 10**500})
    result = validate_tabular_association_model_result_rows([row])
    assert not result.valid
    assert result.invalid_row_count == 1


def test_missing_identifiers_unsupported_kinds_and_malformed_fields_emit_qc_errors() -> None:
    payload = validate_tabular_association_model_result_rows(
        [
            {"result_kind": "fixed_effect", "model_id": "model-alpha"},
            _model_result_row(result_row_id="row-beta", result_kind="unsupported-kind"),
            _model_result_row(result_row_id="row-gamma", status=[]),
            _model_result_row(result_row_id="row-delta", warnings={"bad": True}),
            _model_result_row(result_row_id="row-epsilon", metadata=["bad"]),
        ]
    ).to_dict()
    single_mapping_payload = validate_tabular_association_model_result_rows(_model_result_row()).to_dict()  # type: ignore[arg-type]
    string_payload = validate_tabular_association_model_result_rows("bad-input").to_dict()  # type: ignore[arg-type]

    assert payload["valid"] is False
    assert "missing_required_identifier" in _codes(payload)
    assert "unsupported_model_result_kind" in _codes(payload)
    assert "malformed_model_result_row" in _codes(payload)
    assert single_mapping_payload["invalid_row_count"] == 1
    assert string_payload["invalid_row_count"] == 1
    assert "malformed_model_result_row" in _codes(single_mapping_payload)
    assert "malformed_model_result_row" in _codes(string_payload)
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_model_plan_and_metadata_reference_validation_emit_qc_rows() -> None:
    design = ModelDesignMetadataSpec(
        fixed_effect_terms=(FixedEffectTermSpec(term_id="term-alpha"),),
        random_effect_terms=(RandomEffectTermSpec(term_id="term-beta"),),
        planned_comparisons=(PlannedComparisonSpec(comparison_id="comparison-alpha"),),
        contrast_metadata=(ContrastMetadataSpec(contrast_id="contrast-alpha"),),
    )
    payload = validate_tabular_association_model_result_rows(
        [
            _model_result_row(result_row_id="row-alpha", model_plan_id="model-plan-missing"),
            _model_result_row(result_row_id="row-beta", term_id="term-missing"),
            _model_result_row(result_row_id="row-gamma", result_kind="planned_comparison", comparison_id="comparison-missing"),
            _model_result_row(result_row_id="row-delta", result_kind="contrast", contrast_id="contrast-missing"),
        ],
        model_plan_rows=[{"model_plan_id": "model-plan-alpha"}],
        model_design_metadata=design,
    ).to_dict()

    assert payload["valid"] is False
    assert {
        "missing_model_plan_reference",
        "unknown_model_term_reference",
        "unknown_model_comparison_reference",
        "unknown_model_contrast_reference",
    }.issubset(_codes(payload))
    json.dumps(payload, sort_keys=True, allow_nan=False)


@pytest.mark.parametrize("bad", ["bad", "1e-800", "1.0000000000000000001"])
def test_invalid_batch_retains_diagnostics_without_exposing_a_partial_model_family(bad):
    rows = [_model_result_row(p_value=0.04), _model_result_row(result_id="B", result_row_id="B", p_value=bad)]
    for receive in (validate_tabular_association_model_result_rows, normalize_tabular_association_model_result_rows):
        batch = receive(rows)
        assert not batch.valid and not batch.model_result_rows
        assert (batch.row_count, batch.valid_row_count, batch.invalid_row_count) == (2, 1, 1)
        assert batch.qc_rows and batch.provenance_rows
    rows[1]["p_value"] = ""
    complete = normalize_tabular_association_model_result_rows(rows)
    assert complete.valid and len(complete.model_result_rows) == 2
    run = run_tabular_association_multiplicity(_workflow_doc(), result_rows=complete.model_result_rows)
    assert [row["q_value"] for row in run.result_rows] == [None, None]


def test_normalization_cannot_remove_evidence_of_prior_correction():
    result = run_tabular_association_multiplicity(_workflow_doc(), result_rows=[_model_result_row()])
    assert result.valid
    batch = normalize_tabular_association_model_result_rows(result.result_rows)
    assert not batch.valid and not batch.model_result_rows and "uncorrected" in str(batch.errors)


def test_malformed_items_do_not_shift_later_qc_positions():
    batch = normalize_tabular_association_model_result_rows([_model_result_row(), None, _model_result_row(p_value="bad")])
    errors = {row["code"]: row["input_row_index"] for row in batch.qc_rows if row["status"] == "error"}
    assert errors["malformed_model_result_row"] == 1 and errors["invalid_supplied_p_value"] == 2
    assert (batch.valid_row_count, batch.invalid_row_count) == (1, 2)


@pytest.mark.parametrize("field", ["pair_id", "model_id", "source_id", "covariate_ids", "covariate_source_ids"])
def test_supplied_identifiers_are_checked_before_normalization(field):
    row = _model_result_row(**{field: [" padded"] if field.endswith("_ids") else "padded "})
    assert not normalize_tabular_association_model_result_rows([row]).valid
    with pytest.raises(ValueError, match=field):
        ModelFixedEffectResultRow(**row)
    valid = _model_result_row(pair_id="internal space", term_label=" Display ", row_id=None)
    assert normalize_tabular_association_model_result_rows([valid]).valid


def test_normalized_rows_are_multiplicity_compatible_without_contract_q_values() -> None:
    contract = normalize_tabular_association_model_result_rows(
        [
            _model_result_row(result_row_id="row-alpha", result_id="result-alpha", p_value=0.01, q_value=None),
            _model_result_row(result_row_id="row-beta", result_id="result-beta", p_value=0.04, q_value=None),
        ]
    ).to_dict()
    rows = contract["model_result_rows"]
    doc = _workflow_doc()
    doc.update(transformation_policy="log", scaling_policy="z_score")
    multiplicity = run_tabular_association_multiplicity(doc, result_rows=rows).to_dict()
    doc["methods"][0]["method_name"] = "mixed_model"
    doc["methods"][0]["method"] = "pearson"
    conflict = run_tabular_association_multiplicity(doc, result_rows=rows)
    assert not conflict.valid and not conflict.result_rows

    assert [row["q_value"] for row in rows] == [None, None]  # type: ignore[index]
    assert [row["p_value"] for row in rows] == [0.01, 0.04]  # type: ignore[index]
    assert [row["q_value"] for row in multiplicity["result_rows"]] == pytest.approx([0.02, 0.04])  # type: ignore[index]
    assert contract["computed_by_research_analysis"] is False
    assert contract["model_fitting_performed"] is False
    json.dumps(contract, sort_keys=True, allow_nan=False)
    json.dumps(multiplicity, sort_keys=True, allow_nan=False)
    publication = build_tabular_association_publication_tables(rows[::-1], multiplicity_rows=multiplicity["result_rows"])
    assert publication.valid, publication.errors
    assert [row["result_id"] for row in publication.association_machine_rows] == ["result-beta", "result-alpha"]
    assert [row["q_value"] for row in publication.association_machine_rows] == pytest.approx([0.04, 0.02])


def test_supplied_model_must_agree_with_declared_method() -> None:
    rows = normalize_tabular_association_model_result_rows([_model_result_row()]).model_result_rows
    result = run_tabular_association_multiplicity(_workflow_doc("pearson"), result_rows=rows)
    assert not result.valid
    assert "declared method" in result.errors[0]


@pytest.mark.parametrize("field", [
    "result_id", "model_id", "model_plan_id", "result_kind", "term_id", "comparison_id",
    "contrast_id", "grouping_id", "cluster_id", "term_label", "coefficient", "effect_size",
])
def test_supplied_result_identity_survives_multiplicity_and_blocks_stale_publication(field) -> None:
    source = _model_result_row(
        result_row_id=None, comparison_id="cmp", contrast_id="contrast", grouping_id="group", cluster_id="cluster"
    )
    rows = normalize_tabular_association_model_result_rows([source]).model_result_rows
    result = run_tabular_association_multiplicity(_workflow_doc(), result_rows=rows)
    assert result.valid, result.errors
    assert result.result_rows[0][field] == source[field]
    publication = build_tabular_association_publication_tables(rows, multiplicity_rows=result.result_rows)
    assert publication.valid
    assert publication.association_table_rows[0]["multiplicity_match_field"] == "result_id"
    replacements = {"coefficient": -0.25, "effect_size": -0.50}
    changed = dict(rows[0], **{field: replacements.get(field, "different")})
    stale = build_tabular_association_publication_tables([changed], multiplicity_rows=result.result_rows)
    assert not stale.valid
    assert stale.association_machine_rows[0]["q_value"] is None


@pytest.mark.parametrize("key", ["row_id", "pair_id", "association_id"])
def test_model_normalization_keeps_only_the_supplied_identifier_namespace(key) -> None:
    source = _model_result_row(result_row_id=None, result_id=None, **{key: "identifier"})
    contract = normalize_tabular_association_model_result_rows([source])
    assert contract.valid, contract.errors
    result = run_tabular_association_multiplicity(_workflow_doc(), result_rows=contract.model_result_rows)
    publication = build_tabular_association_publication_tables([source], multiplicity_rows=result.result_rows)
    assert publication.valid
    assert publication.association_table_rows[0]["multiplicity_match_field"] == key
    assert result.result_rows[0]["result_row_id"] is None
    alias = _model_result_row(result_row_id="identifier", result_id=None)
    stale = build_tabular_association_publication_tables([alias], multiplicity_rows=result.result_rows)
    assert not stale.valid
    assert stale.association_machine_rows[0]["q_value"] is None


def test_invalid_model_counts_keep_field_specific_numeric_qc() -> None:
    source = _model_result_row(participant_count="1.0000000000000000001")
    result = normalize_tabular_association_model_result_rows([source])
    assert not result.valid
    assert any(
        row["code"] == "malformed_supplied_numeric_field" and row["field_name"] == "participant_count"
        for row in result.qc_rows
    )


def test_normalized_model_with_declared_covariate_and_no_columns_uses_the_workflow() -> None:
    source = _model_result_row()
    del source["covariate_columns"]
    contract = normalize_tabular_association_model_result_rows([source])
    result = run_tabular_association_multiplicity(_workflow_doc(), result_rows=contract.model_result_rows)
    assert result.valid, result.errors
    assert result.result_rows[0]["covariate_columns"] == ["covariate-alpha"]
    publication = build_tabular_association_publication_tables(
        contract.model_result_rows, multiplicity_rows=result.result_rows
    )
    assert publication.valid


def test_mixed_model_counts_survive_normalization_without_requiring_a_predictor() -> None:
    source = _model_result_row(
        n_rows=10, n_used=8, n_total=20, predictor_id=None, predictor_column=None, term_id="intercept"
    )
    contract = normalize_tabular_association_model_result_rows([source])
    result = run_tabular_association_multiplicity(_workflow_doc(), result_rows=contract.model_result_rows)
    assert result.valid, result.errors
    assert result.result_rows[0]["n"] == 10
    for key in ("participant_count", "cluster_count", "observation_count", "n_used", "n_total", "n_rows"):
        stale = build_tabular_association_publication_tables([source | {key: 1}], multiplicity_rows=result.result_rows)
        assert not stale.valid
        assert stale.association_machine_rows[0]["q_value"] is None


def test_model_normalization_preserves_secondary_ids_and_declared_raw_p() -> None:
    source = _model_result_row(
        row_id="row", pair_id="pair", association_id="association", raw_p=0.01, p_value=None, p_value_field="raw_p",
        comparison_family_id="family-alpha", family_id=None, covariate_id="covariate-alpha",
        outcome_source_id="source-alpha", predictor_source_id="source-alpha",
    )
    contract = normalize_tabular_association_model_result_rows([source])
    assert contract.valid, contract.errors
    row = contract.model_result_rows[0]
    assert row["p_value"] == 0.01
    assert row["family_id"] == "family-alpha"
    result = run_tabular_association_multiplicity(_workflow_doc(), result_rows=[row])
    assert result.valid
    assert result.result_rows[0]["p_value_field"] == "raw_p"
    good = build_tabular_association_publication_tables([source], multiplicity_rows=result.result_rows)
    assert good.valid
    assert good.association_machine_rows[0]["q_value"] == 0.01
    for key in ("row_id", "pair_id", "association_id", "outcome_source_id", "predictor_source_id", "raw_p"):
        changed = source | {key: 0.60 if key == "raw_p" else "different"}
        stale = build_tabular_association_publication_tables([changed], multiplicity_rows=result.result_rows)
        assert not stale.valid
        assert stale.association_machine_rows[0]["q_value"] is None


@pytest.mark.parametrize("change", [
    {"comparison_family_id": "family-beta"}, {"method": "pearson"}, {"covariate_id": "other"},
    {"status": "error"}, {"valid": False}, {"executed": False}, {"plan_only": True},
    {"p_value_field": "raw_p", "raw_p": 0.60}, {"p_value_field": []}, {"pair_id": {"malformed": True}},
])
def test_model_normalization_rejects_conflicts_before_discarding_fields(change) -> None:
    contract = normalize_tabular_association_model_result_rows([_model_result_row() | change])
    assert not contract.valid
    assert contract.errors
    assert not contract.model_result_rows


def test_model_result_contracts_omit_model_objects_residuals_diagnostics_and_write_nothing(tmp_path: Path) -> None:
    payload = normalize_tabular_association_model_result_rows(
        [
            _model_result_row(
                fitted_model={"bad": "object"},
                residuals=[1, 2],
                diagnostics={"bad": True},
                computed_by_research_analysis=True,
                model_fitting_performed=True,
            )
        ]
    ).to_dict()
    plan = plan_tabular_association_model_results([_model_result_row()]).to_dict()
    row = payload["model_result_rows"][0]
    forbidden_fields = {
        "fitted_model",
        "residuals",
        "diagnostics",
        "model_diagnostics",
        "computed_residuals",
    }

    assert forbidden_fields.isdisjoint(row)
    assert row["computed_by_research_analysis"] is False
    assert row["model_fitting_performed"] is False
    assert payload["computed_by_research_analysis"] is False
    assert payload["model_fitting_performed"] is False
    assert payload["output_paths_written"] == []
    assert payload["no_output_written"] is True
    assert plan["executed"] is False
    assert plan["plan_only"] is True
    assert plan["output_paths_written"] == []
    assert not any(tmp_path.iterdir())
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_model_result_qc_rows_are_tsv_safe() -> None:
    row = ModelResultQcRow(
        workflow_id="workflow-alpha",
        input_row_index=0,
        result_row_id="row-alpha",
        result_kind="fixed_effect",
        model_id="model-alpha",
        status="warning",
        code="missing_multiplicity_family_id",
        message="Family id is missing.",
        metadata={"fields": ["family_id"]},
    )
    tsv_row = row.to_tsv_row()

    assert all(isinstance(value, str) for value in tsv_row.values())
    assert tsv_row["supplied_only"] == "true"
    assert tsv_row["computed_by_research_analysis"] == "false"
    assert tsv_row["metadata"] == '{"fields":["family_id"]}'


def test_model_results_source_and_import_have_no_forbidden_dependencies_or_specific_constants() -> None:
    forbidden_modules = (
        "numpy",
        "pandas",
        "polars",
        "scipy",
        "sklearn",
        "statsmodels",
        "research_platform.io",
        "research_platform.viz",
        "research_platform.neuro",
        "research_platform.core",
        "research_platform.bids",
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

    env = dict(os.environ)
    env["PYTHONPATH"] = "packages/research-analysis/src"
    script = (
        "import sys\n"
        "before=set(sys.modules)\n"
        "import research_platform.analysis.tabular_associations\n"
        f"forbidden={forbidden_modules!r}\n"
        "imported=set(sys.modules)-before\n"
        "bad=[name for name in imported for forbidden_name in forbidden "
        "if name == forbidden_name or name.startswith(forbidden_name + '.')]\n"
        "raise SystemExit(1 if bad else 0)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(tabular_associations.__file__).parents[5],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_external_result_leaves_omitted_adjustment_evidence_unknown():
    row = _model_result_row()
    del row["covariate_ids"], row["covariate_columns"]
    result = run_tabular_association_multiplicity(_workflow_doc(), result_rows=[row])

    assert result.valid
    corrected, = result.result_rows
    assert corrected["covariate_ids"] == []
    assert corrected["covariate_columns"] is corrected["covariate_source_ids"] is None
    assert corrected["q_value"] == 0.02
    assert "supplied_family_only" in str(corrected["warnings"])


def test_external_result_checks_supplied_covariates_in_declared_order():
    doc = _workflow_doc()
    doc["sources"][0]["schema"]["columns"].append("adjustment-beta")
    doc["covariates"].append({
        "variable_id": "covariate-beta", "source_id": "source-alpha", "column_name": "adjustment-beta",
    })
    ids = ["covariate-beta", "covariate-alpha"]
    columns = ["adjustment-beta", "covariate-alpha"]
    doc["methods"][0]["covariate_ids"] = ids
    row = _model_result_row(covariate_ids=ids, covariate_columns=columns)
    result = run_tabular_association_multiplicity(doc, result_rows=[row])

    assert result.valid and result.result_rows[0]["q_value"] == 0.02
    assert result.result_rows[0]["covariate_ids"] == ids
    assert result.result_rows[0]["covariate_columns"] == columns
    for check in (plan_tabular_association_multiplicity, run_tabular_association_multiplicity):
        for reversed_ids, field in ((ids[::-1], "covariate_ids"), (None, "covariate_columns")):
            reversed_row = dict(row, covariate_ids=reversed_ids, covariate_columns=columns[::-1])
            rejected = check(doc, result_rows=[reversed_row])
            assert not rejected.valid
            assert field in str(rejected.errors)
            if check is run_tabular_association_multiplicity:
                assert all(item["q_value"] is None for item in rejected.result_rows)


@pytest.mark.parametrize("family_reference", ["method", "family"])
def test_external_family_withholds_adjustment_when_a_declared_method_is_missing(family_reference):
    doc = _workflow_doc()
    first = doc["methods"][0]
    doc["methods"].append(dict(first, method_id="method-beta"))
    doc["families"][0]["method_ids"] = ["method-alpha", "method-beta"] if family_reference == "family" else []
    if family_reference == "family":
        for method in doc["methods"]:
            del method["family_id"]

    rows = [
        _model_result_row(result_row_id="A", result_id="A", p_value=0.01),
        _model_result_row(result_row_id="B", result_id="B", p_value=0.04),
    ]
    for check in (plan_tabular_association_multiplicity, run_tabular_association_multiplicity):
        for policy in ("warn", "error"):
            result = check(doc, result_rows=rows, p_value_policy=policy)
            family = result.family_plan_rows[0]
            assert result.valid == (policy == "warn")
            assert not family["executable"] and family["code"] == "incomplete_family"
            assert "method-beta" in str(family["warnings"] or family["errors"])
            assert family["n_planned"] is family["n_matched"] is None
            if check is run_tabular_association_multiplicity:
                assert all(row["q_value"] is None and row["n_adjusted"] == 0 for row in result.result_rows)

    rows[1]["method_id"] = "method-beta"
    for ordered in (rows, rows[::-1]):
        result = run_tabular_association_multiplicity(doc, result_rows=ordered)
        assert result.valid and result.family_plan_rows[0]["code"] == "supplied_family_only"
        assert result.family_plan_rows[0]["n_planned"] is result.family_plan_rows[0]["n_matched"] is None
        expected = [0.02, 0.04] if ordered is rows else [0.04, 0.02]
        assert [row["q_value"] for row in result.result_rows] == expected
        assert all("supplied_family_only" in str(row["warnings"]) for row in result.result_rows)
