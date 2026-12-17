from __future__ import annotations

import ast
from dataclasses import dataclass
from itertools import permutations
import json
import math
import re
from pathlib import Path

import pytest

import research_platform.analysis.publication_tables as publication_tables
import research_platform.analysis.tabular_associations as tabular_associations
from research_platform.analysis.tabular_associations import (
    AssociationMultiplicityResultRow,
    AssociationPublicationTableRow,
    build_tabular_association_publication_tables,
    plan_tabular_association_publication_tables,
    run_tabular_association_multiplicity,
)


@dataclass(frozen=True)
class SyntheticAssociationRow:
    workflow_id: str
    result_row_id: str
    pair_id: str
    method_id: str
    method_kind: str
    method_name: str
    family_id: str
    source_id: str
    outcome_id: str
    predictor_id: str
    covariate_ids: tuple[str, ...]
    statistic_name: str
    statistic_value: float
    p_value: float
    n_used: int
    status: str = "ok"


def _association_row(**updates: object) -> dict[str, object]:
    row: dict[str, object] = {
        "workflow_id": "workflow-alpha",
        "result_row_id": "result-alpha",
        "pair_id": "pair-alpha",
        "method_id": "method-alpha",
        "method_kind": "correlation",
        "method_name": "pearson",
        "family_id": "family-alpha",
        "source_id": "source-alpha",
        "outcome_id": "outcome-alpha",
        "predictor_id": "predictor-alpha",
        "covariate_ids": ["covariate-alpha"],
        "statistic_name": "r",
        "statistic_value": 0.123456,
        "p_value": 0.012345,
        "n_used": 7,
        "status": "ok",
        "warnings": [],
        "errors": [],
    }
    row.update(updates)
    return row


def _workflow(n: int = 2) -> dict[str, object]:
    # Declare the full family independently of any later display subset.
    predictors = [f"x{i}" for i in range(1, n + 1)]
    return {
        "workflow_id": "sim",
        "backend": "records",
        "sources": [
            {
                "source_id": "s",
                "backend": "records",
                "schema": {"subject_id_column": "id", "columns": ["id", "y", *predictors]},
            }
        ],
        "outcomes": [{"variable_id": "y", "column_name": "y", "source_id": "s"}],
        "predictors": [
            {"variable_id": name, "column_name": name, "source_id": "s"} for name in predictors
        ],
        "methods": [
            {
                "method_id": "m",
                "method": "pearson",
                "family_id": "f",
                "outcome_ids": ["y"],
                "predictor_ids": predictors,
            }
        ],
        "families": [{"family_id": "f", "method_ids": ["m"]}],
        "multiple_testing": [{"family_id": "f", "method": "fdr_bh"}],
    }


def _pairs() -> list[dict[str, object]]:
    common = {"workflow_id": "sim", "family_id": "f", "method_id": "m", "source_id": "s", "outcome_id": "y"}
    return [
        dict(common, pair_id="A", predictor_id="x1", p_value=0.01),
        dict(common, pair_id="B", predictor_id="x2", p_value=0.80),
    ]


PUBLISHERS = (plan_tabular_association_publication_tables, build_tabular_association_publication_tables)


@pytest.mark.parametrize("publish", PUBLISHERS)
def test_reversed_pairs_keep_original_bh_adjustments(publish) -> None:
    rows = _pairs()
    result = run_tabular_association_multiplicity(_workflow(), result_rows=rows)
    assert result.valid, result.errors
    assert [row["q_value"] for row in result.result_rows] == pytest.approx([0.02, 0.80])
    publication = publish(rows[::-1], multiplicity_rows=result.result_rows)
    assert publication.valid, publication.errors
    assert [(row["pair_id"], row["p_value"], row["q_value"]) for row in publication.association_table_rows] == [
        ("B", 0.80, 0.80), ("A", 0.01, 0.02)
    ]


def test_adjusted_display_subset_cannot_be_recorrected_as_a_smaller_family():
    rows = _pairs()
    result = run_tabular_association_multiplicity(_workflow(), result_rows=rows)
    subset = build_tabular_association_publication_tables(rows[:1], multiplicity_rows=result.result_rows)
    assert subset.valid and subset.association_machine_rows[0]["q_value"] == 0.02
    for projection in (subset.association_table_rows, subset.association_machine_rows, subset.association_display_rows):
        replay = run_tabular_association_multiplicity(_workflow(), result_rows=json.loads(json.dumps(projection)))
        assert not replay.valid and "uncorrected" in str(replay.errors)
    raw = build_tabular_association_publication_tables(rows)
    assert run_tabular_association_multiplicity(_workflow(), result_rows=raw.association_machine_rows).valid


@pytest.mark.parametrize("publish", PUBLISHERS)
def test_raw_projection_cannot_clear_correction_or_identity_evidence(publish):
    rows = _pairs()
    corrections = run_tabular_association_multiplicity(_workflow(), result_rows=rows).result_rows
    subset = publish(rows[:1], multiplicity_rows=corrections)
    assert subset.association_machine_rows[0]["q_value"] == 0.02
    for invalid, code in (
        (subset.association_machine_rows[0], "already_adjusted"),
        (corrections[0], "already_adjusted"),
        (dict(rows[0], pair_id=" A "), "invalid_association_identity"),
        (dict(rows[0], comparison_family_id="other"), "invalid_association_identity"),
    ):
        for supplied in (None, corrections):
            for first in (rows[1], dict(rows[1], workflow_id="other")):
                result = publish([first, invalid], multiplicity_rows=supplied)
                _assert_invalid(result, code)
                assert result.input_summary_rows[0]["row_count"] == 2
                assert result.qc_table_rows[0]["input_row_index"] == 1
                assert not result.association_table_rows
                assert not result.association_display_rows and not result.association_machine_rows
    assert publish([dict(rows[0], q_value=0.25)]).valid


def test_bh_publication_preserves_probabilities_just_above_threshold() -> None:
    p = math.nextafter(0.05, 1.0)
    rows = [dict(_pairs()[0], pair_id=f"pair-{i}", predictor_id=f"x{i+1}", p_value=p) for i in range(23)]
    result = run_tabular_association_multiplicity(_workflow(23), result_rows=rows)
    assert result.valid, result.errors
    publication = build_tabular_association_publication_tables(rows[::-1], multiplicity_rows=result.result_rows)
    assert publication.valid, publication.errors
    for table in (result.result_rows, publication.association_table_rows):
        assert [(row["p_value"], row["q_value"]) for row in table] == [(p, p)] * 23


def test_publication_handoff_from_correlation_rows_and_manifest_is_json_tsv_safe(tmp_path: Path) -> None:
    association_rows = [
        SyntheticAssociationRow(
            workflow_id="workflow-alpha",
            result_row_id="result-alpha",
            pair_id="pair-alpha",
            method_id="method-alpha",
            method_kind="correlation",
            method_name="pearson",
            family_id="family-alpha",
            source_id="source-alpha",
            outcome_id="outcome-alpha",
            predictor_id="predictor-alpha",
            covariate_ids=("covariate-alpha",),
            statistic_name="r",
            statistic_value=0.123456,
            p_value=0.012345,
            n_used=7,
        )
    ]
    original_row = association_rows[0]
    multiplicity_rows = [
        {
            "workflow_id": "workflow-alpha",
            "result_row_id": "result-alpha",
            "family_id": "family-alpha",
            "p_value": 0.012345,
            "q_value": 0.045678,
            "status": "ok",
            "code": "adjusted",
        }
    ]
    qc_rows = [
        {
            "workflow_id": "workflow-alpha",
            "status": "ok",
            "code": "qc-alpha",
            "message": "Synthetic QC row.",
        }
    ]
    missingness_rows = [
        {
            "workflow_id": "workflow-alpha",
            "source_id": "source-alpha",
            "column_name": "outcome-alpha",
            "role": "outcome",
            "missing_count": 0,
            "nonmissing_count": 7,
            "total_count": 7,
            "status": "ok",
            "code": "missingness-alpha",
            "message": "Synthetic missingness row.",
        }
    ]
    provenance_rows = [{"workflow_id": "workflow-alpha", "key": "source_rowset", "value": "table-alpha"}]

    plan = plan_tabular_association_publication_tables(
        association_rows,
        multiplicity_rows=multiplicity_rows,
        qc_rows=qc_rows,
        missingness_rows=missingness_rows,
        provenance_rows=provenance_rows,
        source_rowset_names={"association_rows": "table-alpha"},
    ).to_dict()
    payload = build_tabular_association_publication_tables(
        association_rows,
        multiplicity_rows=multiplicity_rows,
        qc_rows=qc_rows,
        missingness_rows=missingness_rows,
        provenance_rows=provenance_rows,
        source_rowset_names={"association_rows": "table-alpha"},
    ).to_dict()

    assert plan["executed"] is False
    assert plan["plan_only"] is True
    assert payload["executed"] is True
    assert payload["plan_only"] is False
    assert payload["will_write"] is False
    assert payload["output_written"] is False
    assert payload["no_output_written"] is True
    assert payload["output_paths_written"] == []
    assert payload["association_table_rows"][0]["q_value"] == pytest.approx(0.045678)
    assert payload["association_table_rows"][0]["p_value"] == pytest.approx(0.012345)
    assert payload["association_machine_rows"][0]["statistic_value"] == pytest.approx(0.123456)
    assert payload["association_display_rows"][0]["statistic_value"] == "0.123"
    assert payload["association_machine_rows"][0]["q_value"] == pytest.approx(0.045678)
    assert payload["association_display_rows"][0]["q_value"] == "0.046"
    assert payload["input_summary_rows"][0]["source_rowset_name"] == "table-alpha"
    assert payload["qc_table_rows"][0]["code"] == "qc-alpha"
    assert payload["missingness_table_rows"][0]["missing_count"] == 0
    assert any(row["key"] == "source_rowset" for row in payload["provenance_table_rows"])
    assert payload["manifest_rows"][0]["association_result_row_count"] == 1
    assert payload["manifest_rows"][0]["output_paths_written"] == []
    assert original_row.p_value == pytest.approx(0.012345)
    assert not any(tmp_path.iterdir())
    json.dumps(payload, sort_keys=True, allow_nan=False)

    tsv_row = AssociationPublicationTableRow(
        workflow_id="workflow-alpha",
        method_id="method-alpha",
        method_kind="correlation",
        method_name="pearson",
        family_id="family-alpha",
        source_id="source-alpha",
        outcome_id="outcome-alpha",
        predictor_id="predictor-alpha",
        covariate_ids=("covariate-alpha",),
        statistic_name="r",
        statistic_value=0.5,
        p_value=0.01,
        q_value=0.02,
        n=7,
        n_used=7,
        n_total=7,
        status="ok",
        warnings=(),
        errors=(),
        result_row_id="result-alpha",
        pair_id="pair-alpha",
        input_row_index=0,
    ).to_tsv_row()
    assert all(isinstance(value, str) for value in tsv_row.values())
    assert tsv_row["output_written"] == "false"


@pytest.mark.parametrize("publish", PUBLISHERS)
def test_three_pairs_keep_adjustments_in_every_independent_order(publish) -> None:
    rows = _pairs()
    rows.append(dict(rows[0], pair_id="C", predictor_id="x3", p_value=0.08))
    expected = {"A": 0.03, "B": 0.80, "C": 0.12}
    result = run_tabular_association_multiplicity(_workflow(3), result_rows=rows)
    corrections = json.loads(json.dumps(result.to_dict(), allow_nan=False))["result_rows"]
    before = json.dumps((rows, corrections))
    for associations in permutations(rows):
        for adjustments in permutations(corrections):
            payload = publish(associations, multiplicity_rows=adjustments).to_dict()
            assert payload["valid"], payload["errors"]
            for table in ("association_table_rows", "association_machine_rows", "association_display_rows"):
                assert [row["pair_id"] for row in payload[table]] == [row["pair_id"] for row in associations]
                assert [float(row["q_value"]) for row in payload[table]] == pytest.approx(
                    [expected[row["pair_id"]] for row in associations]
                )
            for row in payload["association_table_rows"]:
                assert row["multiplicity_match_field"] == "pair_id"
                assert row["multiplicity_match_value"] == row["pair_id"]
                assert rows[row["multiplicity_input_row_index"]]["pair_id"] == row["pair_id"]
    assert json.dumps((rows, corrections)) == before


def test_subset_requires_original_family_and_keeps_inferred_family() -> None:
    rows = _pairs()
    for row in rows:
        del row["family_id"]
    result = run_tabular_association_multiplicity(_workflow(), result_rows=rows)
    corrections = [AssociationMultiplicityResultRow(**row) for row in result.result_rows]
    publication = build_tabular_association_publication_tables(rows[:1], multiplicity_rows=corrections[::-1])
    assert publication.valid
    assert len(publication.multiplicity_table_rows) == 2
    assert publication.association_machine_rows[0]["family_id"] == "f"
    assert publication.association_table_rows[0]["q_value"] == pytest.approx(0.02)
    assert publication.manifest_rows[0]["multiplicity_row_count"] == 2


@pytest.mark.parametrize("key", ["result_row_id", "pair_id", "row_id", "association_id", "result_id"])
def test_explicit_identifiers_can_repeat_in_distinct_families_and_methods(key) -> None:
    rows = [
        {key: "same", "family_id": family, "method_id": method, "p_value": 0.01}
        for family, method in (("f", "m"), ("g", "m"), ("f", "n"))
    ]
    corrections = [dict(row, q_value=q) for row, q in zip(rows, [0.02, 0.03, 0.04])]
    publication = build_tabular_association_publication_tables(rows[::-1], multiplicity_rows=corrections)
    assert publication.valid
    assert [row["q_value"] for row in publication.association_machine_rows] == pytest.approx([0.04, 0.03, 0.02])
    assert all(row[key] == "same" for row in publication.association_display_rows)
    assert all(row["multiplicity_match_field"] == key for row in publication.association_table_rows)
    assert all(row[key] == "same" for row in publication.multiplicity_table_rows)


def test_regression_with_explicit_pair_id_never_backfills_raw_p_from_correction() -> None:
    row = _association_row(method_kind="regression", method_name="regression", statistic_value=1.234567, p_value=None)
    correction = {"pair_id": "pair-alpha", "p_value": 0.01, "q_value": 0.02}
    payload = build_tabular_association_publication_tables([row], multiplicity_rows=[correction]).to_dict()
    assert payload["valid"]
    assert payload["association_table_rows"][0]["p_value"] is None
    assert payload["association_table_rows"][0]["q_value"] == 0.02
    assert payload["association_machine_rows"][0]["statistic_value"] == pytest.approx(1.234567)
    assert payload["association_display_rows"][0]["statistic_value"] == "1.235"


def _assert_invalid(publication, code) -> None:
    payload = publication.to_dict()
    assert not payload["valid"]
    assert payload["status"] == "error"
    assert payload["errors"]
    assert payload["qc_table_rows"][0]["code"] == code
    assert payload["qc_table_rows"][0]["message"] in payload["errors"]
    assert all(row["status"] == "error" and row["errors"] for row in payload["manifest_rows"])
    assert payload["no_output_written"] and not payload["output_paths_written"]
    assert not payload["multiplicity_table_rows"]
    assert all(row["q_value"] is None for row in payload["association_table_rows"])
    assert all(row["q_value"] is None for row in payload["association_machine_rows"])
    assert all(row["q_value"] == "" for row in payload["association_display_rows"])
    json.dumps(payload, sort_keys=True, allow_nan=False)


@pytest.mark.parametrize("publish", PUBLISHERS)
@pytest.mark.parametrize(
    "changes, code",
    [
        ({"workflow_id": "different"}, "invalid_association_identity"),
        ({"family_id": "f"}, "unmatched_correction"),
        ({"comparison_family_id": "f"}, "invalid_association_identity"),
        ({"multiple_testing_family_id": "f"}, "invalid_association_identity"),
        ({"method_id": "m"}, "unmatched_correction"),
        ({"method_kind": "regression"}, "conflicting_identity"),
        ({"method_name": "spearman"}, "conflicting_identity"),
        ({"correlation_method": "spearman"}, "invalid_association_identity"),
        ({"association_method": "spearman"}, "invalid_association_identity"),
        ({"source_id": "s"}, "conflicting_identity"),
        ({"predictor_id": "x"}, "conflicting_identity"),
        ({"outcome_id": "y"}, "conflicting_identity"),
        ({"covariate_ids": []}, "conflicting_identity"),
        ({"covariate_id": "z"}, "invalid_association_identity"),
        ({"result_row_id": "other"}, "conflicting_identity"),
        ({"pair_id": "other"}, "conflicting_identity"),
        ({"p_value": 0.02}, "conflicting_p_value"),
        ({"p_value": -1}, "conflicting_p_value"),
        ({"status": "deferred"}, "invalid_association_identity"),
        ({"status": "error"}, "invalid_association_identity"),
        ({"errors": ["failure"]}, "invalid_association_identity"),
        ({"code": "not_adjusted"}, "invalid_correction"),
        ({"p_value": math.nan}, "conflicting_p_value"),
        ({"correction_method": "none"}, "invalid_correction"),
        ({"multiple_testing_method": "holm", "correction_method": "fdr_bh"}, "invalid_correction"),
        ({"p_value_field": []}, "invalid_p_field"),
        ({"executed": 0}, "invalid_association_identity"),
        ({"q_value": None}, "invalid_q_value"),
        ({"q_value": 1.01}, "invalid_q_value"),
    ],
)
def test_conflicts_in_any_shared_evidence_invalidate_corrections(publish, changes, code) -> None:
    row = _association_row()
    correction = dict(row, q_value=0.03)
    publication = publish([row], multiplicity_rows=[correction | changes], workflow_id="workflow-alpha")
    _assert_invalid(publication, code)
    assert publication.association_table_rows[0]["p_value"] == row["p_value"]


@pytest.mark.parametrize("publish", PUBLISHERS)
def test_no_fallback_by_index_position_or_equal_p_and_no_reuse(publish) -> None:
    base = {"workflow_id": "sim", "p_value": 0.01, "input_row_index": 8}
    a = dict(base, pair_id="A")
    b = dict(base, pair_id="B")
    corrected = dict(a, q_value=0.03)
    for rows, corrections, code in [
        ([base], [dict(base, q_value=0.03)], "missing_identity"),
        ([a], [dict(base, q_value=0.03)], "missing_identity"),
        ([dict(base, result_row_id="A")], [corrected], "unmatched_correction"),
        ([dict(base, result_id="A")], [dict(base, result_row_id="A", q_value=0.03)], "unmatched_correction"),
        ([b], [corrected], "unmatched_correction"),
        ([a, b], [corrected], "unmatched_correction"),
        ([a], [], "unmatched_correction"),
        ([a], [corrected, dict(b, q_value=0.02)], "extra_correction"),
        ([a, a], [corrected], "duplicate_identity"),
        ([a], [corrected, corrected], "duplicate_identity"),
        ([a, dict(base, row_id="B")], [dict(corrected, row_id="B")], "unmatched_correction"),
        ([dict(a, row_id="B")], [corrected, dict(base, row_id="B", q_value=0.02)], "unmatched_correction"),
    ]:
        _assert_invalid(publish(rows, multiplicity_rows=corrections), code)


@pytest.mark.parametrize("publish", PUBLISHERS)
def test_stale_associations_and_mixed_or_damaged_families_fail_closed(publish) -> None:
    workflow = _workflow()
    workflow["methods"][0].update(method="partial_correlation", covariate_ids=["z"])
    workflow["sources"][0]["schema"]["columns"].append("z")
    workflow["covariates"] = [{"variable_id": "z", "source_id": "s", "column_name": "z"}]
    rows = [dict(row, covariate_ids=["z"]) for row in _pairs()]
    rows[0].update(outcome_source_id="s", predictor_column="x1", covariate_columns=["z"])
    corrections = run_tabular_association_multiplicity(workflow, result_rows=rows).result_rows
    other = run_tabular_association_multiplicity(
        workflow, result_rows=[dict(rows[0], p_value=0.07), rows[1]]
    ).result_rows
    stripped = [{key: value for key, value in row.items() if key != "family_digest"} for row in corrections]
    for damaged in [
        corrections[:1],
        [corrections[0], other[1]],
        [corrections[0], dict(corrections[1], q_value=0.50)],
        [corrections[0], dict(corrections[1], n_adjusted=1)],
        stripped,
    ]:
        _assert_invalid(publish(rows[:1], multiplicity_rows=damaged), "invalid_correction_family")
    for changes in ({"predictor_column": "x2"}, {"outcome_source_id": "other"}, {"covariate_columns": []}):
        _assert_invalid(publish([rows[0] | changes], multiplicity_rows=corrections), "conflicting_identity")
    changed = [dict(rows[0], p_value=0.05), rows[1]]
    publication = publish(changed, multiplicity_rows=corrections)
    _assert_invalid(publication, "conflicting_p_value")
    assert publication.association_table_rows[0]["p_value"] == 0.05


@pytest.mark.parametrize("publish", PUBLISHERS)
def test_custom_p_field_and_workflow_conflicts_keep_raw_evidence(publish) -> None:
    rows = _pairs()
    for row in rows:
        row["raw_p"] = row.pop("p_value")
    result = run_tabular_association_multiplicity(_workflow(), result_rows=rows, p_value_field="raw_p")
    publication = publish(rows, multiplicity_rows=result.result_rows)
    assert publication.valid
    assert publication.association_table_rows[0]["p_value"] == 0.01
    changed = [dict(rows[0], raw_p=0.15)]
    _assert_invalid(publish(changed, multiplicity_rows=result.result_rows), "conflicting_p_value")
    other = [dict(rows[0], workflow_id="other", p_value=0.01)]
    publication = publish(other, multiplicity_rows=result.result_rows)
    _assert_invalid(publication, "conflicting_workflow")
    assert publication.association_table_rows[0]["p_value"] == 0.01
    assert publish([{"p_value": 0.04}], multiplicity_rows=None).valid


@pytest.mark.parametrize("publish", PUBLISHERS)
def test_custom_p_fields_checked_on_both_sides(publish) -> None:
    row = {"pair_id": "A", "p_value": None, "raw_p": 0.01}
    correction = {"pair_id": "A", "p_value_field": "raw_p", "raw_p": 0.01, "q_value": 0.02}
    publication = publish([row], multiplicity_rows=[correction])
    assert publication.valid
    assert publication.association_machine_rows[0]["p_value"] == 0.01
    assert publication.multiplicity_table_rows[0]["p_value"] == 0.01
    reverse = publish([dict(row, p_value_field="raw_p")], multiplicity_rows=[dict(row, raw_p=0.65, q_value=0.85)])
    _assert_invalid(reverse, "conflicting_p_value")
    for changes in ({"raw_p": 0.65, "q_value": 0.85}, {"p_value": 0.02}, {"raw_p": math.inf}):
        _assert_invalid(publish([row], multiplicity_rows=[correction | changes]), "conflicting_p_value")


@pytest.mark.parametrize("publish", PUBLISHERS)
def test_p_and_q_outside_float_range_invalidate_corrections(publish) -> None:
    row = {"pair_id": "A", "p_value": 0.01}
    correction = dict(row, q_value=0.02)
    for key, code in (("p_value", "conflicting_p_value"), ("q_value", "invalid_q_value")):
        _assert_invalid(publish([row], multiplicity_rows=[correction | {key: 10**500}]), code)
    _assert_invalid(publish([dict(row, p_value=10**500)], multiplicity_rows=[correction]), "conflicting_p_value")


@pytest.mark.parametrize("key", [
    "n", "n_rows", "n_used", "n_total", "observation_count", "participant_count", "cluster_count",
])
def test_same_hypothesis_and_p_value_with_a_changed_count_rejects_the_correction(key) -> None:
    row = _pairs()[0] | {key: 101}
    result = run_tabular_association_multiplicity(_workflow(1), result_rows=[row])
    assert result.valid
    for publish in PUBLISHERS:
        stale = publish([row | {key: 2}], multiplicity_rows=result.result_rows)
        _assert_invalid(stale, "conflicting_identity")


def test_declared_variable_sources_and_columns_survive_sparse_corrections() -> None:
    row = _pairs()[0]
    result = run_tabular_association_multiplicity(_workflow(1), result_rows=[row])
    for key in ("predictor_column", "outcome_column", "predictor_source_id", "outcome_source_id"):
        stale = build_tabular_association_publication_tables([row | {key: "other"}], multiplicity_rows=result.result_rows)
        _assert_invalid(stale, "conflicting_identity")


@pytest.mark.parametrize("publish", PUBLISHERS)
def test_family_only_correction_retains_declared_variable_evidence_without_method(publish) -> None:
    row = _pairs()[0]
    del row["method_id"]
    workflow = _workflow(1)
    assert run_tabular_association_multiplicity(workflow, result_rows=[row]).result_rows[0]["q_value"] is None
    workflow["methods"] = []
    workflow["families"] = []
    result = run_tabular_association_multiplicity(workflow, result_rows=[row])
    assert "supplied_family_only" in str(result.warnings)
    published = publish([row], multiplicity_rows=result.result_rows)
    assert "supplied_family_only" in str(published.association_table_rows[0]["warnings"])
    assert result.valid
    assert result.result_rows[0]["method_id"] is None
    assert publish([row], multiplicity_rows=result.result_rows).valid
    for key in ("predictor_column", "outcome_column", "predictor_source_id", "outcome_source_id"):
        stale = publish([row | {key: "other"}], multiplicity_rows=result.result_rows)
        _assert_invalid(stale, "conflicting_identity")


@pytest.mark.parametrize("publish", PUBLISHERS)
def test_sparse_regression_preserves_covariate_columns_and_sources(publish) -> None:
    workflow = _workflow(1)
    workflow["methods"][0].update(method="regression", covariate_ids=["z"])
    workflow["sources"][0]["schema"]["columns"].append("adjustment")
    workflow["covariates"] = [{"variable_id": "z", "source_id": "s", "column_name": "adjustment"}]
    row = dict(_pairs()[0], covariate_ids=["z"])
    result = run_tabular_association_multiplicity(workflow, result_rows=[row])
    assert result.valid, result.errors
    assert publish([row], multiplicity_rows=result.result_rows).valid
    for key in ("covariate_columns", "covariate_source_ids", "covariate_column", "covariate_source_id"):
        changed = row | {key: "other" if not key.endswith("s") else ["other"]}
        _assert_invalid(publish([changed], multiplicity_rows=result.result_rows), "conflicting_identity")
        assert not run_tabular_association_multiplicity(workflow, result_rows=[changed]).valid
    conflicting = dict(row, covariate_columns=["adjustment"], covariate_column="other")
    _assert_invalid(publish([conflicting], multiplicity_rows=result.result_rows), "invalid_association_identity")


@pytest.mark.parametrize("publish", PUBLISHERS)
def test_used_count_cannot_exceed_total_in_one_row_or_across_matched_rows(publish) -> None:
    row = _pairs()[0]
    bad = dict(row, n_used=20, n_total=10)
    assert not run_tabular_association_multiplicity(_workflow(), result_rows=[bad]).valid
    assert not publish([bad]).valid
    for association, correction in [
        (bad, row), (row, bad), (dict(row, n_used=20), dict(row, n_total=10)),
        (dict(row, n_total=10), dict(row, n_used=20)),
    ]:
        publication = publish([association], multiplicity_rows=[dict(correction, q_value=0.02)])
        assert not publication.valid
        assert "n_used" in publication.errors[0] and "n_total" in publication.errors[0]
        assert publication.association_machine_rows[0]["q_value"] is None


@pytest.mark.parametrize("key", ["statistic_value", "effect_size", "coefficient", "model_fit_metric_value"])
def test_integral_estimate_text_retains_identity_in_producer_and_external_corrections(key):
    value = 2**53 + 1
    row = _pairs()[0] | {key: f"{value}.0"}
    produced = run_tabular_association_multiplicity(_workflow(1), result_rows=[row])
    assert produced.result_rows[0][key] == value
    for corrections in (produced.result_rows, [dict(row, q_value=0.01)]):
        for publish in PUBLISHERS:
            result = publish([row], multiplicity_rows=corrections)
            assert result.valid, result.errors
            table = result.association_table_rows[0]
            assert table.get(key, table["extra_fields"].get(key)) == value
            _assert_invalid(publish([row | {key: value - 1}], multiplicity_rows=corrections), "conflicting_identity")


@pytest.mark.parametrize("value", ["1e-800", "-1e-800", "1.00000000000000001"])
def test_original_bounds_apply_to_raw_publication_and_external_correction(value):
    row = _pairs()[0]
    for publish in PUBLISHERS:
        raw = publish([dict(row, p_value=value)])
        assert raw.association_machine_rows[0]["p_value"] is None and raw.warnings
        _assert_invalid(publish([row], multiplicity_rows=[dict(row, q_value=value)]), "invalid_q_value")


@pytest.mark.parametrize("changes", [
    {"p_value_field": "raw_p", "raw_p": 0.95},
    {"p_value_field": " raw_p ", "raw_p": 0.95},
    {"p_value_field": "q_value", "p_value": None, "q_value": 0.08},
])
def test_raw_p_field_must_be_unambiguous(changes):
    row = _pairs()[0] | changes
    assert not run_tabular_association_multiplicity(_workflow(1), result_rows=[row]).valid
    for publish in PUBLISHERS:
        result = publish([row])
        assert result.warnings or result.errors
        assert result.association_machine_rows[0]["p_value"] is None


def test_local_identifiers_require_enough_shared_scope_to_disambiguate():
    rows = [
        {"pair_id": "term", "method_id": m, "family_id": f, "p_value": 0.04}
        for m, f in (("first", "f"), ("second", "g"))
    ]
    corrections = [dict(rows[0], q_value=0.05), dict(rows[1], q_value=0.09)]
    for publish in PUBLISHERS:
        result = publish(rows[::-1], multiplicity_rows=corrections)
        assert [row["q_value"] for row in result.association_machine_rows] == [0.09, 0.05]
        assert publish([dict(rows[0], family_id=None), rows[1]], multiplicity_rows=corrections).valid
        ambiguous = dict(rows[0], method_id=None, family_id=None)
        _assert_invalid(publish([ambiguous, rows[1]], multiplicity_rows=corrections), "duplicate_identity")


@pytest.mark.parametrize("change", [
    {"workflow_id": " sim"}, {"pair_id": "A "}, {"method_id": " m"}, {"family_id": "f "},
    {"predictor_id": "x1 "}, {"outcome_id": " y"}, {"source_id": " s"}, {"covariate_id": " z"},
    {"comparison_family_id": " f"}, {"covariate_ids": ["z "]},
])
def test_padded_identifiers_cannot_be_rebound_to_another_hypothesis(change):
    row = _pairs()[0]
    correction = dict(row, q_value=0.02)
    assert not run_tabular_association_multiplicity(_workflow(), result_rows=[row | change]).valid
    for publish in PUBLISHERS:
        _assert_invalid(publish([row | change], multiplicity_rows=[correction]), "invalid_association_identity")
        _assert_invalid(publish([row], multiplicity_rows=[correction | change]), "invalid_association_identity")


def test_count_above_float_precision_survives_publication() -> None:
    n = 2**53 + 1
    row = dict(_pairs()[0], n=str(n))
    result = run_tabular_association_multiplicity(_workflow(1), result_rows=[row])
    publication = build_tabular_association_publication_tables([row], multiplicity_rows=result.result_rows)
    assert publication.valid
    assert publication.association_machine_rows[0]["n"] == n
    assert publication.association_display_rows[0]["n"] == str(n)


def test_only_n_and_n_rows_are_aliases() -> None:
    row = dict(_pairs()[0], n=None, n_rows="101", n_used=98, n_total=110)
    result = run_tabular_association_multiplicity(_workflow(1), result_rows=[row])
    assert result.valid
    assert result.result_rows[0]["n"] == 101
    publish = build_tabular_association_publication_tables
    matched = publish([row], multiplicity_rows=result.result_rows)
    assert matched.valid
    assert matched.association_machine_rows[0]["n"] == 101
    assert publish([dict(_pairs()[0], n=101)], multiplicity_rows=result.result_rows).valid
    _assert_invalid(publish([dict(_pairs()[0], n=2)], multiplicity_rows=result.result_rows), "conflicting_identity")
    _assert_invalid(publish([dict(row, n=2)], multiplicity_rows=result.result_rows), "invalid_association_identity")


@pytest.mark.parametrize("value", [True, -1, 1.5, "1.0000000000000000001", math.inf])
def test_invalid_count_is_never_rounded_or_ignored(value) -> None:
    row = _pairs()[0]
    bad = dict(row, n_used=value)
    result = run_tabular_association_multiplicity(_workflow(), result_rows=[bad])
    assert not result.valid
    for association, correction in ((bad, row), (row, bad)):
        stale = build_tabular_association_publication_tables([association], multiplicity_rows=[dict(correction, q_value=0.02)])
        _assert_invalid(stale, "invalid_association_identity")


def test_changed_statistic_with_same_raw_p_invalidates_producer_corrections() -> None:
    rows = [dict(_pairs()[0], statistic_value=0.35)]
    result = run_tabular_association_multiplicity(_workflow(1), result_rows=rows)
    changed = [dict(rows[0], statistic_value=-0.35)]
    payload = build_tabular_association_publication_tables(changed, multiplicity_rows=result.result_rows)
    _assert_invalid(payload, "conflicting_identity")


@pytest.mark.parametrize("publish", PUBLISHERS)
@pytest.mark.parametrize("flags", [
    {"valid": False}, {"errors": ["failed"]}, {"plan_only": True}, {"executed": False}, {"status": "deferred"},
])
def test_unadjusted_publication_checks_execution_and_status(publish, flags):
    result = publish([_association_row(**flags)])
    _assert_invalid(result, "invalid_association_identity")
    assert result.association_table_rows[0]["statistic_value"] is None
    assert result.association_table_rows[0]["p_value"] is None


@pytest.mark.parametrize("publish", PUBLISHERS)
def test_failed_analysis_cannot_reenter_publication_with_supplied_statistics(publish):
    workflow = _workflow()
    rows = [{"id": 1, "y": i, "x1": i, "x2": i, "x3": i} for i in range(5)]
    result = tabular_associations.run_tabular_association_correlations(workflow, source_rows_by_id={"s": rows})
    failed = result.result_rows[0]
    assert failed["status"] == "error" and failed["statistic_value"] is None
    diagnostics = publish([failed])
    assert diagnostics.association_table_rows[0]["status"] == "error"
    assert diagnostics.association_table_rows[0]["errors"] == failed["errors"]
    row = dict(failed, p_value=0.01, statistic_value=0.7, coefficient=0.7, q_value=0.03)
    assert not run_tabular_association_multiplicity(workflow, result_rows=[row]).valid
    for corrections in (None, [dict(row, status="ok", errors=[])]):
        publication = publish([row], multiplicity_rows=corrections)
        assert not publication.valid and publication.errors
        assert not publication.multiplicity_table_rows
        for table in (publication.association_table_rows, publication.association_machine_rows):
            for item in table:
                assert item["statistic_value"] is item["p_value"] is item["q_value"] is None
                assert not item.get("extra_fields", {}).get("coefficient")


def test_missing_multiplicity_rows_preserve_supplied_p_and_leave_q_missing() -> None:
    payload = build_tabular_association_publication_tables([_association_row(p_value=0.025)]).to_dict()

    assert payload["association_table_rows"][0]["p_value"] == pytest.approx(0.025)
    assert payload["association_table_rows"][0]["q_value"] is None
    assert payload["multiplicity_table_rows"] == []
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_multiple_workflow_ids_require_explicit_override() -> None:
    error_payload = build_tabular_association_publication_tables(
        [_association_row(workflow_id="workflow-alpha")],
        qc_rows=[{"workflow_id": "workflow-beta", "status": "ok"}],
    ).to_dict()
    override_payload = build_tabular_association_publication_tables(
        [_association_row(workflow_id="workflow-alpha")],
        qc_rows=[{"workflow_id": "workflow-beta", "status": "ok"}],
        workflow_id="workflow-alpha",
    ).to_dict()

    assert error_payload["valid"] is False
    assert error_payload["status"] == "error"
    assert "Multiple workflow_id values" in error_payload["errors"][0]
    assert override_payload["valid"] is True
    assert override_payload["workflow_id"] == "workflow-alpha"
    assert any("overrides" in warning for warning in override_payload["warnings"])


def test_nonfinite_values_are_normalized_to_json_safe_missing_values() -> None:
    payload = build_tabular_association_publication_tables(
        [
            _association_row(
                statistic_value=math.nan,
                p_value=math.inf,
            )
        ],
        multiplicity_rows=[
            {"workflow_id": "workflow-alpha", "result_row_id": "result-alpha", "q_value": math.inf}
        ],
    ).to_dict()

    assert payload["association_table_rows"][0]["statistic_value"] is None
    assert payload["association_table_rows"][0]["p_value"] is None
    assert payload["association_table_rows"][0]["q_value"] is None
    assert payload["association_display_rows"][0]["statistic_value"] == ""
    assert payload["association_machine_rows"][0]["statistic_value"] is None
    json.dumps(payload, sort_keys=True, allow_nan=False)


@pytest.mark.parametrize("encode", [
    tabular_associations._json_safe, tabular_associations._publication_json_safe, publication_tables._json_safe,
])
def test_scalar_json_conversion_preserves_precision_and_dataclass_precedence(encode) -> None:
    @dataclass
    class Label(str):
        code: str

    values = [None, False, True, "label", 2**64 + 1, 0.1234567890123456]
    encoded = encode({"nested": (values, Label("text"))})
    assert encoded == {"nested": [values, {"code": "text"}]}
    assert type(encoded["nested"][0][4]) is int
    if encode is tabular_associations._publication_json_safe:
        assert encode([math.nan, math.inf]) == [None, None]
    else:
        with pytest.raises(ValueError):
            encode([math.nan])


def test_publication_handoff_has_no_forbidden_imports_or_study_specific_constants() -> None:
    forbidden_modules = (
        "numpy",
        "pandas",
        "polars",
        "scipy",
        "sklearn",
        "statsmodels",
        "research_platform.core",
        "research_platform.neuro",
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


@pytest.mark.parametrize("publish", PUBLISHERS)
def test_publication_keeps_repeated_observation_diagnostics(publish):
    workflow = _workflow(1)
    workflow["duplicate_subject_policy"] = {"key_columns": ["id", "visit"]}
    rows = [
        {"id": f"person-{person}", "visit": visit, "y": person + visit, "x1": person}
        for person in range(4) for visit in range(2)
    ]
    result = tabular_associations.run_tabular_association_correlations(workflow, source_rows_by_id={"s": rows})
    source = result.result_rows[0]
    assert source["participant_count"] == source["repeated_observation_count"] == 4
    assert "repeated_observations" in str(source["warnings"])

    legacy = {key: value for key, value in source.items()
              if key not in ("participant_count", "repeated_observation_count")}
    publication = publish([source, legacy])
    assert publication.valid
    for rows in (publication.association_table_rows, publication.association_machine_rows):
        assert rows[0]["n_used"] == 8
        assert rows[0]["participant_count"] == rows[0]["repeated_observation_count"] == 4
        assert rows[1]["participant_count"] is rows[1]["repeated_observation_count"] is None
        assert all("repeated_observations" in str(row["warnings"]) for row in rows)
    display = publication.association_display_rows
    assert display[0]["participant_count"] == display[0]["repeated_observation_count"] == "4"
    assert display[1]["participant_count"] == display[1]["repeated_observation_count"] == ""


@pytest.mark.parametrize("publish", PUBLISHERS)
@pytest.mark.parametrize("corrected", [False, True])
def test_publication_distinguishes_zero_missing_and_invalid_repeat_counts(publish, corrected):
    row = _pairs()[0]
    options = {}
    if corrected:
        options["multiplicity_rows"] = run_tabular_association_multiplicity(_workflow(1), result_rows=[row]).result_rows
    for count in (None, 0):
        result = publish([dict(row, repeated_observation_count=count)], **options)
        assert result.valid
        assert result.association_machine_rows[0]["repeated_observation_count"] == count
        assert result.association_display_rows[0]["repeated_observation_count"] == ("" if count is None else "0")
    for invalid in (-1, 2.5, "2.0000000000000001", True):
        result = publish([dict(row, repeated_observation_count=invalid)], **options)
        _assert_invalid(result, "invalid_association_identity")
