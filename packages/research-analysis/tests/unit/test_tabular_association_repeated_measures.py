from __future__ import annotations

import ast
from decimal import Decimal
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import research_platform.analysis.tabular_associations as tabular_associations
from research_platform.analysis.tabular_associations import (
    RepeatedMeasuresDesignQcRow,
    plan_tabular_association_repeated_measures,
    run_tabular_association_repeated_measures_design_qc,
)


def _source_alpha(path: str | None = None) -> dict[str, object]:
    source: dict[str, object] = {
        "source_id": "source-alpha",
        "format": "tsv",
        "schema": {
            "subject_id_column": "participant-id",
            "timepoint_column": "timepoint-alpha",
            "columns": [
                {"column_name": "participant-id", "value_type": "categorical", "role": "subject_identifier"},
                {"column_name": "timepoint-alpha", "value_type": "categorical", "role": "timepoint_identifier"},
                {"column_name": "factor-alpha", "value_type": "categorical", "role": "repeated_factor"},
                {"column_name": "outcome-alpha", "value_type": "numeric", "role": "outcome"},
                {"column_name": "predictor-alpha", "value_type": "numeric", "role": "predictor"},
                {"column_name": "covariate-alpha", "value_type": "numeric", "role": "covariate"},
                {"column_name": "group-alpha", "value_type": "categorical", "role": "grouping"},
                {"column_name": "cluster-alpha", "value_type": "categorical", "role": "cluster"},
            ],
        },
    }
    if path is not None:
        source["path"] = path
    return source


def _workflow_doc(*, method_name: str = "repeated_measures", path: str | None = None) -> dict[str, object]:
    return {
        "workflow_id": "workflow-alpha",
        "sources": [_source_alpha(path=path)],
        "outcomes": [
            {"variable_id": "outcome-alpha", "source_id": "source-alpha", "column_name": "outcome-alpha"}
        ],
        "predictors": [
            {"variable_id": "predictor-alpha", "source_id": "source-alpha", "column_name": "predictor-alpha"}
        ],
        "covariates": [
            {"variable_id": "covariate-alpha", "source_id": "source-alpha", "column_name": "covariate-alpha"}
        ],
        "groupings": [
            {"variable_id": "group-alpha", "source_id": "source-alpha", "column_name": "group-alpha"}
        ],
        "repeated_measures": {
            "source_id": "source-alpha",
            "subject_id_column": "participant-id",
            "timepoint_column": "timepoint-alpha",
            "unit_columns": ["participant-id", "timepoint-alpha"],
            "metadata": {
                "repeated_factor_columns": ["factor-alpha"],
                "cluster_columns": ["cluster-alpha"],
            },
        },
        "methods": [
            {
                "method_id": "method-alpha",
                "method": method_name,
                "outcome_ids": ["outcome-alpha"],
                "predictor_ids": ["predictor-alpha"],
                "covariate_ids": ["covariate-alpha"],
                "grouping_ids": ["group-alpha"],
                "metadata": {
                    "formula_like": "outcome-alpha ~ predictor-alpha + covariate-alpha",
                    "fixed_effect_term_ids": ["predictor-alpha", "covariate-alpha"],
                    "random_effects": {"participant-id": "random-intercept"},
                },
            }
        ],
    }


def _balanced_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for participant_id, cluster_id in (("participant-a", "cluster-alpha"), ("participant-b", "cluster-beta")):
        rows.append(
            {
                "participant-id": participant_id,
                "timepoint-alpha": "timepoint-alpha",
                "factor-alpha": "timepoint-alpha",
                "outcome-alpha": "1",
                "predictor-alpha": "2",
                "covariate-alpha": "3",
                "group-alpha": "group-alpha",
                "cluster-alpha": cluster_id,
            }
        )
        rows.append(
            {
                "participant-id": participant_id,
                "timepoint-alpha": "timepoint-beta",
                "factor-alpha": "timepoint-beta",
                "outcome-alpha": "2",
                "predictor-alpha": "3",
                "covariate-alpha": "4",
                "group-alpha": "group-alpha",
                "cluster-alpha": cluster_id,
            }
        )
    return rows


def _problem_rows() -> list[dict[str, object]]:
    base = {
        "factor-alpha": "timepoint-alpha",
        "outcome-alpha": "1",
        "covariate-alpha": "3",
        "group-alpha": "group-alpha",
    }
    return [
        {"participant-id": "participant-a", "timepoint-alpha": "timepoint-alpha", **base},
        {"participant-id": "participant-a", "timepoint-alpha": "timepoint-alpha", **base},
        {"participant-id": "participant-b", "timepoint-alpha": "timepoint-alpha", **base},
        {"participant-id": "", "timepoint-alpha": "timepoint-beta", "factor-alpha": "timepoint-beta", **base},
        {"participant-id": "participant-c", "timepoint-alpha": "", **base},
    ]


def _codes(payload: dict[str, object]) -> set[str]:
    return {str(row["code"]) for row in payload["qc_rows"]}  # type: ignore[index]


def test_repeated_measures_method_declarations_produce_plan_rows_without_fitting() -> None:
    payload = plan_tabular_association_repeated_measures(_workflow_doc()).to_dict()

    plan_row = payload["model_plan_rows"][0]
    assert plan_row["method_name"] == "repeated_measures"
    assert plan_row["method_kind"] == "repeated_measures"
    assert plan_row["executable"] is False
    assert plan_row["deferred"] is True
    assert plan_row["code"] == "model_fitting_deferred"
    assert payload["will_write"] is False
    assert payload["output_written"] is False
    assert payload["no_output_written"] is True
    assert payload["output_paths_written"] == []
    assert {"p_value", "q_value", "confidence_interval", "effect_size", "residuals"}.isdisjoint(plan_row)
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_mixed_model_plan_preserves_formula_fixed_and_random_metadata_only() -> None:
    payload = plan_tabular_association_repeated_measures(_workflow_doc(method_name="mixed_model")).to_dict()

    plan_row = payload["model_plan_rows"][0]
    assert plan_row["method_name"] == "mixed_model"
    assert plan_row["formula_metadata"] == {"formula_like": "outcome-alpha ~ predictor-alpha + covariate-alpha"}
    assert plan_row["fixed_effect_term_ids"] == ["predictor-alpha", "covariate-alpha"]
    assert plan_row["random_effect_metadata"] == {"random_effects": {"participant-id": "random-intercept"}}
    assert plan_row["runtime_backend"] == "records"
    assert "result_rows" not in payload
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_supplied_long_format_records_produce_design_and_factor_summaries(tmp_path: Path) -> None:
    source_path = tmp_path / "source-alpha.tsv"
    payload = run_tabular_association_repeated_measures_design_qc(
        _workflow_doc(method_name="mixed_model", path=str(source_path)),
        source_rows_by_id={"source-alpha": _balanced_rows()},
    ).to_dict()

    summary = payload["design_summary_rows"][0]
    assert summary["row_count"] == 4
    assert summary["observation_count"] == 4
    assert summary["participant_count"] == 2
    assert summary["cluster_count"] == 2
    assert summary["min_observations_per_participant"] == 2
    assert summary["max_observations_per_participant"] == 2
    assert summary["balanced_design"] is True
    factors = {row["factor_column"]: row for row in payload["factor_summary_rows"]}
    assert factors["timepoint-alpha"]["levels"] == ["timepoint-alpha", "timepoint-beta"]
    assert factors["factor-alpha"]["participants_by_level"] == {"timepoint-alpha": 2, "timepoint-beta": 2}
    assert "model_fitting_deferred" in _codes(payload)
    assert payload["no_output_written"] is True
    assert payload["output_paths_written"] == []
    assert not source_path.exists()
    assert any(row["model_fitting_deferred"] is True for row in payload["provenance_rows"])
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_design_qc_reports_duplicate_missing_singleton_imbalanced_and_missing_columns() -> None:
    payload = run_tabular_association_repeated_measures_design_qc(
        _workflow_doc(method_name="mixed_model"),
        source_rows_by_id={"source-alpha": _problem_rows()},
    ).to_dict()

    codes = _codes(payload)
    assert payload["status"] == "error"
    assert "duplicate_repeated_unit_rows" in codes
    assert "missing_participant_ids" in codes
    assert "missing_repeated_keys" in codes
    assert "singleton_participants" in codes
    assert "insufficient_repeated_observations" in codes
    assert "repeated_design_not_assessable" in codes
    assert "imbalanced_repeated_design" not in codes
    assert "missing_required_predictor_column" in codes
    assert "missing_required_cluster_column" in codes
    summary = payload["design_summary_rows"][0]
    assert summary["duplicate_repeated_unit_count"] == 1
    assert summary["missing_subject_id_count"] == 1
    assert summary["missing_repeated_key_count"] == 2
    assert summary["singleton_participant_count"] == 2
    assert summary["insufficient_repeat_participant_count"] == 2
    assert summary["balanced_design"] is False
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_unrelated_supplied_qc_prevents_design_summaries():
    result = run_tabular_association_repeated_measures_design_qc(
        _workflow_doc(), source_rows_by_id={"source-alpha": _balanced_rows()},
        qc_result={"status": "ok", "workflow_id": "different"},
    )
    assert not result.valid and result.errors and not result.design_summary_rows


def test_malformed_source_prevents_design_summaries(tmp_path: Path) -> None:
    path = tmp_path / "source.tsv"
    path.write_bytes(b"participant-id\ttimepoint-alpha\np1\ta\np2\n")
    payload = run_tabular_association_repeated_measures_design_qc(_workflow_doc(path=str(path))).to_dict()
    assert payload["source_load_rows"][0]["load_status"] == "error"
    assert "repeated_measures_source_not_loaded" in _codes(payload)
    assert not payload["design_summary_rows"] and not payload["factor_summary_rows"]


def test_zero_row_sources_emit_safe_qc_rows_and_write_nothing() -> None:
    payload = run_tabular_association_repeated_measures_design_qc(
        _workflow_doc(),
        source_rows_by_id={"source-alpha": []},
    ).to_dict()

    assert payload["source_load_rows"][0]["load_status"] == "empty"
    assert payload["design_summary_rows"][0]["row_count"] == 0
    assert payload["design_summary_rows"][0]["balanced_design"] is False
    assert "repeated_design_not_assessable" in _codes(payload)
    assert "empty_source_rows" in _codes(payload)
    assert payload["will_write"] is False
    assert payload["output_written"] is False
    assert payload["no_output_written"] is True
    assert payload["output_paths_written"] == []
    json.dumps(payload, sort_keys=True, allow_nan=False)


def _design(doc, rows):
    result = run_tabular_association_repeated_measures_design_qc(doc, source_rows_by_id={"source-alpha": rows})
    payload = result.to_dict()
    json.dumps(payload, allow_nan=False)
    return payload


@pytest.mark.parametrize("method", ["mixed_model", "repeated_measures"])
def test_complete_keys_and_clusters_keep_component_boundaries(method):
    doc = _workflow_doc(method_name=method)
    doc["repeated_measures"]["metadata"]["cluster_columns"] = ["cluster-alpha", "group-alpha"]
    rows = _balanced_rows()
    for row, name, visit in zip(rows, ["i|m", "i|m", "i", "i"], ["1", "m|1", "1", "m|1"]):
        row["participant-id"], row["timepoint-alpha"] = name, visit
        row["cluster-alpha"], row["group-alpha"] = ("a|b", "c") if name == "i" else ("a", "b|c")
    summary = _design(doc, rows)["design_summary_rows"][0]
    assert summary["cluster_count"] == 2
    assert summary["duplicate_repeated_unit_count"] == 0
    assert summary["balanced_design"]
    rows[0]["cluster-alpha"] = None
    result = _design(doc, rows)
    warning = next(row for row in result["qc_rows"] if row["code"] == "missing_cluster_keys")
    assert warning["metadata"]["missing_count"] == 1
    assert result["valid"] and result["design_summary_rows"][0]["cluster_count"] == 2


@pytest.mark.parametrize("method", ["mixed_model", "repeated_measures"])
@pytest.mark.parametrize("second,balanced,code", [
    (["Y", "X", "X"], True, None),
    (["Y", "Y", "X"], False, "imbalanced_repeated_design"),
    (["Y", None, "X"], False, "repeated_design_not_assessable"),
    ([None, None, None], False, "repeated_design_not_assessable"),
])
def test_design_balance_uses_observed_factor_margins(method, second, balanced, code):
    doc = _workflow_doc(method_name=method)
    rows = []
    for name, factors in (("a", ["X", "X", "Y"]), ("b", second)):
        for visit, factor in enumerate(factors):
            row = _balanced_rows()[0]
            row["participant-id"], row["timepoint-alpha"], row["factor-alpha"] = name, visit, factor
            rows.append(row)
    for ordered in (rows, rows[::-1]):
        payload = _design(doc, ordered)
        summary = payload["design_summary_rows"][0]
        assert payload["valid"] and summary["balanced_design"] is balanced
        if code:
            assert code in _codes(payload)
            assert summary["imbalance_indicator"]


@pytest.mark.parametrize("method", ["mixed_model", "repeated_measures"])
def test_numeric_participant_and_visit_aliases_share_factor_counts(method):
    doc = _workflow_doc(method_name=method)
    rows = _balanced_rows()
    for row, person, visit in zip(rows, [1, 1.0, 2, Decimal("2.00")], [1, 2, 1.0, Decimal("2.00")]):
        row["participant-id"], row["timepoint-alpha"] = person, visit
        row["cluster-alpha"] = -0.0 if person == 1 else 0
        row["factor-alpha"] = True
    payload = _design(doc, rows)
    summary = payload["design_summary_rows"][0]
    assert summary["balanced_design"] and summary["participant_count"] == 2
    assert summary["cluster_count"] == 1
    levels = {r["factor_column"]: r["participants_by_level"] for r in payload["factor_summary_rows"]}
    assert levels == {"timepoint-alpha": {"1": 2, "2": 2}, "factor-alpha": {"true": 2}}
    rows[1]["timepoint-alpha"] = 1.0
    duplicate = _design(doc, rows)["design_summary_rows"][0]
    assert duplicate["duplicate_repeated_unit_count"] == 1 and not duplicate["balanced_design"]


@pytest.mark.parametrize("method", ["mixed_model", "repeated_measures"])
@pytest.mark.parametrize("levels,labels", [
    ([1, 2, 2.0, 1.0], {"1", "2"}),
    ([0, Decimal("1E+800"), Decimal("10E+799"), -0.0], {"0", "1E+800"}),
    ([True, False, False, True], {"true", "false"}),
    (["01", "1", "1", "01"], {"01", "1"}),
])
def test_factor_levels_share_exact_counts_across_participants(method, levels, labels):
    rows = _balanced_rows()
    for row, level in zip(rows, levels):
        row["factor-alpha"] = level
    for ordered in (rows, rows[::-1]):
        payload = _design(_workflow_doc(method_name=method), ordered)
        assert payload["valid"] and payload["design_summary_rows"][0]["balanced_design"]
        factor = next(r for r in payload["factor_summary_rows"] if r["factor_column"] == "factor-alpha")
        assert factor["observations_by_level"] == factor["participants_by_level"] == dict.fromkeys(labels, 2)


@pytest.mark.parametrize("method", ["mixed_model", "repeated_measures"])
@pytest.mark.parametrize("levels", [
    [True, False, "true", "false"], [0, 1, False, True], [1, 2, "1", "2"],
    [Decimal("1.0"), 2, "1.0", "2"], [[1]] * 4, [{"level": 1}] * 4,
    [float("inf")] * 4, [Decimal("NaN")] * 4,
])
def test_unusable_within_factor_prevents_balance_but_retains_other_counts(method, levels):
    rows = _balanced_rows()
    for row, level in zip(rows, levels):
        row["factor-alpha"] = level
    payload = _design(_workflow_doc(method_name=method), rows)
    summary = payload["design_summary_rows"][0]
    assert not summary["balanced_design"] and summary["imbalance_indicator"] == "not_assessable"
    assert {"invalid_repeated_factor", "repeated_design_not_assessable"} <= _codes(payload)
    assert any("factor-alpha" in message for message in payload["errors"])
    assert [r["factor_column"] for r in payload["factor_summary_rows"]] == ["timepoint-alpha"]


@pytest.mark.parametrize("invalid", [True, False])
def test_factor_types_and_close_decimal_levels_in_json_design(tmp_path, invalid):
    path = tmp_path / "observations.json"
    doc = _workflow_doc(path=str(path))
    doc["sources"][0]["format"] = "json"
    precise = "1." + "0" * 50 + "1"
    levels = ["1", precise, precise, '"1"' if invalid else "1.0"]
    rows = _balanced_rows()
    for row in rows:
        row["factor-alpha"] = "LEVEL"
    data = json.dumps(rows)
    for level in levels:
        data = data.replace('"LEVEL"', level, 1)
    path.write_text(data)
    payload = run_tabular_association_repeated_measures_design_qc(doc).to_dict()
    assert payload["design_summary_rows"][0]["balanced_design"] is not invalid
    if invalid:
        assert "invalid_repeated_factor" in _codes(payload)
    else:
        factor = next(r for r in payload["factor_summary_rows"] if r["factor_column"] == "factor-alpha")
        assert factor["participants_by_level"] == {"1": 2, precise: 2}
    json.dumps(payload, allow_nan=False)


def test_invalid_factor_only_affects_methods_that_declare_it():
    doc = _workflow_doc()
    del doc["repeated_measures"]["metadata"]["repeated_factor_columns"]
    method = doc["methods"][0]
    doc["methods"].append(dict(method, method_id="other", method="mixed_model", metadata={}))
    method["metadata"]["repeated_factor_columns"] = ["factor-alpha"]
    rows = _balanced_rows()
    rows[0]["factor-alpha"] = float("inf")
    payload = _design(doc, rows)
    summaries = {row["method_id"]: row for row in payload["design_summary_rows"]}
    assert summaries["method-alpha"]["imbalance_indicator"] == "not_assessable"
    assert summaries["other"]["balanced_design"]
    assert summaries["other"]["status"] == "ok"
    records = tabular_associations.coerce_tabular_association_records(rows)
    assert records.to_dict()["records"][0]["factor-alpha"] == "inf"
    qc = tabular_associations.run_tabular_association_qc(doc, source_rows_by_id={"source-alpha": rows})
    assert qc.source_load_rows[0]["load_status"] == "loaded"
    assert next(r for r in qc.nonfinite_rows if r["column_name"] == "factor-alpha")["nonfinite_count"] == 1


def test_factor_summary_preserves_whitespace_in_timepoint_keys():
    rows = _balanced_rows()
    for row, visit in zip(rows, ["A", " A", " A", "A"]):
        row["timepoint-alpha"] = visit
    payload = _design(_workflow_doc(), rows)
    summary = payload["design_summary_rows"][0]
    visits = payload["factor_summary_rows"][0]
    assert summary["balanced_design"] and summary["duplicate_repeated_unit_count"] == 0
    assert visits["levels"] == ["A", " A"]
    assert visits["participants_by_level"] == {"A": 2, " A": 2}


def test_declared_trial_missing_even_when_factor_margins_match():
    doc = _workflow_doc()
    repeated = doc["repeated_measures"]
    repeated["identifier_columns"] = [*repeated.pop("unit_columns"), "trial"]
    doc["sources"][0]["schema"]["columns"].append({"column_name": "trial"})
    rows = _balanced_rows()
    for row in rows[1:]:
        row["trial"] = 1
    result = _design(doc, rows)
    assert {"missing_repeated_keys", "repeated_design_not_assessable"} <= _codes(result)
    assert not result["design_summary_rows"][0]["balanced_design"]


@pytest.mark.parametrize("column", ["participant-id", "timepoint-alpha", "cluster-alpha"])
@pytest.mark.parametrize("bad", [False, {}, [], float("inf"), Decimal("NaN"), 1])
def test_malformed_or_mixed_identifiers_prevent_grouping(column, bad):
    rows = _balanced_rows()
    rows[0][column] = bad
    result = _design(_workflow_doc(), rows)
    assert not result["valid"]
    assert not result["design_summary_rows"]
    assert any(column in message for message in result["errors"])


def test_no_repeated_or_mixed_model_methods_declared_emits_qc_warning() -> None:
    doc = _workflow_doc()
    doc["methods"] = [
        {
            "method_id": "method-beta",
            "method": "pearson",
            "outcome_ids": ["outcome-alpha"],
            "predictor_ids": ["predictor-alpha"],
        }
    ]

    payload = run_tabular_association_repeated_measures_design_qc(
        doc,
        source_rows_by_id={"source-alpha": _balanced_rows()},
    ).to_dict()

    assert payload["model_plan_rows"] == []
    assert "no_repeated_mixed_model_methods_declared" in _codes(payload)
    assert payload["source_load_rows"] == []


def test_repeated_measures_rows_are_json_and_tsv_safe() -> None:
    payload = run_tabular_association_repeated_measures_design_qc(
        _workflow_doc(),
        source_rows_by_id={"source-alpha": _balanced_rows()},
    ).to_dict()
    tsv_row = RepeatedMeasuresDesignQcRow(
        workflow_id="workflow-alpha",
        source_id="source-alpha",
        method_id="method-alpha",
        method_name="repeated_measures",
        model_plan_id="model-alpha",
        runtime_backend="records",
        status="deferred",
        code="model_fitting_deferred",
        message="Model fitting is deferred.",
        metadata={"levels": ["timepoint-alpha", "timepoint-beta"]},
    ).to_tsv_row()

    json.dumps(payload, sort_keys=True, allow_nan=False)
    assert all(isinstance(value, str) for value in tsv_row.values())
    assert tsv_row["model_fitting_deferred"] == "true"
    assert tsv_row["no_output_written"] == "true"
    assert tsv_row["output_paths_written"] == "[]"


def test_import_and_production_source_have_no_forbidden_dependencies_or_specific_constants() -> None:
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
    )
    source_text = Path(tabular_associations.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source_text)
    imported_modules: list[str] = []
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
    forbidden_text = (
        "confidential-study-marker",
        "private-task-marker",
        "private-cohort-marker",
    )
    assert all(text not in source_text for text in forbidden_text)
    assert re.search(r"sub-\d{3}", source_text) is None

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
