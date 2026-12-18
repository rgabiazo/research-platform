from __future__ import annotations

import ast
from decimal import Decimal, InvalidOperation, localcontext
import json
import re
import sys
from pathlib import Path

import pytest

import research_platform.analysis.tabular_associations as tabular_associations
from research_platform.analysis.tabular_associations import (
    TabularMissingnessRow,
    TabularSourceInventorySpec,
    TabularSourceSpec,
    plan_tabular_association_qc,
    run_tabular_association_qc,
)


def _source_alpha(*, path: str | None = None, source_format: str | None = "tsv", backend: str = "records") -> dict[str, object]:
    source: dict[str, object] = {
        "source_id": "source-alpha",
        "format": source_format,
        "path": path,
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
                {"column_name": "predictor-alpha", "value_type": "numeric", "role": "predictor"},
                {"column_name": "covariate-alpha", "value_type": "numeric", "role": "covariate", "required": False},
                {"column_name": "group-alpha", "value_type": "categorical", "role": "grouping"},
            ],
            "categorical_validation": {
                "policy": "strict",
                "allowed_values": {"group-alpha": ["group-alpha"]},
            },
            "numeric_validation": {
                "policy": "strict",
                "min_value": 0,
                "max_value": 100,
                "integer_only": True,
            },
        },
    }
    if path is None:
        source.pop("path")
    if source_format is None:
        source.pop("format")
    return source


def _workflow_doc(*, path: str | None = None, source_format: str | None = "tsv", backend: str = "records") -> dict[str, object]:
    return {
        "workflow_id": "workflow-alpha",
        "sources": [_source_alpha(path=path, source_format=source_format, backend=backend)],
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
            "session_column": "session-label",
            "timepoint_column": "timepoint-label",
            "unit_columns": ["participant-id", "session-label", "timepoint-label"],
        },
        "missing_data_policy": {"strategy": "error"},
        "duplicate_subject_policy": {"strategy": "error", "key_columns": ["participant-id"]},
        "nonfinite_policy": {"strategy": "error"},
        "methods": [
            {
                "method_id": "pearson-alpha",
                "method": "pearson",
                "outcome_ids": ["outcome-alpha"],
                "predictor_ids": ["predictor-alpha"],
            }
        ],
    }


def _clean_rows() -> list[dict[str, object]]:
    return [
        {
            "participant-id": "participant-a",
            "session-label": "session-alpha",
            "timepoint-label": "timepoint-alpha",
            "outcome-alpha": "10",
            "predictor-alpha": "2",
            "covariate-alpha": "3",
            "group-alpha": "group-alpha",
        },
        {
            "participant-id": "participant-b",
            "session-label": "session-beta",
            "timepoint-label": "timepoint-beta",
            "outcome-alpha": "12",
            "predictor-alpha": "4",
            "covariate-alpha": "5",
            "group-alpha": "group-alpha",
        },
    ]


def _problem_rows() -> list[dict[str, object]]:
    return [
        {
            "participant-id": "participant-a",
            "session-label": "session-alpha",
            "timepoint-label": "timepoint-alpha",
            "outcome-alpha": "10",
            "predictor-alpha": "2",
            "covariate-alpha": "3",
            "group-alpha": "group-alpha",
            "extra-alpha": "observed",
        },
        {
            "participant-id": "participant-a",
            "session-label": "session-alpha",
            "timepoint-label": "timepoint-alpha",
            "outcome-alpha": "101",
            "predictor-alpha": True,
            "covariate-alpha": "",
            "group-alpha": "group-beta",
        },
        {
            "participant-id": "participant-b",
            "session-label": "session-alpha",
            "timepoint-label": "timepoint-alpha",
            "outcome-alpha": float("nan"),
            "predictor-alpha": "not-numeric",
            "covariate-alpha": "-inf",
            "group-alpha": "",
        },
        {
            "participant-id": "participant-c",
            "session-label": "session-alpha",
            "timepoint-label": "timepoint-alpha",
            "outcome-alpha": "4.5",
            "predictor-alpha": "inf",
            "covariate-alpha": "5",
            "group-alpha": "group-alpha",
        },
    ]


def _rows_by_column(payload: dict[str, object], row_group: str, column_key: str = "column_name") -> dict[str, dict[str, object]]:
    return {str(row[column_key]): row for row in payload[row_group]}  # type: ignore[index]


def _codes(payload: dict[str, object], row_group: str) -> set[str]:
    return {str(row["code"]) for row in payload[row_group]}  # type: ignore[index]


def test_scalar_policy_names_are_single_fields_and_levels_are_exact():
    assert tabular_associations.DuplicateSubjectPolicy(key_columns="id").key_columns == ("id",)
    assert tabular_associations.MissingDataPolicy(required_roles="outcome").required_roles == ("outcome",)
    assert tabular_associations.RepeatedMeasuresSpec("s", "id", unit_columns="id").unit_columns == ("id",)
    policy = tabular_associations.CategoricalValidationPolicy(allowed_values={"group": " AB "})
    assert policy.allowed_values["group"] == (" AB ",)
    doc = _workflow_doc()
    doc["repeated_measures"]["unit_columns"] = "participant-id"
    allowed = doc["sources"][0]["schema"]["categorical_validation"]["allowed_values"]
    allowed["group-alpha"] = "group-alpha"
    assert run_tabular_association_qc(doc, source_rows_by_id={"source-alpha": _clean_rows()}).valid
    allowed["group-alpha"] = [" group-alpha "]
    result = run_tabular_association_qc(doc, source_rows_by_id={"source-alpha": _clean_rows()})
    assert not result.valid and result.categorical_qc_rows[-1]["allowed_values"] == [" group-alpha "]


@pytest.mark.parametrize("bad", [{"id": 1}, b"id", [None], [" id"]])
def test_malformed_key_selection_cannot_redirect_a_check(bad):
    doc = _workflow_doc()
    doc["duplicate_subject_policy"]["key_columns"] = bad
    assert not plan_tabular_association_qc(doc).valid
    with pytest.raises((ValueError, TypeError)):
        tabular_associations.RepeatedMeasuresSpec("s", "id", unit_columns=bad)


@pytest.mark.parametrize("place", ["schema", "source", "repeated_measures"])
@pytest.mark.parametrize("name,alias", [
    ("subject_id_column", "subject_column"),
    ("session_column", "session_id_column"),
    ("timepoint_column", "time_column"),
])
def test_observation_aliases_must_agree(place, name, alias):
    doc = _workflow_doc()
    source = doc["sources"][0]
    target = {"source": source, "schema": source["schema"], "repeated_measures": doc["repeated_measures"]}[place]
    target[alias] = source["schema"][name]
    assert plan_tabular_association_qc(doc).valid
    target[alias] = "group-alpha"
    assert not plan_tabular_association_qc(doc).valid
    if place == "source":
        target.pop(alias)
        target[name] = "group-alpha"
        assert not plan_tabular_association_qc(doc).valid


@pytest.mark.parametrize("change", [
    {"required": 0}, {"name": "other"}, {"column": "other"}, {"column_name": " outcome-alpha"},
    {"metadata": {"integer_only": "false"}},
])
def test_bad_column_settings_fail_planning(change):
    doc = _workflow_doc()
    doc["sources"][0]["schema"]["columns"][3].update(change)
    assert not plan_tabular_association_qc(doc).valid


def test_policy_flags_require_booleans():
    with pytest.raises((TypeError, ValueError)):
        tabular_associations.CategoricalValidationPolicy(allow_unlisted="false")
    with pytest.raises((TypeError, ValueError)):
        tabular_associations.NumericValidationPolicy(integer_only=1)
    doc = _workflow_doc()
    doc["sources"][0]["schema"]["categorical_validation"]["case_sensitive"] = 0
    assert not plan_tabular_association_qc(doc).valid


def test_keyed_column_and_variable_declarations_reject_contradictory_inner_names():
    doc = _workflow_doc()
    doc["outcomes"] = {"other": doc["outcomes"][0]}
    assert not plan_tabular_association_qc(doc).valid
    doc = _workflow_doc()
    schema = doc["sources"][0]["schema"]
    schema["columns"] = {item["column_name"]: item for item in schema["columns"]}
    schema["columns"]["other"] = schema["columns"].pop("outcome-alpha")
    assert not plan_tabular_association_qc(doc).valid


def test_composite_keys_do_not_merge_pipes_or_trim_text():
    doc = _workflow_doc()
    doc["duplicate_subject_policy"]["key_columns"] = ["participant-id", "session-label"]
    rows = []
    for person, session in [("a|b", "c"), ("a", "b|c"), ("a ", "b|c")]:
        row = _clean_rows()[0]
        row["participant-id"], row["session-label"] = person, session
        rows.append(row)
    qc = run_tabular_association_qc(doc, source_rows_by_id={"source-alpha": rows})
    assert qc.valid and not qc.duplicate_rows
    qc = run_tabular_association_qc(doc, source_rows_by_id={"source-alpha": rows + rows[:2]})
    duplicates = [r for r in qc.duplicate_rows if r["key_type"] == "subject"]
    assert [json.loads(r["duplicate_key"]) for r in duplicates] == [["a|b", "c"], ["a", "b|c"]]
    assert [r["row_numbers"] for r in duplicates] == [[1, 4], [2, 5]]


@pytest.mark.parametrize("left,right,duplicate", [
    ("1", "1.0", True), ("0", "-0.0", True), ("1e800", "10e799", True),
    ("1e-800", "2e-800", False), ("1" + "0" * 59, "1e59", True),
    ("1.0", "1." + "0" * 52 + "1", False), ("9007199254740992", "9007199254740993", False),
])
def test_numeric_key_equality_before_serialization(tmp_path, left, right, duplicate):
    rows = _clean_rows()
    for row in rows:
        row["participant-id"] = "TOKEN"
        row["unrelated"] = {"details": [False]}
    path = tmp_path / "keys.json"
    path.write_text(json.dumps(rows).replace('"TOKEN"', left, 1).replace('"TOKEN"', right))
    for row, token in zip(rows, (left, right)):
        row["participant-id"] = Decimal(token) if "." in token or "e" in token else int(token)
    with localcontext() as context:
        context.prec = 4
        for qc in (
            run_tabular_association_qc(_workflow_doc(path=str(path), source_format="json")),
            run_tabular_association_qc(_workflow_doc(), source_rows_by_id={"source-alpha": rows}),
        ):
            assert qc.valid is not duplicate
            assert bool(qc.duplicate_rows) is duplicate
            json.dumps(qc.to_dict(), allow_nan=False)


def test_nonfinite_checks_do_not_change_identifier_spelling():
    rows = [dict(_clean_rows()[0], **{"participant-id": name}) for name in ("INF", "inf")]
    doc = _workflow_doc()
    doc["nonfinite_policy"] = {"strategy": "drop_rows"}
    qc = run_tabular_association_qc(doc, source_rows_by_id={"source-alpha": rows})
    assert not qc.duplicate_rows
    assert qc.nonfinite_rows[0]["nonfinite_count"] == 2
    categories = {r["column_name"]: r for r in qc.categorical_qc_rows}
    assert categories["participant-id"]["observed_level_count"] == len(rows)


@pytest.mark.parametrize("bad", [True, {}, [], "01"])
def test_json_rejects_invalid_or_mixed_key_components_before_duplicate_policy(tmp_path, bad):
    rows = _clean_rows()
    rows[0]["session-label"], rows[1]["session-label"] = 1, bad
    path = tmp_path / "records.json"
    path.write_text(json.dumps(rows))
    doc = _workflow_doc(path=str(path), source_format="json")
    doc["duplicate_subject_policy"] = {"strategy": "allow"}
    qc = run_tabular_association_qc(doc)
    assert not qc.valid and "session-label" in " ".join(qc.errors)
    assert qc.source_load_rows[0]["load_status"] == "error"


def test_padded_and_decimal_text_identifiers_keep_their_spelling():
    rows = [dict(_clean_rows()[0], **{"participant-id": name}) for name in ("01", "1", "1.0")]
    qc = run_tabular_association_qc(_workflow_doc(), source_rows_by_id={"source-alpha": rows})
    assert qc.valid and not qc.duplicate_rows


@pytest.mark.parametrize("column", ["participant-id", "absent", "covariate-alpha"])
def test_observation_keys_must_be_complete_even_under_permissive_policies(column):
    doc = _workflow_doc()
    doc["missing_data_policy"] = {"strategy": "allow"}
    doc["duplicate_subject_policy"] = {"strategy": "allow", "key_columns": ["covariate-alpha", "absent"]}
    rows = _clean_rows()
    for row in rows:
        if column != "absent":
            row["absent"] = "available"
    if column != "absent":
        rows[0][column] = " "
    result = run_tabular_association_qc(doc, source_rows_by_id={"source-alpha": rows})
    missing = [r for r in result.missingness_rows if r["status"] == "error"]
    assert not result.valid and [r["column_name"] for r in missing] == [column]
    assert missing[0]["missing_count"] == (2 if column == "absent" else 1)
    assert any(column in error and "source-alpha" in error for error in result.errors)


def test_plan_qc_accepts_top_level_document_and_sets_no_write_flags() -> None:
    payload = plan_tabular_association_qc({"tabular_association_workflow": _workflow_doc()}).to_dict()

    assert payload["workflow_id"] == "workflow-alpha"
    assert payload["executed"] is False
    assert payload["plan_only"] is True
    assert payload["will_write"] is False
    assert payload["output_written"] is False
    assert payload["source_inventory_rows"][0]["load_status"] == "planned"
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_in_memory_source_inventory_and_qc_rows_are_json_safe() -> None:
    before_modules = set(sys.modules)
    payload = run_tabular_association_qc(
        _workflow_doc(backend="pandas"),
        source_rows_by_id={"source-alpha": _problem_rows()},
    ).to_dict()
    imported_during_qc = set(sys.modules) - before_modules

    source_row = payload["source_inventory_rows"][0]
    assert payload["executed"] is False
    assert payload["plan_only"] is False
    assert payload["will_write"] is False
    assert payload["output_written"] is False
    assert payload["status"] == "error"
    assert source_row["source_kind"] == "in_memory"
    assert source_row["requested_backend"] == "pandas"
    assert source_row["runtime_backend"] == "records"
    assert source_row["row_count"] == 4
    assert "extra-alpha" in source_row["observed_only_columns"]
    assert "pandas" not in imported_during_qc

    duplicate_rows = payload["duplicate_rows"]
    assert any(row["key_type"] == "subject" and row["duplicate_count"] == 2 for row in duplicate_rows)
    assert any(row["key_type"] == "subject_session_timepoint" for row in duplicate_rows)
    assert any(row["key_type"] == "repeated_unit" for row in duplicate_rows)

    nonfinite_by_column = _rows_by_column(payload, "nonfinite_rows")
    assert nonfinite_by_column["outcome-alpha"]["tokens"] == ["nan"]
    assert nonfinite_by_column["predictor-alpha"]["tokens"] == ["inf"]
    assert nonfinite_by_column["covariate-alpha"]["tokens"] == ["-inf"]

    numeric_by_column = _rows_by_column(payload, "numeric_qc_rows")
    assert numeric_by_column["predictor-alpha"]["bool_count"] == 1
    assert numeric_by_column["predictor-alpha"]["invalid_numeric_count"] == 3
    assert numeric_by_column["outcome-alpha"]["above_max_count"] == 1
    assert numeric_by_column["outcome-alpha"]["noninteger_count"] == 1

    categorical_by_column = _rows_by_column(payload, "categorical_qc_rows")
    assert categorical_by_column["group-alpha"]["unknown_levels"] == ["group-beta"]
    assert categorical_by_column["group-alpha"]["status"] == "error"

    missing_by_column = _rows_by_column(payload, "missingness_rows")
    assert missing_by_column["covariate-alpha"]["status"] == "ok"
    assert missing_by_column["group-alpha"]["missing_count"] == 1

    forbidden_result_keys = {"p_value", "q_value", "estimate", "effect_size", "diagnostics"}
    for value in payload.values():
        if isinstance(value, list):
            for row in value:
                if isinstance(row, dict):
                    assert forbidden_result_keys.isdisjoint(row)
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_multiple_in_memory_sources_are_inventoried() -> None:
    doc = _workflow_doc()
    source_beta = {
        "source_id": "source-beta",
        "format": "csv",
        "schema": {
            "subject_id_column": "participant-id",
            "columns": [
                {"column_name": "participant-id", "value_type": "categorical", "role": "subject_identifier"},
                {"column_name": "outcome-beta", "value_type": "numeric", "role": "outcome"},
                {"column_name": "predictor-beta", "value_type": "numeric", "role": "predictor"},
            ],
        },
    }
    doc["sources"] = [doc["sources"][0], source_beta]  # type: ignore[index]
    doc["outcomes"] = [
        doc["outcomes"][0],  # type: ignore[index]
        {"variable_id": "outcome-beta", "source_id": "source-beta", "column_name": "outcome-beta"},
    ]
    doc["predictors"] = [
        doc["predictors"][0],  # type: ignore[index]
        {"variable_id": "predictor-beta", "source_id": "source-beta", "column_name": "predictor-beta"},
    ]

    payload = run_tabular_association_qc(
        doc,
        source_rows_by_id={
            "source-alpha": _clean_rows(),
            "source-beta": [
                {"participant-id": "participant-a", "outcome-beta": "1", "predictor-beta": "2"},
            ],
        },
    ).to_dict()

    assert {row["source_id"] for row in payload["source_inventory_rows"]} == {"source-alpha", "source-beta"}
    assert all(row["source_kind"] == "in_memory" for row in payload["source_inventory_rows"])


@pytest.mark.parametrize(
    ("source_format", "suffix", "contents", "inventory_spec"),
    [
        (
            "tsv",
            ".tsv",
            "participant-id\tsession-label\ttimepoint-label\toutcome-alpha\tpredictor-alpha\tcovariate-alpha\tgroup-alpha\n"
            "participant-a\tsession-alpha\ttimepoint-alpha\t1\t2\t3\tgroup-alpha\n",
            {},
        ),
        (
            "csv",
            ".csv",
            "participant-id,session-label,timepoint-label,outcome-alpha,predictor-alpha,covariate-alpha,group-alpha\n"
            "participant-a,session-alpha,timepoint-alpha,1,2,3,group-alpha\n",
            {},
        ),
        (
            "json",
            ".json",
            json.dumps(_clean_rows()),
            {},
        ),
        (
            "json",
            ".json",
            json.dumps({"rows": _clean_rows()}),
            {"row_key": "rows"},
        ),
    ],
)
def test_stdlib_source_loaders_support_tsv_csv_json_list_and_json_row_key(
    tmp_path: Path,
    source_format: str,
    suffix: str,
    contents: str,
    inventory_spec: dict[str, str],
) -> None:
    source_path = tmp_path / f"source-alpha{suffix}"
    source_path.write_text(contents, encoding="utf-8")
    spec = {"source_id": "source-alpha", "path": str(source_path), "source_format": source_format, **inventory_spec}

    payload = run_tabular_association_qc(
        _workflow_doc(path=str(source_path), source_format=source_format),
        source_inventory_specs=[spec],
    ).to_dict()

    assert payload["source_load_rows"][0]["load_status"] == "loaded"
    assert payload["source_inventory_rows"][0]["row_count"] >= 1
    assert payload["source_inventory_rows"][0]["source_kind"] == source_format
    assert payload["source_inventory_rows"][0]["provenance"]["sha256"]
    json.dumps(payload, sort_keys=True, allow_nan=False)


@pytest.mark.parametrize(
    ("source_format", "contents", "row_key"),
    [
        ("csv", b"x,x\n1,2\n", None),
        ("csv", b"x, x\n1,2\n", None),
        ("tsv", b"x\tx\n1\t2\n", None),
        ("tsv", b"x\t \n1\t2\n", None),
        ("csv", b"x,y\n1\n", None),
        ("csv", b"x,y\n1,2,3\n", None),
        ("tsv", b"x\ty\n1\t2\n\n", None),
        ("csv", b"x,y\n, \n", None),
        ("csv", b'x,y\n1,"2\n', None),
        ("tsv", b'x\ty\n1\t"2"3\n', None),
        ("csv", b"x\n\xff", None),
        ("csv", b"x\n1\n", "rows"),
        ("json", b'[{"x":1}]', "rows"),
        ("json", b'{"items":[]}', "rows"),
        ("json", b'{"rows":[],"rows":[]}', "rows"),
        ("json", b'[{"x":1,"\\u0078":2}]', None),
        ("json", b'[{"x":1},{"x ":2}]', None),
        ("json", b'[{"data":{"x":1,"x":2}}]', None),
        ("json", b'[{" ":1}]', None),
        ("json", b'[{"data":{"":2}}]', None),
        ("json", b'[{"x":NaN}]', None),
        ("json", b'[{"x":Infinity}]', None),
        ("json", b'[{"x":1e99999999999999999999}]', None),
    ],
)
def test_malformed_files_fail_without_partial_rows(
    tmp_path: Path, source_format: str, contents: bytes, row_key: str | None
) -> None:
    path = tmp_path / "source.data"
    path.write_bytes(contents)
    payload = run_tabular_association_qc(
        _workflow_doc(path=str(path), source_format=source_format),
        source_inventory_specs=[{"source_id": "source-alpha", "row_key": row_key}],
    ).to_dict()
    load = payload["source_load_rows"][0]
    assert load["load_status"] == "error" and load["errors"]
    assert not load["row_count"] and not load["observed_column_count"]
    assert not payload["valid"]


def test_declared_header_only_and_optional_malformed_file(tmp_path: Path) -> None:
    path = tmp_path / "source.data"
    workflow = _workflow_doc(path=str(path))
    path.write_bytes(b"x\ty\r\n")
    inventory = run_tabular_association_qc(workflow).to_dict()["source_inventory_rows"][0]
    assert inventory["load_status"] == "empty" and inventory["observed_columns"] == ["x", "y"]
    path.write_bytes(b"x\tx\r\n")
    load = run_tabular_association_qc(
        workflow, source_inventory_specs=[{"source_id": "source-alpha", "required": False}]
    ).to_dict()["source_load_rows"][0]
    assert load["load_status"] == "error" and load["warnings"] and not load["errors"]


def test_json_input_retains_exact_numeric_tokens_and_uneven_rows() -> None:
    rows, names = tabular_associations._read_json_rows(
        b'[{"id":1,"x":1.00000000000000001},{"id":1.0},{"id":"1.0","other":1e400}]',
        row_key=None,
    )
    assert names == ("id", "x", "other")
    assert type(rows[0]["id"]) is int and rows[0]["x"] == Decimal("1.00000000000000001")
    assert rows[1] == {"id": Decimal("1.0")} and isinstance(rows[1]["id"], Decimal)
    assert rows[2] == {"id": "1.0", "other": Decimal("1e400")}


def test_invalid_json_exponent_fails_even_when_decimal_traps_are_disabled(tmp_path: Path) -> None:
    path = tmp_path / "source.json"
    path.write_bytes(b'[{"x":1e99999999999999999999}]')
    with localcontext() as context:
        context.traps[InvalidOperation] = False
        result = run_tabular_association_qc(_workflow_doc(path=str(path), source_format="json"))
    assert result.source_load_rows[0]["load_status"] == "error"


@pytest.mark.parametrize(
    "specs",
    [
        [{"source_id": "source-alpha"}, {"id": " source-alpha "}],
        {"source-alpha": {"source_id": "other"}},
        {"source-alpha": {"source": "other"}},
        {"id": "source-alpha", "source": "other"},
        {"id": "source-alpha", "format": "tsv", "source_format": "csv"},
        {"id": "source-alpha", "path": "a.json", "source_path": "b.json"},
        {"id": "source-alpha", "path": "a.json", "source_path": "a.json "},
        TabularSourceInventorySpec("sourc-alpha"),
        {"id": "source-alpha", "row_key": "asc", "rows_key": "desc"},
        {"id": "source-alpha", "row_key": " asc "},
    ],
)
def test_conflicting_inventory_specs_fail_in_planning_and_qc(specs) -> None:
    for function in (plan_tabular_association_qc, run_tabular_association_qc):
        result = function(_workflow_doc(), source_inventory_specs=specs)
        assert not result.valid and result.errors and not result.source_inventory_rows


@pytest.mark.parametrize("path", [" data.json", Path("data.json ")])
def test_typed_source_paths_reject_surrounding_whitespace(path) -> None:
    with pytest.raises(ValueError, match="whitespace"):
        TabularSourceSpec("source-alpha", schema=_source_alpha()["schema"], path=path)
    with pytest.raises(ValueError, match="whitespace"):
        TabularSourceInventorySpec("source-alpha", path=path)


def test_duplicate_workflow_source_ids_prevent_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workflow = _workflow_doc(path=str(tmp_path / "source.tsv"))
    workflow["sources"] *= 2
    monkeypatch.setattr(Path, "open", lambda *args: pytest.fail("unexpected file access"))
    result = run_tabular_association_qc(workflow).to_dict()
    assert "duplicate_source_id" in _codes(result, "workflow_validation_rows")
    assert not result["source_load_rows"]


def test_runtime_inventory_can_override_path_and_declared_selector(tmp_path: Path) -> None:
    path = tmp_path / "replacement.data"
    path.write_text(json.dumps({"rows": _clean_rows()}), encoding="utf-8")
    workflow = _workflow_doc(path=str(tmp_path / "original.json"), source_format="json")
    workflow["sources"][0]["metadata"] = {"row_key": "original"}
    specs = {"source-alpha": {"source_path": str(path), "format": "json", "row_key": "rows"}}
    load = run_tabular_association_qc(workflow, source_inventory_specs=specs).source_load_rows[0]
    assert load["path"] == str(path) and load["row_count"] == 2
    assert load["provenance"]["row_key"] == "rows"


@pytest.mark.parametrize("source_format", ["csv", "tsv", "json", "records"])
def test_strict_qc_uses_exact_values_and_detects_underflow(tmp_path: Path, source_format: str) -> None:
    columns = ("outcome-alpha", "predictor-alpha", "covariate-alpha")
    tokens = [
        ("100.0000000000000001", "9007199254740993", "0.10000000000000001"),
        ("1e2", "9007199254740992", "0.1"),
        ("1.2e1", "-1e-800", "5e-324"),
        ("-0", "0", "0"),
    ]
    rows = [dict(zip(columns, values, strict=True)) for values in tokens]
    path = tmp_path / "source.data"
    if source_format == "json":
        contents = ["{" + ",".join(f'"{key}":{value}' for key, value in row.items()) + "}" for row in rows]
        path.write_text("[" + ",".join(contents) + "]", encoding="utf-8")
    elif source_format != "records":
        delimiter = "," if source_format == "csv" else "\t"
        path.write_text("\n".join(delimiter.join(values) for values in [columns, *tokens]), encoding="utf-8")
    else:
        rows[0]["predictor-alpha"] = 9007199254740993
    workflow = _workflow_doc(path=str(path), source_format=source_format)
    declarations = {item["column_name"]: item for item in workflow["sources"][0]["schema"]["columns"]}
    declarations["predictor-alpha"]["metadata"] = {"max_value": 9007199254740992}
    declarations["covariate-alpha"]["metadata"] = {"max_value": 0.1, "integer_only": False}
    with localcontext() as context:
        context.prec = 4
        result = run_tabular_association_qc(
            workflow, source_rows_by_id={"source-alpha": rows} if source_format == "records" else {}
        ).to_dict()
    qc = _rows_by_column(result, "numeric_qc_rows")
    assert [qc[name]["above_max_count"] for name in columns] == [1, 1, 1]
    assert [qc[name]["noninteger_count"] for name in columns] == [1, 0, 0]
    assert [qc[name]["valid_numeric_count"] for name in columns] == [4, 3, 4]
    assert qc["predictor-alpha"]["nonfinite_count"] == 1
    assert all(qc[name]["status"] == "error" for name in columns)


def test_missing_required_and_optional_sources_report_errors_or_warnings(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing-source-alpha.tsv"
    required_payload = run_tabular_association_qc(_workflow_doc(path=str(missing_path))).to_dict()
    optional_payload = run_tabular_association_qc(
        _workflow_doc(path=None),
        source_inventory_specs=[{"source_id": "source-alpha", "required": False}],
    ).to_dict()

    assert required_payload["source_load_rows"][0]["load_status"] == "missing"
    assert required_payload["source_load_rows"][0]["errors"]
    assert required_payload["valid"] is False
    assert not missing_path.exists()
    assert optional_payload["source_load_rows"][0]["load_status"] == "missing"
    assert optional_payload["source_load_rows"][0]["warnings"]
    assert optional_payload["source_load_rows"][0]["errors"] == []


def test_unsupported_source_format_respects_required_flag(tmp_path: Path) -> None:
    source_path = tmp_path / "source-alpha.unsupported"
    source_path.write_text("neutral", encoding="utf-8")
    required_payload = run_tabular_association_qc(
        _workflow_doc(path=str(source_path), source_format="unsupported")
    ).to_dict()
    optional_payload = run_tabular_association_qc(
        _workflow_doc(path=str(source_path), source_format="unsupported"),
        source_inventory_specs=[{"source_id": "source-alpha", "required": False}],
    ).to_dict()

    assert required_payload["source_load_rows"][0]["load_status"] == "unsupported"
    assert required_payload["source_load_rows"][0]["errors"]
    assert optional_payload["source_load_rows"][0]["warnings"]
    assert optional_payload["source_load_rows"][0]["errors"] == []


def test_required_column_and_variable_role_checks_detect_missing_observed_columns() -> None:
    rows = [
        {
            "participant-id": "participant-a",
            "session-label": "session-alpha",
            "timepoint-label": "timepoint-alpha",
            "outcome-alpha": "1",
            "group-alpha": "group-alpha",
            "extra-alpha": "observed",
        }
    ]

    payload = run_tabular_association_qc(_workflow_doc(), source_rows_by_id={"source-alpha": rows}).to_dict()

    assert "predictor_column_missing" in _codes(payload, "schema_validation_rows")
    assert "required_declared_column_missing" in _codes(payload, "schema_validation_rows")
    assert "variable_column_not_observed" in _codes(payload, "variable_qc_rows")
    assert "extra-alpha" in payload["source_inventory_rows"][0]["observed_only_columns"]


def test_zero_row_source_and_tsv_safe_row_conversion() -> None:
    payload = run_tabular_association_qc(_workflow_doc(), source_rows_by_id={"source-alpha": []}).to_dict()
    tsv_row = TabularMissingnessRow(
        workflow_id="workflow-alpha",
        source_id="source-alpha",
        column_name="outcome-alpha",
        role="outcome",
        required=True,
        missing_count=0,
        nonmissing_count=0,
        total_count=0,
        policy_strategy="error",
        status="ok",
        code="missing_values_absent",
        message="No missing values observed.",
    ).to_tsv_row()

    assert payload["source_load_rows"][0]["load_status"] == "empty"
    assert "zero_row_source" in _codes(payload, "schema_validation_rows")
    assert all(isinstance(value, str) for value in tsv_row.values())
    assert tsv_row["required"] == "true"
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_malformed_json_reports_qc_error_without_crashing(tmp_path: Path) -> None:
    source_path = tmp_path / "source-alpha.json"
    source_path.write_text("{not valid json", encoding="utf-8")

    payload = run_tabular_association_qc(_workflow_doc(path=str(source_path), source_format="json")).to_dict()

    assert payload["source_load_rows"][0]["load_status"] == "error"
    assert payload["source_load_rows"][0]["errors"]
    json.dumps(payload, sort_keys=True, allow_nan=False)


def test_tabular_association_qc_has_no_forbidden_imports_or_study_specific_constants() -> None:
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
    assert re.search(r"sub-\d{3}", combined_text) is None
