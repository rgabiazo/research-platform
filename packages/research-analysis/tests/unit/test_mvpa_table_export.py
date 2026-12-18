from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from research_platform.analysis.mvpa.publication_export import plan_or_execute_mvpa_publication_export
from research_platform.analysis.mvpa.table_export import (
    AUDIT_COLUMNS,
    TABLE_A_BASE_COLUMNS,
    plan_or_execute_mvpa_table_export,
    validate_mvpa_table_export_document,
)


def _config(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "name": "baseline_crossnobis",
        "entities": {"session_id": "ses-01", "task_id": "memory"},
        "sources": [
            {
                "mvpa_set": "encoding_main",
                "phase_id": "encoding",
                "analysis_variant": "main",
                "family_id": "primary_main",
                "expected_rows": 2,
            },
            {
                "mvpa_set": "recognition_main",
                "phase_id": "recognition",
                "analysis_variant": "main",
                "family_id": "primary_main",
                "expected_rows": 2,
            },
        ],
        "expected": {"total_rows": 4, "participant_count": 2},
        "outputs": {
            "root_ref": "artifact_root",
            "path": ".research-platform/mvpa/reports/{table_set}",
            "filename_prefix": "ses-01_task-memory",
        },
    }
    payload.update(overrides)
    return {"mvpa_table_export": payload}


def test_rejects_ignored_entity_assertions() -> None:
    config = _config()["mvpa_table_export"]
    config["sources"][0]["ses"] = "01"
    assert not validate_mvpa_table_export_document(config)
    config["outputs"]["entities"] = {"ses": "02"}
    assert "top-level" in str(validate_mvpa_table_export_document(config))


def _write_source(
    artifact_root: Path,
    mvpa_set: str,
    rows: list[dict[str, object]],
) -> Path:
    path = artifact_root / ".research-platform" / "mvpa" / mvpa_set / "analysis" / "prepared-distances" / "distances.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "group_id",
        "group_key",
        "condition_id_a",
        "condition_id_b",
        "condition_pair_id",
        "distance",
        "metric",
        "engine_name",
        "normalization_method",
        "cv_unit_count",
        "feature_count",
        "observation_count",
        "context",
        "subject_id",
        "session_id",
        "task_id",
        "roi_label",
    ]
    columns.extend(sorted({key for row in rows for key in row} - set(columns)))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            base = {
                "group_id": "group",
                "group_key": "{}",
                "condition_id_a": "pair",
                "condition_id_b": "item",
                "condition_pair_id": "pair_minus_item",
                "distance": 0.25,
                "metric": "crossnobis",
                "engine_name": "manual_diagonal_crossnobis_v1",
                "normalization_method": "diagonal",
                "cv_unit_count": 3,
                "feature_count": 12,
                "observation_count": 6,
                "context": "{}",
                "session_id": "ses-01",
                "task_id": "memory",
                "roi_label": "RoiA",
            }
            base.update(row)
            writer.writerow(base)
    return path


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_config_validation_accepts_table_export_document() -> None:
    assert validate_mvpa_table_export_document(_config()) == []


def test_config_validation_accepts_output_filename_overrides() -> None:
    config = _config(
        outputs={
            "root_ref": "artifact_root",
            "path": ".research-platform/mvpa/reports/{table_set}",
            "filename_prefix": "ses-01_task-memory",
            "filenames": {
                "subject_level_distances": "ses-01_task-memory_desc-SubjectLevelAllPairsCrossnobisDistances_mvpa.tsv",
                "subject_level_audit": "ses-01_task-memory_desc-SubjectLevelAllPairsCrossnobisAudit_mvpa.tsv",
                "manifest": "ses-01_task-memory_desc-AllPairsCrossnobisTables_manifest.json",
            },
        }
    )

    assert validate_mvpa_table_export_document(config) == []


def test_config_validation_rejects_output_filename_paths() -> None:
    config = _config(
        outputs={
            "root_ref": "artifact_root",
            "path": ".research-platform/mvpa/reports/{table_set}",
            "filenames": {"subject_level_distances": "nested/table.tsv"},
        }
    )

    assert any("must be a filename" in error for error in validate_mvpa_table_export_document(config))


def test_plan_builds_lean_and_audit_tables_without_writing(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_source(
        artifact_root,
        "encoding_main",
        [{"subject_id": "sub-001", "distance": 0.1}, {"subject_id": "sub-002", "distance": 0.2}],
    )
    _write_source(
        artifact_root,
        "recognition_main",
        [{"subject_id": "sub-001", "distance": 0.3}, {"subject_id": "sub-002", "distance": 0.4}],
    )

    result = plan_or_execute_mvpa_table_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is True
    assert result["executed"] is False
    assert result["table_a_columns"] == [*TABLE_A_BASE_COLUMNS, "condition_id_a", "condition_id_b"]
    assert result["audit_table_columns"] == list(AUDIT_COLUMNS)
    assert result["row_counts"] == {"table_a": 4, "audit": 4, "participants": 2}
    assert "session_id" not in result["table_a_columns"]
    assert "task_id" not in result["table_a_columns"]
    assert result["manifest"]["invariant_entities_moved_out_of_table_a"] == {
        "session_id": "ses-01",
        "task_id": "memory",
    }
    assert result["manifest"]["value_column"] == "distance"
    assert not any(Path(output["path"]).exists() for output in result["outputs"].values())


def test_execute_writes_table_a_audit_and_manifest_with_relative_source_paths(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_source(
        artifact_root,
        "encoding_main",
        [{"subject_id": "sub-001", "distance": 0.1}, {"subject_id": "sub-002", "distance": 0.2}],
    )
    _write_source(
        artifact_root,
        "recognition_main",
        [{"subject_id": "sub-001", "distance": 0.3}, {"subject_id": "sub-002", "distance": 0.4}],
    )

    result = plan_or_execute_mvpa_table_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    assert result["valid"] is True
    table_a_path = Path(result["outputs"]["subject_level_distances"]["path"])
    audit_path = Path(result["outputs"]["subject_level_audit"]["path"])
    manifest_path = Path(result["outputs"]["manifest"]["path"])
    table_rows = _read_tsv(table_a_path)
    audit_rows = _read_tsv(audit_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert list(table_rows[0]) == [*TABLE_A_BASE_COLUMNS, "condition_id_a", "condition_id_b"]
    assert "source_distances_relpath" not in table_rows[0]
    assert list(audit_rows[0]) == list(AUDIT_COLUMNS)
    assert {row["cv_unit"] for row in table_rows + audit_rows} == {"run"}
    assert not audit_rows[0]["source_distances_relpath"].startswith("/")
    assert manifest["row_counts"]["subject_level"] == 4
    assert manifest["absolute_source_paths_excluded"] is True


def test_execute_uses_configured_output_filenames(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_source(
        artifact_root,
        "encoding_main",
        [{"subject_id": "sub-001", "distance": 0.1}, {"subject_id": "sub-002", "distance": 0.2}],
    )
    config = _config(
        sources=[
            {
                "mvpa_set": "encoding_main",
                "phase_id": "encoding_recognition",
                "analysis_variant": "main",
                "family_id": "allpairs_main",
                "expected_rows": 2,
            }
        ],
        expected={"total_rows": 2, "participant_count": 2},
        outputs={
            "root_ref": "artifact_root",
            "path": ".research-platform/mvpa/reports/{table_set}",
            "filename_prefix": "ses-01_task-memory",
            "filenames": {
                "subject_level_distances": "ses-01_task-memory_desc-SubjectLevelAllPairsCrossnobisDistances_mvpa.tsv",
                "subject_level_audit": "ses-01_task-memory_desc-SubjectLevelAllPairsCrossnobisAudit_mvpa.tsv",
                "manifest": "ses-01_task-memory_desc-AllPairsCrossnobisTables_manifest.json",
            },
        },
    )

    result = plan_or_execute_mvpa_table_export(
        config,
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    assert result["valid"] is True
    assert result["outputs"]["subject_level_distances"]["path"].endswith(
        "ses-01_task-memory_desc-SubjectLevelAllPairsCrossnobisDistances_mvpa.tsv"
    )
    assert Path(result["outputs"]["subject_level_distances"]["path"]).is_file()
    assert (
        result["manifest"]["outputs"]["manifest"]["filename"]
        == "ses-01_task-memory_desc-AllPairsCrossnobisTables_manifest.json"
    )


def test_participant_id_is_bids_formatted_without_changing_audit_subject_id(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_source(
        artifact_root,
        "encoding_main",
        [
            {"subject_id": "002", "roi_label": "RoiA", "distance": 0.1},
            {"subject_id": "2", "roi_label": "RoiB", "distance": 0.2},
            {"subject_id": "sub-004", "roi_label": "RoiC", "distance": 0.3},
        ],
    )
    config = _config(
        sources=[
            {
                "mvpa_set": "encoding_main",
                "phase_id": "encoding",
                "analysis_variant": "main",
                "family_id": "primary_main",
                "expected_rows": 3,
            }
        ],
        expected={"total_rows": 3, "participant_count": 3},
    )

    result = plan_or_execute_mvpa_table_export(
        config,
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    assert result["valid"] is True
    table_rows = _read_tsv(Path(result["outputs"]["subject_level_distances"]["path"]))
    audit_rows = _read_tsv(Path(result["outputs"]["subject_level_audit"]["path"]))
    assert list(table_rows[0]) == [*TABLE_A_BASE_COLUMNS, "condition_id_a", "condition_id_b"]
    assert "session_id" not in table_rows[0]
    assert "task_id" not in table_rows[0]
    assert [row["participant_id"] for row in table_rows] == ["sub-002", "sub-2", "sub-004"]
    assert [row["participant_id"] for row in audit_rows] == ["sub-002", "sub-2", "sub-004"]
    assert [row["subject_id"] for row in audit_rows] == ["002", "2", "sub-004"]
    assert all(row["participant_id"].startswith("sub-") for row in table_rows)
    assert all(row["participant_id"].removeprefix("sub-").isdigit() for row in table_rows)


def test_two_session_export_includes_session_without_flagging_cross_session_duplicates(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_source(
        artifact_root,
        "encoding_main",
        [
            {"subject_id": "sub-001", "session_id": "ses-01", "distance": 0.1},
            {"subject_id": "sub-001", "session_id": "ses-02", "distance": 0.2},
        ],
    )
    config = _config(
        entities={}, outputs={},
        sources=[
            {
                "mvpa_set": "encoding_main",
                "phase_id": "encoding",
                "analysis_variant": "main",
                "family_id": "primary_main",
                "expected_rows": 2,
            }
        ],
        expected={"total_rows": 2, "participant_count": 1},
    )

    result = plan_or_execute_mvpa_table_export(
        config,
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is True
    assert result["table_a_columns"] == [
        "participant_id",
        "session_id",
        "analysis_variant",
        "phase_id",
        "roi_label",
        "contrast_id",
        "crossnobis",
        "feature_count",
        "cv_unit",
        "cv_unit_count",
        "observation_count",
        "condition_id_a",
        "condition_id_b",
    ]
    assert result["manifest"]["invariant_entities_moved_out_of_table_a"] == {"task_id": "memory"}
    assert result["row_counts"] == {"table_a": 2, "audit": 2, "participants": 1}


def test_two_session_export_fails_duplicates_within_same_session_key(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_source(
        artifact_root,
        "encoding_main",
        [
            {"subject_id": "sub-001", "session_id": "ses-01", "distance": 0.1},
            {"subject_id": "sub-001", "session_id": "ses-01", "distance": 0.2},
            {"subject_id": "sub-001", "session_id": "ses-02", "distance": 0.3},
        ],
    )
    config = _config(
        entities={}, outputs={},
        sources=[
            {
                "mvpa_set": "encoding_main",
                "phase_id": "encoding",
                "analysis_variant": "main",
                "family_id": "primary_main",
            }
        ],
        expected={"total_rows": 3, "participant_count": 1},
    )

    result = plan_or_execute_mvpa_table_export(
        config,
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is False
    assert "session_id" in result["table_a_columns"]
    assert any("duplicate" in error for error in result["errors"])


def test_varying_task_is_retained_in_table_a_when_session_is_invariant(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_source(
        artifact_root,
        "encoding_main",
        [
            {"subject_id": "sub-001", "task_id": "memory", "distance": 0.1},
            {"subject_id": "sub-001", "task_id": "localizer", "distance": 0.2},
        ],
    )
    config = _config(
        entities={}, outputs={},
        sources=[
            {
                "mvpa_set": "encoding_main",
                "phase_id": "encoding",
                "analysis_variant": "main",
                "family_id": "primary_main",
                "expected_rows": 2,
            }
        ],
        expected={"total_rows": 2, "participant_count": 1},
    )

    result = plan_or_execute_mvpa_table_export(
        config,
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is True
    assert result["table_a_columns"] == [
        "participant_id",
        "task_id",
        "analysis_variant",
        "phase_id",
        "roi_label",
        "contrast_id",
        "crossnobis",
        "feature_count",
        "cv_unit",
        "cv_unit_count",
        "observation_count",
        "condition_id_a",
        "condition_id_b",
    ]
    assert result["manifest"]["invariant_entities_moved_out_of_table_a"] == {"session_id": "ses-01"}


def test_duplicate_subject_variant_phase_roi_contrast_fails_cleanly(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_source(
        artifact_root,
        "encoding_main",
        [{"subject_id": "sub-001", "distance": 0.1}, {"subject_id": "sub-001", "distance": 0.2}],
    )
    config = _config(
        sources=[
            {
                "mvpa_set": "encoding_main",
                "phase_id": "encoding",
                "analysis_variant": "main",
                "family_id": "primary_main",
            }
        ],
        expected={"total_rows": 2, "participant_count": 1},
    )

    result = plan_or_execute_mvpa_table_export(
        config,
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is False
    assert any("duplicate" in error for error in result["errors"])


def test_nonnumeric_distance_fails_cleanly(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_source(artifact_root, "encoding_main", [{"subject_id": "sub-001", "distance": "bad"}])
    config = _config(
        sources=[
            {
                "mvpa_set": "encoding_main",
                "phase_id": "encoding",
                "analysis_variant": "main",
                "family_id": "primary_main",
            }
        ],
        expected={},
    )

    result = plan_or_execute_mvpa_table_export(
        config,
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is False
    assert any("distance must be finite numeric" in error for error in result["errors"])


def test_json_escaped_windows_path_in_table_cell_fails_cleanly(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_source(
        artifact_root,
        "encoding_main",
        [
            {
                "subject_id": "sub-001",
                "engine_name": r'{"path":"C:\\Data\\example.tsv"}',
                "distance": 0.1,
            }
        ],
    )
    config = _config(
        sources=[
            {
                "mvpa_set": "encoding_main",
                "phase_id": "encoding",
                "analysis_variant": "main",
                "family_id": "primary_main",
            }
        ],
        expected={},
    )

    result = plan_or_execute_mvpa_table_export(
        config,
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is False
    assert any("Table A contains an absolute local path" in error for error in result["errors"])


def test_expected_row_mismatch_fails_cleanly(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_source(artifact_root, "encoding_main", [{"subject_id": "sub-001", "distance": 0.1}])
    config = _config(
        sources=[
            {
                "mvpa_set": "encoding_main",
                "phase_id": "encoding",
                "analysis_variant": "main",
                "family_id": "primary_main",
                "expected_rows": 2,
            }
        ],
        expected={"total_rows": 2, "participant_count": 1},
    )

    result = plan_or_execute_mvpa_table_export(
        config,
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is False
    assert "Expected 2 subject-level row(s), found 1." in result["errors"]
    assert "Source encoding_main expected 2 row(s), found 1." in result["errors"]


def test_blank_task_is_never_imputed_from_output_label(tmp_path: Path) -> None:
    config = _config()["mvpa_table_export"]
    config["sources"] = config["sources"][:1]
    config["expected"] = {}
    _write_source(tmp_path, "encoding_main", [{"subject_id": "1"}, {"subject_id": "2", "task_id": ""}])
    for execute in (False, True):
        result = plan_or_execute_mvpa_table_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert not result["valid"] and any("task_id" in error for error in result["errors"])
        assert not any(Path(output["path"]).exists() for output in result["outputs"].values())


def test_table_retains_variable_context_and_run_identity(tmp_path: Path) -> None:
    config = _config(entities={}, outputs={})["mvpa_table_export"]
    config["sources"] = config["sources"][:1]
    config["expected"] = {"participant_count": 1}
    _write_source(tmp_path, "encoding_main", [
        {"subject_id": "2", "run_id": "01", "task_id": ""},
        {"subject_id": "sub-2", "run_id": "02", "engine_name": "native_reference",
         "normalization_method": "identity", "feature_count": 1},
    ])
    result = plan_or_execute_mvpa_table_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    table, audit = [
        _read_tsv(Path(result["outputs"][key]["path"])) for key in ("subject_level_distances", "subject_level_audit")
    ]
    for rows in (table, audit):
        assert [row["task_id"] for row in rows] == ["", "memory"]
        assert [row["run_id"] for row in rows] == ["01", "02"]
        assert [row["normalization_method"] for row in rows] == ["diagonal", "identity"]
        assert [row["engine_name"] for row in rows] == ["manual_diagonal_crossnobis_v1", "native_reference"]
        assert [row["feature_count"] for row in rows] == ["12", "1"]


def test_table_preserves_distinct_numeric_labels_and_rejects_prefix_aliases(tmp_path: Path) -> None:
    config = _config()["mvpa_table_export"]
    config["sources"] = config["sources"][:1]
    config["expected"] = {}
    _write_source(tmp_path, "encoding_main", [{"subject_id": "sub-2"}, {"subject_id": "sub-002"}])
    result = plan_or_execute_mvpa_table_export(config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path})
    assert result["valid"] and result["row_counts"]["participants"] == 2

    _write_source(tmp_path, "encoding_main", [{"subject_id": "sub-2"}, {"subject_id": "2"}])
    result = plan_or_execute_mvpa_table_export(config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path})
    assert not result["valid"] and any("duplicate" in error for error in result["errors"])


def test_table_entity_aliases_cannot_hide_an_extra_distance(tmp_path: Path) -> None:
    config = _config()["mvpa_table_export"]
    config["sources"] = config["sources"][:1]
    config["expected"] = {}
    for column, left, right in (("session_id", "01", "ses-01"), ("task_id", "memory", "task-memory"),
                                ("run_id", "run-01", "01")):
        _write_source(tmp_path, "encoding_main", [{"subject_id": "1", column: left}, {"subject_id": "1", column: right}])
        result = plan_or_execute_mvpa_table_export(config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path})
        assert not result["valid"] and any("duplicate" in error for error in result["errors"])


def test_table_validates_metric_and_exact_counts_and_exports_audit_values(tmp_path: Path) -> None:
    config = _config()["mvpa_table_export"]
    config["sources"] = config["sources"][:1]
    config["expected"] = {}
    for invalid in ({"feature_count": -1}, {"cv_unit_count": "2.0000000000000001"}, {"metric": "euclidean"}):
        _write_source(tmp_path, "encoding_main", [{"subject_id": "1", **invalid}, {"subject_id": "2"}])
        result = plan_or_execute_mvpa_table_export(config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path})
        assert not result["valid"] and result["errors"]
    _write_source(tmp_path, "encoding_main", [{"subject_id": "1"}, {"subject_id": "2"}])
    result = plan_or_execute_mvpa_table_export(config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True)
    assert result["valid"], result["errors"]
    table, audit = [
        _read_tsv(Path(result["outputs"][key]["path"])) for key in ("subject_level_distances", "subject_level_audit")
    ]
    for key in ("crossnobis", "feature_count", "observation_count", "cv_unit_count"):
        assert [row[key] for row in table] == [row[key] for row in audit]


@pytest.mark.parametrize("conflict", [
    {"metric": ""}, {"engine_name": " "}, {"normalization_method": ""},
    {"feature_count": "0"}, {"cv_unit_count": "1"}, {"observation_count": "5"},
    {"within_participant_aggregation": "mean"}, {"pooled_across": "run_id", "pooled_levels": '["01","02"]'},
    {"condition_id_b": "other"}, {"condition_id_b": "pair"}, {"condition_id_a": ""},
    {"contrast_id": "other"}, {"group_key": "broken"}, {"group_key": "[]"},
    {"context": '{"feature_count":100}'}, {"context": '{"observation_count":6.0000000000000001}'},
    {"context": '{"cv_unit_count":4}'}, {"context": '{"feature_count":4,"feature_count":12}'},
    {"context": "not JSON"}, {"run": "01"},
    {"context": '{"estimator":"manual_diagonal_crossnobis_v1"}', "engine_name": "native_reference"},
    {"feature_count": 1}, {"normalization_method": "identity"},
    {"n_voxels_used": 1}, {"retained_feature_count": 11},
    {"context": '{"n_voxels_used":100}'}, {"context": '{"valid_runs":["01","02"]}'},
    {"context": '{"valid_runs":["01","run-01","03"]}'}, {"context": '{"valid_runs":["01","02",null]}'},
    {"context": '{"cv_unit":"session","valid_runs":["1","ses-1","3"]}'},
    {"context": '{"cv_unit":"subject","cv_labels":["1","2","3"],"invalid_runs":["sub-1"]}'},
    {"context": '{"run_pair_details":[{"run":"a"}]}'},
    {"mvpa_set": "other"}, {"mvpa_set": "other", "group_key": '{"mvpa_set":"other"}'},
    {"group_key": '{"subject_id":"wrong","subject_id":"2"}'},
    {"group_key": '{"participant_id":"sub-1"}'}, {"group_key": '{"session_id":"02"}'},
    {"group_key": '{"task_id":"other"}'}, {"group_key": '{"roi_label":"other"}'},
    {"group_key": '{"run_id":"01"}'}, {"group_key": '{"run_id":"02"}', "run_id": "01"},
    {"group_key": '{"acquisition":"short"}', "acquisition": "short"},
    {"group_key": '{"condition_id_a":"item"}'},
    {"group_key": '{"mvpa_set":"encoding_main"}', "mvpa_set": "encoding_main"},
    {"group_key": '{"cv_unit":"run"}', "context": '{"cv_unit":"session"}'},
    {"roi_sources": '{"RoiA":"atlas"}'},
])
def test_conflicting_prepared_evidence_stops_before_writes(tmp_path: Path, conflict: dict[str, str]) -> None:
    config = _config()["mvpa_table_export"]
    config["sources"] = config["sources"][:1]
    config["expected"] = {}
    first = {"subject_id": "1", "contrast_id": "pair_minus_item"}
    if "mvpa_set" in conflict:
        first["mvpa_set"] = "encoding_main"
    _write_source(tmp_path, "encoding_main", [
        first,
        {"subject_id": "2", "contrast_id": "pair_minus_item", **conflict},
    ])
    for execute in (False, True):
        result = plan_or_execute_mvpa_table_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert not result["valid"] and result["errors"] and not result["executed"]
        assert not any(Path(output["path"]).exists() for output in result["outputs"].values())


def test_prepared_manual_pair_must_match_distance(tmp_path: Path) -> None:
    config = _config()["mvpa_table_export"]
    config["sources"] = config["sources"][:1]
    config["expected"] = {}
    context = json.dumps({"run_pair_details": [dict(run_id_i="1", run_id_j="2", distance=-0.25)]})
    _write_source(tmp_path, "encoding_main", [
        {"subject_id": subject, "cv_unit_count": 2, "context": context} for subject in ("1", "2")
    ])
    result = plan_or_execute_mvpa_table_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and "run_pair_details" in str(result["errors"])


def test_custom_condition_pair_accepts_reversal_and_equivalent_group_key(tmp_path: Path) -> None:
    config = _config()["mvpa_table_export"]
    config["sources"] = config["sources"][:1]
    config["expected"] = {}
    _write_source(tmp_path, "encoding_main", [
        {"subject_id": "1", "condition_pair_id": "custom", "run_id": "run-01",
         "context": json.dumps({"feature_count": 12, "observation_count": 6,
                                "valid_runs": ["01", "02", "03"], "n_voxels_used": 12,
                                "original_feature_count": 500, "run_pair_details": [
                                    {"run_id_i": a, "run_id_j": b, "n_voxels_used": 12}
                                    for a, b in (("01", "02"), ("02", "03"), ("03", "01"))
                                ]})},
        {"subject_id": "sub-2", "condition_id_a": "item", "condition_id_b": "pair",
         "condition_pair_id": "custom", "run_id": "01",
         "group_key": json.dumps({"subject_id": "2", "session_id": "01", "task_id": "task-memory",
                                  "run_id": "run-01", "roi_label": "RoiA"})},
    ])
    result = plan_or_execute_mvpa_table_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    audit = _read_tsv(Path(result["outputs"]["subject_level_audit"]["path"]))
    assert [row["contrast_id"] for row in audit] == ["custom", "custom"]
    assert all({row["condition_id_a"], row["condition_id_b"]} == {"item", "pair"} for row in audit)

    outputs = result["outputs"]
    publication = {
        "name": "example",
        "entities": config["entities"],
        "inputs": {
            "subject_level_table": {"path": outputs["subject_level_distances"]["relative_path"]},
            "audit_table": {"path": outputs["subject_level_audit"]["relative_path"]},
        },
        "tables": {"phase_pooled_group_inference": {"enabled": False}},
        "figures": {"items": []},
    }
    plan = plan_or_execute_mvpa_publication_export(
        publication, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert plan["valid"], plan["errors"]
    assert plan["table_families"]["SubjectLevelROIGroupInference"]["row_counts"]["subject_values"] == 2

    audit[0]["condition_id_b"] = "other"
    with Path(outputs["subject_level_audit"]["path"]).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(audit)
    changed = plan_or_execute_mvpa_publication_export(
        publication, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert not changed["valid"] and any("condition pair" in error for error in changed["errors"])
    assert not Path(changed["output_root"]["path"]).exists()


def test_table_preserves_prepared_grouping_and_pair_evidence(tmp_path: Path) -> None:
    config = _config()["mvpa_table_export"]
    config["sources"] = config["sources"][:1]
    config["expected"] = {}
    rows = []
    for subject in ("1", "2"):
        group = {"subject_id": subject, "session_id": "ses-01", "task_id": "memory", "direction": "AP",
                 "condition_pair_id": "pair_minus_item", "condition_id_a": "pair", "condition_id_b": "item",
                 "model": "beta", "pattern_source_name": "signals", "roi_source_name": "atlas", "roi_label": "RoiA"}
        rows.append({**group, "direction": "dir-AP", "group_key": json.dumps(group), "mvpa_set": "encoding_main"})
    _write_source(tmp_path, "encoding_main", rows)
    result = plan_or_execute_mvpa_table_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    for key in ("subject_level_distances", "subject_level_audit"):
        row = _read_tsv(Path(result["outputs"][key]["path"]))[0]
        assert (row["condition_id_a"], row["condition_id_b"]) == ("pair", "item")
        assert (row["direction"], row["model"], row["pattern_source_name"], row["roi_source_name"]) == (
            "AP", "beta", "signals", "atlas",
        )


def test_table_keeps_cv_unit_without_guessing_native_folds(tmp_path: Path) -> None:
    for source, unit in (("encoding_main", "session"), ("recognition_main", "")):
        _write_source(tmp_path, source, [
            {"subject_id": "1", "engine_name": "native_reference", "cv_unit": unit},
            {"subject_id": "01", "engine_name": "native_reference",
             "context": json.dumps({"cv_unit": unit} if unit else {})},
        ])
    result = plan_or_execute_mvpa_table_export(
        _config(), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    for output in ("subject_level_distances", "subject_level_audit"):
        rows = _read_tsv(Path(result["outputs"][output]["path"]))
        assert [row["cv_unit"] for row in rows] == ["session", "session", "", ""]


def test_table_refuses_underflowed_distance(tmp_path: Path) -> None:
    config = _config()["mvpa_table_export"]
    config["sources"] = config["sources"][:1]
    config["expected"] = {}
    _write_source(tmp_path, "encoding_main", [{"subject_id": "1", "distance": "1e-999"}, {"subject_id": "2"}])
    result = plan_or_execute_mvpa_table_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert not result["valid"] and "distance" in str(result["errors"])
    assert not any(Path(output["path"]).exists() for output in result["outputs"].values())


@pytest.mark.parametrize("second", ["data.tsv", "DATA.tsv", "ｄata.tsv"])
def test_table_output_names_are_portably_distinct(tmp_path: Path, second: str) -> None:
    config = _config(outputs={"path": "reports", "filenames": {
        "subject_level_distances": "data.tsv", "subject_level_audit": second,
    }})
    for source in ("encoding_main", "recognition_main"):
        _write_source(tmp_path, source, [{"subject_id": "1"}, {"subject_id": "2"}])
    for execute in (False, True):
        result = plan_or_execute_mvpa_table_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert not result["valid"] and not result["executed"] and "duplicate" in str(result["errors"]).lower()
        assert not (tmp_path / "reports").exists()


@pytest.mark.parametrize("total,subject_rows,valid", [
    (4, 40, False), (None, 42, False), (40, 4, False), (4, 4.0, True), (None, 4, True), (4, None, True),
])
def test_table_checks_each_expected_total(tmp_path: Path, total, subject_rows, valid: bool) -> None:
    for source in ("encoding_main", "recognition_main"):
        _write_source(tmp_path, source, [{"subject_id": "1"}, {"subject_id": "2"}])
    config = _config(expected={"total_rows": total, "subject_level_rows": subject_rows})
    result = plan_or_execute_mvpa_table_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"] is valid and result["executed"] is valid
    assert all(Path(output["path"]).exists() is valid for output in result["outputs"].values())
