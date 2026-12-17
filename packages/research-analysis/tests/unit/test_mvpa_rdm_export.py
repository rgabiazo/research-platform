from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from research_platform.analysis.mvpa.rdm_export import (
    LONG_COLUMNS,
    MATRIX_FIRST_COLUMN,
    SUBJECT_PAIR_COLUMNS,
    _annotation_text_color_for_rgba,
    plan_or_execute_mvpa_rdm_export,
    validate_mvpa_rdm_export_document,
)


def _config(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "name": "baseline_crossnobis",
        "input": {
            "table_set": "baseline_crossnobis",
            "root_ref": "artifact_root",
            "path": ".research-platform/mvpa/reports/{table_set}/subject.tsv",
        },
        "outputs": {
            "root_ref": "artifact_root",
            "path": ".research-platform/mvpa/reports/{rdm_set}/rdms",
        },
        "rdms": [_two_condition_rdm()],
    }
    payload.update(overrides)
    return {"mvpa_rdm_export": payload}


def _two_condition_rdm(**overrides: object) -> dict[str, object]:
    rdm: dict[str, object] = {
        "rdm_id": "encoding_pair_item_main",
        "enabled": True,
        "kind": "rdm_heatmap",
        "value_column": "crossnobis",
        "filters": {
            "analysis_variant": "main",
            "phase_id": "encoding",
            "contrast_id": "pair_minus_item",
        },
        "conditions": [
            {"condition_id": "item", "label": "Item"},
            {"condition_id": "pair", "label": "Pair"},
        ],
        "pair_mappings": [
            {"contrast_id": "pair_minus_item", "condition_a": "item", "condition_b": "pair"},
        ],
        "aggregate_within_participant": {"enabled": True, "across": "roi_label", "method": "mean"},
        "group_summary": {"method": "mean", "ci_level": 0.95},
        "strict_all_pairs": True,
        "diagonal_value": 0.0,
        "symmetric": True,
        "title": "Encoding pair/item RDM",
        "colorbar_label": "Crossnobis",
        "annotate_cells": True,
        "annotation_decimals": 3,
        "output_basename": "ses-01_task-memory_desc-EncodingPairItemCrossnobisRDM_mvpa",
        "output_formats": ["svg", "pdf", "png"],
        "dpi": 120,
        "figure_size": {"width_inches": 4.8, "height_inches": 4.4},
    }
    rdm.update(overrides)
    return rdm


def _n_condition_rdm(condition_ids: list[str], *, value_column: str = "crossnobis") -> dict[str, object]:
    pairs: list[dict[str, str]] = []
    for left_index, condition_a in enumerate(condition_ids):
        for condition_b in condition_ids[left_index + 1 :]:
            pairs.append(
                {
                    "contrast_id": f"{condition_a}_minus_{condition_b}",
                    "condition_a": condition_a,
                    "condition_b": condition_b,
                }
            )
    return _two_condition_rdm(
        rdm_id=f"{len(condition_ids)}condition",
        value_column=value_column,
        filters={"analysis_variant": "main"},
        conditions=[{"condition_id": condition_id, "label": condition_id.upper()} for condition_id in condition_ids],
        pair_mappings=pairs,
        aggregate_within_participant={"enabled": False, "method": "mean"},
        title=f"{len(condition_ids)} condition RDM",
        output_basename=f"ses-01_task-memory_desc-{len(condition_ids)}ConditionRDM_mvpa",
    )


def _write_table(
    artifact_root: Path,
    rows: list[dict[str, object]],
    *,
    table_set: str = "baseline_crossnobis",
    filename: str = "subject.tsv",
    columns: list[str] | None = None,
) -> Path:
    path = artifact_root / ".research-platform" / "mvpa" / "reports" / table_set / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = columns or [
        "participant_id",
        "analysis_variant",
        "phase_id",
        "roi_label",
        "contrast_id",
        "crossnobis",
        "feature_count",
        "cv_unit_count",
        "observation_count",
        "distance_value",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            base = {
                "participant_id": "sub-001",
                "analysis_variant": "main",
                "phase_id": "encoding",
                "roi_label": "RoiA",
                "contrast_id": "pair_minus_item",
                "crossnobis": 1.0,
                "feature_count": 10,
                "cv_unit_count": 3,
                "observation_count": 6,
                "distance_value": 1.0,
            }
            base.update(row)
            writer.writerow({column: base.get(column, "") for column in fieldnames})
    return path


def _rows_for_two_condition() -> list[dict[str, object]]:
    return [
        {"participant_id": "sub-001", "roi_label": "RoiA", "crossnobis": 1.0},
        {"participant_id": "sub-001", "roi_label": "RoiB", "crossnobis": 3.0},
        {"participant_id": "sub-002", "roi_label": "RoiA", "crossnobis": 5.0},
        {"participant_id": "sub-002", "roi_label": "RoiB", "crossnobis": 7.0},
        {"participant_id": "sub-001", "analysis_variant": "sensitivity", "roi_label": "RoiA", "crossnobis": 100.0},
    ]


def _rows_for_all_pairs(condition_ids: list[str]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    value = 1.0
    for participant_id, offset in (("sub-001", 0.0), ("sub-002", 0.5)):
        for left_index, condition_a in enumerate(condition_ids):
            for condition_b in condition_ids[left_index + 1 :]:
                rows.append(
                    {
                        "participant_id": participant_id,
                        "contrast_id": f"{condition_a}_minus_{condition_b}",
                        "crossnobis": value + offset,
                    }
                )
                value += 1.0
    return rows


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_config_validation_accepts_rdm_export_document() -> None:
    assert validate_mvpa_rdm_export_document(_config()) == []


def test_plan_mode_writes_nothing(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_two_condition())

    result = plan_or_execute_mvpa_rdm_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is True
    assert result["executed"] is False
    assert result["rdms"][0]["row_counts"] == {"matrix": 2, "long": 1, "subject_pairs": 2, "summary": 1}
    assert result["rdms"][0]["subject_pair_rows"][0]["crossnobis"] == pytest.approx(2.0)
    assert not (artifact_root / ".research-platform" / "mvpa" / "reports" / "baseline_crossnobis" / "rdms").exists()


def test_auto_annotation_text_contrast_uses_light_on_dark_and_dark_on_bright_cells() -> None:
    assert _annotation_text_color_for_rgba((0.267004, 0.004874, 0.329415, 1.0)) == "#ffffff"
    assert _annotation_text_color_for_rgba((0.993248, 0.906157, 0.143936, 1.0)) == "#111827"


def test_execute_writes_rdm_outputs_with_editable_svg_text_and_symmetric_matrix(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_two_condition())

    result = plan_or_execute_mvpa_rdm_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    assert result["valid"] is True
    assert result["executed"] is True
    outputs = result["rdms"][0]["outputs"]
    for key in ("figure_svg", "figure_pdf", "figure_png", "matrix_tsv", "long_tsv", "subject_pairs_tsv", "summary_tsv", "manifest_json"):
        assert Path(outputs[key]["path"]).is_file()
    svg = Path(outputs["figure_svg"]["path"]).read_text(encoding="utf-8")
    assert "<text" in svg
    assert "#ffffff" in svg
    assert "#111827" in svg
    matrix = _read_tsv(Path(outputs["matrix_tsv"]["path"]))
    assert list(matrix[0])[0] == MATRIX_FIRST_COLUMN
    assert matrix[0]["Item"] == "0.0"
    assert matrix[0]["Pair"] == matrix[1]["Item"]
    long_rows = _read_tsv(Path(outputs["long_tsv"]["path"]))
    subject_rows = _read_tsv(Path(outputs["subject_pairs_tsv"]["path"]))
    manifest = json.loads(Path(outputs["manifest_json"]["path"]).read_text(encoding="utf-8"))
    assert list(long_rows[0]) == list(LONG_COLUMNS)
    assert list(subject_rows[0]) == list(SUBJECT_PAIR_COLUMNS)
    assert manifest["editable_text_settings"]["svg.fonttype"] == "none"
    assert manifest["value_column"] == "crossnobis"
    assert manifest["layout_qc"]["status"] == "ok"
    assert manifest["absolute_source_paths_excluded"] is True


def test_recognition_like_two_condition_heatmap_has_no_layout_warnings(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    artifact_root = tmp_path / "artifacts"
    _write_table(
        artifact_root,
        [
            {
                "participant_id": "sub-001",
                "phase_id": "recognition",
                "roi_label": "RecognitionPrecuneus",
                "contrast_id": "recog_minus_item",
                "crossnobis": 0.1,
            },
            {
                "participant_id": "sub-002",
                "phase_id": "recognition",
                "roi_label": "RecognitionPrecuneus",
                "contrast_id": "recog_minus_item",
                "crossnobis": 0.2,
            },
        ],
    )
    rdm = _two_condition_rdm(
        rdm_id="recognition_pair_item_main",
        filters={"analysis_variant": "main", "phase_id": "recognition", "contrast_id": "recog_minus_item"},
        conditions=[
            {"condition_id": "item_recog_correct", "label": "Item recognition correct"},
            {"condition_id": "pair_recog_correct", "label": "Pair recognition correct"},
        ],
        pair_mappings=[
            {
                "contrast_id": "recog_minus_item",
                "condition_a": "item_recog_correct",
                "condition_b": "pair_recog_correct",
            }
        ],
        title="Recognition pair/item crossnobis RDM",
        colorbar_label="Crossnobis distance",
        annotation_text_color="auto",
        title_fontsize=11,
        title_pad=14,
        colorbar_shrink=0.8,
        colorbar_pad=0.08,
        figure_size={"width_inches": 6.2, "height_inches": 5.4},
        output_basename="ses-01_task-memory_desc-RecognitionPairItemCrossnobisRDM_mvpa",
    )

    result = plan_or_execute_mvpa_rdm_export(
        _config(rdms=[rdm]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    manifest = json.loads(Path(result["rdms"][0]["outputs"]["manifest_json"]["path"]).read_text(encoding="utf-8"))
    assert result["valid"] is True
    assert result["rdms"][0]["row_counts"] == {"matrix": 2, "long": 1, "subject_pairs": 2, "summary": 1}
    assert manifest["layout_qc"]["status"] == "ok"
    assert manifest["layout_qc"]["warnings"] == []


def test_four_condition_heatmap_with_long_labels_has_no_layout_warnings(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_all_pairs(["item_enc_hit", "pair_enc_hit", "item_recog_correct", "pair_recog_correct"]))
    rdm = _n_condition_rdm(["item_enc_hit", "pair_enc_hit", "item_recog_correct", "pair_recog_correct"])
    rdm.update(
        {
            "conditions": [
                {"condition_id": "item_enc_hit", "label": "Item encoding hit"},
                {"condition_id": "pair_enc_hit", "label": "Pair encoding hit"},
                {"condition_id": "item_recog_correct", "label": "Item recognition correct"},
                {"condition_id": "pair_recog_correct", "label": "Pair recognition correct"},
            ],
            "title": "Encoding/recognition four-condition crossnobis RDM",
            "colorbar_label": "Crossnobis distance",
            "annotation_text_color": "auto",
            "title_fontsize": 11,
            "title_pad": 16,
            "colorbar_shrink": 0.78,
            "colorbar_pad": 0.10,
            "x_tick_rotation": 35,
            "fail_on_layout_warning": True,
            "figure_size": {"width_inches": 8.0, "height_inches": 6.8},
            "output_basename": "ses-01_task-memory_desc-EncodingRecognitionFourConditionCrossnobisRDM_mvpa",
        }
    )

    result = plan_or_execute_mvpa_rdm_export(
        _config(rdms=[rdm]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    manifest = json.loads(Path(result["rdms"][0]["outputs"]["manifest_json"]["path"]).read_text(encoding="utf-8"))
    assert result["valid"] is True
    assert result["rdms"][0]["row_counts"] == {"matrix": 4, "long": 6, "subject_pairs": 12, "summary": 6}
    assert manifest["layout_qc"]["status"] == "ok"
    assert manifest["layout_qc"]["warnings"] == []


def test_generic_three_condition_complete_rdm_works(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_all_pairs(["alpha", "beta", "gamma"]))

    result = plan_or_execute_mvpa_rdm_export(
        _config(rdms=[_n_condition_rdm(["alpha", "beta", "gamma"])]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is True
    assert result["rdms"][0]["row_counts"]["matrix"] == 3
    assert result["rdms"][0]["row_counts"]["long"] == 3
    assert result["rdms"][0]["row_counts"]["subject_pairs"] == 6


def test_generic_four_condition_complete_rdm_works(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_all_pairs(["a", "b", "c", "d"]))

    result = plan_or_execute_mvpa_rdm_export(
        _config(rdms=[_n_condition_rdm(["a", "b", "c", "d"])]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is True
    assert result["rdms"][0]["row_counts"]["matrix"] == 4
    assert result["rdms"][0]["row_counts"]["long"] == 6
    assert result["rdms"][0]["row_counts"]["subject_pairs"] == 12
    matrix_rows = result["rdms"][0]["matrix_rows"]
    assert [row[MATRIX_FIRST_COLUMN] for row in matrix_rows] == ["a", "b", "c", "d"]
    assert matrix_rows[0]["A"] == 0.0
    assert matrix_rows[0]["B"] == matrix_rows[1]["A"]
    assert matrix_rows[2]["D"] == matrix_rows[3]["C"]


def test_four_condition_rdm_can_use_per_rdm_input_table(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_two_condition())
    _write_table(
        artifact_root,
        _rows_for_all_pairs(["a", "b", "c", "d"]),
        table_set="baseline_crossnobis_allpairs",
        filename="allpairs.tsv",
    )
    four_condition = _n_condition_rdm(["a", "b", "c", "d"])
    four_condition["input"] = {
        "table_set": "baseline_crossnobis_allpairs",
        "root_ref": "artifact_root",
        "path": ".research-platform/mvpa/reports/{table_set}/allpairs.tsv",
    }

    result = plan_or_execute_mvpa_rdm_export(
        _config(rdms=[_two_condition_rdm(), four_condition]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is True
    assert result["rdms"][0]["input_table"]["relative_path"] == ".research-platform/mvpa/reports/baseline_crossnobis/subject.tsv"
    assert result["rdms"][1]["input_table"]["relative_path"] == ".research-platform/mvpa/reports/baseline_crossnobis_allpairs/allpairs.tsv"
    assert result["rdms"][0]["row_counts"] == {"matrix": 2, "long": 1, "subject_pairs": 2, "summary": 1}
    assert result["rdms"][1]["row_counts"] == {"matrix": 4, "long": 6, "subject_pairs": 12, "summary": 6}


def test_strict_all_pairs_fails_when_required_pair_mapping_is_missing(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_all_pairs(["alpha", "beta", "gamma"]))
    rdm = _n_condition_rdm(["alpha", "beta", "gamma"])
    rdm["pair_mappings"] = [rdm["pair_mappings"][0]]  # type: ignore[index]

    result = plan_or_execute_mvpa_rdm_export(
        _config(rdms=[rdm]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is False
    assert any("strict_all_pairs" in error for error in result["errors"])


def test_within_participant_aggregation_averages_roi_only_within_participant(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_two_condition())

    result = plan_or_execute_mvpa_rdm_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is True
    subject_values = [row["crossnobis"] for row in result["rdms"][0]["subject_pair_rows"]]
    assert subject_values == [2.0, 6.0]
    assert result["rdms"][0]["subject_pair_rows"][0]["pooled_roi_count"] == 2
    assert result["rdms"][0]["long_rows"][0]["group_mean_crossnobis"] == pytest.approx(4.0)
    assert result["rdms"][0]["long_rows"][0]["n"] == 2


def test_filters_select_rows_and_custom_value_column_is_supported(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(
        artifact_root,
        [
            {"participant_id": "sub-001", "crossnobis": "bad", "distance_value": 1.0},
            {"participant_id": "sub-002", "crossnobis": "bad", "distance_value": 3.0},
            {"participant_id": "sub-003", "analysis_variant": "sensitivity", "crossnobis": "bad", "distance_value": 99.0},
        ],
    )

    result = plan_or_execute_mvpa_rdm_export(
        _config(rdms=[_two_condition_rdm(value_column="distance_value")]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is True
    assert [row["participant_id"] for row in result["rdms"][0]["subject_pair_rows"]] == ["sub-001", "sub-002"]
    assert result["rdms"][0]["manifest"]["value_column"] == "distance_value"
    assert result["rdms"][0]["long_rows"][0]["group_mean_crossnobis"] == pytest.approx(2.0)


def test_missing_required_columns_fail_cleanly(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, [{"participant_id": "sub-001"}], columns=["participant_id", "contrast_id", "crossnobis"])

    result = plan_or_execute_mvpa_rdm_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is False
    assert any("missing required column" in error for error in result["errors"])


def test_nonnumeric_value_column_fails_cleanly(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, [{"participant_id": "sub-001", "crossnobis": "bad"}, {"participant_id": "sub-002"}])

    result = plan_or_execute_mvpa_rdm_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is False
    assert any("crossnobis must be finite numeric" in error for error in result["errors"])


def test_too_few_participants_fail_cleanly(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, [{"participant_id": "sub-001", "crossnobis": 1.0}])

    result = plan_or_execute_mvpa_rdm_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is False
    assert any("at least two participants" in error for error in result["errors"])


def test_embedded_unc_path_in_export_cell_fails_cleanly(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_two_condition())
    rdm = _two_condition_rdm(
        conditions=[
            {"condition_id": "item", "label": "Item"},
            {
                "condition_id": "pair",
                "label": r"source \\cluster.example\example-share\data.tsv",
            },
        ]
    )

    result = plan_or_execute_mvpa_rdm_export(
        _config(rdms=[rdm]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is False
    assert any("export rows contain an absolute local path" in error for error in result["errors"])


def test_execute_refuses_overwrite(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_two_condition())
    config = _config()

    first = plan_or_execute_mvpa_rdm_export(config, workspace_root=tmp_path, root_refs={"artifact_root": artifact_root}, execute=True)
    second = plan_or_execute_mvpa_rdm_export(config, workspace_root=tmp_path, root_refs={"artifact_root": artifact_root}, execute=True)

    assert first["valid"] is True
    assert second["valid"] is False
    assert any("refuses to overwrite" in error for error in second["errors"])


def test_manifest_records_layout_warnings(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_two_condition())

    result = plan_or_execute_mvpa_rdm_export(
        _config(rdms=[_two_condition_rdm(title="Very long title for layout warning", layout_qc={"max_title_chars": 5})]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    manifest = json.loads(Path(result["rdms"][0]["outputs"]["manifest_json"]["path"]).read_text(encoding="utf-8"))
    assert manifest["layout_qc"]["status"] == "warning"
    assert manifest["layout_qc"]["warnings"]


@pytest.mark.parametrize("problem", ["missing", "duplicate", "no_across", "mixed_run", "blank_level", "disjoint", "wrong_id"])
def test_rdm_rejects_ambiguous_participant_means(tmp_path: Path, problem: str) -> None:
    rdm = _two_condition_rdm()
    rows = _rows_for_two_condition()[:-1]
    columns = ["participant_id", "roi_label", "crossnobis", "analysis_variant", "phase_id", "contrast_id"]
    if problem == "missing":
        rows.pop()
    elif problem == "duplicate":
        rows.append({**rows[0], "participant_id": "001"})
    elif problem == "no_across":
        del rdm["aggregate_within_participant"]["across"]
    elif problem == "mixed_run":
        columns.append("run_id")
        for row in rows:
            row["run_id"] = "01" if row["roi_label"] == "RoiA" else "02"
    elif problem == "blank_level":
        rows[0]["roi_label"] = ""
    elif problem == "disjoint":
        rows = [rows[0], rows[3]]
    elif problem == "wrong_id":
        columns.append("rdm_id")
        for row in rows:
            row["rdm_id"] = "other"
    path = _write_table(tmp_path, rows, columns=columns)
    for execute in (False, True):
        result = plan_or_execute_mvpa_rdm_export(
            _config(rdms=[rdm]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert not result["valid"] and result["errors"] and not result["executed"]
        assert not (path.parent / "rdms").exists()


def test_rdm_balanced_repeated_runs_keep_pair_membership(tmp_path: Path) -> None:
    rows = _rows_for_two_condition()[:-1]
    for row in rows:
        row["run_id"] = "01" if row["roi_label"] == "RoiA" else "02"
        row["roi_label"] = "RoiA"
    _write_table(tmp_path, rows, columns=[
        "participant_id", "roi_label", "run_id", "crossnobis", "analysis_variant", "phase_id", "contrast_id",
    ])
    rdm = _two_condition_rdm(aggregate_within_participant={"enabled": True, "across": "run_id"})
    result = plan_or_execute_mvpa_rdm_export(
        _config(rdms=[rdm]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert result["valid"], result["errors"]
    participants = result["rdms"][0]["subject_pair_rows"]
    assert [row["crossnobis"] for row in participants] == [2, 6]
    assert all(json.loads(row["pooled_levels"]) == ["01", "02"] for row in participants)
    summary = result["rdms"][0]["long_rows"][0]
    assert summary["n"] == 2 and summary["group_mean_crossnobis"] == 4
    assert summary["pooled_across"] == "run_id"
    assert summary["within_participant_aggregation"] == "mean"


def test_rejects_ignored_entity_assertions() -> None:
    rdm = _two_condition_rdm(ses="01")
    config = _config(rdms=[rdm], entities={"session_id": "ses-01"})
    assert not validate_mvpa_rdm_export_document(config)
    payload = config["mvpa_rdm_export"]
    rdm["input_table"] = dict(payload["input"])
    for target in (rdm["aggregate_within_participant"], rdm["group_summary"], rdm["input_table"],
                   payload["input"], payload["outputs"]):
        target["entities"] = {"session_id": "ses-02"}
        assert "top-level" in str(validate_mvpa_rdm_export_document(config))
        del target["entities"]


@pytest.mark.parametrize("axis", ["session", "task", "dir", "subject", "distance", "wave"])
def test_rdm_pool_axis_roles(tmp_path: Path, axis: str) -> None:
    rows = _rows_for_two_condition()[:-1]
    for row in rows:
        row[axis] = "01" if row.pop("roi_label") == "RoiA" else "02"
    _write_table(tmp_path, rows, columns=[*rows[0], "contrast_id"])
    rdm = _two_condition_rdm(filters={}, aggregate_within_participant={"enabled": True, "across": axis})
    result = _plan(tmp_path, rdm)
    assert result["valid"] == (axis == "wave"), result["errors"]
    if axis == "session":
        assert "session_id" in str(result["errors"])


@pytest.mark.parametrize("problem", ["aliases", "enabled", "null_filter", "metric"])
def test_rdm_rejects_ambiguous_selection(tmp_path: Path, problem: str) -> None:
    rows = _rows_for_two_condition()[:-1]
    rdm = _two_condition_rdm()
    for row in rows:
        row["metric"] = "euclidean" if problem == "metric" else "crossnobis"
    if problem == "aliases":
        for row in rows:
            row["run_id"] = "01" if row["roi_label"] == "RoiA" else "run-01"
            row["roi_label"] = "RoiA"
        rdm["aggregate_within_participant"]["across"] = "run_id"
    if problem == "enabled":
        rdm["aggregate_within_participant"]["enabled"] = "false"
    if problem == "null_filter":
        rdm["filters"]["analysis_variant"] = ["main", None]
    _write_table(tmp_path, rows, columns=[
        "participant_id", "roi_label", "run_id", "metric", "crossnobis", "analysis_variant", "phase_id", "contrast_id",
    ])
    result = plan_or_execute_mvpa_rdm_export(
        _config(rdms=[rdm]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and result["errors"]


def test_rdm_rejects_previously_pooled_rows(tmp_path: Path) -> None:
    rows = [{**row, "within_participant_aggregation": "mean"} for row in _rows_for_two_condition()[:4]]
    _write_table(tmp_path, rows, columns=[
        "participant_id", "analysis_variant", "phase_id", "roi_label", "contrast_id",
        "crossnobis", "within_participant_aggregation",
    ])
    result = plan_or_execute_mvpa_rdm_export(
        _config(), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and any("pool" in error for error in result["errors"])


@pytest.mark.parametrize("left,right,valid", [("face", "place", False), ("pair", "item", True), ("", "", True)])
def test_rdm_matches_supplied_endpoint_evidence(tmp_path: Path, left: str, right: str, valid: bool) -> None:
    rows = [{**row, "condition_id_a": left, "condition_id_b": right} for row in _rows_for_two_condition()]
    _write_table(tmp_path, rows, columns=[
        "participant_id", "analysis_variant", "phase_id", "roi_label", "contrast_id",
        "crossnobis", "condition_id_a", "condition_id_b",
    ])
    result = plan_or_execute_mvpa_rdm_export(
        _config(), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert result["valid"] is valid, result["errors"]


def test_rdm_records_actual_student_level_and_method(tmp_path: Path) -> None:
    _write_table(tmp_path, _rows_for_two_condition())
    config = _config(rdms=[_two_condition_rdm(group_summary={"ci_level": 0.90})])
    result = plan_or_execute_mvpa_rdm_export(config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path})
    assert result["valid"], result["errors"]
    row = result["rdms"][0]["long_rows"][0]
    assert row["ci_high"] == pytest.approx(4 + 2 * 6.313751515)
    assert row["ci_level"] == 0.9
    assert row["ci_method"] == "student_t_two_sided"


@pytest.mark.parametrize("settings", [{"ci_level": 95}, {"ci_method": "normal"}, "median"])
def test_rdm_rejects_invalid_intervals(settings: object) -> None:
    assert validate_mvpa_rdm_export_document(_config(rdms=[_two_condition_rdm(group_summary=settings)]))


def test_rdm_rejects_colliding_outputs(tmp_path: Path) -> None:
    _write_table(tmp_path, _rows_for_two_condition())
    config = _config(rdms=[_two_condition_rdm(), _two_condition_rdm(rdm_id="another")])
    result = plan_or_execute_mvpa_rdm_export(config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path})
    assert not result["valid"] and result["errors"]


def test_rdm_rejects_underflowed_participant_mean(tmp_path: Path) -> None:
    rows = _rows_for_two_condition()
    for row in rows:
        row["crossnobis"] = 5e-324 if row["roi_label"] == "RoiA" else 0.0
    _write_table(tmp_path, rows)
    result = plan_or_execute_mvpa_rdm_export(_config(), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path})
    assert not result["valid"] and "rescale" in str(result["errors"]).lower()


@pytest.mark.parametrize("options", [
    {"statistics": {}}, {"group_summary": {"fdr_by": ["N"]}}, {"output_basename": r"nested\plot"}, {"output_formats": ["svg", ".SVG"]},
])
def test_rdm_rejects_ignored_settings_or_bad_stems(options: dict) -> None:
    assert validate_mvpa_rdm_export_document(_config(rdms=[_two_condition_rdm(**options)]))


@pytest.mark.parametrize("pairs,key,expected", [
    ([(1e16, 1.), (-1e16, -0.25), (0., 1.)], "group_mean_crossnobis", 7 / 24),
    ([(1e16, 1.), (1e16, 3.)], "sd", 0.5 ** 0.5),
])
def test_pooled_precision_reaches_rdm_summary(tmp_path: Path, pairs: list, key: str, expected: float) -> None:
    rows = [
        {"participant_id": f"sub-{index}", "roi_label": roi, "crossnobis": value}
        for index, pair in enumerate(pairs) for roi, value in zip(("RoiA", "RoiB"), pair)
    ]
    _write_table(tmp_path, rows)
    result = plan_or_execute_mvpa_rdm_export(
        _config(), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert result["valid"], result["errors"]
    export = result["rdms"][0]
    assert export["summary_rows"][0][key] == expected
    assert all(isinstance(row["crossnobis"], float) for row in export["subject_pair_rows"])
    assert export["subject_pair_rows"][0]["pooled_mean_ratio"] == "10000000000000001/2"
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("overrides", [
    {"conditions": [{"id": "item", "label": "pair"}, {"id": "pair"}]},
    {"conditions": [{"id": "item", "label": "condition_id"}, {"id": "pair"}]},
    {"conditions": [{"id": "item", "label": " Item"}, {"id": "pair"}]},
    {"conditions": [{"id": "item", "label": 1}, {"id": "pair"}]},
    {"conditions": [{"id": "item "}, {"id": "pair"}]},
    {"conditions": [{"id": "other", "condition_id": "item"}, {"id": "pair"}]},
    {"conditions": [{"id": "item"}, {"id": "pair"}, None]},
    {"pair_mappings": [{"contrast_id": "x", "condition_a": "item ", "condition_b": "pair"}]},
    {"pair_mappings": [{"contrast_id": 1, "condition_a": "item", "condition_b": "pair"}]},
    {"pair_mappings": [{"contrast_id": "x", "source_contrast_id": "y", "condition_a": "item", "condition_b": "pair"}]},
    {"pairs": []}, {"id": "other"}, {"strict_all_pairs": "false"}, {"symmetric": 1},
    {"diagonal_value": 1}, {"diagonal_value": False}, {"diagonal_value": "1e-500"}, {"diagonal_value": float("nan")},
])
def test_rdm_rejects_ambiguous_matrix_configuration(overrides: dict) -> None:
    assert validate_mvpa_rdm_export_document(_config(rdms=[_two_condition_rdm(**overrides)]))


def _plan(tmp_path: Path, rdm: dict) -> dict:
    return plan_or_execute_mvpa_rdm_export(
        _config(rdms=[rdm]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )


@pytest.mark.parametrize("column", [
    "feature_count", "cv_unit_count", "observation_count", "participant_id", "direction",
    "run_id", "model", "condition_pair_id", "engine_name", "retained_feature_count",
    "n_voxels_used", "pooled_row_count", "pattern_source_name", "roi_source_name", "feature_space_id",
    "roi_definition_id", "feature_count_mean", "mean_cv_unit_count", "source_contrast_id", None, "", " crossnobis",
    "mean_valid_cv_units", "mean_roi_count_per_participant", "dropped_noise_feature_count",
    "dropped_nonfinite_feature_count", "dropped_noise_count", "nonfinite_feature_count", "dropped_feature_fraction",
])
def test_rdm_requires_a_distance_column(column: object) -> None:
    errors = validate_mvpa_rdm_export_document(_config(rdms=[_two_condition_rdm(value_column=column)]))
    assert "value_column" in str(errors)


@pytest.mark.parametrize("change", [{"value": "distance_value"}, {"value": ""}, {"across": "feature_count"}])
def test_rdm_aggregation_respects_distance_and_support_roles(change: dict) -> None:
    rdm = _two_condition_rdm()
    rdm["aggregate_within_participant"].update(change)
    assert validate_mvpa_rdm_export_document(_config(rdms=[rdm]))


@pytest.mark.parametrize("field", ["n_voxels_used", "retained_feature_count"])
def test_manual_width_aliases_belong_in_context(tmp_path: Path, field: str) -> None:
    rows = [dict(row, engine_name="manual_diagonal_crossnobis_v1", **{field: 1})
            for row in _rows_for_two_condition()[:4]]
    _write_table(tmp_path, rows, columns=[*rows[0], "analysis_variant", "phase_id", "contrast_id"])
    result = _plan(tmp_path, _two_condition_rdm())
    assert not result["valid"] and field in str(result["errors"]) and "context" in str(result["errors"])


def test_partial_triangular_rdm_preserves_mapping_and_blanks(tmp_path: Path) -> None:
    _write_table(tmp_path, _rows_for_two_condition())
    rdm = _two_condition_rdm(
        conditions=[{"id": "pair"}, {"id": "item"}, {"id": "other"}], symmetric=False, strict_all_pairs=False,
    )
    result = _plan(tmp_path, rdm)
    assert result["valid"], result["errors"]
    export = result["rdms"][0]
    assert export["matrix_rows"] == [
        {"condition_id": "pair", "pair": 0, "item": "", "other": ""},
        {"condition_id": "item", "pair": 4, "item": 0, "other": ""},
        {"condition_id": "other", "pair": "", "item": "", "other": 0},
    ]
    assert len(export["long_rows"]) == 1
    assert export["manifest"]["participant_support"] == "common"


@pytest.mark.parametrize("column", [
    "analysis_variant", "family_id", "phase_id", "roi_label", "roi_source_name", "pattern_source_name",
    "direction", "model", "engine_name", "normalization_method", "session_id", "task_id", "run_id",
])
def test_rdm_checks_context_between_pairs(tmp_path: Path, column: str) -> None:
    ids = ["a", "b", "c"]
    rows = _rows_for_all_pairs(ids)
    for row in rows:
        row[column] = "first" if row["contrast_id"] == "a_minus_b" else "other"
    _write_table(tmp_path, rows, columns=["participant_id", "crossnobis", "contrast_id", column])
    rdm = _n_condition_rdm(ids)
    rdm.update(filters={}, output_basename="matrix")
    result = _plan(tmp_path, rdm)
    assert not result["valid"] and column in str(result["errors"])


@pytest.mark.parametrize("second", ["run", "session", ""])
def test_rdm_one_cv_unit_across_pairs(tmp_path: Path, second: str) -> None:
    ids = ["a", "b", "c"]
    rows = _rows_for_all_pairs(ids)
    for row in rows:
        row["cv_unit"] = "run" if row["contrast_id"] == "a_minus_b" else second
    _write_table(tmp_path, rows, columns=[*rows[0], "analysis_variant"])
    result = _plan(tmp_path, _n_condition_rdm(ids))
    if second != "run":
        assert not result["valid"] and "cv_unit" in str(result["errors"])
        return
    assert result["valid"], result["errors"]
    for key in ("subject_pair_rows", "long_rows"):
        assert {row["cv_unit"] for row in result["rdms"][0][key]} == {"run"}


@pytest.mark.parametrize("column", ["roi_label", "roi_source_name"])
def test_rdm_checks_complete_roi_pool_between_pairs(tmp_path: Path, column: str) -> None:
    ids = ["a", "b", "c"]
    rows = [{**row, "roi_label": roi, "roi_source_name": roi} for row in _rows_for_all_pairs(ids) for roi in ("X", "Y")]
    for row in rows:
        if row["contrast_id"] == "a_minus_b" and row["roi_label"] == "X":
            row[column] = "Z"
    _write_table(tmp_path, rows, columns=[
        "participant_id", "analysis_variant", "contrast_id", "crossnobis", "roi_label", "roi_source_name",
    ])
    rdm = _n_condition_rdm(ids)
    rdm["aggregate_within_participant"] = {"enabled": True, "across": "roi_label"}
    result = _plan(tmp_path, rdm)
    assert not result["valid"] and result["errors"]


@pytest.mark.parametrize("change_roster", [False, True])
def test_rdm_reports_actual_rosters_even_with_equal_counts(tmp_path: Path, change_roster: bool) -> None:
    ids = ["a", "b", "c"]
    rows = _rows_for_all_pairs(ids)
    rows[0].update(participant_id="003" if change_roster else "001", crossnobis=-8)
    for row in rows:
        units = 2 if row["contrast_id"] == "a_minus_b" else 3
        row.update(feature_count=4 if row["participant_id"] == "sub-002" else 5,
                   cv_unit_count=units, observation_count=2 * units)
    _write_table(tmp_path, rows)
    result = _plan(tmp_path, _n_condition_rdm(ids))
    assert result["valid"], result["errors"]
    export = result["rdms"][0]
    assert export["manifest"]["participant_support"] == ("pair_specific" if change_roster else "common")
    assert any("participant" in msg.lower() for msg in result["warnings"]) == change_roster
    assert [row["n"] for row in export["long_rows"]] == [2, 2, 2]
    assert export["matrix_rows"][0]["B"] == (-8 + 4.5) / 2
    assert len(export["subject_pair_rows"]) == 6


@pytest.mark.parametrize("change", [
    {"cv_labels": ["1", "1", "3"]}, {"cv_labels": ["1", "2"]}, {"cv_labels": "123"},
    {"excluded_cv_labels": ["run-1"]}, {"excluded_cv_labels": ["4", "4"]}, {"excluded_cv_labels": "4"},
    {"invalid_runs": ["3"]}, {"excluded_runs": ["run-3"]}, {"invalid_runs": ["4", "run-4"]},
    {"valid_runs": ["1", "2", "4"]}, {"sigma_pooling_source_runs": ["1", "2", "4"]},
    {"sigma_pooling_source_runs": ["1", "2", "2"]}, {"pattern_ids": ["a"] * 6},
    {"pattern_ids": list("abcde")}, {"excluded_pattern_ids": ["a"]},
    {"observation_counts": {"pair": 3, "item": 4}}, {"observation_counts": {"pair": 2, "item": 4}},
    {"observation_counts": {"other": 3, "item": 3}}, {"observation_counts": [3, 3]},
    {"retained_feature_count": 8}, {"original_feature_count": 9}, {"dropped_feature_count": 1},
    {},
])
def test_rdm_checks_prepared_pair_evidence(tmp_path: Path, change: dict) -> None:
    context = {
        "cv_labels": ["1", "2", "3"], "valid_runs": ["3", "2", "1"],
        "sigma_pooling_source_runs": ["run-1", "run-2", "run-3"],
        "excluded_cv_labels": ["4"], "excluded_runs": [], "invalid_runs": [],
        "pattern_ids": list("abcdef"), "excluded_pattern_ids": ["g"], "observation_counts": {"pair": 3, "item": 3},
        "retained_feature_count": 10, "original_feature_count": 12, "dropped_feature_count": 2,
    }
    rows = _rows_for_two_condition()[:4]
    for row in rows:
        row.update(engine_name="manual_diagonal_crossnobis_v1", context=json.dumps(context),
                   condition_id_a="item", condition_id_b="pair")
    rows[0]["context"] = json.dumps({**context, **change})
    _write_table(tmp_path, rows, columns=[
        "participant_id", "analysis_variant", "phase_id", "roi_label", "contrast_id", "crossnobis", "context",
        "engine_name", "condition_id_a", "condition_id_b", "feature_count", "cv_unit_count", "observation_count",
    ])
    result = _plan(tmp_path, _two_condition_rdm())
    assert result["valid"] is (not change), result["errors"]


@pytest.mark.parametrize("unit,context,valid", [
    ("run", {"cv_labels": ["1", "run-1", "3"]}, False),
    ("session", {"cv_unit": "run"}, False),
    ("subject", {"cv_labels": ["1", "2", "3"], "excluded_cv_labels": ["sub-2"]}, False),
    ("run", {"cv_unit": "run", "cv_labels": ["1", "run-01", "3"]}, True),
    ("custom", {"cv_labels": ["1", "run-1", "3"]}, True),
])
def test_typed_cv_in_rdm_distance_tables(tmp_path: Path, unit, context, valid) -> None:
    rows = _rows_for_two_condition()[:4]
    for row in rows:
        row.update(cv_unit=unit, context=json.dumps(context), engine_name="native_reference")
    _write_table(tmp_path, rows, columns=[
        "participant_id", "analysis_variant", "phase_id", "roi_label", "contrast_id", "crossnobis",
        "engine_name", "cv_unit_count", "cv_unit", "context",
    ])
    result = _plan(tmp_path, _two_condition_rdm())
    assert result["valid"] is valid, result["errors"]


@pytest.mark.parametrize("column", ["cv_labels", "valid_runs", "invalid_runs", "excluded_cv_labels",
                                    "sigma_pooling_source_runs", "run_pair_details", "observation_counts",
                                    "n_valid_runs"])
def test_rdm_requires_context_for_flat_support(tmp_path: Path, column: str) -> None:
    rows = _rows_for_two_condition()[:4]
    rows[0].update(cv_unit="session", **{column: "2" if column == "n_valid_runs" else '["1","ses-1"]'})
    _write_table(tmp_path, rows, columns=[
        "participant_id", "analysis_variant", "phase_id", "roi_label", "contrast_id", "crossnobis",
        "cv_unit", column,
    ])
    result = _plan(tmp_path, _two_condition_rdm())
    assert not result["valid"] and column in str(result["errors"]) and "context" in str(result["errors"])


@pytest.mark.parametrize("change", [
    {}, {"run_id_j": "03"}, {"n_voxels_used": 9}, {"distance": 0.5}, {"dot_product": 1, "distance": 0.1},
])
def test_rdm_checks_manual_run_pair_details(tmp_path: Path, change: dict) -> None:
    pairs = [
        dict(run_id_i=left, run_id_j=right, n_voxels_used=10, dot_product=-1, distance=-0.1)
        for left, right in (("ses-03", "04"), ("04", "05"), ("05", "03"))
    ]
    pairs[0].update(change)
    context = {"cv_unit": "session", "n_valid_runs": 3, "run_pair_details": pairs}
    rows = _rows_for_two_condition()[:4]
    for row in rows:
        row.update(engine_name="manual_diagonal_crossnobis_v1", context=json.dumps(context), crossnobis=-0.1)
    _write_table(tmp_path, rows, columns=[
        "participant_id", "analysis_variant", "phase_id", "roi_label", "contrast_id", "crossnobis",
        "engine_name", "context", "feature_count", "cv_unit_count",
    ])
    result = _plan(tmp_path, _two_condition_rdm())
    assert result["valid"] is (not change), result["errors"]


def test_rdm_requires_flat_endpoints_with_condition_counts(tmp_path: Path) -> None:
    rows = _rows_for_two_condition()[:4]
    for row in rows:
        row["context"] = json.dumps({"observation_counts": {"left": 3, "right": 3}})
    _write_table(tmp_path, rows, columns=[
        "participant_id", "analysis_variant", "phase_id", "roi_label", "contrast_id", "crossnobis", "context",
    ])
    result = _plan(tmp_path, _two_condition_rdm())
    assert not result["valid"] and "condition_id_a" in str(result["errors"])


@pytest.mark.parametrize("fields", [
    {"context": json.dumps({"estimator": "manual_diagonal_crossnobis_v1"})},
    {"engine_name": "manual_diagonal_crossnobis_v1", "context": json.dumps({"estimator": "other"})},
    {"engine_name": "manual_diagonal_crossnobis_v1", "normalization_method": "identity"},
    {"engine_name": "manual_diagonal_crossnobis_v1", "feature_count": 1},
    {"engine_name": "manual_diagonal_crossnobis_v1",
     "context": json.dumps({"original_feature_count": 4, "dropped_feature_count": 3})},
])
def test_rdm_rejects_inconsistent_manual_evidence(tmp_path: Path, fields: dict) -> None:
    rows = [{**row, **fields} for row in _rows_for_two_condition()[:4]]
    _write_table(tmp_path, rows, columns=[
        "participant_id", "analysis_variant", "phase_id", "roi_label", "contrast_id", "crossnobis", *fields,
    ])
    result = _plan(tmp_path, _two_condition_rdm())
    assert not result["valid"] and result["errors"]


@pytest.mark.parametrize("varies", [False, True])
def test_rdm_keeps_custom_group_constant_across_pairs(tmp_path: Path, varies: bool) -> None:
    ids = ["a", "b", "c"]
    rows = _rows_for_all_pairs(ids)
    for row in rows:
        row["variant_group"] = "alt" if varies and row["contrast_id"] == "a_minus_b" else "main"
    _write_table(tmp_path, rows, columns=[
        "participant_id", "analysis_variant", "roi_label", "contrast_id", "crossnobis", "variant_group",
    ])
    rdm = _n_condition_rdm(ids)
    rdm["aggregate_within_participant"] = {
        "enabled": True, "across": "roi_label", "group_by": ["participant_id", "contrast_id", "variant_group"],
    }
    result = _plan(tmp_path, rdm)
    assert result["valid"] is (not varies), result["errors"]


@pytest.mark.parametrize("use_default", [True, False])
def test_rdm_reads_selected_tables_only_and_reports_default_columns(tmp_path: Path, monkeypatch, use_default: bool) -> None:
    from research_platform.analysis.mvpa import rdm_export

    default = _write_table(tmp_path, _rows_for_two_condition())
    selected = _write_table(tmp_path, _rows_for_two_condition(), filename="extra.tsv", columns=[
        "participant_id", "analysis_variant", "phase_id", "roi_label", "contrast_id", "crossnobis", "extra",
    ])
    if not use_default:
        default.write_text("x\tx\n")
    reads = []
    reader = rdm_export.read_table

    def read(path, errors):
        reads.append(path)
        return reader(path, errors)

    monkeypatch.setattr(rdm_export, "read_table", read)
    config = _config(rdms=[
        _two_condition_rdm(enabled=use_default),
        _two_condition_rdm(enabled=use_default, rdm_id="again", output_basename="another"),
        _two_condition_rdm(rdm_id="extra", input={"relative_path": str(selected.relative_to(tmp_path))},
                           output_basename="extra"),
    ])
    result = plan_or_execute_mvpa_rdm_export(config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path})
    assert result["valid"], result["errors"]
    assert reads == ([default, selected] if use_default else [selected])
    assert result["input_table"]["columns"] == (default.read_text().splitlines()[0].split("\t") if use_default else [])
    assert result["input_table"]["row_count"] == (5 if use_default else 0)
    assert result["rdms"][-1]["input_table"]["columns"][-1] == "extra"
