from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pytest

from research_platform.analysis.mvpa.figure_export import (
    _annotation_text,
    plan_or_execute_mvpa_figure_export,
    validate_mvpa_figure_export_document,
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
            "path": ".research-platform/mvpa/reports/{figure_set}/figures",
        },
        "figures": [
            _strip_figure(),
        ],
    }
    payload.update(overrides)
    return {"mvpa_figure_export": payload}


def _strip_figure(**overrides: object) -> dict[str, object]:
    figure: dict[str, object] = {
        "figure_id": "roiwise_encoding_main",
        "kind": "strip_mean_ci",
        "filters": {
            "analysis_variant": "main",
            "phase_id": "encoding",
            "contrast_id": "pair_minus_item",
        },
        "x": "roi_label",
        "y": "crossnobis",
        "order": ["RoiA", "RoiB"],
        "display_labels": {"RoiA": "ROI A", "RoiB": "ROI B"},
        "title": "Encoding crossnobis",
        "ylabel": "Crossnobis",
        "xlabel": "ROI",
        "zero_line": True,
        "ci_level": 0.95,
        "jitter_width": 0.0,
        "random_seed": 7,
        "output_basename": "ses-01_task-memory_desc-RoiwiseEncodingCrossnobis_mvpa",
        "output_formats": ["svg", "pdf", "png"],
        "dpi": 120,
    }
    figure.update(overrides)
    return figure


def _category_figure(**overrides: object) -> dict[str, object]:
    figure: dict[str, object] = {
        "figure_id": "phase_summary_main",
        "kind": "category_distribution_mean_ci",
        "filters": {"analysis_variant": "main", "phase_id": "encoding", "contrast_id": "pair_minus_item"},
        "aggregate": {
            "group_by": ["participant_id", "analysis_variant", "phase_id", "contrast_id"],
            "value": "crossnobis",
            "method": "mean",
            "across": "roi_label",
        },
        "x": "phase_id",
        "y": "crossnobis",
        "order": ["encoding"],
        "display_labels": {"encoding": "Encoding"},
        "title": "Phase summary",
        "ylabel": "Mean crossnobis",
        "xlabel": "Phase",
        "zero_line": True,
        "violin": True,
        "jitter_width": 0.0,
        "output_basename": "ses-01_task-memory_desc-EncodingRecognitionCrossnobisSummary_mvpa",
        "output_formats": ["svg", "pdf", "png"],
        "dpi": 120,
    }
    figure.update(overrides)
    return figure


def _write_table(artifact_root: Path, rows: list[dict[str, object]], *, columns: list[str] | None = None) -> Path:
    path = artifact_root / ".research-platform" / "mvpa" / "reports" / "baseline_crossnobis" / "subject.tsv"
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
            }
            base.update(row)
            writer.writerow({column: base.get(column, "") for column in fieldnames})
    return path


def _rows_for_strip() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for participant_id, value in (("sub-001", 1.0), ("sub-002", 2.0), ("sub-003", 3.0)):
        rows.append({"participant_id": participant_id, "roi_label": "RoiA", "crossnobis": value})
    for participant_id, value in (("sub-001", 2.0), ("sub-002", 4.0), ("sub-003", 6.0)):
        rows.append({"participant_id": participant_id, "roi_label": "RoiB", "crossnobis": value})
    rows.append(
        {
            "participant_id": "sub-001",
            "analysis_variant": "sensitivity",
            "roi_label": "RoiA",
            "crossnobis": 100.0,
        }
    )
    return rows


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_config_validation_accepts_figure_export_document() -> None:
    assert validate_mvpa_figure_export_document(_config()) == []


def test_missing_y_is_a_configuration_error(tmp_path: Path) -> None:
    figure = _strip_figure()
    del figure["y"]
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[figure]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and ".y" in str(result["errors"])


def test_plan_mode_writes_nothing(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_strip())

    result = plan_or_execute_mvpa_figure_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is True
    assert result["executed"] is False
    assert result["figures"][0]["row_counts"] == {"plot_data": 6, "summary": 2}
    assert not (artifact_root / ".research-platform" / "mvpa" / "reports" / "baseline_crossnobis" / "figures").exists()


def test_strip_mean_ci_filters_rows_and_computes_mean_and_ci(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_strip())

    result = plan_or_execute_mvpa_figure_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is True
    roi_a_summary = result["figures"][0]["summary_rows"][0]
    assert roi_a_summary["category"] == "RoiA"
    assert roi_a_summary["n"] == 3
    assert roi_a_summary["mean"] == pytest.approx(2.0)
    assert roi_a_summary["sd"] == pytest.approx(1.0)
    assert roi_a_summary["sem"] == pytest.approx(1.0 / math.sqrt(3))
    assert roi_a_summary["ci_low"] == pytest.approx(2.0 - 4.3026527299 / math.sqrt(3))
    assert roi_a_summary["ci_high"] == pytest.approx(2.0 + 4.3026527299 / math.sqrt(3))
    assert all(row["analysis_variant"] == "main" for row in result["figures"][0]["plot_data_rows"])


def test_category_distribution_aggregates_within_participant_only(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(
        artifact_root,
        [
            {"participant_id": "sub-001", "roi_label": "RoiA", "crossnobis": 1.0},
            {"participant_id": "sub-001", "roi_label": "RoiB", "crossnobis": 3.0},
            {"participant_id": "sub-002", "roi_label": "RoiA", "crossnobis": 5.0},
            {"participant_id": "sub-002", "roi_label": "RoiB", "crossnobis": 7.0},
        ],
    )

    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[_category_figure()]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is True
    plot_values = [row["crossnobis"] for row in result["figures"][0]["plot_data_rows"]]
    assert plot_values == [2.0, 6.0]
    assert result["figures"][0]["plot_data_rows"][0]["pooled_roi_count"] == 2
    assert result["figures"][0]["summary_rows"][0]["n"] == 2
    assert result["figures"][0]["summary_rows"][0]["mean"] == pytest.approx(4.0)


def test_missing_required_columns_fail_cleanly(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(
        artifact_root,
        [{"participant_id": "sub-001"}],
        columns=["participant_id", "analysis_variant", "phase_id", "roi_label", "contrast_id"],
    )

    result = plan_or_execute_mvpa_figure_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is False
    assert any("missing required column" in error for error in result["errors"])


def test_nonnumeric_crossnobis_fails_cleanly(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, [{"participant_id": "sub-001", "crossnobis": "bad"}, {"participant_id": "sub-002"}])

    result = plan_or_execute_mvpa_figure_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is False
    assert any("crossnobis must be finite numeric" in error for error in result["errors"])


def test_too_few_participants_fails_cleanly(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, [{"participant_id": "sub-001", "roi_label": "RoiA", "crossnobis": 1.0}])

    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[_strip_figure(order=["RoiA"])]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is False
    assert any("at least two participants" in error for error in result["errors"])


def test_embedded_windows_drive_path_in_plot_cell_fails_cleanly(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_strip())
    figure = _strip_figure(
        display_labels={"RoiA": r"result=C:\Data\example.tsv", "RoiB": "ROI B"}
    )

    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[figure]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is False
    assert any("plot-data rows contain an absolute local path" in error for error in result["errors"])


def test_execute_writes_vector_and_preview_outputs_with_editable_svg_text(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_strip())

    result = plan_or_execute_mvpa_figure_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    assert result["valid"] is True
    assert result["executed"] is True
    outputs = result["figures"][0]["outputs"]
    for key in ("figure_svg", "figure_pdf", "figure_png", "plot_data_tsv", "summary_tsv", "manifest_json"):
        assert Path(outputs[key]["path"]).is_file()
    svg = Path(outputs["figure_svg"]["path"]).read_text(encoding="utf-8")
    assert "<text" in svg
    assert "Encoding crossnobis" in svg
    plot_rows = _read_tsv(Path(outputs["plot_data_tsv"]["path"]))
    summary_rows = _read_tsv(Path(outputs["summary_tsv"]["path"]))
    manifest = json.loads(Path(outputs["manifest_json"]["path"]).read_text(encoding="utf-8"))
    assert "source_distances_relpath" not in plot_rows[0]
    assert summary_rows[0]["mean"] == "2.0"
    assert manifest["editable_text_settings"]["svg.fonttype"] == "none"
    assert manifest["value_column"] == "crossnobis"
    assert manifest["layout_qc"]["status"] == "ok"
    assert manifest["layout_qc"]["warnings"] == []


def test_recognition_like_short_roi_plot_exports_with_zero_layout_warnings(tmp_path: Path) -> None:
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
                "crossnobis": 0.18,
            },
            {
                "participant_id": "sub-002",
                "phase_id": "recognition",
                "roi_label": "RecognitionPrecuneus",
                "contrast_id": "recog_minus_item",
                "crossnobis": 0.22,
            },
            {
                "participant_id": "sub-001",
                "phase_id": "recognition",
                "roi_label": "RecognitionFusiform",
                "contrast_id": "recog_minus_item",
                "crossnobis": 0.16,
            },
            {
                "participant_id": "sub-002",
                "phase_id": "recognition",
                "roi_label": "RecognitionFusiform",
                "contrast_id": "recog_minus_item",
                "crossnobis": 0.24,
            },
        ],
    )
    figure = _strip_figure(
        figure_id="roiwise_recognition_main",
        filters={"analysis_variant": "main", "phase_id": "recognition", "contrast_id": "recog_minus_item"},
        order=["RecognitionPrecuneus", "RecognitionFusiform"],
        display_labels={"RecognitionPrecuneus": "Precuneus", "RecognitionFusiform": "Temporal-occipital / fusiform / lingual"},
        title="Recognition crossnobis by LOSO ROI",
        output_basename="ses-01_task-memory_desc-RoiwiseRecognitionCrossnobis_mvpa",
        layout={"width_inches": 9.5, "height_inches": 6.0},
        x_tick_rotation=25,
    )

    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[figure]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    manifest = json.loads(Path(result["figures"][0]["outputs"]["manifest_json"]["path"]).read_text(encoding="utf-8"))
    assert result["valid"] is True
    assert result["figures"][0]["row_counts"] == {"plot_data": 4, "summary": 2}
    assert manifest["layout_qc"]["status"] == "ok"
    assert manifest["layout_qc"]["warnings"] == []


def test_phase_summary_plot_exports_with_zero_layout_warnings_and_same_row_counts(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    artifact_root = tmp_path / "artifacts"
    _write_table(
        artifact_root,
        [
            {"participant_id": "sub-001", "phase_id": "encoding", "roi_label": "EncA", "contrast_id": "enc_minus_item", "crossnobis": 1.0},
            {"participant_id": "sub-001", "phase_id": "encoding", "roi_label": "EncB", "contrast_id": "enc_minus_item", "crossnobis": 3.0},
            {"participant_id": "sub-002", "phase_id": "encoding", "roi_label": "EncA", "contrast_id": "enc_minus_item", "crossnobis": 5.0},
            {"participant_id": "sub-002", "phase_id": "encoding", "roi_label": "EncB", "contrast_id": "enc_minus_item", "crossnobis": 7.0},
            {"participant_id": "sub-001", "phase_id": "recognition", "roi_label": "RecA", "contrast_id": "recog_minus_item", "crossnobis": 2.0},
            {"participant_id": "sub-001", "phase_id": "recognition", "roi_label": "RecB", "contrast_id": "recog_minus_item", "crossnobis": 4.0},
            {"participant_id": "sub-002", "phase_id": "recognition", "roi_label": "RecA", "contrast_id": "recog_minus_item", "crossnobis": 6.0},
            {"participant_id": "sub-002", "phase_id": "recognition", "roi_label": "RecB", "contrast_id": "recog_minus_item", "crossnobis": 8.0},
        ],
    )
    figure = _category_figure(
        filters={
            "analysis_variant": "main",
            "phase_id": ["encoding", "recognition"],
            "contrast_id": ["enc_minus_item", "recog_minus_item"],
        },
        order=["encoding", "recognition"],
        display_labels={"encoding": "Encoding", "recognition": "Recognition"},
        annotations={"show": True},
        layout={"width_inches": 9.5, "height_inches": 6.2},
    )

    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[figure]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    manifest = json.loads(Path(result["figures"][0]["outputs"]["manifest_json"]["path"]).read_text(encoding="utf-8"))
    assert result["valid"] is True
    assert result["figures"][0]["row_counts"] == {"plot_data": 4, "summary": 2}
    assert [row["crossnobis"] for row in result["figures"][0]["plot_data_rows"]] == [2.0, 6.0, 3.0, 7.0]
    assert manifest["layout_qc"]["status"] == "ok"
    assert manifest["layout_qc"]["warnings"] == []


def test_execute_refuses_overwrite(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_strip())
    config = _config()
    first = plan_or_execute_mvpa_figure_export(
        config,
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )
    second = plan_or_execute_mvpa_figure_export(
        config,
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    assert first["valid"] is True
    assert second["valid"] is False
    assert any("refuses to overwrite" in error for error in second["errors"])


def test_manifest_records_layout_warnings(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    artifact_root = tmp_path / "artifacts"
    _write_table(artifact_root, _rows_for_strip())

    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[_strip_figure(title="Very long title for layout warning", layout_qc={"max_title_chars": 5})]),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    manifest_path = Path(result["figures"][0]["outputs"]["manifest_json"]["path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["layout_qc"]["status"] == "warning"
    assert manifest["layout_qc"]["warnings"]


@pytest.mark.parametrize("problem", ["repeat", "missing", "duplicate", "no_across", "no_participant", "mixed_visit"])
def test_figure_rejects_ambiguous_participant_values(tmp_path: Path, problem: str) -> None:
    figure = _category_figure()
    rows = _rows_for_strip()[:-1]
    if problem == "repeat":
        figure = _strip_figure(order=["RoiA"])
        rows = [{"participant_id": key, "crossnobis": value} for key, value in (("001", 1), ("sub-001", 2), ("002", 9))]
    elif problem == "missing":
        rows.pop()
    elif problem == "duplicate":
        rows.append(rows[0])
    elif problem == "no_across":
        del figure["aggregate"]["across"]
    elif problem == "no_participant":
        figure["aggregate"]["group_by"] = ["phase_id"]
    elif problem == "mixed_visit":
        for row in rows:
            row["session_id"] = "ses-01" if row["roi_label"] == "RoiA" else "ses-02"
    columns = ["participant_id", "roi_label", "crossnobis", "analysis_variant", "phase_id", "contrast_id"]
    if problem == "mixed_visit":
        columns.append("session_id")
    path = _write_table(tmp_path, rows, columns=columns)
    for execute in (False, True):
        result = plan_or_execute_mvpa_figure_export(
            _config(figures=[figure]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert not result["valid"] and result["errors"] and not result["executed"]
        assert not (path.parent / "figures").exists()


def test_figure_explicit_visit_mean_reports_levels_and_unique_participants(tmp_path: Path) -> None:
    rows = [{"participant_id": person, "session_id": visit, "crossnobis": value}
            for person, visit, value in (("1", "ses-01", 1), ("sub-1", "ses-02", 3),
                                         ("001", "ses-01", 5), ("sub-001", "ses-02", 7))]
    _write_table(tmp_path, rows, columns=["participant_id", "session_id", "crossnobis", "roi_label"])
    figure = _strip_figure(filters={}, order=["RoiA"], output_basename="visits",
                           aggregate={"group_by": ["participant_id", "roi_label"], "across": "session_id"})
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[figure]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert result["valid"], result["errors"]
    plot = result["figures"][0]
    assert [row["crossnobis"] for row in plot["plot_data_rows"]] == [2, 6]
    assert [row["participant_id"] for row in plot["plot_data_rows"]] == ["sub-1", "sub-001"]
    assert json.loads(plot["plot_data_rows"][0]["pooled_levels"]) == ["ses-01", "ses-02"]
    summary = plot["summary_rows"][0]
    assert summary["n"] == summary["participant_count"] == 2
    assert summary["mean"] == 4


def test_figure_balanced_mean_is_independent_of_row_order(tmp_path: Path) -> None:
    rows = [
        {"participant_id": person, "roi_label": roi, "crossnobis": value}
        for person in ("A", "B")
        for roi, value in (("A", 1e16), ("B", 1), ("C", -1e16))
    ]
    for order in (rows, rows[::2] + rows[1::2]):
        _write_table(tmp_path, order)
        result = plan_or_execute_mvpa_figure_export(
            _config(figures=[_category_figure()]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
        )
        assert result["valid"], result["errors"]
        assert result["figures"][0]["summary_rows"][0]["mean"] == 1 / 3


def test_figure_does_not_drop_globally_missing_declared_levels(tmp_path: Path) -> None:
    _write_table(tmp_path, _rows_for_strip())
    figure = _category_figure()
    figure["aggregate"]["levels"] = ["RoiA", "RoiB", "RoiC"]
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[figure]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and result["errors"]


def test_rejects_ignored_entity_assertions() -> None:
    figure = _category_figure()
    config = _config(figures=[figure], entities={"ses": "01"})
    assert not validate_mvpa_figure_export_document(config)
    payload = config["mvpa_figure_export"]
    for target in (figure, figure["aggregate"], payload["input"], payload["outputs"]):
        target["dir"] = "AP"
        assert "top-level" in str(validate_mvpa_figure_export_document(config))
        del target["dir"]


@pytest.mark.parametrize("axis", ["session", "ses", "participant", "distance", "wave"])
def test_figure_pool_axis_roles(tmp_path: Path, axis: str) -> None:
    rows = [{"participant_id": person, axis: visit} for person in ("A", "B") for visit in ("01", "02")]
    path = _write_table(tmp_path, rows, columns=["participant_id", axis, "crossnobis", "roi_label"])
    figure = _strip_figure(filters={}, order=["RoiA"], aggregate={"group_by": ["participant_id"], "across": axis})
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[figure]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert result["valid"] == (axis == "wave"), result["errors"]
    if axis in ("ses", "session"):
        assert "session_id" in str(result["errors"])
    assert not (path.parent / "figures").exists()


@pytest.mark.parametrize("problem", ["aliases", "filter_alias", "malformed", "null", "metric"])
def test_figure_rejects_ambiguous_selection(tmp_path: Path, problem: str) -> None:
    rows = [
        {"participant_id": person, "session_id": visit, "metric": "crossnobis"}
        for person in ("A", "B") for visit in ("01", "ses-01")
    ]
    figure = _strip_figure(filters={}, order=["RoiA"], output_basename="visits")
    if problem == "aliases":
        figure["aggregate"] = {"group_by": ["participant_id"], "across": "session_id"}
    elif problem == "filter_alias":
        figure["filters"] = {"session_id": "01"}
    else:
        rows = rows[::2]
        if problem == "metric":
            for row in rows:
                row["metric"] = "euclidean"
        else:
            figure["filters"] = "session_id=ses-02" if problem == "malformed" else {"session_id": None}
    _write_table(tmp_path, rows, columns=["participant_id", "session_id", "roi_label", "crossnobis", "metric"])
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[figure]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and result["errors"]


def test_figure_visit_categories_use_canonical_order(tmp_path: Path) -> None:
    rows = [{"participant_id": person, "session_id": visit} for person in ("A", "B") for visit in ("01", "ses-02")]
    _write_table(tmp_path, rows, columns=["participant_id", "session_id", "crossnobis"])
    figure = _strip_figure(x="session_id", filters={}, order=["02", "ses-01"], output_basename="visits",
                           display_labels={"02": "Follow up", "01": "Baseline"})
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[figure]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert result["valid"], result["errors"]
    assert [row["category_label"] for row in result["figures"][0]["summary_rows"]] == ["Follow up", "Baseline"]


def test_figure_rejects_previously_pooled_rows(tmp_path: Path) -> None:
    rows = [
        {"participant_id": person, "pooled_across": "run_id", "pooled_levels": levels}
        for person, levels in (("A", '["01","02"]'), ("B", '["01","03"]'))
    ]
    _write_table(tmp_path, rows, columns=["participant_id", "roi_label", "crossnobis", "pooled_across", "pooled_levels"])
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[_strip_figure(order=["RoiA"], filters={})]),
        workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and any("pool" in error for error in result["errors"])


def test_observation_count_alone_must_cover_two_conditions_and_two_units(tmp_path: Path) -> None:
    rows = [{"participant_id": person, "observation_count": "3"} for person in ("A", "B")]
    _write_table(tmp_path, rows, columns=["participant_id", "roi_label", "crossnobis", "observation_count"])
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[_strip_figure(order=["RoiA"], filters={})]),
        workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and any("observation_count" in error for error in result["errors"])


@pytest.mark.parametrize("field", ["model", "direction", "pattern_source_name", "roi_source_name"])
def test_figure_rejects_mixed_source_context(tmp_path: Path, field: str) -> None:
    rows = _rows_for_strip()
    for row in rows:
        row[field] = "first"
    rows[0][field] = "second"
    _write_table(tmp_path, rows, columns=[
        "participant_id", "analysis_variant", "phase_id", "roi_label", "contrast_id", "crossnobis", field,
    ])
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[_category_figure()]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and result["errors"]


@pytest.mark.parametrize("second", ["session", ""])
def test_figure_rejects_mixed_cv_unit(tmp_path: Path, second: str) -> None:
    rows = [dict(row, cv_unit="run") for row in _rows_for_strip()[:3]]
    rows[1]["cv_unit"] = second
    _write_table(tmp_path, rows, columns=list(rows[0]))
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[_strip_figure(order=["RoiA"], filters={})]),
        workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and "cv_unit" in str(result["errors"])


@pytest.mark.parametrize("change", [
    {"y": "feature_count"}, {"aggregate": {"value": "observation_count"}},
    {"aggregate": {"value": "score"}}, {"aggregate": {"value": None}},
    {"aggregate": {"across": "feature_count"}},
    {"y": "mean_valid_cv_units"}, {"y": "mean_roi_count_per_participant"},
    {"y": "dropped_noise_feature_count"}, {"aggregate": {"across": "dropped_nonfinite_feature_count"}},
])
def test_figure_keeps_one_distance_and_independent_levels(change: dict) -> None:
    figure = _category_figure(y=change.get("y", "crossnobis"))
    figure["aggregate"].pop("value")
    figure["aggregate"].update(change.get("aggregate", {}))
    assert validate_mvpa_figure_export_document(_config(figures=[figure]))


@pytest.mark.parametrize("selected", [-2, 2])
def test_figure_checks_manual_evidence_for_selected_value(tmp_path: Path, selected: int) -> None:
    context = json.dumps({"run_pair_details": [dict(run_id_i="1", run_id_j="2", distance=-2)]})
    rows = [dict(row, score=selected, crossnobis="unused", engine_name="manual_diagonal_crossnobis_v1",
                 context=context) for row in _rows_for_strip()[:3]]
    _write_table(tmp_path, rows, columns=list(rows[0]))
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[_strip_figure(y="score", order=["RoiA"], filters={})]),
        workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert result["valid"] is (selected == -2), result["errors"]
    if result["valid"]:
        assert result["figures"][0]["manifest"]["value_column"] == "score"


@pytest.mark.parametrize("key", ["condition_pair_id", "condition_id_a"])
@pytest.mark.parametrize("nested", [True, False])
def test_figure_declared_pair_needs_retained_contrast(tmp_path: Path, key: str, nested: bool) -> None:
    rows = _rows_for_strip()[:3]
    for i, row in enumerate(rows):
        if key == "condition_pair_id":
            row[key] = f"pair{i}"
        else:
            row.update(condition_id_a=f"a{i}", condition_id_b="b")
        if nested:
            row["group_key"] = json.dumps({key: row[key]})
    _write_table(tmp_path, rows, columns=list(rows[0]))
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[_strip_figure(order=["RoiA"], filters={})]),
        workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and "contrast_id" in str(result["errors"])


def test_figure_custom_flat_levels_keep_cv_unit(tmp_path: Path) -> None:
    rows = [
        dict(row, acquisition=level, context='{"cv_unit":"session"}')
        for row in _rows_for_strip()[:3] for level in ("short", "long")
    ]
    _write_table(tmp_path, rows, columns=[*rows[0], "phase_id"])
    figure = _category_figure(filters={}, aggregate={
        "group_by": ["participant_id"], "value": "crossnobis", "method": "mean", "across": "acquisition",
    })
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[figure]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert result["valid"], result["errors"]
    planned = result["figures"][0]
    assert [row["cv_unit"] for row in planned["plot_data_rows"]] == ["session"] * 3
    assert planned["summary_rows"][0]["cv_unit"] == "session"


def test_figure_annotation_uses_actual_level_and_marks_constant_cells(tmp_path: Path) -> None:
    rows = _rows_for_strip()
    for row in rows:
        if row["roi_label"] == "RoiB":
            row["crossnobis"] = 1.0
    _write_table(tmp_path, rows)
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[_strip_figure(ci_level=0.9)]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert result["valid"], result["errors"]
    variable, constant = result["figures"][0]["summary_rows"]
    assert "90% CI" in _annotation_text(variable)
    assert variable["ci_high"] == pytest.approx(2 + 2.91998558 / math.sqrt(3))
    assert constant["ci_method"] == "not_available"
    assert constant["ci_low"] == constant["ci_high"] == ""
    assert "unavailable" in _annotation_text(constant)


@pytest.mark.parametrize("level", [1, 0, 1e-40, False, None, "bad", math.nan, math.inf])
def test_figure_rejects_invalid_intervals(level: object) -> None:
    errors = validate_mvpa_figure_export_document(_config(figures=[_strip_figure(ci_level=level)]))
    assert any("ci_level" in error for error in errors)


def test_figure_requires_scipy_for_student_interval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_table(tmp_path, _rows_for_strip())
    monkeypatch.setitem(sys.modules, "scipy", None)
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[_strip_figure(ci_level=0.9)]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and any("SciPy" in error for error in result["errors"])


def test_annotation_preserves_narrow_intervals() -> None:
    text = _annotation_text({
        "mean": 1.0, "ci_low": 0.9999999, "ci_high": 1.0000001, "ci_level": 0.95,
        "ci_method": "student_t_two_sided",
    })
    assert "[1, 1]" not in text


def test_annotation_mean_stays_inside_narrow_interval() -> None:
    text = _annotation_text({
        "mean": 1.234401, "ci_low": 1.234399, "ci_high": 1.234403, "ci_level": 0.95,
        "ci_method": "student_t_two_sided",
    })
    assert "M=1.234401" in text


def test_figure_rejects_colliding_outputs(tmp_path: Path) -> None:
    _write_table(tmp_path, _rows_for_strip())
    config = _config(figures=[_strip_figure(), _strip_figure(figure_id="another")])
    result = plan_or_execute_mvpa_figure_export(config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path})
    assert not result["valid"] and result["errors"]


def test_figure_rejects_underflowed_group_mean(tmp_path: Path) -> None:
    rows = _rows_for_strip()
    for row, value in zip(rows, [1.0, -1.0, 5e-324]):
        row["crossnobis"] = value
    _write_table(tmp_path, rows)
    result = plan_or_execute_mvpa_figure_export(_config(), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path})
    assert not result["valid"] and "rescale" in str(result["errors"]).lower()


@pytest.mark.parametrize("options", [
    {"statistics": {}}, {"fdr_by": ["N"]}, {"display_labels": {"RoiA": " "}}, {"output_basename": r"nested\plot"}, {"output_formats": ["svg", ".SVG"]},
])
def test_figure_rejects_ignored_settings_or_bad_labels(options: dict) -> None:
    assert validate_mvpa_figure_export_document(_config(figures=[_strip_figure(**options)]))


@pytest.mark.parametrize("pairs,key,expected", [
    ([(1e16, 1.), (-1e16, -0.25), (0., 1.)], "mean", 7 / 24),
    ([(1e16, 1.), (1e16, 3.)], "sd", 0.5 ** 0.5),
])
def test_pooled_precision_reaches_figure_summary(tmp_path: Path, pairs: list, key: str, expected: float) -> None:
    rows = [
        {"participant_id": f"sub-{index}", "roi_label": roi, "crossnobis": value}
        for index, pair in enumerate(pairs) for roi, value in zip(("RoiA", "RoiB"), pair)
    ]
    _write_table(tmp_path, rows)
    result = plan_or_execute_mvpa_figure_export(
        _config(figures=[_category_figure()]), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert result["valid"], result["errors"]
    export = result["figures"][0]
    assert export["summary_rows"][0][key] == expected
    assert all(isinstance(row["crossnobis"], float) for row in export["plot_data_rows"])
    assert export["plot_data_rows"][0]["pooled_mean_ratio"] == "10000000000000001/2"
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("alias", ["input", "input_table"])
def test_figure_rejects_item_input_override(tmp_path: Path, alias: str) -> None:
    _write_table(tmp_path, _rows_for_strip())
    config = _config(figures=[_strip_figure(**{alias: {"path": "missing.tsv"}})])
    result = plan_or_execute_mvpa_figure_export(config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path})
    assert not result["valid"] and alias in str(result["errors"])
