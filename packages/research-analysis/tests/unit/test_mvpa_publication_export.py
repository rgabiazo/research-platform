from __future__ import annotations

import csv
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import re

import pytest

from research_platform.analysis.mvpa.publication_export import (
    _signflip_p_two,
    _write_json_atomic,
    _write_text_atomic,
    _write_tsv_atomic,
    plan_or_execute_mvpa_publication_export,
    validate_mvpa_publication_export_document,
)


def _brute_force_signflip_p_two(values: list[float]) -> Fraction:
    exact_values = [Fraction(*value.as_integer_ratio()) for value in values]
    observed = abs(sum(exact_values, start=Fraction()))
    extreme_count = sum(
        abs(
            sum(
                (sign * value for sign, value in zip(signs, exact_values, strict=True)),
                start=Fraction(),
            )
        )
        >= observed
        for signs in itertools.product((-1, 1), repeat=len(exact_values))
    )
    return Fraction(extreme_count, 2 ** len(exact_values))


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0.1, 0.2, 0.3], 0.25),
        ([1.0, -1.0], 1.0),
        ([-0.2, -0.2, 0.4], 1.0),
    ],
)
def test_exact_signflip_regression_probabilities(values: list[float], expected: float) -> None:
    assert _signflip_p_two(values, seed=11) == (expected, "exact_meet_in_middle")


@pytest.mark.parametrize(
    "values",
    [
        [0.1, -0.2, 0.4, -0.8],
        [1.0, -1.0, 2.0**-40, -(2.0**-41)],
        [2.0**100, -(2.0**100), 0.125, -0.25, 0.5],
        [1.0e-100, -2.0e-100, 4.0e-100, -8.0e-100, 16.0e-100],
    ],
)
def test_exact_signflip_agrees_with_independent_fraction_oracle(values: list[float]) -> None:
    expected = float(_brute_force_signflip_p_two(values))
    actual, method = _signflip_p_two(values, seed=17)

    assert method == "exact_meet_in_middle"
    assert actual == expected
    assert 0.0 <= actual <= 1.0


def test_exact_signflip_all_same_sign_counts_observed_and_inverse() -> None:
    values = [0.125, 0.25, 0.5, 1.0]
    probability, method = _signflip_p_two(values, seed=23)

    assert method == "exact_meet_in_middle"
    assert probability == 2 / (2 ** len(values))


def test_monte_carlo_signflip_has_stable_exact_comparison() -> None:
    values = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7] * 4 + [0.8]

    assert _signflip_p_two(values, seed=29) == (0.36209, "monte_carlo_100000")


def _config() -> dict[str, object]:
    return {
        "mvpa_publication_export": {
            "name": "baseline_crossnobis",
            "entities": {"session_id": "ses-01", "task_id": "memory", "direction": "AP"},
            "inputs": {
                "subject_level_table": {
                    "root_ref": "artifact_root",
                    "path": ".research-platform/mvpa/reports/baseline_crossnobis/distances.tsv",
                },
                "audit_table": {
                    "root_ref": "artifact_root",
                    "path": ".research-platform/mvpa/reports/baseline_crossnobis/audit.tsv",
                },
            },
            "outputs": {
                "root_ref": "artifact_root",
                "path": ".research-platform/mvpa/reports/baseline_crossnobis/publication",
            },
            "labels": {
                "roi_display_labels": {"RoiA": "ROI A", "RoiB": "ROI B", "RoiC": "ROI C"},
                "roi_set_display_labels": {"encoding_rois": "Encoding ROIs", "recognition_rois": "Recognition ROIs"},
                "phase_display_labels": {"encoding": "Encoding", "recognition": "Recognition"},
                "contrast_display_labels": {
                    "pair_minus_item": "Pair - item",
                    "recog_pair_minus_item": "Recognition pair - item",
                },
                "analysis_variant_display_labels": {"main": "Primary", "sensitivity": "Sensitivity"},
            },
            "statistics": {"signflip_seed": 11, "bootstrap": {"enabled": False}},
            "tables": {
                "roi_group_inference": {
                    "enabled": True,
                    "filters": {"analysis_variant": "main"},
                    "fdr_by": ["analysis_variant", "phase_id"],
                    "compact_table": {
                        "columns": ["Functional ROIs", "Contrast", "N", "Mean Distance", "95% CI", "Effect Size", "Permutation", "qFDR"]
                    },
                },
                "phase_pooled_group_inference": {
                    "enabled": True,
                    "groups": [
                        {"roi_set_id": "encoding_rois", "roi_family": "primary", "phase_id": "encoding", "roi_labels": ["RoiA", "RoiB"]},
                        {"roi_set_id": "recognition_rois", "roi_family": "primary", "phase_id": "recognition", "roi_labels": ["RoiC"]},
                    ],
                    "fdr_by": ["analysis_variant", "roi_family"],
                    "compact_table": {
                        "columns": ["Functional ROIs", "Analysis", "Contrast", "N", "Mean Distance", "95% CI", "Effect Size", "Permutation", "qFDR"]
                    },
                },
                "rdm_group_summary": {
                    "enabled": True,
                    "sources": [
                        {
                            "rdm_id": "condition_main",
                            "root_ref": "artifact_root",
                            "path": ".research-platform/mvpa/reports/baseline_crossnobis/rdms/condition_summary.tsv",
                        }
                    ],
                },
            },
            "figures": {
                "items": [
                    {
                        "figure_id": "roi_forest",
                        "kind": "roi_group_forest",
                        "output_basename": "ses-01_task-memory_dir-AP_desc-SubjectLevelROIGroupInferenceForest",
                        "figure_size": {"width_inches": 6, "height_inches": 4},
                    },
                    {
                        "figure_id": "roi_violin",
                        "kind": "roi_group_violin_dot",
                        "output_basename": "ses-01_task-memory_dir-AP_desc-SubjectLevelROIGroupInferenceViolinDot",
                        "figure_size": {"width_inches": 6, "height_inches": 4},
                    },
                    {
                        "figure_id": "phase_violin",
                        "kind": "phase_pooled_violin_dot",
                        "output_basename": "ses-01_task-memory_dir-AP_desc-SubjectLevelPhasePooledGroupInferenceViolinDot",
                        "display_labels": {"encoding": "Encoding", "recognition": "Recognition"},
                        "figure_size": {"width_inches": 6, "height_inches": 4},
                    },
                ]
            },
        }
    }


def _config_without_figures() -> dict[str, object]:
    config = _config()
    payload = config["mvpa_publication_export"]
    assert isinstance(payload, dict)
    payload["figures"] = {"items": []}
    return config


def _write_sources(artifact_root: Path) -> None:
    report_root = artifact_root / ".research-platform" / "mvpa" / "reports" / "baseline_crossnobis"
    rows: list[dict[str, str]] = []
    audit_rows: list[dict[str, str]] = []
    main_values = {
        ("encoding", "RoiA", "pair_minus_item"): [0.1, 0.2, 0.3],
        ("encoding", "RoiB", "pair_minus_item"): [0.3, 0.4, 0.5],
        ("recognition", "RoiC", "recog_pair_minus_item"): [0.2, 0.4, 0.6],
    }
    sensitivity_values = {
        ("encoding", "RoiA", "pair_minus_item"): [0.11, 0.21, 0.31],
        ("encoding", "RoiB", "pair_minus_item"): [0.31, 0.41, 0.51],
        ("recognition", "RoiC", "recog_pair_minus_item"): [0.18, 0.38, 0.58],
    }
    for analysis_variant, values_by_key in (("main", main_values), ("sensitivity", sensitivity_values)):
        for (phase_id, roi_label, contrast_id), values in values_by_key.items():
            for index, value in enumerate(values, start=1):
                participant_id = f"sub-{index:03d}"
                row = {
                    "participant_id": participant_id,
                    "analysis_variant": analysis_variant,
                    "phase_id": phase_id,
                    "roi_label": roi_label,
                    "contrast_id": contrast_id,
                    "crossnobis": str(value),
                    "feature_count": str(40 + index),
                    "cv_unit_count": "3",
                    "observation_count": "6",
                }
                rows.append(row)
                audit_rows.append(
                    {
                        **{key: row[key] for key in ("participant_id", "analysis_variant", "phase_id", "roi_label", "contrast_id")},
                        "subject_id": participant_id,
                        "session_id": "ses-01",
                        "task_id": "memory",
                        "mvpa_set": f"{analysis_variant}_{phase_id}",
                        "family_id": "primary_main" if analysis_variant == "main" else "sensitivity",
                        "metric": "crossnobis",
                        "engine_name": "manual_diagonal_crossnobis_v1",
                        "normalization_method": "diagonal",
                        "source_distances_relpath": f".research-platform/mvpa/{analysis_variant}_{phase_id}/distances.tsv",
                    }
                )
    _write_tsv(report_root / "distances.tsv", rows)
    _write_tsv(report_root / "audit.tsv", audit_rows)
    _write_tsv(
        report_root / "rdms" / "condition_summary.tsv",
        [
            {
                "rdm_id": "condition_main",
                "condition_a": "item",
                "condition_b": "pair",
                "condition_a_label": "Item",
                "condition_b_label": "Pair",
                "source_contrast_id": "pair_minus_item",
                "group_mean_crossnobis": "0.25",
                "n": "3",
                "sd": "0.1",
                "sem": "0.057735",
                "ci_low": "0.01",
                "ci_high": "0.49",
            }
        ],
    )


def _toy_publication_style_config() -> dict[str, object]:
    encoding_rois = [f"EncodingRoi{index}" for index in range(1, 7)]
    recognition_rois = [f"RecognitionRoi{index}" for index in range(1, 3)]
    return {
        "mvpa_publication_export": {
            "name": "baseline_crossnobis",
            "entities": {"session_id": "ses-01", "task_id": "exampletask", "direction": "AP"},
            "inputs": {
                "subject_level_table": {
                    "root_ref": "artifact_root",
                    "path": ".research-platform/mvpa/reports/baseline_crossnobis/distances.tsv",
                },
                "audit_table": {
                    "root_ref": "artifact_root",
                    "path": ".research-platform/mvpa/reports/baseline_crossnobis/audit.tsv",
                },
            },
            "outputs": {
                "root_ref": "artifact_root",
                "path": ".research-platform/mvpa/reports/baseline_crossnobis/publication",
            },
            "labels": {
                "phase_display_labels": {"encoding": "Encoding", "recognition": "Recognition"},
                "roi_display_labels": {roi: roi.replace("Roi", " ROI ") for roi in [*encoding_rois, *recognition_rois]},
                "roi_set_display_labels": {"encoding_rois": "Encoding ROIs", "recognition_rois": "Recognition ROIs"},
            },
            "tables": {
                "roi_group_inference": {"enabled": True, "filters": {}, "fdr_by": ["analysis_variant", "phase_id"]},
                "phase_pooled_group_inference": {
                    "enabled": True,
                    "groups": [
                        {"roi_set_id": "encoding_rois", "roi_family": "toy_roi_family", "phase_id": "encoding", "roi_labels": encoding_rois},
                        {"roi_set_id": "recognition_rois", "roi_family": "toy_roi_family", "phase_id": "recognition", "roi_labels": recognition_rois},
                    ],
                    "fdr_by": ["analysis_variant", "roi_family"],
                },
                "rdm_group_summary": {"enabled": False},
            },
            "figures": {
                "items": [],
                "manuscript_primary_main": {
                    "enabled": True,
                    "filters": {"analysis_variant": "main", "family_id": "primary_main"},
                    "expected_counts": {
                        "phase_subject_values": 6,
                        "phase_stats": 2,
                        "roi_subject_values": 24,
                        "roi_stats": 8,
                    },
                    "source_tables": {
                        "phase_subject_values": "tables/ses-01_task-exampletask_dir-AP_desc-SubjectLevelPhasePooledGroupInference_subjectValues.tsv",
                        "phase_stats": "tables/ses-01_task-exampletask_dir-AP_desc-SubjectLevelPhasePooledGroupInference_stats.tsv",
                        "roi_subject_values": "tables/ses-01_task-exampletask_dir-AP_desc-SubjectLevelROIGroupInference_subjectValues.tsv",
                        "roi_stats": "tables/ses-01_task-exampletask_dir-AP_desc-SubjectLevelROIGroupInference_stats.tsv",
                    },
                    "phase_order": ["encoding", "recognition"],
                    "roi_order": [*encoding_rois, *recognition_rois],
                    "encoding_roi_order": encoding_rois,
                    "recognition_roi_order": recognition_rois,
                    "jitter_seed": 123,
                    "output_formats": ["png", "pdf", "svg"],
                    "figure_defaults": {"fail_on_layout_warning": True, "max_label_chars": 80},
                    "figures": {
                        "phase_pooled_violin_dot": {
                            "output_basename": "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainPhasePooledCrossnobisViolinDot",
                            "figure_size": {"width_inches": 6.0, "height_inches": 4.5},
                        },
                        "roi_forest": {
                            "output_basename": "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainROICrossnobisForest",
                            "figure_size": {"width_inches": 7.5, "height_inches": 5.5},
                        },
                        "encoding_roi_dot_ci": {
                            "output_basename": "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainEncodingROICrossnobisDotCI",
                            "figure_size": {"width_inches": 7.5, "height_inches": 5.5},
                        },
                        "recognition_roi_dot_ci": {
                            "output_basename": "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainRecognitionROICrossnobisDotCI",
                            "figure_size": {"width_inches": 7.5, "height_inches": 3.6},
                        },
                    },
                },
            },
        }
    }


def _write_toy_publication_style_sources(artifact_root: Path) -> None:
    report_root = artifact_root / ".research-platform" / "mvpa" / "reports" / "baseline_crossnobis"
    encoding_rois = [f"EncodingRoi{index}" for index in range(1, 7)]
    recognition_rois = [f"RecognitionRoi{index}" for index in range(1, 3)]
    rows: list[dict[str, str]] = []
    audit_rows: list[dict[str, str]] = []
    for analysis_variant, family_id, offset in (("main", "primary_main", 0.0), ("sensitivity", "sensitivity", 0.01)):
        for participant_index in range(1, 4):
            participant_id = f"sub-{participant_index:03d}"
            for roi_index, roi_label in enumerate(encoding_rois, start=1):
                rows.append(
                    {
                        "participant_id": participant_id,
                        "analysis_variant": analysis_variant,
                        "phase_id": "encoding",
                        "roi_label": roi_label,
                        "contrast_id": "pair_enc_hit_minus_item_enc_hit",
                        "crossnobis": str(0.001 * participant_index + 0.002 * roi_index + offset),
                        "feature_count": str(40 + roi_index),
                        "cv_unit_count": "3",
                        "observation_count": "6",
                    }
                )
            for roi_index, roi_label in enumerate(recognition_rois, start=1):
                rows.append(
                    {
                        "participant_id": participant_id,
                        "analysis_variant": analysis_variant,
                        "phase_id": "recognition",
                        "roi_label": roi_label,
                        "contrast_id": "pair_recog_correct_minus_item_recog_correct",
                        "crossnobis": str(0.0015 * participant_index + 0.003 * roi_index + offset),
                        "feature_count": str(48 + roi_index),
                        "cv_unit_count": "3",
                        "observation_count": "6",
                    }
                )
    for row in rows:
        audit_rows.append(
            {
                **{key: row[key] for key in ("participant_id", "analysis_variant", "phase_id", "roi_label", "contrast_id")},
                "subject_id": row["participant_id"],
                "session_id": "ses-01",
                "task_id": "exampletask",
                "mvpa_set": f"{row['analysis_variant']}_{row['phase_id']}",
                "family_id": "primary_main" if row["analysis_variant"] == "main" else "sensitivity",
                "metric": "crossnobis",
                "engine_name": "manual_diagonal_crossnobis_v1",
                "normalization_method": "diagonal",
                "source_distances_relpath": f".research-platform/mvpa/{row['analysis_variant']}_{row['phase_id']}/distances.tsv",
            }
        )
    _write_tsv(report_root / "distances.tsv", rows)
    _write_tsv(report_root / "audit.tsv", audit_rows)


def _write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for row in rows:
        for column in row:
            if column not in columns:
                columns.append(column)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_config_validation_accepts_publication_export_document() -> None:
    assert validate_mvpa_publication_export_document(_config()) == []


def test_plan_mode_is_read_only_and_separates_table_families(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_sources(artifact_root)

    result = plan_or_execute_mvpa_publication_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    assert result["valid"] is True
    assert result["executed"] is False
    assert result["table_families"]["SubjectLevelROIGroupInference"]["row_counts"]["stats"] == 3
    assert result["table_families"]["SubjectLevelPhasePooledGroupInference"]["row_counts"]["stats"] == 4
    assert result["table_families"]["RDMGroupSummary"]["row_counts"]["stats"] == 1
    assert result["recomputed_mvpa_distances"] is False
    assert not (artifact_root / ".research-platform" / "mvpa" / "reports" / "baseline_crossnobis" / "publication").exists()


def test_execute_writes_roi_and_phase_pooled_inference_tables(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_sources(artifact_root)

    result = plan_or_execute_mvpa_publication_export(
        _config_without_figures(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    output_root = artifact_root / ".research-platform" / "mvpa" / "reports" / "baseline_crossnobis" / "publication"
    roi_stats = _read_tsv(output_root / "tables" / "ses-01_task-memory_dir-AP_desc-SubjectLevelROIGroupInference_stats.tsv")
    phase_stats = _read_tsv(output_root / "tables" / "ses-01_task-memory_dir-AP_desc-SubjectLevelPhasePooledGroupInference_stats.tsv")
    phase_values = _read_tsv(output_root / "tables" / "ses-01_task-memory_dir-AP_desc-SubjectLevelPhasePooledGroupInference_subjectValues.tsv")
    compact = _read_tsv(output_root / "tables" / "ses-01_task-memory_dir-AP_desc-SubjectLevelPhasePooledGroupInference_table.tsv")

    roi_a = next(row for row in roi_stats if row["roi_label"] == "RoiA")
    encoding_sub1 = next(row for row in phase_values if row["participant_id"] == "sub-001" and row["analysis_variant"] == "main" and row["phase_id"] == "encoding")
    encoding_main = next(row for row in phase_stats if row["analysis_variant"] == "main" and row["phase_id"] == "encoding")

    assert result["valid"] is True
    assert result["executed"] is True
    assert roi_a["N"] == "3"
    assert math.isclose(float(roi_a["mean_crossnobis"]), 0.2)
    assert math.isclose(float(roi_a["SD"]), 0.1)
    assert roi_a["p_signflip"] == "0.25"
    assert encoding_sub1["crossnobis"] == "0.2"
    assert encoding_sub1["roi_count"] == "2"
    assert math.isclose(float(encoding_main["mean_crossnobis"]), 0.3)
    assert list(compact[0]) == [
        "Functional ROIs",
        "Analysis",
        "Contrast",
        "N",
        "Mean Distance",
        "95% CI",
        "Effect Size",
        "Permutation",
        "qFDR",
    ]
    assert compact[0]["Mean Distance"] == "0.300"


def test_publication_outputs_rdm_group_summary_without_plotting(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_sources(artifact_root)

    result = plan_or_execute_mvpa_publication_export(
        _config_without_figures(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    output_root = artifact_root / ".research-platform" / "mvpa" / "reports" / "baseline_crossnobis" / "publication"
    rdm_manifest = json.loads(
        (output_root / "tables" / "ses-01_task-memory_dir-AP_desc-RDMGroupSummary_manifest.json").read_text(encoding="utf-8")
    )

    assert result["valid"] is True
    stats = _read_tsv(Path(result["table_families"]["RDMGroupSummary"]["outputs"]["stats_tsv"]["path"]))
    assert stats[0]["within_participant_aggregation"] == stats[0]["aggregation_across"] == "unknown"
    assert stats[0]["count_source"] == "reported"
    assert "not ROI-level group inference" in rdm_manifest["description"]
    assert "not phase-pooled group inference" in rdm_manifest["description"]
    assert not (output_root / "figures").exists()


def test_publication_outputs_figure_artifacts(tmp_path: Path) -> None:
    pytest.importorskip(
        "matplotlib",
        reason="publication figure assertions require the optional matplotlib dependency",
    )
    artifact_root = tmp_path / "artifacts"
    _write_sources(artifact_root)

    result = plan_or_execute_mvpa_publication_export(
        _config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    output_root = artifact_root / ".research-platform" / "mvpa" / "reports" / "baseline_crossnobis" / "publication"
    svg = (
        output_root / "figures" / "ses-01_task-memory_dir-AP_desc-SubjectLevelROIGroupInferenceForest.svg"
    ).read_text(encoding="utf-8")

    assert result["valid"] is True
    assert (output_root / "figures" / "ses-01_task-memory_dir-AP_desc-SubjectLevelROIGroupInferenceForest_plotData.tsv").is_file()
    assert (output_root / "figures" / "ses-01_task-memory_dir-AP_desc-SubjectLevelROIGroupInferenceForest_summary.tsv").is_file()
    assert "<text" in svg
    for path in list((output_root / "figures").rglob("*.tsv")) + list((output_root / "figures").rglob("*.json")):
        assert re.search(r"(^|[=\s\"])/[^\s\"]+", path.read_text(encoding="utf-8")) is None


def test_generated_text_outputs_exclude_absolute_local_paths(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_sources(artifact_root)

    result = plan_or_execute_mvpa_publication_export(
        _config_without_figures(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    output_root = artifact_root / ".research-platform" / "mvpa" / "reports" / "baseline_crossnobis" / "publication"
    assert result["valid"] is True
    for path in list(output_root.rglob("*.tsv")) + list(output_root.rglob("*.json")):
        text = path.read_text(encoding="utf-8")
        assert re.search(r"(^|[=\s\"])/[^\s\"]+", text) is None


def test_local_file_uri_is_rejected_before_publication_destination_creation(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_sources(artifact_root)
    config = _config()
    payload = config["mvpa_publication_export"]
    assert isinstance(payload, dict)
    labels = payload["labels"]
    assert isinstance(labels, dict)
    roi_labels = labels["roi_display_labels"]
    assert isinstance(roi_labels, dict)
    roi_labels["RoiA"] = "file:///home/alice/example.tsv"

    with pytest.raises(RuntimeError, match="local absolute path marker"):
        plan_or_execute_mvpa_publication_export(
            config,
            workspace_root=tmp_path,
            root_refs={"artifact_root": artifact_root},
            execute=True,
        )

    output_root = artifact_root / ".research-platform" / "mvpa" / "reports" / "baseline_crossnobis" / "publication"
    forbidden_destination = (
        output_root
        / "tables"
        / "ses-01_task-memory_dir-AP_desc-SubjectLevelROIGroupInference_stats.tsv"
    )
    assert not forbidden_destination.exists()
    assert not list(output_root.rglob("tmp*"))


@pytest.mark.parametrize("suffix", [".tsv", ".json", ".md"])
def test_publication_text_validation_preserves_sentinel_and_leaves_no_temporary_file(
    tmp_path: Path,
    suffix: str,
) -> None:
    destination = tmp_path / f"published{suffix}"
    destination.write_text("sentinel\n", encoding="utf-8")
    entries_before = set(tmp_path.iterdir())

    with pytest.raises(RuntimeError, match="local absolute path marker"):
        if suffix == ".tsv":
            _write_tsv_atomic(destination, [{"source": "command --input /mnt/example/data.tsv"}])
        elif suffix == ".json":
            _write_json_atomic(destination, {"source": r"D:\Data\example.tsv"})
        else:
            _write_text_atomic(destination, r"source \\cluster.example\example-share\data.tsv")

    assert destination.read_text(encoding="utf-8") == "sentinel\n"
    assert set(tmp_path.iterdir()) == entries_before


def test_manuscript_primary_main_filters_and_counts_in_plan_mode(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_toy_publication_style_sources(artifact_root)

    result = plan_or_execute_mvpa_publication_export(
        _toy_publication_style_config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
    )

    output_root = artifact_root / ".research-platform" / "mvpa" / "reports" / "baseline_crossnobis" / "publication"
    assert result["valid"] is True
    assert result["executed"] is False
    assert result["manuscript_primary_main"]["row_counts"] == {
        "phase_subject_values": 6,
        "phase_stats": 2,
        "roi_subject_values": 24,
        "roi_stats": 8,
    }
    assert len(result["manuscript_primary_main"]["figures"]) == 4
    assert not output_root.exists()


def test_manuscript_primary_main_filters_counts_and_outputs(tmp_path: Path) -> None:
    pytest.importorskip(
        "matplotlib",
        reason="manuscript figure assertions require the optional matplotlib dependency",
    )
    artifact_root = tmp_path / "artifacts"
    _write_toy_publication_style_sources(artifact_root)

    result = plan_or_execute_mvpa_publication_export(
        _toy_publication_style_config(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    output_root = artifact_root / ".research-platform" / "mvpa" / "reports" / "baseline_crossnobis" / "publication"
    phase_subject = _read_tsv(output_root / "tables" / "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainPhasePooled_subjectValues.tsv")
    phase_stats = _read_tsv(output_root / "tables" / "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainPhasePooled_stats.tsv")
    roi_subject = _read_tsv(output_root / "tables" / "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainROI_subjectValues.tsv")
    roi_stats = _read_tsv(output_root / "tables" / "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainROI_stats.tsv")
    basenames = [
        "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainPhasePooledCrossnobisViolinDot",
        "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainROICrossnobisForest",
        "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainEncodingROICrossnobisDotCI",
        "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainRecognitionROICrossnobisDotCI",
    ]
    companion_tables = [
        output_root / "tables" / "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainPhasePooled_subjectValues.tsv",
        output_root / "tables" / "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainPhasePooled_stats.tsv",
        output_root / "tables" / "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainROI_subjectValues.tsv",
        output_root / "tables" / "ses-01_task-exampletask_dir-AP_desc-ManuscriptPrimaryMainROI_stats.tsv",
    ]

    assert result["valid"] is True
    assert len(result["manuscript_primary_main"]["figures"]) == 4
    assert result["manuscript_primary_main"]["row_counts"] == {
        "phase_subject_values": 6,
        "phase_stats": 2,
        "roi_subject_values": 24,
        "roi_stats": 8,
    }
    assert all(path.is_file() for path in companion_tables)
    assert len(phase_subject) == 6
    assert len(phase_stats) == 2
    assert len(roi_subject) == 24
    assert len(roi_stats) == 8
    assert {row["analysis_variant"] for row in phase_subject + roi_subject} == {"main"}
    assert {row["family_id"] for row in phase_subject + roi_subject} == {"primary_main"}
    assert not any(row["analysis_variant"] == "sensitivity" for row in phase_subject + roi_subject + phase_stats + roi_stats)
    manuscript_outputs = list((output_root / "figures").glob("*ManuscriptPrimaryMain*"))
    assert len(manuscript_outputs) == 24
    for basename in basenames:
        for suffix in (".png", ".pdf", ".svg", "_plot-data.tsv", "_summary.tsv", "_manifest.json"):
            path = output_root / "figures" / f"{basename}{suffix}"
            assert path.is_file()
        svg = (output_root / "figures" / f"{basename}.svg").read_text(encoding="utf-8")
        manifest = json.loads((output_root / "figures" / f"{basename}_manifest.json").read_text(encoding="utf-8"))
        plot_rows = _read_tsv(output_root / "figures" / f"{basename}_plot-data.tsv")
        assert "<text" in svg
        assert manifest["layout_status"] == "ok"
        assert manifest["layout_warning_count"] == 0
        assert manifest["executed"] is True
        assert manifest["recomputed_statistics"] is False
        assert manifest["source_tables"]["phase_subject_values"].endswith(
            "tables/ses-01_task-exampletask_dir-AP_desc-SubjectLevelPhasePooledGroupInference_subjectValues.tsv"
        )
        assert all(row.get("analysis_variant") != "sensitivity" for row in plot_rows)


def test_execute_refuses_overwrite(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_sources(artifact_root)

    first = plan_or_execute_mvpa_publication_export(
        _config_without_figures(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )
    second = plan_or_execute_mvpa_publication_export(
        _config_without_figures(),
        workspace_root=tmp_path,
        root_refs={"artifact_root": artifact_root},
        execute=True,
    )

    assert first["valid"] is True
    assert second["valid"] is False
    assert any("refuses to overwrite" in error for error in second["errors"])


@pytest.mark.parametrize("execute", [False, True])
@pytest.mark.parametrize("problem", [
    "duplicate_subject", "duplicate_audit", "missing_audit", "extra_audit", "wrong_subject",
    "blank_family", "stale_family", "stale_session", "stale_task", "missing_entities",
    "stale_run", "hidden_run", "mixed_normalization", "blank_contrast", "nonfinite", "empty",
    "single_person", "repeated_visit", "incomplete_pool", "duplicate_group", "implicit_pool",
    "missing_roi", "duplicate_roi", "wrong_method", "empty_selection",
])
def test_invalid_publication_input_stops_before_writes(tmp_path: Path, problem: str, execute: bool) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    audits = tmp_path / config["inputs"]["audit_table"]["path"]
    rows, audit = _read_tsv(subjects), _read_tsv(audits)
    roi = config["tables"]["roi_group_inference"]
    phase = config["tables"]["phase_pooled_group_inference"]
    group = phase["groups"][0]
    if problem == "duplicate_subject":
        rows.append({**rows[0], "participant_id": "001"})
    elif problem == "duplicate_audit":
        audit.append(audit[0])
    elif problem == "missing_audit":
        phase["enabled"] = False
        audit.pop()  # Outside the ROI filter
    elif problem == "extra_audit":
        audit.append({**audit[0], "participant_id": "sub-099", "subject_id": "099"})
    elif problem == "wrong_subject":
        audit[0]["subject_id"] = "sub-099"
    elif problem == "blank_family":
        audit[0]["family_id"] = ""
    elif problem == "stale_family":
        for row in rows:
            row["family_id"] = "other"
    elif problem in {"stale_session", "stale_task"}:
        config["entities"][problem.removeprefix("stale_") + "_id"] = "other"
    elif problem == "missing_entities":
        del config["entities"]
    elif problem in {"stale_run", "hidden_run"}:
        for row in rows + audit:
            row["run_id"] = "01"
        audit[0]["run_id"] = "02"
        if problem == "hidden_run":
            rows[0]["run_id"] = "02"
    elif problem == "mixed_normalization":
        audit[0]["normalization_method"] = "identity"
    elif problem == "blank_contrast":
        rows[0]["contrast_id"] = audit[0]["contrast_id"] = ""
    elif problem == "nonfinite":
        rows[0]["crossnobis"] = "nan"
    elif problem == "empty":
        rows, audit = [], []
    elif problem in {"single_person", "repeated_visit"}:
        phase["enabled"] = False
        rows, audit = rows[:1], audit[:1]
        if problem == "repeated_visit":
            rows[0]["session_id"] = "ses-01"
            rows.append({**rows[0], "session_id": "ses-02"})
            audit.append({**audit[0], "session_id": "ses-02"})
    elif problem == "incomplete_pool":
        rows.pop(0)
        audit.pop(0)
    elif problem == "duplicate_group":
        phase["groups"].append(group)
    elif problem == "implicit_pool":
        del phase["groups"]
    elif problem in {"missing_roi", "duplicate_roi"}:
        group["roi_labels"].append("RoiA" if problem == "duplicate_roi" else "RoiD")
    elif problem == "wrong_method":
        group["method"] = "median"
    elif problem == "empty_selection":
        roi["filters"]["session_id"] = "absent"
    _write_tsv(subjects, rows)
    _write_tsv(audits, audit)

    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
    )

    assert not result["valid"] and result["errors"] and not result["executed"]
    assert not (tmp_path / config["outputs"]["path"]).exists()


def test_publication_joins_visits_before_selection_and_reports_membership(tmp_path: Path) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    audits = tmp_path / config["inputs"]["audit_table"]["path"]
    rows, audit = _read_tsv(subjects), _read_tsv(audits)
    for row in rows:
        row["session_id"] = "ses-01"
    for row in audit:
        row["subject_id"] = row["participant_id"].removeprefix("sub-")
    _write_tsv(subjects, rows + [{**row, "session_id": "ses-02", "crossnobis": "9"} for row in rows])
    _write_tsv(audits, [{**row, "session_id": "ses-02"} for row in audit] + audit[::-1])
    for key in ("roi_group_inference", "phase_pooled_group_inference"):
        config["tables"][key]["filters"] = {"session_id": "ses-01", "task_id": "memory"}
    config["tables"]["phase_pooled_group_inference"]["groups"][0]["roi_labels"] = "*"
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    for key, expected in (("ROI", 0.2), ("PhasePooled", 0.3)):
        outputs = result["table_families"][f"SubjectLevel{key}GroupInference"]["outputs"]
        stats = _read_tsv(Path(outputs["stats_tsv"]["path"]))[0]
        assert stats["N"] == "3" and float(stats["mean_crossnobis"]) == pytest.approx(expected)
        assert (stats["session_id"], stats["task_id"]) == ("ses-01", "memory")
        membership = _read_tsv(Path(outputs["subject_values_tsv"]["path"]))
        assert all(row["session_id"] == "ses-01" for row in membership)
        if key == "PhasePooled":
            assert json.loads(membership[0]["roi_labels"]) == ["RoiA", "RoiB"]


def test_publication_violin_keeps_variants_separate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from research_platform.analysis.mvpa import publication_export

    _write_sources(tmp_path)
    plots = []
    monkeypatch.setattr(publication_export, "_write_figures", plots.extend)
    result = plan_or_execute_mvpa_publication_export(
        _config(), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    phase = next(plot for plot in plots if plot["kind"] == "phase_pooled_violin_dot")
    for summary in phase["summary_rows"]:
        category = summary["cell_label"]
        members = [row for row in phase["plot_rows"] if row["cell_label"] == category]
        assert len(members) == len({row["participant_id"] for row in members}) == summary["N"] == 3
        assert {row["analysis_variant"] for row in members} == {summary["analysis_variant"]}


@pytest.mark.parametrize("problem", ["missing_context", "mismatched_session", "stale_visit", "bad_header",
                                     "duplicate_pool", "conflicting_figure_label", "empty_rdm", "invalid_rdm_n"])
def test_publication_rejects_conflicting_context(tmp_path: Path, problem: str) -> None:
    config = _config()["mvpa_publication_export"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    audit = tmp_path / config["inputs"]["audit_table"]["path"]
    rows, audits = _read_tsv(subjects), _read_tsv(audit)
    if problem == "missing_context":
        for row in audits:
            del row["subject_id"]
        _write_tsv(audit, audits)
    elif problem == "mismatched_session":
        for row in rows:
            row["session_id"] = "ses-01"
        rows[-1]["session_id"] = "ses-02"
        _write_tsv(subjects, rows)
    elif problem == "stale_visit":
        audits[-1]["session_id"] = "ses-02"
        _write_tsv(audit, audits)
    elif problem == "bad_header":
        subjects.write_text(subjects.read_text().replace("feature_count", "crossnobis"))
    elif problem == "duplicate_pool":
        groups = config["tables"]["phase_pooled_group_inference"]["groups"]
        groups.append({**groups[0], "roi_set_id": "copy"})
    elif problem == "conflicting_figure_label":
        config["figures"]["items"][0]["output_basename"] = "ses-02_task-memory_desc-other"
    else:
        summary = tmp_path / config["tables"]["rdm_group_summary"]["sources"][0]["path"]
        _write_tsv(summary, [] if problem == "empty_rdm" else [{**_read_tsv(summary)[0], "n": "1"}])
    result = plan_or_execute_mvpa_publication_export(config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path})
    assert not result["valid"] and result["errors"]


def test_publication_keeps_unclaimed_absent_task_absent(tmp_path: Path) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    audits = tmp_path / config["inputs"]["audit_table"]["path"]
    _write_tsv(audits, [{**row, "task_id": ""} for row in _read_tsv(audits)])
    del config["entities"]["task_id"]
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    stats = result["table_families"]["SubjectLevelROIGroupInference"]["outputs"]["stats_tsv"]
    assert "task-" not in stats["filename"]
    assert all(not row["task_id"] for row in _read_tsv(Path(stats["path"])))


@pytest.mark.parametrize("problem", [
    "aliases", "enabled", "invalid_filter", "group_filter", "metric", "negative_count", "crossnobis",
    "feature_count", "observation_count", "cv_unit_count", "pooled_session", "rdm_count", "rdm_metric",
])
def test_publication_rejects_ambiguous_selection_or_evidence(tmp_path: Path, problem: str) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    audits = tmp_path / config["inputs"]["audit_table"]["path"]
    rows, audit = _read_tsv(subjects), _read_tsv(audits)
    phase = config["tables"]["phase_pooled_group_inference"]
    if problem == "aliases":
        for row in rows:
            row["session_id"] = "ses-01"
        rows.append({**rows[0], "session_id": "01"})
        audit.append({**audit[0], "session_id": "01"})
        for key in ("roi_group_inference", "phase_pooled_group_inference"):
            config["tables"][key]["filters"] = {"session_id": "ses-01"}
    elif problem == "enabled":
        phase["enabled"] = "false"
    elif problem == "invalid_filter":
        phase["filters"] = "session_id=ses-02"
    elif problem == "group_filter":
        phase["groups"][0]["filters"] = {"session_id": "ses-02"}
    elif problem == "metric":
        for row in audit:
            row["metric"] = "euclidean"
    elif problem == "negative_count":
        rows[0]["feature_count"] = "-1"
    elif problem in {"pooled_session", "rdm_count", "rdm_metric"}:
        path = tmp_path / config["tables"]["rdm_group_summary"]["sources"][0]["path"]
        summary = _read_tsv(path)
        if problem == "pooled_session":
            summary[0].update(session_id="", pooled_across="session_id", pooled_levels='["ses-01","ses-02"]')
        elif problem == "rdm_metric":
            summary[0]["metric"] = "euclidean"
        else:
            summary[0]["n"] = "2.0000000000000001"
        _write_tsv(path, summary)
    else:
        for subject, evidence in zip(rows, audit, strict=True):
            evidence[problem] = subject[problem]
        audit[-1][problem] = "999"
    _write_tsv(subjects, rows)
    _write_tsv(audits, audit)
    for execute in (False, True):
        result = plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert not result["valid"] and result["errors"] and not result["executed"]
        assert not (tmp_path / config["outputs"]["path"]).exists()


def test_publication_preserves_neutral_pooled_rdm_and_aliases(tmp_path: Path) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    audits = tmp_path / config["inputs"]["audit_table"]["path"]
    rows = [{**row, "session_id": "01", "run_id": "run-01"} for row in _read_tsv(subjects)]
    _write_tsv(subjects, rows)
    _write_tsv(audits, [{**row, "run_id": "01", "task_id": "task-memory"} for row in _read_tsv(audits)])
    del config["entities"]["session_id"]
    for key in ("roi_group_inference", "phase_pooled_group_inference"):
        config["tables"][key]["filters"] = {"session_id": "ses-01", "task_id": "task-memory", "run_id": "01"}
    summary = tmp_path / config["tables"]["rdm_group_summary"]["sources"][0]["path"]
    source = _read_tsv(summary)[0]
    source.update(session_id="", task_id="", pooled_across="session_id", pooled_levels='["01","ses-02"]')
    _write_tsv(summary, [source])
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    stats = result["table_families"]["RDMGroupSummary"]["outputs"]["stats_tsv"]
    assert "ses-" not in stats["filename"]
    row = _read_tsv(Path(stats["path"]))[0]
    assert row["count_source"] == "reported"
    assert json.loads(row["pooled_levels"]) == ["ses-01", "ses-02"]


@pytest.mark.parametrize("problem", ["subject_pool", "audit_pool", "both_pooled", "bad_count", "rdm_pool"])
def test_publication_rejects_invalid_pool_or_count_evidence(tmp_path: Path, problem: str) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    audits = tmp_path / config["inputs"]["audit_table"]["path"]
    rows, audit = _read_tsv(subjects), _read_tsv(audits)
    if problem == "bad_count":
        rows[0]["observation_count"] = "5"
    if problem in {"subject_pool", "both_pooled"}:
        for row in rows:
            row.update(pooled_across="run_id", pooled_levels='["01","02"]')
    if problem in {"audit_pool", "both_pooled"}:
        for row in audit:
            row.update(pooled_across="run_id", pooled_levels='["01","03"]')
    if problem == "rdm_pool":
        path = tmp_path / config["tables"]["rdm_group_summary"]["sources"][0]["path"]
        source = _read_tsv(path)[0]
        source.update(pooled_across="run_id", pooled_levels='["01","02"]', within_participant_aggregation="none")
        _write_tsv(path, [source])
    _write_tsv(subjects, rows)
    _write_tsv(audits, audit)
    for execute in (False, True):
        result = plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert not result["valid"] and result["errors"] and not result["executed"]
        assert not (tmp_path / config["outputs"]["path"]).exists()


@pytest.mark.parametrize("problem", [
    "direction", "model", "pattern_source_name", "roi_source_name", "missing_direction",
    "sparse_endpoints", "conflicting_alias", "stale_source", "different_models_by_roi",
])
def test_publication_reconciles_prepared_grouping_evidence(tmp_path: Path, problem: str) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    audits = tmp_path / config["inputs"]["audit_table"]["path"]
    rows, audit = _read_tsv(subjects), _read_tsv(audits)
    for row in audit:
        row.update(direction="dir-AP", model="beta", pattern_source_name="signals", roi_source_name="atlas")
    if problem == "sparse_endpoints":
        rows[-1].update(condition_id_a="pair", condition_id_b="item")
        audit[-2].update(condition_id_a="face", condition_id_b="place")
        config["tables"]["phase_pooled_group_inference"]["enabled"] = False
    elif problem == "conflicting_alias":
        config["direction"] = "PA"
    elif problem == "direction":
        for row in audit:
            row["direction"] = "PA"
    elif problem == "missing_direction":
        audit[0]["direction"] = ""
    elif problem == "different_models_by_roi":
        for row in audit:
            if row["roi_label"] == "RoiB":
                row["model"] = "second"
    elif problem == "stale_source":
        for row in rows:
            row["pattern_source_name"] = "other"
    else:
        audit[0][problem] = "other"
    _write_tsv(subjects, rows)
    _write_tsv(audits, audit)
    for execute in (False, True):
        result = plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert not result["valid"] and result["errors"] and not result["executed"]
        assert not (tmp_path / config["outputs"]["path"]).exists()


def test_publication_keeps_consistent_sources_for_each_roi(tmp_path: Path) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    audits = tmp_path / config["inputs"]["audit_table"]["path"]
    rows, audit = _read_tsv(subjects), _read_tsv(audits)
    for row in audit:
        row.update(direction="dir-AP", model="beta", pattern_source_name="signals", roi_source_name=row["roi_label"] + "Source")
    rows[0].update(condition_id_a="pair", condition_id_b="item")
    audit[1].update(condition_id_a="item", condition_id_b="pair")
    _write_tsv(subjects, rows)
    _write_tsv(audits, audit)
    config["session_id"] = "01"
    config["direction"] = "dir-AP"
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    outputs = result["table_families"]["SubjectLevelPhasePooledGroupInference"]["outputs"]
    row = _read_tsv(Path(outputs["stats_tsv"]["path"]))[0]
    assert (row["direction"], row["model"], row["pattern_source_name"]) == ("AP", "beta", "signals")
    assert json.loads(row["roi_sources"]) == {"RoiA": "RoiASource", "RoiB": "RoiBSource"}


def test_legacy_audit_does_not_erase_subject_source_evidence(tmp_path: Path) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    rows = _read_tsv(subjects)
    for row in rows:
        row["model"] = "modelA"
    _write_tsv(subjects, rows)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    outputs = result["table_families"]["SubjectLevelROIGroupInference"]["outputs"]
    row = _read_tsv(Path(outputs["stats_tsv"]["path"]))[0]
    assert row["model"] == "modelA"
    assert row["direction"] == ""
