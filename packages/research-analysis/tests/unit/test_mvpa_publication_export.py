from __future__ import annotations

import builtins
import csv
from decimal import FloatOperation, ROUND_DOWN, localcontext
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import random
import re
from types import MappingProxyType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

from research_platform.analysis._signflip import integer_weights, sign_flip
from research_platform.analysis.mvpa.publication_export import (
    _apply_fdr,
    _compact_table_rows,
    _formatted_mean_interval,
    _group_stats,
    _prepare_figures,
    _rdm_compact_rows,
    _render_publication_figure,
    _signflip_p_two,
    _write_json_atomic,
    _write_text_atomic,
    _write_tsv_atomic,
    plan_or_execute_mvpa_publication_export,
    validate_mvpa_publication_export_document,
)


def _brute_force_signflip_p_two(values: list[float | str]) -> Fraction:
    exact_values = [Fraction(str(value)) for value in values]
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


@pytest.mark.parametrize("alternative", ["greater", "less", "two_sided"])
def test_sign_flip_tails_include_ties_and_zeros(alternative: str) -> None:
    values = [-0.5, 0.0, 1.0, -1.0]
    weights, denominator = integer_weights(values)
    assert weights == [-1, 0, 2, -2] and denominator == 2
    observed = sum(values)

    def extreme(total: float) -> bool:
        if alternative == "two_sided":
            return abs(total) >= abs(observed)
        return total >= observed if alternative == "greater" else total <= observed

    assignments = itertools.product((-1, 1), repeat=len(values))
    expected = sum(extreme(sum(x * sign for x, sign in zip(values, signs))) for signs in assignments)
    exact = sign_flip(values, seed=9, alternative=alternative)
    assert exact.exceedances == expected
    assert exact.p_value == expected / 16

    rng = random.Random(9)
    sampled = sign_flip(values, seed=9, alternative=alternative, exact_max_n=0, iterations=100)
    masks = (rng.getrandbits(4) for _ in range(100))
    count = sum(extreme(sum(-x if mask >> i & 1 else x for i, x in enumerate(sorted(values)))) for mask in masks)
    assert sampled.p_value == (count + 1) / 101


@pytest.mark.parametrize("invalid", [{"exact_max_n": 29}, {"iterations": 0}, {"seed": 1.1}])
def test_sign_flip_rejects_invalid_limits(invalid: dict) -> None:
    with pytest.raises(ValueError):
        sign_flip([1.0], **{"seed": 7, **invalid})


def test_monte_carlo_signflip_has_stable_exact_comparison() -> None:
    values = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7] * 4 + [0.8]

    # Read one bit per participant directly, including the short final block.
    weights = [int(Fraction(str(x)) * 10) for x in sorted(values)]
    observed = abs(sum(weights))
    rng = random.Random(29)
    count = 0
    for _ in range(100_000):
        total = 0
        for i, weight in enumerate(weights):
            if i % 8 == 0:
                mask = rng.getrandbits(min(8, len(weights) - i))
            total += -weight if mask & (1 << (i % 8)) else weight
        count += abs(total) >= observed

    for data in (values, values[::-1]):
        row = _group_stats(data, {"signflip_seed": 29})
        assert row["p_signflip"] == (count + 1) / 100_001
        assert row["signflip_method"] == "monte_carlo_block8_plus_one_v1"
        assert row["signflip_draws"] == 100_000
        assert row["signflip_exceedances"] == count
        assert row["signflip_seed"] == 29


def test_bh_preserves_equal_positive_sign_flip_probabilities() -> None:
    rows = [{"phase_id": "encoding", "p_signflip": 0.7} for _ in range(3)]
    _apply_fdr(rows, ["phase_id"])
    assert [row["q_FDR"] for row in rows] == [0.7] * 3


def test_positive_probabilities_survive_compact_tables() -> None:
    exact = _group_stats([1.0] * 28, {})
    sampled = _group_stats([1.0] * 29, {})
    assert exact["p_signflip"] == 2 / 2**28
    assert sampled["p_signflip"] == 1 / 100_001
    assert sampled["signflip_exceedances"] == 0
    rows = [exact, sampled]
    for row in rows:
        row["phase_id"] = "encoding"
    _apply_fdr(rows, ["phase_id"])
    assert exact["q_FDR"] == 2 * exact["p_signflip"]
    assert sampled["q_FDR"] == sampled["p_signflip"]
    for row in _compact_table_rows(rows, labels={}, config={}):
        assert float(row["Permutation"]) > 0
        assert float(row["qFDR"]) > 0


def test_wilcoxon_failure_does_not_change_student_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    from scipy import stats

    monkeypatch.setattr(stats, "wilcoxon", MagicMock(side_effect=ValueError("unavailable")))
    row = _group_stats([0.1, 0.2, 0.3], {})
    assert row["ci_low"] == pytest.approx(0.2 - 4.3026527299 * 0.1 / math.sqrt(3))
    assert row["ci_high"] == pytest.approx(0.2 + 4.3026527299 * 0.1 / math.sqrt(3))
    assert row["p_wilcoxon"] == ""
    assert row["wilcoxon_method"] == "not_available"
    assert row["p_one_greater"] == pytest.approx(0.0370899501)


@pytest.mark.parametrize("scale", [1e-175, 1e158])
def test_student_inference_when_variance_is_unrepresentable(scale: float) -> None:
    row = _group_stats([scale, 2 * scale, 3 * scale], {})
    assert row["SD"] / scale == pytest.approx(1)
    assert row["variance"] == "" and row["variance_status"] == "out_of_range"
    assert row["ci_high"] / scale == pytest.approx(2 + 4.3026527299 / math.sqrt(3))
    assert row["p_two"] == pytest.approx(0.0741799002)


@pytest.mark.parametrize(("values", "label"), [
    ([-1e150, 1e150, 1e-298], "Student t"),
    ([-0.01, -0.01, 0., 5e-324, 1., 2.], "median"),
    ([0., 0.] + [5e-324] * 5 + [1.], "interquartile range"),
    ([0., 5e-324, 1.], "first quartile"),
    ([0., 1e-323, 1.], "bootstrap"),
])
def test_nonzero_statistics_cannot_silently_round_to_zero(values: list[float], label: str) -> None:
    config = {"bootstrap": {"enabled": True, "draws": 31, "seed": 4}}
    with pytest.raises(ValueError, match=label):
        _group_stats([Fraction.from_float(value) for value in values], config)


def test_participant_bootstrap_is_seeded_and_order_invariant() -> None:
    config = {"bootstrap": {"enabled": True, "draws": 31, "seed": 9}}
    values = [-2.0, 1.0, 3.0, 10.0]
    rng = random.Random(9)
    means = sorted(sum(rng.choice(values) for _ in values) / 4 for _ in range(31))
    for data in (values, values[::-1]):
        row = _group_stats(data, config)
        assert row["bootstrap_ci_low"] == pytest.approx(0.25 * means[0] + 0.75 * means[1])
        assert row["bootstrap_ci_high"] == pytest.approx(0.75 * means[-2] + 0.25 * means[-1])
        assert row["bootstrap_seed"] == 9
    constant = _group_stats([0.0, 0.0], config)
    assert constant["ci_method"] == constant["bootstrap_method"] == "not_available"
    assert constant["ci_low"] == constant["bootstrap_ci_low"] == ""
    assert constant["p_signflip"] == 1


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


@pytest.mark.parametrize("scope", [
    "roi", "phase", "group", "figure", "rdm", "source", "tables", "figures", "inputs", "outputs",
    "subject_level_table", "audit_table",
])
def test_rejects_ignored_entity_assertions(tmp_path: Path, scope: str) -> None:
    config = _config()["mvpa_publication_export"]
    tables = config["tables"]
    phase = tables["phase_pooled_group_inference"]
    rdm = tables["rdm_group_summary"]
    target = {
        **config, **config["inputs"],
        "roi": tables["roi_group_inference"], "phase": phase, "group": phase["groups"][0],
        "figure": config["figures"]["items"][0], "rdm": rdm, "source": rdm["sources"][0],
    }[scope]
    target.update({"session": "ses-02"} if scope in {"roi", "group", "tables"} else {"entities": {"ses": "02"}})
    _write_sources(tmp_path)
    _assert_rejected_before_output(tmp_path, config, "top-level")


def test_rejects_misplaced_pooling_claims() -> None:
    config = _config()["mvpa_publication_export"]
    tables = config["tables"]
    phase = tables["phase_pooled_group_inference"]
    group = phase["groups"][0]
    rdm = tables["rdm_group_summary"]
    phase["within_participant_aggregation"] = group["within_participant_aggregation"] = "mean_across_rois"
    assert not validate_mvpa_publication_export_document(config)
    for target, key, value in (
        (config, "within_participant_aggregation", "none"), (tables, "aggregation_across", "runs"),
        (rdm, "within_participant_aggregation", "none"), (rdm, "pooled_levels", ["01"]),
        (rdm, "aggregation_across", "cv_unit"), (phase, "aggregation_across", "runs"),
        (group, "aggregation_across", "runs"), (tables["roi_group_inference"], "pooled_across", "session_id"),
        (rdm["sources"][0], "pooled_row_count", 3), (rdm["sources"][0], "pooled_roi_count", 2),
    ):
        target[key] = value
        assert key in str(validate_mvpa_publication_export_document(config))
        del target[key]


def _assert_rejected_before_output(tmp_path: Path, config: dict, message: str) -> None:
    for execute in (False, True):
        result = plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert not result["valid"] and not result["executed"]
        assert message in str(result["errors"])
        assert not (tmp_path / config["outputs"]["path"]).exists()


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
    assert {row["cv_unit"] for row in roi_stats + phase_stats + phase_values} == {"run"}
    assert math.isclose(float(roi_a["mean_crossnobis"]), 0.2)
    assert math.isclose(float(roi_a["SD"]), 0.1)
    assert roi_a["p_signflip"] == "0.25"
    assert roi_a["signflip_draws"] == "8" and roi_a["signflip_exceedances"] == "2"
    assert roi_a["ci_level"] == "0.95" and roi_a["ci_method"] == "student_t_two_sided"
    assert json.loads(roi_a["fdr_by"]) == ["analysis_variant", "phase_id"]
    assert json.loads(roi_a["fdr_family"]) == ["main", "encoding"]
    assert roi_a["fdr_family_size"] == "2"
    assert json.loads(encoding_main["fdr_by"]) == ["analysis_variant", "roi_family"]
    assert encoding_main["fdr_family_size"] == "2"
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
    assert stats[0]["count_source"] == stats[0]["ci_source"] == "reported"
    assert stats[0]["ci_method"] == stats[0]["ci_level"] == "unknown"
    compact = _read_tsv(Path(result["table_families"]["RDMGroupSummary"]["outputs"]["table_tsv"]["path"]))
    assert "95% CI" not in compact[0]
    assert compact[0]["Reported CI"] == "[0.010, 0.490]"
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


def test_local_file_uri_is_rejected_before_publication_destination_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from research_platform.analysis.mvpa import publication_export

    monkeypatch.setattr(publication_export, "_load_matplotlib_pyplot", object)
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

    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": artifact_root}, execute=True,
    )
    assert not result["valid"] and not result["executed"]
    assert "local absolute path marker" in str(result["errors"])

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


@pytest.mark.parametrize("default_order", [True, False])
def test_manuscript_primary_main_filters_and_counts_in_plan_mode(tmp_path: Path, default_order: bool) -> None:
    artifact_root = tmp_path / "artifacts"
    _write_toy_publication_style_sources(artifact_root)
    config = _toy_publication_style_config()
    if default_order:
        manuscript = config["mvpa_publication_export"]["figures"]["manuscript_primary_main"]
        for key in ("phase_order", "roi_order", "encoding_roi_order", "recognition_roi_order"):
            del manuscript[key]

    result = plan_or_execute_mvpa_publication_export(
        config,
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
    figures = result["manuscript_primary_main"]["figures"]
    assert len(figures) == 4
    assert figures[2]["row_counts"] == {"plot_data": 18, "summary": 6}
    assert figures[3]["row_counts"] == {"plot_data": 6, "summary": 2}
    assert not output_root.exists()


@pytest.mark.parametrize(("setting", "value"), [
    ("encoding_roi_order", ["EncodingRoi1", "Unknown"]),
    ("encoding_roi_order", ["EncodingRoi1", "RecognitionRoi1"]),
    ("encoding_roi_order", ["EncodingRoi3", "EncodingRoi1"]),
    ("encoding_roi_order", ["EncodingRoi1", "EncodingRoi1"]),
    ("encoding_roi_order", ["EncodingRoi1", " "]),
    ("recognition_roi_order", ["RecognitionRoi1", None]),
    ("recognition_roi_order", ["RecognitionRoi1", []]),
    ("recognition_roi_order", []),
    ("recognition_roi_order", None),
    ("recognition_roi_order", "RecognitionRoi1"),
    ("roi_order", {}),
    ("phase_order", []),
    ("display_labels", {"encoding": "Study"}),
    ("figure_defaults.display_labels", {"encoding": "Study"}),
    ("figures.display_labels", {"encoding": "Study"}),
    ("figures.roi_forest.display_labels", {"EncodingRoi1": "First"}),
])
def test_manuscript_invalid_selection_stops_before_writes(
    tmp_path: Path, setting: str, value: object, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from research_platform.analysis.mvpa import publication_export

    config = _toy_publication_style_config()["mvpa_publication_export"]
    _write_toy_publication_style_sources(tmp_path)
    target = config["figures"]["manuscript_primary_main"]
    *parents, key = setting.split(".")
    for name in parents:
        target = target[name]
    target[key] = value
    loader = MagicMock(side_effect=AssertionError("invalid selection reached renderer"))
    monkeypatch.setattr(publication_export, "_load_matplotlib_pyplot", loader)
    for execute in (False, True):
        result = plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert not result["valid"] and not result["executed"]
        assert any(key in error for error in result["errors"]), result["errors"]
        assert not (tmp_path / config["outputs"]["path"]).exists()


def test_manuscript_subset_preserves_global_order_labels_and_fdr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from research_platform.analysis.mvpa import publication_export

    config = _toy_publication_style_config()["mvpa_publication_export"]
    _write_toy_publication_style_sources(tmp_path)
    manuscript = config["figures"]["manuscript_primary_main"]
    manuscript["roi_order"].reverse()
    manuscript["recognition_roi_order"].reverse()
    subset = ["EncodingRoi6", "EncodingRoi3"]
    manuscript["encoding_roi_order"] = subset
    config["labels"]["roi_display_labels"][subset[0]] = "Sixth"
    config["labels"]["phase_display_labels"]["encoding"] = "Study"
    # Four omitted tests have p=1, so the two visible p=.25 tests have q=.75.
    path = tmp_path / config["inputs"]["subject_level_table"]["path"]
    rows = _read_tsv(path)
    for row in rows:
        if row["phase_id"] == "encoding" and row["roi_label"] not in subset and row["participant_id"] == "sub-001":
            row["crossnobis"] = "-1"
    _write_tsv(path, rows)
    renderer = MagicMock(side_effect=_fake_publication_render)
    monkeypatch.setattr(publication_export, "_load_matplotlib_pyplot", MagicMock())
    monkeypatch.setattr(publication_export, "_render_manuscript_figure", renderer)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    phase, forest, encoding, recognition = [call.args[1] for call in renderer.call_args_list]
    assert phase["summary_rows"][0]["phase_display_label"] == "Study"
    assert [row["roi_label"] for row in recognition["summary_rows"]] == manuscript["recognition_roi_order"]
    assert [row["roi_label"] for row in forest["summary_rows"]] == manuscript["roi_order"]
    shown = encoding["summary_rows"]
    assert [row["roi_label"] for row in shown] == subset
    assert [row["y_position"] for row in shown] == [2, 5]
    assert encoding["plot_rows"][0]["roi_display_label"] == shown[0]["roi_display_label"] == "Sixth"
    assert {(row["fdr_family_size"], row["p_signflip"], row["q_FDR"]) for row in shown} == {(6, .25, .75)}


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


def test_publication_figure_labels_leave_other_figures_and_fdr_intact(tmp_path: Path) -> None:
    cell = dict(analysis_variant="main", family_id="primary", phase_id="encoding", contrast_id="pair")
    stats = [{**cell, "roi_label": roi, "p_signflip": p} for roi, p in (("A", .125), ("B", .75))]
    _apply_fdr(stats, ["phase_id"])
    subjects = [{**cell, "roi_label": "A", "participant_id": f"sub-{i}"} for i in range(4)]
    results = {"stats_rows": list(map(MappingProxyType, stats)), "subject_rows": list(map(MappingProxyType, subjects))}
    items = [
        {"figure_id": name, "kind": kind, "output_basename": name,
         "filters": {"roi_label": "A"}, "display_labels": {"A": name}}
        for name, kind in (("Forest", "roi_group_forest"), ("First", "roi_group_violin_dot"),
                           ("Second", "roi_group_violin_dot"))
    ]
    figures = _prepare_figures(
        roi_result=results, phase_result={}, config={"items": items}, labels={},
        output_root=tmp_path, output_relroot="figures", prefix="example",
    )
    for figure in figures:
        assert not figure["errors"]
        assert {row["cell_label"] for row in figure["plot_rows"]} == {figure["figure_id"]}
        assert figure["summary_rows"] == [{**stats[0], "cell_label": figure["figure_id"]}]
    forest, first, second = figures
    forest["plot_rows"][0]["q_FDR"] = 1
    first["plot_rows"][0]["cell_label"] = "Changed"
    assert forest["summary_rows"][0]["q_FDR"] == stats[0]["q_FDR"] == .25
    assert second["summary_rows"][0]["fdr_family_size"] == 2
    assert second["plot_rows"][0]["cell_label"] == "Second"
    assert all("cell_label" not in row for row in stats + subjects)


def test_publication_violin_keeps_variants_separate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from research_platform.analysis.mvpa import publication_export

    _write_sources(tmp_path)
    renderer = MagicMock(side_effect=_fake_publication_render)
    monkeypatch.setattr(publication_export, "_load_matplotlib_pyplot", MagicMock())
    monkeypatch.setattr(publication_export, "_render_publication_figure", renderer)
    result = plan_or_execute_mvpa_publication_export(
        _config(), workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    plots = [call.args[1] for call in renderer.call_args_list]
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


@pytest.mark.parametrize(("settings", "changes", "message"), [
    ({"within_participant_aggregation": "mean_across_rois"}, {}, "within_participant_aggregation"),
    ({"within_participant_aggregation": "mean"}, {"within_participant_aggregation": "median"}, "aggregation"),
    ({"within_participant_aggregation": ""}, {}, "aggregation"),
    ({"within_participant_aggregation": False}, {}, "aggregation"),
    ({"within_participant_aggregation": "none "}, {}, "aggregation"),
    ({}, {"within_participant_aggregation": " mean"}, "aggregation"),
    ({}, {"within_participant_aggregation": " "}, "aggregation"),
    ({"aggregation_across": "cv_unit"}, {}, "aggregation_across"),
    ({"pooled_across": "roi_label"}, {}, "pooled_across"),
    ({}, {"aggregation_across": "cv_unit"}, "aggregation_across"),
    ({}, {"aggregation_across": "participant "}, "aggregation_across"),
    ({}, {"pooled_levels": '["4"," 5"]'}, "pooled_levels"),
    *[({}, {"pooled_across": axis}, "pooled_across")
      for axis in ("engine_name", "participant_id", "feature_count", "cv_unit ", "crossnobis", "session", "ses",
                   "task", "dir", "run", "subject", "participant", "mean", "sem", "ci_high", "group_mean_crossnobis")],
])
def test_rejects_reported_pool_conflicts(tmp_path: Path, settings: dict, changes: dict, message: str) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    source = config["tables"]["rdm_group_summary"]["sources"][0]
    source.update(settings)
    path = tmp_path / source["path"]
    row = dict(_read_tsv(path)[0], pooled_across="run_id", pooled_levels='["4","5"]')
    _write_tsv(path, [{**row, **changes}])
    _assert_rejected_before_output(tmp_path, config, message)


@pytest.mark.parametrize(("method", "rows", "rois", "valid"), [
    ("none", 3, "", False), ("none", "", 3, False), ("none", 1, 1, True),
    ("", 2, 3, False), ("", 0, "", False), ("", "", "nan", False), ("mean", "1.5", "", False),
    ("mean_across_rois", 3, 3, True), ("", 2, "", True),
])
def test_reported_pool_counts_without_axis(tmp_path: Path, method: str, rows, rois, valid: bool) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    path = tmp_path / config["tables"]["rdm_group_summary"]["sources"][0]["path"]
    _write_tsv(path, [dict(_read_tsv(path)[0], within_participant_aggregation=method,
                           pooled_row_count=rows, pooled_roi_count=rois)])
    if not valid:
        _assert_rejected_before_output(tmp_path, config, "pooled_")
        return
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    stats = result["table_families"]["RDMGroupSummary"]["outputs"]["stats_tsv"]
    row = _read_tsv(Path(stats["path"]))[0]
    assert row["pooled_across"] == row["pooled_levels"] == ""
    assert row["within_participant_aggregation"] == (method or "unknown")


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize(("size", "separate"), [("3", False), ("2.0", False), ("3", True)])
def test_reported_matrix_pool_counts(tmp_path: Path, split: bool, size: str, separate: bool) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    sources = config["tables"]["rdm_group_summary"]["sources"]
    source = sources[0]
    source.pop("rdm_id")
    path = tmp_path / source["path"]
    first = dict(_read_tsv(path)[0], within_participant_aggregation="mean_across_rois")
    second = dict(first, condition_b="other", n="4", pooled_roi_count="02")
    third = dict(first, condition_a="other")
    third["pooled_row_count" if split else "pooled_roi_count"] = size
    if separate:
        third["rdm_id"] = "other_matrix"
    if split:
        sources.append(dict(source, path="remaining.tsv"))
        _write_tsv(path, [third])
        _write_tsv(tmp_path / "remaining.tsv", [second, first])
    else:
        _write_tsv(path, [first, second, third])
    if size == "3" and not separate:
        _assert_rejected_before_output(tmp_path, config, "pool")
        return
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    stats = result["table_families"]["RDMGroupSummary"]["outputs"]["stats_tsv"]
    rows = _read_tsv(Path(stats["path"]))
    assert sorted(row["N"] for row in rows) == ["3", "3", "4"]
    assert not {"pooled_roi_count", "pooled_row_count"}.intersection(rows[0])


@pytest.mark.parametrize("changes", [
    {"session_id": "02"}, {"within_participant_aggregation": "median"}, {"aggregation_across": "unknown"},
    {"pooled_levels": '["A","C"]', "roi_sources": '{"A":"one","C":"three"}'},
    {"roi_sources": '{"A":"one","B":"two"}', "roi_source_name": "other"},
    *[{"roi_sources": mapping} for mapping in (
        '{"A":"one","B":"other"}', '{"A":"one"}', '{"A":"one","B":"two","C":"three"}',
        '{"A":"one","A":"one","B":"two"}', 'invalid',
    )],
    {},
])
def test_reported_matrix_context(tmp_path: Path, changes: dict) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    del config["entities"]["session_id"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    _write_tsv(subjects, [dict(row, session_id="ses-01") for row in _read_tsv(subjects)])
    path = tmp_path / config["tables"]["rdm_group_summary"]["sources"][0]["path"]
    first = dict(_read_tsv(path)[0], session_id="01", within_participant_aggregation="mean_across_rois",
                 pooled_across="roi_label", pooled_levels='["A","B"]', roi_sources='{"A":"","B":"two"}',
                 aggregation_across="participant")
    other = dict(first, condition_b="other", source_contrast_id="other", n="4", aggregation_across="subject_id",
                 pooled_levels='["B","A"]',
                 roi_sources='{"B":"two","A":""}')
    for row in (first, other):
        stats = _group_stats(list(range(int(row["n"]))), {})
        row.update(group_mean_crossnobis=stats["mean_crossnobis"], sd=stats["SD"], sem=stats["SEM"])
        row.update({key: stats[key] for key in ("ci_level", "ci_method", "ci_low", "ci_high")})
    _write_tsv(path, [{**other, **changes}, first])
    if changes:
        _assert_rejected_before_output(tmp_path, config, next(iter(changes)))
    else:
        result = plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
        )
        assert result["valid"], result["errors"]
        stats = result["table_families"]["RDMGroupSummary"]["outputs"]["stats_tsv"]
        rows = _read_tsv(Path(stats["path"]))
        assert {row["N"] for row in rows} == {"3", "4"}
        assert len({row["roi_sources"] for row in rows}) == 1
        assert {row["ci_low"] for row in rows} == {str(row["ci_low"]) for row in (first, other)}


@pytest.mark.parametrize(("axis", "method"), [("run_id", "mean"), ("roi_label", "mean_across_rois"), ("", "median")])
def test_reported_pool_source_fallback(tmp_path: Path, axis: str, method: str) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    source = config["tables"]["rdm_group_summary"]["sources"][0]
    source.update(within_participant_aggregation=method, aggregation_across="participant")
    path = tmp_path / source["path"]
    _write_tsv(path, [dict(_read_tsv(path)[0], pooled_across=axis, pooled_levels='["4","5"]' if axis else "",
                           within_participant_aggregation="")])
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    stats = result["table_families"]["RDMGroupSummary"]["outputs"]["stats_tsv"]
    row = _read_tsv(Path(stats["path"]))[0]
    assert row["within_participant_aggregation"] == method
    assert row["aggregation_across"] == "participant"


@pytest.mark.parametrize("problem", [
    "subject_pool", "audit_pool", "both_pooled", "bad_count", "rdm_pool", "rdm_cv_pool", "rdm_cv_labels",
])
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
    if problem.startswith("rdm_"):
        path = tmp_path / config["tables"]["rdm_group_summary"]["sources"][0]["path"]
        source = _read_tsv(path)[0]
        if problem == "rdm_cv_pool":
            source.update(pooled_across="cv_unit", pooled_levels='["run","session"]', cv_unit="")
        elif problem == "rdm_cv_labels":
            source.update(context='{"cv_unit":"run","cv_labels":["1","run-1"]}')
        else:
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


@pytest.mark.parametrize("problem", ["audit", "mixed", "unknown", "group_key", "matrix", "matrix_context"])
def test_publication_rejects_lost_group_or_cv_unit_before_writes(tmp_path: Path, problem: str) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    audits = tmp_path / config["inputs"]["audit_table"]["path"]
    rows, audit = _read_tsv(subjects), _read_tsv(audits)
    for row in audit:
        row.update(engine_name="native_reference", cv_unit="run")
    if problem == "audit":
        rows[0]["cv_unit"] = "session"
    elif problem in ("mixed", "unknown"):
        audit[0]["cv_unit"] = "session" if problem == "mixed" else ""
    elif problem == "group_key":
        for row in rows:
            row.update(acquisition="short", group_key='{"acquisition":"short"}')
    else:
        summary = tmp_path / config["tables"]["rdm_group_summary"]["sources"][0]["path"]
        reported = _read_tsv(summary)[0]
        other = dict(reported, condition_a="other", cv_unit="session")
        if problem == "matrix_context":
            other.update(cv_unit="run", context='{"cv_unit":"session"}')
        _write_tsv(summary, [dict(reported, cv_unit="run"), other])
    _write_tsv(subjects, rows)
    _write_tsv(audits, audit)
    for execute in (False, True):
        result = plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert not result["valid"] and not result["executed"]
        assert ("group_key" if problem == "group_key" else "cv_unit") in str(result["errors"])
        assert not (subjects.parent / "publication").exists()


@pytest.mark.parametrize("typed_subject", [False, True])
def test_publication_rechecks_cv_labels_with_paired_cv_unit(tmp_path: Path, typed_subject: bool) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    audits = tmp_path / config["inputs"]["audit_table"]["path"]
    rows, audit = _read_tsv(subjects), _read_tsv(audits)
    for subject, source in zip(rows, audit, strict=True):
        source["engine_name"] = "native_reference"
        typed, untyped = (subject, source) if typed_subject else (source, subject)
        typed["cv_unit"] = "run"
        untyped["context"] = '{"cv_labels":["1","run-1","2"]}'
    _write_tsv(subjects, rows)
    _write_tsv(audits, audit)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and "cv_labels" in str(result["errors"])


@pytest.mark.parametrize("subject_context,audit_context,valid", [
    ({"crossnobis": 0.1}, {"crossnobis": 0.1}, True),
    ({"crossnobis": "0.1"}, {"crossnobis": 0.1}, True),
    ({"crossnobis": -0.1}, {"crossnobis": -0.1}, False),
    ({}, {"crossnobis": -0.1}, False),
    ({}, {"run_pair_details": [
        dict(run_id_i=i, run_id_j=j, dot_product=-4.1)
        for i, j in (("1", "2"), ("2", "3"), ("3", "1"))
    ]}, False),
    ({}, {"cv_labels": ["1", "2"]}, False),
    ({"cv_labels": ["1", "2", "3"]}, {"cv_labels": ["1", "2", "4"]}, False),
    ({"cv_labels": ["1", "2", "3"]}, {"excluded_cv_labels": ["run-2"]}, False),
    ({"valid_runs": ["1", "2", "3"]}, {"cv_labels": ["1", "2", "4"]}, False),
    ({"pattern_ids": list("abcdef")}, {"excluded_pattern_ids": ["d"]}, False),
    ({"pattern_ids": list("abcdef")}, {"pattern_ids": list("abcdeg")}, False),
    ({}, {"n_voxels_used": 42}, False),
    ({}, {"original_feature_count": 40}, False),
    ({"original_feature_count": 44}, {"dropped_feature_count": 2}, False),
    ({"cv_labels": ["1", "2", "3"], "excluded_cv_labels": ["4"]}, {"excluded_cv_labels": ["run-2"]}, False),
    ({"cv_labels": ["1", "2", "3"], "excluded_cv_labels": ["4"]}, {"excluded_cv_labels": ["5"]}, True),
    ({"cv_labels": ["1", "2", "3"], "pattern_ids": list("abcdef"), "note": "first"},
     {"cv_labels": ["3", "run-2", "1"], "excluded_cv_labels": ["4"],
      "pattern_ids": list("fedcba"), "n_voxels_used": 41, "note": "second"}, True),
])
def test_publication_checks_joint_support(tmp_path: Path, subject_context, audit_context, valid: bool) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    audits = tmp_path / config["inputs"]["audit_table"]["path"]
    rows, audit = _read_tsv(subjects), _read_tsv(audits)
    rows[0].update(cv_unit="run", context=json.dumps(subject_context))
    audit[0].update(context=json.dumps(audit_context))
    _write_tsv(subjects, rows)
    _write_tsv(audits, audit)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"] is valid and result["executed"] is valid, result["errors"]
    assert (subjects.parent / "publication").exists() is valid


def test_publication_rejects_session_against_legacy_manual_run(tmp_path: Path) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    _write_tsv(subjects, [dict(row, cv_unit="session") for row in _read_tsv(subjects)])
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and "cv_unit" in str(result["errors"])


def test_legacy_audit_does_not_erase_subject_source_evidence(tmp_path: Path) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    subjects = tmp_path / config["inputs"]["subject_level_table"]["path"]
    rows = _read_tsv(subjects)
    for row in rows:
        row.update(model="modelA", cv_unit="session")
    _write_tsv(subjects, rows)
    audits = tmp_path / config["inputs"]["audit_table"]["path"]
    _write_tsv(audits, [dict(row, engine_name="native_reference", cv_unit="") for row in _read_tsv(audits)])
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    outputs = result["table_families"]["SubjectLevelROIGroupInference"]["outputs"]
    row = _read_tsv(Path(outputs["stats_tsv"]["path"]))[0]
    assert row["model"] == "modelA"
    assert row["cv_unit"] == "session"
    assert row["direction"] == ""


@pytest.mark.parametrize("setting", [
    {"ci_level": 0.9}, {"ci_method": "normal"}, {"signflip_seed": 3.5},
    {"confidence_level": 0.9}, {"bootstrap": {"enabled": True, "ci_method": "bca"}},
    {"signflip_draws": 0}, {"fdr_by": ["p_two"]},
    {"bootstrap": {"enabled": "false"}}, {"bootstrap": {"enabled": True, "draws": 0}},
    {"bootstrap": {"enabled": True, "draws": 1}}, {"bootstrap": {"enabled": True, "draws": 5.3}},
    {"bootstrap": {"enabled": True, "seed": 1.1}}, {"bootstrap": {"enabled": True, "method": "bca"}},
])
def test_invalid_statistics_refused_before_writes(tmp_path: Path, setting: dict) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    config["statistics"] = setting
    _write_sources(tmp_path)
    for execute in (False, True):
        result = plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert not result["valid"] and any("statistics" in error for error in result["errors"])
        assert not (tmp_path / config["outputs"]["path"]).exists()


@pytest.mark.parametrize("columns", [[], "phase_id", ["phase_id", "phase_id"], ["missing"], ["p_signflip"], ["N"]])
def test_invalid_fdr_family_refused_before_writes(tmp_path: Path, columns: object) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    config["tables"]["roi_group_inference"]["fdr_by"] = columns
    _write_sources(tmp_path)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert not result["valid"] and any("fdr_by" in error for error in result["errors"])
    assert not (tmp_path / config["outputs"]["path"]).exists()


@pytest.mark.parametrize("fields", [
    {"ci_low": ""}, {"ci_high": "inf"}, {"ci_low": "0.55"}, {"ci_level": "90"},
    {"ci_level": "0.9", "ci_method": "t_95_two_sided"}, {"ci_method": "not_available"},
    {"sd": "NaN"}, {"sem": "-1"},
    {"ci_method": "student_t_two_sided", "sd": "0"},
    {"ci_method": "student_t_two_sided", "ci_low": "0.4"},
])
def test_reported_rdm_rejects_unusable_uncertainty(tmp_path: Path, fields: dict) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    path = tmp_path / config["tables"]["rdm_group_summary"]["sources"][0]["path"]
    _write_tsv(path, [{**_read_tsv(path)[0], **fields}])
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert not result["valid"] and result["errors"]
    assert not (tmp_path / config["outputs"]["path"]).exists()


def test_violin_error_bars_use_published_intervals() -> None:
    plot = MagicMock()
    axis = MagicMock()
    plot.subplots.return_value = MagicMock(), axis
    figure = {
        "kind": "roi_group_violin_dot", "config": {"violin": False},
        "outputs": {f"figure_{fmt}": {"path": ""} for fmt in ("png", "pdf", "svg")},
        "plot_rows": [{"cell_label": key, "crossnobis": value} for key, value in
                      [("a", 1), ("a", 3), ("b", 2), ("b", 2)]],
        "summary_rows": [
            {"cell_label": "a", "mean_crossnobis": 2, "ci_low": -10.7, "ci_high": 14.7},
            {"cell_label": "b", "mean_crossnobis": 2, "ci_low": "", "ci_high": ""},
        ],
    }
    _render_publication_figure(plot, figure)
    variable, constant = axis.errorbar.call_args_list
    assert variable.kwargs["yerr"] == [[12.7], [12.7]]
    assert constant.kwargs["yerr"] is None


@pytest.mark.parametrize("level", [0.9, 0.95])
def test_reported_rdm_reconciles_declared_interval(tmp_path: Path, level: float) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    source = config["tables"]["rdm_group_summary"]["sources"][0]
    source.update(ci_level=level, ci_method="student_t_two_sided")
    path = tmp_path / source["path"]
    _write_tsv(path, [{**_read_tsv(path)[0], "ci_level": "0.90", "ci_low": "0.08", "ci_high": "0.42"}])
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    if level == 0.95:
        assert not result["valid"] and any("ci_level" in error for error in result["errors"])
        assert not (tmp_path / config["outputs"]["path"]).exists()
    else:
        assert result["valid"], result["errors"]
        outputs = result["table_families"]["RDMGroupSummary"]["outputs"]
        row = _read_tsv(Path(outputs["table_tsv"]["path"]))[0]
        assert "95% CI" not in row
        assert row["CI level"] == "0.9" and row["CI method"] == "student_t_two_sided"


def test_invalid_t_bounds_block_publication_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scipy import stats

    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    monkeypatch.setattr(stats.t, "isf", lambda *args: math.inf)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert not result["valid"] and any("Student t" in error for error in result["errors"])
    assert not (tmp_path / config["outputs"]["path"]).exists()


def test_explicit_roi_family_requires_declared_membership(tmp_path: Path) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    phase = config["tables"]["phase_pooled_group_inference"]
    del phase["groups"][0]["roi_family"]
    _write_sources(tmp_path)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert not result["valid"] and any("roi_family" in error for error in result["errors"])
    assert not (tmp_path / config["outputs"]["path"]).exists()


@pytest.mark.parametrize("low,high", [(1e-25, 2e-25), (1.01, 1.01000000001), (-1e-10, 2e-10)])
def test_compact_interval_preserves_distinct_bounds(low: float, high: float) -> None:
    _, interval = _formatted_mean_interval({"mean_crossnobis": (low + high) / 2, "ci_low": low, "ci_high": high})
    bounds = interval.strip("[]").split(", ")
    assert float(bounds[0]) < float(bounds[1])


@pytest.mark.parametrize("values", [
    ["1e-999", "1e-999"], ["0", "5e-324", "1e-323"], ["-1e308", "1e308"] * 10,
])
def test_unrepresentable_statistics_refused_before_writes(tmp_path: Path, values: list[str]) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    config["tables"]["phase_pooled_group_inference"]["enabled"] = False
    _write_sources(tmp_path)
    for table in ("subject_level_table", "audit_table"):
        path = tmp_path / config["inputs"][table]["path"]
        template = _read_tsv(path)[0]
        rows = []
        for index, value in enumerate(values):
            row = {**template, "participant_id": f"sub-{index}"}
            if table == "audit_table":
                row["subject_id"] = row["participant_id"]
            else:
                row["crossnobis"] = value
            rows.append(row)
        _write_tsv(path, rows)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert not result["valid"] and result["errors"]
    assert not (tmp_path / config["outputs"]["path"]).exists()


@pytest.mark.parametrize("changes", [
    {}, {"sd": "", "sem": "0.057735"}, {"sd": "0.100", "sem": ""},
    {"ci_low": "0.08", "ci_high": "0.42", "sd": "0.1100"},
    {"ci_low": "0.11", "ci_high": "0.42", "sd": "", "sem": ""},
    {"group_mean_crossnobis": "2.50e-80", "ci_low": "1e-81", "ci_high": "4.9e-80",
     "sem": "5.7735e-81", "sd": "1e-80"},
])
def test_reported_student_interval_must_match_precision(tmp_path: Path, changes: dict) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    source = config["tables"]["rdm_group_summary"]["sources"][0]
    path = tmp_path / source["path"]
    row = {**_read_tsv(path)[0], "ci_method": "student_t_two_sided", "ci_level": "0.90", **changes}
    _write_tsv(path, [row])
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert not result["valid"] and any("Student" in error for error in result["errors"])
    assert not (tmp_path / config["outputs"]["path"]).exists()


@pytest.mark.parametrize("location", ["group", "figure"])
@pytest.mark.parametrize("setting", [{"ci_level": 0.90}, {"ci_method": "normal"}, {"statistics": {}}, {"fdr_by": ["N"]}])
def test_publication_rejects_ignored_inference_settings(location: str, setting: dict) -> None:
    config = _config()["mvpa_publication_export"]
    target = config["figures"]["items"][0] if location == "figure" else config["tables"]["phase_pooled_group_inference"]["groups"][0]
    target.update(setting)
    assert validate_mvpa_publication_export_document(config)


def test_compact_means_stay_inside_narrow_intervals() -> None:
    row = _group_stats([1.234400, 1.234401, 1.234402], {})
    compact = _compact_table_rows(
        [row], labels={}, config={"columns": ["Mean Distance", "95% CI", "Crossnobis M [95% CI]"]},
    )[0]
    assert compact["Crossnobis M [95% CI]"] == f"{compact['Mean Distance']} {compact['95% CI']}"
    reported = _rdm_compact_rows([{**row, "count_source": "reported"}])[0]
    for formatted in (compact, reported):
        assert row["ci_low"] < float(formatted["Mean Distance"]) < row["ci_high"]


@pytest.mark.parametrize("basename", ["nested/plot", r"nested\plot", "../plot", " ", "file:plot"])
def test_publication_requires_safe_stems(basename: str) -> None:
    config = _config()["mvpa_publication_export"]
    config["figures"]["items"][0]["output_basename"] = basename
    assert validate_mvpa_publication_export_document(config)


@pytest.mark.parametrize("problem", ["collision", "portable_collision", "blank_label", "duplicate_id"])
def test_publication_rejects_ambiguous_figures(tmp_path: Path, problem: str) -> None:
    config = _config()["mvpa_publication_export"]
    _write_sources(tmp_path)
    first = config["figures"]["items"][1]
    del first["output_basename"]
    second = {**first, "figure_id": "alternate", "filters": {"roi_label": "RoiB"}}
    if problem == "portable_collision":
        first["output_basename"], second["output_basename"] = "café", "CAFE\u0301"
    if problem == "duplicate_id":
        second.update(output_basename="other", figure_id=first["figure_id"])
    if problem == "blank_label":
        second.update(output_basename="other", display_labels={"RoiB": " "})
    config["figures"]["items"] = [first, second]
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert not result["valid"] and result["errors"]


def test_missing_matplotlib_stops_before_publication_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from research_platform.analysis.mvpa import publication_export

    config = _config()["mvpa_publication_export"]
    _write_sources(tmp_path)
    loader = MagicMock(side_effect=ImportError("matplotlib unavailable"))
    monkeypatch.setattr(publication_export, "_load_matplotlib_pyplot", loader)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert not result["valid"] and "matplotlib" in str(result["errors"])
    assert not (tmp_path / config["outputs"]["path"]).exists()
    config["figures"]["items"] = []
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"]
    loader.assert_called_once()


def test_roi_refuses_nested_statistics() -> None:
    config = _config()["mvpa_publication_export"]
    config["tables"]["roi_group_inference"]["statistics"] = {"ci_level": 0.90}
    assert validate_mvpa_publication_export_document(config)


@pytest.mark.parametrize("scale", [1.0, 1e-120, 1e120])
def test_reported_student_accepts_full_precision_fields(tmp_path: Path, scale: float) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    path = tmp_path / config["tables"]["rdm_group_summary"]["sources"][0]["path"]
    row = _read_tsv(path)[0]
    stats = _group_stats([scale, 2 * scale, 3 * scale], {})
    row.update(group_mean_crossnobis=stats["mean_crossnobis"], sd=stats["SD"], sem=stats["SEM"])
    row.update({key: stats[key] for key in ("ci_level", "ci_method", "ci_low", "ci_high")})
    _write_tsv(path, [row])
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
    )
    assert result["valid"], result["errors"]


@pytest.mark.parametrize("precision,trap", [(3, False), (6, True)])
@pytest.mark.parametrize("low,high,valid", [
    ("0.08141455391529509", "0.41858544608470494", True),
    ("0.08", "0.42", True),
    ("0.01", "0.49", False),
])
def test_reported_student_is_independent_of_decimal_context(
    tmp_path: Path, precision: int, trap: bool, low: str, high: str, valid: bool,
) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    path = tmp_path / config["tables"]["rdm_group_summary"]["sources"][0]["path"]
    row = _read_tsv(path)[0]
    row.update(ci_level="0.90", ci_method="student_t_two_sided", ci_low=low, ci_high=high, sem=0.1 / math.sqrt(3))
    _write_tsv(path, [row])
    with localcontext() as caller:
        caller.prec = precision
        caller.rounding = ROUND_DOWN
        caller.traps[FloatOperation] = trap
        caller.clear_flags()
        before = repr(caller)
        result = plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path},
        )
        assert result["valid"] is valid, result["errors"]
        assert repr(caller) == before


@pytest.mark.parametrize("n", [2**53, 2**53 + 1, 10**20])
def test_reported_student_count_range_checked_before_writes(tmp_path: Path, n: int) -> None:
    config = _config_without_figures()["mvpa_publication_export"]
    _write_sources(tmp_path)
    path = tmp_path / config["tables"]["rdm_group_summary"]["sources"][0]["path"]
    row = _read_tsv(path)[0]
    row.update(n=n, group_mean_crossnobis="0", ci_level="0.95", ci_method="student_t_two_sided",
               ci_low="-1", ci_high="1", sd="", sem="0.5")
    _write_tsv(path, [row])
    for execute in (False, True):
        result = plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        if n > 2**53:
            assert not result["valid"] and not result["executed"]
            assert any(path.name in error and "n must" in error for error in result["errors"])
            assert not (tmp_path / config["outputs"]["path"]).exists()
        else:
            assert result["valid"], result["errors"]
            if execute:
                output = result["table_families"]["RDMGroupSummary"]["outputs"]["stats_tsv"]
                assert _read_tsv(Path(output["path"]))[0]["N"] == str(n)


def _execute_pooled_pairs(
    tmp_path: Path, pairs: list[tuple[float | str, float | str]], *, check_roi: bool = False,
) -> tuple[dict, list[dict]]:
    config = _config_without_figures()["mvpa_publication_export"]
    config["tables"]["roi_group_inference"]["enabled"] = check_roi
    config["statistics"]["bootstrap"] = {"enabled": True, "draws": 31, "seed": 61}
    _write_sources(tmp_path)
    for source in ("subject_level_table", "audit_table"):
        path = tmp_path / config["inputs"][source]["path"]
        templates = {row["roi_label"]: row for row in _read_tsv(path) if row["analysis_variant"] == "main"}
        rows = []
        # Keep the second phase as a separate test with three positive participants.
        for roi, values in (("RoiA", [a for a, _ in pairs]), ("RoiB", [b for _, b in pairs]), ("RoiC", [1., 2., 3.])):
            for index, value in enumerate(values):
                row = {**templates[roi], "participant_id": f"sub-{index}"}
                if source == "audit_table":
                    row["subject_id"] = row["participant_id"]
                else:
                    row["crossnobis"] = value
                rows.append(row)
        _write_tsv(path, rows[::-1])
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"], result["errors"]
    json.dumps(result, allow_nan=False)
    outputs = result["table_families"]["SubjectLevelPhasePooledGroupInference"]["outputs"]
    manifest = json.loads(Path(outputs["manifest_json"]["path"]).read_text(encoding="utf-8"))
    assert manifest["signflip_input_policy"] == "shortest_roundtrip_decimal_for_floats_exact_decimal_and_rational_v1"
    if check_roi:
        roi = result["table_families"]["SubjectLevelROIGroupInference"]["outputs"]
        stats_a = next(row for row in _read_tsv(Path(roi["stats_tsv"]["path"])) if row["roi_label"] == "RoiA")
        roi_a = [row for row in _read_tsv(Path(roi["subject_values_tsv"]["path"])) if row["roi_label"] == "RoiA"]
        source_a = [value for value, _ in pairs]
        assert float(stats_a["p_signflip"]) == float(_brute_force_signflip_p_two(source_a))
        assert sorted(Fraction(row["crossnobis_ratio"]) for row in roi_a) == sorted(Fraction(str(x)) for x in source_a)
    stats = _read_tsv(Path(outputs["stats_tsv"]["path"]))
    values = _read_tsv(Path(outputs["subject_values_tsv"]["path"]))
    encoding, recognition = sorted(stats, key=lambda row: row["phase_id"])
    assert float(recognition["p_signflip"]) == 0.25
    return encoding, [row for row in values if row["phase_id"] == "encoding"]


def test_pooled_precision_preserves_signflip_and_fdr(tmp_path: Path) -> None:
    u = math.ulp(1.0)
    pairs = [(1., 1.), (1 + u, 1 + u), (-2., -2 - 2 * u)] + [(1.5, 1.5)] * 2 + [(3., 3.)] * 3
    stats, values = _execute_pooled_pairs(tmp_path, pairs)
    assert int(stats["signflip_exceedances"]) == 14
    assert float(stats["p_signflip"]) == 14 / 256
    assert float(stats["q_FDR"]) == 28 / 256
    means = sorted((Fraction(str(a)) + Fraction(str(b))) / 2 for a, b in pairs)
    sample_variance = sum((x - sum(means) / len(means)) ** 2 for x in means) / (len(means) - 1)
    assert float(stats["variance"]) == float(sample_variance)
    assert sorted(Fraction(row["pooled_mean_ratio"]) for row in values) == means
    assert sorted(float(row["crossnobis"]) for row in values) == list(map(float, means))
    assert all(math.isfinite(float(stats[key])) for key in ("median", "iqr", "min", "max", "q1", "q3"))


def test_pooled_precision_preserves_wilcoxon_ties_and_zeros(tmp_path: Path) -> None:
    pairs = [(1., 1. + math.ulp(1.)), (-1., -1.), (2., 2.), (3., 3.), (4., 4.), (5., 5.), (0., 0.)]
    stats, _ = _execute_pooled_pairs(tmp_path, pairs)
    assert float(stats["p_wilcoxon"]) == 0.0625
    assert float(stats["p_signflip"]) == 0.0625


def test_pooled_precision_preserves_bootstrap_interpolation(tmp_path: Path) -> None:
    pairs = [(1e16, 1.), (-1e16, -0.25), (0., 1.)]
    stats, _ = _execute_pooled_pairs(tmp_path, pairs)
    rng = random.Random(61)
    means = sorted((Fraction(x) + Fraction(y)) / 2 for x, y in pairs)
    samples = sorted(sum(rng.choice(means) for _ in means) / len(means) for _ in range(31))
    assert float(stats["bootstrap_ci_high"]) == float((samples[-1] + 3 * samples[-2]) / 4)
    assert float(stats["mean_crossnobis"]) == 7 / 24


def test_pooled_precision_monte_carlo_keeps_rational_weights() -> None:
    values = [Fraction(1, 3), Fraction(1, 2), -Fraction(7, 4)]
    weights, denominator = integer_weights(values)
    assert weights == [4, 6, -21] and denominator == 12
    near_ties = [Fraction(1) + Fraction(1, 2**53), Fraction(-1), Fraction(1)] * 10
    rng = random.Random(13)
    ordered = sorted(near_ties)
    observed = abs(sum(ordered))
    count = 0
    for _ in range(200):
        total = 0
        for i, value in enumerate(ordered):
            if i % 8 == 0:
                mask = rng.getrandbits(min(8, len(ordered) - i))
            total += -value if mask >> (i % 8) & 1 else value
        count += abs(total) >= observed
    assert count == 16
    assert sign_flip(near_ties, seed=13, iterations=200).exceedances == count


@pytest.mark.parametrize("failure", ["missing", "crash", "layout", "execute", "symlink", "conflict"])
def test_publication_failure_leaves_no_partial_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    from research_platform.analysis.mvpa import publication_export

    root = tmp_path / "inside"
    config = _toy_publication_style_config()["mvpa_publication_export"]
    _write_toy_publication_style_sources(root)
    source = config["inputs"]["subject_level_table"]
    if failure == "symlink":
        path = root / source["path"]
        path.rename(tmp_path / "source.tsv")
        path.symlink_to(tmp_path / "source.tsv")
        monkeypatch.setattr(publication_export, "read_table", lambda *a, **kw: pytest.fail("read unsafe source"))
    elif failure == "conflict":
        source["relative_path"] = "another.tsv"

    def render(plt, figure):
        if failure == "crash":
            raise RuntimeError("renderer failed")
        if failure != "missing":
            _fake_publication_render(plt, figure)
        return ["outside"] if failure == "layout" else []

    monkeypatch.setattr(publication_export, "_load_matplotlib_pyplot", object)
    monkeypatch.setattr(publication_export, "_render_manuscript_figure", render)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=root, root_refs={"artifact_root": root}, execute="false" if failure == "execute" else True,
    )
    assert not result["valid"] and not result["executed"] and result["errors"]
    assert not any(path.is_file() for path in (root / config["outputs"]["path"]).rglob("*"))


def _fake_publication_render(plt, figure):
    for key, output in figure["outputs"].items():
        if key.startswith("figure_"):
            Path(output["path"]).write_bytes(b"synthetic")
    return []


def test_publication_rolls_back_link_failure_after_data_and_before_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    _write_sources(tmp_path)
    config = _config_without_figures()["mvpa_publication_export"]
    link = os.link
    linked = []

    def fail_manifest(source, destination):
        if destination.suffix == ".json":
            raise OSError("out of space")
        link(source, destination)
        linked.append(destination)

    monkeypatch.setattr(os, "link", fail_manifest)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert not result["valid"] and not result["executed"] and result["errors"]
    assert set(linked) == {Path(out["path"]) for out in result["outputs"].values() if out["filename"].endswith(".tsv")}
    assert not any(path.is_file() for path in (tmp_path / config["outputs"]["path"]).rglob("*"))


@pytest.mark.parametrize("level", ["set", "families"])
def test_disabled_publication_reports_no_execution(tmp_path: Path, level: str) -> None:
    _write_sources(tmp_path)
    config = _config_without_figures()["mvpa_publication_export"]
    if level == "set":
        config["enabled"] = False
    else:
        for table in config["tables"].values():
            table["enabled"] = False
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert not result["executed"] and not (tmp_path / config["outputs"]["path"]).exists()


@pytest.mark.parametrize("problem", ["source", "group", "tables", "figures", "items", "item", "bad_table"])
def test_publication_rejects_ignored_selections_and_bad_inputs(tmp_path: Path, problem: str, monkeypatch) -> None:
    from research_platform.analysis.mvpa import publication_export

    _write_sources(tmp_path)
    config = _config_without_figures()["mvpa_publication_export"]
    if problem == "source":
        config["tables"]["rdm_group_summary"]["sources"][0]["enabled"] = False
    elif problem == "group":
        config["tables"]["phase_pooled_group_inference"]["groups"][0]["enabled"] = False
    elif problem in ("tables", "figures"):
        config[problem]["enabled"] = False
    elif problem == "bad_table":
        (tmp_path / config["inputs"]["audit_table"]["path"]).write_bytes(b"\xff")
    else:
        config["figures"]["items"] = "off" if problem == "items" else ["off"]
    loader = MagicMock()
    monkeypatch.setattr(publication_export, "_load_matplotlib_pyplot", loader)
    for execute in (False, True):
        result = plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert not result["valid"] and not result["executed"] and result["errors"]
        assert not (tmp_path / config["outputs"]["path"]).exists()
    loader.assert_not_called()


def test_source_tsv_decimal_values_survive_participant_pooling(tmp_path: Path) -> None:
    pairs = [("0.10000000000000000001", "0.5"), ("-0.3", "0.1"), ("0.7", "0.9"),
             ("0.3", "0.5"), ("0.1", "0.3"), ("-0.4", "-0.2"), ("0.4", "0.6"),
             ("0.5", "0.7"), ("0.0", "0.2")]
    stats, values = _execute_pooled_pairs(tmp_path, pairs, check_roi=True)
    means = [(Fraction(a) + Fraction(b)) / 2 for a, b in pairs]
    observed = abs(sum(means))
    hits = sum(abs(sum(s * x for s, x in zip(signs, means))) >= observed
               for signs in itertools.product((-1, 1), repeat=len(means)))
    assert sorted(Fraction(row["pooled_mean_ratio"]) for row in values) == sorted(means)
    assert int(stats["signflip_exceedances"]) == hits
    assert float(stats["p_signflip"]) == hits / 512


def _declared_table(pooled):
    config = _config_without_figures()["mvpa_publication_export"]
    tables = config["tables"]
    table = "phase_pooled_group_inference" if pooled else "roi_group_inference"
    other = "roi_group_inference" if pooled else "phase_pooled_group_inference"
    tables[other] = {"enabled": False}
    tables["rdm_group_summary"] = {"enabled": False}
    base = dict(analysis_variant="main", family_id="primary_main", phase_id="encoding", contrast_id="pair_minus_item")
    selected = tables[table]
    selected["filters"] = {"analysis_variant": "main", "phase_id": "encoding"}
    if pooled:
        selected["groups"] = selected["groups"][:1]
        selected["planned_groups"] = [{**base, "roi_set_id": "encoding_rois", "roi_family": "primary"}]
    else:
        selected["planned_groups"] = [{**base, "roi_label": roi} for roi in ("RoiA", "RoiB")]
    selected["expected_participants"] = ["001", "sub-002", "003"]
    return config, selected


def _deny_scipy_stats(monkeypatch, error=ImportError):
    original_import = builtins.__import__
    attempted = []

    def import_module(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "scipy" and "stats" in (fromlist or ()):
            attempted.append(name)
            raise error("Synthetic unavailable SciPy")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_module)
    return attempted


def _write_declared_roi_values(tmp_path, config, values_by_roi):
    _write_sources(tmp_path)
    path = tmp_path / config["inputs"]["subject_level_table"]["path"]
    rows = _read_tsv(path)
    for row in rows:
        if row["analysis_variant"] == "main" and row["phase_id"] == "encoding":
            index = int(row["participant_id"].removeprefix("sub-")) - 1
            row["crossnobis"] = str(values_by_roi[row["roi_label"]][index])
    _write_tsv(path, rows)


@pytest.mark.parametrize("pooled", [False, True])
def test_publication_requires_student_inference_for_varying_values(tmp_path, monkeypatch, pooled):
    config, _ = _declared_table(pooled)
    _write_sources(tmp_path)
    attempted = _deny_scipy_stats(monkeypatch)
    _assert_rejected_before_output(tmp_path, config, "Student t")
    assert attempted


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("constant, probability", [(1, .25), (0, 1)])
def test_constant_publication_keeps_signflip_without_scipy(tmp_path, monkeypatch, pooled, constant, probability):
    config, settings = _declared_table(pooled)
    _write_declared_roi_values(tmp_path, config, {"RoiA": [constant] * 3, "RoiB": [constant] * 3})
    attempted = _deny_scipy_stats(monkeypatch)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"] and result["executed"], result["errors"]
    assert bool(attempted) == bool(constant)
    if constant == 0:
        assert not result["warnings"]
    family = "SubjectLevelPhasePooledGroupInference" if pooled else "SubjectLevelROIGroupInference"
    rows = _read_tsv(Path(result["table_families"][family]["outputs"]["stats_tsv"]["path"]))
    assert len(rows) == len(settings["planned_groups"])
    for row in rows:
        assert float(row["p_signflip"]) == float(row["q_FDR"]) == probability
        assert int(row["fdr_family_size"]) == len(rows)
        assert row["p_wilcoxon"] == ""
        if constant == 0:
            assert row["wilcoxon_method"] == "not_available"


def test_publication_keeps_unequal_signflip_probabilities_after_supplementary_failure(tmp_path, monkeypatch):
    stats = pytest.importorskip("scipy.stats")
    config, _ = _declared_table(False)
    _write_declared_roi_values(tmp_path, config, {"RoiA": [1, 1, 1], "RoiB": [1, 1, -1]})
    original_wilcoxon = stats.wilcoxon

    def fail_positive_cell(values, **kwargs):
        if all(value > 0 for value in values):
            raise ValueError("Synthetic calculation failure")
        return original_wilcoxon(values, **kwargs)

    wilcoxon = MagicMock(side_effect=fail_positive_cell)
    monkeypatch.setattr(stats, "wilcoxon", wilcoxon)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"] and result["executed"], result["errors"]
    assert wilcoxon.call_count == 2
    outputs = result["table_families"]["SubjectLevelROIGroupInference"]["outputs"]
    rows = {row["roi_label"]: row for row in _read_tsv(Path(outputs["stats_tsv"]["path"]))}
    assert set(rows) == {"RoiA", "RoiB"}
    assert all(int(row["fdr_family_size"]) == 2 for row in rows.values())
    assert float(rows["RoiA"]["p_signflip"]) == .25
    assert float(rows["RoiA"]["q_FDR"]) == .5
    assert rows["RoiA"]["p_wilcoxon"] == ""
    assert float(rows["RoiB"]["p_signflip"]) == float(rows["RoiB"]["q_FDR"]) == 1
    assert 0 < float(rows["RoiB"]["p_wilcoxon"]) <= 1


@pytest.mark.parametrize("error", [ImportError, OSError])
def test_publication_reports_wilcoxon_dependency_failure_once(tmp_path, monkeypatch, error):
    config, _ = _declared_table(False)
    _, pooled = _declared_table(True)
    config["tables"]["phase_pooled_group_inference"] = pooled
    _write_declared_roi_values(tmp_path, config, {"RoiA": [1] * 3, "RoiB": [1] * 3})
    attempted = _deny_scipy_stats(monkeypatch, error)
    for execute in (False, True):
        result = plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert result["valid"] and result["executed"] == execute, result["errors"]
        assert len(result["warnings"]) == 1 and "loadable SciPy" in result["warnings"][0]
        assert "Synthetic" not in str(result["warnings"])
        assert (tmp_path / config["outputs"]["path"]).exists() == execute
    assert attempted
    for family in ("SubjectLevelROIGroupInference", "SubjectLevelPhasePooledGroupInference"):
        outputs = result["table_families"][family]["outputs"]
        rows = _read_tsv(Path(outputs["stats_tsv"]["path"]))
        assert all(row["wilcoxon_method"] == "dependency_unavailable" and row["p_wilcoxon"] == "" for row in rows)
        assert all(float(row["p_signflip"]) == float(row["q_FDR"]) == .25 for row in rows)


class _FloatConversionError(float):
    def __float__(self):
        raise OSError("Synthetic conversion failure")


@pytest.mark.parametrize("failure, status, warning", [
    ("missing", "unsupported_capability", "unsupported"),
    ("noncallable", "unsupported_capability", "unsupported"),
    (NotImplementedError("Synthetic"), "unsupported_capability", "unsupported"),
    (ImportError("Synthetic"), "dependency_unavailable", "loadable SciPy"),
    (OSError("Synthetic"), "not_available", "calculation failed"),
    (RuntimeError("Synthetic"), "not_available", "calculation failed"),
    (True, "not_available", "invalid result"),
    ("0.25", "not_available", "invalid result"),
    ([.25], "not_available", "invalid result"),
    (_FloatConversionError(.25), "not_available", "invalid result"),
    (complex(.25), "not_available", "invalid result"),
    (math.nan, "not_available", "invalid result"),
    (math.inf, "not_available", "invalid result"),
    (0, "not_available", "invalid result"),
    (1.01, "not_available", "invalid result"),
])
def test_publication_reports_failed_wilcoxon_attempt(tmp_path, monkeypatch, failure, status, warning):
    scipy_stats = pytest.importorskip("scipy.stats")
    config, _ = _declared_table(True)
    _write_declared_roi_values(tmp_path, config, {"RoiA": [1] * 3, "RoiB": [1] * 3})
    if failure == "missing":
        monkeypatch.delattr(scipy_stats, "wilcoxon")
    elif failure == "noncallable":
        monkeypatch.setattr(scipy_stats, "wilcoxon", None)
    else:
        calculation = (MagicMock(side_effect=failure) if isinstance(failure, Exception)
                       else MagicMock(return_value=SimpleNamespace(pvalue=failure)))
        monkeypatch.setattr(scipy_stats, "wilcoxon", calculation)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"] and result["executed"], result["errors"]
    assert len(result["warnings"]) == 1 and warning in result["warnings"][0]
    assert "Synthetic" not in str(result["warnings"])
    outputs = result["table_families"]["SubjectLevelPhasePooledGroupInference"]["outputs"]
    row, = _read_tsv(Path(outputs["stats_tsv"]["path"]))
    assert row["wilcoxon_method"] == status and row["p_wilcoxon"] == ""
    assert float(row["p_signflip"]) == float(row["q_FDR"]) == .25


def test_wilcoxon_accepts_numpy_real_scalar(monkeypatch):
    scipy_stats = pytest.importorskip("scipy.stats")
    numpy = pytest.importorskip("numpy")
    monkeypatch.setattr(scipy_stats, "wilcoxon", MagicMock(return_value=SimpleNamespace(pvalue=numpy.float32(.25))))
    warnings = []
    row = _group_stats([1, 1, 1], {}, warnings=warnings)
    assert row["p_wilcoxon"] == .25 and row["wilcoxon_method"] == "scipy_auto_wilcox_two_sided"
    assert not warnings


@pytest.mark.parametrize("method, failure, diagnostic", [
    ("isf", None, "support"),
    ("isf", NotImplementedError("Synthetic"), "support"),
    ("isf", ImportError("Synthetic"), "requires SciPy"),
    ("isf", OSError("Synthetic"), "calculation failed"),
    ("isf", RuntimeError("Synthetic"), "calculation failed"),
    ("isf", True, "invalid numerical result"),
    ("isf", "4.3", "invalid numerical result"),
    ("isf", [4.3], "invalid numerical result"),
    ("isf", _FloatConversionError(4.3), "invalid numerical result"),
    ("isf", 0, "out-of-range numerical result"),
    ("sf", None, "support"),
    ("sf", TypeError("Synthetic"), "calculation failed"),
    ("sf", ImportError("Synthetic"), "requires SciPy"),
    ("sf", OSError("Synthetic"), "calculation failed"),
    ("sf", True, "invalid numerical result"),
    ("sf", "0.1", "invalid numerical result"),
    ("sf", _FloatConversionError(.1), "invalid numerical result"),
    ("sf", 1.1, "out-of-range numerical result"),
])
def test_publication_rejects_invalid_required_student_capability(tmp_path, monkeypatch, method, failure, diagnostic):
    scipy_stats = pytest.importorskip("scipy.stats")
    config, _ = _declared_table(False)
    # The first cell is valid without Student inference; the later cell requires it.
    _write_declared_roi_values(tmp_path, config, {"RoiA": [1] * 3, "RoiB": [1, 2, 3]})
    calculation = None if failure is None else (
        MagicMock(side_effect=failure) if isinstance(failure, Exception) else MagicMock(return_value=failure)
    )
    monkeypatch.setattr(scipy_stats.t, method, calculation)
    for execute in (False, True):
        result = plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=execute,
        )
        assert not result["valid"] and not result["executed"]
        assert "Student t" in str(result["errors"]) and diagnostic in str(result["errors"])
        assert "Synthetic" not in str(result["errors"])
        assert not (tmp_path / config["outputs"]["path"]).exists()


@pytest.mark.parametrize("failure", [None, "4.3", NotImplementedError("Synthetic")])
def test_reported_student_interval_rejects_missing_or_malformed_isf(tmp_path, monkeypatch, failure):
    scipy_stats = pytest.importorskip("scipy.stats")
    config, _ = _declared_table(False)
    config["tables"]["roi_group_inference"] = {"enabled": False}
    source = _config_without_figures()["mvpa_publication_export"]["tables"]["rdm_group_summary"]
    config["tables"]["rdm_group_summary"] = source
    _write_sources(tmp_path)
    path = tmp_path / source["sources"][0]["path"]
    row = {**_read_tsv(path)[0], "ci_level": "0.90", "ci_method": "student_t_two_sided",
           "ci_low": "0.08", "ci_high": "0.42"}
    _write_tsv(path, [row])
    calculation = None if failure is None else (
        MagicMock(side_effect=failure) if isinstance(failure, Exception) else MagicMock(return_value=failure)
    )
    monkeypatch.setattr(scipy_stats.t, "isf", calculation)
    _assert_rejected_before_output(tmp_path, config, "Student t")


def test_reported_student_interval_needs_only_isf(tmp_path, monkeypatch):
    scipy_stats = pytest.importorskip("scipy.stats")
    config = _config_without_figures()["mvpa_publication_export"]
    config["tables"]["roi_group_inference"] = {"enabled": False}
    config["tables"]["phase_pooled_group_inference"] = {"enabled": False}
    _write_sources(tmp_path)
    path = tmp_path / config["tables"]["rdm_group_summary"]["sources"][0]["path"]
    row = {**_read_tsv(path)[0], "ci_level": "0.90", "ci_method": "student_t_two_sided",
           "ci_low": "0.08", "ci_high": "0.42"}
    _write_tsv(path, [row])
    monkeypatch.setattr(scipy_stats.t, "sf", None)
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"] and result["executed"], result["errors"]


@pytest.mark.parametrize("error", [ImportError, OSError])
def test_student_distribution_lookup_can_fail_lazily(tmp_path, monkeypatch, error):
    config, _ = _declared_table(False)
    _write_sources(tmp_path)
    original_import = builtins.__import__

    class LazyStats:
        @property
        def t(self):
            raise error("Synthetic lazy load")

    def import_module(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "scipy" and "stats" in (fromlist or ()):
            return SimpleNamespace(stats=LazyStats())
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_module)
    _assert_rejected_before_output(tmp_path, config, "Student t inference requires SciPy")


@pytest.mark.parametrize("operation", ["isf", "wilcoxon"])
def test_numerical_function_lookup_can_fail_lazily(tmp_path, monkeypatch, operation):
    config, _ = _declared_table(False)
    _write_sources(tmp_path)
    original_import = builtins.__import__

    class LazyLookup:
        def __getattr__(self, name):
            assert name == operation
            raise OSError("Synthetic lazy load")

    stats = SimpleNamespace(t=LazyLookup()) if operation == "isf" else LazyLookup()

    def import_module(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "scipy" and "stats" in (fromlist or ()):
            return SimpleNamespace(stats=stats)
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_module)
    if operation == "isf":
        _assert_rejected_before_output(tmp_path, config, "Student t inference requires SciPy")
    else:
        _write_declared_roi_values(tmp_path, config, {"RoiA": [1] * 3, "RoiB": [1] * 3})
        result = plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
        )
        assert result["valid"] and result["executed"], result["errors"]
        assert len(result["warnings"]) == 1 and "loadable SciPy" in result["warnings"][0]
        outputs = result["table_families"]["SubjectLevelROIGroupInference"]["outputs"]
        rows = _read_tsv(Path(outputs["stats_tsv"]["path"]))
        assert all(row["wilcoxon_method"] == "dependency_unavailable" for row in rows)


@pytest.mark.parametrize("function", ["wilcoxon", "isf"])
def test_publication_propagates_numerical_interruption(tmp_path, monkeypatch, function):
    scipy_stats = pytest.importorskip("scipy.stats")
    config, _ = _declared_table(False)
    _write_sources(tmp_path)
    target = scipy_stats if function == "wilcoxon" else scipy_stats.t
    monkeypatch.setattr(target, function, MagicMock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        plan_or_execute_mvpa_publication_export(
            config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
        )
    assert not (tmp_path / config["outputs"]["path"]).exists()


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("problem", ["participant", "hypothesis", "filtered"])
def test_declared_table_refuses_changed_membership_before_statistics(tmp_path, monkeypatch, pooled, problem):
    config, settings = _declared_table(pooled)
    _write_sources(tmp_path)
    if problem == "filtered":
        settings["filters"]["participant_id"] = ["001", "002"]
    else:
        for name in ("subject_level_table", "audit_table"):
            path = tmp_path / config["inputs"][name]["path"]
            rows = _read_tsv(path)
            for row in rows:
                if row["phase_id"] == "encoding" and row["analysis_variant"] == "main":
                    if problem == "participant" and row["participant_id"] == "sub-003":
                        row["participant_id"] = "sub-004"
                        if "subject_id" in row:
                            row["subject_id"] = "sub-004"
                    if problem == "hypothesis":
                        row["contrast_id"] = "another_contrast"
            _write_tsv(path, rows)

    def unexpected_computation(*args):
        pytest.fail("Computed a statistic before checking selected group and participant membership.")

    monkeypatch.setattr("research_platform.analysis.mvpa.publication_export._group_stats", unexpected_computation)
    message = "planned_groups" if problem == "hypothesis" else "expected_participants"
    _assert_rejected_before_output(tmp_path, config, message)


@pytest.mark.parametrize("pooled", [False, True])
def test_publication_keeps_declared_signflip_family_when_wilcoxon_unavailable(tmp_path, monkeypatch, pooled):
    from scipy import stats

    config, settings = _declared_table(pooled)
    _write_sources(tmp_path)
    monkeypatch.setattr(stats, "wilcoxon", MagicMock(side_effect=ValueError("unavailable")))
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"] and result["executed"], result["errors"]
    family = "SubjectLevelPhasePooledGroupInference" if pooled else "SubjectLevelROIGroupInference"
    outputs = result["table_families"][family]["outputs"]
    manifest = json.loads(Path(outputs["manifest_json"]["path"]).read_text())
    assert manifest["planned_group_count"] == len(settings["planned_groups"])
    assert manifest["missing_unit_policy"] == "strict" and manifest["expected_participant_count"] == 3
    assert all(label not in str(manifest) for label in settings["expected_participants"])
    rows = _read_tsv(Path(outputs["stats_tsv"]["path"]))
    assert len(rows) == len(settings["planned_groups"])
    assert all(r["wilcoxon_method"] == "not_available" and r["p_wilcoxon"] == "" for r in rows)
    assert all(float(r["q_FDR"]) == .25 and int(r["fdr_family_size"]) == len(rows) for r in rows)


@pytest.mark.parametrize("field,value", [
    ("planned_groups", []), ("planned_groups", [{}]), ("planned_groups", {"phase_id": "encoding"}),
    ("expected_participants", ["001", "sub-001"]), ("expected_participants", [True]),
    ("expected_participants", ["sub-sub-001"]), ("expected_participants", None),
    ("missing_unit_policy", "report"), ("expected_subjects", ["001"]),
])
def test_malformed_publication_rosters_fail_validation(field, value):
    config, settings = _declared_table(False)
    settings[field] = value
    assert field in str(validate_mvpa_publication_export_document(config))


def test_rosters_on_unsupported_publication_sections_fail_validation():
    config, selected = _declared_table(True)
    for misplaced in (config, config["inputs"], config["tables"], config["tables"]["roi_group_inference"],
                      config["figures"], selected["groups"][0], config["tables"]["rdm_group_summary"]):
        misplaced["expected_participants"] = ["001"]
        assert "Unsupported expected_participants." in str(validate_mvpa_publication_export_document(config))
        del misplaced["expected_participants"]


def _write_roster_sources(tmp_path, config, *, mixed=False, substitute=False):
    _write_sources(tmp_path)
    for name in ("subject_level_table", "audit_table"):
        path = tmp_path / config["inputs"][name]["path"]
        rows = _read_tsv(path)
        for row in rows:
            label = row["participant_id"].removeprefix("sub-")
            if substitute and label == "003":
                label = "004"
            row["participant_id"] = label
            if name == "audit_table":
                row["subject_id"] = label
                if mixed:
                    row["participant_id"] = f"sub-{label}"
            else:
                row["expected_condition"] = "selected"
        _write_tsv(path, rows)


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("field", ["expected_participants", "planned_groups"])
@pytest.mark.parametrize("mismatch", [False, True])
def test_publication_refuses_rosters_inside_table_entities(tmp_path, monkeypatch, pooled, field, mismatch):
    config, table = _declared_table(pooled)
    declaration = table.pop(field)
    if mismatch and field == "planned_groups":
        declaration[0]["contrast_id"] = "another_contrast"
    table["entities"] = {field: declaration}
    _write_roster_sources(tmp_path, config, substitute=mismatch and field == "expected_participants")
    stats = MagicMock(side_effect=AssertionError("Unexpected inference"))
    monkeypatch.setattr("research_platform.analysis.mvpa.publication_export._group_stats", stats)
    message = f"Unsupported {field}."
    _assert_rejected_before_output(tmp_path, config, message)
    stats.assert_not_called()
    assert message in str(validate_mvpa_publication_export_document(config))


@pytest.mark.parametrize("path,key", [
    (("tables", "roi_group_inference", "input"), "expected_participants"),
    (("tables", "roi_group_inference", "input", "entities"), "Planned_Group"),
    (("tables", "roi_group_inference", "input_table"), "missing_unit_policy"),
    (("tables", "roi_group_inference", "input_table", "entities"), "Expected_Participants"),
    (("tables", "roi_group_inference", "outputs"), "planned_groups"),
    (("tables", "roi_group_inference", "outputs", "entities"), "expected_participants"),
    (("inputs", "subject_level_table", "entities"), "expected_subjects"),
    (("inputs", "entities"), "expected_participants"),
    (("outputs", "entities"), "planned_groups"),
    (("tables", "entities"), "planned_groups"),
    (("figures", "entities"), "expected_participants"),
])
def test_publication_rejects_nested_roster_controls_in_validation(path, key):
    config, table = _declared_table(False)
    target = config
    for section in path:
        target = target.setdefault(section, {})
    target[key] = table["expected_participants"]
    errors = validate_mvpa_publication_export_document(config)
    assert sum(error.startswith(f"Unsupported {key}.") for error in errors) == 1


@pytest.mark.parametrize("scope,section", [("group", "input"), ("source", "outputs"), ("figure", "input_table")])
def test_publication_rejects_nested_rosters_in_selected_groups_and_figures(scope, section):
    config = _config()["mvpa_publication_export"]
    target = {
        "group": config["tables"]["phase_pooled_group_inference"]["groups"][0],
        "source": config["tables"]["rdm_group_summary"]["sources"][0],
        "figure": config["figures"]["items"][0],
    }[scope]
    target[section] = {"entities": {"expected_participants": ["001"]}}
    assert "Unsupported expected_participants." in str(validate_mvpa_publication_export_document(config))


@pytest.mark.parametrize("scope,key", [
    ("counts", "expected_participants"),
    ("regular_size", "PlAnNeD_groups"),
    ("defaults_size", "PlAnNeD_groups"),
    ("plot_size", "expected_participants"),
])
def test_publication_rejects_nested_rosters_in_figure_settings(scope, key):
    config = _toy_publication_style_config()["mvpa_publication_export"]
    regular = _config()["mvpa_publication_export"]["figures"]["items"][0]
    config["figures"]["items"] = [regular]
    manuscript = config["figures"]["manuscript_primary_main"]
    target = {
        "counts": manuscript["expected_counts"],
        "regular_size": regular["figure_size"],
        "defaults_size": manuscript["figure_defaults"].setdefault("figure_size", {}),
        "plot_size": manuscript["figures"]["roi_forest"]["figure_size"],
    }[scope]
    target[key] = ["001"]
    errors = validate_mvpa_publication_export_document(config)
    assert sum(error.startswith(f"Unsupported {key}.") for error in errors) == 1


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("section", [None, "statistics", "compact_table"])
@pytest.mark.parametrize("key", ["expected_participant", "planned_group", "Planned_Groups"])
def test_misspelled_rosters_refused_before_statistics(tmp_path, monkeypatch, pooled, section, key):
    config, table = _declared_table(pooled)
    participants = table.pop("expected_participants")
    groups = table.pop("planned_groups")
    target = table if section is None else table.setdefault(section, {})
    target[key] = participants if key == "expected_participant" else groups
    _write_roster_sources(tmp_path, config, substitute=True)
    monkeypatch.setattr("research_platform.analysis.mvpa.publication_export._group_stats",
                        MagicMock(side_effect=AssertionError("Unexpected inference")))
    _assert_rejected_before_output(tmp_path, config, f"Unsupported {key}.")


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("substitute", [False, True])
def test_publication_checks_zero_padded_roster(tmp_path, monkeypatch, pooled, mixed, substitute):
    config, table = _declared_table(pooled)
    table["expected_participants"] = ["001", "002", "003"]
    table["filters"]["expected_condition"] = "selected"
    _write_roster_sources(tmp_path, config, mixed=mixed, substitute=substitute)
    if substitute:
        monkeypatch.setattr("research_platform.analysis.mvpa.publication_export._group_stats",
                            MagicMock(side_effect=AssertionError("Unexpected inference")))
        _assert_rejected_before_output(tmp_path, config, "differ from expected_participants")
        return
    result = plan_or_execute_mvpa_publication_export(
        config, workspace_root=tmp_path, root_refs={"artifact_root": tmp_path}, execute=True,
    )
    assert result["valid"] and result["executed"], result["errors"]
    family = "SubjectLevelPhasePooledGroupInference" if pooled else "SubjectLevelROIGroupInference"
    manifest = result["table_families"][family]["outputs"]["manifest_json"]
    assert json.loads(Path(manifest["path"]).read_text())["expected_participant_count"] == 3


@pytest.mark.parametrize("key", ["manuscript_primary_main", "manuscript_primary_figures"])
def test_expected_counts_is_supported_on_manuscript_settings(key):
    config = _toy_publication_style_config()["mvpa_publication_export"]
    figures = config["figures"]
    figures[key] = figures.pop("manuscript_primary_main")
    assert not validate_mvpa_publication_export_document(config)
    figures[key]["figure_defaults"] = {"expected_counts": {}}
    assert "Unsupported expected_counts." in str(validate_mvpa_publication_export_document(config))
