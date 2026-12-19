from __future__ import annotations

import ast
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path
import random
import re
from statistics import NormalDist, median, stdev

import pytest

import research_platform.analysis.subject_inference as subject_inference
from research_platform.analysis.subject_inference import (
    SubjectInferenceProvenanceRow,
    summarize_subject_level_inference,
)


def _row(participant: str, value: object, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "participant": participant,
        "value": value,
    }
    row.update(overrides)
    return row


def _codes(result) -> set[str]:
    return {row.code for row in result.qc_rows}


def _failed_codes(result) -> set[str]:
    return {row.code for row in result.qc_rows if row.status == "failed"}


def _provenance(result) -> dict[str, object]:
    return {row.key: row.value for row in result.provenance_rows}


def _bootstrap_expected(values, *, iterations: int, seed: int, ranks: tuple[int, int]) -> tuple[float, float]:
    rng = random.Random(seed)
    values = list(map(Fraction, values))
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(iterations))
    lower, upper = ranks
    return float(means[lower]), float(means[upper])


def _summarize(rows, **options):
    return summarize_subject_level_inference(rows, subject_column="participant", value_column="value", **options)


def _values(values, **options):
    return _summarize([_row(str(i), x) for i, x in enumerate(values)], **options)


def test_one_sample_stats_median_normal_ci_sign_flip_percent_positive_and_loso() -> None:
    result = summarize_subject_level_inference(
        [
            _row("participant-a", 1.0),
            _row("participant-b", 2.0),
            _row("participant-c", 3.0),
            _row("participant-d", 4.0),
        ],
        subject_column="participant",
        value_column="value",
        ci_method="normal_approximation",
    )

    summary = result.summary_rows[0]
    sd = math.sqrt(5.0 / 3.0)
    se = sd / 2.0
    z_value = NormalDist().inv_cdf(0.975)

    assert result.errors == ()
    assert summary.n == 4
    assert summary.mean == 2.5
    assert summary.sd == pytest.approx(sd)
    assert summary.se == pytest.approx(se)
    assert summary.median == 2.5
    assert summary.ci_method == "normal_approximation"
    assert summary.ci_low == pytest.approx(2.5 - z_value * se)
    assert summary.ci_high == pytest.approx(2.5 + z_value * se)
    assert summary.t == pytest.approx(2.5 / se)
    assert summary.df == 3
    assert summary.effect_size == pytest.approx(2.5 / sd)
    assert summary.effect_size_type == "dz"
    assert summary.p_method == "sign_flip"
    assert summary.p_method_detail == "exact"
    assert summary.p_value == 0.125
    assert summary.percent_positive == 100.0
    assert summary.loo_min == 2.0
    assert summary.loo_max == 3.0
    assert [(row.left_out_subject, row.n, row.mean) for row in result.loso_rows] == [
        ("participant-a", 3, pytest.approx(3.0)),
        ("participant-b", 3, pytest.approx(8.0 / 3.0)),
        ("participant-c", 3, pytest.approx(7.0 / 3.0)),
        ("participant-d", 3, pytest.approx(2.0)),
    ]


def test_finite_null_value_and_sign_flip_alternatives() -> None:
    rows = [
        _row("participant-a", 2.0),
        _row("participant-b", 3.0),
        _row("participant-c", 4.0),
    ]

    greater = summarize_subject_level_inference(
        rows,
        subject_column="participant",
        value_column="value",
        null_value=1.0,
        alternative="greater",
    ).summary_rows[0]
    less = summarize_subject_level_inference(
        rows,
        subject_column="participant",
        value_column="value",
        null_value=1.0,
        alternative="less",
    ).summary_rows[0]
    two_sided = summarize_subject_level_inference(
        rows,
        subject_column="participant",
        value_column="value",
        null_value=1.0,
        alternative="two_sided",
    ).summary_rows[0]

    assert greater.null_value == 1.0
    assert greater.mean == 3.0
    assert greater.p_value == 0.125
    assert less.p_value == 1.0
    assert two_sided.p_value == 0.25
    assert greater.effect_size == pytest.approx(2.0)
    assert greater.t == pytest.approx(2.0 / (1.0 / math.sqrt(3.0)))


def test_null_value_column_must_be_constant_within_group() -> None:
    result = summarize_subject_level_inference(
        [
            _row("participant-a", 2.0, family="family-a", null=1.0),
            _row("participant-b", 3.0, family="family-a", null=1.5),
        ],
        subject_column="participant",
        value_column="value",
        group_columns=("family",),
        null_value_column="null",
    )

    assert result.summary_rows[0].status == "failed"
    assert result.summary_rows[0].p_value is None
    assert "nonconstant_null_value" in _failed_codes(result)


def test_bootstrap_ci_is_deterministic_for_the_mean() -> None:
    rows = [
        _row("participant-a", 1.0),
        _row("participant-b", 2.0),
        _row("participant-c", 5.0),
        _row("participant-d", 9.0),
    ]

    first = summarize_subject_level_inference(
        rows,
        subject_column="participant",
        value_column="value",
        ci_method="bootstrap",
        bootstrap_iterations=250,
        seed=22,
    )
    second = summarize_subject_level_inference(
        rows,
        subject_column="participant",
        value_column="value",
        ci_method="bootstrap",
        bootstrap_iterations=250,
        seed=22,
    )
    expected_low, expected_high = _bootstrap_expected([1.0, 2.0, 5.0, 9.0], iterations=250, seed=22, ranks=(6, 243))

    assert first.summary_rows[0].ci_method == "bootstrap"
    assert first.summary_rows[0].ci_low == expected_low
    assert first.summary_rows[0].ci_high == expected_high
    assert first.to_dict() == second.to_dict()


@pytest.mark.parametrize("draws,expected", [
    (21, (12776.375, 375251.5)),
    (1001, (1515.25, 376253.75)),
])
def test_bootstrap_uses_decimal_ranks_at_ninety_percent(draws, expected):
    values = [0, 1, 10, 100, 1000, 10000, 100000, 1000000]
    row = _values(values, ci_method="bootstrap", bootstrap_iterations=draws,
                  confidence_level=0.9, seed=73).summary_rows[0]
    assert (row.ci_low, row.ci_high) == expected


@pytest.mark.parametrize("level,ranks", [
    (math.nextafter(0.9, 0), (1, 19)),
    (0.9, (1, 19)),
    (math.nextafter(0.9, 1), (0, 20)),
])
def test_bootstrap_mirrors_bounds_with_ties_and_unequal_repeats(level, ranks):
    repeats = [[0], [0, 0], [1, 0, 0], [10], [100], [1000], [10000], [100000]]
    means = [Fraction(sum(group), len(group)) for group in repeats]
    expected = _bootstrap_expected(means, iterations=21, seed=73, ranks=ranks)
    rows = [_row(str(i), x) for i, group in enumerate(repeats) for x in group]
    options = dict(ci_method="bootstrap", bootstrap_iterations=21, confidence_level=level,
                   seed=73, duplicate_subject_policy="mean")
    row = _summarize(rows, **options).summary_rows[0]
    assert (row.ci_low, row.ci_high) == expected
    negated = [dict(r, value=-r["value"]) for r in reversed(rows)]
    mirror = _summarize(negated, **options).summary_rows[0]
    assert (mirror.ci_low, mirror.ci_high) == (-row.ci_high, -row.ci_low)


def test_monte_carlo_sign_flip_is_seeded_and_uses_plus_one_correction() -> None:
    rows = [
        _row("participant-a", 1.0),
        _row("participant-b", 2.0),
        _row("participant-c", 3.0),
        _row("participant-d", 4.0),
        _row("participant-e", 5.0),
    ]

    first = summarize_subject_level_inference(
        rows,
        subject_column="participant",
        value_column="value",
        exact_max_n=2,
        sign_flip_iterations=300,
        seed=77,
    )
    second = summarize_subject_level_inference(
        rows,
        subject_column="participant",
        value_column="value",
        exact_max_n=2,
        sign_flip_iterations=300,
        seed=77,
    )
    # With five strictly positive differences only the two unanimous signs tie.
    rng = random.Random(77)
    hits = sum(rng.getrandbits(5) in (0, 31) for _ in range(300))
    row = first.summary_rows[0]
    assert row.p_method_detail == "monte_carlo"
    assert row.signflip_method == "monte_carlo_block8_plus_one_v1"
    assert (row.signflip_seed, row.signflip_draws, row.signflip_exceedances) == (77, 300, hits)
    assert row.p_value == (hits + 1) / 301
    assert first.to_dict() == second.to_dict()


def test_benjamini_hochberg_fdr_applies_within_configured_families() -> None:
    result = summarize_subject_level_inference(
        [
            _row("participant-a", 1.0, family="family-a", effect="effect-one"),
            _row("participant-b", 2.0, family="family-a", effect="effect-one"),
            _row("participant-c", 3.0, family="family-a", effect="effect-one"),
            _row("participant-a", 1.0, family="family-a", effect="effect-two"),
            _row("participant-b", -1.0, family="family-a", effect="effect-two"),
            _row("participant-c", 0.0, family="family-a", effect="effect-two"),
            _row("participant-a", 1.0, family="family-b", effect="effect-one"),
            _row("participant-b", 2.0, family="family-b", effect="effect-one"),
            _row("participant-c", 3.0, family="family-b", effect="effect-one"),
        ],
        subject_column="participant",
        value_column="value",
        group_columns=("family", "effect"),
        fdr_family_columns=("family",),
    )

    by_group = {(row.group_key["family"], row.group_key["effect"]): row for row in result.summary_rows}

    assert by_group[("family-a", "effect-one")].p_value == 0.25
    assert by_group[("family-a", "effect-one")].q_value == 0.5
    assert by_group[("family-a", "effect-two")].p_value == 1.0
    assert by_group[("family-a", "effect-two")].q_value == 1.0
    assert by_group[("family-b", "effect-one")].q_value == 0.25
    assert {row.q_method for row in result.multiplicity_rows} == {"benjamini_hochberg"}
    assert _provenance(result)["fdr_family_columns"] == ["family"]


def test_bh_scales_tied_sign_flip_probabilities_once() -> None:
    rows = [
        _row(str(i), 1.0 if cell < 3 else 0.0, cell=cell)
        for cell in range(11) for i in range(32)
    ]
    result = _summarize(
        rows, group_columns=["cell"], fdr_family_columns=(),
        exact_max_n=0, sign_flip_iterations=22, seed=73,
    )
    ranked = result.multiplicity_rows
    assert [row.rank for row in ranked] == list(range(1, 12))
    assert [row.p_value for row in ranked] == [1 / 23] * 3 + [1.0] * 8
    adjusted = float(Fraction(1 / 23) * 11 / 3)
    assert [row.q_value for row in ranked] == [adjusted] * 3 + [1.0] * 8
    assert sorted(row.q_value for row in result.summary_rows) == [row.q_value for row in ranked]


def test_minimum_n_failure_returns_status_and_qc_without_inference_values() -> None:
    result = summarize_subject_level_inference(
        [_row("participant-a", 1.0)],
        subject_column="participant",
        value_column="value",
        min_n=2,
    )

    summary = result.summary_rows[0]
    assert summary.status == "failed"
    assert summary.n == 1
    assert summary.mean is None
    assert summary.ci_low is None
    assert summary.p_value is None
    assert "minimum_n_not_met" in _failed_codes(result)


def test_non_finite_and_bool_values_are_rejected_with_qc_rows() -> None:
    result = summarize_subject_level_inference(
        [
            _row("participant-a", 1.0),
            _row("participant-b", float("nan")),
            _row("participant-c", float("inf")),
            _row("participant-d", True),
        ],
        subject_column="participant",
        value_column="value",
    )

    assert result.summary_rows[0].status == "failed"
    assert result.summary_rows[0].mean is None
    assert [row.code for row in result.qc_rows if row.field_name == "value"] == [
        "invalid_value",
        "invalid_value",
        "invalid_value",
    ]
    json.dumps(result.to_dict(), sort_keys=True, allow_nan=False)


def test_duplicate_subjects_fail_by_default() -> None:
    result = summarize_subject_level_inference(
        [
            _row("participant-a", 1.0),
            _row("participant-a", 3.0),
            _row("participant-b", 5.0),
        ],
        subject_column="participant",
        value_column="value",
    )

    assert result.summary_rows[0].status == "failed"
    assert result.summary_rows[0].mean is None
    assert "duplicate_subject" in _failed_codes(result)


def test_duplicate_subjects_can_be_aggregated_by_mean() -> None:
    result = summarize_subject_level_inference(
        [
            _row("participant-a", 1.0),
            _row("participant-a", 3.0),
            _row("participant-b", 5.0),
        ],
        subject_column="participant",
        value_column="value",
        duplicate_subject_policy="mean",
    )

    summary = result.summary_rows[0]
    assert summary.status == "warning"
    assert summary.n == 2
    assert summary.mean == 3.5
    assert "duplicate_subject_aggregated" in _codes(result)


def test_missing_expected_subjects_are_reported_per_group() -> None:
    result = summarize_subject_level_inference(
        [
            _row("participant-a", 1.0, family="family-a"),
            _row("participant-b", 2.0, family="family-a"),
        ],
        subject_column="participant",
        value_column="value",
        group_columns=("family",),
        expected_subjects=("participant-a", "participant-b", "participant-c"),
    )

    assert [(row.subject_id, row.status, row.group_key) for row in result.missingness_rows] == [
        ("participant-c", "missing", {"family": "family-a"})
    ]


def test_grouping_columns_metadata_columns_and_labels_are_generic() -> None:
    result = summarize_subject_level_inference(
        [
            _row(
                "participant-a",
                1.0,
                region_label="region-alpha",
                effect_name="effect-alpha",
                session_id="session-a",
                roi_family="family-alpha",
                catalog_version="catalog-a",
            ),
            _row(
                "participant-b",
                2.0,
                region_label="region-alpha",
                effect_name="effect-alpha",
                session_id="session-a",
                roi_family="family-alpha",
                catalog_version="catalog-a",
            ),
        ],
        subject_column="participant",
        value_column="value",
        group_columns=("region_label", "effect_name"),
        metadata_columns=("session_id", "roi_family", "catalog_version"),
        group_label_column="region_label",
        effect_label_column="effect_name",
        measure="measure-alpha",
    )

    summary = result.summary_rows[0]
    assert summary.group_label == "region-alpha"
    assert summary.effect_label == "effect-alpha"
    assert summary.measure == "measure-alpha"
    assert summary.group_key == {"region_label": "region-alpha", "effect_name": "effect-alpha"}
    assert summary.metadata == {
        "session_id": "session-a",
        "roi_family": "family-alpha",
        "catalog_version": "catalog-a",
    }


def test_prepared_mvpa_like_rows_are_consumed_through_generic_configuration() -> None:
    result = summarize_subject_level_inference(
        [
            {
                "participant": "participant-a",
                "distance_value": 1.0,
                "roi_label": "region-alpha",
                "condition_pair_id": "pair-alpha",
                "metric": "metric-alpha",
                "engine_name": "engine-alpha",
                "normalization_method": "normalization-alpha",
                "group_key": {"task_id": "task-alpha", "run_id": "run-a"},
            },
            {
                "participant": "participant-b",
                "distance_value": 3.0,
                "roi_label": "region-alpha",
                "condition_pair_id": "pair-alpha",
                "metric": "metric-alpha",
                "engine_name": "engine-alpha",
                "normalization_method": "normalization-alpha",
                "group_key": {"task_id": "task-alpha", "run_id": "run-b"},
            },
        ],
        subject_column="participant",
        value_column="distance_value",
        group_columns=("roi_label", "condition_pair_id", "metric", "engine_name", "normalization_method"),
        metadata_columns=("group_key",),
        group_label_column="roi_label",
        effect_label_column="condition_pair_id",
        measure_column="metric",
    )

    summary = result.summary_rows[0]
    assert result.errors == ()
    assert summary.group_label == "region-alpha"
    assert summary.effect_label == "pair-alpha"
    assert summary.measure == "metric-alpha"
    assert summary.mean == 2.0
    assert summary.metadata["group_key"] is None
    assert "mixed_metadata" in _codes(result)


def test_json_safety_tsv_safe_rows_and_passthrough_provenance() -> None:
    result = summarize_subject_level_inference(
        [
            _row("participant-a", 1.0, family="family-a", effect="effect-one"),
            _row("participant-b", 2.0, family="family-a", effect="effect-one"),
            _row("participant-c", 3.0, family="family-a", effect="effect-one"),
        ],
        subject_column="participant",
        value_column="value",
        group_columns=("family", "effect"),
        fdr_family_columns=(),
        provenance_rows=(SubjectInferenceProvenanceRow("threshold_policy", {"minimum": 2}), {"key": "exclusion_policy", "value": "none"}),
    )

    json.dumps(result.to_dict(), sort_keys=True, allow_nan=False)
    row_sets = (
        result.summary_rows,
        result.multiplicity_rows,
        result.loso_rows,
        result.missingness_rows,
        result.qc_rows,
        result.provenance_rows,
    )
    for rows in row_sets:
        for row in rows:
            tsv_row = row.to_tsv_row()
            assert tsv_row
            assert all(isinstance(value, str) for value in tsv_row.values())
            assert all("\t" not in value and "\n" not in value and "\r" not in value for value in tsv_row.values())
    assert _provenance(result)["threshold_policy"] == {"minimum": 2}
    assert _provenance(result)["exclusion_policy"] == "none"


def test_subject_inference_module_has_no_forbidden_imports_or_study_literals() -> None:
    source_path = Path(subject_inference.__file__)
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_import_roots = {
        "numpy",
        "scipy",
        "pandas",
        "sklearn",
        "nilearn",
        "rsatoolbox",
        "research_core",
        "research_neuro",
        "research_bids",
        "research_viz",
    }
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    forbidden_literals = {
        "confidential-study-marker",
        "private-task-marker",
        "private-cohort-marker",
    }

    assert not (imported_roots & forbidden_import_roots)
    assert all(literal not in source for literal in forbidden_literals)


def test_new_tests_use_neutral_subject_identifiers() -> None:
    source = Path(__file__).read_text(encoding="utf-8")

    assert "participant-a" in source
    assert re.search(r"sub-\d{3}", source) is None


@pytest.mark.parametrize("values,null", [
    ([1e-15] * 3, 0.0),
    ([1e16, 1.0, 0.0, -1e16], 0.25),
    ([1e16, 1.0, 0.0, -1e16], 1.0),
    ([0.1, 0.2, 0.3, 0.0], 0.0),
    ([1e308, -1e308, 1e308], -1e308),
])
@pytest.mark.parametrize("alternative", ["less", "greater", "two_sided"])
def test_sign_flips_include_exact_ties_after_centering(values, null, alternative):
    differences = [Fraction(str(x)) - Fraction(str(null)) for x in values]
    observed = sum(differences)
    totals = [sum(s * d for s, d in zip(signs, differences)) for signs in product((-1, 1), repeat=len(values))]
    hits = sum({
        "less": t <= observed, "greater": t >= observed, "two_sided": abs(t) >= abs(observed)
    }[alternative] for t in totals)
    result = _values(values, null_value=null, alternative=alternative)
    row = result.summary_rows[0]
    assert row.p_value == hits / len(totals)
    assert (row.signflip_exceedances, row.signflip_draws) == (hits, len(totals))
    assert row.signflip_method == "exact_meet_in_middle"
    if values[0] == 1e16:
        assert row.mean == 0.25
        assert row.t == pytest.approx((0.25 - null) / row.se, rel=1e-15, abs=0)
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("method", ["student_t_two_sided", "normal_approximation", "bootstrap"])
def test_constant_sample_retains_sign_test_only(method):
    result = _values([2.0] * 3, ci_method=method)
    row = result.summary_rows[0]
    assert row.t is row.effect_size is row.ci_low is row.ci_high is None
    assert row.sd == row.se == 0
    assert row.p_value == 0.25
    assert "zero_variance" in _codes(result)


def test_normal_limit_near_one_and_singleton_loso():
    level = math.nextafter(1.0, 0.0)
    result = _values([-1.0, 1.0], confidence_level=level, ci_method="normal_approximation")
    row = result.summary_rows[0]
    assert row.ci_high == -row.ci_low == -NormalDist().inv_cdf((1 - level) / 2)
    assert [(r.mean, r.median, r.sd, r.se) for r in result.loso_rows] == [
        (1.0, 1.0, None, None), (-1.0, -1.0, None, None),
    ]


@pytest.mark.parametrize("values", [
    [0, 2, 2, -1, 3, 7], [1e16, 1, 0, -1e16], [1e-240, 2e-240, 3e-240],
    [1e15 + i for i in (1, 2, 3, 4, 7)], [1e200, 1, 2, 3],
])
def test_loso_matches_independent_recomputation(values):
    rows = _values(values).loso_rows
    for i, row in enumerate(rows):
        rest = values[:i] + values[i + 1:]
        assert row.left_out_subject == str(i)
        assert row.mean == float(sum(map(Fraction, rest)) / len(rest))
        assert row.median == float(median(list(map(Fraction, rest))))
        assert row.sd == pytest.approx(stdev(rest), rel=1e-15, abs=0)
        assert row.se == pytest.approx(stdev(rest) / math.sqrt(len(rest)), rel=1e-15, abs=0)


def test_overflowing_sd_does_not_hide_representable_se():
    values = [1.5e308, -1.5e308, 1.0]
    result = _values(values, ci_method="normal_approximation")
    retained = result.loso_rows[2]
    assert retained.sd is None and retained.se == 1.5e308
    assert retained.status == "warning"
    assert math.isfinite(result.summary_rows[0].ci_low)
    default = _values(values).summary_rows[0]
    assert default.ci_low is default.ci_high is None
    assert default.t is not None and default.p_value == result.summary_rows[0].p_value
    pair = _values([1.5e308, -1.5e308]).summary_rows[0]
    assert pair.sd is pair.ci_low is pair.ci_high is None
    assert pair.se == 1.5e308 and pair.t == 0.0
    json.dumps(result.to_dict(), allow_nan=False)


def test_tiny_nonzero_mean_is_never_reported_as_zero():
    result = _values([0.0, Fraction.from_float(math.ulp(0.0))])
    assert result.summary_rows[0].mean is None
    assert result.qc_rows
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("option", [
    {"min_n": 1}, {"min_n": 2.5}, {"exact_max_n": 29}, {"exact_max_n": True},
    {"bootstrap_iterations": 1, "ci_method": "bootstrap"}, {"bootstrap_iterations": 1.5},
    {"sign_flip_iterations": True}, {"seed": 0.5}, {"confidence_level": float("nan")},
    {"confidence_level": 1e-50}, {"confidence_level": "0.95"}, {"null_value": "1e-500"},
    {"null_value": "1e-999999999"},
    {"expected_subjects": ["a", " a "]}, {"expected_subjects": [True]},
    {"provenance_rows": [{"key": "seed", "value": 29}]},
    {"fdr_family_columns": ["p_value"]}, {"fdr_family_columns": ["typo"]},
])
def test_invalid_settings_do_not_run(option):
    with pytest.raises(ValueError):
        _values([1, 2], **option)


@pytest.mark.parametrize("invalid", [float("inf"), True, {}, [], None, " "])
def test_unusable_subject_id_fails_group(invalid):
    result = _summarize([_row("a", 2), _row("b", 3), _row(invalid, 4)])
    assert "missing_subject" in _failed_codes(result)
    assert result.summary_rows[0].p_value is None


def test_expected_roster_is_advisory_and_preserves_identifiers():
    result = _summarize([_row("002", 2), _row("2", 3)], expected_subjects=["002", "3"])
    assert result.summary_rows[0].n == 2
    assert [(r.subject_id, r.status) for r in result.missingness_rows] == [("3", "missing"), ("2", "unexpected")]


@pytest.mark.parametrize("column", ["measure_column", "group_label_column", "effect_label_column"])
@pytest.mark.parametrize("other", [{}, {"name": "different"}, {"name": " "}])
def test_requested_labels_must_be_present_and_identical(column, other):
    result = _summarize([_row("a", 2, name="same"), _row("b", 3, **other)], **{column: "name"})
    assert result.errors and result.summary_rows[0].status == "failed"


@pytest.mark.parametrize("policy", ["fail", "mean"])
def test_invalid_duplicate_blocks_only_assigned_family(policy):
    rows = [_row(s, x, cell=c, family=f) for c, f in (("a", "X"), ("b", "X"), ("c", "Y"))
            for s, x in (("1", 1), ("2", 2))]
    rows.append(_row("1", "1e-500", cell="a", family="X"))
    result = _summarize(rows, group_columns=["cell"], metadata_columns=["family"],
                        fdr_family_columns=["family"], duplicate_subject_policy=policy)
    bad, peer, good = result.summary_rows
    assert bad.status == "failed" and bad.mean is bad.p_value is None
    assert peer.p_value == good.p_value == good.q_value == 0.5
    assert peer.q_value is None
    assert [r.family_id for r in result.multiplicity_rows] == ['{"family":"Y"}']
    assert "invalid_value" in _failed_codes(result)
    assert result.qc_rows[0].source_row_index == 6


@pytest.mark.parametrize("broken", [{}, {"cell": None}, {"cell": "a"}, {"cell": "a", "family": "Z"}])
def test_ambiguous_family_or_unassigned_input_withholds_all_adjustments(broken):
    rows = [_row(s, x, cell=c, family=f) for c, f in (("a", "X"), ("b", "Y"))
            for s, x in (("1", 1), ("2", 2))]
    result = _summarize([*rows, _row("3", 4, **broken)], group_columns=["cell"],
                        metadata_columns=["family"], fdr_family_columns=["family"])
    assert result.errors
    assert result.summary_rows[-1].p_value == 0.5
    assert all(r.q_value is None for r in result.summary_rows)
    assert not result.multiplicity_rows


def test_bootstrap_uses_equally_weighted_subject_means_in_identifier_order():
    rows = [_row("a", 1e16), _row("a", 3), _row("a", -1e16), _row("b", 2), _row("c", 8)]
    options = dict(duplicate_subject_policy="mean", ci_method="bootstrap", seed=123,
                   bootstrap_iterations=26, confidence_level=0.8, exact_max_n=0)
    result = _summarize(rows, **options)
    assert result.to_dict() == _summarize(reversed(rows), **options).to_dict()
    summary = result.summary_rows[0]
    assert summary.mean == 11 / 3
    assert (summary.ci_low, summary.ci_high) == _bootstrap_expected(
        [1, 2, 8], iterations=26, seed=123, ranks=(2, 23),
    )
    assert result.qc_rows[0].context["row_count"] == 3


def test_numeric_null_equality_and_column_precedence():
    rows = [_row("a", 1, null=-0.0, name="alpha"), _row("b", 2, null=0.0, name="alpha")]
    result = _summarize(rows, null_value_column="null", measure="default", measure_column="name")
    assert not result.errors
    row = result.summary_rows[0]
    assert row.measure == "alpha" and row.null_value == 0.0 and row.p_value == 0.5


def test_subject_and_value_must_be_distinct_fields():
    with pytest.raises(ValueError, match="subject_column"):
        summarize_subject_level_inference([_row("1", 3), _row("2", 4)], subject_column="participant",
                                          value_column="participant")


def test_caller_provenance_must_have_unique_keys():
    with pytest.raises(ValueError, match="note"):
        _values([1, 2], provenance_rows=[{"key": "note", "value": "first"}, SubjectInferenceProvenanceRow("note", "last")])


@pytest.mark.parametrize("bad", [None, _row("c", 10**500), {"participant": "c"}])
def test_invalid_input_invalidates_single_group(bad):
    result = _summarize([_row("a", 2), _row("b", 3), bad], fdr_family_columns=())
    assert result.errors
    assert result.summary_rows[0].status == "failed"
    assert not result.loso_rows and not result.multiplicity_rows
    json.dumps(result.to_dict(), allow_nan=False)


def test_invalid_duplicate_with_different_family_blocks_every_adjustment():
    rows = [_row(s, x, cell=c, family=f) for c, f in (("a", "X"), ("b", "Y"))
            for s, x in (("1", 1), ("2", 2))]
    rows.append(_row("1", None, cell="a", family="Y"))
    result = _summarize(rows, group_columns=["cell"], metadata_columns=["family"], fdr_family_columns=["family"])
    assert "invalid_family_field" in _failed_codes(result)
    assert result.summary_rows[0].status == "failed" and result.summary_rows[1].p_value == 0.5
    assert not result.multiplicity_rows


def test_unusable_group_key_withholds_global_correction():
    rows = [_row("a", 2, cell="valid"), _row("b", 3, cell="valid"), _row("c", 4, cell={})]
    result = _summarize(rows, group_columns=["cell"], fdr_family_columns=())
    assert "invalid_group_field" in _failed_codes(result)
    assert result.summary_rows[0].p_value == 0.5 and not result.multiplicity_rows


def test_default_cutoff_and_seeded_multiblock_order_independence():
    values = [1.0] * 20
    assert _values(values).summary_rows[0].p_value == 2 / 2**20
    rows = [_row(str(i), x) for i, x in enumerate(range(-9, 12))]
    options = dict(sign_flip_iterations=157, seed=77)
    first = _summarize(rows, **options)
    row = first.summary_rows[0]
    rng = random.Random(77)
    hits = 0
    for _ in range(157):
        mask = rng.getrandbits(8) | (rng.getrandbits(8) << 8) | (rng.getrandbits(5) << 16)
        total = sum(-x if mask & (1 << i) else x for i, x in enumerate(range(-9, 12)))
        hits += abs(total) >= abs(sum(range(-9, 12)))
    assert row.p_method_detail == "monte_carlo"
    assert row.signflip_exceedances == hits
    assert row.p_value == (row.signflip_exceedances + 1) / 158
    assert first.to_dict() == _summarize(reversed(rows), **options).to_dict()


def test_global_correction_requires_all_groups_including_small_groups():
    result = _summarize([_row("a", 1, cell="x"), _row("b", 2, cell="x"), _row("a", 3, cell="y")],
                        group_columns=["cell"], fdr_family_columns=())
    assert {"minimum_n_not_met", "incomplete_family"} <= _failed_codes(result)
    assert result.summary_rows[0].p_value == 0.5
    assert result.summary_rows[0].q_value is None and not result.multiplicity_rows


def test_collapsed_bootstrap_is_unavailable_without_losing_one_sided_test():
    result = _values([1, 2], ci_method="bootstrap", bootstrap_iterations=2, seed=4, alternative="greater")
    row = result.summary_rows[0]
    assert row.ci_low is row.ci_high is None
    assert row.p_value == 0.25 and "collapsed_bootstrap_interval" in _codes(result)
    usable = _values([1, 2], ci_method="bootstrap", bootstrap_iterations=2, seed=3).summary_rows[0]
    assert (usable.ci_low, usable.ci_high) == (1, 2)


def test_exact_repeat_means_do_not_create_a_false_positive():
    u = math.ulp(1.5)
    rows = [_row(str(i), Fraction.from_float(x)) for i in range(18)
            for x in ([1.5 + u] * 2 if i < 6 else [1.5, 1.5 - u])]
    result = _summarize(rows, duplicate_subject_policy="mean", null_value=1.5, fdr_family_columns=())
    row = result.summary_rows[0]
    assert row.p_value == row.q_value == 1
    assert row.t == row.effect_size == 0
    assert row.sd == pytest.approx(u * math.sqrt(9 / 17), abs=0, rel=1e-15)


def test_unequal_repeats_are_exact_for_inference_and_loso():
    u = math.ulp(1.5)
    rows = [_row("a", 1.5 + u), _row("b", 1.5 - u), _row("b", 1.5),
            _row("c", 1.5 - u), _row("c", 1.5), _row("c", 1.5 - u)]
    result = _summarize(
        [{**row, "value": Fraction.from_float(row["value"])} for row in rows],
        duplicate_subject_policy="mean", null_value=1.5,
    )
    row = result.summary_rows[0]
    expected = [Fraction(1), Fraction(-1, 2), Fraction(-2, 3)]
    assert row.t == pytest.approx(float(sum(expected) / 3) / (stdev(expected) / math.sqrt(3)))
    assert result.loso_rows[0].sd == pytest.approx(u / (6 * math.sqrt(2)), abs=0, rel=1e-15)
    assert result.loso_rows[0].mean == 1.5 - u


@pytest.mark.parametrize("a,b", [(1, 1.0), (0.0, -0.0)])
def test_participant_aliases_cannot_increase_sample_size(a, b):
    result = _summarize([_row(a, 1), _row(b, 2)])
    assert "duplicate_subject" in _failed_codes(result)
    with pytest.raises(ValueError, match="duplicate"):
        _values([1, 2], expected_subjects=[a, b])


def test_large_integer_labels_remain_distinct():
    result = _summarize([_row(2**60, 1), _row(2**60 + 1, 2)])
    assert [r.left_out_subject for r in result.loso_rows] == [str(2**60), str(2**60 + 1)]


def test_text_and_numeric_identity_columns_cannot_mix():
    with pytest.raises(ValueError, match="participant"):
        _summarize([_row(1.0, 1), _row("1.0", 2)])
    with pytest.raises(ValueError, match="participant"):
        _values([1, 2], expected_subjects=[0, 1])
    rows = [_row("a", 1, cell=1), _row("b", 2, cell="1")]
    with pytest.raises(ValueError, match="cell"):
        _summarize(rows, group_columns=["cell"])
    with pytest.raises(ValueError, match="cell"):
        _summarize(rows, metadata_columns=["cell"], fdr_family_columns=["cell"])


@pytest.mark.parametrize("label", ["a\tb", "a\nb", "a\rb"])
def test_tsv_unsafe_identity_is_rejected(label):
    assert "missing_subject" in _failed_codes(_summarize([_row(label, 2), _row("b", 3)]))


def test_group_and_family_identifiers_are_canonical_before_comparison():
    rows = [_row("a", 1, cell=1, family=" X "), _row("b", 2, cell=1.0, family="X"),
            _row("a", 1, cell=2, family=" X "), _row("b", -1, cell=2, family=" X ")]
    result = _summarize(rows, group_columns=["cell"], metadata_columns=["family"], fdr_family_columns=["family"])
    assert not result.errors
    assert result.summary_rows[0].group_key == {"cell": 1}
    assert [r.family_size for r in result.multiplicity_rows] == [2, 2]
    assert [r.q_value for r in result.summary_rows] == [1.0, 1.0]


@pytest.mark.parametrize("role", ["group_label", "effect_label", "measure"])
@pytest.mark.parametrize("source", ["metadata_columns", "group_columns"])
def test_ambiguous_family_source_is_rejected(role, source):
    rows = [_row("a", 1, units="ms", **{role: "alpha"}), _row("b", 2, units="ms", **{role: "alpha"})]
    with pytest.raises(ValueError, match=role):
        _summarize(rows, fdr_family_columns=[role], **{source: [role], role + "_column": "units"})
    result = _summarize(rows, fdr_family_columns=[role], **{source: [role], role + "_column": role})
    assert result.multiplicity_rows[0].family_key == {role: "alpha"}


def test_mapping_provenance_cannot_be_misread_as_iterable_keys():
    with pytest.raises(ValueError, match="provenance"):
        _values([1, 2], provenance_rows={"key": "seed", "value": 101})


@pytest.mark.parametrize("record", [
    "note", {"key": "a"}, {"value": 1}, {"key": "a", "value": 1, "reference": "x"},
])
def test_provenance_records_require_an_explicit_key_and_value(record):
    with pytest.raises(ValueError, match="provenance"):
        _values([1, 2], provenance_rows=[record])


@pytest.mark.parametrize("field", ["key", "source"])
@pytest.mark.parametrize("bad", [None, 3, "", "a\tb", "a\rb", "a\nb"])
def test_provenance_names_must_be_unambiguous_tsv_text(field, bad):
    record = {"key": "note", "value": 1, "source": "input", field: bad}
    with pytest.raises(ValueError, match=field):
        SubjectInferenceProvenanceRow(**record)
    with pytest.raises(ValueError, match=field):
        _values([1, 2], provenance_rows=[record, {"key": "a b", "value": 2}])


def test_provenance_retains_nested_details_and_counts_rows_before_group_checks():
    details = {"reference": "x", "score": 1}
    result = _summarize([_row("a", 1, units="ms"), _row("b", 2, units=" ")], measure_column="units",
                        provenance_rows=[{"key": "note", "value": details, "source": "input"}])
    assert "invalid_label" in _failed_codes(result)
    counts = _provenance(result)
    assert counts["valid_row_count"] == 2 and counts["invalid_row_count"] == 0
    assert counts["note"] == details
    assert json.loads(result.provenance_rows[-1].to_tsv_row()["value"]) == details


def test_numeric_scalar_validation_precedes_stringification():
    np = pytest.importorskip("numpy")
    rows = [_row("a", 1, family=np.float32("nan")), _row("b", 2, family=np.float32("nan"))]
    result = _summarize(rows, metadata_columns=["family"], fdr_family_columns=["family"])
    assert "invalid_family_field" in _failed_codes(result) and not result.multiplicity_rows
    for value in (np.bool_(True), np.complex128(1), np.complex64(1 + 1j)):
        assert "invalid_value" in _failed_codes(_values([1, value]))
    assert _values([np.int64(1), np.float32(2)]).summary_rows[0].mean == 1.5


def test_implicit_group_labels_can_use_their_own_family_key():
    rows = [_row("a", 1, group_label="X", effect_label="A"), _row("b", 2, group_label="X", effect_label="A")]
    fields = ("group_label", "effect_label")
    result = _summarize(rows, group_columns=fields, fdr_family_columns=fields)
    assert result.multiplicity_rows[0].family_key == {"group_label": "X", "effect_label": "A"}


def test_bootstrap_preserves_exact_participant_averages_through_resampling():
    rows = [_row("a", 1e16), _row("a", 1e16 + 2), _row("b", -1e16)]
    row = _summarize(rows, duplicate_subject_policy="mean", ci_method="bootstrap",
                     bootstrap_iterations=10, seed=4).summary_rows[0]
    # Seed 4 draws eight mixed pairs and two copies of (a, a).
    assert row.mean == row.median == row.ci_low == 0.5
    assert row.ci_high == 1e16


def test_projection_snapshots_mutable_input_and_preserves_missing_keys():
    def rows():
        row = _row("a", 1, name="x")
        yield row
        row.update(participant="b", value=2)
        yield row
        row.clear()

    result = _summarize(rows(), measure_column="name")
    assert result.summary_rows[0].mean == 1.5
    assert result.summary_rows[0].measure == "x"


@pytest.mark.parametrize("first, expected", [("0.3", 30), ("0.4", 26)])
@pytest.mark.parametrize("scale", [1, 10])
def test_decimal_sign_flip_ties_match_independent_enumeration(first, expected, scale):
    exact = [scale * Fraction(x) for x in (first, "-0.1", "0.8", "0.4", "0.2", "-0.3", "0.5", "0.6", "0.1")]
    observed = abs(sum(exact))
    hits = sum(abs(sum(s * x for s, x in zip(signs, exact))) >= observed
               for signs in product((-1, 1), repeat=len(exact)))
    assert hits == expected
    row = _values(list(map(float, exact))).summary_rows[0]
    assert (row.signflip_exceedances, row.signflip_draws, row.p_value) == (hits, 512, hits / 512)
    binary = list(map(Fraction.from_float, map(float, exact)))
    observed = abs(sum(binary))
    binary_hits = sum(abs(sum(s * x for s, x in zip(signs, binary))) >= observed
                      for signs in product((-1, 1), repeat=len(binary)))
    assert binary_hits == ({"0.3": 26, "0.4": 20}[first] if scale == 1 else expected)
    assert _values(binary).summary_rows[0].signflip_exceedances == binary_hits


def test_default_subject_mean_interval_uses_student_t():
    result = _values([1, 2, 3, 4, 5], alternative="greater")
    row = result.summary_rows[0]
    assert row.ci_method == "student_t_two_sided"
    assert row.df == 4 and row.confidence_level == 0.95
    assert (row.ci_low, row.ci_high) == pytest.approx((1.036756838522439, 4.963243161477561), abs=1e-10)
    assert row.p_value == 1 / 32
    assert _provenance(result)["ci_method"] == row.ci_method
    assert _provenance(result)["ci_assumptions"]
    assert _provenance(result)["signflip_input_policy"] == (
        "shortest_roundtrip_decimal_for_floats_exact_decimal_and_rational_v1"
    )


def test_exact_decimal_null_and_repeats_are_parsed_before_centering():
    from decimal import Decimal

    rows = [_row("a", "1.00000000000000000001", null=1.0),
            _row("a", Decimal("1.00000000000000000003"), null=Decimal("1.00")),
            _row("b", Fraction("0.99999999999999999999"), null="1"),
            _row("c", 1.0, null=Fraction(1))]
    result = _summarize(rows, null_value_column="null", duplicate_subject_policy="mean")
    row = result.summary_rows[0]
    assert not result.errors
    assert row.percent_positive == 100 / 3
    assert row.signflip_exceedances == 8
    assert row.sd == pytest.approx(math.sqrt(7 / 3) * 1e-20, rel=1e-15, abs=0)


def test_exact_null_is_recoverable_from_result_and_provenance():
    null = Fraction("1.00000000000000000001")
    result = _values([1.0, "1.00000000000000000002"], null_value=null)
    row = result.summary_rows[0]
    assert row.null_value == 1.0 and row.signflip_exceedances == 4
    assert Fraction(row.to_tsv_row()["null_value_ratio"]) == null
    assert Fraction(_provenance(result)["null_value_ratio"]) == null
    result = _summarize([_row("a", 1, null=null), _row("b", 2, null=str(1))], null_value_column="null")
    assert "nonconstant_null_value" in _failed_codes(result)
    qc_row = next(row for row in result.qc_rows if row.code == "nonconstant_null_value")
    assert list(map(Fraction, qc_row.context["null_value_ratios"])) == [Fraction(1), null]


@pytest.mark.parametrize("values", [[-1, 1], [-1, 0, 1]])
@pytest.mark.parametrize("level", [2**-53, 0.8, 0.99, math.nextafter(1.0, 0.0)])
def test_student_intervals_match_cauchy_and_df_two_analytic_quantiles(values, level):
    row = _values(values, confidence_level=level).summary_rows[0]
    if len(values) == 2:
        expected = (math.tan(math.pi * level / 2) if level <= 0.5
                    else 1 / math.tan(math.pi * (1 - level) / 2))
    else:
        expected = math.sqrt(2) * level / math.sqrt((1 - level) * (1 + level))
    assert row.ci_high == pytest.approx(expected * row.se, rel=1e-12, abs=0)
    assert row.ci_low == -row.ci_high


def test_student_interval_with_large_sample_and_nondefault_confidence():
    row = _values([-1, 1] * 1000, confidence_level=0.9, sign_flip_iterations=5).summary_rows[0]
    # SciPy 1.18.1 t.isf(0.05, 1999).
    assert row.ci_high / row.se == pytest.approx(1.6456162481872627, rel=1e-10)
    assert row.ci_low == -row.ci_high and row.df == 1999


def test_declared_signflip_family_and_equal_subject_weight():
    subjects = [f"participant-{i}" for i in range(9)]
    groups = [{"condition": name} for name in ("A", "B", "C")]
    rows = []
    tails = []
    for index, group in enumerate(groups):
        values = [-1] * index + [1] * (9 - index)
        observed = abs(sum(values))
        tails.append(sum(
            abs(sum(s * v for s, v in zip(signs, values))) >= observed
            for signs in product((-1, 1), repeat=9)
        ))
        for subject, value in zip(subjects, values):
            rows.append(_row(subject, value, **group))
    assert tails == [2, 20, 92]
    options = dict(expected_subjects=subjects, missing_unit_policy="strict", group_columns=["condition"],
                   fdr_family_columns=[], planned_groups=groups)
    # Two comparable readings average to the original first participant's value.
    rows[0]["value"] = 0
    rows.append(_row(subjects[0], 2, **groups[0]))
    rejected = _summarize(rows, **options)
    assert rejected.summary_rows[0].p_value is None and not rejected.multiplicity_rows
    result = _summarize(rows, duplicate_subject_policy="mean", **options)
    assert [row.signflip_exceedances for row in result.summary_rows] == tails
    assert [row.q_value for row in result.summary_rows] == [3 / 256, 15 / 256, 23 / 128]
    assert all(row.n == 9 and row.signflip_draws == 512 for row in result.summary_rows)
    assert _provenance(result)["planned_group_count"] == 3
    assert _provenance(result)["missing_unit_policy"] == "strict"


def test_declared_families_distinguish_units_group_substitutions_and_absence():
    plan = [dict(family=f, condition=c) for f, c in [("F", "a"), ("F", "b"), ("G", "a"),
                                                       ("H", "a"), ("I", "a")]]
    rows = [_row(person, i + 1, family=f, condition=c)
            for f, c, people in [("F", "a", "xy"), ("F", "c", "xy"), ("G", "a", "xy"), ("I", "a", "xz")]
            for i, person in enumerate(people)]
    options = dict(group_columns=["family", "condition"], fdr_family_columns=["family"],
                   expected_subjects=["x", "y"], missing_unit_policy="strict", planned_groups=plan)
    result = _summarize(rows, **options)
    keyed = {(r.group_label, r.effect_label): (r.p_value, r.q_value) for r in result.summary_rows}
    assert keyed == {("F", "a"): (.5, None), ("F", "c"): (None, None), ("G", "a"): (.5, .5),
                     ("I", "a"): (None, None)}
    assert {(r.group_label, r.effect_label) for r in result.loso_rows} == {("F", "a"), ("G", "a")}
    assert {r.group_key["family"] for r in result.qc_rows if r.code == "missing_planned_group"} == {"F", "H"}
    assert "participant_roster_mismatch" in _failed_codes(result)
    ambiguous = _summarize([*rows, _row("x", 1)], **options)
    assert "unassigned_family" in _failed_codes(ambiguous) and not ambiguous.multiplicity_rows
    empty = _summarize([], **options)
    assert len([r for r in empty.qc_rows if r.code == "missing_planned_group"]) == len(plan)
    assert "empty_input" in _failed_codes(empty)


@pytest.mark.parametrize("settings", [
    {"missing_unit_policy": []}, {"missing_unit_policy": "omit"},
    *({"missing_unit_policy": "strict", "expected_subjects": roster}
      for roster in (None, [], {"x": 1}, bytearray(b"ab"), ["x", " x "], [True])),
    {"planned_groups": [{"condition": "A"}], "fdr_family_columns": None},
    {"planned_groups": [{}], "fdr_family_columns": ["measure"]},
    *({"planned_groups": plan} for plan in ([], {}, "A", 1, [1], [{"extra": 1}], [{"condition": False}],
                                            [{"condition": 1}, {"condition": 1.0}],
                                            [{"condition": 1}, {"condition": "1"}])),
    {"provenance_rows": [{"key": "missing_unit_policy", "value": "strict"}]},
])
def test_invalid_roster_declarations(settings):
    options = {"group_columns": ["condition"], "fdr_family_columns": [], **settings}
    with pytest.raises(ValueError):
        _summarize([], **options)


def test_subject_roster_policy_and_plan_are_independent():
    rows = [_row("x", 1), _row("z", 2)]
    legacy = _summarize(rows, expected_subjects=["x", "y"])
    assert legacy.summary_rows[0].p_value == .5 and "missing_unit_policy" not in _provenance(legacy)
    strict = _summarize(rows, expected_subjects=["x", "y"], missing_unit_policy="strict")
    assert strict.summary_rows[0].mean is None and not strict.loso_rows
    planned = _summarize(rows, expected_subjects=["x", "y"], planned_groups=[{}], fdr_family_columns=[])
    assert planned.summary_rows[0].q_value == .5 and _provenance(planned)["missing_unit_policy"] == "report"
