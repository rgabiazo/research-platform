from __future__ import annotations

from decimal import Decimal

import pytest

from research_platform.analysis.mvpa import (
    CONDITION_ID_COLUMN,
    CV_UNIT_COLUMN,
    PATTERN_ID_COLUMN,
    DistanceEstimate,
    NoiseNormalization,
    PatternDataset,
    PatternObservation,
    pattern_dataset_from_rows,
)


def test_pattern_dataset_from_rows_builds_dataset_and_requested_context() -> None:
    rows = [
        {
            PATTERN_ID_COLUMN: "p1",
            CONDITION_ID_COLUMN: "face",
            CV_UNIT_COLUMN: "run-1",
            "f1": "1.5",
            "f2": 2,
            "subject_id": "sub-01",
            "ignored": "not-carried",
        },
        {
            PATTERN_ID_COLUMN: "p2",
            CONDITION_ID_COLUMN: "house",
            CV_UNIT_COLUMN: "run-1",
            "f1": "3.25",
            "f2": 4,
            "subject_id": "sub-01",
            "ignored": "not-carried",
        },
    ]

    dataset = pattern_dataset_from_rows(rows, feature_columns=["f1", "f2"], context_columns=["subject_id"])

    assert dataset.feature_names == ("f1", "f2")
    assert len(dataset.observations) == 2
    assert dataset.observations[0].features == (1.5, 2.0)
    assert dataset.observations[0].context == {"subject_id": "sub-01"}
    assert dataset.observations[1].condition_id == "house"


def test_pattern_dataset_from_rows_omits_context_when_not_requested() -> None:
    dataset = pattern_dataset_from_rows(
        [
            {
                PATTERN_ID_COLUMN: "p1",
                CONDITION_ID_COLUMN: "face",
                CV_UNIT_COLUMN: "run-1",
                "f1": 1,
                "subject_id": "sub-01",
            }
        ],
        feature_columns=["f1"],
    )

    assert dataset.observations[0].context == {}


def test_missing_required_columns_fail() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        pattern_dataset_from_rows(
            [
                {
                    PATTERN_ID_COLUMN: "p1",
                    CONDITION_ID_COLUMN: "face",
                    "f1": 1,
                }
            ],
            feature_columns=["f1"],
        )


def test_missing_feature_columns_fail() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        pattern_dataset_from_rows(
            [
                {
                    PATTERN_ID_COLUMN: "p1",
                    CONDITION_ID_COLUMN: "face",
                    CV_UNIT_COLUMN: "run-1",
                    "f1": 1,
                }
            ],
            feature_columns=["f1", "f2"],
        )


@pytest.mark.parametrize("bad_value", ["not-numeric", "nan", "inf", "-inf", float("nan"), float("inf")])
def test_nonnumeric_nan_inf_and_nonfinite_feature_values_fail(bad_value: object) -> None:
    with pytest.raises(ValueError, match="numeric and finite"):
        pattern_dataset_from_rows(
            [
                {
                    PATTERN_ID_COLUMN: "p1",
                    CONDITION_ID_COLUMN: "face",
                    CV_UNIT_COLUMN: "run-1",
                    "f1": bad_value,
                }
            ],
            feature_columns=["f1"],
        )


@pytest.mark.parametrize("column", [PATTERN_ID_COLUMN, CONDITION_ID_COLUMN, CV_UNIT_COLUMN])
@pytest.mark.parametrize("value", [None, True, 1.0, " ", " a"])
def test_pattern_labels_require_trimmed_text(column, value) -> None:
    labels = {"pattern_id": "p", "condition_id": "a", "cv_unit": "1"}
    labels[column] = value
    with pytest.raises(ValueError, match=column):
        PatternObservation(**labels, features=[1])
    with pytest.raises(ValueError, match=column):
        pattern_dataset_from_rows([{**labels, "f": 1}], ["f"])


@pytest.mark.parametrize(("condition", "unit"), [("a", "1"), ("a", "2"), ("b", "1")])
def test_pattern_identity_is_unique_across_the_dataset(condition, unit) -> None:
    observations = [PatternObservation("p", "a", "1", [1]), PatternObservation("p", condition, unit, [2])]
    with pytest.raises(ValueError, match="pattern_id"):
        PatternDataset(observations, ["f"])


def test_row_conversion_preserves_distinct_repeats_and_rejects_copies() -> None:
    row = {"pattern_id": "01", "condition_id": "a", "cv_unit": "1", "f": 1}
    dataset = pattern_dataset_from_rows([row, {**row, "pattern_id": "1"}], ["f"])
    assert [obs.pattern_id for obs in dataset.observations] == ["01", "1"]
    with pytest.raises(ValueError, match="pattern_id"):
        pattern_dataset_from_rows([row, row], ["f"])


@pytest.mark.parametrize("name", [PATTERN_ID_COLUMN, CONDITION_ID_COLUMN, CV_UNIT_COLUMN])
def test_numeric_looking_identity_columns_cannot_be_predictors(name) -> None:
    row = {"pattern_id": "1", "condition_id": "2", "cv_unit": "3"}
    with pytest.raises(ValueError, match=name):
        pattern_dataset_from_rows([row], [name])


@pytest.mark.parametrize("names", ["f", [None], [1], [" f"], [""]])
def test_feature_names_require_an_ordered_sequence_of_labels(names) -> None:
    with pytest.raises(ValueError, match="feature_names"):
        PatternDataset([PatternObservation("p", "a", "1", [1])], names)
    with pytest.raises(ValueError, match="feature_columns"):
        pattern_dataset_from_rows([{"pattern_id": "p", "condition_id": "a", "cv_unit": "1", "f": 1}], names)


def _check_invalid_feature(value) -> None:
    with pytest.raises(ValueError, match="features"):
        PatternObservation("p", "a", "1", [value])
    with pytest.raises(ValueError, match="column 'f'.*row 1"):
        pattern_dataset_from_rows([{"pattern_id": "p", "condition_id": "a", "cv_unit": "1", "f": value}], ["f"])


@pytest.mark.parametrize("value", [True, "1e-700", Decimal("-1e-700"), "1e700", 10**500, 1j])
def test_pattern_feature_conversion_rejects_loss_of_range_or_type(value) -> None:
    _check_invalid_feature(value)


def test_numpy_pattern_scalars_must_be_real_numbers() -> None:
    np = pytest.importorskip("numpy")
    for value in (np.bool_(True), np.complex128(1j), np.timedelta64(2, "ns"), np.datetime64(1, "ns")):
        _check_invalid_feature(value)
    assert PatternObservation("p", "a", "1", [np.float32(1.25), "-0e-700"]).features == (1.25, 0.0)


@pytest.mark.parametrize("count", [True, 1.0, -1, "2", float("nan")])
def test_estimate_requires_a_nonnegative_integer_cv_count_when_supplied(count) -> None:
    with pytest.raises(ValueError, match="cv_unit_count"):
        DistanceEstimate("a", "b", 0, "crossnobis", cv_unit_count=count)


def test_zero_and_missing_cv_counts_are_distinct() -> None:
    assert DistanceEstimate("a", "b", 0, "euclidean").cv_unit_count is None
    assert DistanceEstimate("a", "b", 0, "crossnobis", cv_unit_count=0).cv_unit_count == 0


def test_noise_normalization_phase_1a_method_labels() -> None:
    assert NoiseNormalization(method="identity").method == "identity"
    assert NoiseNormalization(method="diagonal").method == "diagonal"
    with pytest.raises(ValueError, match="Unsupported noise normalization"):
        NoiseNormalization(method="full")
