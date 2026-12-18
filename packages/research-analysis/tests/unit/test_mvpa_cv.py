from __future__ import annotations

from types import SimpleNamespace

import pytest

from research_platform.analysis.mvpa import (
    CrossValidationSpec,
    DistanceRequest,
    NativeReferenceDistanceEngine,
    NoiseNormalization,
    condition_order,
    cv_units_by_condition,
    pattern_dataset_from_rows,
    validate_cross_validation,
)


def _dataset(rows: list[dict[str, object]]):
    return pattern_dataset_from_rows(rows, feature_columns=["f1"])


@pytest.mark.parametrize("minimum", [0, True, 1.0, "2", float("nan"), None])
def test_cv_minimum_requires_a_positive_integer(minimum) -> None:
    with pytest.raises(ValueError, match="minimum_units"):
        CrossValidationSpec(minimum_units=minimum)


@pytest.mark.parametrize("flag", [0, "false", None])
def test_balance_requires_a_boolean(flag) -> None:
    with pytest.raises(ValueError, match="require_balanced_units"):
        CrossValidationSpec(require_balanced_units=flag)


@pytest.mark.parametrize("order", ["ab", [" a", "b"], [None, "b"], ["a", "a"], []])
def test_request_and_explicit_order_require_distinct_text_labels(order) -> None:
    dataset = _dataset(
        [
            {"pattern_id": "p1", "condition_id": "a", "cv_unit": "1", "f1": 1},
            {"pattern_id": "p2", "condition_id": "b", "cv_unit": "1", "f1": 2},
        ]
    )
    with pytest.raises(ValueError, match="condition_order"):
        DistanceRequest("crossnobis", condition_order=order)
    with pytest.raises(ValueError, match="condition_order"):
        condition_order(dataset, explicit_order=order)


def test_condition_order_is_first_appearance_or_explicit() -> None:
    dataset = _dataset(
        [
            {"pattern_id": "p1", "condition_id": "b", "cv_unit": "run-1", "f1": 1},
            {"pattern_id": "p2", "condition_id": "a", "cv_unit": "run-1", "f1": 2},
            {"pattern_id": "p3", "condition_id": "b", "cv_unit": "run-2", "f1": 3},
            {"pattern_id": "p4", "condition_id": "a", "cv_unit": "run-2", "f1": 4},
        ]
    )

    assert condition_order(dataset) == ("b", "a")
    assert condition_order(dataset, explicit_order=["a", "b"]) == ("a", "b")


def test_cv_unit_grouping_by_condition_is_deterministic() -> None:
    dataset = _dataset(
        [
            {"pattern_id": "p1", "condition_id": "b", "cv_unit": "run-1", "f1": 1},
            {"pattern_id": "p2", "condition_id": "a", "cv_unit": "run-1", "f1": 2},
            {"pattern_id": "p3", "condition_id": "b", "cv_unit": "run-2", "f1": 3},
            {"pattern_id": "p4", "condition_id": "a", "cv_unit": "run-2", "f1": 4},
        ]
    )

    assert cv_units_by_condition(dataset) == {
        "b": ("run-1", "run-2"),
        "a": ("run-1", "run-2"),
    }


def test_validate_cross_validation_accepts_balanced_two_condition_two_unit_data() -> None:
    dataset = _dataset(
        [
            {"pattern_id": "p1", "condition_id": "a", "cv_unit": "run-1", "f1": 1},
            {"pattern_id": "p2", "condition_id": "b", "cv_unit": "run-1", "f1": 2},
            {"pattern_id": "p3", "condition_id": "a", "cv_unit": "run-2", "f1": 3},
            {"pattern_id": "p4", "condition_id": "b", "cv_unit": "run-2", "f1": 4},
        ]
    )

    assert validate_cross_validation(dataset, CrossValidationSpec()) == ("a", "b")


def test_validate_cross_validation_rejects_fewer_than_minimum_cv_units() -> None:
    dataset = _dataset(
        [
            {"pattern_id": "p1", "condition_id": "a", "cv_unit": "run-1", "f1": 1},
            {"pattern_id": "p2", "condition_id": "b", "cv_unit": "run-1", "f1": 2},
        ]
    )

    with pytest.raises(ValueError, match="at least 2 CV units"):
        validate_cross_validation(dataset, CrossValidationSpec(minimum_units=2))


@pytest.fixture
def unbalanced_dataset():
    return _dataset(
        [
            {"pattern_id": "p1", "condition_id": "a", "cv_unit": "run-1", "f1": 2},
            {"pattern_id": "p2", "condition_id": "b", "cv_unit": "run-1", "f1": 0},
            {"pattern_id": "p3", "condition_id": "a", "cv_unit": "run-2", "f1": 1},
            {"pattern_id": "p4", "condition_id": "b", "cv_unit": "run-2", "f1": 0},
            {"pattern_id": "p5", "condition_id": "a", "cv_unit": "run-3", "f1": 42},
        ]
    )


@pytest.mark.parametrize("spec", [None, {}, SimpleNamespace(minimum_units=float("nan"), require_balanced_units=None)])
def test_cv_requires_a_validated_spec(unbalanced_dataset, spec) -> None:
    with pytest.raises(ValueError, match="CrossValidationSpec"):
        validate_cross_validation(unbalanced_dataset, spec)
    with pytest.raises(ValueError, match="CrossValidationSpec"):
        DistanceRequest("crossnobis", cross_validation=spec)


@pytest.mark.parametrize("noise", [None, {}, SimpleNamespace(method="identity")])
def test_request_requires_a_validated_noise_policy(noise) -> None:
    with pytest.raises(ValueError, match="NoiseNormalization"):
        DistanceRequest("crossnobis", noise_normalization=noise)


def test_incomplete_units_require_explicit_unbalanced_policy(unbalanced_dataset) -> None:
    with pytest.raises(ValueError, match="missing observations"):
        validate_cross_validation(unbalanced_dataset, CrossValidationSpec())
    request = DistanceRequest(
        "crossnobis",
        cross_validation=CrossValidationSpec(require_balanced_units=False),
        noise_normalization=NoiseNormalization("identity"),
    )
    (estimate,) = NativeReferenceDistanceEngine().compute_distances(unbalanced_dataset, request)
    assert estimate.cv_unit_count == 2
    assert estimate.distance == 2.0
