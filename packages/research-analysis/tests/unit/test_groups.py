from __future__ import annotations

import random

import pytest

from research_platform.analysis._groups import grouped_folds, grouped_holdout


@pytest.mark.parametrize("fraction,count", [(0.01, 1), (0.5, 2), (0.7, 4), (0.99, 4)])
def test_random_holdout_shuffles_exact_distinct_ids(fraction: float, count: int) -> None:
    units = ["01", "1", " 1", "1 ", "mixed"] + ["01"] * 30
    expected = sorted(set(units))
    random.Random(-23).shuffle(expected)
    held_out = grouped_holdout(reversed(units), test_fraction=fraction, seed=-23)
    assert held_out == set(expected[:count])


@pytest.mark.parametrize(
    "units,labels,reason",
    [
        ("", None, "two"),
        ("aaa", None, "two"),
        ("aa", "01", "two"),
        ("abc", "01", "length"),
        ("ab", "010", "length"),
        ("ab", "00", "two classes"),
        ("abc", "012", "two classes"),
    ],
)
def test_rejects_invalid_groups_and_labels(units: str, labels: str | None, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        grouped_holdout(units, labels, test_fraction=0.5, seed=0)


@pytest.mark.parametrize(
    "units,labels,fraction",
    [
        ("abcd", "0011", 0.25),
        ("abcd", "0011", 0.75),
        ("aabcd", "01000", 0.5),
        ("aabcd", "11000", 0.5),
    ],
)
def test_infeasible_binary_holdout_does_not_change_size(units: str, labels: str, fraction: float) -> None:
    with pytest.raises(ValueError, match="both classes"):
        grouped_holdout(units, labels, test_fraction=fraction, seed=7)


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_mixed_unit_selected_only_when_needed_or_proportional(count: int) -> None:
    units, labels = "abcdee", "001101"
    held_out = grouped_holdout(units, labels, test_fraction=count / 5, seed=23)
    assert len(held_out) == count
    assert ("e" in held_out) == (count in (1, 3))
    assert len(held_out & {"a", "b"}) == len(held_out & {"c", "d"})


def test_two_mixed_units_can_be_split_despite_unequal_row_counts() -> None:
    units = ["01", "01", "1", "1"] + ["01"] * 25
    labels = ["mixed", " mixed", " mixed", "mixed"] + ["mixed"] * 25
    held_out = grouped_holdout(units, labels, test_fraction=0.25, seed=1)
    assert held_out in ({"01"}, {"1"})
    assert held_out == grouped_holdout(units[:4], labels[:4], test_fraction=0.25, seed=1)


def test_seeded_ties_are_invariant_to_row_order_and_binary_coding() -> None:
    units = ["a", "b", "c", "d", "e", "f", "g", "g", "mixed", "mixed"]
    labels = ["mixed" if y == "0" else " mixed" for y in "0001110101"]
    pure_counts = set()
    for seed in range(12):
        held_out = grouped_holdout(iter(units), iter(labels), test_fraction=0.5, seed=seed)
        assert held_out == grouped_holdout(reversed(units), reversed(labels), test_fraction=0.5, seed=seed)
        recoded = ("A" if y == "mixed" else "Z" for y in labels)
        assert held_out == grouped_holdout(units, recoded, test_fraction=0.5, seed=seed)
        assert len(held_out) == 4
        assert len(held_out & {"g", "mixed"}) == 1
        pure_counts.add(len(held_out & {"a", "b", "c"}))
        training = set(units) - held_out
        for subset in (held_out, training):
            assert {y for unit, y in zip(units, labels) if unit in subset} == set(labels)
    assert pure_counts == {1, 2}


@pytest.mark.parametrize("folds", [True, False, 1, 0, -1, 2.0, "3"])
def test_folds_require_integer_count_at_least_two(folds: object) -> None:
    with pytest.raises(ValueError, match="folds"):
        grouped_folds("abcd", folds=folds, seed=1)


@pytest.mark.parametrize("units,labels,reason", [
    ("", None, "units"), ("aaab", None, "units"),
    ("abcd", "0001", "class"), ("aabbc", "01010", "class"),
    ("abc", "000", "two classes"), ("abc", "01", "length"),
])
def test_folds_require_training_support(units: str, labels: str | None, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        grouped_folds(units, labels, folds=3, seed=23)


def test_regression_folds_shuffle_distinct_training_ids_once() -> None:
    units = ["01", "1", "é", "e\u0301", "g", "h", "i"] + ["01"] * 20
    order = sorted(set(units))
    random.Random(-23).shuffle(order)
    expected = {unit: 1 + i % 3 for i, unit in enumerate(order)}
    assert grouped_folds(reversed(units), folds=3, seed=-23) == expected


@pytest.mark.parametrize("a,mixed,b", [
    ("de", "a", "bc"), ("abc", "", "defg"), ("", "abc", ""), ("ab", "cdef", ""), ("acde", "bf", "ghijk"),
])
def test_binary_folds_balance_profiles_and_cover_both_classes(a: str, mixed: str, b: str) -> None:
    units = a + mixed * 2 + b
    labels = "0" * (len(a) + len(mixed)) + "1" * (len(b) + len(mixed))
    assignment = grouped_folds(iter(units), iter(labels), folds=3, seed=7)
    assert set(assignment) == set(units)
    assert set(assignment.values()) == {1, 2, 3}
    assert assignment == grouped_folds(reversed(units), reversed(labels), folds=3, seed=7)
    assert assignment == grouped_folds(units + units[0] * 10, labels + labels[0] * 10, folds=3, seed=7)
    renamed = ["mixed" if y == "0" else "A" for y in labels]
    assert assignment == grouped_folds(units, renamed, folds=3, seed=7)
    for block in (a, mixed, b, a + mixed + b):
        counts = [sum(assignment[u] == f for u in block) for f in (1, 2, 3)]
        assert max(counts) - min(counts) <= 1
    for f in (1, 2, 3):
        for validation in (True, False):
            rows = zip(units, labels, strict=True)
            assert {y for u, y in rows if (assignment[u] == f) == validation} == {"0", "1"}
