from __future__ import annotations

import random

import pytest

from research_platform.analysis._groups import grouped_holdout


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
