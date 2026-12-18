"""Whole-unit allocation for holdouts and training folds."""

from __future__ import annotations

import random
from collections.abc import Iterable
from itertools import chain, islice, zip_longest


def _binary_profiles(units: Iterable[str], labels: Iterable[str]) -> dict[str | None, list[str]]:
    """Group IDs by their sole class, using None for units containing both."""
    classes = set()
    profile: dict[str, str | None] = {}
    for unit, label in zip_longest(units, labels):
        if unit is None or label is None:
            raise ValueError("Unit IDs and labels must have equal length.")
        classes.add(label)
        if len(classes) > 2:
            raise ValueError("Binary allocation requires exactly two classes.")
        if profile.setdefault(unit, label) != label:
            profile[unit] = None
    if len(classes) != 2:
        raise ValueError("Binary allocation requires exactly two classes.")

    # First ID orders the profiles independently of row order and class names.
    profiles: dict[str | None, list[str]] = {}
    for unit in sorted(profile):
        profiles.setdefault(profile[unit], []).append(unit)
    return profiles


def grouped_folds(
    units: Iterable[str],
    labels: Iterable[str] | None = None,
    *,
    folds: int,
    seed: int,
) -> dict[str, int]:
    """Assign validated training units to one-based validation folds."""
    if type(folds) is not int or folds < 2:
        raise ValueError("Set folds to an integer of at least 2.")

    if labels is None:
        blocks = [sorted(set(units))]
    else:
        profiles = _binary_profiles(units, labels)
        mixed = profiles.pop(None, [])
        pure = iter(profiles.values())
        blocks = [next(pure, []), mixed, next(pure, [])]

    total = sum(map(len, blocks))
    if folds > total:
        raise ValueError(f"Requested {folds} folds but only {total} distinct training units are available.")
    if labels is not None:
        left, mixed, right = blocks
        support = min(len(left), len(right)) + len(mixed)
        if support < folds:
            raise ValueError(f"Requested {folds} folds but one class occurs in only {support} training units.")

    # Placing mixed units in the middle makes each class's block contiguous.
    # One continuous cycle balances each profile and the overall unit count.
    rng = random.Random(seed)
    for block in blocks:
        rng.shuffle(block)
    return {unit: 1 + index % folds for index, unit in enumerate(chain.from_iterable(blocks))}


def _allocation(
    profiles: dict[str | None, list[str]], total: int, test: int, rng: random.Random
) -> dict[str | None, int]:
    error = (
        "Cannot retain both classes in training and test at this group count. "
        "Check class coverage across units and the test fraction."
    )
    lower, upper, counts = {}, {}, {}
    for key, ids in profiles.items():
        n = len(ids)
        # Neither side can consist entirely of one pure profile.
        lower[key] = 0 if key is None else max(0, n - (total - test) + 1)
        upper[key] = n if key is None else min(n, test - 1)
        if lower[key] > upper[key]:
            raise ValueError(error)
        counts[key] = min(upper[key], max(lower[key], test * n // total))
    if not sum(lower.values()) <= test <= sum(upper.values()):
        raise ValueError(error)

    # For squared error from proportional quotas, adding a unit costs least
    # at the largest deficit. Removing one costs least at the largest excess.
    order = list(profiles)
    rng.shuffle(order)
    delta = test - sum(counts.values())
    step, limit = (1, upper) if delta > 0 else (-1, lower)
    for _ in range(abs(delta)):
        eligible = (key for key in order if counts[key] != limit[key])
        best = max(eligible, key=lambda k: step * (test * len(profiles[k]) - total * counts[k]))
        counts[best] += step
    return counts


def grouped_holdout(
    units: Iterable[str],
    labels: Iterable[str] | None = None,
    *,
    test_fraction: float,
    seed: int,
) -> set[str]:
    """Select whole test units from validated IDs and optional binary labels."""
    profiles = {None: sorted(set(units))} if labels is None else _binary_profiles(units, labels)
    return _select_groups(profiles, test_fraction, seed)


def _select_groups(profiles: dict[str | None, list[str]], test_fraction: float, seed: int) -> set[str]:
    """Shuffle disposable profile lists and select the requested units."""
    total = sum(map(len, profiles.values()))
    if total < 2:
        raise ValueError("Holdout requires at least two distinct units.")
    test = max(1, min(total - 1, round(test_fraction * total)))
    rng = random.Random(seed)
    counts = _allocation(profiles, total, test, rng)
    selected = set()
    for key, ids in profiles.items():
        rng.shuffle(ids)
        selected.update(islice(ids, counts[key]))
    return selected
