from __future__ import annotations

import math
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ._tabular import read_json, write_json


_SPLIT_NAMES = ("train", "test")


def _validate_settings(manifest: dict[str, Any]) -> None:
    if not isinstance(manifest, dict) or manifest.get("kind") != "tabular_split":
        raise ValueError("Expected a tabular_split manifest object.")
    count = manifest.get("row_count")
    if type(count) is not int or count < 2:
        raise ValueError("Split row_count must be an integer of at least two.")
    target = manifest.get("target_column")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("Split target_column must be a nonblank column name.")
    if target == "split_set":
        raise ValueError("The split_set column is reserved for split labels. Choose another target column.")
    strategy = manifest.get("split_strategy", "stratified_binary")
    if strategy not in ("random", "stratified_binary", "stratified_binned"):
        raise ValueError("Use split strategy random, stratified_binary, or stratified_binned.")
    if "seed" in manifest and type(manifest["seed"]) is not int:
        raise ValueError("Split seed must be an integer.")
    if "test_fraction" in manifest:
        fraction = manifest["test_fraction"]
        if type(fraction) not in (int, float) or not 0 < fraction < 1:
            raise ValueError("Split test_fraction must be a number strictly between 0 and 1.")
    if "stratify_bin_count" in manifest or strategy == "stratified_binned":
        bins = manifest.get("stratify_bin_count")
        if type(bins) is not int or bins < 2:
            raise ValueError("Split stratify_bin_count must be an integer of at least two.")
        if strategy == "stratified_binned" and bins * 2 > count:
            raise ValueError("Each split bin needs at least two rows. Reduce stratify_bin_count or use random.")


def _validate_targets(rows: list[dict[str, str]], target_column: str, *, binned: bool) -> None:
    for number, row in enumerate(rows, start=1):
        value = row.get(target_column) if isinstance(row, dict) else None
        if value is None or not str(value).strip():
            raise ValueError(f"Split target is missing or blank at row {number}. Check the target column.")
        if binned:
            try:
                finite = math.isfinite(float(value))
            except (TypeError, ValueError, OverflowError):
                finite = False
            if not finite:
                raise ValueError(f"Binned split target must be a finite number at row {number}.")


def create_split_manifest(
    *,
    rows: list[dict[str, str]],
    target_column: str,
    table_path: str | Path,
    test_fraction: float,
    seed: int,
    split_strategy: str = "stratified_binary",
    stratify_bin_count: int = 5,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "kind": "tabular_split",
        "table_path": str(Path(table_path)),
        "target_column": target_column,
        "row_count": len(rows),
        "seed": seed,
        "test_fraction": test_fraction,
        "split_strategy": split_strategy,
        "stratify_bin_count": stratify_bin_count,
    }
    _validate_settings(manifest)
    _validate_targets(rows, target_column, binned=split_strategy == "stratified_binned")
    if split_strategy != "stratified_binned":
        del manifest["stratify_bin_count"]

    randomizer = random.Random(seed)
    split_groups: dict[str | int, list[int]] = {}
    for index, stratum in _row_strata(rows, manifest):
        split_groups.setdefault(stratum, []).append(index)

    train_rows: list[int] = []
    test_rows: list[int] = []
    for indices in split_groups.values():
        if len(indices) < 2:
            raise ValueError("Each split stratum needs at least two rows. Add rows or choose random splitting.")
        randomizer.shuffle(indices)
        group_test_count = min(len(indices) - 1, max(1, round(len(indices) * test_fraction)))
        test_rows.extend(indices[:group_test_count])
        train_rows.extend(indices[group_test_count:])

    train_rows.sort()
    test_rows.sort()
    manifest.update(train_rows=train_rows, test_rows=test_rows)
    _validate_split(manifest)
    return manifest


def _row_strata(rows: list[dict[str, str]], manifest: dict[str, Any]) -> Iterator[tuple[int, str | int]]:
    """Use the same stratum and row order when creating and checking a split."""

    target = manifest["target_column"]
    strategy = manifest.get("split_strategy", "stratified_binary")
    if strategy == "random":
        for index in range(len(rows)):
            yield index, 0
    elif strategy == "stratified_binary":
        classes: set[str] = set()
        for index, row in enumerate(rows):
            label = str(row[target])
            classes.add(label)
            if len(classes) > 2:
                raise ValueError("Binary splitting requires exactly two distinct target values.")
            yield index, label
        if len(classes) != 2:
            raise ValueError("Binary splitting requires exactly two distinct target values.")
    else:
        bins = manifest["stratify_bin_count"]
        ordered = sorted(range(len(rows)), key=lambda index: float(rows[index][target]))
        for rank, index in enumerate(ordered):
            yield index, rank * bins // len(rows)


def write_split_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    _validate_split(manifest)
    return write_json(path, manifest)


def load_split_manifest(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    rows: list[dict[str, str]] | None = None,
    target_column: str | None = None,
) -> dict[str, Any]:
    """Load a checked partition. Supply rows and target_column together to check a table."""

    manifest = read_json(path, expected_sha256=expected_sha256)
    _validate_split(manifest, rows=rows, target_column=target_column)
    manifest.setdefault("split_strategy", "stratified_binary")
    return manifest


def split_membership(
    split_manifest: dict[str, Any],
    *,
    rows: list[dict[str, str]] | None = None,
    target_column: str | None = None,
) -> dict[int, str]:
    """Validate a complete partition, optionally against rows and their target column."""

    _validate_split(split_manifest, rows=rows, target_column=target_column)
    return {index: name for name in _SPLIT_NAMES for index in split_manifest[f"{name}_rows"]}


def _validate_split(
    split_manifest: dict[str, Any],
    *,
    rows: list[dict[str, str]] | None = None,
    target_column: str | None = None,
) -> Iterator[str]:
    """Check the full partition immediately and return labels in table order."""

    _validate_settings(split_manifest)
    count = split_manifest["row_count"]
    if rows is not None and count != len(rows):
        raise ValueError("Split row_count differs from the input table. Recreate the split for this table.")
    if (rows is not None or target_column is not None) and target_column != split_manifest["target_column"]:
        raise ValueError("Split target_column must match the requested or planned target column.")

    for name in _SPLIT_NAMES:
        indices = split_manifest.get(f"{name}_rows")
        if not isinstance(indices, list) or not indices:
            raise ValueError(f"Split {name}_rows must be a nonempty list of row indices.")
    if len(split_manifest["train_rows"]) + len(split_manifest["test_rows"]) != count:
        raise ValueError("Split train_rows and test_rows must cover every row exactly once.")

    # Allocate only after bounding row_count by the two supplied lists.
    membership = bytearray(count)
    for code, name in enumerate(_SPLIT_NAMES, start=1):
        for index in split_manifest[f"{name}_rows"]:
            if type(index) is not int or not 0 <= index < count:
                raise ValueError(f"Split {name}_rows requires integer indices from zero through row_count minus one.")
            if membership[index]:
                raise ValueError("Split rows must be unique within and across train and test sets.")
            membership[index] = code

    if rows is not None:
        strategy = split_manifest.get("split_strategy", "stratified_binary")
        target = split_manifest["target_column"]
        _validate_targets(rows, target, binned=strategy == "stratified_binned")
        if strategy != "random":
            strata: dict[int, set[str | int]] = {1: set(), 2: set()}
            for index, stratum in _row_strata(rows, split_manifest):
                strata[membership[index]].add(stratum)
            if strata[1] != strata[2]:
                raise ValueError("Each split stratum must occur in both train and test. Recreate the split.")
    return (_SPLIT_NAMES[code - 1] for code in membership)
