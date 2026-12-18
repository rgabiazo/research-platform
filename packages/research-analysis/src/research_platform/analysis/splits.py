from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ._groups import _binary_profiles, _select_groups
from ._identity import SPLIT_VERSION, split_sha256, table_sha256, validate_binding
from ._tabular import finite_float, read_json, write_json


_SPLIT_NAMES = ("train", "test")
_UNSET: Any = object()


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
    if manifest.get("schema_version") == SPLIT_VERSION:
        objective = manifest.get("objective")
        if objective not in ("independent_rows", "new_groups"):
            raise ValueError("Choose objective independent_rows or new_groups.")
        unit = manifest.get("unit_column")
        if not isinstance(unit, str) or not unit.strip() or unit in (target, "split_set"):
            raise ValueError("Use a unit_column distinct from the target and split_set.")
        if objective == "new_groups" and strategy == "stratified_binned":
            raise ValueError("Grouped binned splitting is unsupported. Use random for grouped regression.")
        if strategy != "stratified_binned" and "stratify_bin_count" in manifest:
            raise ValueError("stratify_bin_count requires split_strategy='stratified_binned'. Omit it for other strategies.")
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


def create_split_manifest(
    *,
    rows: list[dict[str, str]],
    target_column: str,
    objective: str,
    unit_column: str,
    table_path: str | Path,
    test_fraction: float,
    seed: int,
    split_strategy: str = "stratified_binary",
    stratify_bin_count: int = _UNSET,
) -> dict[str, Any]:
    manifest, _ = _create_split(
        rows=rows, target_column=target_column, objective=objective, unit_column=unit_column,
        table_path=table_path, test_fraction=test_fraction, seed=seed,
        split_strategy=split_strategy, stratify_bin_count=stratify_bin_count,
    )
    return manifest


def _create_split(
    *, rows: list[dict[str, str]], target_column: str, objective: str, unit_column: str,
    table_path: str | Path, test_fraction: float, seed: int,
    split_strategy: str = "stratified_binary", stratify_bin_count: int = _UNSET,
) -> tuple[dict[str, Any], Iterator[str]]:
    """Return the split and its row labels together for use on this source snapshot."""

    manifest: dict[str, Any] = {
        "kind": "tabular_split",
        "schema_version": SPLIT_VERSION,
        "objective": objective,
        "unit_column": unit_column,
        "table_path": str(Path(table_path)),
        "target_column": target_column,
        "row_count": len(rows),
        "seed": seed,
        "test_fraction": test_fraction,
        "split_strategy": split_strategy,
    }
    if stratify_bin_count is not _UNSET:
        manifest["stratify_bin_count"] = stratify_bin_count
    elif split_strategy == "stratified_binned":
        manifest["stratify_bin_count"] = 5
    _validate_settings(manifest)
    membership, counts, _ = _allocate(rows, manifest)
    manifest["counts"] = counts
    for code, name in enumerate(_SPLIT_NAMES, 1):
        manifest[f"{name}_rows"] = [i for i, assigned in enumerate(membership) if assigned == code]
    manifest["table_sha256"] = table_sha256(rows)
    manifest["split_sha256"] = split_sha256(manifest)
    return manifest, _membership_labels(membership)


def _membership_labels(membership: bytearray) -> Iterator[str]:
    return (_SPLIT_NAMES[code - 1] for code in membership)


def _class_stratum(label: str) -> str:
    # JSON preserves labels with invisible Unicode while keeping stratum IDs printable.
    return "class:" + json.dumps(label, ensure_ascii=True)


def _independent_rows(
    targets: list[str], manifest: dict[str, Any],
) -> tuple[bytearray, list[str] | None]:
    """Retain the original row and stratum order, including ties in rank bins."""

    strategy = manifest["split_strategy"]
    groups: dict[str, list[int]] = {}
    strata = None
    if strategy == "stratified_binned":
        values = []
        for number, value in enumerate(targets, 1):
            try:
                values.append(finite_float(value))
            except ValueError:
                raise ValueError(f"Binned split target must be a finite number in range at row {number}.") from None
        strata = [""] * len(targets)
        bins = manifest["stratify_bin_count"]
        for rank, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
            name = f"bin-{rank * bins // len(values) + 1}"
            strata[index] = name
            groups.setdefault(name, []).append(index)
    elif strategy == "stratified_binary":
        classes = set(targets)
        if len(classes) != 2:
            raise ValueError("Binary splitting requires exactly two distinct target values.")
        names = {label: _class_stratum(label) for label in classes}
        strata = [names[label] for label in targets]
        for index, name in enumerate(strata):
            groups.setdefault(name, []).append(index)
    else:
        groups["all"] = list(range(len(targets)))

    rng = random.Random(manifest["seed"])
    membership = bytearray([1]) * len(targets)
    for indices in groups.values():
        if len(indices) < 2:
            raise ValueError("Each split stratum needs at least two rows. Add rows or choose random splitting.")
        rng.shuffle(indices)
        test = min(len(indices) - 1, max(1, round(len(indices) * manifest["test_fraction"])))
        for index in indices[:test]:
            membership[index] = 2
    return membership, strata


def _allocate(
    rows: list[dict[str, str]], manifest: dict[str, Any],
) -> tuple[bytearray, dict[str, Any], list[str] | None]:
    """Derive membership, counts and resampling strata from the declared design."""

    strategy = manifest["split_strategy"]
    grouped = manifest["objective"] == "new_groups"
    fraction, seed = manifest["test_fraction"], manifest["seed"]
    units, targets = [], []
    for number, row in enumerate(rows, 1):
        value = row.get(manifest["target_column"]) if isinstance(row, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Split target is missing or blank at row {number}. Check the target column.")
        unit = row.get(manifest["unit_column"])
        if not isinstance(unit, str) or not unit or not unit.isprintable() or unit != unit.strip():
            raise ValueError(f"Invalid unit at row {number}. Supply a text unit ID without padding or controls.")
        units.append(str.__str__(unit))
        targets.append(str.__str__(value))

    binary = strategy == "stratified_binary"
    mixed_total = mixed_test = 0
    if grouped:
        profiles = _binary_profiles(units, targets) if binary else {None: sorted(set(units))}
        held_out = _select_groups(profiles, fraction, seed)
        unit_total = sum(map(len, profiles.values()))
        unit_test = len(held_out)
        membership = bytearray(2 if unit in held_out else 1 for unit in units)
        strata = None
        if binary:
            by_unit: dict[str, str] = {}
            for label, ids in profiles.items():
                name = "mixed" if label is None else _class_stratum(label)
                for key in ids:
                    by_unit[key] = name
            strata = [by_unit[unit] for unit in units]
            mixed = profiles.get(None, [])
            mixed_total = len(mixed)
            mixed_test = sum(unit in held_out for unit in mixed)
    else:
        if len(set(units)) != len(units):
            raise ValueError("independent_rows requires unique unit IDs. Use new_groups for repeated units.")
        membership, strata = _independent_rows(targets, manifest)
        unit_total = len(units)
        unit_test = membership.count(2)

    counts: dict[str, Any] = {
        "train": {"rows": membership.count(1), "units": unit_total - unit_test},
        "test": {"rows": membership.count(2), "units": unit_test},
    }
    if binary:
        for code, name in enumerate(_SPLIT_NAMES, 1):
            classes = Counter(label for label, side in zip(targets, membership, strict=True) if side == code)
            counts[name]["class_rows"] = dict(classes)
        counts["train"]["mixed_units"] = mixed_total - mixed_test
        counts["test"]["mixed_units"] = mixed_test
    return membership, counts, strata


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
    _validate_split(manifest, rows=rows, target_column=target_column, allow_legacy=rows is None)
    manifest.setdefault("split_strategy", "stratified_binary")
    return manifest


def split_membership(
    split_manifest: dict[str, Any],
    *,
    rows: list[dict[str, str]] | None = None,
    target_column: str | None = None,
) -> dict[int, str]:
    """Validate a complete partition, optionally against rows and their target column."""

    _validate_split(split_manifest, rows=rows, target_column=target_column, allow_legacy=rows is None)
    return {index: name for name in _SPLIT_NAMES for index in split_manifest[f"{name}_rows"]}


def _partition(split_manifest: dict[str, Any]) -> bytearray:
    count = split_manifest["row_count"]
    for name in _SPLIT_NAMES:
        indices = split_manifest.get(f"{name}_rows")
        if not isinstance(indices, list) or not indices:
            raise ValueError(f"Split {name}_rows must be a nonempty list of row indices.")
    if len(split_manifest["train_rows"]) + len(split_manifest["test_rows"]) != count:
        raise ValueError("Split train_rows and test_rows must cover every row exactly once.")

    # Allocate only after bounding row_count by the two supplied lists.
    ordered = split_manifest.get("schema_version") == SPLIT_VERSION
    membership = bytearray(count)
    for code, name in enumerate(_SPLIT_NAMES, start=1):
        previous = -1
        for index in split_manifest[f"{name}_rows"]:
            if type(index) is not int or not 0 <= index < count:
                raise ValueError(f"Split {name}_rows requires integer indices from zero through row_count minus one.")
            if membership[index]:
                raise ValueError("Split rows must be unique within and across train and test sets.")
            if ordered and index < previous:
                raise ValueError("Split indices must be in source row order. Recreate the split.")
            previous = index
            membership[index] = code
    return membership


def _check_counts(manifest: dict[str, Any]) -> None:
    counts = manifest["counts"]
    error = "Invalid split counts. Recreate the split."
    if not isinstance(counts, dict) or counts.keys() != set(_SPLIT_NAMES):
        raise ValueError(error)
    binary = manifest["split_strategy"] == "stratified_binary"
    expected = {"rows", "units", "class_rows", "mixed_units"} if binary else {"rows", "units"}
    for name, side in counts.items():
        if not isinstance(side, dict) or side.keys() != expected:
            raise ValueError(error)
        rows, units = side["rows"], side["units"]
        if (
            type(rows) is not int or rows != len(manifest[f"{name}_rows"])
            or type(units) is not int or not 1 <= units <= rows
        ):
            raise ValueError(error)
        if manifest["objective"] == "independent_rows" and units != rows:
            raise ValueError(error)
        if binary:
            classes, mixed = side["class_rows"], side["mixed_units"]
            if (
                not isinstance(classes, dict) or len(classes) != 2
                or any(not isinstance(k, str) or not k.strip() for k in classes)
                or any(type(n) is not int or n < 1 for n in classes.values()) or sum(classes.values()) != rows
                or type(mixed) is not int or not 0 <= mixed <= min(units, rows - units, *classes.values())
                or units == 1 and not mixed
            ):
                raise ValueError(error)
    if binary and counts["train"]["class_rows"].keys() != counts["test"]["class_rows"].keys():
        raise ValueError(error)


def _validate_split(
    split_manifest: dict[str, Any],
    *,
    rows: list[dict[str, str]] | None = None,
    target_column: str | None = None,
    allow_legacy: bool = False,
    prepared: bool = False,
) -> tuple[Iterator[str], list[str] | None]:
    """Check the partition and return membership labels and resampling strata in table order."""

    _validate_settings(split_manifest)
    if rows is not None and split_manifest["row_count"] != len(rows):
        raise ValueError("Split row_count differs from the input table. Recreate the split for this table.")
    if (rows is not None or target_column is not None) and target_column != split_manifest["target_column"]:
        raise ValueError("Split target_column must match the requested or planned target column.")

    membership = _partition(split_manifest)
    validate_binding(split_manifest, allow_legacy=allow_legacy and rows is None)
    if split_manifest.get("schema_version") == SPLIT_VERSION:
        _check_counts(split_manifest)
    strata = None
    if rows is not None:
        assigned, counts, strata = _allocate(rows, split_manifest)
        if membership != assigned or counts != split_manifest["counts"]:
            raise ValueError("Recorded split assignments or counts differ from the design. Recreate the split.")
        if prepared:
            for row, code in zip(rows, membership, strict=True):
                if row.get("split_set") != _SPLIT_NAMES[code - 1]:
                    raise ValueError("Prepared split_set labels differ from the split. Regenerate the features.")
        elif table_sha256(rows) != split_manifest["table_sha256"]:
            raise ValueError("Source table differs from the split. Recreate the split for this table.")
    return _membership_labels(membership), strata
