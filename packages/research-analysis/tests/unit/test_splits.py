from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from research_platform.analysis import _identity
from research_platform.analysis.prep import apply_standardization_plan, fit_standardization_plan
from research_platform.analysis.splits import (
    create_split_manifest,
    load_split_manifest,
    split_membership,
    write_split_manifest,
)


def _create(values: list[str], **options: Any) -> dict[str, Any]:
    return create_split_manifest(
        rows=[{"id": str(i), "target": value} for i, value in enumerate(values)],
        target_column="target",
        table_path="table.tsv",
        **{"objective": "independent_rows", "unit_column": "id", "seed": 23, "test_fraction": 0.5, **options},
    )


@pytest.mark.parametrize("strategy", ["random", "stratified_binary"])
@pytest.mark.parametrize("bins", [2, 5, None])
def test_inactive_bin_counts_are_rejected_even_at_the_default(strategy, bins):
    values = list("01" * 5)
    with pytest.raises(ValueError, match="stratify_bin_count.*stratified_binned"):
        _create(values, split_strategy=strategy, stratify_bin_count=bins)
    assert "stratify_bin_count" not in _create(values, split_strategy=strategy)


def test_binned_default_matches_five_explicit_bins_but_rejects_null():
    values = list("0123456789")
    implicit = _create(values, split_strategy="stratified_binned")
    assert implicit["stratify_bin_count"] == 5
    assert implicit == _create(values, split_strategy="stratified_binned", stratify_bin_count=5)
    with pytest.raises(ValueError, match="integer"):
        _create(values, split_strategy="stratified_binned", stratify_bin_count=None)
    with pytest.raises(ValueError, match="Use split strategy"):
        _create(values, split_strategy="unknown", stratify_bin_count=5)


@pytest.mark.parametrize("unit", ["", " x", "x ", "a\tb", "a\x7fb", "a\u2028b", "a\u200bb", 1, None])
def test_units_require_exact_unpadded_text(unit: Any) -> None:
    rows = [{"id": unit, "target": "0"}, {"id": "2", "target": "1"}]
    with pytest.raises(ValueError, match="unit"):
        create_split_manifest(
            rows=rows, target_column="target", table_path="source.tsv", seed=1, test_fraction=0.5,
            objective="new_groups", unit_column="id", split_strategy="random",
        )


def test_grouped_assignment_replays_exact_units_and_classes() -> None:
    from enum import Enum

    class Category(str, Enum):
        EXPOSED = "mixed"

    rows = [{"id": u, "target": y, "x": "2"} for u in ("01", "1", "é", "e\u0301")
            for y in (Category.EXPOSED, "control")]
    options = dict(rows=rows, target_column="target", table_path="source.tsv", seed=0, test_fraction=0.5)
    split = create_split_manifest(**options, objective="new_groups", unit_column="id")
    assert split["schema_version"] == 2
    for name in ("train", "test"):
        assert split["counts"][name] == {
            "rows": 4, "units": 2, "class_rows": {"mixed": 2, "control": 2}, "mixed_units": 2,
        }
    membership = split_membership(split, rows=rows, target_column="target")
    assert all(membership[i] == membership[i + 1] for i in range(0, 8, 2))
    for changes in [
        {"train_rows": split["test_rows"], "test_rows": split["train_rows"]},
        {"counts": {**split["counts"], "test": {**split["counts"]["test"], "units": 3}}},
    ]:
        altered = split | changes
        altered["split_sha256"] = _identity.split_sha256(altered)
        with pytest.raises(ValueError):
            split_membership(altered, rows=rows, target_column="target")
    with pytest.raises(ValueError, match="unique"):
        create_split_manifest(**options, objective="independent_rows", unit_column="id")
    with pytest.raises(ValueError, match="binned"):
        create_split_manifest(**options, objective="new_groups", unit_column="id", split_strategy="stratified_binned")


@pytest.mark.parametrize("column", ["target", "split_set", "absent", "", None])
def test_unit_column_must_be_declared_separately(column: Any) -> None:
    with pytest.raises(ValueError, match="unit"):
        _create(list("0011"), unit_column=column)


def _strategy_options(strategy: str) -> dict[str, Any]:
    if strategy == "stratified_binned":
        return {"split_strategy": strategy, "stratify_bin_count": 2}
    return {"split_strategy": strategy}


@pytest.mark.parametrize(
    "strategy,values,seed,expected",
    [
        ("random", list("01234"), 0, [1, 2]),
        ("stratified_binary", list("01" * 5), 23, [1, 2, 3, 8]),
        ("stratified_binned", list("2221122111"), -723, [0, 5, 7, 8]),
    ],
)
def test_seeded_assignments_with_rounding_ties(
    strategy: str, values: list[str], seed: int, expected: list[int]
) -> None:
    split = _create(values, seed=seed, **_strategy_options(strategy))
    assert split["test_rows"] == expected
    assert split["train_rows"] == [i for i in range(len(values)) if i not in expected]


@pytest.mark.parametrize("fraction,expected", [(0.01, 2), (0.99, 8)])
def test_both_sets_retain_each_stratum(fraction: float, expected: int) -> None:
    split = _create(list("01" * 5), test_fraction=fraction)
    assert len(split["test_rows"]) == expected
    for key in ("train_rows", "test_rows"):
        assert {i % 2 for i in split[key]} == {0, 1}


@pytest.mark.parametrize(
    "values,options",
    [
        (["0", "1", "1"], {}),
        (list("12345"), {"split_strategy": "stratified_binned"}),
        (list("12345"), {"split_strategy": "stratified_binned", "stratify_bin_count": 3}),
        (list("0011"), {"seed": True}),
        (list("0011"), {"seed": 1.25}),
        (list("0011"), {"split_strategy": "stratified_binned", "stratify_bin_count": 2.5}),
        (list("0011"), {"split_strategy": "stratified_binned", "stratify_bin_count": False}),
        (list("0011"), {"test_fraction": "0.5"}),
        (list("0011"), {"test_fraction": float("nan")}),
    ],
)
def test_split_creation_rejects_infeasible_or_invalid_requests(
    values: list[str], options: dict[str, Any]
) -> None:
    with pytest.raises(ValueError):
        _create(values, **options)


@pytest.mark.parametrize("strategy", ["random", "stratified_binary", "stratified_binned"])
@pytest.mark.parametrize("bad_row", [{}, {"target": None}, {"target": "  "}])
def test_every_strategy_requires_observed_targets(strategy: str, bad_row: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="target"):
        create_split_manifest(
            objective="independent_rows", unit_column="id",
            rows=[bad_row, {"target": "1"}, {"target": "1"}, {"target": "0"}],
            target_column="target", table_path="input.tsv", test_fraction=0.25, seed=0,
            **_strategy_options(strategy),
        )


@pytest.mark.parametrize("value", ["NaN", "-inf", "1e400", "-1e-500", "sensitive-value"])
def test_binned_targets_require_finite_values_without_echoing_cells(value: str) -> None:
    with pytest.raises(ValueError, match="row 2") as error:
        _create(["1", value, "2", "3"], split_strategy="stratified_binned", stratify_bin_count=2)
    assert value not in str(error.value)


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "other"}, {"target_column": " "}, {"row_count": True}, {"row_count": 4.0},
        {"row_count": 10**30}, {"train_rows": None}, {"test_rows": "12"},
        {"train_rows": [-1, 3]}, {"test_rows": [1, 4]}, {"train_rows": [False, 3]},
        {"test_rows": [1.0, 2]}, {"test_rows": ["1", 2]}, {"train_rows": [0, 0]},
        {"test_rows": [2, 2]}, {"test_rows": [1, 3]}, {"test_rows": [1]},
        {"train_rows": [], "test_rows": [0, 1, 2, 3]},
        {"train_rows": [0, 1, 2, 3], "test_rows": []},
        {"split_strategy": "unknown"}, {"seed": 1.5}, {"test_fraction": 1}, {"stratify_bin_count": True},
        {"split_strategy": "stratified_binned", "stratify_bin_count": 5},
        {"split_strategy": "stratified_binned", "stratify_bin_count": 2.0},
    ],
)
def test_invalid_manifest_cannot_be_used_loaded_or_saved(tmp_path: Path, change: dict[str, Any]) -> None:
    split = {**_create(list("0011")), "train_rows": [0, 3], "test_rows": [1, 2], **change}
    path = tmp_path / "split.json"
    with pytest.raises(ValueError):
        split_membership(split)
    with pytest.raises(ValueError):
        write_split_manifest(path, split)
    assert not path.exists()
    path.write_text(json.dumps(split), encoding="utf-8")
    with pytest.raises(ValueError):
        load_split_manifest(path)


@pytest.mark.parametrize("manifest", [{}, [], None, "bad"])
def test_read_requires_split_object(tmp_path: Path, manifest: object) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        load_split_manifest(path)


def test_direct_prep_checks_supplied_split_before_selecting_rows() -> None:
    split = _create(list("0011"))
    rows = [{"x": "1", "target": "0"}] * 5
    plan = {"target_column": "target", "feature_columns": []}
    with pytest.raises(ValueError, match="row_count"):
        fit_standardization_plan(
            rows=rows, feature_columns=["x"], target_column="target", split_manifest=split, table_path="table.tsv"
        )
    for invalid, table in (({}, rows), (split, rows), ({**split, "target_column": "x"}, rows[:4])):
        with pytest.raises(ValueError):
            apply_standardization_plan(rows=table, fieldnames=["x", "target"], plan=plan, split_manifest=invalid)


@pytest.mark.parametrize(
    "values,strategy",
    [
        ("01", "stratified_binary"),
        ("0001", "stratified_binary"),
        ("0011", "stratified_binary"),
        ("0112", "stratified_binary"),
        ("0123", "stratified_binned"),
        ("1111", "stratified_binned"),
    ],
)
def test_consumers_require_each_stratum_in_both_sets(values: str, strategy: str) -> None:
    rows = [{"id": str(i), "target": value, "x": "1"} for i, value in enumerate(values)]
    half = len(rows) // 2
    split = {
        "kind": "tabular_split",
        "target_column": "target",
        "row_count": len(rows),
        "split_strategy": strategy,
        "train_rows": list(range(half)),
        "test_rows": list(range(half, len(rows))),
    }
    if strategy == "stratified_binned":
        split["stratify_bin_count"] = 2
    counts = {name: {"rows": half, "units": half} for name in ("train", "test")}
    if strategy == "stratified_binary":
        for side in counts.values():
            side.update(class_rows={"0": 1, "1": 1}, mixed_units=0)
    split.update(
        schema_version=2, table_sha256=_identity.table_sha256(rows), seed=23, test_fraction=0.5,
        table_path="table.tsv", unit_column="id", objective="independent_rows", counts=counts,
    )
    split["split_sha256"] = _identity.split_sha256(split)
    with pytest.raises(ValueError, match="split"):
        split_membership(split, rows=rows, target_column="target")
    with pytest.raises(ValueError, match="split"):
        fit_standardization_plan(
            rows=rows, feature_columns=["x"], target_column="target", split_manifest=split, table_path="table.tsv"
        )
    with pytest.raises(ValueError, match="split"):
        apply_standardization_plan(
            rows=rows, fieldnames=["x", "target"], plan={"target_column": "target", "feature_columns": []},
            split_manifest=split,
        )


@pytest.mark.parametrize("strategy", ["stratified_binary", "stratified_binned"])
def test_consumers_accept_each_stratum_on_both_sides(strategy: str) -> None:
    split = _create(list("0101"), seed=1, **_strategy_options(strategy))
    rows = [{"id": str(i), "target": value} for i, value in enumerate("0101")]
    assert split_membership(split, rows=rows, target_column="target") == {
        0: "train", 1: "train", 2: "test", 3: "test",
    }


def test_split_annotation_cannot_be_the_target() -> None:
    rows = [{"split_set": value} for value in "0101"]
    with pytest.raises(ValueError, match="split_set"):
        create_split_manifest(
            objective="independent_rows", unit_column="id",
            rows=rows, target_column="split_set", table_path="table.tsv", test_fraction=0.5, seed=23,
        )
    split = {**_create(list("0101")), "target_column": "split_set"}
    with pytest.raises(ValueError, match="split_set"):
        apply_standardization_plan(
            rows=rows, fieldnames=["split_set"], plan={"target_column": "split_set", "feature_columns": []},
            split_manifest=split,
        )


@pytest.mark.parametrize("plan", [[], {}, {"target_column": "wrong"}])
def test_apply_requires_matching_plan_target_when_split_supplied(plan: Any) -> None:
    with pytest.raises(ValueError, match="target_column"):
        apply_standardization_plan(
            rows=[{"target": value} for value in "0011"],
            fieldnames=["target"],
            plan=plan,
            split_manifest=_create(list("0011")),
        )


def test_create_random_split_manifest() -> None:
    rows = [{"id": str(index), "target": str(index % 2)} for index in range(10)]

    manifest = create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows,
        target_column="target",
        table_path="table.tsv",
        test_fraction=0.3,
        seed=7,
        split_strategy="random",
    )

    assert manifest["split_strategy"] == "random"
    assert len(manifest["train_rows"]) == 7
    assert len(manifest["test_rows"]) == 3
    assert sorted(manifest["train_rows"] + manifest["test_rows"]) == list(range(10))


def test_create_stratified_binary_split_manifest() -> None:
    rows = [{"id": str(i), "target": str(i // 4)} for i in range(8)]

    manifest = create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows,
        target_column="target",
        table_path="table.tsv",
        test_fraction=0.25,
        seed=11,
        split_strategy="stratified_binary",
    )

    train_targets = {rows[index]["target"] for index in manifest["train_rows"]}
    test_targets = {rows[index]["target"] for index in manifest["test_rows"]}

    assert manifest["split_strategy"] == "stratified_binary"
    assert train_targets == {"0", "1"}
    assert test_targets == {"0", "1"}


def test_create_stratified_binned_split_manifest() -> None:
    rows = [{"id": str(index), "score": str(index)} for index in range(12)]

    manifest = create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows,
        target_column="score",
        table_path="table.tsv",
        test_fraction=0.34,
        seed=5,
        split_strategy="stratified_binned",
        stratify_bin_count=4,
    )

    def quantile_bin(index: int) -> int:
        return index // 3

    test_bins = {quantile_bin(int(rows[index]["score"])) for index in manifest["test_rows"]}

    assert manifest["split_strategy"] == "stratified_binned"
    assert manifest["stratify_bin_count"] == 4
    assert test_bins == {0, 1, 2, 3}


def test_load_split_manifest_backfills_legacy_strategy(tmp_path: Path) -> None:
    manifest_path = tmp_path / "legacy_split.json"
    manifest_path.write_text(
        json.dumps(
            {
                "kind": "tabular_split",
                "table_path": "table.tsv",
                "target_column": "target",
                "row_count": 4,
                "seed": 23,
                "test_fraction": 0.25,
                "train_rows": [0, 1, 2],
                "test_rows": [3],
            }
        ),
        encoding="utf-8",
    )

    manifest = load_split_manifest(manifest_path)

    assert manifest["split_strategy"] == "stratified_binary"
    assert split_membership(manifest)[3] == "test"
    with pytest.raises(ValueError, match="ecreate"):
        split_membership(manifest, rows=[{"target": v} for v in "0101"], target_column="target")


def test_version_one_split_is_inspectable_but_requires_regeneration(tmp_path: Path) -> None:
    rows = [{"id": str(i), "target": y} for i, y in enumerate("0011")]
    manifest = _bound_split(rows)
    for key in ("objective", "unit_column", "counts"):
        del manifest[key]
    manifest["schema_version"] = 1
    manifest["split_sha256"] = _identity.split_sha256(manifest)
    path = tmp_path / "old.json"
    path.write_text(json.dumps(manifest))
    assert load_split_manifest(path) == manifest
    with pytest.raises(ValueError, match="Recreate"):
        load_split_manifest(path, rows=rows, target_column="target")
    with pytest.raises(ValueError, match="Recreate"):
        write_split_manifest(tmp_path / "new.json", manifest)


def _bound_split(rows: list[dict[str, str]], path: str = "source.tsv") -> dict[str, Any]:
    return create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows, target_column="target", table_path=path, test_fraction=0.5, seed=23,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"id": 123}, {"id": None}, {"id": False}, {"new": ""}, {"split_set": "train"},
        {" ": "x"}, {"target": 0},
    ],
)
def test_raw_table_requires_consistent_ordered_text_cells(change: dict[str, Any]) -> None:
    rows = [{"target": v, "id": str(i)} for i, v in enumerate("0011")]
    rows[1].update(change)
    with pytest.raises(ValueError):
        _bound_split(rows)


@pytest.mark.parametrize("mutation", ["row_order", "header_order", "one_header", "unused", "target", "empty"])
def test_source_identity_checks_all_cells_and_order_before_prep(mutation: str) -> None:
    rows = [{"target": v, "x": "1", "id": f"00{i}", "unused": ""} for i, v in enumerate("0011")]
    split = _bound_split(rows)
    plan = fit_standardization_plan(
        rows=rows, feature_columns=["x"], target_column="target", split_manifest=split, table_path="moved.tsv"
    )
    if mutation == "row_order":
        rows[0], rows[1] = rows[1], rows[0]
    elif mutation == "header_order":
        rows = [dict(reversed(row.items())) for row in rows]
    elif mutation == "one_header":
        rows[1] = dict(reversed(rows[1].items()))
    elif mutation == "target":
        for row in rows:
            row["target"] = "1" if row["target"] == "0" else "0"
    else:
        rows[0]["unused"] = "changed" if mutation == "unused" else " "
    with pytest.raises(ValueError):
        fit_standardization_plan(
            rows=rows, feature_columns=["x"], target_column="target", split_manifest=split, table_path="source.tsv"
        )
    with pytest.raises(ValueError):
        apply_standardization_plan(rows=rows, fieldnames=list(rows[0]), plan=plan, split_manifest=split)


@pytest.mark.parametrize(
    "change",
    [
        {"seed": 0}, {"test_fraction": 0.1}, {"target_column": "alternate"},
        {"schema_version": True}, {"schema_version": 3}, {"extra": "x"},
        {"split_strategy": "random"}, {"table_sha256": "f" * 64}, {"split_sha256": None},
        {"train_rows": [2, 1]}, {"test_rows": [3, 0]},
    ],
)
def test_valid_shape_with_tampered_settings_or_identity_is_rejected(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    manifest = {**_create(list("0011")), **change}
    with pytest.raises(ValueError):
        split_membership(manifest)
    path = tmp_path / "split.json"
    with pytest.raises(ValueError):
        write_split_manifest(path, manifest)
    assert not path.exists()
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        load_split_manifest(path)


@pytest.mark.parametrize("missing", ["table_sha256", "split_sha256", "schema_version", "seed", "split_strategy"])
def test_partial_binding_cannot_be_inspected_as_legacy(missing: str) -> None:
    split = _create(list("0011"))
    split.pop(missing, None)
    with pytest.raises(ValueError):
        split_membership(split)


def test_binding_is_independent_of_location_but_plan_requires_matching_split() -> None:
    rows = [{"id": str(i), "x": str(i), "target": value} for i, value in enumerate("0011")]
    split = _bound_split(rows)
    moved = _bound_split(rows, "new/location.csv")
    assert moved == {**split, "table_path": "new/location.csv"}
    plan = fit_standardization_plan(
        rows=rows, feature_columns=["x"], target_column="target", split_manifest=split, table_path="table.tsv"
    )
    other = create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows, target_column="target", table_path="table.tsv", seed=1, test_fraction=0.5,
    )
    with pytest.raises(ValueError, match="Refit"):
        apply_standardization_plan(rows=rows, fieldnames=list(rows[0]), plan=plan, split_manifest=other)
    with pytest.raises(ValueError, match="header"):
        apply_standardization_plan(rows=rows, fieldnames=["target", "x", "id"], plan=plan, split_manifest=moved)
