from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from research_platform.analysis import _tabular
from research_platform.analysis._identity import plan_sha256, split_sha256
from research_platform.analysis.cli import main
from research_platform.analysis.prep import apply_standardization_plan, fit_standardization_plan
from research_platform.analysis.splits import create_split_manifest


def _source() -> list[dict[str, str]]:
    return [
        {"id": f"00{i}", "x": str(i + 1), "text": "é\n\u2028\u0085", "target": target}
        for i, target in enumerate("0011")
    ]


def _fit(rows: list[dict[str, str]], columns: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    split = create_split_manifest(rows=rows, target_column="target", table_path="table.csv", seed=23, test_fraction=0.5)
    plan = fit_standardization_plan(
        rows=rows, feature_columns=columns, target_column="target", split_manifest=split, table_path="table.csv",
    )
    return split, plan


def test_plan_copies_columns_and_projects_all_rows_from_training_statistics() -> None:
    rows = _source()
    columns = ["x"]
    split, plan = _fit(rows, columns)
    columns.clear()
    assert plan["feature_columns"] == ["x"]
    assert split["train_rows"] == [1, 2]
    assert plan["statistics"] == {"x": {"mean": 2.5, "std": 0.5}}
    names, prepared = apply_standardization_plan(
        rows=rows, fieldnames=list(rows[0]), plan=plan, split_manifest=split
    )
    assert [row["x"] for row in prepared] == ["-3", "-1", "1", "3"]
    records = [names, *(list(row.values()) for row in prepared)]
    lines = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records)
    assert plan["prepared_table_sha256"] == hashlib.sha256(b"research-platform:tabular-table:v1\n" + lines.encode()).hexdigest()
    fields = {k: v for k, v in plan.items() if k not in ("plan_sha256", "table_path")}
    payload = json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    assert plan["plan_sha256"] == hashlib.sha256(b"research-platform:tabular-plan:v1\n" + payload + b"\n").hexdigest()


@pytest.mark.parametrize("columns", [None, [], "x", ["x", "x"], ["unknown"], ["target"], ["split_set"], [True]])
def test_fit_requires_explicit_valid_columns(columns: Any) -> None:
    with pytest.raises(ValueError):
        _fit(_source(), columns)


@pytest.mark.parametrize("cell", ["nan", "inf", "1e-500", "", "bad"])
@pytest.mark.parametrize("index", [0, 1])
def test_fit_rejects_invalid_projected_values(index: int, cell: str) -> None:
    rows = _source()
    rows[index]["x"] = cell
    with pytest.raises(ValueError, match="numeric"):
        _fit(rows, ["x"])


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "other"}, {"schema_version": True}, {"target_column": None}, {"unexpected": 1},
        {"feature_columns": []}, {"feature_columns": ["x", "x"]}, {"feature_columns": ["missing"]},
        {"statistics": {}}, {"statistics": {"x": {"mean": 1}}},
        {"statistics": {"x": {"mean": True, "std": 1}}}, {"statistics": {"x": {"mean": 2.5, "std": 0}}},
        {"statistics": {"x": {"mean": 3.5, "std": 0.5}}},
        {"prepared_table_sha256": "f" * 64}, {"plan_sha256": None},
    ],
)
def test_standalone_apply_rejects_invalid_plan(change: dict[str, Any]) -> None:
    _, plan = _fit(_source(), ["x"])
    with pytest.raises(ValueError):
        apply_standardization_plan(rows=[{"x": "4"}], fieldnames=["x"], plan={**plan, **change})


def test_standalone_apply_requires_planned_predictors() -> None:
    _, plan = _fit(_source(), ["x"])
    with pytest.raises(ValueError, match="x"):
        apply_standardization_plan(rows=[{"y": "4"}], fieldnames=["y"], plan=plan)


@pytest.mark.parametrize("mutation", ["none", "mean", "membership", "source", "feature", "label", "id", "order"])
def test_publication_recomputes_from_source_even_after_rehashing(tmp_path: Path, mutation: str) -> None:
    from research_platform.analysis.prep import validate_tabular_preparation

    rows = _source()
    split, plan = _fit(rows, ["x"])
    names, prepared = apply_standardization_plan(rows=rows, fieldnames=list(rows[0]), plan=plan, split_manifest=split)
    if mutation == "mean":
        plan["statistics"]["x"]["mean"] += 1
    elif mutation == "membership":
        split["train_rows"], split["test_rows"] = split["test_rows"], split["train_rows"]
        split["split_sha256"] = split_sha256(split)
        plan["split_sha256"] = split["split_sha256"]
    elif mutation == "source":
        plan["table_path"] = "different.csv"
    elif mutation == "feature":
        prepared[0]["x"] = "42"
    elif mutation == "label":
        prepared[0]["split_set"] = "train"
    elif mutation == "id":
        prepared[1]["id"] = "000"
    elif mutation == "order":
        prepared.reverse()
    plan["plan_sha256"] = plan_sha256(plan)
    source = _tabular.write_rows(tmp_path / "table.csv", fieldnames=list(rows[0]), rows=rows)
    features = _tabular.write_rows(tmp_path / "features.tsv", fieldnames=names, rows=prepared)

    def verify() -> None:
        validate_tabular_preparation(
            source_bytes=source.read_bytes(), table_path="table.csv", split_bytes=json.dumps(split).encode(),
            plan_bytes=json.dumps(plan).encode(), features_bytes=features.read_bytes(), target_column="target",
            feature_columns=["x"], seed=23, test_fraction=0.5,
        )

    if mutation == "none":
        verify()
    else:
        with pytest.raises(ValueError):
            verify()


@pytest.mark.parametrize("command", ["prep fit", "model train", "regression train"])
def test_raw_commands_require_explicit_predictors(tmp_path: Path, command: str) -> None:
    rows = _source()
    split, _ = _fit(rows, ["x"])
    table = _tabular.write_rows(tmp_path / "table.csv", fieldnames=list(rows[0]), rows=rows)
    manifest = _tabular.write_json(tmp_path / "split.json", split)
    output = tmp_path / "output.json"
    assert main([
        *command.split(), "--table", str(table), "--split", str(manifest),
        "--target-column", "target", "--output", str(output),
    ]) == 1
    assert not output.exists()


@pytest.mark.parametrize("mutation", [(0, "x"), (1, "x"), (0, "id"), (0, "text"), (0, "target")])
@pytest.mark.parametrize("command", ["model", "regression"])
def test_prepared_training_rejects_changed_cells(
    tmp_path: Path, mutation: tuple[int, str], command: str
) -> None:
    rows = _source()
    split, plan = _fit(rows, ["x"])
    names, prepared = apply_standardization_plan(
        rows=rows, fieldnames=list(rows[0]), plan=plan, split_manifest=split,
    )
    index, column = mutation
    prepared[index][column] = "99"
    table = _tabular.write_rows(tmp_path / "prepared.tsv", fieldnames=names, rows=prepared)
    manifest = _tabular.write_json(tmp_path / "split.json", split)
    plan_path = _tabular.write_json(tmp_path / "plan.json", plan)
    output = tmp_path / "model.json"
    assert main([
        command, "train", "--table", str(table), "--split", str(manifest), "--plan", str(plan_path),
        "--target-column", "target", "--output", str(output),
    ]) == 1
    assert not output.exists()
