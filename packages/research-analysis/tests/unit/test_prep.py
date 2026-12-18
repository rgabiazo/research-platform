from __future__ import annotations

import hashlib
import json
import math
import sys
from fractions import Fraction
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
    split = create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows, target_column="target", table_path="table.csv", seed=23, test_fraction=0.5,
    )
    plan = fit_standardization_plan(
        rows=rows, feature_columns=columns, target_column="target", split_manifest=split, table_path="table.csv",
    )
    return split, plan


@pytest.mark.parametrize("stage", ["preparation", "evaluation"])
@pytest.mark.parametrize("seed", [True, 1.0])
def test_reviewed_seed_requires_exact_type(tmp_path: Path, stage: str, seed: Any) -> None:
    from research_platform.analysis.prediction import (
        evaluate_partition_model, fit_partition_model, validate_tabular_evaluation,
    )
    from research_platform.analysis.prep import validate_tabular_preparation

    rows = _source()
    design = dict(objective="independent_rows", unit_column="id", test_fraction=0.5)
    split = create_split_manifest(**design, rows=rows, target_column="target", table_path="data.csv", seed=1)
    inputs = dict(rows=rows, target_column="target", split_manifest=split, table_path="data.csv")
    plan = fit_standardization_plan(**inputs, feature_columns=["x"])
    names, prepared = apply_standardization_plan(rows=rows, fieldnames=list(rows[0]), plan=plan, split_manifest=split)
    source = _tabular.write_rows(tmp_path / "data.csv", fieldnames=list(rows[0]), rows=rows)
    features = _tabular.write_rows(tmp_path / "features.tsv", fieldnames=names, rows=prepared)
    shared = dict(
        target_column="target", split_bytes=json.dumps(split).encode(), feature_columns=["x"],
        features_bytes=features.read_bytes(),
    )
    if stage == "preparation":
        with pytest.raises(ValueError, match="settings"):
            validate_tabular_preparation(
                **shared, **design, seed=seed, source_bytes=source.read_bytes(),
                table_path="data.csv", plan_bytes=json.dumps(plan).encode(),
            )
    else:
        inputs.update(rows=prepared, table_path="features.tsv")
        model = fit_partition_model(**inputs, plan=plan, kind="logistic_regression")
        report = evaluate_partition_model(**inputs, task="classification", model=model)
        with pytest.raises(ValueError, match="settings"):
            validate_tabular_evaluation(
                **shared, table_path="features.tsv", model_bytes=json.dumps(model).encode(),
                evaluation_bytes=json.dumps(report).encode(), split_settings=dict(**design, split_seed=seed),
            )


def test_plan_copies_columns_and_projects_all_rows_from_training_statistics() -> None:
    rows = _source()
    columns = ["x"]
    split, plan = _fit(rows, columns)
    columns.clear()
    assert plan["feature_columns"] == ["x"]
    assert split["train_rows"] == [1, 2]
    assert plan["statistics"] == {"x": {
        "mean": 2.5, "center_numerator": "5", "center_denominator": "2", "std": 0.5, "scale": 0.5,
    }}
    names, prepared = apply_standardization_plan(
        rows=rows, fieldnames=list(rows[0]), plan=plan, split_manifest=split
    )
    assert [row["x"] for row in prepared] == ["-3.0", "-1.0", "1.0", "3.0"]
    records = [names, *(list(row.values()) for row in prepared)]
    lines = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records)
    assert plan["prepared_table_sha256"] == hashlib.sha256(b"research-platform:tabular-table:v1\n" + lines.encode()).hexdigest()
    fields = {k: v for k, v in plan.items() if k not in ("plan_sha256", "table_path")}
    payload = json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    assert plan["plan_sha256"] == hashlib.sha256(b"research-platform:tabular-plan:v1\n" + payload + b"\n").hexdigest()


def _numeric_case(training: list[float], held_out: float) -> tuple[list[dict[str, str]], dict[str, Any]]:
    rows = [{"id": str(i), "x": "0", "target": "0"} for i in range(len(training) + 1)]

    def split() -> dict[str, Any]:
        return create_split_manifest(
            objective="independent_rows", unit_column="id",
            rows=rows, target_column="target", table_path="table.tsv", seed=23,
            test_fraction=1 / len(rows), split_strategy="random",
        )

    assignment = split()
    for index, value in zip(assignment["train_rows"], training, strict=True):
        rows[index]["x"] = repr(value)
    rows[assignment["test_rows"][0]]["x"] = repr(held_out)
    return rows, split()


@pytest.mark.parametrize(
    "training,held_out,expected_std",
    [
        ([-1e308, 1e308], 1.0, 1e308),
        ([1e15 + 0.5, 1e15 + 0.625], 1e15, 0.0625),
        ([-1e-300, 1e-300], 3e-300, 1e-300),
        ([0.1] * 3, 0.2, 0.0),
        ([1e308, 1e308], 1e308, 0.0),
        ([-1.0, 1.0], math.ulp(0.0), 1.0),
        ([-2.0**-1020, 2.0**-1020, math.ulp(0.0), 0.0], 0.0, math.sqrt(0.5) * 2.0**-1020),
        ([-2.0**-1020, 2.0**-1020, -math.ulp(0.0), 0.0], 0.0, math.sqrt(0.5) * 2.0**-1020),
    ],
)
def test_standardization_rounds_once_from_the_exact_center(
    training: list[float], held_out: float, expected_std: float
) -> None:
    rows, split = _numeric_case(training, held_out)
    plan = fit_standardization_plan(
        rows=rows, feature_columns=["x"], target_column="target", split_manifest=split, table_path="table.tsv"
    )
    stats = plan["statistics"]["x"]
    center = sum(Fraction(value) for value in training) / len(training)
    assert stats["center_numerator"] == str(center.numerator)
    assert stats["center_denominator"] == str(center.denominator)
    assert stats["mean"].hex() == float(center).hex()
    assert stats["std"] == expected_std
    assert stats["scale"] == (expected_std or 1.0)
    _, prepared = apply_standardization_plan(
        rows=rows, fieldnames=list(rows[0]), plan=json.loads(json.dumps(plan)), split_manifest=split,
    )
    for source, output in zip(rows, prepared, strict=True):
        exact = (Fraction(float(source["x"])) - center) / Fraction(stats["scale"])
        assert output["x"] == repr(float(exact))


@pytest.mark.parametrize(
    "training,held_out",
    [
        ([0.0, math.ulp(0.0)], 0.0),
        ([-1e-310, 1e-310], 0.0),
        ([0.0, -1.7e308, 1.7e308, math.ulp(0.0)], 0.0),
        ([-sys.float_info.min, sys.float_info.min], 1e308),
    ],
)
def test_unrepresentable_scale_or_score_fails_closed(training: list[float], held_out: float) -> None:
    rows, split = _numeric_case(training, held_out)
    with pytest.raises(ValueError, match="(?i)rescale"):
        fit_standardization_plan(
            rows=rows, feature_columns=["x"], target_column="target", split_manifest=split, table_path="table.tsv"
        )


@pytest.mark.parametrize(
    "change",
    [
        {"center_numerator": "05"}, {"center_numerator": "+5"}, {"center_numerator": "-0"},
        {"center_numerator": "5e0"}, {"center_numerator": "5" * 8000}, {"center_denominator": "2" * 8000},
        {"center_denominator": "0"}, {"center_denominator": "-2"}, {"center_numerator": 5},
        {"center_numerator": "10", "center_denominator": "4"}, {"scale": True},
        {"mean": True}, {"std": False}, {"std": -0.0, "scale": 1.0},
        {"mean": 2.4}, {"scale": 0.1}, {"std": -1.0}, {"std": 1e-310, "scale": 1e-310},
    ],
)
def test_inconsistent_statistics_rejected_even_with_updated_digest(change: dict[str, Any]) -> None:
    _, plan = _fit(_source(), ["x"])
    plan["statistics"]["x"].update(change)
    plan["plan_sha256"] = plan_sha256(plan)
    with pytest.raises(ValueError, match="(?i)refit"):
        apply_standardization_plan(rows=[{"x": "1"}], fieldnames=["x"], plan=plan)


@pytest.mark.parametrize("held_out", [math.ulp(0.0), 2 * math.ulp(0.0), 3.0])
def test_cli_roundtrips_scores_and_reports_unrepresentable_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], held_out: float
) -> None:
    rows, split = _numeric_case([-2.0, 2.0], held_out)
    table = _tabular.write_rows(tmp_path / "table.tsv", fieldnames=list(rows[0]), rows=rows)
    manifest = _tabular.write_json(tmp_path / "split.json", split)
    plan = tmp_path / "plan.json"
    shared = ["--table", str(table), "--split", str(manifest)]
    result = main([
        "prep", "fit", *shared, "--target-column", "target", "--feature-columns", "x", "--output", str(plan),
    ])
    index = split["test_rows"][0]
    if held_out == math.ulp(0.0):
        assert result == 1 and not plan.exists()
        error = capsys.readouterr().err.lower()
        assert f"row {index + 1}" in error and "rescale" in error
    else:
        assert result == 0
        output = tmp_path / "prepared.tsv"
        assert main(["prep", "apply", *shared, "--plan", str(plan), "--output", str(output)]) == 0
        assert _tabular.read_rows(output)[1][index]["x"] == repr(held_out / 2)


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

    def verify():
        return validate_tabular_preparation(
            source_bytes=source.read_bytes(), table_path="table.csv", split_bytes=json.dumps(split).encode(),
            plan_bytes=json.dumps(plan).encode(), features_bytes=features.read_bytes(), target_column="target",
            feature_columns=["x"], seed=23, test_fraction=0.5, objective="independent_rows", unit_column="id",
        )

    if mutation == "none":
        assert verify() == (split, plan, prepared)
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
