from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from research_platform.analysis import _tabular
from research_platform.analysis.cli import main
from research_platform.analysis.prediction import evaluate_partition_model, fit_partition_model
from research_platform.analysis.splits import create_split_manifest


def _inputs(tmp_path: Path, *, labels: str | list[str] = "0011") -> list[str]:
    rows = [{"id": f"row-{i}", "x": str(i), "target": label} for i, label in enumerate(labels)]
    split = create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows, table_path="data.tsv", target_column="target", seed=23, test_fraction=0.5,
    )
    table = _tabular.write_rows(tmp_path / "data.tsv", fieldnames=list(rows[0]), rows=rows)
    manifest = _tabular.write_json(tmp_path / "split.json", split)
    return ["--table", str(table), "--split", str(manifest), "--target-column", "target"]


def _digest(model: dict[str, Any]) -> str:
    payload = {key: value for key, value in model.items() if key not in ("model_sha256", "table_path")}
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"research-platform:tabular-model:v1\n{text}\n".encode()).hexdigest()


@pytest.mark.parametrize(("route", "options", "duplicate"), [
    ("prep fit", ["--split", "s"], "--expected-table-sha256"),
    ("prep apply", ["--plan", "p"], "--plan"),
    ("model train", ["--split", "s"], "--iterations"),
    ("model train", ["--split", "s"], "--positive-label"),
    ("model train", ["--split", "s"], "--expected-training-sha256"),
    ("model evaluate", ["--split", "s", "--model", "m"], "--expected-training-sha256"),
    ("model train", ["--split", "s"], "--table-reference"),
    ("model evaluate", ["--split", "s", "--model", "m"], "--model"),
    ("regression train", ["--split", "s"], "--table"),
    ("regression train", ["--split", "s"], "--alpha"),
    ("regression train", ["--split", "s"], "--table-reference"),
    ("regression train", ["--split", "s"], "--expected-plan-sha256"),
    ("regression evaluate", ["--split", "s", "--model", "m"], "--output"),
    ("regression evaluate", ["--split", "s", "--model", "m"], "--expected-model-sha256"),
    ("regression evaluate", ["--split", "s", "--model", "m"], "--bootstrap-iterations"),
    ("regression evaluate", ["--split", "s", "--model", "m"], "--bootstrap-seed"),
    ("stats summary_table", ["--column", "x"], "--expected-table-sha256"),
])
def test_plan_commands_reject_ambiguous_options(route, options, duplicate, capsys):
    with pytest.raises(SystemExit) as error:
        main([*route.split(), "--table", "t", "--output", "out", *options, duplicate, "3", duplicate, "4"])
    assert error.value.code == 2
    assert "only once" in capsys.readouterr().err


def test_regression_rejects_appended_overrides_and_preserves_predictor_order(tmp_path, capsys):
    rows = [{"id": str(i), "--alpha": str(i), "-x": str(i % 3), "target": str(i)} for i in range(10)]
    table = _tabular.write_rows(tmp_path / "data.tsv", fieldnames=list(rows[0]), rows=rows)
    split = tmp_path / "split.json"
    assert main([
        "split", "create", "--table", str(table), "--output", str(split), "--target-column", "target",
        "--objective", "independent_rows", "--unit-column", "id", "--strategy", "stratified_binned",
    ]) == 0
    assert _tabular.read_json(split)["stratify_bin_count"] == 5
    inputs = ["--table", str(table), "--split", str(split)]
    model, report = tmp_path / "model.json", tmp_path / "report.json"
    train = [
        "regression", "train", *inputs, "--output", str(model), "--kind=elastic_net_regression",
        "--feature-columns=-x", "--feature-columns=--alpha", "--alpha", "0.25",
    ]
    for override in ("--kind=xgboost_regression", "--al=0.25"):
        with pytest.raises(SystemExit) as error:
            main([*train, override])
        assert error.value.code == 2
        assert "only once" in capsys.readouterr().err
        assert not model.exists()
    assert main(train) == 0
    assert _tabular.read_json(model)["feature_columns"] == ["-x", "--alpha"]
    evaluate = [
        "regression", "evaluate", *inputs, "--output", str(report), "--model", str(model),
        "--expected-model-sha256", hashlib.sha256(model.read_bytes()).hexdigest(), "--bootstrap-iterations=80",
    ]
    with pytest.raises(SystemExit) as error:
        main([*evaluate, "--mod=other.json", "--expected-model-sha256", "0" * 64])
    assert error.value.code == 2
    assert "argument --model: supply this option only once" in capsys.readouterr().err
    assert not report.exists()
    assert main(evaluate) == 0
    assert _tabular.read_json(report)["model_sha256"] == _tabular.read_json(model)["model_sha256"]


@pytest.mark.parametrize(("objective", "positive", "columns"), [
    ("independent_rows", "1", ["x", "z"]),
    ("new_groups", "0", ["z", "x"]),
])
def test_planning_allocates_once_and_matches_public_preparation(tmp_path, objective, positive, columns):
    from unittest.mock import patch

    from research_platform.analysis import splits
    from research_platform.analysis._identity import split_sha256
    from research_platform.analysis.prediction import plan_tabular_inputs
    from research_platform.analysis.prep import apply_standardization_plan, fit_standardization_plan

    rows = [
        {"id": str(i if objective == "independent_rows" else i // 2),
         "x": str(i), "z": str(i % 3), "target": str(i % 2)}
        for i in range(8)
    ]
    fields = list(rows[0])
    table = _tabular.write_rows(tmp_path / "source.tsv", fieldnames=fields, rows=rows)
    design = dict(table_path=table, target_column="target", seed=23, test_fraction=0.5,
                  objective=objective, unit_column="id")
    with patch.object(splits, "_allocate", wraps=splits._allocate) as allocate:
        label, expected = plan_tabular_inputs(
            source_bytes=table.read_bytes(), feature_columns=columns, model_settings={"positive_label": positive},
            prepared_table_path="outputs/features.tsv", **design,
        )
    assert allocate.call_count == 1
    assert label == positive and expected is not None

    split = create_split_manifest(rows=rows, **design)
    inputs = dict(rows=rows, feature_columns=columns, target_column="target", table_path=table)
    plan = fit_standardization_plan(split_manifest=split, **inputs)
    _, prepared = apply_standardization_plan(rows=rows, fieldnames=fields, plan=plan, split_manifest=split)
    fit_partition_model(
        rows=prepared, target_column="target", table_path="outputs/features.tsv", split_manifest=split,
        plan=plan, kind="logistic_regression", positive_label=positive, expected_training_sha256=expected,
    )

    # An externally supplied partition still needs independent verification, even with a matching digest.
    split["train_rows"], split["test_rows"] = split["test_rows"], split["train_rows"]
    split["split_sha256"] = split_sha256(split)
    with pytest.raises(ValueError, match="differ from the design"):
        fit_standardization_plan(split_manifest=split, **inputs)


def test_expected_training_rejects_coherent_leaked_preprocessing(tmp_path):
    from research_platform.analysis._identity import plan_sha256, table_sha256
    from research_platform.analysis._standardization import fit_column
    from research_platform.analysis.prep import fit_standardization_plan
    from research_platform.analysis.prediction import plan_tabular_inputs

    args = _inputs(tmp_path)
    source, split_path = Path(args[1]), Path(args[3])
    split = _tabular.read_json(split_path)
    features = tmp_path / "features.tsv"
    _, expected = plan_tabular_inputs(
        source_bytes=source.read_bytes(), table_path=source, target_column="target", feature_columns=["x"],
        seed=23, test_fraction=0.5, objective="independent_rows", unit_column="id",
        model_settings={}, prepared_table_path=str(features),
    )
    fields, rows = _tabular.read_rows(source)
    plan = fit_standardization_plan(
        rows=rows, table_path=source, target_column="target", split_manifest=split, feature_columns=["x"],
    )
    # Deliberately leak both held-out rows and make all the downstream hashes agree.
    stats = fit_column([float(row["x"]) for row in rows], "x")
    assert plan["statistics"]["x"] != stats
    plan["statistics"]["x"] = stats
    for index, row in enumerate(rows):
        row["x"] = repr((float(row["x"]) - stats["mean"]) / stats["scale"])
        row["split_set"] = "train" if index in split["train_rows"] else "test"
    plan["prepared_table_sha256"] = table_sha256(rows, prepared=True)
    plan["plan_sha256"] = plan_sha256(plan)
    plan_path = _tabular.write_json(tmp_path / "plan.json", plan)
    _tabular.write_rows(features, fieldnames=[*fields, "split_set"], rows=rows)
    args[1] = str(features)
    model, report = tmp_path / "model.json", tmp_path / "report.json"
    train = ["model", "train", *args, "--plan", str(plan_path), "--output", str(model)]
    evaluate = ["model", "evaluate", *args, "--model", str(model), "--output", str(report)]
    pin = ["--expected-training-sha256", expected]
    assert main([*train, *pin]) == 1
    assert not model.exists()
    assert main(train) == 0
    assert main([*evaluate, *pin]) == 1
    assert not report.exists()
    assert main(evaluate) == 0


def test_grouped_report_uses_test_units_and_preserves_absent_profiles() -> None:
    from research_platform.analysis.prep import fit_standardization_plan

    rows = [{"id": i, "x": str(j), "target": label}
            for j, (i, label) in enumerate(zip("012344", "001101", strict=True))]
    options = dict(rows=rows, target_column="target", table_path="source.tsv")
    split = create_split_manifest(**options, seed=0, test_fraction=0.4, objective="new_groups", unit_column="id")
    inputs = dict(**options, split_manifest=split)
    with pytest.raises(ValueError, match="unit"):
        fit_standardization_plan(**inputs, feature_columns=["id"])
    with pytest.raises(ValueError, match="unit"):
        fit_partition_model(**inputs, kind="logistic_regression", feature_columns=["id"])
    model = fit_partition_model(**inputs, kind="logistic_regression", feature_columns=["x"])
    report = evaluate_partition_model(**inputs, task="classification", model=model)
    assert report["counts"] == split["counts"]
    assert report["objective"] == "new_groups" and report["unit_column"] == "id"
    intervals = report["uncertainty"]
    assert intervals["weighting"] == "per_row" and intervals["unit_count"] == 2
    assert intervals["absent_strata"] == ["mixed"]
    assert set(intervals["intervals"]) == {"accuracy"}
    report["counts"]["test"]["class_rows"]["0"] = 99
    assert split["counts"]["test"]["class_rows"]["0"] == 1


def test_binned_regression_reuses_original_ranks_for_test_intervals() -> None:
    from research_platform.ml.uncertainty import bootstrap_prediction_intervals

    rows = [{"id": str(i), "x": str(i % 5), "target": label} for i, label in enumerate("333333331111")]
    data = dict(rows=rows, table_path="table.tsv", target_column="target")
    split = create_split_manifest(
        **data, objective="independent_rows", unit_column="id", seed=23, test_fraction=0.5,
        split_strategy="stratified_binned", stratify_bin_count=3,
    )
    model = fit_partition_model(**data, split_manifest=split, kind="elastic_net_regression", feature_columns=["x"])
    report = evaluate_partition_model(
        **data, split_manifest=split, task="regression", model=model, bootstrap_iterations=80, bootstrap_seed=5,
    )
    expected = bootstrap_prediction_intervals(
        task="regression", actuals=[p["actual"] for p in report["predictions"]],
        predictions=[p["predicted"] for p in report["predictions"]],
        units=[str(i) for i in split["test_rows"]],
        strata=[("bin-2", "bin-3", "bin-1")[i // 4] for i in split["test_rows"]],
        iterations=80, seed=5,
    )
    assert {k: report["uncertainty"][k] for k in expected} == expected
    assert report["metrics"]["r2_ci_reason"] == "not_requested"


@pytest.mark.parametrize("command", ["model", "regression"])
def test_model_and_report_bind_complete_fit_after_relocation(tmp_path: Path, command: str) -> None:
    args = _inputs(tmp_path)
    path, out = tmp_path / "model.json", tmp_path / "test.json"
    assert main([command, "train", *args, "--feature-columns", "x", "--output", str(path)]) == 0
    model = _tabular.read_json(path)
    split = _tabular.read_json(tmp_path / "split.json")
    assert model["schema_version"] == 1
    assert model["model_sha256"] == _digest(model)
    assert model["plan_sha256"] is None
    assert model["split_sha256"] == split["split_sha256"]
    assert model["input_table_sha256"] == split["table_sha256"]
    if command == "regression":
        assert "positive_label" not in model and "negative_label" not in model
    path.write_text(json.dumps({**model, "table_path": "elsewhere.tsv"}))
    assert main([command, "evaluate", *args, "--model", str(path), "--output", str(out)]) == 0
    report = _tabular.read_json(out)
    for field in ("model_sha256", "plan_sha256", "split_sha256", "input_table_sha256"):
        assert report[field] == model[field]
    assert report["metrics"]["test_count"] == len(split["test_rows"])
    assert [p["row_number"] for p in report["predictions"]] == split["test_rows"]


@pytest.mark.parametrize("change", [
    {"weights": {"x": 9.0}}, {"training_metrics": {"accuracy": 0.123}}, {"iterations": 1},
    {"feature_columns": None}, {"feature_columns": [[]]}, {"feature_columns": ["unknown"]},
    {"plan_sha256": "a" * 64}, {"kind": []}, {"schema_version": True}, {"extra": 1},
    {"positive_label": "0", "negative_label": "1"},
])
def test_evaluation_rejects_changed_model_without_writing(tmp_path: Path, change: dict[str, Any]) -> None:
    args = _inputs(tmp_path)
    path, out = tmp_path / "model.json", tmp_path / "test.json"
    assert main(["model", "train", *args, "--feature-columns", "x", "--output", str(path)]) == 0
    path.write_text(json.dumps({**_tabular.read_json(path), **change}))
    assert main(["model", "evaluate", *args, "--model", str(path), "--output", str(out)]) == 1
    assert not out.exists()


@pytest.mark.parametrize("label", ["0.5", "1.1", "01", "１", "1.0", " 1"])
def test_implicit_binary_targets_require_literal_zero_or_one(tmp_path: Path, label: str) -> None:
    args = _inputs(tmp_path, labels=["0", "0", label, label])
    out = tmp_path / "model.json"
    assert main(["model", "train", *args, "--feature-columns", "x", "--output", str(out)]) == 1
    assert not out.exists()


@pytest.mark.parametrize("kind,option,value", [
    ("elastic_net_regression", "--n-estimators", "200"),
    ("xgboost_regression", "--alpha", "1.0"),
])
def test_regression_rejects_inapplicable_flags_even_at_default(
    tmp_path: Path, kind: str, option: str, value: str, capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "model.json"
    assert main([
        "regression", "train", *_inputs(tmp_path), "--feature-columns", "x",
        "--kind", kind, option, value, "--output", str(out),
    ]) == 1
    assert option in capsys.readouterr().err
    assert not out.exists()


def test_one_step_uses_train_rows_only_and_scores_in_table_order() -> None:
    values = zip(["8", "-1", "1", "-8"], "0011", strict=True)
    rows = [{"id": str(i), "x": x, "target": y} for i, (x, y) in enumerate(values)]
    split = create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows, target_column="target", table_path="table.tsv", seed=23, test_fraction=0.5,
    )
    assert split["train_rows"] == [1, 2]
    inputs = dict(rows=rows, split_manifest=split, target_column="target", table_path="table.tsv")
    model = fit_partition_model(**inputs, feature_columns=["x"], kind="logistic_regression", iterations=1)
    # At zero weights each training row contributes -0.5 to the gradient.
    assert model["weights"] == {"x": 0.1}
    assert model["intercept"] == 0
    assert model["training_metrics"] == {"accuracy": 1.0}
    report = evaluate_partition_model(**inputs, task="classification", model=model)
    assert report["metrics"]["accuracy"] == 0
    assert [(p["actual"], p["predicted"]) for p in report["predictions"]] == [(0, 1), (1, 0)]
    assert [p["probability"] for p in report["predictions"]] == pytest.approx(
        [0.6899744811276125, 0.31002551887238755], abs=1e-15,
    )


@pytest.mark.parametrize("mutation", [
    "unbound", "legacy_coordinates", "missing_metric", "extra_metric", "train_count", "extra_field",
    "unknown_feature", "invalid_version", "wrong_task", "wrong_plan", "boolean_intercept",
])
def test_rehashed_regression_model_still_requires_complete_valid_schema(tmp_path: Path, mutation: str) -> None:
    args = _inputs(tmp_path)
    path, out = tmp_path / "model.json", tmp_path / "test.json"
    assert main(["regression", "train", *args, "--feature-columns", "x", "--output", str(path)]) == 0
    model = _tabular.read_json(path)
    if mutation == "legacy_coordinates":
        for key in ("coordinate_system", "feature_offsets", "target_offset", "shifted_intercept"):
            del model[key]
    elif mutation == "missing_metric":
        del model["training_metrics"]["mae"]
    elif mutation == "extra_metric":
        model["training_metrics"]["accuracy"] = 1
    elif mutation == "train_count":
        model["training_metrics"]["train_count"] += 1
    elif mutation == "extra_field":
        model["n_estimators"] = 200
    elif mutation == "unknown_feature":
        model["feature_columns"] = ["absent"]
    elif mutation == "invalid_version":
        model["schema_version"] = True
    elif mutation == "wrong_plan":
        model["plan_sha256"] = "0" * 64
    elif mutation == "boolean_intercept":
        model["intercept"] = False
    model["model_sha256"] = _digest(model)
    if mutation == "unbound":
        del model["model_sha256"]
    path.write_text(json.dumps(model))
    command = "model" if mutation == "wrong_task" else "regression"
    assert main([command, "evaluate", *args, "--model", str(path), "--output", str(out)]) == 1
    assert not out.exists()


def test_held_out_binary_labels_checked_at_fit() -> None:
    rows = [{"id": f"row-{i}", "x": str(i), "target": label} for i, label in enumerate(["0", "1.1", "0", "1"])]
    split = create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows, target_column="target", table_path="data.tsv", seed=2, test_fraction=0.5, split_strategy="random",
    )
    assert 1 in split["test_rows"]
    with pytest.raises(ValueError, match="row 2"):
        fit_partition_model(
            rows=rows, split_manifest=split, target_column="target", table_path="data.tsv",
            kind="logistic_regression", feature_columns=["x"],
        )


def test_xgboost_partition_roundtrip_with_simulated_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from unittest.mock import Mock

    backend = Mock()
    backend.DMatrix.side_effect = lambda matrix, feature_names: matrix
    fitted = backend.XGBRegressor.return_value.get_booster.return_value
    fitted.feature_names = ["x"]
    fitted.save_raw.return_value = b"booster"
    booster = backend.Booster.return_value
    booster.feature_names = ["x"]
    booster.num_features.return_value = 1
    booster.num_boosted_rounds.return_value = 3
    booster.save_config.return_value = '{"learner":{"objective":{"name":"reg:squarederror"}}}'
    booster.predict.side_effect = lambda matrix: matrix[:, 0]
    monkeypatch.setitem(sys.modules, "xgboost", backend)

    args = _inputs(tmp_path)
    path, out = tmp_path / "model.json", tmp_path / "test.json"
    assert main([
        "regression", "train", *args, "--feature-columns", "x", "--kind", "xgboost_regression",
        "--n-estimators", "3", "--output", str(path),
    ]) == 0
    model = _tabular.read_json(path)
    assert model["model_sha256"] == _digest(model)
    assert model["n_estimators"] == 3 and model["learning_rate"] == 0.1
    evaluate = ["regression", "evaluate", *args, "--model", str(path), "--output"]
    assert main([*evaluate, str(out)]) == 0
    assert _tabular.read_json(out)["model_sha256"] == model["model_sha256"]
    booster.reset_mock()
    path.write_text(json.dumps({**model, "booster": "bmV3"}))
    assert main([*evaluate, str(tmp_path / "invalid.json")]) == 1
    booster.load_model.assert_not_called()


@pytest.mark.parametrize("ratio", ["1e-999", "1e-500", "0", "0e-999", "-0.0"])
def test_elastic_net_distinguishes_exact_zero_from_underflow(
    tmp_path: Path, ratio: str, capsys: pytest.CaptureFixture[str],
) -> None:
    rows = [{"id": f"row-{i}", "x": str(i), "target": "1"} for i in range(4)]
    split = create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows, table_path="data.tsv", target_column="target", seed=23, test_fraction=0.5, split_strategy="random",
    )
    table = _tabular.write_rows(tmp_path / "data.tsv", fieldnames=list(rows[0]), rows=rows)
    manifest = _tabular.write_json(tmp_path / "split.json", split)
    out = tmp_path / "model.json"
    args = [
        "regression", "train", "--table", str(table), "--split", str(manifest), "--target-column", "target",
        "--feature-columns", "x", "--l1-ratio", ratio, "--output", str(out),
    ]
    if ratio.startswith("1e"):
        with pytest.raises(SystemExit) as error:
            main(args)
        assert error.value.code == 2
        assert "--l1-ratio" in capsys.readouterr().err
        assert not out.exists()
    else:
        assert main(args) == 0
        assert _tabular.read_json(out)["l1_ratio"] == 0.0


@pytest.mark.parametrize("task,kind", [
    ("classification", "logistic_regression"), ("regression", "elastic_net_regression"),
])
def test_predictions_retain_source_indices_in_table_order(task: str, kind: str) -> None:
    from research_platform.analysis._identity import split_sha256

    rows = [{"id": f"row-{i}", "x": str(i), "target": label} for i, label in enumerate("0011")]
    split = create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows, target_column="target", table_path="data.tsv", seed=23, test_fraction=0.5,
    )
    inputs = dict(rows=rows, target_column="target", table_path="data.tsv", split_manifest=split)
    model = fit_partition_model(**inputs, kind=kind, feature_columns=["x"])
    report = evaluate_partition_model(**inputs, task=task, model=model)
    assert [(p["row_number"], p["actual"]) for p in report["predictions"]] == [(0, 0), (3, 1)]
    split["test_rows"].reverse()
    split["split_sha256"] = split_sha256(split)
    with pytest.raises(ValueError, match="order"):
        evaluate_partition_model(**inputs, task=task, model=model)


@pytest.mark.parametrize("stage", [("prep", "fit"), ("model", "train"), ("regression", "train")])
def test_repeated_predictor_arguments_still_require_unique_names(
    tmp_path: Path, stage: tuple[str, str], capsys: pytest.CaptureFixture[str],
) -> None:
    args = _inputs(tmp_path)
    output = tmp_path / "result.json"
    assert main([*stage, *args, "--feature-columns=x", "--feature-columns=x", "--output", str(output)]) != 0
    assert "Duplicate feature columns" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("settings", [
    [], {"kind": "alien"}, {"feature_columns": ["y", "x"]}, {"iteration": 100}, {"unknown": 1},
])
def test_input_validation_rejects_inconsistent_logistic_settings(settings: Any) -> None:
    from research_platform.analysis.prediction import validate_tabular_inputs

    with pytest.raises(ValueError):
        validate_tabular_inputs(
            source_bytes=b"id\tx\ty\ttarget\na\t0\t1\t0\nb\t1\t1\t0\nc\t2\t2\t1\nd\t3\t2\t1\n",
            table_path="data.tsv", target_column="target", feature_columns=["x", "y"],
            objective="independent_rows", unit_column="id", seed=23, test_fraction=0.5, model_settings=settings,
        )


def test_binary_input_validation_checks_all_rows_without_fitting(monkeypatch: pytest.MonkeyPatch) -> None:
    from research_platform.analysis import prediction

    def no_fit(**kwargs):
        pytest.fail("Input validation must not fit an estimator.")

    monkeypatch.setattr(prediction, "fit_logistic_regression", no_fit)
    data = b"id\tx\ttarget\na\t0\tA\nb\t1\tA\nc\t2\tB\nd\t3\tB\n"
    options = dict(
        objective="new_groups", unit_column="id", table_path="data.tsv", target_column="target",
        feature_columns=["x"], seed=23, test_fraction=0.5,
    )
    assert prediction.validate_tabular_inputs(source_bytes=data, **options) is None
    assert prediction.validate_tabular_inputs(source_bytes=data, model_settings={"positive_label": "B"}, **options) == "B"
    with pytest.raises(ValueError, match="numeric"):
        prediction.validate_tabular_inputs(source_bytes=data.replace(b"0\tA", b"1e-900\tA"), **options)
    with pytest.raises(ValueError, match="positive"):
        prediction.validate_tabular_inputs(source_bytes=data, model_settings={}, **options)
    with pytest.raises(ValueError, match="batch size"):
        prediction.validate_tabular_inputs(
            source_bytes=data + data.split(b"\n", 1)[1],
            model_settings={"learning_rate": 1e-323, "positive_label": "B"},
            **options,
        )


def test_prepared_training_carries_both_labels_into_the_report(tmp_path: Path) -> None:
    args = _inputs(tmp_path, labels=["case", "case", "control", "control"])
    plan = tmp_path / "plan.json"
    prepared = tmp_path / "prepared.tsv"
    model, report = tmp_path / "model.json", tmp_path / "report.json"
    assert main(["prep", "fit", *args, "--feature-columns", "x", "--output", str(plan)]) == 0
    assert main([
        "prep", "apply", "--table", str(tmp_path / "data.tsv"), "--split", str(tmp_path / "split.json"),
        "--plan", str(plan), "--output", str(prepared),
    ]) == 0
    shared = ["--table", str(prepared), "--split", str(tmp_path / "split.json"), "--target-column", "target"]
    assert main([
        "model", "train", *shared, "--plan", str(plan), "--positive-label", "case", "--output", str(model),
    ]) == 0
    assert main(["model", "evaluate", *shared, "--model", str(model), "--output", str(report)]) == 0
    scored = _tabular.read_json(report)
    assert (scored["positive_label"], scored["negative_label"]) == ("case", "control")
    assert [p["actual"] for p in scored["predictions"]] == [1, 0]

    from research_platform.analysis.prediction import validate_tabular_model

    _, rows = _tabular.read_rows(prepared)
    reviewed = dict(
        model_bytes=model.read_bytes(), rows=rows, split_manifest=_tabular.read_json(tmp_path / "split.json"),
        plan=_tabular.read_json(plan), target_column="target", feature_columns=["x"], table_path=str(prepared),
        kind="logistic_regression", learning_rate=0.2, iterations=350,
    )
    validate_tabular_model(**reviewed, positive_label="case")
    with pytest.raises(ValueError, match="reviewed"):
        validate_tabular_model(**reviewed, positive_label="control")


@pytest.mark.parametrize("negative,positive", [
    ("0", "1"), ("1", "0"), ("no", "yes"), ("1.0", "1"), ("01", "１"), ("é", "e\u0301"),
    ("case", "Case"), ("-1", "study group"), ("1e-999", "-2"), ("0", "--flag"),
    ("A\u00a0B", "🥼\u200d⚕️"),
])
def test_cli_preserves_exact_binary_class_meaning(tmp_path: Path, negative: str, positive: str) -> None:
    args = _inputs(tmp_path, labels=[negative, negative, positive, positive])
    path, out = tmp_path / "model.json", tmp_path / "test.json"
    assert main([
        "model", "train", *args, "--feature-columns", "x", f"--positive-label={positive}", "--output", str(path),
    ]) == 0
    model = _tabular.read_json(path)
    assert model["model_sha256"] == _digest(model)
    assert main(["model", "evaluate", *args, "--model", str(path), "--output", str(out)]) == 0
    report = _tabular.read_json(out)
    for document in (model, report):
        assert document["positive_label"] == positive
        assert document["negative_label"] == negative
    assert [(p["actual"], p["predicted"]) for p in report["predictions"]] == [(0, 0), (1, 1)]


def test_reversing_binary_direction_changes_fitted_sign_and_complements_probabilities() -> None:
    values = zip(["-2", "-1", "1", "2"], "0011", strict=True)
    rows = [{"id": str(i), "x": x, "target": y} for i, (x, y) in enumerate(values)]
    split = create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows, target_column="target", table_path="table.tsv", seed=23, test_fraction=0.5,
    )
    inputs = dict(rows=rows, split_manifest=split, target_column="target", table_path="table.tsv")
    training = dict(**inputs, feature_columns=["x"], kind="logistic_regression", iterations=1)
    default = fit_partition_model(**training)
    assert (default["positive_label"], default["negative_label"]) == ("1", "0")
    assert fit_partition_model(**training, positive_label="1") == default
    reverse = fit_partition_model(**training, positive_label="0")
    assert default["weights"]["x"] == -reverse["weights"]["x"] == 0.1
    original = evaluate_partition_model(**inputs, task="classification", model=default)
    flipped = evaluate_partition_model(**inputs, task="classification", model=reverse)
    for a, b in zip(original["predictions"], flipped["predictions"], strict=True):
        assert a["actual"] == 1 - b["actual"]
        assert a["predicted"] == 1 - b["predicted"]
        assert a["probability"] == pytest.approx(1 - b["probability"], abs=1e-15)
    with pytest.raises(ValueError):
        evaluate_partition_model(**inputs, task="classification", model=default, positive_label="0")
    with pytest.raises(ValueError):
        fit_partition_model(**inputs, feature_columns=["x"], kind="elastic_net_regression", positive_label="1")


@pytest.mark.parametrize("label", [
    " yes", "yes ", "ab\x00c", "a\tb", "a\x7fb", "a\x85b", "a\u2028b", "a\u2029b",
    "NaN", "-nAn", "+Inf", "inf", "+INFINITY", "-infinity",
])
def test_binary_training_rejects_invalid_class_text(tmp_path: Path, label: str) -> None:
    args = _inputs(tmp_path, labels=[label, label, "yes", "yes"])
    out = tmp_path / "model.json"
    assert main([
        "model", "train", *args, "--feature-columns", "x", "--positive-label=yes", "--output", str(out),
    ]) == 1
    assert not out.exists()


@pytest.mark.parametrize("change", [
    {"positive_label": None}, {"positive_label": True}, {"positive_label": ["1"]},
    {"negative_label": "1"}, {"negative_label": 0}, {"negative_label": "other"}, {"positive_label": "other"},
    {},
])
def test_evaluation_checks_rehashed_class_pair(tmp_path: Path, change: dict[str, Any]) -> None:
    args = _inputs(tmp_path)
    path, out = tmp_path / "model.json", tmp_path / "test.json"
    assert main(["model", "train", *args, "--feature-columns", "x", "--output", str(path)]) == 0
    model = _tabular.read_json(path) | change
    if not change:
        del model["positive_label"], model["negative_label"]
    model["model_sha256"] = _digest(model)
    path.write_text(json.dumps(model))
    assert main(["model", "evaluate", *args, "--model", str(path), "--output", str(out)]) == 1
    assert not out.exists()


@pytest.mark.parametrize("options", [
    [], ["--positive-label", ""], ["--positive-label", "Yes"],
])
def test_noncanonical_classes_require_one_exact_choice(
    tmp_path: Path, options: list[str], capsys: pytest.CaptureFixture[str],
) -> None:
    args = _inputs(tmp_path, labels=["no", "no", "yes", "yes"])
    out = tmp_path / "model.json"
    assert main(["model", "train", *args, "--feature-columns", "x", *options, "--output", str(out)]) == 1
    assert "--positive-label" in capsys.readouterr().err
    assert not out.exists()


def test_class_present_only_in_holdout_cannot_supply_a_training_class() -> None:
    rows = [{"id": f"row-{i}", "x": str(i), "target": label} for i, label in enumerate(["no", "yes", "yes", "no"])]
    split = create_split_manifest(
        objective="independent_rows", unit_column="id",
        rows=rows, target_column="target", table_path="table.tsv", seed=2, test_fraction=0.5, split_strategy="random",
    )
    assert split["train_rows"] == [0, 3]
    with pytest.raises(ValueError, match="both classes in training"):
        fit_partition_model(
            rows=rows, split_manifest=split, target_column="target", table_path="table.tsv",
            kind="logistic_regression", feature_columns=["x"], positive_label="yes",
        )
