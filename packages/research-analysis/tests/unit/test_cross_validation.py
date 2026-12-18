from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from statistics import mean, pstdev

import pytest

from research_platform.analysis import _tabular
from research_platform.analysis.cli import main
from research_platform.analysis.cross_validation import cross_validate_partition_model
from research_platform.analysis.splits import create_split_manifest


def _rows():
    return [
        {"id": f"00{i}", "x": str(i * 2 + j), "z": str(j), "label": ("no", "yes")[j % 2],
         "score": str(i * i - j)}
        for i in range(9) for j in range(i % 3 + 2)
    ]


def _inputs(rows, target="label", *, strategy="random", objective="new_groups"):
    split = create_split_manifest(
        rows=rows, table_path="data.tsv", target_column=target, seed=23, test_fraction=0.25,
        unit_column="id", objective=objective, split_strategy=strategy,
        **({"stratify_bin_count": 2} if strategy == "stratified_binned" else {}),
    )
    return dict(rows=rows, split_manifest=split, table_path="data.tsv", target_column=target, feature_columns=["z", "x"])


@pytest.mark.parametrize("command", ["model", "regression"])
def test_cross_validate_cli_checks_pins_and_publishes_once(tmp_path: Path, command: str):
    rows = _rows()
    binary = command == "model"
    inputs = _inputs(rows, "label" if binary else "score")
    path = _tabular.write_rows(tmp_path / "data.tsv", fieldnames=list(rows[0]), rows=rows)
    split = _tabular.write_json(tmp_path / "split.json", inputs["split_manifest"])
    out = tmp_path / "cv.json"
    args = [
        command, "cross-validate", "--table", str(path), "--split", str(split), "--output", str(out),
        "--feature-columns", "z", "x", "--folds", "3", "--standardize",
        "--expected-table-sha256", hashlib.sha256(path.read_bytes()).hexdigest(),
        "--expected-split-sha256", hashlib.sha256(split.read_bytes()).hexdigest(),
        *(["--positive-label", "no", "--iterations", "4"] if binary else ["--alpha", "2"]),
    ]
    for option in ("--expected-table-sha256", "--expected-split-sha256"):
        bad = args.copy()
        bad[bad.index(option) + 1] = "0" * 64
        assert main(bad) == 1
        assert not out.exists()
    assert main(args) == 0
    report = _tabular.read_json(out)
    assert report["settings"] == (
        {"learning_rate": 0.2, "iterations": 4} if binary else
        {"alpha": 2.0, "l1_ratio": 0.5, "random_state": 23, "max_iter": 1000}
    )
    assert report["feature_columns"] == ["z", "x"]
    assert report["split_sha256"] == inputs["split_manifest"]["split_sha256"]
    assert report["input_table_sha256"] == inputs["split_manifest"]["table_sha256"]
    assert report["fold_count"] == 3 and report["standardize"] is True
    assert main(args) == 1
    assert _tabular.read_json(out) == report


@pytest.mark.parametrize("command", ["model", "regression"])
def test_repeated_predictor_lists_preserve_option_like_names(tmp_path, capsys, command):
    rows = _rows()
    for row in rows:
        row["-x"] = row.pop("x")
        row["--standardize"] = str(int(row["-x"]) % 5)
    binary = command == "model"
    inputs = _inputs(rows, "label" if binary else "score")
    path = _tabular.write_rows(tmp_path / "data.tsv", fieldnames=list(rows[0]), rows=rows)
    split = _tabular.write_json(tmp_path / "split.json", inputs["split_manifest"])
    out = tmp_path / "cv.json"
    args = [
        command, "cross-validate", "--table", str(path), "--split", str(split), "--output", str(out),
        "--folds", "3", "--feature-columns=-x", "--feature-columns=z", "--feature-columns=--standardize",
        *(["--positive-label", "no"] if binary else []),
    ]
    assert main([*args, "--feature-columns=-x"]) == 1
    assert "Duplicate feature columns" in capsys.readouterr().err
    assert not out.exists()
    assert main(args) == 0
    report = _tabular.read_json(out)
    assert report["feature_columns"] == ["-x", "z", "--standardize"]
    assert report["standardize"] is False


def test_raw_grouped_binary_cli_distinguishes_probability_just_below_half(tmp_path):
    rows = [{"id": str(i), "x": value, "label": label} for i in range(10)
            for value, label in [("-2e-9", "fail"), ("2e-9", "pass")]]
    table = _tabular.write_rows(tmp_path / "data.tsv", fieldnames=list(rows[0]), rows=rows)
    split = create_split_manifest(
        rows=rows, table_path=table, target_column="label", seed=23, test_fraction=.3,
        objective="new_groups", unit_column="id", split_strategy="random",
    )
    manifest = _tabular.write_json(tmp_path / "split.json", split)
    inputs = ["--table", str(table), "--split", str(manifest)]
    settings = ["--feature-columns", "x", "--positive-label", "pass"]
    cv, model, test = (tmp_path / name for name in ("cv.json", "model.json", "test.json"))
    assert main(["model", "cross-validate", *inputs, *settings, "--folds", "3", "--output", str(cv)]) == 0
    assert main(["model", "train", *inputs, *settings, "--output", str(model)]) == 0
    assert main(["model", "evaluate", *inputs, "--model", str(model), "--output", str(test)]) == 0
    assert _tabular.read_json(model)["training_metrics"]["accuracy"] == 1
    for path in (cv, test):
        report = _tabular.read_json(path)
        assert report["metrics"]["accuracy"] == 1
        for p in report["predictions"]:
            assert (p["probability"] >= .5) == p["predicted"] == p["actual"]


def test_binary_fold_assignment_statistics_and_pooled_scores():
    rows = _rows()
    inputs = _inputs(rows, strategy="stratified_binary")
    split = inputs["split_manifest"]
    report = cross_validate_partition_model(**inputs, folds=3, kind="logistic_regression", positive_label="no", standardize=True, iterations=1)
    assert (report["positive_label"], report["negative_label"]) == ("no", "yes")
    assert report["fold_seed"] == random.Random("folds:23").getrandbits(53)
    assert report["split_seed"] == 23
    train = split["train_rows"]
    predictions = report["predictions"]
    assert [p["row_number"] for p in predictions] == train
    assert [p["actual"] for p in predictions] == [int(rows[i]["label"] == "no") for i in train]
    assert report["metrics"]["accuracy"] == mean(p["predicted"] == p["actual"] for p in predictions)
    assert report["metrics"]["log_loss"] == pytest.approx(mean(
        -math.log(p["probability"] if p["actual"] else 1 - p["probability"]) for p in predictions
    ))
    assert "test_count" not in json.dumps(report)
    assert "uncertainty" not in report
    assert len({fold["counts"]["validation"]["rows"] for fold in report["folds"]}) > 1
    for fold in report["folds"]:
        validation = [p["row_number"] for p in predictions if p["fold"] == fold["fold"]]
        fit = sorted(set(train) - set(validation))
        assert {rows[i]["id"] for i in fit}.isdisjoint(rows[i]["id"] for i in validation)
        for name, indices in (("train", fit), ("validation", validation)):
            assert fold["counts"][name] == {"rows": len(indices), "units": len({rows[i]["id"] for i in indices})}
            assert {rows[i]["label"] for i in indices} == {"yes", "no"}
        values = [float(rows[i]["x"]) for i in fit]
        assert fold["statistics"]["x"]["mean"] == mean(values)
        assert fold["statistics"]["x"]["scale"] == pstdev(values)


@pytest.mark.parametrize("target", ["label", "score"])
def test_final_test_values_cannot_influence_validation(target):
    rows = _rows()
    inputs = _inputs(rows, target)
    settings = dict(folds=3, standardize=True)
    if target == "label":
        settings.update(kind="logistic_regression", positive_label="yes")
    else:
        settings.update(kind="elastic_net_regression")
    first = cross_validate_partition_model(**inputs, **settings)
    for index in inputs["split_manifest"]["test_rows"]:
        rows[index]["x"] = "unavailable"
        rows[index][target] = "unseen"
    with pytest.raises(ValueError, match="split"):
        cross_validate_partition_model(**inputs, **settings)
    second = cross_validate_partition_model(**_inputs(rows, target), **settings)
    for key in ("folds", "predictions", "metrics"):
        assert first[key] == second[key]
    assert first["split_sha256"] != second["split_sha256"]


def test_change_to_one_validation_row_does_not_influence_its_peers():
    rows = _rows()
    settings = dict(kind="elastic_net_regression", folds=3, standardize=True)
    first = cross_validate_partition_model(**_inputs(rows, "score"), **settings)
    changed = first["predictions"][0]
    fold = changed["fold"]
    rows[changed["row_number"]].update(x="10000", score="10000")
    second = cross_validate_partition_model(**_inputs(rows, "score"), **settings)
    assert first["folds"][fold - 1]["statistics"] == second["folds"][fold - 1]["statistics"]
    peers = [i for i, p in enumerate(first["predictions"]) if i and p["fold"] == fold]
    assert peers and all(first["predictions"][i] == second["predictions"][i] for i in peers)


def test_binned_outer_regression_allows_singleton_validation_rows():
    rows = [dict(row, id=str(i)) for i, row in enumerate(_rows()[:6])]
    inputs = _inputs(rows, "score", objective="independent_rows", strategy="stratified_binned")
    result = cross_validate_partition_model(**inputs, kind="elastic_net_regression", folds=4)
    assert all(f["metrics"]["r2"] is None and f["metrics"]["r2_reason"] == "insufficient_rows" for f in result["folds"])
    assert all("statistics" not in f for f in result["folds"])
    assert "r2_ci" not in json.dumps(result)
    residuals = [p["actual"] - p["predicted"] for p in result["predictions"]]
    assert [p["residual"] for p in result["predictions"]] == residuals
    assert result["metrics"]["mse"] == pytest.approx(mean(r * r for r in residuals))
    assert result["metrics"]["r2"] is not None


@pytest.mark.parametrize("changes", [
    {"folds": True}, {"folds": 2.0}, {"folds": 1}, {"folds": 10}, {"standardize": 1},
    {"feature_columns": ["id"]}, {"target_column": "other"}, {"kind": "xgboost_regression", "alpha": 1},
    {"n_estimators": 200}, {"kind": "logistic_regression", "alpha": 1}, {"positive_label": "x"},
    {"plan": {}}, {"bootstrap_iterations": 1},
])
def test_invalid_options_rejected(changes):
    options = dict(**_inputs(_rows(), "score"), kind="elastic_net_regression", folds=3)
    with pytest.raises(ValueError):
        cross_validate_partition_model(**(options | changes))


def test_binary_folds_require_support_from_distinct_training_units():
    rows = [{"id": str(i), "label": label, "x": str(i), "z": "0"} for i, label in enumerate("00111111")]
    inputs = _inputs(rows, strategy="stratified_binary", objective="independent_rows")
    with pytest.raises(ValueError, match="class occurs in only 1"):
        cross_validate_partition_model(**inputs, folds=2, kind="logistic_regression")


def test_binary_orientation_does_not_redraw_folds():
    inputs = _inputs(_rows())
    options = dict(**inputs, folds=3, kind="logistic_regression", iterations=1)
    original = cross_validate_partition_model(**options, positive_label="yes")
    reverse = cross_validate_partition_model(**options, positive_label="no")
    for a, b in zip(original["predictions"], reverse["predictions"], strict=True):
        assert (a["fold"], a["row_number"]) == (b["fold"], b["row_number"])
        assert a["actual"] + b["actual"] == 1
        assert a["probability"] + b["probability"] == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("extra", [
    ["--table", "other.tsv"], ["--folds", "2"], ["--iterations", "1"],
    ["--positive-label", "no"], ["--standardize"], ["--plan", "p.json"], ["--model", "m.json"],
    ["--bootstrap-iterations", "1000"],
])
def test_parser_rejects_repeated_or_unrelated_inputs(extra):
    with pytest.raises(SystemExit) as error:
        main([
            "model", "cross-validate", "--table", "input.tsv", "--split", "split.json",
            "--feature-columns", "x", "--folds", "2", "--standardize", "--iterations", "1",
            "--positive-label", "yes", "--output", "result.json", *extra,
        ])
    assert error.value.code == 2


def test_optional_xgboost_fits_a_fresh_booster_for_each_fold(monkeypatch):
    import sys
    from unittest.mock import Mock

    backend = Mock()
    backend.DMatrix.side_effect = lambda matrix, feature_names: matrix
    fitted = backend.XGBRegressor.return_value.get_booster.return_value
    fitted.feature_names = ["z", "x"]
    fitted.save_raw.return_value = b"booster"
    loaded = backend.Booster.return_value
    loaded.feature_names = ["z", "x"]
    loaded.num_features.return_value = 2
    loaded.num_boosted_rounds.return_value = 3
    loaded.save_config.return_value = '{"learner":{"objective":{"name":"reg:squarederror"}}}'
    loaded.predict.side_effect = lambda data: data[:, 1]
    monkeypatch.setitem(sys.modules, "xgboost", backend)
    rows = _rows()
    report = cross_validate_partition_model(
        **_inputs(rows, "score"), kind="xgboost_regression", n_estimators=3, folds=4,
    )
    assert report["settings"]["n_estimators"] == 3
    assert backend.XGBRegressor.call_count == 4
    for item in report["predictions"]:
        assert item["predicted"] == float(rows[item["row_number"]]["x"])


def test_xgboost_predictions_match_direct_fits_on_training_complements():
    xgb = pytest.importorskip("xgboost")
    import numpy as np

    rows = _rows()
    inputs = _inputs(rows, "score")
    settings = dict(n_estimators=5, max_depth=2, learning_rate=0.3, random_state=31, subsample=1, colsample_bytree=1)
    report = cross_validate_partition_model(**inputs, kind="xgboost_regression", folds=3, **settings)
    x = np.array([[row["z"], row["x"]] for row in rows], dtype=np.float32)
    y = np.array([row["score"] for row in rows], dtype=np.float32)
    train = inputs["split_manifest"]["train_rows"]
    assert [p["row_number"] for p in report["predictions"]] == train
    for fold in range(1, 4):
        held = [p for p in report["predictions"] if p["fold"] == fold]
        indices = [p["row_number"] for p in held]
        complement = sorted(set(train) - set(indices))
        model = xgb.XGBRegressor(objective="reg:squarederror", **settings)
        model.fit(x[complement], y[complement])
        assert [p["predicted"] for p in held] == pytest.approx(model.predict(x[indices]))
