from __future__ import annotations

import json
import math
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from research_platform.ml.evaluate import evaluate_regression_model, evaluate_xgboost_regression
from research_platform.ml.metrics import mean_squared_error
from research_platform.ml.train import fit_regression_model, fit_xgboost_regression, predict_regression


@pytest.fixture
def backend(monkeypatch):
    module = Mock()
    module.DMatrix.side_effect = lambda data, feature_names: np.asarray(data)
    loaded = module.Booster.return_value
    loaded.feature_names = ["b", "a"]
    loaded.num_features.return_value = 2
    loaded.num_boosted_rounds.return_value = 3
    loaded.save_config.return_value = '{"learner":{"objective":{"name":"reg:squarederror"}}}'
    loaded.predict.side_effect = lambda data: data[:, 0] - 2 * data[:, 1]
    fitted = module.XGBRegressor.return_value
    fitted.predict.side_effect = lambda data: np.asarray(data)[:, 0] - 2 * np.asarray(data)[:, 1]
    fitted.get_booster.return_value.feature_names = None
    fitted.get_booster.return_value.save_raw.return_value = bytearray(b"model")
    monkeypatch.setitem(sys.modules, "xgboost", module)
    return module


def _fit(**changes):
    inputs = dict(
        feature_rows=[{"a": 1, "b": 4}, {"b": 8, "a": 2}],
        targets=[2, 4], feature_columns=["b", "a"], target_column="score",
        table_path="train.tsv", n_estimators=3,
    )
    return fit_xgboost_regression(**(inputs | changes))


def _evaluate(model, **changes):
    inputs = dict(
        model=model, feature_rows=[{"a": 1, "b": 4}], targets=[2],
        target_column="score", table_path="test.tsv", bootstrap_iterations=10,
    )
    return evaluate_xgboost_regression(**(inputs | changes))


def test_xgboost_point_estimate_distinguishes_missing_r2_from_unrequested_interval(backend):
    report = _evaluate(_fit(), bootstrap_iterations=None)
    assert report["metrics"] == {
        "test_count": 1, "mae": 0, "mse": 0, "r2": None, "r2_reason": "insufficient_rows",
        "r2_ci_lower": None, "r2_ci_upper": None, "r2_ci_reason": "not_requested",
    }


def test_saved_booster_scores_the_whole_batch_in_fitted_order(backend):
    model = _fit(max_depth=0)
    assert model["training_metrics"]["mse"] == 0
    fitted = backend.XGBRegressor.return_value.get_booster.return_value
    assert fitted.feature_names == ["b", "a"]
    fitted.save_raw.assert_called_once_with(raw_format="ubj")
    loaded = backend.Booster.return_value
    loaded.load_model.assert_called_once_with(bytearray(b"model"))
    model = json.loads(json.dumps(model, allow_nan=False))
    model["partition"] = "train"
    backend.reset_mock()
    rows = [{"a": i, "b": 5 * i} for i in range(101)]
    report = evaluate_regression_model(
        model=model, feature_rows=rows, targets=[3 * i for i in range(101)],
        target_column="score", table_path="test.tsv", bootstrap_iterations=10,
    )
    assert report["metrics"]["mae"] == 0.0
    assert report["predictions"][-1]["predicted"] == 300
    backend.Booster.assert_called_once()
    loaded.load_model.assert_called_once()
    loaded.predict.assert_called_once()
    backend.DMatrix.assert_called_once()
    assert backend.DMatrix.call_args.kwargs["feature_names"] == ["b", "a"]
    assert predict_regression(row=rows[-1], model=model) == 300


@pytest.mark.parametrize("changes", [
    {"n_estimators": 0}, {"n_estimators": 2.0}, {"n_estimators": True},
    {"max_depth": -1}, {"max_depth": 1.0}, {"max_depth": False},
    {"learning_rate": 0}, {"learning_rate": 1.1}, {"learning_rate": math.nan},
    {"learning_rate": 1e-100}, {"subsample": 1e-100}, {"colsample_bytree": 1e-100},
    {"subsample": 0}, {"subsample": 1.1}, {"subsample": True},
    {"colsample_bytree": math.inf}, {"colsample_bytree": "1"}, {"colsample_bytree": -1},
    {"random_state": True}, {"random_state": -1}, {"random_state": 2**32},
    {"feature_columns": ["b", "b"]}, {"target_column": "b"}, {"table_path": ""},
])
def test_settings_checked_before_constructing_or_loading_booster(backend, changes):
    model = _fit()
    backend.reset_mock()
    with pytest.raises(ValueError):
        _fit(**changes)
    with pytest.raises(ValueError):
        predict_regression(row={"a": 1, "b": 4}, model=model | changes)
    backend.XGBRegressor.assert_not_called()
    backend.Booster.assert_not_called()


@pytest.mark.parametrize("changes", [
    {"targets": [True, 1]}, {"targets": ["1", 1]}, {"targets": [0, 1e100]}, {"targets": [1]},
    {"feature_rows": [{}] * 2}, {"feature_rows": [{"a": "1", "b": 1}] * 2},
    {"feature_rows": [{"a": 1e100, "b": 1}] * 2}, {"feature_rows": [{"a": 1e-100, "b": 1}] * 2},
])
def test_rejects_unusable_training_data_before_backend(backend, changes):
    with pytest.raises(ValueError):
        _fit(**changes)
    backend.XGBRegressor.assert_not_called()


@pytest.mark.parametrize("changes", [
    {"targets": [1e12, 1e12 + 1]},
    {"feature_rows": [{"a": 0, "b": 1e12}, {"a": 1, "b": 1e12 + 1}]},
])
def test_float32_cannot_erase_training_variation(backend, changes):
    with pytest.raises(ValueError, match="float32.*center"):
        _fit(**changes)
    backend.XGBRegressor.assert_not_called()


def test_float32_allows_constant_columns_partial_ties_and_independent_scoring(backend):
    values = [1e12, 1e12 + 1, 1e12 + 1e6]
    rows = [{"a": 1, "b": value} for value in values]
    model = _fit(feature_rows=rows, targets=values)
    report = _evaluate(model, feature_rows=rows[:2], targets=values[:2])
    assert [item["predicted"] for item in report["predictions"]] == [
        predict_regression(row=row, model=model) for row in rows[:2]
    ]
    assert _fit(targets=[1, 1])["training_metrics"]["r2"] is None


@pytest.mark.parametrize("name", ["x[", "y]", "z<", "w\x00z"])
def test_rejects_unsupported_feature_names_before_backend(backend, name):
    with pytest.raises(ValueError, match="feature name"):
        _fit(feature_columns=[name, "a"], feature_rows=[{name: 0, "a": 1}] * 2)
    backend.XGBRegressor.assert_not_called()


@pytest.mark.parametrize("changes", [
    {"kind": "elastic_net_regression"}, {"training_metrics": {}}, {"booster": None},
    {"training_metrics": {"r2": 0.5, "mse": 0.2, "train_count": 1}},
    {"booster": ""}, {"booster": "!"}, {"booster": "AA==\n"}, {"booster": "AB=="},
])
def test_rejects_invalid_wrapper_before_loading(backend, changes):
    model = _fit() | changes
    backend.reset_mock()
    with pytest.raises(ValueError):
        _evaluate(model)
    backend.Booster.assert_not_called()


def test_checks_evaluation_target_and_rows_before_load(backend):
    model = _fit()
    backend.reset_mock()
    with pytest.raises(ValueError, match="target"):
        _evaluate(model, target_column="other")
    with pytest.raises(ValueError):
        _evaluate(model, feature_rows=[{"a": math.nan, "b": 2}])
    with pytest.raises(ValueError):
        _evaluate(model, targets=[True])
    backend.Booster.assert_not_called()


def test_unnamed_booster_uses_declared_column_order(backend):
    model = _fit()
    backend.Booster.return_value.feature_names = None
    assert _evaluate(model)["predictions"][0]["predicted"] == 2


def test_new_booster_must_retain_feature_names_after_saving(backend):
    backend.Booster.return_value.feature_names = None
    with pytest.raises(ValueError, match="feature"):
        _fit()


@pytest.mark.parametrize("raw", [None, b"", "invalid"])
def test_fit_rejects_unusable_saved_booster(backend, raw):
    backend.XGBRegressor.return_value.get_booster.return_value.save_raw.return_value = raw
    with pytest.raises(ValueError, match="XGBoost"):
        _fit()


@pytest.mark.parametrize("field, value", [
    ("feature_names", ["a", "b"]), ("num_features", 1), ("num_boosted_rounds", 4),
    ("save_config", "{}"), ("save_config", "invalid"),
    ("save_config", '{"learner":{"objective":{"name":"binary:logistic"}}}'),
])
def test_loaded_booster_must_match_wrapper_and_objective(backend, field, value):
    model = _fit()
    loaded = backend.Booster.return_value
    if field == "feature_names":
        loaded.feature_names = value
    else:
        getattr(loaded, field).return_value = value
    with pytest.raises(ValueError, match="XGBoost"):
        _evaluate(model)


@pytest.mark.parametrize("result", [[], [1, 2], [[1]], [math.nan], [math.inf], ["1"], [True], None])
def test_unusable_backend_predictions_are_rejected(backend, result):
    model = _fit()
    backend.Booster.return_value.predict.side_effect = lambda _: result
    with pytest.raises(ValueError):
        _evaluate(model)
    with pytest.raises(ValueError):
        _fit(feature_rows=[{"a": 1, "b": 4}], targets=[2])


@pytest.mark.parametrize("operation", ["load_model", "predict"])
def test_backend_failures_have_context(backend, operation):
    model = _fit()
    getattr(backend.Booster.return_value, operation).side_effect = RuntimeError("backend failure")
    with pytest.raises(ValueError, match="XGBoost"):
        _evaluate(model)
    with pytest.raises(ValueError, match="XGBoost"):
        _fit()


def test_optional_xgboost_roundtrip():
    xgboost = pytest.importorskip("xgboost")
    rows = [{"z": i % 4, "x": float(i)} for i in range(24)]
    targets = [2 * row["x"] - 5 * row["z"] + 2**-30 for row in rows]
    columns = ["x", "z"]
    matrix = np.asarray([[row[c] for c in columns] for row in rows], dtype=np.float32)
    settings = dict(n_estimators=4, max_depth=2, learning_rate=0.1, random_state=23, subsample=1, colsample_bytree=1)
    reference = xgboost.XGBRegressor(objective="reg:squarederror", **settings)
    reference.fit(matrix, np.asarray(targets, dtype=np.float32))
    expected = reference.predict(matrix).tolist()
    model = fit_regression_model(
        kind="xgboost_regression", feature_rows=rows, targets=targets, feature_columns=columns,
        target_column="score", table_path="train.tsv", **settings,
    )
    model = json.loads(json.dumps(model, allow_nan=False))
    report = _evaluate(model, feature_rows=rows, targets=targets)
    assert [row["predicted"] for row in report["predictions"]] == expected
    assert report["metrics"]["mse"] == model["training_metrics"]["mse"] == mean_squared_error(
        actuals=targets, predictions=expected
    )
    assert predict_regression(row=rows[0], model=model) == expected[0]
    with pytest.raises(ValueError, match="feature"):
        predict_regression(row=rows[0], model=model | {"feature_columns": columns[::-1]})
