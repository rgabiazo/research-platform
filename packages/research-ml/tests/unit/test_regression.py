from __future__ import annotations

import importlib
import json
import math

import numpy as np
import pytest

from research_platform.ml import metrics
from research_platform.ml.evaluate import (
    evaluate_elastic_net_regression,
    evaluate_regression_model,
    evaluate_xgboost_regression,
)
from research_platform.ml.metrics import bootstrap_r2_confidence_interval, mean_squared_error, r2_score
from research_platform.ml.train import (
    fit_elastic_net_regression,
    fit_regression_model,
    fit_xgboost_regression,
    predict_regression,
)


def _fit(**changes):
    inputs = dict(
        feature_rows=[{"x": -1}, {"x": 1}] * 2,
        targets=[0.5, -0.5] * 2,
        feature_columns=["x"],
        target_column="score",
        table_path="train.tsv",
        alpha=0.125,
        l1_ratio=0.5,
    )
    return fit_elastic_net_regression(**(inputs | changes))


def _evaluate(model, **changes):
    inputs = dict(
        model=model, feature_rows=[{"x": 1}], targets=[0.5],
        target_column="score", table_path="test.tsv", bootstrap_iterations=10,
    )
    return evaluate_elastic_net_regression(**(inputs | changes))


def test_point_only_regression_preserves_scores_without_resampling(monkeypatch):
    inputs = dict(
        model=_fit(), feature_rows=[{"x": -1}, {"x": 1}], targets=[0.5, -0.5],
        target_column="score", table_path="test.tsv",
    )
    default = evaluate_regression_model(**inputs)
    assert default["metrics"]["bootstrap_iterations"] == 1000

    def unexpected_interval(*args, **kwargs):
        pytest.fail("Point estimates must not draw a bootstrap sample.")

    monkeypatch.setattr(metrics._RegressionSample, "interval", unexpected_interval)
    for evaluate in (evaluate_regression_model, evaluate_elastic_net_regression):
        report = evaluate(**inputs, bootstrap_iterations=None)
        assert report["predictions"] == default["predictions"]
        assert report["metrics"] == {
            **{key: default["metrics"][key] for key in ("mse", "mae", "r2", "r2_reason", "test_count")},
            "r2_ci_lower": None,
            "r2_ci_upper": None,
            "r2_ci_reason": "not_requested",
        }


@pytest.mark.parametrize("options", [
    {"bootstrap_seed": 42}, {"bootstrap_seed": 23.0}, {"confidence_level": 0.9}, {"confidence_level": math.nan},
])
def test_point_only_rejects_conflicting_resampling_options(options):
    with pytest.raises(ValueError, match="bootstrap_seed|confidence_level"):
        _evaluate(_fit(), bootstrap_iterations=None, **options)


@pytest.mark.parametrize("offset, target", [(1e12, 0), (-1e12, 0), (0, 1e12), (1e12, -1e12)])
def test_translated_elastic_net_matches_closed_form_after_reload(offset, target):
    rows = [{"x": offset - 1}, {"x": offset + 1}] * 2
    targets = np.array([target + 0.5, target - 0.5] * 2)
    model = fit_regression_model(
        kind="elastic_net_regression", feature_rows=rows, targets=targets,
        feature_columns=["x"], target_column="score", table_path="train.tsv",
        alpha=0.125, l1_ratio=0.5, max_iter=1,
    )
    model = json.loads(json.dumps(model, allow_nan=False))
    model["partition"] = {"name": "train"}
    # Unit variance with covariance -0.5 gives slope -(0.5 - 1/16)/(1 + 1/16).
    assert model["coefficients"]["x"] == pytest.approx(-7 / 17, abs=1e-15)
    report = _evaluate(model, feature_rows=rows, targets=targets)
    for metric in ("mae", "mse", "r2"):
        assert report["metrics"][metric] == model["training_metrics"][metric]
    held_out = [{"x": offset + value} for value in (1, 3, -3)]
    report = evaluate_regression_model(
        model=model, feature_rows=held_out, targets=[target] * 3, target_column="score", table_path="test.tsv"
    )
    for row, item in zip(held_out, report["predictions"], strict=True):
        expected = target - (row["x"] - offset) * (7 / 17)
        assert item["predicted"] == pytest.approx(expected, abs=1e-14)
        assert predict_regression(row=row, model=model) == item["predicted"]


@pytest.mark.parametrize("count", [1, 4])
def test_constant_targets_have_exact_intercept_and_undefined_r2(count):
    model = _fit(feature_rows=[{"x": index} for index in range(count)], targets=[1e12] * count, l1_ratio=0)
    assert model["intercept"] == 1e12
    assert model["coefficients"] == {"x": 0}
    assert model["training_metrics"]["r2"] is None
    assert model["training_metrics"]["r2_reason"] == ("insufficient_rows" if count == 1 else "constant_target")
    assert predict_regression(row={"x": -1e10}, model=model) == 1e12


@pytest.mark.parametrize("x, y, held_out, expected", [
    ([1e16 - 2, 1e16 + 2], [1e16 - 4, 1e16 + 4], [1, 3], [1, 3]),
    ([2**54, 2**54 + 4], [2**54, 2**54 + 8], [1, 3], [3, 5]),
    ([-1, 3], [1e16 - 4, 1e16 + 4], [-1e16, -1e16 + 2], [-1, 1]),
])
def test_extrapolation_preserves_cancelling_offsets_after_reload(x, y, held_out, expected):
    model = _fit(feature_rows=[{"x": value} for value in x], targets=y, alpha=4, l1_ratio=1)
    model = json.loads(json.dumps(model, allow_nan=False))
    assert model["coefficients"] == {"x": 1.0}
    rows = [{"x": value} for value in held_out]
    report = _evaluate(model, feature_rows=rows, targets=expected)
    assert [item["predicted"] for item in report["predictions"]] == expected
    assert [predict_regression(row=row, model=model) for row in rows] == expected
    assert report["metrics"]["mse"] == 0


def test_penalty_can_select_zero_slopes_before_the_first_iteration():
    model = _fit(alpha=1.0, l1_ratio=0.5)
    assert model["coefficients"] == {"x": 0.0}
    assert model["training_metrics"]["r2"] == 0.0


def test_zero_slopes_need_no_translation_outside_the_training_range():
    model = _fit(feature_rows=[{"x": 1e308}], targets=[10.0])
    assert predict_regression(row={"x": -1e308}, model=model) == 10.0


def test_unconverged_fit_requires_explicit_action():
    rows = [{"x": x, "z": (x - 1) % 2} for x in range(1, 7)]
    with pytest.raises(ValueError, match="max_iter"):
        _fit(feature_rows=rows, feature_columns=["x", "z"], targets=[3, 6, 7, 10, 11, 14], max_iter=1)
    with pytest.raises(ValueError, match="rescale"):
        _fit(targets=[-1e200, 1e200] * 2)


def test_nonfinite_solver_gap_cannot_publish_model(monkeypatch):
    from sklearn.linear_model import ElasticNet

    fit = ElasticNet.fit

    def invalid_gap(estimator, *args, **kwargs):
        fit(estimator, *args, **kwargs)
        estimator.dual_gap_ = math.nan
        return estimator

    monkeypatch.setattr(ElasticNet, "fit", invalid_gap)
    with pytest.raises(ValueError, match="rescale"):
        _fit()


@pytest.mark.parametrize("changes", [
    {"alpha": 0}, {"alpha": -1}, {"alpha": True}, {"alpha": math.nan},
    {"l1_ratio": -0.1}, {"l1_ratio": 1.1}, {"l1_ratio": False}, {"l1_ratio": math.inf},
    {"max_iter": False}, {"max_iter": -1}, {"max_iter": 1.0},
    {"random_state": False}, {"random_state": -1}, {"random_state": 2**32},
    {"feature_columns": ["x", "x"]}, {"feature_columns": {"x"}}, {"feature_columns": []},
    {"target_column": "x"}, {"target_column": ""}, {"table_path": ""},
    {"feature_rows": [{"x": True}] * 4}, {"feature_rows": [{"x": "1"}] * 4}, {"feature_rows": [{}] * 4},
    {"targets": [True, 1] * 2}, {"targets": ["2", 1] * 2}, {"targets": np.ones((4, 1))},
    {"targets": [0, math.nan] * 2}, {"targets": [1, 2]},
])
def test_elastic_net_rejects_invalid_inputs(changes):
    with pytest.raises(ValueError):
        _fit(**changes)


@pytest.mark.parametrize("changes", [
    {"kind": None}, {"kind": "logistic_regression"}, {"target_column": "x"}, {"feature_columns": ["x", "x"]},
    {"coefficients": {}}, {"coefficients": {"x": 1, "other": 0}}, {"coefficients": {"x": math.inf}},
    {"intercept": True}, {"intercept": 10}, {"feature_offsets": {"x": 1}}, {"target_offset": math.nan},
    {"shifted_intercept": 100}, {"coordinate_system": "unknown"},
    {"alpha": 0}, {"l1_ratio": -1}, {"max_iter": False}, {"random_state": -1}, {"training_metrics": {}},
])
def test_elastic_net_rejects_invalid_fitted_models(changes):
    model = _fit() | changes
    with pytest.raises(ValueError):
        predict_regression(row={"x": 1}, model=model)
    with pytest.raises(ValueError):
        _evaluate(model)


@pytest.mark.parametrize("changes", [
    {"r2": 1.1}, {"r2": None}, {"r2_reason": "constant_target"}, {"mse": math.nan},
    {"mae": -1}, {"train_count": 1}, {"train_count": True},
])
def test_elastic_net_rejects_inconsistent_training_metrics(changes):
    model = _fit()
    model["training_metrics"].update(changes)
    with pytest.raises(ValueError):
        _evaluate(model)


def test_elastic_net_rejects_partial_coordinates_and_wrong_targets():
    model = _fit()
    for field in model:
        incomplete = model.copy()
        del incomplete[field]
        with pytest.raises(ValueError):
            predict_regression(row={"x": 1}, model=incomplete)
    with pytest.raises(ValueError, match="target"):
        _evaluate(model, target_column="unrelated")
    with pytest.raises(ValueError):
        _evaluate(model, feature_rows=[{"x": "2"}])
    with pytest.raises(ValueError):
        _evaluate(model, feature_rows=[{}])
    with pytest.raises(ValueError):
        _evaluate(model, targets=[True])
    with pytest.raises(ValueError):
        evaluate_xgboost_regression(
            feature_rows=[{"x": 1}], targets=[1], model=model, target_column="score", table_path="test.tsv"
        )


def test_regression_metrics_helpers() -> None:
    actuals = [1.0, 2.0, 3.0, 4.0]
    predictions = [1.0, 2.0, 3.0, 5.0]

    assert math.isclose(mean_squared_error(actuals=actuals, predictions=predictions), 0.25)
    assert math.isclose(r2_score(actuals=actuals, predictions=predictions), 0.8)


def test_bootstrap_r2_confidence_interval() -> None:
    actuals = [2.0, 4.0, 6.0, 8.0, 10.0]
    predictions = [1.8, 4.2, 5.9, 8.1, 10.2]

    interval = bootstrap_r2_confidence_interval(actuals=actuals, predictions=predictions, iterations=200, seed=13)

    assert interval["lower"] < interval["upper"]
    assert interval["confidence_level"] == 0.95
    assert interval["bootstrap_iterations"] == 200


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32, np.int64, np.uint64])
@pytest.mark.parametrize("container", [np.asarray, list, tuple])
def test_numpy_targets_preserve_residuals_in_json(dtype, container):
    model = {
        "kind": "elastic_net_regression",
        "feature_columns": ["x"],
        "target_column": "score",
        "table_path": "train.tsv",
        "alpha": 0.5,
        "l1_ratio": 0.5,
        "max_iter": 1000,
        "random_state": 23,
        "training_metrics": {"r2": 0.75, "mse": 0.25, "train_count": 4},
        "coefficients": {"x": 1.0},
        "intercept": 0.0,
    }
    report = evaluate_elastic_net_regression(
        model=model,
        feature_rows=[{"x": 1 + 2**-25}, {"x": 2}],
        targets=container(np.array([1, 2], dtype=dtype)),
        target_column="score",
        table_path="test.tsv",
        bootstrap_iterations=10,
    )
    assert report["metrics"]["mae"] == 2**-26
    assert [row["residual"] for row in report["predictions"]] == [-(2**-25), 0]
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_elastic_net_regression_train_and_evaluate() -> None:
    feature_rows = [
        {"feature_a": 1.0, "feature_b": 0.0},
        {"feature_a": 2.0, "feature_b": 1.0},
        {"feature_a": 3.0, "feature_b": 0.0},
        {"feature_a": 4.0, "feature_b": 1.0},
        {"feature_a": 5.0, "feature_b": 0.0},
        {"feature_a": 6.0, "feature_b": 1.0},
    ]
    targets = [3.0, 6.0, 7.0, 10.0, 11.0, 14.0]

    model = fit_elastic_net_regression(
        feature_rows=feature_rows,
        targets=targets,
        feature_columns=["feature_a", "feature_b"],
        target_column="score",
        table_path="table.tsv",
        alpha=0.0001,
        l1_ratio=0.2,
        max_iter=5000,
        random_state=23,
    )
    report = evaluate_elastic_net_regression(
        feature_rows=feature_rows,
        targets=targets,
        model=model,
        target_column="score",
        table_path="table.tsv",
        bootstrap_iterations=50,
        bootstrap_seed=5,
    )

    assert model["kind"] == "elastic_net_regression"
    assert model["training_metrics"]["r2"] > 0.999
    assert model["training_metrics"]["r2_reason"] is None
    assert model["training_metrics"]["mae"] < 0.01
    assert report["kind"] == "elastic_net_regression_evaluation"
    assert report["metrics"]["r2"] > 0.999
    assert report["metrics"]["mse"] < 0.001
    assert report["metrics"]["mae"] < 0.01
    assert report["metrics"]["bootstrap_seed"] == 5
    assert report["metrics"]["bootstrap_valid_draws"] + report["metrics"]["bootstrap_invalid_draws"] == 50

    single = evaluate_elastic_net_regression(
        feature_rows=feature_rows[:1],
        targets=targets[:1],
        model=model,
        target_column="score",
        table_path="test.tsv",
    )["metrics"]
    assert single["r2"] is single["r2_ci_lower"] is single["r2_ci_upper"] is None
    assert single["r2_reason"] == single["r2_ci_reason"] == "insufficient_rows"
    assert single["bootstrap_method"] == "conditional_paired_row_percentile_fixed_predictions"
    assert single["bootstrap_invalid_draws"] == single["bootstrap_iterations"]


def test_xgboost_regression_fails_clearly_when_dependency_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import_module = importlib.import_module

    def _missing_xgboost(name: str, package: str | None = None) -> object:
        if name == "xgboost":
            raise ModuleNotFoundError("No module named 'xgboost'")
        return original_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", _missing_xgboost)

    with pytest.raises(RuntimeError, match="XGBoost regression requires the optional xgboost dependency"):
        fit_xgboost_regression(
            feature_rows=[{"feature_a": 1.0}],
            targets=[1.0],
            feature_columns=["feature_a"],
            target_column="score",
            table_path="table.tsv",
        )


@pytest.mark.parametrize("kind, option, value", [
    ("elastic_net_regression", "learning_rate", 0.1),
    ("elastic_net_regression", "n_estimators", 200),
    ("elastic_net_regression", "max_depth", 6),
    ("elastic_net_regression", "subsample", 1.0),
    ("elastic_net_regression", "colsample_bytree", 1.0),
    ("xgboost_regression", "alpha", 1.0),
    ("xgboost_regression", "l1_ratio", 0.5),
    ("xgboost_regression", "max_iter", 1000),
])
def test_dispatch_rejects_settings_for_another_estimator(kind, option, value):
    with pytest.raises(ValueError, match=option):
        fit_regression_model(
            kind=kind, feature_rows=[{"x": 0}, {"x": 1}], targets=[0, 1], feature_columns=["x"],
            target_column="target", table_path="train.tsv", **{option: value},
        )


def test_report_feature_columns_are_independent_of_fitted_model():
    model = _fit()
    report = _evaluate(model)
    report["feature_columns"].append("other")
    assert model["feature_columns"] == ["x"]
