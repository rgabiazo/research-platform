from __future__ import annotations

import json
import math
from decimal import Decimal, localcontext
from itertools import permutations

import numpy as np
import pytest

from research_platform.ml.evaluate import evaluate_logistic_regression
from research_platform.ml.train import fit_logistic_regression, logistic_settings, predict_probability


def _fit(**changes):
    inputs = dict(
        feature_rows=[{"x": -1, "z": 2}, {"x": 1, "z": 2}, {"x": 3, "z": -1}],
        targets=[0, 1.0, 1],
        feature_columns=["x", "z"],
        target_column="class",
        table_path="training.tsv",
        learning_rate=0.6,
        iterations=1,
    )
    return fit_logistic_regression(**(inputs | changes))


def _evaluate(model, **changes):
    inputs = dict(feature_rows=[{"x": 0, "z": 1}], targets=[1.0], target_column="class", table_path="test.tsv")
    return evaluate_logistic_regression(model=model, **(inputs | changes))


def test_logistic_settings_and_fit_agree_when_the_batch_step_underflows():
    rate = 1e-323
    assert logistic_settings(rate, 1, training_rows=2) == (rate, 1)
    with pytest.raises(ValueError, match="training_rows"):
        logistic_settings(rate, 1, training_rows=10**400)
    with pytest.raises(ValueError, match="batch size"):
        logistic_settings(rate, 1, training_rows=4)
    with pytest.raises(ValueError, match="batch size"):
        _fit(learning_rate=rate, feature_rows=[{"x": 1, "z": 0}] * 4, targets=[0, 1, 0, 1])


def test_full_batch_gradient_steps_and_column_order():
    # Initial errors (0.5, -0.5, -0.5) give logits (-0.6, 0.4, 1.7) after one update.
    first = _fit()
    assert first["intercept"] == pytest.approx(0.1)
    assert first["weights"] == pytest.approx({"x": 0.5, "z": -0.1})
    assert first["training_metrics"] == {"accuracy": 1.0}

    second = _fit(iterations=2)
    assert second["intercept"] == pytest.approx(0.14028678223937566, abs=1e-14)
    assert second["weights"] == pytest.approx({"x": 0.7438103657824714, "z": -0.11210559457136958}, abs=1e-14)
    permuted = _fit(
        iterations=2,
        feature_columns=("z", "x"),
        feature_rows=[{"z": -1, "x": 3}, {"z": 2, "x": -1}, {"z": 2, "x": 1}],
        targets=[1, 0, 1],
    )
    assert permuted["feature_columns"] == ["z", "x"]
    assert permuted["weights"] == pytest.approx(second["weights"], abs=1e-14)


def test_evaluation_includes_ties_and_one_class_samples():
    model = _fit(iterations=np.int64(1), learning_rate=np.float64(0.6))
    model = json.loads(json.dumps(model, allow_nan=False))
    model["partition"] = {"name": "train"}
    rows = [{"z": 1, "x": 0}, {"x": -1, "z": 2}]
    report = _evaluate(model, feature_rows=rows, targets=[np.int64(1), 1.0])
    assert report["confusion_matrix"] == {"tp": 1, "fp": 0, "tn": 0, "fn": 1}
    assert report["metrics"] == pytest.approx({
        "accuracy": 0.5, "precision": 1.0, "recall": 0.5, "test_count": 2,
        "log_loss": (math.log(2) + math.log1p(math.exp(0.6))) / 2,
    })
    assert report["predictions"][0]["probability"] == 0.5
    for row, prediction in zip(rows, report["predictions"], strict=True):
        assert predict_probability(row=row, model=model) == prediction["probability"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("x, target, precision, recall", [
    (-1, 0, None, None),
    (-1, 1, None, 0.0),
    (1, 0, 0.0, None),
    (1, 1, 1.0, 1.0),
])
def test_precision_and_recall_distinguish_zero_from_undefined(x, target, precision, recall):
    report = _evaluate(_fit(), feature_rows=[{"x": x, "z": 1}], targets=[target])
    scores = report["metrics"]
    assert scores["precision"] == precision
    assert scores["recall"] == recall
    reasons = {}
    if precision is None:
        reasons["precision_reason"] = "no_predicted_positives"
    if recall is None:
        reasons["recall_reason"] = "no_actual_positives"
    assert {k: v for k, v in scores.items() if k.endswith("_reason")} == reasons
    assert scores["accuracy"] == float((x > 0) == target)
    json.dumps(report, allow_nan=False)


def test_scores_use_float64_and_clip_only_finite_logits():
    model = _fit() | {"weights": {"x": 1, "z": -1}, "intercept": -1.5}
    row = {"x": 2**42 + 1, "z": 2**42}
    assert predict_probability(row=row, model=model) == pytest.approx(1 / (1 + math.exp(0.5)), abs=1e-15)
    assert predict_probability(row={"x": -1000, "z": 0}, model=model) == pytest.approx(
        1 / (1 + math.exp(35)), abs=1e-28
    )
    with pytest.raises(ValueError, match="finite"):
        predict_probability(row={"x": 1e308, "z": -1e308}, model=model)
    with pytest.raises(ValueError, match="finite"):
        _fit(feature_rows=[{"x": 1e308, "z": 0}, {"x": -1e308, "z": 0}], targets=[0, 1])
    with pytest.raises(ValueError, match="finite"):
        _fit(feature_rows=[{"x": 1e308, "z": 0}, {"x": -1e308, "z": 0}] * 2, targets=[0, 1] * 2)


def _reference_probability(logit):
    with localcontext() as context:
        context.prec = 120
        score = Decimal.from_float(max(-35.0, min(35.0, logit)))
        return float(1 / (1 + (-score).exp()))


def test_near_ties_and_formula_transitions_preserve_binary_decisions():
    model = _fit() | {"weights": {"x": 1, "z": 0}, "intercept": 0}
    logits = {-1000., -35., -5., -1.4e-16, -1e-30, 0., 1e-30, 1.4e-16, 5., 35., 1000.}
    for center in (-2**-24, -2**-53, 2**-53, 2**-24):
        logits.add(center)
        for direction in (-math.inf, math.inf):
            score = center
            for _ in range(8):
                score = math.nextafter(score, direction)
                logits.add(score)
    rows = [{"x": score, "z": 0} for score in sorted(logits)]
    targets = [int(row["x"] >= -(2**-53)) for row in rows]
    report = _evaluate(model, feature_rows=rows, targets=targets)
    probabilities = [p["probability"] for p in report["predictions"]]
    assert probabilities == sorted(probabilities)
    for row, probability, predicted in zip(rows, probabilities, report["predictions"], strict=True):
        expected = _reference_probability(row["x"])
        assert predicted["predicted"] == int(expected >= .5)
        assert abs(probability - expected) <= 2 * math.ulp(expected)
        assert predict_probability(row=row, model=model) == probability
    assert report["metrics"]["accuracy"] == 1


@pytest.mark.parametrize("x, rate, steps", [(2e-9, .2, 350), (1., .2, 350), (10., .7, 2)])
def test_opposite_scores_and_labels_keep_intercept_zero(x, rate, steps):
    rows = [{"x": -x}, {"x": x}]
    reference = 0.
    for _ in range(steps):
        reference += rate * x * _reference_probability(-reference * x)
    for order in ([0, 1], [1, 0]):
        model = _fit(feature_rows=[rows[i] for i in order], feature_columns=["x"], targets=order,
                     learning_rate=rate, iterations=steps)
        assert model["intercept"] == 0
        assert model["weights"]["x"] == pytest.approx(reference, rel=1e-14, abs=0)
        assert model["training_metrics"]["accuracy"] == 1


def test_positive_label_retains_the_small_gradient_after_logit_clipping():
    model = _fit(
        feature_rows=[{"x": 20}, {"x": 0}], feature_columns=["x"], targets=[1, 0],
        learning_rate=1, iterations=2,
    )
    # The first step gives weight 5. Only the positive row contributes to
    # the next weight update, with logit 100 clipped to 35.
    assert model["weights"]["x"] == 5 + 10 * _reference_probability(-35.)


@pytest.mark.parametrize("residual, scale", [(1, 1e16), (2**-51, 16.0), (1e-8, 16.0)])
def test_cancellation_preserves_decisions_across_feature_orders(residual, scale):
    columns = ["x", "z", "w"]
    model = _fit(
        feature_columns=columns,
        feature_rows=[dict.fromkeys(columns, value) for value in (-4, 4)],
        targets=[0, 1],
        learning_rate=0.5,
    )
    assert model["weights"] == dict.fromkeys(columns, 1.0)
    rows = [dict(zip(columns, values)) for values in permutations((-residual, -scale, scale))]
    report = _evaluate(model, feature_rows=rows, targets=[0] * len(rows))
    assert report["metrics"]["accuracy"] == 1.0
    assert len({prediction["probability"] for prediction in report["predictions"]}) == 1
    for row, prediction in zip(rows, report["predictions"], strict=True):
        assert prediction["probability"] == pytest.approx(1 / (1 + math.exp(residual)), abs=1e-15)
        assert predict_probability(row=row, model=model) == prediction["probability"]


def test_gradient_preserves_small_terms_across_row_orders():
    for values in permutations((-1e16, 1e16, 1.0)):
        model = _fit(
            feature_columns=["x"],
            feature_rows=[{"x": value} for value in (*values, 0)],
            targets=[1, 1, 1, 0],
            learning_rate=0.5,
        )
        assert model["weights"] == {"x": 0.0625}


def test_small_gradient_keeps_its_sign_at_the_decision_threshold():
    for sample in permutations(((16, 1), (-16, 1), (2**-50, 0), (0, 0))):
        model = _fit(
            feature_columns=["x"],
            feature_rows=[{"x": value} for value, _ in sample],
            targets=[label for _, label in sample],
            learning_rate=0.5,
        )
        assert model["weights"] == {"x": -(2**-54)}
        assert predict_probability(row={"x": 16}, model=model) < 0.5
        assert model["training_metrics"]["accuracy"] == 0.25


def test_zero_weight_gradient_still_allows_intercept_updates():
    model = _fit(
        feature_columns=["x"],
        feature_rows=[{"x": 1}, {"x": 1}, {"x": 0}],
        targets=[0, 1, 1],
        iterations=2,
    )
    assert model["intercept"] > 0
    assert model["weights"]["x"] < 0


def test_balanced_duplicate_rows_leave_the_full_gradient_zero():
    model = _fit(
        feature_rows=[{"x": 2, "z": -1}, {"x": 2, "z": -1}],
        targets=[0, 1],
        iterations=20,
    )
    assert model["weights"] == {"x": 0.0, "z": 0.0}
    assert model["intercept"] == 0.0
    assert model["training_metrics"]["accuracy"] == 0.5


def test_score_preserves_terms_lost_in_product_rounding():
    epsilon = 2**-52
    model = _fit(
        feature_rows=[{"x": value * (1 - epsilon), "z": value} for value in (-4, 4)],
        targets=[0, 1],
        learning_rate=0.5,
    )
    # (1 - epsilon)(1 + epsilon) * 2**104 - 2**104 = -1.
    row = {"x": (1 + epsilon) * 2**104, "z": -(2**104)}
    assert predict_probability(row=row, model=model) == pytest.approx(1 / (1 + math.e), abs=1e-15)


@pytest.mark.parametrize("weights, row, intercept", [
    ((2**27 + 1, -1), (2**27 - 1, 2**54), 0),
    ((1, 1), (1e16, -1), -1e16),
    ((2, -2), (1e308, 1e308), -1),
])
def test_linear_score_rounds_after_cancellation(weights, row, intercept):
    model = _fit() | {"weights": dict(zip("xz", weights)), "intercept": intercept}
    probability = predict_probability(row=dict(zip("xz", row)), model=model)
    assert probability == pytest.approx(1 / (1 + math.e), abs=1e-15)


def test_underflow_respects_representable_subnormal_sums():
    model = _fit() | {"weights": {"x": 0.5, "z": 0.5}, "intercept": 0}
    assert predict_probability(row={"x": 5e-324, "z": 5e-324}, model=model) == 0.5
    with pytest.raises(ValueError, match="rescale"):
        predict_probability(row={"x": 5e-324, "z": 0}, model=model)
    with pytest.raises(ValueError, match="rescale"):
        _fit(feature_rows=[{"x": 5e-324, "z": 0}, {"x": 0, "z": 0}], targets=[1, 0])


def test_sparse_rows_retain_intercept_and_detect_underflow_in_active_features():
    model = _fit() | {"weights": {"x": 0.5, "z": 0}, "intercept": -(2**-51)}
    rows = [{"x": 0, "z": 1}, {"x": 1, "z": 0}]
    report = _evaluate(model, feature_rows=rows, targets=[0, 1])
    assert [item["predicted"] for item in report["predictions"]] == [0, 1]
    with pytest.raises(ValueError, match="rescale"):
        _evaluate(model | {"intercept": 0}, feature_rows=[rows[0], {"x": 5e-324, "z": 0}], targets=[0, 1])


@pytest.mark.parametrize("changes", [
    {"iterations": 0}, {"iterations": -1}, {"iterations": True}, {"iterations": 1.0},
    {"iterations": np.timedelta64(1, "ns")}, {"learning_rate": 5e-324}, {"table_path": ""},
    {"learning_rate": 0}, {"learning_rate": -1}, {"learning_rate": False}, {"learning_rate": "0.1"},
    {"learning_rate": math.nan}, {"learning_rate": math.inf}, {"targets": [1, 1, 1]},
    {"feature_columns": []}, {"feature_columns": ["x", "x"]}, {"feature_columns": {"x", "z"}},
    {"feature_columns": "xz"}, {"feature_columns": [" "]}, {"feature_columns": [None]},
    {"target_column": "x"}, {"target_column": " "},
])
def test_rejects_invalid_training_inputs(changes):
    with pytest.raises(ValueError):
        _fit(**changes)


@pytest.mark.parametrize("targets", [
    [], [0], [0, 1, 0], {0, 1}, [True, 0], [0, 1.01], [0, math.nextafter(1, 0)],
    [-1, 1], [0, 2], [1, "0"], [math.nan, 1], [0, math.inf], [None, 1],
    [0, np.timedelta64(1, "ns")], [np.bool_(False), 1],
])
def test_rejects_invalid_labels_or_lengths(targets):
    rows = [{"x": 0, "z": 0}, {"x": 1, "z": 1}]
    with pytest.raises(ValueError):
        _fit(feature_rows=rows, targets=targets)
    with pytest.raises(ValueError):
        _evaluate(_fit(), feature_rows=rows, targets=targets)


@pytest.mark.parametrize("row", [
    None, {}, {"x": 0}, {"z": 1, "x": None}, {"z": 0, "x": "1"}, {"z": 0, "x": False},
    {"z": 0, "x": math.inf}, {"z": 0, "x": math.nan}, {"z": 0, "x": 2**53 + 1},
    {"z": 0, "x": 10**500}, {"z": 0, "x": np.uint64(2**63 + 1)},
])
def test_rejects_invalid_rows(row):
    with pytest.raises(ValueError):
        _fit(feature_rows=[{"x": 1, "z": 2}, row], targets=[0, 1])
    with pytest.raises(ValueError):
        _evaluate(_fit(), feature_rows=[row])
    with pytest.raises(ValueError):
        predict_probability(row=row, model=_fit())


def test_rejects_empty_batches_and_mismatched_evaluation_target():
    with pytest.raises(ValueError):
        _fit(feature_rows=[], targets=[])
    with pytest.raises(ValueError):
        _evaluate(_fit(), feature_rows=[], targets=[])
    with pytest.raises(ValueError, match="target"):
        _evaluate(_fit(), target_column="outcome")


@pytest.mark.parametrize("changes", [
    {"kind": "elastic_net_regression"}, {"target_column": "x"}, {"feature_columns": ["x", "x"]},
    {"kind": np.array(["logistic_regression"])},
    {"weights": {"x": 1}}, {"weights": {"x": 1, "z": 2, "other": 0}},
    {"weights": {"x": 1, "z": math.nan}}, {"weights": {"x": "1", "z": 0}},
    {"intercept": math.inf}, {"intercept": True}, {"iterations": -1}, {"learning_rate": math.nan},
    {"learning_rate": 5e-324},
    {"training_metrics": {}}, {"training_metrics": {"accuracy": 1.1}}, {"training_metrics": {"accuracy": False}},
])
def test_rejects_invalid_fitted_models(changes):
    model = _fit() | changes
    with pytest.raises(ValueError):
        _evaluate(model)
    with pytest.raises(ValueError):
        predict_probability(row={"x": 0, "z": 1}, model=model)


def test_rejects_incomplete_fitted_models():
    model = _fit()
    for field in model:
        incomplete = model.copy()
        del incomplete[field]
        with pytest.raises(ValueError):
            predict_probability(row={"x": 0, "z": 1}, model=incomplete)
