from __future__ import annotations

import json
import math
import random

import numpy as np
import pytest

from research_platform.ml import metrics


def test_pooled_classification_scores_use_all_rows_and_clip_log_loss_only():
    scores = metrics.classification_scores(
        targets=np.array([0, 1, 1, 0, 0]), probabilities=(0, 0.5, 0, 1, 0.75)
    )
    assert scores["confusion_matrix"] == {"tp": 1, "fp": 2, "tn": 1, "fn": 1}
    likelihoods = [1 - 1e-9, 0.5, 1e-9, 1 - (1 - 1e-9), 0.25]
    assert scores["metrics"] == pytest.approx({
        "precision": 1 / 3, "recall": 1 / 2, "accuracy": 2 / 5, "test_count": 5,
        "log_loss": -sum(math.log(p) for p in likelihoods) / 5,
    }, abs=1e-14)
    json.dumps(scores, allow_nan=False)


@pytest.mark.parametrize("targets, probabilities", [
    ([], []), ([1], [0.1, 0.2]), ([True], [0.2]), ([2], [0.2]), ([0], [False]),
    ([0], [math.inf]), ([1], [math.nan]), ([0], [-1e-16]), ([1], [math.nextafter(1, 2)]),
    ([0], ["0.5"]), ([0], np.zeros((1, 1))), ([0], {0.5}), ({1}, [0.5]),
])
def test_classification_scores_require_aligned_binary_targets_and_probabilities(targets, probabilities):
    with pytest.raises(ValueError):
        metrics.classification_scores(targets=targets, probabilities=probabilities)


def test_pooled_regression_scores_use_variation_across_all_rows():
    # Each pair has constant targets but the combined target variance is positive.
    scores = metrics.regression_scores(actuals=[1, 1, 3, 3], predictions=[1, 2, 3, 1])
    assert scores == {"r2": -0.25, "r2_reason": None, "mse": 1.25, "mae": 0.75}
    single = metrics.regression_scores(actuals=[1], predictions=[3])
    assert single == {"r2": None, "r2_reason": "insufficient_rows", "mse": 4, "mae": 2}


@pytest.mark.parametrize("actuals, predictions", [([1], [1]), ([2, 2], [2, 2]), ([2, 2], [1, 3])])
def test_constant_targets_have_no_r2(actuals, predictions):
    assert metrics.r2_score(actuals=actuals, predictions=predictions) is None


@pytest.mark.parametrize("start, end", [
    (1e16, 1e16 + 2), (0, 5e-324), (-1e308, 1e308), (1e308, math.nextafter(1e308, 0)),
])
def test_negative_r2_is_independent_of_scale_and_offset(start, end):
    assert metrics.r2_score(actuals=[start, end], predictions=[start, start]) == -1


def test_only_the_final_error_must_fit_float64():
    assert metrics.mean_squared_error(actuals=[2**512, 0], predictions=[0, 0]) == 2**1023
    assert metrics.mean_absolute_error(actuals=[1e308, 0], predictions=[-1e308, 0]) == 1e308
    assert metrics.mean_absolute_error(actuals=[5e-324], predictions=[0]) == 5e-324
    assert metrics.mean_squared_error(actuals=[2**-537], predictions=[0]) == 5e-324


@pytest.mark.parametrize("step", [1, -1])
def test_mixed_denominators_preserve_point_scores_and_paired_draws(step):
    actuals = [7, 3 / 2, 5 / 4, 7 / 32][::step]
    predictions = [8, 1, 1 / 16, 1 / 64][::step]
    assert metrics.r2_score(actuals=actuals, predictions=predictions) == 20738 / 22951
    assert metrics.mean_squared_error(actuals=actuals, predictions=predictions) == 11065 / 16384
    assert metrics.mean_absolute_error(actuals=actuals, predictions=predictions) == 185 / 256
    interval = metrics.bootstrap_r2_confidence_interval(actuals=actuals, predictions=predictions, iterations=200)
    assert interval == metrics.bootstrap_r2_confidence_interval(
        actuals=[x * 64 for x in actuals], predictions=[y * 64 for y in predictions], iterations=200
    )


def test_unrepresentable_scores_require_rescaling():
    with pytest.raises(ValueError, match="rescale"):
        metrics.mean_squared_error(actuals=[1e308], predictions=[0])
    with pytest.raises(ValueError, match="rescale"):
        metrics.mean_squared_error(actuals=[1e-300], predictions=[0])
    with pytest.raises(ValueError, match="rescale"):
        metrics.mean_absolute_error(actuals=[5e-324, 0], predictions=[0, 0])
    with pytest.raises(ValueError, match="rescale"):
        metrics.r2_score(actuals=[-(2**800), 2**800, 0], predictions=[0, 0, 1])


@pytest.mark.parametrize("bad", [
    [], [0], [0, 1, 2], {1, 2}, "01", {0: 0, 1: 1}, [0, "1"], [True, 1], [0, None],
    [0, math.inf], [math.nan, 0], [0, 2**53 + 1], [0, 10**500], np.zeros((2, 1)),
    memoryview(np.array(1.0)), memoryview(np.zeros((2, 1))),
    memoryview(np.zeros(2, dtype=">f8")), memoryview(np.zeros(2, dtype=np.float16)),
])
def test_metrics_require_aligned_finite_real_sequences(bad):
    for score in (metrics.r2_score, metrics.mean_squared_error, metrics.bootstrap_r2_confidence_interval,
                  metrics.mean_absolute_error):
        with pytest.raises(ValueError):
            score(actuals=bad, predictions=[0, 1])
        with pytest.raises(ValueError):
            score(actuals=[0, 1], predictions=bad)


def test_conditional_percentile_interval_pairs_rows_and_uses_decimal_tail_ranks():
    state = random.getstate()
    interval = metrics.bootstrap_r2_confidence_interval(
        actuals=np.array([1, 3, 9, 22]), predictions=(0, 4, 8, 12), iterations=31, seed=16, confidence_level=0.8
    )
    assert random.getstate() == state
    # One constant draw leaves 30 estimates. Each tail excludes exactly three.
    assert interval == {
        "estimate": 663 / 1075, "lower": 0, "upper": 39 / 43, "confidence_level": 0.8,
        "bootstrap_iterations": 31, "valid_draws": 30, "invalid_draws": 1, "seed": 16,
        "method": "conditional_paired_row_percentile_fixed_predictions", "reason": None,
    }
    json.dumps(interval, allow_nan=False)


@pytest.mark.parametrize("actuals, iterations, reason", [
    ([2], 50, "insufficient_rows"), ([2, 2], 50, "constant_target"),
    ([0, 1, 2], 3, "insufficient_tail_draws"), ([0, 1, 2], 200, "equal_endpoints"),
])
def test_unavailable_intervals_report_draw_counts(actuals, iterations, reason):
    interval = metrics.bootstrap_r2_confidence_interval(actuals=actuals, predictions=actuals, iterations=iterations)
    assert interval["reason"] == reason
    assert interval["lower"] is interval["upper"] is None
    assert interval["valid_draws"] + interval["invalid_draws"] == iterations
    if len(set(actuals)) == 1:
        assert interval["valid_draws"] == 0
        assert interval["estimate"] is None
    else:
        assert interval["estimate"] == 1


def test_unrepresentable_resample_is_not_counted_as_constant():
    with pytest.raises(ValueError, match="rescale"):
        metrics.bootstrap_r2_confidence_interval(actuals=[0, 5e-324, 1], predictions=[0, 1, 1], iterations=100)


@pytest.mark.parametrize("changes", [
    {"iterations": True}, {"iterations": 0}, {"iterations": 1.0}, {"seed": False}, {"seed": "1"},
    {"seed": None}, {"seed": 1.5}, {"confidence_level": 0}, {"confidence_level": 1},
    {"confidence_level": "0.8"}, {"confidence_level": math.nan}, {"confidence_level": math.inf},
])
def test_resampling_rejects_invalid_settings(changes):
    with pytest.raises(ValueError):
        metrics.bootstrap_r2_confidence_interval(actuals=[1, 2], predictions=[1, 2], **changes)
