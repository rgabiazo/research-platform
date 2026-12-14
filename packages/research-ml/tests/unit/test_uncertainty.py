from __future__ import annotations

import json
import math
import random
from enum import Enum
from fractions import Fraction

import numpy as np
import pytest

from research_platform.ml.uncertainty import bootstrap_prediction_intervals


def _intervals(**changes):
    inputs = dict(task="regression", actuals=[1, 0], predictions=[0, 0], units=["a", "b"], iterations=200)
    return bootstrap_prediction_intervals(**(inputs | changes))


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_whole_unit_draws_replay_across_blocks_and_weight_each_drawn_row(task):
    units = ["d", "a", "e", "a", "b", "c", "d", "d", "d"]
    strata = ["z", "z", "a", "z", "a", "a", "z", "z", "z"]
    actuals = [0, 1, 1, 1, 0, 1, 1, 1, 1]
    predicted = [1, 1, 0, 1, 1, 1, 0, 0, 1] if task == "classification" else [0.1, 2, 4, 0, 1, 3, 1, 1, 0]
    options = dict(task=task, iterations=130, seed=31, confidence_level=0.8)
    report = _intervals(
        **options, actuals=np.array(actuals), predictions=predicted, units=np.array(units), strata=strata,
    )
    assert report["method"] == "stratified_unit_percentile_fixed_predictions"
    assert report["weighting"] == "per_row"
    assert report["rng"] == "PCG64" and report["numpy_version"] == np.__version__
    assert report["seed"] == 31 and report["iterations"] == 130 and report["confidence_level"] == 0.8
    assert report["row_count"] == 9 and report["unit_count"] == 5
    assert report["strata"] == [
        {"stratum": "z", "row_count": 6, "unit_count": 2},
        {"stratum": "a", "row_count": 3, "unit_count": 3},
    ]
    # Expand all rows directly for a separate, unblocked calculation.
    rng = np.random.Generator(np.random.PCG64(31))
    draws = rng.integers([0, 0, 2, 2, 2], [2, 2, 5, 5, 5], size=(130, 5))
    members = [[1, 3], [0, 6, 7, 8], [4], [5], [2]]
    residuals = [abs(Fraction(y) - Fraction(p)) for y, p in zip(actuals, predicted, strict=True)]
    losses = {"accuracy": [int(e == 0) for e in residuals]} if task == "classification" else {
        "mae": residuals, "mse": [e * e for e in residuals],
    }
    assert report["intervals"].keys() == losses.keys()
    for name, values in losses.items():
        estimates = []
        for draw in draws:
            sampled = [values[i] for unit in draw for i in members[unit]]
            estimates.append(float(sum(sampled) / len(sampled)))
        estimates.sort()
        assert report["intervals"][name] == {
            "estimate": float(sum(values) / len(values)), "lower": estimates[13], "upper": estimates[-14],
            "reason": None,
        }
    reverse = _intervals(
        **options, actuals=actuals[::-1], predictions=predicted[::-1], units=units[::-1], strata=strata[::-1],
    )
    assert reverse == report
    recoded = _intervals(
        **options, actuals=actuals, predictions=predicted, units=units, strata=["b" if s == "z" else "w" for s in strata],
    )
    assert recoded["intervals"] == report["intervals"]
    json.dumps(report, allow_nan=False)


class Name(str, Enum):
    A = "A"


@pytest.mark.parametrize(("other", "count"), [("A", 2), ("Name.A", 3)])
def test_text_enum_units_use_underlying_text(other, count):
    report = _intervals(units=[Name.A, other, "B"], actuals=[1, 0, 1], predictions=[0] * 3)
    assert report["unit_count"] == count


def test_text_enum_strata_preserve_labels_and_conflicts():
    with pytest.raises(ValueError, match="exactly one stratum"):
        _intervals(units=["a", "a"], strata=[Name.A, "Name.A"])
    report = _intervals(strata=[Name.A, "A"])
    assert json.loads(json.dumps(report))["strata"] == [{"stratum": "A", "row_count": 2, "unit_count": 2}]


def test_singleton_stratum_and_short_tails_preclude_bounds():
    report = _intervals(strata=["one", "two"])
    for item in report["intervals"].values():
        assert item == {"estimate": 0.5, "lower": None, "upper": None, "reason": "singleton_stratum"}
    assert _intervals(iterations=39)["intervals"]["mae"]["reason"] == "insufficient_tail_draws"
    enough = _intervals(iterations=40)
    assert enough["intervals"]["mae"]["reason"] is None
    assert enough["strata"] == [{"stratum": "all", "row_count": 2, "unit_count": 2}]


def test_zero_and_equal_unit_means_are_distinct_from_adjacent_endpoints():
    report = _intervals(actuals=[0, 1, 1, 0, 0, 1], predictions=[0] * 6, units=list("aabbbb"))
    for item in report["intervals"].values():
        assert item == {"estimate": 0.5, "lower": None, "upper": None, "reason": "equal_endpoints"}
    exact = _intervals(actuals=[0, 0])["intervals"]["mae"]
    assert exact["estimate"] == 0 and exact["reason"] == "equal_endpoints"
    adjacent = math.nextafter(1, 2)
    assert _intervals(actuals=[1, adjacent])["intervals"]["mae"] == {
        "estimate": 1, "lower": 1, "upper": adjacent, "reason": None,
    }


def test_integer_totals_prevent_overflow_before_dividing_by_draw_size():
    report = _intervals(actuals=[2**512, 0, 0], predictions=[0] * 3, units=list("aab"))
    assert report["intervals"]["mse"] == {
        "estimate": 2**1024 / 3, "lower": 0, "upper": 2**1023, "reason": None,
    }
    # Each unit total fits int64, but doubling the larger total would overflow it.
    assert _intervals(actuals=[2**31, 0])["intervals"]["mse"]["upper"] == 2**62


def test_unrepresentable_estimate_or_draw_affects_only_its_metric():
    for value in (1e200, 1e-200):
        scores = _intervals(actuals=[value, 0])["intervals"]
        assert scores["mse"] == {"estimate": None, "lower": None, "upper": None, "reason": "unrepresentable_estimate"}
        assert scores["mae"]["upper"] == value
    scores = _intervals(actuals=[2**512, 0])["intervals"]
    assert scores["mse"] == {"estimate": 2**1023, "lower": None, "upper": None, "reason": "unrepresentable_draw"}
    assert scores["mae"]["upper"] == 2**512
    tiny = _intervals(actuals=[0, 2**-537, 2**-537], predictions=[0] * 3, units=list("abc"))["intervals"]
    assert tiny["mse"]["estimate"] == 5e-324 and tiny["mse"]["reason"] == "unrepresentable_draw"
    assert tiny["mae"]["reason"] is None


def test_does_not_change_global_random_state():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    _intervals(seed=0)
    assert random.getstate() == python_state
    np.testing.assert_equal(np.random.get_state(), numpy_state)


@pytest.mark.parametrize("changes", [
    {"task": "binary"}, {"task": []}, {"task": "classification", "predictions": [0.5, 0]},
    {"task": "classification", "actuals": [2, 0]}, {"actuals": [True, 0]}, {"predictions": [0, "1"]},
    {"actuals": [0, math.inf]}, {"predictions": [0, math.nan]}, {"actuals": [0, 2**53 + 1]},
    {"actuals": [], "predictions": [], "units": []}, {"actuals": [0]}, {"predictions": [0]},
    {"units": [1, 2]}, {"units": ["a", " b"]}, {"units": ["a", "b\x00c"]}, {"units": ["a", ""]},
    {"units": ["a"]}, {"units": {"a", "b"}}, {"units": "ab"}, {"units": np.array([["a"], ["b"]])},
    {"strata": ["a", "b "]}, {"strata": ["a", None]}, {"strata": ["a", "b\tc"]}, {"strata": ["a"]},
    {"units": ["a", "a"], "strata": ["one", "two"]}, {"iterations": 0}, {"iterations": 2.0},
    {"iterations": True}, {"seed": False}, {"seed": -1}, {"seed": 1.0}, {"confidence_level": 1},
    {"confidence_level": 0}, {"confidence_level": "0.95"}, {"confidence_level": math.nan},
])
def test_invalid_prediction_interval_inputs(changes):
    with pytest.raises(ValueError):
        _intervals(**changes)
