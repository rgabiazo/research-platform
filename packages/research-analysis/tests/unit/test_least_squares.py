"""Public linear-model reports on designs with known coefficients."""

import json
import math
import sys
from itertools import product

import pytest

from research_platform.analysis import statistics as stats
from research_platform.analysis.cli import main


def _fit(rows, *predictors):
    report = stats.linear_model_report(rows, outcome="y", predictors=list(predictors))
    json.dumps(report, allow_nan=False)
    assert set(report) == {
        "kind", "outcome", "predictors", "n", "coefficients",
        "n_total", "n_used", "participant_count", "repeated_observation_count",
        "weighting", "independence_assessed", "warnings",
    }
    assert report["n_total"] == len(rows) and report["n_used"] == report["n"]
    assert report["weighting"] == "observation" and report["independence_assessed"] is False
    assert report["participant_count"] is report["repeated_observation_count"] is None
    assert "independence" in str(report["warnings"])
    return report["coefficients"]


def test_large_offsets_preserve_adjacent_values_and_saturated_fit():
    a = 2.0**52
    rows = [{"x": a, "y": a}, {"x": a+1, "y": a+2}, {"x": "", "y": 1}]
    report = stats.linear_model_report(rows, outcome="y", predictors=["x"])
    assert report["n"] == 2
    assert report["coefficients"] == pytest.approx({"x": 2, "intercept": -a}, rel=2e-12)


def test_simple_slope_retains_small_contrast_after_centering():
    t = 2.0**-100
    rows = [{"x": x, "y": y} for x, y in zip([t, -t, t, -t], [1, 1, t, -t], strict=True)]
    assert _fit(rows, "x") == {"intercept": .5, "x": .5}


@pytest.mark.parametrize("t", [2.0**-60, -2.0**-100, 2.0**-500])
@pytest.mark.parametrize("strong_control, signal", [(False, 1), (True, 1), (True, 0)])
def test_small_scaled_slopes_survive_large_unexplained_variation(t, strong_control, signal):
    z = [2, -2, 0, 0] if strong_control else [1, -1, -1, 1]
    y = [3, -1] if strong_control else [1, 1]
    y.extend([signal * t, -signal * t])
    rows = [dict(x=x, z=control, y=target) for x, control, target in zip([t, -t, t, -t], z, y, strict=True)]
    expected = {"intercept": .5, "x": signal if strong_control else .5, "z": 1 if strong_control else -t / 2}
    assert _fit(rows, "x", "z") == expected
    assert _fit(rows[::-1], "z", "x") == expected


def _three_predictors(t, effect, signal):
    quartet = [(t, 2, 3), (-t, -2, -1), (t, 0, signal*t), (-t, 0, -signal*t)]
    return [dict(x=x, z=z, w=w, y=y + effect*w if z else y) for w in (-1, 1) for x, z, y in quartet]


def test_small_contrasts_with_nearly_collinear_predictors():
    d = 2.0**-24
    t = d * 2.0**-22
    rows = [dict(x=t*a, z=a+d*b, y=y)
            for a, b, y in zip([1, -1, 1, -1], [1, -1, -1, 1], [1, 1, t, -t], strict=True)]
    expected = {"intercept": .5, "x": .5 * (1 + 1/d), "z": -t / (2*d)}
    assert _fit(rows, "x", "z") == expected
    assert _fit(rows[::-1], "z", "x") == expected


def test_two_slopes_preserve_intercept_after_opposing_large_translations():
    offset = 2**52
    rows = [dict(x=offset + i, z=offset + i*i, y=1 + i - i*i) for i in range(5)]
    assert _fit(rows, "x", "z") == {"intercept": 1, "x": 1, "z": -1}


@pytest.mark.parametrize("reference", [0, 1, -1])
@pytest.mark.parametrize("p", [3, 7])
def test_intercept_is_reference_group_mean_even_with_large_contrasts(reference, p):
    predictors = [f"x{i}" for i in range(p)]
    rows = []
    for group in range(p + 1):
        mean = reference if group == 0 else 2**(59 + group)
        indicators = {name: int(i == group) for i, name in enumerate(predictors, 1)}
        noise = 1 if group == 0 else 2**20
        rows.extend(dict(indicators, y=mean + error) for error in (-noise, noise))
    fit = _fit(rows, *predictors)
    assert fit["intercept"] == pytest.approx(reference, abs=1e-10)
    for i, name in enumerate(predictors):
        assert fit[name] == pytest.approx(2**(60 + i), rel=1e-12)


def test_three_slopes_preserve_intercept_after_opposing_large_translations():
    offset = 2**52
    rows = [dict(x=offset + i, z=offset + i*i, w=i%2, y=1 + i - i*i + i%2) for i in range(5)]
    assert _fit(rows, "x", "z", "w") == pytest.approx({"intercept": 1, "x": 1, "z": -1, "w": 1}, rel=1e-10)


@pytest.mark.parametrize("x_exp, y_exp, expected", [
    (-512, 512, None), (-511, 512, 2.0**1023),
    (537, -538, None), (537, -537, math.ulp(0.)),
])
@pytest.mark.parametrize("noise", [0, .375])
def test_three_slopes_at_float_range_boundaries(x_exp, y_exp, expected, noise):
    rows = [dict(x=i * 2.0**x_exp, z=j, w=k, y=(i+j+k+noise*i*j) * 2.0**y_exp)
            for i, j, k in product((-1, 1), repeat=3)]
    for order in (("x", "z", "w"), ("w", "x", "z")):
        if expected is None:
            with pytest.raises(ValueError, match="rescale"):
                _fit(rows, *order)
        else:
            assert _fit(rows, *order)["x"] == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("shift", [1, 3])
def test_intercept_rounding_for_centered_predictors(shift):
    # The mean is shift/2 times the smallest subnormal. Each input is representable.
    rows = [dict(x=i/2, z=j/2, w=k/2, y=(i+j+k+shift)/2 * math.ulp(0.))
            for i, j, k in product((-1, 1), repeat=3)]
    if shift == 1:
        with pytest.raises(ValueError, match="rescale"):
            _fit(rows, "x", "z", "w")
    else:
        assert _fit(rows, "x", "z", "w")["intercept"] == 2 * math.ulp(0.)


@pytest.mark.parametrize("offset", [4, 4 - 2.0**-50])
def test_intercept_near_overflow_with_finite_slopes(offset):
    rows = [dict(x=offset+i, z=j, w=k, y=(i+j+k)*2.0**1022)
            for i, j, k in product((-1, 1), repeat=3)]
    if offset == 4:
        with pytest.raises(ValueError, match="rescale"):
            _fit(rows, "x", "z", "w")
    else:
        assert _fit(rows, "x", "z", "w")["intercept"] == -offset * 2.0**1022


@pytest.mark.parametrize("errors", [[0]*5, [0]*20, [1, -2, 0, 2, -1]])
def test_zero_slope_with_correlated_controls(errors):
    rows = [dict(x=i, z=i*i, w=i%2, y=1 + 3*i + 2*i*i + e) for i, e in enumerate(errors)]
    assert _fit(rows, "x", "z", "w") == pytest.approx({"intercept": 1, "x": 3, "z": 2, "w": 0}, abs=1e-13)
    assert _fit(rows[::-1], "w", "x", "z")["w"] == 0


def test_small_contrast_with_moderately_correlated_columns():
    d = 33 / 512
    t = d * 2**-26
    quartet = [(t, 1+d, 1), (-t, -1-d, 1), (t, 1-d, t), (-t, -1+d, -t)]
    rows = [dict(x=x, z=z, w=w, y=y) for w in [1]*4 + [-1]*4 for x, z, y in quartet]
    expected = {"intercept": .5, "x": .5 * (1 + 1/d), "z": -t / (2*d)}
    assert _fit(rows, "x", "z") == expected
    for row in rows:
        if row["y"] == 1:
            row["y"] += row["w"] / 4
    assert _fit(rows, "x", "z", "w") == pytest.approx(dict(expected, w=.125), rel=1e-8, abs=0)


@pytest.mark.parametrize("effect, signal", [(0, 1), (.25, 1), (.25, 0)])
def test_added_control_preserves_small_contrasts_and_exact_zeros(effect, signal):
    rows = _three_predictors(2.0**-100, effect, signal)
    expected = {"intercept": .5, "x": signal, "z": 1, "w": effect/2}
    for data, order in ((rows, ["x", "z", "w"]), (rows[::-1], ["w", "z", "x"])):
        assert _fit(data, *order) == pytest.approx(expected, rel=1e-12, abs=0)


def test_unresolved_small_slope_is_withheld(monkeypatch):
    import numpy as np

    rows = _three_predictors(2.0**-900, .25, 1)
    monkeypatch.setattr(np.linalg, "solve", lambda r, rhs: np.zeros_like(rhs))
    with pytest.raises(ValueError, match="resolve"):
        _fit(rows, "x", "z", "w")


@pytest.mark.parametrize("scale", [math.ulp(0.), 2.0**-600, sys.float_info.max])
def test_opposing_extremes_and_orthogonal_response(scale):
    rows = [{"x": a*scale, "y": b*scale} for a, b in product((-1, 1), repeat=2)]
    assert _fit(rows, "x") == pytest.approx({"intercept": 0, "x": 0}, abs=1e-14)
    assert _fit([dict(row, y=row["x"]) for row in rows], "x")["x"] == pytest.approx(1)
    assert _fit([dict(row, y=42) for row in rows], "x") == {"intercept": 42, "x": 0}


@pytest.mark.parametrize("k", [537, 580, -512])
def test_nonzero_slope_at_and_outside_float_limits(k):
    rows = [{"x": a*2.0**k, "y": a*2.0**-k} for a in (1, -1)]
    if k == 537:
        assert _fit(rows, "x")["x"] == math.ulp(0.)
    else:
        with pytest.raises(ValueError, match="rescale"):
            _fit(rows, "x")


@pytest.mark.parametrize("signal", [-1, 1])
def test_intercept_restored_after_cancellation(signal):
    # b * mean(x) is 2**1024, outside binary64 even when the intercept fits.
    rows = [{"x": 2 + a/8, "y": signal*2.0**1022 + a*2.0**1020 + b*2.0**1018}
            for a, b in product((-1, 1), repeat=2)]
    if signal == 1:
        assert _fit(rows, "x") == pytest.approx({"intercept": -3*2.0**1022, "x": 2.0**1023}, rel=2e-12)
    else:
        with pytest.raises(ValueError, match="rescale"):
            _fit(rows, "x")


@pytest.mark.parametrize("t", [0, 2.0**-27, 2.0**-24, 2.0**-9, .5])
def test_rank_and_condition_decisions_after_scaling(t):
    rows = [{"x": a*2.0**-480, "z": (a+t*b)*2.0**470, "y": .375+a-3*t*b+c/2}
            for a, b, c in product((-1, 1), repeat=3)]
    if t < 2.0**-24:
        with pytest.raises(ValueError, match="ill-conditioned" if t else "singular"):
            _fit(rows, "z", "x")
        with pytest.raises(ValueError):
            _fit([dict(row, y=4) for row in rows], "x", "z")
        return
    for data, order in ((rows, ["x", "z"]), (rows[::-1], ["z", "x"])):
        coeff = _fit(data, *order)
        tolerance = max(2e-13, 128 * sys.float_info.epsilon * (math.hypot(1, t) + 1) / t)
        assert coeff["x"] * 2.0**-480 == pytest.approx(4, abs=tolerance)
        assert coeff["z"] * 2.0**470 == pytest.approx(-3, abs=tolerance)
    assert _fit([dict(row, y=4) for row in rows], "x", "z") == {"intercept": 4, "x": 0, "z": 0}


def test_unsettled_correction_withholds_fit(monkeypatch):
    import numpy as np

    rows = [{"x": a, "z": a+b/64, "w": c, "y": b+c} for a, b, c in product((-1, 1), repeat=3)]
    monkeypatch.setattr(np.linalg, "solve", lambda r, rhs: np.ones_like(rhs))
    with pytest.raises(ValueError, match="refinement"):
        _fit(rows, "x", "z", "w")
    assert _fit(rows, "x", "z") == {"intercept": 0, "x": -64, "z": 64}


@pytest.mark.parametrize("failure", ["missing", "convergence"])
def test_solver_failure_is_diagnostic_without_output(tmp_path, monkeypatch, capsys, failure):
    if failure == "missing":
        monkeypatch.setitem(sys.modules, "numpy", None)
    else:
        import numpy as np

        def fail(*args, **kwargs):
            raise np.linalg.LinAlgError("raw backend message")

        monkeypatch.setattr(np.linalg, "lstsq", fail)
    table, output = tmp_path / "input.csv", tmp_path / "fit.json"
    table.write_text("x,y,z\n1,2,0\n2,5,1\n3,4,0\n")
    paths = ["--table", str(table), "--output", str(output)]
    assert main(["stats", "linear_model", "--predictor", "x", "--predictor", "z", "--outcome", "y", *paths]) == 1
    err = capsys.readouterr().err
    assert "NumPy" in err and "raw backend message" not in err
    assert not output.exists()
    assert main(["stats", "summary_table", "--column", "x", *paths]) == 0


def test_replay_checks_exact_coefficients():
    source = b"x,y,z\n1,2,0\n2,5,1\n3,4,0\n"
    options = dict(input_table="table.csv", kind="linear_model", outcome="y", predictors=["x", "z"])
    report = stats.statistics_report(source, options)
    stats.validate_statistics_report(source, options, report)
    coefficients = report["coefficients"]
    coefficients["x"] = math.nextafter(coefficients["x"], math.inf)
    with pytest.raises(ValueError, match="differs"):
        stats.validate_statistics_report(source, options, report)
