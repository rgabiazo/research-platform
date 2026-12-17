import json
import math
import sys

import pytest

from research_platform.analysis import statistics as stats
from research_platform.analysis.cli import main


@pytest.mark.parametrize("values, mean, sd", [
    ([], None, None),
    ([3.5], 3.5, None),
    ([1e308, 1e308], 1e308, 0),
    ([1e15 + .5, 1e15 + .625], 1e15 + .5, math.sqrt(2) / 16),
    ([1e-186, 3e-186], 2e-186, math.sqrt(2) * 1e-186),
    ([1e155, 3e155], 2e155, math.sqrt(2) * 1e155),
    ([-math.ulp(0.0), math.ulp(0.0)], 0, math.ulp(0.0)),
    ([1e308, 1e308, -1e308, -1e308], 0, math.sqrt(4 / 3) * 1e308),
])
def test_sample_moments(values, mean, sd):
    rows = [{"y": str(value)} for value in values]
    result = stats.summary_table_report(rows, columns=["y"])["summaries"]["y"]
    assert result["n"] == len(values)
    assert result["mean"] == mean
    if sd is None:
        assert result["std"] is None
    else:
        assert result["std"] == pytest.approx(sd, rel=1e-15, abs=0)


@pytest.mark.parametrize("values", [
    [math.ulp(0.0), 0],
    [math.ulp(0.0)] * 4 + [2 * math.ulp(0.0)],
    [sys.float_info.max, -sys.float_info.max],
])
def test_unrepresentable_moments_request_rescaling(values):
    with pytest.raises(ValueError, match="rescale"):
        stats.summary_table_report([{"y": str(v)} for v in values], columns=["y"])


def test_grouped_summary_preserves_first_seen_labels_and_counts_complete_rows():
    rows = [{"g": g, "y": y} for g, y in [("7", "2"), ("007", "3"), (" 7", "4"), ("7", "6"), (" ", "2"), ("7", "")]]
    result = stats.grouped_summary_report(rows, outcome="y", group="g")
    assert result["n"] == 4
    assert list(result["groups"]) == ["7", "007", " 7"]
    assert result["groups"]["7"]["mean"] == 4
    assert result["groups"]["007"]["std"] is None
    assert result["kind"] == "grouped_summary"
    with pytest.raises(ValueError, match="grouped_summary"):
        stats.mixed_effects_report(rows, outcome="y", group="g", predictors=[])


def test_each_complete_row_has_equal_weight():
    rows = [{"person": name, "x": str(x), "y": str(y)} for name, x, y in (("a", 0, 1), ("b", 1, -2), ("c", 2, 2))]
    for data, r, slope in ((rows, 3 / math.sqrt(156), .5), (rows + rows[:1] * 5, -2 / math.sqrt(2356), -2 / 31)):
        corr = stats.correlation_report(data, x_column="x", y_column="y", method="pearson")
        fit = stats.linear_model_report(data, outcome="y", predictors=["x"])
        assert corr["n"] == fit["n"] == len(data)
        assert corr["r"] == pytest.approx(r)
        assert fit["coefficients"]["x"] == pytest.approx(slope)


@pytest.mark.parametrize("xs, ys, expected", [
    ([1, 2, 3], [1, 3, 2], 0.5),
    (range(17), range(17), 1),
    (range(17), range(0, -17, -1), -1),
    ([1e15 - .125, 1e15], [1e15 - .375, 1e15], 1),
    ([-1e308, 0, 1e308], [1e-300, 0, -1e-300], -1),
    ([-1e308, 0, 1e308], [1, -1, 1], 0),
    ([1, 1], [1, 2], "constant"),
    ([1, -1, 0, 0], [1e-300, -1e-300, 1e308, -1e308], "too small"),
])
def test_pearson_direct_and_cli(tmp_path, capsys, xs, ys, expected):
    rows = [{"x": str(x), "y": str(y)} for x, y in zip(xs, ys, strict=True)]
    rows.append({"x": "", "y": "2"})
    table, output = tmp_path / "input.tsv", tmp_path / "result.json"
    table.write_text("x\ty\n" + "".join(f"{row['x']}\t{row['y']}\n" for row in rows))
    args = ["stats", "correlation", "--x=x", "--y=y", "--table", str(table), "--output", str(output)]
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            stats.correlation_report(rows, x_column="x", y_column="y")
        assert main(args) == 1 and expected in capsys.readouterr().err
        assert not output.exists()
        return
    report = stats.correlation_report(rows, x_column="x", y_column="y")
    assert report["n"] == len(xs) and report["r"] == expected
    assert main(args) == 0
    assert json.loads(output.read_text()) == {**report, "table": str(table)}


@pytest.mark.parametrize("sign", [-1, 1])
def test_spearman_direct_and_cli_perfect_decimal_order(tmp_path, sign):
    rows = [{"x": str(2**53 + i), "y": str(sign * i)} for i in range(17)]
    report = stats.correlation_report(rows, x_column="x", y_column="y", method="spearman")
    assert report["n"] == 17 and report["r"] == sign
    table, output = tmp_path / "input.tsv", tmp_path / "result.json"
    table.write_text("x\ty\n" + "".join(f"{row['x']}\t{row['y']}\n" for row in rows))
    assert main(["stats", "correlation", "--method=spearman", "--x=x", "--y=y",
                 "--table", str(table), "--output", str(output)]) == 0
    assert json.loads(output.read_text()) == {**report, "table": str(table)}


@pytest.mark.parametrize("sign", [-1, 1])
def test_pearson_rounds_once_near_normal_and_subnormal_midpoints(sign):
    # The last pair moves the correlation just above or below a rounding midpoint.
    u = math.ulp(0.0)
    e = sign * 2**-200
    r = stats._pearson([2, -2, 3 * u, -3 * u, 3 * u, -3 * u], [0, 0, 1, -1, e, -e])
    assert r == (2 if sign > 0 else 1) * u
    a, h, e = 2**-1020, 2**-53, sign * 2**-94
    r = stats._pearson([2, -2, a, -a, a, -a, a, -a], [0, 0, 1, -1, h, -h, e, -e])
    assert r == (math.nextafter(a / 2, 1) if sign > 0 else a / 2)


def test_python_rows_require_named_fields_and_distinct_roles():
    rows = [{"a": "1", "b": "2"}, {"a": "3"}]
    with pytest.raises(ValueError, match="row 2"):
        stats.paired_numeric_series(rows, "a", "b")
    for columns in ([], ["a", "a"], [" "], ["missing"], "a"):
        with pytest.raises(ValueError):
            stats.summary_table_report(rows, columns=columns)
    with pytest.raises(ValueError, match="intercept"):
        stats.linear_model_report(rows, outcome="a", predictors=["intercept"])


@pytest.mark.parametrize("value", ["NaN", "9e800", "-1e-800", "12/10"])
@pytest.mark.parametrize("options", [
    ["correlation", "--x", "bad", "--y", "y", "--method", "spearman"],
    ["linear_model", "--predictor", "bad", "--outcome", "y"],
    ["linear_model", "--predictor", "y", "--outcome", "bad"],
    ["anova", "--outcome", "bad", "--group", "y"],
    ["grouped_summary", "--outcome", "bad", "--group", "y"],
])
def test_malformed_measurement_never_hidden_by_missing_counterpart(tmp_path, capsys, value, options):
    table, output = tmp_path / "input.tsv", tmp_path / "result.json"
    table.write_text(f"bad\ty\n1\t1\n{value}\t\n2\t3\n3\t4\n")
    assert main(["stats", *options, "--table", str(table), "--output", str(output)]) == 1
    error = capsys.readouterr().err
    assert "bad" in error and "row 2" in error and value not in error
    assert not output.exists()


def test_stats_cli_uses_exact_labels_order_and_rank_precision(tmp_path):
    table = tmp_path / "input.csv"
    table.write_text(' y ,a,b,-sensor,"sleep, time",g\n' + "".join(
        f"{3+2*j},1,2,{2**53+j},{9-j},{'007' if j<3 else '7'}\n" for j in range(6)
    ))

    def report(kind, *options):
        output = tmp_path / f"{kind}.json"
        assert main(["stats", kind, "--table", str(table), "--output", str(output), *options]) == 0
        return json.loads(output.read_text())

    result = report("summary_table", "--column", "b", "--column", " y ", "--column", "a")
    assert result["columns"] == list(result["summaries"]) == ["b", " y ", "a"]
    assert result["summaries"][" y "]["mean"] == 8
    assert report("anova", "--group", "g", "--outcome", " y ")["f"] == pytest.approx(13.5)
    assert report("grouped_summary", "--group", "g", "--outcome", " y ")["groups"]["007"]["mean"] == 5
    model = report("linear_model", "--predictor", "sleep, time", "--outcome", " y ")
    assert model["coefficients"]["sleep, time"] == pytest.approx(-2)
    corr = report("correlation", "--x=-sensor", "--y", " y ", "--method", "spearman")
    assert corr["r"] == pytest.approx(1)


def test_projection_checks_whole_rows_and_names(tmp_path, capsys):
    table, output = tmp_path / "input.tsv", tmp_path / "result.json"
    for contents, message in [
        ("a\tb\n1\t2\n", "missing"),
        ("missing\tb\n1\n", "row 1"),
        ("missing\tb\n1\t2\t3\n", "row 1"),
        ("missing\tb\n1\t\"bad\n", "Invalid"),
        ("missing\tb\n\t\n", "row 1"),
    ]:
        table.write_text(contents)
        assert main(["stats", "summary_table", "--column", "missing", "--table", str(table), "--output", str(output)]) == 1
        assert message in capsys.readouterr().err
        assert not output.exists()


def test_correlation_help_explains_rows_default_and_missing_pairs(capsys):
    with pytest.raises(SystemExit) as caught:
        main(["stats", "correlation", "--help"])
    assert caught.value.code == 0
    text = capsys.readouterr().out.lower()
    assert all(word in text for word in ("default", "pearson", "complete", "row", "blank"))


def test_legacy_mixed_effects_explains_migration(capsys):
    with pytest.raises(SystemExit) as caught:
        main(["stats", "mixed_effects", "--outcome", "y", "--group", "g"])
    assert caught.value.code == 2
    assert "grouped_summary" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [["--x=y"], ["--method=pearson"], ["--meth=spearman"]])
def test_correlation_cli_rejects_repetition_and_abbreviations(extra, capsys):
    with pytest.raises(SystemExit) as caught:
        main(["stats", "correlation", "--table=input.tsv", "--output=result.json",
              "--method=pearson", "--x=x", "--y=y", *extra])
    assert caught.value.code == 2
    assert "error" in capsys.readouterr().err
