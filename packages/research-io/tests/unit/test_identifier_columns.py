from __future__ import annotations

import csv
import sys

import pytest

from research_platform.io import collect_tabular, merge_tabular, merge_tabulars, read_tabular, read_tabulars
from research_platform.io.cli import main


@pytest.mark.parametrize("backend", ["polars", "pandas"])
def test_literal_mixed_composite_cardinality_and_unmatched_readings(tmp_path, backend):
    pytest.importorskip(backend)
    readings = tmp_path / "readings.csv"
    calibration = tmp_path / "calibration.csv"
    readings.write_text("station,visit,L\n01,1,1\n1,1,2\n01,2,3\n01,1,4\n3,1,5\n")
    calibration.write_text("code,occasion,R\n01,1,1\n1,1,2\n01,2,3\n2,1,4\n")
    left = read_tabular(readings, backend=backend, identifier_columns="station")
    right = read_tabular(calibration, backend=backend, identifier_columns="code")
    keys = dict(left_on=["station", "visit"], right_on=["code", "occasion"],
                identifier_columns=["station"], backend=backend)
    pairs = {(1, 1), (2, 2), (3, 3), (4, 1)}
    joined = merge_tabular(left, right, validate="m:1", **keys)
    assert sorted(zip(joined["L"], joined["R"])) == sorted(pairs)
    reverse = merge_tabular(right, left, left_on=keys["right_on"], right_on=keys["left_on"],
                            identifier_columns="code", backend=backend, validate="1:m")
    assert sorted(zip(reverse["L"], reverse["R"])) == sorted(pairs)
    supported = merge_tabular(left, right, how="left", validate="m:1", **keys)
    assert sorted(supported["L"]) == [1, 2, 3, 4, 5]
    assert sum(1 for value in supported["R"] if value is None or value != value) == 1
    with calibration.open("a") as file:
        file.write("01,1,1\n")
    repeated = read_tabular(calibration, backend=backend, identifier_columns="code")
    for cardinality in ("m:1", "1:1"):
        with pytest.raises(ValueError):
            merge_tabular(left, repeated, validate=cardinality, **keys)
    expanded = merge_tabular(left, repeated, **keys)
    assert sorted(zip(expanded["L"], expanded["R"])) == sorted([*pairs, (1, 1), (4, 1)])


@pytest.mark.parametrize("backend", ["polars", "pandas"])
def test_checked_read_preserves_literal_fields_and_unrelated_missing_values(tmp_path, backend):
    pytest.importorskip(backend)
    file = tmp_path / "part1.txt"
    file.write_bytes(b'code|y|extra\r\nNA||001\r\n" 01 "|2|003\r\n')
    table, = read_tabulars(str(tmp_path / "*.txt"), backend=backend, identifier_columns="code",
                           read_kwargs={"separator": "|", "string_columns": ["extra"]})
    assert list(table["code"]) == ["NA", " 01 "]
    assert list(table["extra"]) == ["001", "003"]
    assert list(table["y"])[1] == 2
    missing = list(table["y"])[0]
    assert missing is None or missing != missing


@pytest.mark.parametrize("payload", [
    b"id,id\n01,1\n", b"id,\n01,1\n", b"x,y\n01,1\n", b"id,y\n ,1\n",
    b"id,y\n,1\n", b"id,y\n01,1,2\n", b"id,y\n\xff,1\n",
])
def test_checked_header_or_field_refusal_has_no_source_details(tmp_path, payload):
    file = tmp_path / "withheld.csv"
    file.write_bytes(payload)
    with pytest.raises(ValueError) as err:
        read_tabular(file, identifier_columns="id")
    assert file.name not in str(err.value)
    assert err.value.__suppress_context__


@pytest.mark.parametrize("options", [
    {"schema_overrides": ["Int64"]}, {"dtype": str}, {"converters": {"id": int}},
    {"parse_dates": ["t"]}, {"try_parse_dates": True}, {"new_columns": ["id"]},
    {"separator": " "}, {"string_columns": ["missing"]},
])
def test_checked_read_refuses_unverified_parser_controls(tmp_path, options):
    file = tmp_path / "panel.csv"
    file.write_text("id,t\n01,2020-01-01\n")
    with pytest.raises(ValueError):
        read_tabular(file, identifier_columns="id", read_kwargs=options)


@pytest.mark.parametrize("backend", ["polars", "pandas"])
def test_typed_key_mismatches_refused_before_any_join(backend):
    api = pytest.importorskip(backend)
    integer = api.DataFrame({"id": [1]})
    floating = api.DataFrame({"id": [1.0]})
    with pytest.raises(ValueError, match="matching types"):
        merge_tabular(integer, floating, on="id", backend=backend)
    with pytest.raises(ValueError):
        merge_tabulars([integer, integer, floating], on="id", backend=backend)
    with pytest.raises(ValueError):
        merge_tabular(integer, integer, on="id", identifier_columns="id", backend=backend)
    with pytest.raises(ValueError, match="exactly two"):
        merge_tabulars([integer] * 3, on="id", validate="1:1", backend=backend)


def test_lazy_snapshot_and_actual_input_validation(tmp_path):
    pl = pytest.importorskip("polars")
    file = tmp_path / "table.csv"
    file.write_text("id,y\n01,1\n")
    original = read_tabular(file, lazy=True, identifier_columns="id")
    file.write_text("id,y\n1,1\n")
    assert collect_tabular(original)["id"].to_list() == ["01"]

    mutable = pl.scan_csv(file, schema_overrides={"id": pl.String})
    joined = merge_tabular(mutable, original, on="id", identifier_columns="id")
    file.write_text("id,y\n01,1\n ,2\n")
    with pytest.raises(Exception, match="nonblank"):
        joined.select("y").head(1).collect()


@pytest.mark.parametrize("options,count", [([], 5), (["--literal-keys"], 3), (["--string-columns", "id"], 3)])
def test_cli_pair_membership_and_inference_warning(tmp_path, options, count, monkeypatch, capsys):
    a, b, output = [tmp_path / name for name in ("a.csv", "b.csv", "result.csv")]
    a.write_text("id,L\n01,1\n1,2\n2,3\n")
    b.write_text("id,R\n01,1\n1,2\n2,3\n")
    monkeypatch.setattr(sys, "argv", ["research-io", "merge", str(a), str(b), "--on", "id",
                                      *options, "--output", str(output)])
    assert main() == 0
    with output.open() as file:
        rows = list(csv.DictReader(file))
    expected = [("1", "1"), ("2", "2"), ("3", "3")]
    if count == 5:
        expected.extend([("1", "2"), ("2", "1")])
    assert sorted((row["L"], row["R"]) for row in rows) == sorted(expected)
    assert ("inferred delimited" in capsys.readouterr().err) == (count == 5)


@pytest.mark.parametrize("backend", ["polars", "pandas"])
@pytest.mark.parametrize("missing", [None, float("nan")])
def test_protected_composite_requires_numeric_visit_on_unmatched_rows(backend, missing):
    api = pytest.importorskip(backend)
    left = api.DataFrame({"id": ["01", "absent"], "visit": [1.0, missing]})
    right = api.DataFrame({"id": ["01"], "visit": [1.0]})
    with pytest.raises(ValueError, match="present values"):
        merge_tabular(left, right, on=["id", "visit"], identifier_columns="id", backend=backend)


def test_protected_full_join_keeps_right_only_identity_for_later_tables():
    pl = pytest.importorskip("polars")
    tables = [
        pl.DataFrame({"id": ["01"], "first": [1]}),
        pl.DataFrame({"id": ["1"], "second": [2]}),
        pl.DataFrame({"id": ["1"], "third": [3]}),
    ]
    merged = merge_tabulars(tables, on="id", how="full", identifier_columns="id")
    assert merged.sort("id").rows() == [("01", 1, None, None), ("1", None, 2, 3)]


@pytest.mark.parametrize("selector", [
    ["--on", ""], ["--on", "   "], ["--left-on", "id", "--right-on", ""],
])
def test_blank_selector_fails_before_opening_inputs(selector, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["research-io", "merge", "withheld-a.csv", "withheld-b.csv",
                                      *selector, "--literal-keys"])
    assert main() == 1
    message = capsys.readouterr().err
    assert "nonblank" in message and "withheld" not in message


@pytest.mark.parametrize("right_key", ["id", "code"])
def test_cli_side_specific_strings_protect_headers_and_aliases(tmp_path, monkeypatch, capsys, right_key):
    left, right, output = [tmp_path / name for name in ("left.csv", "right.csv", "out.csv")]
    left.write_text("id,extra\n01,001\n1,002\n")
    right.write_text(f"{right_key},extra\n01,001\n1,002\n")
    strings = ["id", "extra"] if right_key == "id" else ["id", "code", "extra"]
    monkeypatch.setattr(sys, "argv", ["research-io", "merge", str(left), str(right),
                                      "--left-on", "id", "--right-on", right_key,
                                      "--string-columns", *strings, "--output", str(output)])
    assert main() == 0
    with output.open() as file:
        rows = list(csv.DictReader(file))
    assert sorted((row["id"], row["extra"]) for row in rows) == [("01", "001"), ("1", "002")]
    assert "warning:" not in capsys.readouterr().err
    right.write_text(f"{right_key},{right_key},extra\n01,01,001\n")
    assert main() == 1
    assert "identifiers" in capsys.readouterr().err


@pytest.mark.parametrize("auto", [True, False])
def test_lazy_cli_has_one_inference_warning_and_one_expansion_per_path(tmp_path, monkeypatch, capsys, auto):
    import warnings
    from research_platform.io.readers import tabular

    paths = [tmp_path / name for name in ("left1.csv", "right.csv", "third.csv")]
    for path in paths:
        path.write_text("id\n01\n")
    inputs = [str(tmp_path / "left*.csv"), str(paths[1])]
    options = [] if auto else ["--on", "id"]
    if not auto:
        inputs.append(str(paths[2]))
    expanded = []
    expand = tabular.expand_paths

    def track(path):
        expanded.append(path)
        return expand(path)

    monkeypatch.setattr(tabular, "expand_paths", track)
    monkeypatch.setattr(sys, "argv", ["research-io", "merge", *inputs, *options,
                                      "--lazy", "--output", str(tmp_path / "out.csv")])
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        assert main() == 0
    assert not [item for item in captured if item.category.__name__ == "PerformanceWarning"]
    assert capsys.readouterr().err.count("inferred delimited") == 1
    assert expanded == inputs


@pytest.mark.parametrize("lazy", [False, True])
def test_side_specific_join_preserves_requested_strings_present_on_both_sides(tmp_path, monkeypatch, lazy):
    left, right, output = [tmp_path / name for name in ("left.csv", "right.csv", "merged.csv")]
    left.write_text("id,code,L\n007,001,1\n7,009,2\n")
    right.write_text("code,id,R\n007,011,1\n7,012,2\n")
    options = ["--lazy"] if lazy else []
    monkeypatch.setattr(sys, "argv", ["research-io", "merge", str(left), str(right),
                                      "--left-on", "id", "--right-on", "code", *options,
                                      "--string-columns", "id", "code", "id", "--output", str(output)])
    assert main() == 0
    with output.open() as file:
        rows = sorted(csv.DictReader(file), key=lambda row: row["L"])
    assert [(r["id"], r["code"], r["id_right"], r["L"], r["R"]) for r in rows] == [
        ("007", "001", "011", "1", "1"), ("7", "009", "012", "2", "2"),
    ]
