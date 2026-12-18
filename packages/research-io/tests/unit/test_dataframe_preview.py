from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from research_platform.io import preview_tabular
from research_platform.io.dataframe._preview import format_preview


@pytest.mark.parametrize("lazy", [False, True])
def test_polars_preview_preserves_head_columns_nulls_and_string_ids(lazy):
    pl = pytest.importorskip("polars")
    table = pl.DataFrame(
        {
            "code": [f"00{i}X" for i in range(6)],
            "value": [None, 1, 2, 3, 4, 5],
            "extra_field": ["extra"] * 6,
        }
    )
    if lazy:
        table = table.lazy()

    default = preview_tabular(table)
    assert all(f"00{i}X" in default for i in range(5))
    assert "005X" not in default
    assert "extra_field" in default

    window = preview_tabular(table, n=2, cols=2)
    assert all(value in window for value in ("code", "value", "000X", "001X", "null"))
    assert all(value not in window for value in ("002X", "extra_field", "…", "..."))

    complete = preview_tabular(table, n=1, cols=1, display_all=True)
    assert "005X" in complete
    assert "extra_field" in complete


def test_polars_preview_width_and_display_settings_are_restored():
    pl = pytest.importorskip("polars")
    table = pl.DataFrame({"code": ["0010001.00"], "description": ["long description of a row"]})
    with pl.Config(tbl_rows=1, tbl_cols=1, tbl_width_chars=17):
        before = pl.Config.state()
        wide = preview_tabular(table)
        narrow = preview_tabular(table, width=22)
        assert pl.Config.state() == before

    assert "0010001.00" in wide
    assert "long description of a row" in wide
    assert max(map(len, narrow.splitlines())) < max(map(len, wide.splitlines()))


def test_polars_preview_restores_display_settings_after_formatting_failure():
    pl = pytest.importorskip("polars")

    class FailingTable:
        __module__ = "polars.testing"

        def to_string(self, *, width, truncate):
            assert width == 72
            assert truncate is False
            state = pl.Config.state()
            assert state["POLARS_FMT_MAX_ROWS"] == "3"
            assert state["POLARS_FMT_MAX_COLS"] == "2"
            assert state["POLARS_TABLE_WIDTH"] == "72"
            raise RuntimeError("synthetic formatting failure")

    with pl.Config(tbl_rows=1, tbl_cols=1, tbl_width_chars=17):
        before = pl.Config.state()
        with pytest.raises(RuntimeError, match="synthetic formatting failure"):
            format_preview(FailingTable(), width=72, max_rows=3, max_cols=2)
        assert pl.Config.state() == before


def test_polars_preview_retries_width_only_then_representation():
    pytest.importorskip("polars")

    class WidthOnlyTable:
        __module__ = "polars.testing"

        def to_string(self, *, width):
            return f"width={width}"

    class RepresentationTable:
        __module__ = "polars.testing"

        def to_string(self):
            return "unconfigured"

        def __str__(self):
            return "representation"

    assert format_preview(WidthOnlyTable()) == "width=10000"
    assert format_preview(WidthOnlyTable(), width=42) == "width=42"
    assert format_preview(RepresentationTable()) == "representation"


def test_polars_preview_falls_back_when_library_is_unavailable_after_use(monkeypatch):
    pl = pytest.importorskip("polars")
    assert "warm-up" in preview_tabular(pl.DataFrame({"value": ["warm-up"]}))

    class OptionalTable:
        __module__ = "polars.testing"

        def to_string(self):
            return "unconfigured output"

        def __str__(self):
            return "representation"

    monkeypatch.setitem(sys.modules, "polars", None)
    assert format_preview(OptionalTable(), width=42, max_rows=2, max_cols=1) == "unconfigured output"


def test_pandas_like_preview_signatures_work_without_pandas(monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", None)

    class FullTable:
        __module__ = "pandas.testing"

        def to_string(self, *, index, max_rows, max_cols, max_colwidth):
            assert max_rows == 2
            assert max_cols == 3
            assert max_colwidth is None
            assert index is False
            return "full"

    class IndexOnlyTable:
        __module__ = "pandas.testing"

        def to_string(self, *, index):
            assert index is False
            return "index only"

    class LegacyTable:
        __module__ = "pandas.testing"

        def to_string(self):
            return "legacy"

    for table, expected in (
        (FullTable(), "full"),
        (IndexOnlyTable(), "index only"),
        (LegacyTable(), "legacy"),
    ):
        assert format_preview(table, width=40, max_rows=2, max_cols=3) == expected


def test_generic_preview_uses_width_if_supported_and_then_plain_representation():
    class WidthOnlyTable:
        def to_string(self, *, width):
            return f"width={width}"

    class NoArgumentsTable:
        def to_string(self):
            return "no arguments"

    assert format_preview(WidthOnlyTable(), width=42) == "width=42"
    assert format_preview(NoArgumentsTable(), width=42) == "no arguments"
    assert format_preview(NoArgumentsTable()) == "no arguments"
    assert format_preview("plain text") == "plain text"


def test_preview_import_and_optional_fallback_do_not_load_dataframe_libraries():
    package_root = Path(__file__).resolve().parents[2]
    script = """
import builtins
import sys

sys.path.insert(0, sys.argv[1])
blocked = {"polars", "pandas", "numpy", "pyarrow"}
attempts = []
real_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        attempts.append(name)
        raise ModuleNotFoundError(f"No module named {name!r}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
from research_platform.io import preview_tabular
from research_platform.io.dataframe._preview import format_preview

class OptionalTable:
    __module__ = "polars.testing"
    def to_string(self):
        return "unconfigured output"

assert callable(preview_tabular)
assert attempts == []
assert format_preview(OptionalTable(), width=42) == "unconfigured output"
assert format_preview("plain text") == "plain text"
assert not blocked.intersection(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-ISB", "-c", script, str(package_root / "src")],
        cwd=package_root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
