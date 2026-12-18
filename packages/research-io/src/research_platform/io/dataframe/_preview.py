from __future__ import annotations

from typing import Any


def _is_polars_table(table: Any) -> bool:
    return "polars" in table.__class__.__module__


def _is_pandas_table(table: Any) -> bool:
    return "pandas" in table.__class__.__module__


def format_preview(
    table: Any,
    *,
    width: int | None = None,
    max_rows: int | None = None,
    max_cols: int | None = None,
) -> str:
    if _is_polars_table(table):
        from .polars_ops import _format_polars

        return _format_polars(table, width=width, max_rows=max_rows, max_cols=max_cols)

    if _is_pandas_table(table):
        from .pandas_ops import _format_pandas

        return _format_pandas(table, width=width, max_rows=max_rows, max_cols=max_cols)

    if hasattr(table, "to_string"):
        to_string = getattr(table, "to_string")

        to_string = getattr(table, "to_string")
        if width is not None:
            try:
                return str(to_string(width=width))
            except TypeError:
                return str(to_string())
        return str(to_string())

    return str(table)
