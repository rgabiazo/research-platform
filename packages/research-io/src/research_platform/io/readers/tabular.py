from __future__ import annotations

import warnings
from collections.abc import Sequence

from research_platform.io.dataframe._backend_protocol import LazyBackendUnsupportedError
from research_platform.io.dataframe._identifiers import column_names, read_checked
from research_platform.io.dataframe._paths import ensure_same_format, expand_paths
from research_platform.io.dataframe.adapters import resolve_backend


def read_tabular(
    paths,
    *,
    format: str | None = None,
    backend: str = "polars",
    lazy: bool = False,
    read_kwargs: dict | None = None,
    identifier_columns: str | Sequence[str] | None = None,
):
    """Read one table from one or many files.

    Multiple paths are concatenated into a single table.
    """

    if identifier_columns is not None:
        return _read_checked_table(paths, format, backend, lazy, read_kwargs, identifier_columns)

    table, _ = _read_inferred(paths, format, backend, lazy, read_kwargs)
    return table


def _read_checked_table(paths, format_name, backend, lazy, options, identifiers, optional_strings=()):
    backend_api = resolve_backend(backend)
    frames = _read_checked_frames(paths, format_name, backend_api, lazy, options, identifiers, optional_strings)
    if len(frames) == 1:
        return frames[0]
    try:
        return backend_api.concat(frames)
    except MemoryError:
        raise
    except Exception:
        raise ValueError("Checked inputs must have compatible schemas.") from None


def _read_inferred(paths, format_name, backend, lazy, read_kwargs):
    _warn_date_inference(read_kwargs)
    expanded = expand_paths(paths)
    format_name = ensure_same_format(expanded, format_name)
    backend_api = resolve_backend(backend)
    table = backend_api.read(expanded, format=format_name, lazy=lazy, read_kwargs=read_kwargs or {})
    return table, format_name


def read_tabulars(
    paths,
    *,
    format: str | None = None,
    backend: str = "polars",
    lazy: bool = False,
    read_kwargs: dict | None = None,
    identifier_columns: str | Sequence[str] | None = None,
) -> list:
    """Read one or more tables and return one table per input path."""

    backend_api = resolve_backend(backend)
    if identifier_columns is not None:
        return _read_checked_frames(paths, format, backend_api, lazy, read_kwargs, identifier_columns)

    expanded = expand_paths(paths)
    format_name = ensure_same_format(expanded, format)
    _warn_date_inference(read_kwargs)
    return [
        backend_api.read([path], format=format_name, lazy=lazy, read_kwargs=read_kwargs or {})
        for path in expanded
    ]


def _read_checked_frames(paths, format_name, backend_api, lazy, options, identifiers, optional_strings=()):
    identifiers = column_names(identifiers)
    try:
        expanded = expand_paths(paths)
        format_name = ensure_same_format(expanded, format_name)
    except (ValueError, OSError):
        raise ValueError("Cannot resolve the checked inputs with a common supported format.") from None
    if lazy and not backend_api.supports_lazy:
        raise LazyBackendUnsupportedError("This backend does not support lazy=True.")
    return [
        read_checked(backend_api, path, format_name, lazy, options or {}, identifiers, optional_strings)
        for path in expanded
    ]


def _warn_date_inference(options):
    if options and (options.get("try_parse_dates") or options.get("parse_dates")):
        warnings.warn("Automatic date parsing may lose timestamp precision. "
                      "Read exact text or supply a precise temporal schema.", UserWarning, stacklevel=3)
