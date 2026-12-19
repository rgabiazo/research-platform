from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence
from pathlib import Path

DELIMITED = {"csv", "tsv", "txt"}


def column_names(value: str | Sequence[str]) -> tuple[str, ...]:
    names = (value,) if isinstance(value, str) else value
    if not isinstance(names, Sequence) or not names:
        raise ValueError("Expected one or more column names.")
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Column names must be nonblank strings.")
    if len(set(names)) != len(names):
        raise ValueError("Column names must be distinct.")
    return tuple(names)


def checked_read_options(format_name: str, options: Mapping, identifiers: tuple[str, ...]):
    allowed = {"separator", "string_columns"} if format_name in DELIMITED else {"string_columns"}
    if options.keys() - allowed:
        raise ValueError("Unsupported read options for declared identifiers.")
    extra = column_names(options["string_columns"]) if "string_columns" in options else ()
    if format_name not in DELIMITED and not set(extra).issubset(identifiers):
        raise ValueError("String conversion is unsupported for typed binary inputs.")
    separator = options.get("separator", "\t" if format_name == "tsv" else ",")
    if separator not in (",", "\t", ";", "|") or (format_name == "tsv" and separator != "\t"):
        raise ValueError("Unsupported delimiter for declared identifiers.")
    return separator, tuple(dict.fromkeys((*identifiers, *extra)))


def checked_csv(data: bytes, separator: str, strings: tuple[str, ...], optional_strings: tuple[str, ...]):
    # Compare against the exact decoded fields. This also detects backend
    # header repair, skipped records and dialect differences.
    text = data.decode("utf-8-sig")
    if "\x00" in text:
        raise ValueError("NUL bytes are unsupported in checked delimited inputs.")
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=separator, strict=True)
    header = column_names(next(reader))
    if not set(strings).issubset(header):
        raise ValueError("A declared column is absent from the input header.")
    strings = (*strings, *(name for name in optional_strings if name in header and name not in strings))
    positions = {name: header.index(name) for name in strings}
    fields: dict[str, list[str]] = {name: [] for name in strings}
    for row in reader:
        if len(row) != len(header):
            raise ValueError("A delimited row differs from the header width.")
        for name, index in positions.items():
            fields[name].append(row[index])
    return header, fields


def read_checked(backend, path: Path, format_name, lazy, options, identifiers, optional_strings=()):
    separator, strings = checked_read_options(format_name, options, identifiers)
    try:
        data = path.read_bytes()
        if format_name in DELIMITED:
            header, fields = checked_csv(data, separator, strings, optional_strings)
            frame = backend.read_literal_csv(data, separator, tuple(fields), identifiers)
            if tuple(frame.columns) != header or any(
                list(frame[name]) != fields[name] for name in identifiers
            ):
                raise ValueError("Delimited input changed during parsing.")
        else:
            frame = backend.read_literal_binary(data, format_name)
        frame = backend.check_identifiers(frame, identifiers)
    except MemoryError:
        raise
    except Exception:
        raise ValueError(
            "Cannot read declared identifiers. Check UTF-8 headers, field counts, "
            "text types and nonblank identifier values."
        ) from None
    return frame.lazy() if lazy else frame
