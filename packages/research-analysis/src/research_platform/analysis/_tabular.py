from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import math
import os
import re
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, TextIO

from ._identity import validate_header


_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


def infer_delimiter(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in {".tsv", ".txt"}:
        return "\t"
    if suffix == ".csv":
        return ","
    raise ValueError(f"Unsupported tabular format for {path!s}. Use .csv, .tsv, or .txt.")


def read_input_bytes(path: str | Path, *, expected_sha256: str | None = None) -> bytes:
    """Read one input once and optionally verify the bytes before parsing them."""

    input_path = Path(path)
    if expected_sha256 is None:
        with input_path.open("rb") as handle:
            return handle.read()
    if not isinstance(expected_sha256, str) or _SHA256_PATTERN.fullmatch(expected_sha256) is None:
        raise ValueError("Expected SHA-256 must contain exactly 64 hexadecimal characters.")

    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(input_path, flags)
    except OSError as exc:
        raise ValueError(f"Input {input_path} could not be opened as a regular nonsymlink file.") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"Input {input_path} is not a regular file.")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
        if (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise ValueError(f"Input {input_path} changed while it was read.")
        try:
            current = os.lstat(input_path)
        except OSError as exc:
            raise ValueError(f"Input {input_path} changed filesystem identity while it was read.") from exc
        if stat.S_ISLNK(current.st_mode) or (current.st_dev, current.st_ino) != (after.st_dev, after.st_ino):
            raise ValueError(f"Input {input_path} changed filesystem identity while it was read.")
        payload = b"".join(chunks)
    finally:
        os.close(descriptor)

    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if not hmac.compare_digest(actual_sha256, expected_sha256.lower()):
        raise ValueError(f"SHA-256 mismatch for input {input_path}.")
    return payload


def _table_records(
    payload: bytes, *, path: str | Path, delimiter: str | None = None
) -> Iterator[list[str]]:
    """Yield the validated header, then complete records in source order."""
    if delimiter is None:
        delimiter = infer_delimiter(path)
    with io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        try:
            names = next(reader, [])
            validate_header(names)
            yield names
            for number, values in enumerate(reader, 1):
                if len(values) != len(names) or not any(value.strip() for value in values):
                    raise ValueError(f"Blank row or incorrect number of fields at data row {number}.")
                yield values
        except (csv.Error, ValueError) as exc:
            raise ValueError(f"Invalid input table {path}. {exc}") from exc


def _rows_from_bytes(
    payload: bytes, *, path: str | Path, delimiter: str | None = None
) -> tuple[list[str], list[dict[str, str]]]:
    records = _table_records(payload, path=path, delimiter=delimiter)
    names = next(records)
    return names, [dict(zip(names, values, strict=True)) for values in records]


def read_rows(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
) -> tuple[list[str], list[dict[str, str]]]:
    payload = read_input_bytes(path, expected_sha256=expected_sha256)
    return _rows_from_bytes(payload, path=path)


@contextmanager
def _new_output(path: Path, *, newline: str | None = None) -> Iterator[TextIO]:
    """Publish a closed file only if the destination name is still free."""

    collision = f"Output {path} already exists. Choose a new path."
    if os.path.lexists(path):
        raise FileExistsError(collision)

    temporary: Path | None = None
    published = False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline=newline,
            delete=False,
            dir=path.parent.resolve(strict=True),
            prefix=".analysis-",
        ) as handle:
            temporary = Path(handle.name)
            yield handle
    except OSError as exc:
        raise OSError(f"Cannot write output {path}. Check directory access and free space. {exc}") from exc
    except (ValueError, csv.Error) as exc:
        raise ValueError(f"Cannot encode output {path}. {exc}") from exc
    else:
        # Linking also guards against a writer arriving after the initial check.
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise FileExistsError(collision) from exc
        except OSError as exc:
            raise OSError(
                f"Cannot publish output {path}. Use a writable filesystem that supports hard links. {exc}"
            ) from exc
        published = True
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as exc:
                status = "Published" if published else "Failed to publish"
                raise OSError(f"{status} {path}. Could not remove temporary file {temporary}. {exc}") from exc


def write_rows(path: str | Path, *, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    table_path = Path(path)
    delimiter = infer_delimiter(table_path)
    with _new_output(table_path, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})
    return table_path


def finite_float(text: str) -> float:
    """Reject overflow and nonzero values lost to underflow."""

    value = float(text)
    try:
        if math.isfinite(value) and (value != 0 or Decimal(text).is_zero()):
            return value
    except InvalidOperation:
        pass
    raise ValueError("Expected a finite number within floating-point range.")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON object keys are not allowed.")
    return result


def read_json(path: str | Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
    payload = read_input_bytes(path, expected_sha256=expected_sha256)
    return _json_from_bytes(payload, path=path)


def _json_from_bytes(payload: bytes, *, path: str | Path) -> dict[str, Any]:
    try:
        result = json.loads(
            payload.decode("utf-8"), object_pairs_hook=_unique_object,
            parse_float=finite_float, parse_constant=finite_float,
        )
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object.")
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON input {path}. {exc}") from exc
    return result


def write_json(path: str | Path, payload: dict[str, Any], *, sort_keys: bool = True) -> Path:
    json_path = Path(path)
    with _new_output(json_path) as handle:
        json.dump(payload, handle, indent=2, sort_keys=sort_keys, allow_nan=False)
        handle.write("\n")
    return json_path


def resolve_feature_columns(
    fieldnames: list[str],
    *,
    target_column: str,
    feature_columns: list[str] | None = None,
) -> list[str]:
    if feature_columns is None:
        blocked = {target_column, "split_set"}
        return [name for name in fieldnames if name not in blocked]

    explicit_columns = list(feature_columns)
    if not explicit_columns:
        raise ValueError("Explicit feature columns must contain at least one column.")
    if any(not isinstance(name, str) or not name.strip() for name in explicit_columns):
        raise ValueError("Explicit feature columns must contain only non-blank strings.")

    seen: set[str] = set()
    duplicates: list[str] = []
    for name in explicit_columns:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise ValueError(f"Duplicate feature columns are not allowed: {', '.join(duplicates)}")
    if target_column in explicit_columns:
        raise ValueError(f"Target column {target_column!r} cannot also be a feature column.")

    reserved = [name for name in explicit_columns if name == "split_set"]
    if reserved:
        raise ValueError(f"Reserved generated columns cannot be feature columns: {', '.join(reserved)}")

    missing = [name for name in explicit_columns if name not in fieldnames]
    if missing:
        raise ValueError(f"Unknown feature columns: {', '.join(missing)}")
    return explicit_columns


def infer_numeric_feature_columns(
    *,
    rows: list[dict[str, str]],
    fieldnames: list[str],
    target_column: str,
    feature_columns: list[str] | None = None,
) -> list[str]:
    candidates = resolve_feature_columns(fieldnames, target_column=target_column, feature_columns=feature_columns)
    if feature_columns is not None:
        for column in candidates:
            for row_number, row in enumerate(rows, start=1):
                numeric_value(row[column], column=column, row_number=row_number)
        return candidates

    numeric_columns: list[str] = []
    for column in candidates:
        try:
            for row_number, row in enumerate(rows, start=1):
                numeric_value(row[column], column=column, row_number=row_number)
        except ValueError:
            continue
        numeric_columns.append(column)
    if not numeric_columns:
        raise ValueError("No numeric feature columns were available for this slice.")
    return numeric_columns


def numeric_value(value: str | None, *, column: str, row_number: int) -> float:
    try:
        if value is not None:
            return finite_float(value)
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"Column {column!r} must be numeric and finite within floating-point range at row {row_number}.")
