from __future__ import annotations

import csv
import json
from decimal import Decimal, InvalidOperation, localcontext
from io import StringIO
from pathlib import Path
from typing import Any


NUMERIC_COLUMNS = ("duration", "response_time")
EVENTS_BACKENDS = ("polars", "pandas")


def validate_events_backend(backend: str, *, require_available: bool = False) -> None:
    if not isinstance(backend, str) or backend not in EVENTS_BACKENDS:
        raise ValueError(f"Unknown events backend {backend!r}. Choose 'polars' or 'pandas'.")
    if require_available and backend == "pandas":
        _load_pandas()


def _load_pandas() -> Any:
    try:
        import pandas as pd
    except ModuleNotFoundError as exc:
        if exc.name != "pandas":
            raise
        raise RuntimeError(
            "The pandas backend requires pandas to be installed. "
            "Install research-bids with the pandas extra or provide pandas in the active environment."
        ) from exc
    return pd


def _serialize_value(value: Any) -> str:
    if isinstance(value, float):
        return str(value)
    return str(value)


def _serialize_timing(value: Any) -> str:
    """Format seconds without rounding decimal input through a binary float."""
    text = str(value).strip()
    if "_" in text or not text.isascii():
        return "n/a"
    with localcontext():
        try:
            number = Decimal(text)
        except InvalidOperation:
            return "n/a"

    if number.is_nan():
        return "n/a"
    if number.is_infinite():
        return "-inf" if number.is_signed() else "inf"
    if isinstance(value, float):
        return text
    if number.is_zero():
        return "-0.0" if number.is_signed() else "0.0"

    # Match Python float notation thresholds without limiting significant digits.
    # Scientific notation also bounds expansion for extreme exponents.
    if -4 <= number.adjusted() < 16:
        whole, _, fraction = format(number, "f").partition(".")
        return f"{whole}.{fraction.rstrip('0') or '0'}"
    mantissa, exponent = format(number, "e").split("e")
    if "." in mantissa:
        mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent):+03d}"


def _write_events_tsv_polars(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with StringIO(newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows({column: _serialize_value(row[column]) for column in columns} for row in rows)
        payload = handle.getvalue().encode("utf-8")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _write_events_tsv_pandas(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    pd = _load_pandas()
    path.parent.mkdir(parents=True, exist_ok=True)

    # Serialize timings from the original row values before pandas infers dtypes.
    numeric_columns = [column for column in NUMERIC_COLUMNS if column in columns]
    serialized_rows = []
    for row in rows:
        serialized_row = row.copy()
        for column in numeric_columns:
            serialized_row[column] = _serialize_timing(row.get(column))
        serialized_rows.append(serialized_row)
    frame = pd.DataFrame(serialized_rows, columns=columns)
    frame.to_csv(path, sep="\t", index=False, na_rep="n/a", lineterminator="\n")


def write_events_tsv(path: str | Path, rows: list[dict[str, Any]], columns: list[str], *, backend: str = "polars") -> None:
    validate_events_backend(backend)
    output_path = Path(path)
    if backend == "pandas":
        _write_events_tsv_pandas(output_path, rows, columns)
        return
    _write_events_tsv_polars(output_path, rows, columns)


def write_sidecar_json(path: str | Path, payload: dict[str, Any]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return output_path
