"""Column roles and selected cells for row-level statistics."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from decimal import Decimal
from typing import Any

from ._identity import validate_header
from ._tabular import numeric_value


ROLES = {
    "correlation": ("x", "y"),
    "summary_table": ("columns",),
    "linear_model": ("outcome", "predictors"),
    "anova": ("outcome", "group"),
    "grouped_summary": ("outcome", "group"),
}
REPEATED = {"columns": "column", "predictors": "predictor"}
MIGRATION = (
    "mixed_effects did not fit a model. Use grouped_summary with outcome and group, "
    "remove predictors, or use summary_table for ungrouped summaries."
)


def settings(options: Mapping[str, Any], *, project: bool = False) -> tuple[dict[str, Any], list[str]]:
    config = dict(options)
    kind = config.get("kind")
    if kind == "mixed_effects":
        raise ValueError(MIGRATION)
    if not isinstance(kind, str) or kind not in ROLES:
        raise ValueError(f"Choose analysis.kind from {', '.join(ROLES)}.")
    if project:
        for key in REPEATED:
            value = config.get(key)
            if isinstance(value, str):
                if "," in value:
                    raise ValueError(f"Use a YAML list for analysis.{key}, with one exact column name per line.")
                config[key] = [value]
        if kind == "anova" and "predictors" in config:
            legacy = config.pop("predictors")
            if "group" in config or not isinstance(legacy, list) or len(legacy) != 1:
                raise ValueError("Specify exactly one analysis.group for ANOVA and omit predictors.")
            config["group"] = legacy[0]

    allowed = {"kind", *ROLES[kind]}
    if kind == "correlation":
        allowed.add("method")
        if config.setdefault("method", "pearson") not in ("pearson", "spearman"):
            raise ValueError("Correlation method must be pearson or spearman.")
    for name in config:
        if name not in allowed:
            raise ValueError(f"Remove unsupported analysis option {name!r} for {kind}.")

    names = []
    for role in ROLES[kind]:
        value = config.get(role)
        if role in REPEATED:
            if not isinstance(value, list) or not value:
                raise ValueError(f"analysis.{role} requires a nonempty list of column names.")
            names.extend(value)
        else:
            names.append(value)
    for name in names:
        if not isinstance(name, str) or not name.strip() or "\0" in name:
            raise ValueError(f"Supply nonblank text column names for {', '.join(ROLES[kind])}.")
        if project and "${" in name:
            raise ValueError("Use literal column names without environment placeholders. Rename the column if needed.")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate columns are not allowed. Use distinct columns for each analysis role.")
    if "intercept" in config.get("predictors", []):
        raise ValueError("Rename the predictor 'intercept'. This label is reserved for the fitted intercept.")
    return config, names


def positions(header: list[str], names: list[str]) -> list[int]:
    lookup = {name: index for index, name in enumerate(header)}
    for name in names:
        if name not in lookup:
            raise ValueError(f"Unknown column {name!r}. Check the exact input header.")
    return [lookup[name] for name in names]


def named_rows(rows: Iterable[Mapping[str, Any]], names: list[str]) -> Iterator[list[Any]]:
    expected = None
    for number, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"Expected a mapping at row {number}.")
        if expected is None:
            header = list(row)
            validate_header(header)
            positions(header, names)
            expected = set(header)
        elif row.keys() != expected:
            raise ValueError(f"Column names differ at row {number}. Check the table schema.")
        yield [row[name] for name in names]


def number(raw: Any, name: str, index: int, *, rank: bool = False) -> float | Decimal | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if not isinstance(raw, str):
        if isinstance(raw, (int, float, Decimal)) and not isinstance(raw, bool):
            raw = str(raw)
        else:
            raise ValueError(f"Use a finite number or blank for column {name!r} at row {index}.")
    value = numeric_value(raw, column=name, row_number=index)
    # Validate binary64 range first, but distinguish decimal ranks that round to the same float.
    return Decimal(raw) if rank else value


def complete_rows(
    records: Iterable[Sequence[Any]], names: list[str], *, rank: bool = False
) -> Iterator[list]:
    for index, record in enumerate(records, 1):
        values = [number(raw, name, index, rank=rank) for name, raw in zip(names, record, strict=True)]
        if None not in values:
            yield values
