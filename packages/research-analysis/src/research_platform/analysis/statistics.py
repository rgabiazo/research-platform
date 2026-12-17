"""Reusable, equally row-weighted statistics for named tabular measurements."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from decimal import Decimal
from fractions import Fraction
from itertools import zip_longest
import math
from statistics import mean, stdev
from typing import Any

from ._identity import _CANONICAL
from ._numeric import pearson as _pearson
from ._statistics import MIGRATION, REPEATED, ROLES, complete_rows, named_rows, number, positions, settings
from ._tabular import _table_records


def plan_statistics(source_bytes: bytes | None, config: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Check a managed plan. Omit the snapshot only when rebuilding a previously checked request."""
    options = dict(config)
    table = options.pop("input_table", None)
    if not isinstance(table, str) or not table or table.strip() != table:
        raise ValueError("Set analysis.input_table to an unpadded text path.")
    resolved, names = settings(options, project=True)
    if source_bytes is not None:
        positions(next(_table_records(source_bytes, path=table)), names)
    kind = resolved["kind"]
    args = ["stats", kind]
    fields = {"table": table, **{key: resolved[key] for key in ROLES[kind]}}
    for key, value in fields.items():
        flag = "--" + REPEATED.get(key, key)
        for item in value if isinstance(value, list) else (value,):
            if item.startswith("-"):
                args.append(f"{flag}={item}")
            else:
                args.extend((flag, item))
    if "method" in resolved:
        args.extend(("--method", resolved["method"]))
    return dict(resolved, input_table=table), args


def statistics_report(source_bytes: bytes, config: dict[str, Any]) -> dict[str, Any]:
    """Compute a report from one table snapshot without retaining unselected cells."""
    options = dict(config)
    table = options.pop("input_table", None)
    if not isinstance(table, str) or not table:
        raise ValueError("Supply an input table path.")
    resolved, names = settings(options)
    records = _table_records(source_bytes, path=table)
    indices = positions(next(records), names)
    selected = ([row[i] for i in indices] for row in records)
    return {**_report(resolved, names, selected), "table": table}


def validate_statistics_report(source_bytes: bytes, config: dict[str, Any], report: dict[str, Any]) -> None:
    expected = statistics_report(source_bytes, config)
    chunks = zip_longest(_CANONICAL.iterencode(report), _CANONICAL.iterencode(expected))
    if any(actual != wanted for actual, wanted in chunks):
        raise ValueError("Statistics report differs from the reviewed table or settings.")


def numeric_series(rows: list[dict[str, str]], column: str) -> list[float]:
    _, names = settings({"kind": "summary_table", "columns": [column]})
    return [row[0] for row in complete_rows(named_rows(rows, names), names)]


def paired_numeric_series(rows: list[dict[str, str]], x_column: str, y_column: str) -> tuple[list[float], list[float]]:
    _, names = settings({"kind": "correlation", "x": x_column, "y": y_column})
    return _pairs(named_rows(rows, names), names, rank=False)


def _from_rows(rows, **options) -> dict[str, Any]:
    config, names = settings(options)
    return _report(config, names, named_rows(rows, names))


def correlation_report(
    rows: list[dict[str, str]], *, x_column: str, y_column: str, method: str = "pearson",
) -> dict[str, object]:
    return _from_rows(rows, kind="correlation", x=x_column, y=y_column, method=method)


def summary_table_report(rows: list[dict[str, str]], *, columns: list[str]) -> dict[str, object]:
    return _from_rows(rows, kind="summary_table", columns=columns)


def linear_model_report(rows: list[dict[str, str]], *, outcome: str, predictors: list[str]) -> dict[str, object]:
    return _from_rows(rows, kind="linear_model", outcome=outcome, predictors=predictors)


def anova_report(rows: list[dict[str, str]], *, outcome: str, group: str) -> dict[str, object]:
    return _from_rows(rows, kind="anova", outcome=outcome, group=group)


def grouped_summary_report(rows: list[dict[str, str]], *, outcome: str, group: str) -> dict[str, object]:
    return _from_rows(rows, kind="grouped_summary", outcome=outcome, group=group)


def mixed_effects_report(rows: list[dict[str, str]], *, outcome: str, predictors: list[str], group: str | None):
    raise ValueError(MIGRATION)


def _pairs(records, names, *, rank):
    xs, ys = [], []
    for x, y in complete_rows(records, names, rank=rank):
        xs.append(x)
        ys.append(y)
    return xs, ys


def _report(
    config: dict[str, Any], names: list[str], records: Iterable[Sequence[Any]],
) -> dict[str, Any]:
    kind = config["kind"]
    if kind == "summary_table":
        columns = {name: [] for name in names}
        for index, row in enumerate(records, 1):
            for name, cell in zip(names, row, strict=True):
                value = number(cell, name, index)
                if value is not None:
                    columns[name].append(value)
        return {**config, "summaries": {name: _summary(values) for name, values in columns.items()}}
    if kind == "correlation":
        rank = config["method"] == "spearman"
        xs, ys = _pairs(records, names, rank=rank)
        if len(xs) < 2:
            raise ValueError("Correlation requires at least two complete numeric pairs.")
        if rank:
            xs, ys = _ranks(xs), _ranks(ys)
        r = _pearson(xs, ys)
        if not -1 <= r <= 1:
            raise ValueError("Correlation outside [-1, 1]. Check the input scale.")
        return {**config, "n": len(xs), "r": r}
    if kind == "linear_model":
        matrix, targets = [], []
        for outcome, *predictors in complete_rows(records, names):
            targets.append(outcome)
            matrix.append([1.0, *predictors])
        if len(matrix) < len(names):
            raise ValueError("Linear model requires at least as many complete rows as coefficients.")
        coefficients = _least_squares(matrix, targets)
        if not all(map(math.isfinite, coefficients)):
            raise ValueError("Nonfinite model coefficient. Check the input scale.")
        labels = ["intercept", *config["predictors"]]
        return {**config, "n": len(targets), "coefficients": dict(zip(labels, coefficients, strict=True))}

    groups: dict[str, list[float]] = defaultdict(list)
    for index, (raw, label) in enumerate(records, 1):
        value = number(raw, names[0], index)
        if label is not None and not isinstance(label, str):
            raise ValueError(f"Use a text group label for column {names[1]!r} at row {index}.")
        if value is not None and label and label.strip():
            groups[label].append(value)
    summaries = {label: _summary(values) for label, values in groups.items()}
    report = {**config, "n": sum(map(len, groups.values())), "groups": summaries}
    if kind == "anova":
        report.update(_anova(groups))
    return report


def _anova(groups: dict[str, list[float]]) -> dict[str, Any]:
    if len(groups) < 2:
        raise ValueError("ANOVA requires at least two groups.")
    all_values = [value for values in groups.values() for value in values]
    grand_mean = _mean(all_values)
    between = within = 0.0
    for values in groups.values():
        center = _mean(values)
        between += len(values) * (center - grand_mean) ** 2
        within += sum((value - center) ** 2 for value in values)
    df_between = len(groups) - 1
    df_within = len(all_values) - len(groups)
    if not df_within or not 0 < within / df_within < math.inf:
        raise ValueError("ANOVA requires positive finite within-group variation and residual degrees of freedom.")
    f = (between / df_between) / (within / df_within)
    if not 0 <= f < math.inf:
        raise ValueError("ANOVA F is outside its finite range. Check the input scale.")
    return {"f": f, "df_between": df_between, "df_within": df_within}


def _summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    low, high = min(values), max(values)
    center = low if low == high else mean(values)
    error = "Cannot represent the sample summary. Please rescale the measurements."
    sd = None if len(values) == 1 else 0.0
    if low != high:
        if center == 0:
            try:
                total = math.fsum(values)
            except OverflowError:
                total = sum(map(Fraction, values))
            if total:
                raise ValueError(error)
        try:
            sd = stdev(values)
        except OverflowError as exc:
            raise ValueError(error) from exc
        if not 0 < sd < math.inf:
            raise ValueError(error)
    return {"n": len(values), "mean": center, "std": sd, "min": low, "max": high}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _ranks(values: list[Decimal]) -> list[float]:
    indexed = sorted((value, index) for index, value in enumerate(values))
    ranks = [0.0] * len(values)
    position = 0
    while position < len(indexed):
        end = position
        while end + 1 < len(indexed) and indexed[end + 1][0] == indexed[position][0]:
            end += 1
        rank = (position + end + 2) / 2.0
        for _, original_index in indexed[position : end + 1]:
            ranks[original_index] = rank
        position = end + 1
    return ranks


def _least_squares(matrix: list[list[float]], targets: list[float]) -> list[float]:
    transposed = list(zip(*matrix, strict=True))
    xtx = [[sum(a * b for a, b in zip(row_a, row_b, strict=True)) for row_b in transposed] for row_a in transposed]
    xty = [sum(a * y for a, y in zip(row, targets, strict=True)) for row in transposed]
    return _solve_linear_system(xtx, xty)


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [row[:] + [vector[index]] for index, row in enumerate(matrix)]
    for pivot_index in range(size):
        pivot_row = max(range(pivot_index, size), key=lambda row: abs(augmented[row][pivot_index]))
        if abs(augmented[pivot_row][pivot_index]) < 1e-12:
            raise ValueError("Linear model design matrix is singular.")
        augmented[pivot_index], augmented[pivot_row] = augmented[pivot_row], augmented[pivot_index]
        pivot = augmented[pivot_index][pivot_index]
        augmented[pivot_index] = [value / pivot for value in augmented[pivot_index]]
        for row_index in range(size):
            if row_index == pivot_index:
                continue
            factor = augmented[row_index][pivot_index]
            augmented[row_index] = [
                value - factor * augmented[pivot_index][column_index]
                for column_index, value in enumerate(augmented[row_index])
            ]
    return [row[-1] for row in augmented]
