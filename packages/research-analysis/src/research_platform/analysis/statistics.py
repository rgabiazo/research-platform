"""Reusable, equally row-weighted statistics for named tabular measurements."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from fractions import Fraction
from itertools import zip_longest
import math
from statistics import mean, stdev
from typing import Any

from . import _least_squares
from ._identity import _CANONICAL
from ._numeric import average_ranks as _average_ranks, integer_weights as _integer_weights, pearson as _pearson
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
    total = 0

    def counted():
        nonlocal total
        for row in records:
            total += 1
            yield row

    report = _row_statistics(config, names, counted())
    report.update(
        n_total=total,
        n_used=report["n"] if "n" in report else {k: v["n"] for k, v in report["summaries"].items()},
        participant_count=None,
        repeated_observation_count=None,
        weighting="observation",
        independence_assessed=False,
        warnings=["Counts refer to observations. No unit identifier was declared, so repeats and independence are unknown."],
    )
    return report


def _row_statistics(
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
            xs = _average_ranks(xs)[0]
            ys = _average_ranks(ys)[0]
        r = _pearson(xs, ys)
        if not -1 <= r <= 1:
            raise ValueError("Correlation outside [-1, 1]. Check the input scale.")
        return {**config, "n": len(xs), "r": r}
    if kind == "linear_model":
        matrix, targets = [], []
        for outcome, *predictors in complete_rows(records, names):
            targets.append(outcome)
            matrix.append(predictors)
        if len(matrix) < len(names):
            raise ValueError("Linear model requires at least as many complete rows as coefficients.")
        fit = _least_squares.coefficients(matrix, targets)
        coefficients = map(_least_squares.reported_value, fit)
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
    n = sum(map(len, groups.values()))
    df_between = len(groups) - 1
    df_within = n - len(groups)
    if not df_within:
        raise ValueError("ANOVA requires positive residual degrees of freedom. Supply more rows than groups.")

    # Keep sums of squares exact so a rounded group mean cannot change the F ratio.
    total = between = within = Fraction()
    for values in groups.values():
        weights, scale = _integer_weights(values)
        group_total = Fraction(sum(weights), scale)
        correction = group_total**2 / len(values)
        total += group_total
        between += correction
        within += Fraction(sum(w * w for w in weights), scale**2) - correction
    if not within:
        raise ValueError("ANOVA requires positive pooled within-group variation.")
    between -= total**2 / n
    try:
        f = float((between * df_within) / (within * df_between))
    except OverflowError as exc:
        raise ValueError("ANOVA F exceeds the finite range of binary64.") from exc
    if not f and between:
        raise ValueError("Positive ANOVA F would round to zero in binary64.")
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
