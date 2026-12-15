"""Compare one manual crossnobis estimate with a keyed reference TSV."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
import re
from typing import Any, TextIO

from research_platform.neuro.fsl.feat.settings import finite_decimal


_SUBJECT = {"subject_id", "participant_id", "subject"}
_ROI = {"roi_label", "roi_id", "roi"}
_PHASE = {"phase", "phase_id"}
_VALUE = {"crossnobis", "distance"}
_PAIRS = (("condition_a", "condition_b"), ("condition_id_a", "condition_id_b"))
_COUNTS = {
    "n_valid_runs": ("n_valid_runs", "cv_unit_count"),
    "n_voxels_used": ("n_voxels_used", "feature_count", "retained_feature_count"),
    "n_voxels_raw": ("n_voxels_raw", "original_feature_count"),
    "min_events": ("min_events",),
    "min_valid_voxels": ("min_valid_voxels",),
}
# These evidence fields cannot serve as custom keys or measurements either.
_UNSUPPORTED = {
    "context", "group_key", "group_id", "condition_pair_id", "cv_labels", "excluded_cv_labels",
    "pattern_ids", "excluded_pattern_ids", "observation_count", "observation_counts",
    "valid_runs", "excluded_runs", "invalid_runs", "sigma_pooling_source_runs", "run_pair_details",
    "event_counts", "run_qc", "pe_mapping_summary", "noise_nonpositive_policy", "masking_policy",
    "noise_policy", "mask_policy", "min_retained_features", "warn_dropped_feature_fraction",
    "dropped_feature_count", "dropped_feature_fraction", "dropped_noise_feature_count",
    "dropped_nonfinite_feature_count", "warnings", "errors", "reference_comparison",
}


def _lines(stream: TextIO) -> Iterator[str]:
    # csv.reader(strict=True) still accepts bare quotes inside unquoted fields.
    quoted = False
    for number, line in enumerate(stream, 1):
        if '"' in line:
            for quotes in re.finditer(r'"+', line):
                if not quoted and quotes.start() and line[quotes.start() - 1] != "\t":
                    raise ValueError(f"Unexpected quote on line {number}.")
                if len(quotes[0]) % 2:
                    quoted = not quoted
        yield line


def _matching_row(
    path: Path, result: dict[str, Any], columns: tuple[str, str, str, str], declarations: set[str],
) -> dict[str, str]:
    subject, roi, phase, value = columns
    roles = (_SUBJECT, _ROI, _PHASE, _VALUE)
    reserved = declarations.union(*roles)
    for name, role in zip(columns, roles):
        if (
            not isinstance(name, str) or not name or name != name.strip()
            or name.casefold() in _UNSUPPORTED or (name.casefold() in reserved and name.casefold() not in role)
        ):
            raise ValueError(f"Invalid column selection {name!r}. Check each column's meaning.")
    if len(set(columns)) != len(columns):
        raise ValueError("Choose distinct subject, ROI, phase and value columns.")

    if not path.is_file():
        raise ValueError("Supply a regular TSV file.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(_lines(stream), delimiter="\t", strict=True)
        header = next(reader, [])
        if not header or len(set(header)) != len(header) or any(
            not name or name != name.strip() or not name.isprintable() for name in header
        ):
            raise ValueError("Use a TSV header with unique, nonempty column names.")
        unsupported = set(header).difference(reserved, columns, {"comment", "notes"})
        if unsupported:
            raise ValueError(
                f"Unsupported columns {sorted(unsupported)}. Check the evidence separately and supply "
                "a dedicated TSV with just the comparison keys, value and supported declarations."
            )
        required = {subject, roi, value}
        if result["phase"] is not None or phase != "phase":
            required.add(phase)
        missing = required.difference(header)
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)}. Check the reference column options.")
        si, ri = header.index(subject), header.index(roi)
        pi = header.index(phase) if phase in header else None
        subject_aliases = [header.index(name) for name in _SUBJECT.intersection(header) - {subject}]
        other_aliases = [
            (header.index(name), index)
            for index, names, selected in ((ri, _ROI, roi), (pi, _PHASE, phase))
            for name in names.intersection(header) - {selected}
        ]
        subject_id = result["subject"].removeprefix("sub-")
        match = None
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Expected {len(header)} fields on line {reader.line_num}, found {len(row)}.")
            sid, label = row[si].removeprefix("sub-"), row[ri]
            visit = row[pi] if pi is not None else ""
            if (
                not sid or sid.startswith("sub-") or not label or sid != sid.strip()
                or label != label.strip() or visit != visit.strip()
                or not sid.isprintable() or not label.isprintable() or not visit.isprintable()
            ):
                raise ValueError(f"Invalid subject, ROI or phase on line {reader.line_num}.")
            # A conflicting alias on a different row can conceal a second match.
            for index in subject_aliases:
                if row[index].removeprefix("sub-") != sid:
                    raise ValueError(f"Conflicting {header[index]} on line {reader.line_num}.")
            for alias, index in other_aliases:
                if row[alias] != (row[index] if index is not None else ""):
                    raise ValueError(f"Conflicting {header[alias]} on line {reader.line_num}.")
            if sid != subject_id or label != result["roi_label"]:
                continue
            if visit and result["phase"] is None:
                raise ValueError("Supply --phase for a phase-labelled reference.")
            if visit != (result["phase"] or ""):
                continue
            if match is not None:
                raise ValueError("Ambiguous match. Supply one row for this subject, ROI and phase.")
            match = dict(zip(header, row))
    if match is None:
        raise ValueError("No row matches the requested subject, ROI and phase.")
    return match


def compare_reference(
    path: Path, result: dict[str, Any], *, subject_column: str, roi_column: str, phase_column: str,
    value_column: str, tolerance: float,
) -> dict[str, Any]:
    """Compare parsed binary64 values exactly, rounding only the displayed difference."""
    expected = {
        "metric": "crossnobis", "normalization_method": "diagonal", "status": "ok",
        "engine_name": result["estimator"], "estimator": result["estimator"],
    }
    for left, right in _PAIRS:
        expected[left], expected[right] = result["condition_a"], result["condition_b"]
    declarations = set(expected).union(*_COUNTS.values())
    columns = (subject_column, roi_column, phase_column, value_column)
    computed = result["crossnobis"]
    try:
        row = _matching_row(path, result, columns, declarations)
        for left, right in _PAIRS:
            if (left in row) != (right in row):
                raise ValueError(f"Provide both {left} and {right}, or omit both.")
        for key, value in expected.items():
            if key in row and row[key] != value:
                raise ValueError(f"Expected {key}={value!r}, found {row[key]!r}.")
        for key, aliases in _COUNTS.items():
            values = {row[name] for name in aliases if name in row}
            if not values:
                continue
            value = next(iter(values))
            if len(values) != 1 or not re.fullmatch(r"0|[1-9][0-9]*", value):
                raise ValueError(f"Supply one consistent nonnegative integer for {' / '.join(aliases)}.")
            # With an empty mask the estimator never assesses the number of valid runs.
            if result[key] is not None and str(result[key]) != value:
                raise ValueError(f"Expected {key}={result[key]}, found {value!r}.")
        reference = finite_decimal(f"reference column {value_column!r}", row[value_column])
    except (csv.Error, ValueError) as exc:
        raise ValueError(f"Invalid reference TSV {path}: {exc}") from exc

    difference = None
    passed = False
    status = "not_computed"
    if computed is not None:
        try:
            exact = abs(Fraction(computed) - Fraction(reference))
            difference = float(exact)
        except OverflowError as exc:
            raise ValueError("Reference difference exceeds the finite binary64 range.") from exc
        passed = exact <= Fraction(tolerance)
        status = "ok" if passed else "failed"
    return {
        "status": status,
        "reference_column": value_column,
        "computed_crossnobis": computed,
        "reference_crossnobis": reference,
        "absolute_difference": difference,
        "tolerance": tolerance,
        "passed": passed,
    }
