"""Generic non-FSL ROI extraction metrics for NIfTI value maps."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any
import csv
import math

import numpy as np

from research_platform.neuro.nifti import _image_values, _validate_image_grid
from research_platform.neuro.roi_masks import validate_binary_mask


DEFAULT_EXTRACTION_METRICS = (
    "mean",
    "median",
    "sum",
    "std",
    "min",
    "max",
    "voxel_count",
    "valid_voxel_count",
)


@dataclass(frozen=True)
class ExtractionResult:
    """Metrics and provenance for one ROI/value-map extraction."""

    metrics: Mapping[str, float | int]
    provenance: Mapping[str, Any]


_COUNT_METRICS = ("voxel_count", "valid_voxel_count")
_LABELS = {"roi_label", "backend", "metrics", "value_desc"}
_RESERVED = {
    *DEFAULT_EXTRACTION_METRICS, "usable", "qc_flags", "warnings", "included_in_values", "exclude_reason",
    "roi_voxel_count", "effective_height", "peak_x_mm", "peak_y_mm", "peak_z_mm", "z_at_peak",
    "thresholded_peak", "below_threshold_fallback",
}


def _metric_names(metrics: Sequence[str]) -> tuple[str, ...]:
    if isinstance(metrics, (str, bytes, Mapping, set, frozenset)) or not isinstance(metrics, Iterable):
        raise ValueError("Extraction metrics must be an ordered sequence.")
    names = tuple(metrics)
    if not names or any(
        not isinstance(name, str) or str(name) != name or name not in DEFAULT_EXTRACTION_METRICS for name in names
    ):
        raise ValueError(f"Choose extraction metrics from {', '.join(DEFAULT_EXTRACTION_METRICS)}.")
    if len(names) != len(set(names)):
        raise ValueError("Extraction metrics must be distinct.")
    return names


def _report(value: float | Fraction, metric: str, *, nonzero: bool = False) -> float:
    message = f"ROI {metric} cannot be represented in binary64. Rescale the value map."
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(result) or (result == 0 and (nonzero or value != 0)):
        raise ValueError(message)
    return result


def _population_std(values: np.ndarray, mean: float) -> float:
    lo, hi = float(values.min()), float(values.max())
    if lo == hi:
        return 0.0
    # Recenter residuals after removing the large common offset. A power
    # of two keeps the squared deviations in range without extra rounding.
    largest = max(abs(lo), abs(hi))
    exponent = math.frexp(largest)[1]
    with np.errstate(under="ignore"):
        residuals = np.ldexp(values, -exponent)
        residuals -= math.ldexp(mean, -exponent)
        scaled = float(np.std(residuals))
    # Population SD cannot exceed the largest magnitude, even at MAX_FLOAT.
    bounded = min(scaled, math.ldexp(largest, -exponent))
    return _report(math.ldexp(bounded, exponent), "std", nonzero=True)


def _summarize(valid: np.ndarray, requested: tuple[str, ...]) -> dict[str, float]:
    if not valid.size:
        return {name: math.nan for name in requested if name not in _COUNT_METRICS}

    result: dict[str, float] = {}
    if {"mean", "sum", "std"}.intersection(requested):
        try:
            total = math.fsum(memoryview(valid))
        except OverflowError:
            # An intermediate sum may overflow even when the requested mean fits.
            total = sum(map(Fraction, memoryview(valid)))
        if "sum" in requested:
            result["sum"] = _report(total, "sum")
        if "mean" in requested or "std" in requested:
            mean = total / valid.size
            if "mean" in requested:
                result["mean"] = _report(mean, "mean", nonzero=total != 0)
            if "std" in requested:
                result["std"] = _population_std(valid, float(mean))
    if "min" in requested:
        result["min"] = float(valid.min())
    if "max" in requested:
        result["max"] = float(valid.max())
    if "median" in requested:
        # Boolean selection made a private vector. Partition it last.
        left, right = (valid.size - 1) // 2, valid.size // 2
        valid.partition((left, right))
        middle = Fraction(float(valid[left])) + Fraction(float(valid[right]))
        result["median"] = _report(middle / 2, "median")
    return result


def _selected_values(value_image: Any, roi_mask_image: Any) -> np.ndarray:
    _validate_image_grid(value_image, roi_mask_image)
    mask = validate_binary_mask(
        _image_values(roi_mask_image, label="roi_mask_image"), allow_empty=True, label="roi_mask_image",
    )
    return _image_values(value_image, label="value_image", mask=mask)


def extract_roi_metrics(
    value_image: Any,
    roi_mask_image: Any,
    *,
    metrics: Sequence[str] = DEFAULT_EXTRACTION_METRICS,
) -> dict[str, float | int]:
    """Summarize finite selected values. Unsupported statistics on empty support return NaN."""
    requested = _metric_names(metrics)
    selected = _selected_values(value_image, roi_mask_image)
    finite = np.isfinite(selected)
    valid = selected if finite.all() else selected[finite]
    results = {
        "voxel_count": int(selected.size),
        "valid_voxel_count": int(valid.size),
        **_summarize(valid, requested),
    }
    return {name: results[name] for name in requested}


def _check_provenance(provenance: Mapping[str, Any]) -> None:
    if not isinstance(provenance, Mapping):
        raise ValueError("Extraction provenance must be a mapping.")
    for key in provenance:
        _check_label(key, "Provenance key")
        name = key.lower().replace("-", "_").replace(" ", "_")
        if (
            name in _LABELS or name in _RESERVED or "psc" in name.split("_")
            or "percent_signal_change" in name or name.endswith("_cope")
        ):
            raise ValueError(f"Reserved extraction provenance field: {key}.")


def _check_label(value: object, field: str) -> None:
    if not isinstance(value, str) or not value or value.strip() != value or str(value) != value:
        raise ValueError(f"{field} must be nonblank text without surrounding spaces.")


def build_extraction_result(
    value_image: Any,
    roi_mask_image: Any,
    *,
    roi_label: str,
    value_desc: str | None = None,
    metrics: Sequence[str] = DEFAULT_EXTRACTION_METRICS,
    provenance: Mapping[str, Any] | None = None,
) -> ExtractionResult:
    """Return metrics with a small JSON-friendly extraction provenance block."""

    _check_label(roi_label, "roi_label")
    if value_desc is not None:
        _check_label(value_desc, "value_desc")
    if provenance is not None:
        _check_provenance(provenance)
    metric_values = extract_roi_metrics(value_image, roi_mask_image, metrics=metrics)
    payload: dict[str, Any] = {
        "roi_label": roi_label,
        "backend": "generic_nifti",
        "metrics": list(metric_values),
    }
    if value_desc is not None:
        payload["value_desc"] = value_desc
    if provenance is not None:
        payload.update(provenance)
    return ExtractionResult(metrics=metric_values, provenance=payload)


def write_extraction_table(rows: Iterable[Mapping[str, Any]], output_path: str | Path) -> Path:
    """Write ROI extraction rows to TSV or CSV based on the output extension."""

    row_list = [dict(row) for row in rows]
    if not row_list:
        raise ValueError("At least one extraction row is required.")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    delimiter = "\t" if output.suffix.lower() == ".tsv" else ","
    fieldnames = _ordered_fieldnames(row_list)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(row_list)
    return output


def extraction_result_to_row(result: ExtractionResult) -> dict[str, Any]:
    """Flatten an extraction result into one table row."""

    row = dict(result.provenance)
    _check_provenance({key: value for key, value in row.items() if key not in _LABELS})
    if row.get("backend") != "generic_nifti":
        raise ValueError("Generic extraction requires backend=generic_nifti.")
    _check_label(row.get("roi_label"), "roi_label")
    if "value_desc" in row:
        _check_label(row["value_desc"], "value_desc")
    if _metric_names(row.get("metrics")) != tuple(result.metrics):
        raise ValueError("Declared metrics must match the extraction result.")
    row.update(result.metrics)
    return row


def _ordered_fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    return fieldnames
