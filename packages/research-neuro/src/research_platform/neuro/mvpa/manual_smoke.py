"""Read-only manual diagonal crossnobis smoke/equivalence helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
import csv
import json
import math
import os
import re
import stat
from string import Formatter
import tempfile
import unicodedata

import numpy as np

from research_platform.analysis.mvpa.manual_crossnobis import (
    ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
    ManualCrossnobisRun,
    compute_manual_diagonal_crossnobis_v1,
)
from research_platform.neuro.fsl.feat.models import count_feat_events
from research_platform.neuro.fsl.feat_design import (
    _SAFE_CONDITION_ID,
    _alias_names,
    map_conditions_to_pe_numbers,
    parse_fsl_design_file,
)
from research_platform.neuro.nifti import _read_image_values
from research_platform.neuro.roi_masks import validate_binary_mask

_ESTIMATE_FILE = re.compile(r"(?:pe[0-9]+|sigmasquareds)\.nii(?:\.gz)?", re.IGNORECASE)


def compute_manual_crossnobis_smoke(
    *,
    subject: str,
    roi_mask_path: str | Path,
    feat_runs: Mapping[str, str | Path],
    condition_a: str,
    condition_b: str,
    condition_a_aliases: Sequence[str] = (),
    condition_b_aliases: Sequence[str] = (),
    phase: str | None = None,
    roi_label: str | None = None,
    design_files: Mapping[str, str | Path] | None = None,
    event_files: Mapping[tuple[str, str], str | Path] | None = None,
    event_pattern: str | None = None,
    min_events: int = 1,
    min_valid_voxels: int = 1,
    excluded_runs: Sequence[str] = (),
    reference_tsv: str | Path | None = None,
    reference_column: str = "crossnobis",
    reference_subject_column: str = "subject_id",
    reference_roi_column: str = "roi_label",
    reference_phase_column: str = "phase",
    tolerance: float = 1e-8,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute one subject/ROI/condition-pair read-only smoke estimate."""

    for name, value in (("subject", subject), ("phase", phase), ("roi_label", roi_label)):
        if value is None and name != "subject":
            continue
        if not isinstance(value, str) or not value or value != value.strip():
            raise ValueError(f"Supply a nonempty {name} without surrounding whitespace.")
    if not subject.removeprefix("sub-").strip():
        raise ValueError("Supply a subject ID after sub-.")
    if type(tolerance) not in (int, float) or not 0 <= tolerance < math.inf:
        raise ValueError("Tolerance must be finite and nonnegative.")
    if type(min_events) is not int or min_events < 0:
        raise ValueError("min_events must be a nonnegative integer.")
    if type(min_valid_voxels) is not int or min_valid_voxels < 1:
        raise ValueError("min_valid_voxels must be a positive integer.")
    conditions = (_identifier(condition_a, "condition"), _identifier(condition_b, "condition"))
    condition_a_aliases = _alias_names(condition_a_aliases)
    condition_b_aliases = _alias_names(condition_b_aliases)
    names_a = {name.casefold() for name in (condition_a, *condition_a_aliases)}
    if any(name.casefold() in names_a for name in (condition_b, *condition_b_aliases)):
        raise ValueError("Supply distinct condition IDs and aliases across the two conditions.")

    runs = _run_paths(feat_runs, "FEAT directory")
    if not runs or len({run.casefold() for run in runs}) != len(runs):
        raise ValueError("Supply at least one FEAT run and avoid case-only differences between IDs.")
    designs = _run_paths({} if design_files is None else design_files, "design file", runs)
    if isinstance(excluded_runs, str) or not isinstance(excluded_runs, Sequence):
        raise ValueError("Supply a sequence of excluded run IDs.")
    excluded = set()
    for key in excluded_runs:
        run = _normalize_run_id(key)
        if run not in runs or run in excluded:
            raise ValueError(f"Unknown or repeated excluded run {key!r}.")
        excluded.add(run)
    assignments = _event_assignments(runs, conditions, event_files)
    candidates = _event_candidates(runs, conditions, event_pattern, subject, phase)
    events = candidates | assignments
    mask_path = _path(roi_mask_path)
    if output_path is not None:
        inputs = [mask_path, *designs.values(), *assignments.values(), *candidates.values()]
        if reference_tsv is not None:
            inputs.append(_path(reference_tsv))
        output_path = _check_output(_path(output_path), inputs, runs)

    seen = {}
    for run, folder in runs.items():
        if folder.exists():
            _register_input(folder, seen, f"run {run} directory", directory=True)
    _register_input(mask_path, seen, "ROI mask")
    mask_image, mask_values = _read_image_values(mask_path)
    mask = validate_binary_mask(mask_values, allow_empty=True, label=f"ROI mask {mask_path}")
    n_voxels_raw = int(np.count_nonzero(mask))
    if n_voxels_raw < 1:
        payload = {
            "estimator": ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
            "status": "empty_roi_mask",
            "subject": subject,
            "phase": phase,
            "roi_label": roi_label or mask_path.stem,
            "crossnobis": None,
            "n_voxels_raw": 0,
            "n_voxels_used": 0,
            "errors": [f"ROI mask has zero nonzero voxels: {mask_path}"],
        }
        _write_optional_output(payload, output_path)
        return payload

    event_counts: dict[str, dict[str, int | None]] = {}
    pe_mapping_summary: list[dict[str, Any]] = []
    manual_runs: list[ManualCrossnobisRun] = []

    for run_id, feat_dir in runs.items():
        if run_id in excluded:
            manual_runs.append(
                ManualCrossnobisRun(
                    run_id=run_id,
                    condition_a=[0.0] * n_voxels_raw,
                    condition_b=[0.0] * n_voxels_raw,
                    sigma_squared=[1.0] * n_voxels_raw,
                    excluded=True,
                    exclusion_reason="configured_run_exclusion",
                )
            )
            pe_mapping_summary.append({"run_id": run_id, "status": "excluded"})
            continue

        count_a = _event_count_for(events.get((run_id, condition_a)))
        count_b = _event_count_for(events.get((run_id, condition_b)))
        event_counts[run_id] = {condition_a: count_a, condition_b: count_b}
        if count_a is None or count_b is None or count_a < min_events or count_b < min_events:
            manual_runs.append(
                ManualCrossnobisRun(
                    run_id=run_id,
                    condition_a=[0.0] * n_voxels_raw,
                    condition_b=[0.0] * n_voxels_raw,
                    sigma_squared=[1.0] * n_voxels_raw,
                    event_count_a=count_a,
                    event_count_b=count_b,
                )
            )
            pe_mapping_summary.append({"run_id": run_id, "status": "invalid_events"})
            continue

        design_path = designs.get(run_id, feat_dir / "design.fsf")
        if not design_path.is_file():
            raise ValueError(f"Missing design file for run {run_id}: {design_path}")
        mapping = _condition_mapping(
            design_path,
            condition_a=condition_a,
            condition_b=condition_b,
            condition_a_aliases=condition_a_aliases,
            condition_b_aliases=condition_b_aliases,
        )
        pe_mapping_summary.append({"run_id": run_id, "design_fsf": design_path.as_posix(), **mapping["summary"]})
        images = []
        for name in (f"pe{mapping['pe_a']}", f"pe{mapping['pe_b']}", "sigmasquareds"):
            path = feat_dir / "stats" / f"{name}.nii.gz"
            _register_input(path, seen, f"run {run_id} {name}")
            _, values = _read_image_values(path, reference=mask_image, mask=mask)
            images.append(values.tolist())
        pe_a, pe_b, sigma = images
        manual_runs.append(
            ManualCrossnobisRun(
                run_id=run_id,
                condition_a=pe_a,
                condition_b=pe_b,
                sigma_squared=sigma,
                event_count_a=count_a,
                event_count_b=count_b,
            )
        )

    result = compute_manual_diagonal_crossnobis_v1(
        manual_runs,
        min_events=min_events,
        min_valid_voxels=min_valid_voxels,
    )
    payload: dict[str, Any] = {
        "estimator": ENGINE_MANUAL_DIAGONAL_CROSSNOBIS_V1,
        "status": result.status,
        "subject": subject,
        "phase": phase,
        "roi_label": roi_label or mask_path.stem,
        "condition_a": condition_a,
        "condition_b": condition_b,
        "min_events": min_events,
        "min_valid_voxels": result.min_valid_voxels,
        "crossnobis": result.crossnobis,
        "n_valid_runs": result.n_valid_runs,
        "valid_runs": list(result.valid_runs),
        "excluded_runs": list(result.excluded_runs),
        "invalid_runs": list(result.invalid_runs),
        "n_voxels_raw": result.n_voxels_raw,
        "n_voxels_used": result.n_voxels_used,
        "event_counts": event_counts,
        "pe_mapping_summary": pe_mapping_summary,
        "sigma_pooling_source_runs": list(result.sigma_pooling_source_runs),
        "run_pair_details": [row.to_dict() for row in result.run_pair_details],
        "run_qc": [row.to_dict() for row in result.run_qc],
        "warnings": list(result.warnings),
        "errors": list(result.errors),
    }
    if reference_tsv is not None:
        payload["reference_comparison"] = _reference_comparison(
            reference_tsv,
            computed=result.crossnobis,
            subject=subject,
            roi_label=str(payload["roi_label"]),
            phase=phase,
            reference_column=reference_column,
            reference_subject_column=reference_subject_column,
            reference_roi_column=reference_roi_column,
            reference_phase_column=reference_phase_column,
            tolerance=tolerance,
        )
    _write_optional_output(payload, output_path)
    return payload


def _condition_mapping(
    design_path: Path,
    *,
    condition_a: str,
    condition_b: str,
    condition_a_aliases: Sequence[str],
    condition_b_aliases: Sequence[str],
) -> dict[str, Any]:
    design = parse_fsl_design_file(design_path)
    mapping = map_conditions_to_pe_numbers(
        [
            {"id": condition_a, "aliases": (condition_a, *condition_a_aliases)},
            {"id": condition_b, "aliases": (condition_b, *condition_b_aliases)},
        ],
        design,
        case_sensitive=False,
    )
    if mapping.status == "error":
        raise ValueError(f"Could not map conditions to FEAT PEs for {design_path}: {'; '.join(mapping.errors)}")
    by_condition = {row.condition_id: row for row in mapping.mappings}
    row_a = by_condition[condition_a]
    row_b = by_condition[condition_b]
    if row_a.pe_number is None or row_b.pe_number is None:
        raise ValueError(f"Missing PE number in FEAT mapping for {design_path}.")
    return {
        "pe_a": row_a.pe_number,
        "pe_b": row_b.pe_number,
        "summary": {
            "status": mapping.status,
            "condition_a": {
                "condition_id": condition_a,
                "matched_ev_title": row_a.matched_ev_title,
                "ev_index": row_a.ev_index,
                "pe_number": row_a.pe_number,
            },
            "condition_b": {
                "condition_id": condition_b,
                "matched_ev_title": row_b.matched_ev_title,
                "ev_index": row_b.ev_index,
                "pe_number": row_b.pe_number,
            },
            "design_warnings": list(design.warnings),
        },
    }


def _identifier(value: str, kind: str) -> str:
    if not isinstance(value, str) or not _SAFE_CONDITION_ID.fullmatch(value):
        raise ValueError(
            f"Invalid {kind} ID {value!r}. Start with an ASCII letter or digit and use letters, digits, _, . or -."
        )
    return value


def _normalize_run_id(value: str) -> str:
    run = _identifier(value, "run").removeprefix("run-")
    if run.casefold().startswith("run-"):
        raise ValueError(f"Invalid run ID {value!r}. Use a bare ID or a single lowercase run- prefix.")
    return _identifier(run, "run")


def _path(value: str | Path) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Supply a nonempty file or directory path.")
    return Path(value)


def _run_paths(
    assignments: Mapping[str, str | Path], label: str, runs: Mapping[str, Path] | None = None,
) -> dict[str, Path]:
    if not isinstance(assignments, Mapping):
        raise ValueError(f"Supply a mapping from run IDs to {label} paths.")
    paths = {}
    for key, value in assignments.items():
        run = _normalize_run_id(key)
        if run in paths or (runs is not None and run not in runs):
            raise ValueError(f"Unknown or repeated run {key!r} for {label}.")
        paths[run] = _path(value)
    return paths


def _event_assignments(
    runs: Mapping[str, Path], conditions: tuple[str, str],
    files: Mapping[tuple[str, str], str | Path] | None,
) -> dict[tuple[str, str], Path]:
    if files is None:
        return {}
    if not isinstance(files, Mapping):
        raise ValueError("Supply a mapping from (run, condition) to event paths.")
    paths = {}
    for key, value in files.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(f"Invalid event file key {key!r}. Use (run, condition).")
        run, condition = _normalize_run_id(key[0]), key[1]
        if run not in runs or condition not in conditions or (run, condition) in paths:
            raise ValueError(f"Unknown or repeated event file assignment for {key!r}.")
        paths[run, condition] = _path(value)
    return paths


def _event_candidates(
    runs: Mapping[str, Path], conditions: tuple[str, str], pattern: str | None,
    subject: str, phase: str | None,
) -> dict[tuple[str, str], Path]:
    if pattern is None:
        return {}
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("Supply a nonempty event pattern.")
    allowed = {"subject", "subject_id", "run", "run_id", "condition", "condition_id", "phase", "feat_dir"}
    for _, field, spec, conversion in Formatter().parse(pattern):
        if field is not None and (field not in allowed or spec or conversion):
            raise ValueError(f"Invalid event pattern field {field!r}. Use only {', '.join(sorted(allowed))}.")
        if field == "phase" and phase is None:
            raise ValueError("Supply a phase to use {phase} in the event pattern.")
    paths = {}
    for run, directory in runs.items():
        for condition in conditions:
            rendered = pattern.format(
                subject=subject, subject_id=subject.removeprefix("sub-"), run=run, run_id=run,
                condition=condition, condition_id=condition, phase=phase, feat_dir=str(directory.absolute()),
            )
            paths[run, condition] = directory / rendered
    return paths


def _event_count_for(path: Path | None) -> int | None:
    if path is None or not path.exists():
        return None
    if not path.is_file():
        raise ValueError(f"Expected a regular event file: {path}")
    return count_feat_events(path)


def _register_input(
    path: Path, seen: dict[tuple[int, int], str], role: str, *, directory: bool = False,
) -> None:
    info = path.stat()
    valid_kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not valid_kind(info.st_mode):
        raise ValueError(f"Expected a {'directory' if directory else 'regular file'} for {role}: {path}")
    key = (info.st_dev, info.st_ino)
    if key in seen:
        raise ValueError(f"Provide distinct inputs. {role} at {path} reuses {seen[key]}.")
    seen[key] = f"{role} at {path}"


def _reference_comparison(
    path: str | Path,
    *,
    computed: float | None,
    subject: str,
    roi_label: str,
    phase: str | None,
    reference_column: str,
    reference_subject_column: str,
    reference_roi_column: str,
    reference_phase_column: str,
    tolerance: float,
) -> dict[str, Any]:
    row = _matching_reference_row(
        path,
        subject=subject,
        roi_label=roi_label,
        phase=phase,
        subject_column=reference_subject_column,
        roi_column=reference_roi_column,
        phase_column=reference_phase_column,
    )
    if row is None:
        return {
            "status": "reference_row_not_found",
            "computed_crossnobis": computed,
            "reference_crossnobis": None,
            "absolute_difference": None,
            "tolerance": tolerance,
            "passed": False,
        }
    reference_value = _reference_value(row, reference_column)
    difference = None if computed is None or reference_value is None else abs(computed - reference_value)
    return {
        "status": "ok" if difference is not None and difference <= tolerance else "failed",
        "computed_crossnobis": computed,
        "reference_crossnobis": reference_value,
        "absolute_difference": difference,
        "tolerance": tolerance,
        "passed": difference is not None and difference <= tolerance,
    }


def _matching_reference_row(
    path: str | Path,
    *,
    subject: str,
    roi_label: str,
    phase: str | None,
    subject_column: str,
    roi_column: str,
    phase_column: str,
) -> dict[str, str] | None:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    for row in rows:
        if subject_column in row and row[subject_column] not in {subject, subject.removeprefix("sub-")}:
            continue
        if roi_column in row and row[roi_column] != roi_label:
            continue
        if phase is not None and phase_column in row and row[phase_column] != phase:
            continue
        return row
    return rows[0] if rows else None


def _reference_value(row: Mapping[str, str], reference_column: str) -> float | None:
    raw = row.get(reference_column)
    if raw is None and reference_column == "crossnobis":
        raw = row.get("distance")
    try:
        value = float(raw) if raw is not None else math.nan
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _require_fresh_output(target: Path) -> None:
    if target.exists() or target.is_symlink() or ".." in target.parts or target.resolve() != target:
        raise ValueError(f"Choose a new output file with no symlink or '..' components: {target}")


def _check_output(path: Path, inputs: list[Path], runs: Mapping[str, Path]) -> Path:
    target = path.absolute()
    _require_fresh_output(target)
    for folder in runs.values():
        if not folder.exists():
            inputs.append(folder)
        stats = folder / "stats"
        inputs.extend((folder / "design.fsf", stats))
        # Links can reserve paths outside stats even on excluded or ineligible runs.
        if stats.is_dir():
            with os.scandir(stats) as entries:
                for entry in entries:
                    if entry.is_symlink() and _ESTIMATE_FILE.fullmatch(entry.name):
                        inputs.append(Path(entry.path))

    def key(value: Path) -> Path:
        # Reserve missing paths even on case- or normalization-insensitive volumes.
        return Path(unicodedata.normalize("NFC", str(value).casefold()))

    output_key = key(target)
    for source in inputs:
        # Protect absent inputs too. Creating output parents can occupy an input path.
        reserved = key(source.resolve())
        if output_key.is_relative_to(reserved) or reserved.is_relative_to(output_key):
            raise ValueError(f"Choose an output path separate from input {source}: {target}")
    return target


def _write_optional_output(payload: Mapping[str, Any], output_path: Path | None) -> None:
    if output_path is None:
        return
    _require_fresh_output(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete file without replacing a target created during computation.
    with tempfile.NamedTemporaryFile(dir=output_path.parent, mode="w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.link(stream.name, output_path)


__all__ = ["compute_manual_crossnobis_smoke"]
