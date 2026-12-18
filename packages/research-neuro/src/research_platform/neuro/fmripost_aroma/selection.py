"""Derivative-first run discovery and flat BIDS filter helpers for fMRIPost-AROMA."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from research_platform.core import bids_batches
from research_platform.core.tool_adapters import project_remote_inputs

from .._runtime_files import runtime_directory
from .._runtime_inputs import input_sha256, verify_input_sha256
from .inventory import DerivativeRun, check_filter_label, inventory

_UNSUPPORTED = {
    "sub", "subject", "participant", "ses", "session", "task", "run", "task_label",
    "acq", "acquisition", "dir", "direction", "ce", "rec", "reconstruction", "echo", "part",
    "chunk", "space", "res", "resolution", "desc",
}
_FILTER_ENTITY_MAP = (
    ("session_id", "session"),
    ("task_id", "task"),
    ("run_id", "run"),
    ("acquisition", "acquisition"),
    ("direction", "direction"),
)


def normalize_entity_label(value: str | None, prefix: str | None = None) -> str | None:
    if value is None:
        return None
    label = str(value).strip()
    if not label:
        return None
    if prefix and label.startswith(f"{prefix}-"):
        return label.split("-", 1)[1]
    return label


def discover_derivative_runs(
    derivative_root: str | Path,
    *,
    subject_id: str,
    session_id: str | None = None,
    task_id: str | None = None,
    run_id: str | None = None,
) -> list[DerivativeRun]:
    if not subject_id:
        raise ValueError("Provide a subject_id to discover derivative runs.")
    selectors = dict(subject_id=subject_id, session_id=session_id, task_id=task_id, run_id=run_id)
    return _discover(derivative_root, selectors)


def _selectors(selection: Mapping[str, object]) -> dict[str, list[str]]:
    if not isinstance(selection, Mapping) or any(k not in bids_batches.COLUMNS for k in selection):
        raise ValueError(f"Use only these fMRIPost-AROMA selectors: {bids_batches.COLUMNS}.")
    normalized = bids_batches.preprocessing_selection({}, selection, {})
    return {k: v if isinstance(v, list) else [v] for k, v in normalized.items()}


def _discover(root: str | Path, selectors: Mapping[str, object]) -> list[DerivativeRun]:
    (runs,) = inventory(Path(root), [_selectors(selectors)])
    return sorted(runs, key=_derivative_run_sort_key)


def discover_batch_rows(
    derivative_root: str | Path,
    *,
    selectors: Mapping[str, object] | None = None,
) -> list[dict[str, str]]:
    rows = {}
    for run in _discover(derivative_root, {} if selectors is None else selectors):
        rows[run.identity[:4]] = {
            name: f"{prefix}-{getattr(run, name)}" for name, prefix in bids_batches.PREFIXES.items()
            if getattr(run, name)
        }
    return bids_batches.select_preprocessing_rows([rows[key] for key in sorted(rows)], {})


def selected_runs(
    root: Path, rows: Sequence[Mapping[str, str]], selection: Mapping[str, object] | None = None,
    *, runtime: bool = False,
) -> list[tuple[dict[str, str], list[DerivativeRun]]]:
    defaults = _selectors({} if selection is None else selection)
    if not rows:
        raise ValueError("Provide a nonempty batch of fMRIPost-AROMA inputs.")
    effective = []
    for row in rows:
        if not isinstance(row, Mapping) or any(not isinstance(k, str) for k in row):
            raise ValueError("Provide batch rows with named BIDS columns.")
        invalid = [
            k for k in row if k.lower().removesuffix("_id") in _UNSUPPORTED and k not in bids_batches.COLUMNS
        ]
        if invalid:
            raise ValueError(f"Unsupported fMRIPost-AROMA selectors {invalid}. Use {bids_batches.COLUMNS}.")
        current = {key: row[key] for key in bids_batches.COLUMNS if row.get(key) not in (None, "")}
        if "subject_id" not in current or not isinstance(current["subject_id"], str):
            raise ValueError("Batch rows must define subject_id.")
        labels = {key: values[0] for key, values in _selectors(current).items()}
        for key, values in defaults.items():
            if labels.setdefault(key, values[0]) not in values:
                raise ValueError(f"Batch row {labels} conflicts with {key} selection {values}.")
        effective.append(labels)
    if runtime:
        effective = list({tuple(sorted(row.items())): row for row in effective}.values())
    # Enforce complete subject coverage and reject overlapping broad and narrow rows.
    bids_batches.select_preprocessing_rows(effective, defaults)
    requests = [{key: [value] for key, value in row.items()} for row in effective]
    groups = inventory(root, requests, require_func=runtime)
    result = []
    for row, runs in zip(effective, groups, strict=True):
        if runtime and not runs:
            raise ValueError(f"No matching derivative-backed BOLD runs for {row} in {root}.")
        result.append((row, sorted(runs, key=_derivative_run_sort_key)))
    return result


def verify_raw_inputs(
    root: Path, derivative_root: Path, steps: Sequence[dict], *, managed: bool = False,
) -> set[Path]:
    protected = set()
    for step, files in zip(steps, _step_files(root, derivative_root, steps), strict=True):
        protected.update(files)
        if managed:
            step["input_sha256"] = input_sha256(files)
    return protected


def _step_files(
    root: Path, derivative_root: Path, steps: Sequence[Mapping[str, Any]], *, replay: bool = False, unit_only: bool = False,
) -> list[set[Path]]:
    """Return both sides of each step's filter, rechecking derivatives when reopening a plan."""
    queries = []
    for step in steps:
        payload = step["bids_filter"]
        query = {field: payload[key] for field, key in _FILTER_ENTITY_MAP if key in payload}
        query["subject_id"] = [normalize_entity_label(step["subject_id"], "sub")]
        queries.append(query)
    if replay:
        current = inventory(derivative_root, queries, require_func=True, unit_only=unit_only)
        for step, runs in zip(steps, current, strict=True):
            if set(runs) != {DerivativeRun(**run) for run in step["matched_runs"]}:
                raise ValueError(f"Derivative BOLD inputs changed for {step['unit_id']} and filter {step['bids_filter']}.")
    groups = inventory(root, queries, derivative_root=derivative_root, unit_only=unit_only)
    derivatives = {}
    for step in steps:
        for run in step["matched_runs"]:
            info = Path(run["source_file"]).stat()
            derivatives[info.st_dev, info.st_ino] = run["source_file"]
    inputs = []
    for step, matched in zip(steps, groups, strict=True):
        expected = {DerivativeRun(**run).identity: run["source_file"] for run in step["matched_runs"]}
        actual = {run.identity: run.source_file for run in matched}
        if expected.keys() != actual.keys():
            missing = [expected[k] for k in expected.keys() - actual.keys()]
            extra = [actual[k] for k in actual.keys() - expected.keys()]
            raise ValueError(
                f"Check raw functional BOLD files under {root} for {step['subject_id']} and "
                f"filter {step['bids_filter']}. Missing raw counterparts for {missing}, extra raw matches {extra}."
            )
        inputs.append({Path(path) for path in (*expected.values(), *actual.values())})
        for path in actual.values():
            info = Path(path).stat()
            alias = derivatives.get((info.st_dev, info.st_ino))
            if alias:
                raise ValueError(f"Use distinct raw and derivative BOLD files: {path}, {alias}")
    return inputs


def verify_runtime_inputs(*, manifest: Mapping, workspace_root: Path, plan: dict, unit: dict | None) -> None:
    steps = (unit or plan)["steps"]
    selected = _step_files(
        runtime_directory(plan["raw_bids_root"]), runtime_directory(plan["derivative_root"]), steps,
        replay=True, unit_only=unit is not None,
    )
    for step, files in zip(steps, selected, strict=True):
        verify_input_sha256(step, input_sha256(files))


def expected_remote_input_files(
    derivative_root: str | Path,
    *,
    remote_derivative_root: str,
    row: Mapping[str, str],
) -> list[str]:
    pairs = expected_remote_input_pairs(
        derivative_root=derivative_root, remote_derivative_root=remote_derivative_root, rows=[row], context={}
    )
    return [remote for _, remote in pairs[0]]


def expected_remote_input_pairs(
    *, derivative_root: str | Path, remote_derivative_root: str,
    rows: list[Mapping[str, str]], context: dict[str, Any],
) -> list[list[tuple[Path, str]]]:
    if not rows:
        return []
    root = Path(derivative_root).resolve()
    inputs = [[Path(run.source_file) for run in runs] for _, runs in selected_runs(root, rows)]
    return project_remote_inputs(
        inputs, derivative_root=root,
        remote_derivative_root=remote_derivative_root, context=context,
    )


def build_flat_bids_filter(
    runs: list[DerivativeRun],
    *,
    session_id: str | None = None,
    task_id: str | None = None,
    run_id: str | None = None,
) -> dict[str, list[str]]:
    """Narrow supplied runs, then union each field. With no runs, use the explicit selectors.

    Independent lists permit Cartesian matches. Runtime planning groups compatible
    runs first and checks each filter against the raw inventory.
    """
    if not runs and task_id is None and session_id is None and run_id is None:
        raise ValueError("Cannot build a BIDS filter without derivative-backed runs or explicit selectors.")

    explicit = _selectors(dict(session_id=session_id, task_id=task_id, run_id=run_id))
    if runs and explicit:
        runs = [run for run in runs if all(getattr(run, key) in labels for key, labels in explicit.items())]
        if not runs:
            raise ValueError(f"No supplied BOLD runs match the requested filter {explicit}.")
    filter_payload = {}
    for name, key in _FILTER_ENTITY_MAP:
        values = {getattr(run, name) for run in runs}
        if name in explicit:
            values = set(explicit[name])
        if None in values and len(values) > 1:
            raise ValueError(f"Group runs separately when only some specify {key}.")
        values.discard(None)
        if values:
            for value in values:
                check_filter_label(value)
            filter_payload[key] = sorted(values)
    if not filter_payload:
        raise ValueError("No flat BIDS entities were available for the filter payload.")
    return filter_payload


def group_runtime_plan_runs(
    runs: Sequence[DerivativeRun],
    *,
    runtime_grouping: str,
) -> list[list[DerivativeRun]]:
    if runtime_grouping == "compatible":
        return group_flat_filter_compatible_runs(runs)
    if runtime_grouping == "row":
        return [[run] for run in sorted(set(runs), key=_derivative_run_sort_key)]
    raise ValueError(f"Unsupported runtime grouping: {runtime_grouping}")


def group_flat_filter_compatible_runs(runs: Sequence[DerivativeRun]) -> list[list[DerivativeRun]]:
    grouped: dict[tuple[str, ...], set[DerivativeRun]] = {}
    for run in runs:
        grouped.setdefault(_flat_filter_group_key(run), set()).add(run)

    compatible_groups: list[list[DerivativeRun]] = []
    for key in sorted(grouped):
        grouped_runs = sorted(grouped[key], key=_derivative_run_sort_key)
        if len(grouped_runs) > 1 and any(run.run_id is None for run in grouped_runs):
            compatible_groups.extend([[run] for run in grouped_runs])
            continue
        compatible_groups.append(grouped_runs)
    return compatible_groups


def _flat_filter_group_key(run: DerivativeRun) -> tuple[str, ...]:
    return run.subject_id, run.session_id or "", run.task_id or "", run.acquisition or "", run.direction or ""


def _derivative_run_sort_key(run: DerivativeRun) -> tuple[str, ...]:
    return (*_flat_filter_group_key(run), run.run_id or "", run.source_file)
