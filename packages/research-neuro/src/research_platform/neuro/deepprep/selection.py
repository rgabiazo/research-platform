"""Participant-wide raw BIDS selection for DeepPrep 25.1.0."""

from __future__ import annotations

from collections import defaultdict
import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping

from research_platform.core.tool_adapters import project_remote_inputs

from .._bold import RUN_FIELDS, parse_bold_entities, validate_run_identity
from .scope import Scope, check_task, resolve_scope, runtime_units

_B0_SUFFIXES = {"epi", "fieldmap", "phase1", "phase2", "phasediff", "magnitude", "magnitude1", "magnitude2"}
_ENTITY_ORDER = {
    "bold": ("sub", "ses", "task", "acq", "ce", "rec", "dir", "run", "echo"),
    "T1w": ("sub", "ses", "acq", "ce", "rec", "run", "echo"),
    "epi": ("sub", "ses", "acq", "ce", "rec", "dir", "run", "part", "chunk"),
}
_OTHER_B0_ORDER = ("sub", "ses", "acq", "run", "chunk")
_INDICES = {"run", "echo", "chunk"}


def normalize_entity_label(value: str | None, prefix: str | None = None) -> str | None:
    if value is None:
        return None
    label = str(value).strip()
    if not label:
        return None
    if prefix and label.startswith(f"{prefix}-"):
        return label.split("-", 1)[1]
    return label


def _regular_file(path: Path, *, optional: bool = False) -> bool:
    try:
        info = path.lstat()
    except OSError as exc:
        if optional and isinstance(exc, FileNotFoundError):
            return False
        raise ValueError(f"Cannot inspect DeepPrep file {path}: {exc}") from exc
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Use a regular DeepPrep file without symlinks or hard links: {path}")
    return True


def _nonbold_entities(path: Path, root: Path) -> dict[str, str]:
    entities = {}
    for token in path.name.split("_")[:-1]:
        key, _, label = token.partition("-")
        field = RUN_FIELDS.get(key, key)
        pattern = r"[0-9]+" if key in _INDICES else r"[A-Za-z0-9+]+"
        if field in entities or not re.fullmatch(pattern, label):
            raise ValueError(f"Invalid or repeated BIDS entity {token!r}: {path}")
        entities[field] = token
    validate_run_identity(path, entities, root=root)
    return entities


def _index_label(key: str, label: str) -> str:
    if key in _INDICES and label.isdecimal():
        return label.lstrip("0") or "0"
    return label


def _check_image(path: Path, root: Path, *, suffix: str, seen: dict) -> str:
    if suffix not in _B0_SUFFIXES and not path.name.endswith(".nii.gz"):
        raise ValueError(f"DeepPrep cannot select {path}. Compress the selected images to .nii.gz and rediscover.")
    _regular_file(path)
    entities = parse_bold_entities(path, root=root) if suffix == "bold" else _nonbold_entities(path, root)
    order = _ENTITY_ORDER.get(suffix, _OTHER_B0_ORDER)
    fields = [RUN_FIELDS.get(key, key) for key in order]
    if "subject_id" not in entities or list(entities) != [key for key in fields if key in entities]:
        raise ValueError(f"Use raw BIDS entities in {', '.join(order)} order: {path}")
    if suffix == "epi" and "dir" not in entities:
        raise ValueError(f"BIDS EPI field maps require a dir label: {path}")
    if "part" in entities and entities["part"] not in {"part-mag", "part-phase", "part-real", "part-imag"}:
        raise ValueError(f"Use a BIDS part label of mag, phase, real or imag: {path}")
    datatype = {"bold": "func", "T1w": "anat"}.get(suffix, "fmap")
    expected = (entities.get("subject_id"), entities.get("session_id"), datatype)
    if path.parent.relative_to(root).parts != tuple(part for part in expected if part):
        raise ValueError(f"Use raw BIDS sub-<label>/[ses-<label>/]{datatype}/ matching the filename: {path}")
    tokens = (token.split("-", 1) for token in entities.values())
    identity = (suffix, tuple((key, _index_label(key, label.casefold())) for key, label in tokens))
    if identity in seen:
        raise ValueError(f"Ambiguous DeepPrep images, including case or index aliases: {seen[identity]} and {path}")
    seen[identity] = path
    return entities.get("task_id", "").removeprefix("task-")


def _fieldmaps(folder: Path, root: Path, seen: dict) -> list[Path]:
    if not stat.S_ISDIR(folder.lstat().st_mode):
        raise ValueError(f"Use a real field map directory without symlinks: {folder}")
    files = []
    for path in folder.iterdir():
        if path.name.startswith(".") or not path.name.endswith((".nii", ".nii.gz")):
            continue
        suffix = path.name.removesuffix(".gz").removesuffix(".nii").split("_")[-1]
        if suffix in _B0_SUFFIXES:
            _check_image(path, root, suffix=suffix, seen=seen)
            files.append(path)
    return files


def _scan_subject(directory: Path, tasks: set[str], scope: Scope, *, projection: bool):
    bold = defaultdict(list)
    structural, fmap_dirs = [], []
    ignored = {"derivatives", "sourcedata", "dwi", "pet", "perf", "eeg", "ieeg", "meg", "beh", "fmap"}
    if scope.anat_only:
        ignored.add("func")
    if scope.bold_only:
        ignored.add("anat")
    folded = {task.casefold() for task in tasks}
    seen = {}

    def scan_error(exc):
        raise ValueError(f"Cannot complete DeepPrep inventory for {directory}: {exc}") from exc

    for parent, dirs, names in os.walk(directory, onerror=scan_error):
        folder = Path(parent)
        if projection and not scope.anat_only and ("fmap" in dirs or "fmap" in names):
            if folder == directory or (folder.parent == directory and folder.name.startswith("ses-")):
                fmap_dirs.append(folder / "fmap")
        dirs[:] = [name for name in dirs if name not in ignored and not name.endswith(".json")]
        for name in dirs:
            child = folder / name
            if child.is_symlink():
                raise ValueError(f"Use a real DeepPrep input directory without symlinks: {child}")
        for name in names:
            if not scope.bold_only and name.endswith(("_T1w.nii", "_T1w.nii.gz")):
                structural.append(folder / name)
            if scope.anat_only or not name.endswith(("_bold.nii", "_bold.nii.gz")):
                continue
            if folded and not any(t[5:].casefold() in folded for t in name.split("_") if t.startswith("task-")):
                continue
            path = folder / name
            task = _check_image(path, directory.parent, suffix="bold", seen=seen)
            check_task(task)
            if tasks and task not in tasks:
                raise ValueError(f"DeepPrep task spelling conflicts with selected tasks {sorted(tasks)}: {path}")
            bold[task].append(path)
    if scope.anat_only or bold:
        for path in structural:
            _check_image(path, directory.parent, suffix="T1w", seen=seen)
    if scope.anat_only and structural:
        bold[""] = []
    if bold and not structural and not scope.bold_only:
        raise ValueError(f"DeepPrep needs a compressed T1w (.nii.gz) for {directory}. Check anatomy and rediscover.")
    if not bold:
        return {}
    fmaps = sorted(path for folder in fmap_dirs for path in _fieldmaps(folder, directory.parent, seen))
    return {
        task: {"bold": sorted(paths), "t1w": sorted(structural), "fmap": fmaps}
        for task, paths in bold.items()
    }


def inventory(root: Path, scope: Scope, *, units: list[dict] | None = None, projection: bool = False):
    """Traverse each selected participant once, retaining all sessions and runs."""
    requested = defaultdict(set)
    if units is not None:
        for unit in units:
            requested[unit["subject_label"]].add(unit["task_label"] or "")
    elif scope.subjects:
        for subject in scope.subjects:
            requested[subject] = {scope.task} if scope.task else set()
    wanted = {s.casefold() for s in requested}
    matches = {}
    try:
        if not root.exists():
            return {}
        for directory in root.iterdir():
            if not directory.name.startswith("sub-"):
                continue
            subject = directory.name[4:]
            if wanted and subject.casefold() not in wanted:
                continue
            if directory.is_symlink():
                raise ValueError(f"Use a real participant directory without symlinks: {directory}")
            if not directory.is_dir():
                continue
            if not re.fullmatch("[A-Za-z0-9+]+", subject) or (wanted and subject not in requested):
                raise ValueError(f"Check DeepPrep participant spelling: {directory}")
            tasks = requested.get(subject, {scope.task} if scope.task else set())
            for task, paths in _scan_subject(directory, tasks, scope, projection=projection).items():
                matches[subject, task] = paths
    except OSError as exc:
        raise ValueError(f"Cannot complete DeepPrep inventory under {root}: {exc}") from exc
    return matches


def discover_batch_rows(
    bids_root: str | Path, *, selectors: Mapping | None = None, tool_options: Mapping | None = None,
) -> list[dict[str, str]]:
    scope = resolve_scope({} if tool_options is None else tool_options, {} if selectors is None else selectors)
    rows = []
    for subject, task in sorted(inventory(Path(bids_root), scope)):
        row = {"subject_id": f"sub-{subject}"}
        if task:
            row["task_id"] = f"task-{task}"
        rows.append(row)
    runtime_units(rows, scope=scope, output={})
    return rows


def expected_remote_input_files(
    bids_root: str | Path, *, remote_bids_root: str, row: Mapping[str, str], tool_options: Mapping | None = None,
) -> list[str]:
    pairs = expected_remote_input_pairs(
        derivative_root=bids_root, remote_derivative_root=remote_bids_root, rows=[row],
        context={"preprocessing": {"tool_options": {} if tool_options is None else tool_options}},
    )
    return [remote for _, remote in pairs[0]]


def _metadata_key(stem: str) -> tuple[str, dict[str, str]]:
    *tokens, suffix = stem.split("_")
    entities = {}
    for token in tokens:
        name, sep, label = token.partition("-")
        if not sep or not label or name in entities:
            return "", {}
        entities[name] = _index_label(name, label)
    return suffix, entities


def _sidecar_index(directory: Path) -> dict:
    """Group candidate names by suffix and entity fields for repeated lookups."""
    index = {}
    for path in directory.iterdir():
        if path.suffix != ".json":
            continue
        suffix, entities = _metadata_key(path.stem)
        if suffix:
            fields = tuple(sorted(entities))
            labels = tuple(entities[k] for k in fields)
            by_fields = index.setdefault(suffix, {}).setdefault(fields, {})
            by_fields.setdefault(labels, []).append(path)
    return index


def _sidecars(image: Path, root: Path, indexes: dict) -> list[Path]:
    suffix, entities = _metadata_key(image.name.removesuffix(".gz").removesuffix(".nii"))
    result = []
    for folder in image.parents:
        if folder not in indexes:
            indexes[folder] = _sidecar_index(folder)
        candidates = []
        for fields, names in indexes[folder].get(suffix, {}).items():
            candidates.extend(names.get(tuple(entities.get(k) for k in fields), ()))
        if len(candidates) > 1:
            raise ValueError(f"Ambiguous JSON sidecars for {image}. Keep one per level: {sorted(candidates)}")
        for path in candidates:
            _regular_file(path)
            result.append(path)
        if folder == root:
            break
    return result


def _images_with_sidecars(root: Path, files: dict, indexes: dict):
    for role in ("bold", "t1w", "fmap"):
        for image in files[role]:
            try:
                yield image, _sidecars(image, root, indexes)
            except OSError as exc:
                raise ValueError(f"Cannot inspect DeepPrep sidecars for {image}: {exc}") from exc


def runtime_inventory(root: Path, scope: Scope, *, units: list[dict], managed: bool):
    matches = inventory(root, scope, units=units, projection=managed)
    if managed:
        indexes = {}
        for files in matches.values():
            sidecars = _images_with_sidecars(root, files, indexes)
            files["sidecars"] = list(dict.fromkeys(path for _, paths in sidecars for path in paths))
    return matches


def expected_remote_input_pairs(
    *, derivative_root: str | Path, remote_derivative_root: str,
    rows: list[Mapping[str, str]], context: dict[str, Any],
) -> list[list[tuple[Path, str]]]:
    if not rows:
        return []
    root = Path(derivative_root).resolve()
    preprocessing = context.get("preprocessing", {})
    scope = resolve_scope(preprocessing.get("tool_options", {}), {})
    units = runtime_units(rows, scope=scope, output=preprocessing.get("output", {}))
    matches = inventory(root, scope, units=units, projection=True)
    shared = [
        path for path in (root / "dataset_description.json", root / "participants.tsv")
        if _regular_file(path, optional=True)
    ]
    groups = []
    indexes = {}
    for unit in units:
        subject = unit["subject_label"]
        files = matches.get((subject, unit["task_label"] or ""))
        paths = []
        if files:
            paths.extend([*shared, root / f"sub-{subject}"])
            for image, sidecars in _images_with_sidecars(root, files, indexes):
                paths.append(image)
                paths.extend(sidecars)
        groups.append(paths)
    return project_remote_inputs(
        groups, derivative_root=root, remote_derivative_root=remote_derivative_root, context=context,
    )
