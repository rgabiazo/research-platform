"""Selection helpers for first-level FEAT analysis."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import glob
from pathlib import Path, PurePosixPath
import re
from typing import Any

from ....core.manifests import normalize_filter_values
from ..._bold import IMAGE_ENTITIES, RUN_FIELDS, parse_bold_entities, validate_run_identity
from ..common import normalize_entity_label, render_path_pattern, resolve_reference_path


@dataclass(frozen=True)
class _Bold:
    path: Path
    entities: dict[str, str]

    @property
    def row(self) -> dict[str, str]:
        return {field: self.entities.get(field, "") for field in RUN_FIELDS.values()}

    @property
    def base(self) -> str:
        return "_".join(value for key, value in self.entities.items() if key not in IMAGE_ENTITIES)


def discover_batch_rows(
    derivative_root: str,
    *,
    selectors: dict[str, str | None],
    context: dict[str, Any],
) -> list[dict[str, str]]:
    images = _select_bold(Path(derivative_root).resolve(), [selectors], context, discovery=True)
    return [image.row for _, image in images]


def resolve_first_level_inputs(
    *,
    derivative_root: str | Path,
    batch_rows: list[dict[str, str]],
    context: dict[str, Any],
    workspace_root: str | Path,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    root = Path(derivative_root).resolve()
    images = _select_bold(root, batch_rows, context)
    specs = _auxiliary_specs(context, workspace_root)
    assignments = {_file_key(image.path): (image.base, "BOLD", set()) for _, image in images}
    resolved = []
    for index, image in images:
        confounds = None
        timings = {}
        values = {
            "derivative_root": str(root),
            "subject_dir": image.entities["subject_id"],
            "session_dir": image.entities.get("session_id", ""),
            "bids_base": image.base,
        }
        for spec in specs:
            path, explicit = _select_auxiliary(image, spec, values | spec.values)
            if path is None:
                if spec.required:
                    raise ValueError(f"Missing required {spec.label} for {image.base}. Check input patterns and root.")
                continue

            key = _file_key(path)
            if key in assignments:
                unit, prior, previous_explicit = assignments[key]
                # Only a common literal timing path can express intentional reuse.
                explicit &= previous_explicit
                if spec.ev is None or spec.label != prior or not explicit:
                    raise ValueError(
                        f"{image.base} {spec.label} reuses {unit} {prior}: {path}. "
                        "Narrow the patterns or specify an exact shared timing path for the same EV."
                    )
            assignments[key] = image.base, spec.label, explicit
            if spec.ev is None:
                confounds = path
            else:
                timings[spec.ev] = path

        resolved.append({
            "row": batch_rows[index] | image.row,
            "entities": image.entities,
            "bids_base": image.base,
            "bold_path": image.path,
            "confounds_path": confounds,
            "ev_paths_by_name": timings,
            "missing_evs": [],
        })
    return resolved, []


def _file_key(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino


@dataclass(frozen=True)
class _Auxiliary:
    ev: str | None
    required: bool
    patterns: list[str]
    values: dict[str, str]

    @property
    def label(self) -> str:
        return f"EV {self.ev}" if self.ev is not None else "confounds"


def _auxiliary_specs(context: dict[str, Any], workspace_root: str | Path) -> list[_Auxiliary]:
    inputs = context.get("analysis_inputs", {})
    stage = context.get("analysis_stage", context.get("stage_config", {}))
    validation = stage.get("validation", {})
    ev_order = context.get("analysis_model", {}).get("ev_order", [])
    if not isinstance(ev_order, (list, tuple)) or any(
        not isinstance(name, str) or not name.strip() for name in ev_order
    ):
        raise ValueError("FEAT ev_order must be a sequence of nonempty EV names.")
    ev_order = [name.strip() for name in ev_order]
    if len(set(ev_order)) != len(ev_order):
        raise ValueError("FEAT ev_order must name each EV only once.")
    specs = []
    for name in ("confounds", "evs"):
        config = inputs.get(name, {})
        root = _resolve_analysis_input_root(
            input_name=name, input_config=config, context=context, workspace_root=workspace_root
        )
        values = {}
        if root is not None:
            values["input_root"] = values["ev_root" if name == "evs" else "confounds_root"] = str(root)
        patterns = _string_list(config.get("patterns"))
        if name == "confounds":
            required = bool(config.get("required") or validation.get("require_confounds"))
            specs.append(_Auxiliary(None, required, patterns, values))
        else:
            specs.extend(_Auxiliary(ev, True, patterns, values | {"ev_name": ev}) for ev in ev_order)
    return specs


def expected_remote_input_files(
    derivative_root: str,
    *,
    remote_derivative_root: str,
    row: dict[str, str],
    context: dict[str, Any],
) -> list[str]:
    workspace_root = Path(context["workspace_root"]).resolve()
    local_derivative_root = Path(derivative_root).resolve()
    remote_workspace_root = str(context.get("compute", {}).get("slurm", {}).get("remote_workspace_root", "")).strip()
    remote_dataset_root = str(context.get("remote_dataset_root", "")).strip()
    declared_data_roots = _declared_data_roots(context)
    resolved_inputs, _ = resolve_first_level_inputs(
        derivative_root=local_derivative_root,
        batch_rows=[row],
        context=context,
        workspace_root=workspace_root,
    )
    if not resolved_inputs:
        return []

    paths: list[str] = []
    for resolved in resolved_inputs:
        for path in (
            resolved["bold_path"],
            resolved.get("confounds_path"),
            *resolved.get("ev_paths_by_name", {}).values(),
        ):
            if path is None:
                continue
            remote_path = _remote_path_for_local(
                local_path=Path(path),
                workspace_root=workspace_root,
                local_derivative_root=local_derivative_root,
                remote_derivative_root=remote_derivative_root,
                remote_workspace_root=remote_workspace_root,
                remote_dataset_root=remote_dataset_root,
                local_dataset_root=Path(context["dataset_root"]).resolve() if context.get("dataset_root") else None,
                declared_data_roots=declared_data_roots,
            )
            if remote_path:
                paths.append(remote_path)
    deduped: list[str] = []
    seen: set[str] = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        deduped.append(path)
    return deduped


def _comparison_label(label: str) -> str:
    if label.startswith("run-"):
        return "run-" + (label[4:].lstrip("0") or "0")
    return label.casefold()


def _may_be_selected(
    path: Path, selectors: list[dict[str, str]], multiple: dict[str, set[str]]
) -> bool:
    """Use available identity hints to scope errors in malformed matches."""
    hints: dict[str, set[str]] = defaultdict(set)
    for token in (*path.parent.parts, *path.name.split(".", 1)[0].split("_")):
        key, _, label = token.partition("-")
        if key in RUN_FIELDS and re.fullmatch("[A-Za-z0-9+]+", label):
            hints[RUN_FIELDS[key]].add(_comparison_label(token))
    if any(key in hints and hints[key].isdisjoint(values) for key, values in multiple.items()):
        return False
    return any(
        all(key not in hints or _comparison_label(value) in hints[key] for key, value in row.items())
        for row in selectors
    )


def _render_pattern(pattern: str, values: dict[str, str], label: str) -> str:
    unknown = set(re.findall(r"{([a-zA-Z0-9_]+)}", pattern)) - values.keys()
    if unknown:
        raise ValueError(f"Unresolved {label} pattern: {pattern}. Check {sorted(unknown)}.")
    return render_path_pattern(pattern, values)


def _check_discovery_rows(images: dict[tuple[str, ...], _Bold]) -> None:
    # A missing session or run becomes a wildcard when the batch is read.
    for identity, image in images.items():
        sub, ses, task, run = identity
        for key in ((sub, "", task, run), (sub, ses, task, ""), (sub, "", task, "")):
            if key != identity and key in images:
                raise ValueError(
                    f"Overlapping FEAT discovery rows for {image.row}: {images[key].path} and {image.path}. "
                    "Narrow analysis.inputs.bold.patterns to disjoint runs."
                )


def _select_bold(
    root: Path,
    rows: list[dict[str, str | None]],
    context: dict[str, Any],
    *,
    discovery: bool = False,
) -> list[tuple[int, _Bold]]:
    patterns = _string_list(context.get("analysis_inputs", {}).get("bold", {}).get("patterns"))
    values = {"derivative_root": glob.escape(str(root)), "subject_dir": "sub-*", "session_dir": "ses-*", "bids_base": "*"}
    matches: set[Path] = set()
    denoised: set[Path] | None = None
    for pattern in patterns:
        paths = {Path(match) for match in glob.glob(_render_pattern(pattern, values, "BOLD"), recursive=True)}
        matches.update(paths)
        if re.search(r"desc-[^_]*denois|aggrDenoised", Path(pattern).name, re.IGNORECASE):
            if denoised is None:
                denoised = set()
            denoised.update(paths)

    # The adapter's scalar selectors omit multi-value fields. Check the full
    # sets before ambiguity checks without enumerating label combinations.
    multiple = {}
    if discovery:
        for prefix, field in RUN_FIELDS.items():
            labels = normalize_filter_values(context.get("analysis_selectors", {}).get(field))
            if len(labels) > 1:
                multiple[field] = {
                    _comparison_label(normalize_entity_label(label, prefix=prefix) or "") for label in labels
                }

    # Index requested selectors by the fields they constrain. Each candidate
    # needs at most sixteen lookups, even for a large fully specified batch.
    selectors = []
    requests = defaultdict(dict)
    for index, row in enumerate(rows):
        selector = {
            key: label for prefix, key in RUN_FIELDS.items()
            if (label := normalize_entity_label(row.get(key), prefix=prefix))
        }
        fields = tuple(selector)
        key = tuple(map(_comparison_label, selector.values()))
        if key in requests[fields]:
            raise ValueError(f"Duplicate FEAT batch row: {selector}")
        requests[fields][key] = index
        selectors.append(selector)

    selected: list[list[_Bold]] = [[] for _ in rows]
    seen: dict[tuple[str, ...], _Bold] = {}
    files: dict[tuple[int, int], Path] = {}
    for path in sorted(matches):
        target = path.resolve()
        try:
            entities = parse_bold_entities(path, root=root)
            if path != target and parse_bold_entities(target, root=root) != entities:
                raise ValueError(f"Incompatible BOLD alias: {path} -> {target}")
        except ValueError as exc:
            if any(
                _may_be_selected(item.relative_to(root) if item.is_relative_to(root) else item, selectors, multiple)
                for item in {path, target}
            ):
                raise ValueError(f"{exc}. Check BOLD patterns and run labels.") from exc
            continue
        image = _Bold(target, entities)
        row = image.row
        identity = {key: _comparison_label(value) for key, value in row.items()}
        if any(identity[key] not in values for key, values in multiple.items()):
            continue
        owners = [
            lookup[key] for fields, lookup in requests.items()
            if (key := tuple(identity[field] for field in fields)) in lookup
        ]
        if not owners:
            continue
        if len(owners) > 1:
            raise ValueError(f"Overlapping FEAT batch rows select {image.base}: {path}")
        index = owners[0]
        if not target.is_file():
            raise ValueError(f"Expected a regular BOLD file for {image.base}: {path}")
        key = tuple(identity.values())
        if key in seen:
            prior = seen[key]
            if prior.path == target:
                continue
            raise ValueError(
                f"Ambiguous BOLD inputs for {row}: {prior.path} and {target}. "
                "Narrow analysis.inputs.bold.patterns to one image per run."
            )
        file_key = _file_key(target)
        if file_key in files:
            raise ValueError(
                f"One BOLD file has conflicting run labels: {files[file_key]} and {target}. "
                "Narrow analysis.inputs.bold.patterns or correct the input files."
            )
        files[file_key] = target
        seen[key] = image
        selected[index].append(image)

    if discovery:
        _check_discovery_rows(seen)
    eligible = {path.resolve() for path in denoised} if denoised is not None else None
    for selector, group in zip(selectors, selected):
        if not group and not discovery:
            raise ValueError(f"No matching FEAT BOLD input for {selector}. Check analysis.inputs.bold.patterns.")
        group.sort(key=lambda image: tuple(image.row.values()))
        for image in group:
            if any(image.row[field] != label for field, label in selector.items()):
                raise ValueError(f"BOLD labels must match {selector} exactly: {image.path}")
            if eligible is not None and image.path not in eligible:
                raise ValueError(
                    f"Expected denoised BOLD for {image.base}, found {image.path}. "
                    "Remove fallback patterns or configure preproc-only patterns explicitly."
                )
    return [(index, image) for index, group in enumerate(selected) for image in group]


def _select_auxiliary(
    image: _Bold, spec: _Auxiliary, values: dict[str, str]
) -> tuple[Path | None, set[Path]]:
    label = spec.label
    candidates: dict[Path, set[Path]] = defaultdict(set)
    root = Path(values.get("input_root", values["derivative_root"]))
    escaped = {name: glob.escape(value) for name, value in values.items()}
    for pattern in spec.patterns:
        rendered = _render_pattern(pattern, escaped, f"{label} for {image.base}")
        for match in glob.glob(rendered, recursive=True):
            path = Path(match)
            target = path.resolve()
            if not target.is_file():
                raise ValueError(f"Expected a regular {label} file for {image.base}: {path}")
            exact = candidates[target]
            if not any(char in pattern for char in "*?["):
                exact.add(path)
            try:
                for candidate in {path, target}:
                    validate_run_identity(candidate, image.entities, root=root, auxiliary=True)
                    event = re.search(r"(?:^|_)desc-(.*)_events[.]txt$", candidate.name)
                    if event and event.group(1) != spec.ev:
                        raise ValueError(f"Conflicting event name: {candidate}")
            except ValueError as exc:
                raise ValueError(f"{label} for {image.base}: {exc}") from exc
    if len(candidates) > 1:
        paths = ", ".join(map(str, sorted(candidates)))
        raise ValueError(f"Ambiguous {label} for {image.base}: {paths}. Narrow the input patterns.")
    return next(iter(candidates.items()), (None, set()))


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        normalized = value.strip()
        return [normalized] if normalized else []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _remote_path_for_local(
    *,
    local_path: Path,
    workspace_root: Path,
    local_derivative_root: Path,
    remote_derivative_root: str,
    remote_workspace_root: str,
    remote_dataset_root: str,
    local_dataset_root: Path | None,
    declared_data_roots: list[dict[str, Any]],
) -> str | None:
    for root_spec in declared_data_roots:
        root_path = Path(root_spec["path"]).resolve()
        remote_root = str(root_spec.get("remote_root", "")).strip()
        if not remote_root:
            continue
        try:
            relative_to_declared_root = local_path.resolve().relative_to(root_path)
        except ValueError:
            relative_to_declared_root = None
        if relative_to_declared_root is not None:
            return str(PurePosixPath(remote_root) / relative_to_declared_root.as_posix())

    try:
        relative_to_derivative = local_path.resolve().relative_to(local_derivative_root)
    except ValueError:
        relative_to_derivative = None
    if relative_to_derivative is not None:
        return str(PurePosixPath(remote_derivative_root) / relative_to_derivative.as_posix())

    if local_dataset_root is not None and remote_dataset_root:
        try:
            relative_to_dataset = local_path.resolve().relative_to(local_dataset_root)
        except ValueError:
            relative_to_dataset = None
        if relative_to_dataset is not None:
            return str(PurePosixPath(remote_dataset_root) / relative_to_dataset.as_posix())

    if remote_workspace_root:
        try:
            relative_to_workspace = local_path.resolve().relative_to(workspace_root)
        except ValueError:
            relative_to_workspace = None
        if relative_to_workspace is not None:
            return str(PurePosixPath(remote_workspace_root) / relative_to_workspace.as_posix())
    return None


def _resolve_analysis_input_root(
    *,
    input_name: str,
    input_config: dict[str, Any],
    context: dict[str, Any],
    workspace_root: str | Path,
) -> Path | None:
    input_roots = context.get("analysis_input_roots")
    if not isinstance(input_roots, dict):
        input_roots = context.get("input_roots", {})

    root_ref = str(input_config.get("root_ref", "")).strip()
    if root_ref and isinstance(input_roots, dict):
        root_spec = input_roots.get(root_ref)
        if isinstance(root_spec, dict):
            root_value = str(root_spec.get("path", "")).strip()
            if root_value:
                return resolve_reference_path(workspace_root, root_value)

    direct_root = str(input_config.get("root", "")).strip()
    if direct_root:
        return resolve_reference_path(workspace_root, direct_root)

    # Backward-compatible manifest/runtime support when direct roots are rendered separately.
    if isinstance(input_roots, dict):
        root_spec = input_roots.get(input_name)
        if isinstance(root_spec, dict):
            root_value = str(root_spec.get("path", "")).strip()
            if root_value:
                return resolve_reference_path(workspace_root, root_value)
    return None


def _declared_data_roots(context: dict[str, Any]) -> list[dict[str, Any]]:
    roots: list[dict[str, Any]] = []
    for root_spec in context.get("data_roots", []):
        if not isinstance(root_spec, dict):
            continue
        if root_spec.get("path") is None:
            continue
        roots.append(root_spec)

    analysis_input_roots = context.get("analysis_input_roots")
    if isinstance(analysis_input_roots, dict):
        for root_spec in analysis_input_roots.values():
            if not isinstance(root_spec, dict):
                continue
            if root_spec.get("path") is None:
                continue
            roots.append(root_spec)

    inputs = context.get("analysis_inputs", {})
    if isinstance(inputs, dict):
        for input_config in inputs.values():
            if not isinstance(input_config, dict):
                continue
            if str(input_config.get("root_ref", "")).strip():
                continue
            direct_root = str(input_config.get("root", "")).strip()
            if not direct_root:
                continue
            roots.append(
                {
                    "path": resolve_reference_path(context["workspace_root"], direct_root),
                    "remote_root": str(input_config.get("remote_root", "")).strip() or None,
                }
            )
    return roots
