"""Selection helpers for first-level FEAT analysis."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import glob
from pathlib import Path
import re
from typing import Any, Iterator, Mapping

from ....core.manifests import normalize_filter_values
from ....core.tool_adapters import project_remote_inputs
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
    inputs = _indexed_inputs(derivative_root, batch_rows, context, workspace_root)
    return [unit for _, unit in inputs], []


def _indexed_inputs(
    derivative_root: str | Path,
    batch_rows: list[dict[str, str]],
    context: dict[str, Any],
    workspace_root: str | Path,
    *,
    anchors: dict[Path, Path] | None = None,
) -> Iterator[tuple[int, dict[str, Any]]]:
    root = Path(derivative_root).resolve()
    images = _select_bold(root, batch_rows, context, remote=anchors is not None)
    specs = _auxiliary_specs(context, workspace_root)
    assignments = {_file_key(image.path): (image.base, "BOLD", set()) for _, image in images}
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
            path, explicit = _select_auxiliary(image, spec, values | spec.values, anchors=anchors)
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

        yield index, {
            "row": batch_rows[index] | image.row,
            "entities": image.entities,
            "bids_base": image.base,
            "bold_path": image.path,
            "confounds_path": confounds,
            "ev_paths_by_name": timings,
            "missing_evs": [],
        }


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
    require_confounds = _require_confounds(stage.get("validation", {}))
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
        if not isinstance(config, dict):
            raise ValueError(f"analysis.inputs.{name} must be a mapping.")
        root = _resolve_analysis_input_root(
            input_name=name, input_config=config, context=context, workspace_root=workspace_root
        )
        values = {}
        if root is not None:
            values["input_root"] = values["ev_root" if name == "evs" else "confounds_root"] = str(root)
        patterns = _input_patterns(name, config, root)
        if name == "confounds":
            required = config.get("required", False) or require_confounds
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
    pairs = expected_remote_input_pairs(
        derivative_root=derivative_root, remote_derivative_root=remote_derivative_root, rows=[row], context=context
    )
    return [remote for _, remote in pairs[0]]


def portable_analysis_inputs(*, context: dict[str, Any]) -> dict[str, Any]:
    """Express FEAT patterns relative to roots available at execution."""
    derivative = Path(context["input_derivative_root"]).resolve()
    inputs = dict(context["analysis_inputs"])
    for name in ("bold", "evs", "confounds"):
        config = inputs.get(name)
        if not config or not config.get("patterns"):
            continue
        roots = {"{derivative_root}": derivative}
        root = None
        if name != "bold":
            root = _resolve_analysis_input_root(
                input_name=name, input_config=config, context=context, workspace_root=context["workspace_root"]
            )
            if root:
                roots = {"{input_root}": root}
                roots["{ev_root}" if name == "evs" else "{confounds_root}"] = root
        patterns = []
        for pattern in _input_patterns(name, config, root):
            # Keep glob syntax intact. Normalizing a pattern can change its matches.
            if pattern.endswith(("/", "/.")):
                raise ValueError(f"FEAT {name} pattern must select a file. Remove the directory suffix: {pattern!r}")
            if pattern.startswith("/"):
                for token, root in sorted(roots.items(), key=lambda item: -len(item[1].parts)):
                    prefix = str(root).rstrip("/")
                    if not pattern.startswith(prefix + "/"):
                        continue
                    if glob.escape(prefix) != prefix or re.search(r"{[A-Za-z0-9_]+}", prefix):
                        raise ValueError(
                            f"Ambiguous absolute FEAT {name} pattern {pattern!r}. "
                            f"Use {token} for the root and keep globs and substitutions in the relative path."
                        )
                    pattern = token + pattern.removeprefix(prefix)
                    break
            first, _, tail = pattern.partition("/")
            if first not in roots or not tail or ".." in tail.split("/") or any(token in tail for token in roots):
                raise ValueError(
                    f"Cannot map remote FEAT {name} pattern {pattern!r}. Start with "
                    f"{' or '.join(roots)} and use a relative path without '..'."
                )
            patterns.append(pattern)
        inputs[name] = {**config, "patterns": patterns}
    return inputs


def expected_remote_input_pairs(
    *, derivative_root: str, remote_derivative_root: str, rows: list[dict[str, str]], context: dict[str, Any]
) -> list[list[tuple[Path, str]]]:
    root = Path(derivative_root).resolve()
    inputs = portable_analysis_inputs(context={**context, "input_derivative_root": root})
    context = {**context, "analysis_inputs": inputs}
    groups: list[list[Path]] = [[] for _ in rows]
    anchors: dict[Path, Path] = {}
    for index, unit in _indexed_inputs(root, rows, context, context["workspace_root"], anchors=anchors):
        groups[index].append(unit["bold_path"])
        if unit["confounds_path"]:
            groups[index].append(unit["confounds_path"])
        groups[index].extend(unit["ev_paths_by_name"].values())
    return project_remote_inputs(
        groups, derivative_root=root, remote_derivative_root=remote_derivative_root,
        context=context, input_anchors=anchors,
    )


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
    remote: bool = False,
) -> list[tuple[int, _Bold]]:
    patterns = _input_patterns("bold", context.get("analysis_inputs", {}).get("bold", {}))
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
        if remote and (not target.is_relative_to(root) or target not in matches):
            raise ValueError(f"Remote BOLD must match directly under the derivative root without a symlink: {path}")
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
    image: _Bold, spec: _Auxiliary, values: dict[str, str], *, anchors: dict[Path, Path] | None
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
            if not target.is_relative_to(root):
                raise ValueError(
                    f"{label} for {image.base} resolves outside its input root: {path}. "
                    "Check the pattern and any symlinks or declare a separate input root."
                )
            if not target.is_file():
                raise ValueError(f"Expected a regular {label} file for {image.base}: {path}")
            if anchors is not None and path == target:
                anchor = Path(values["derivative_root"]) if pattern.startswith("{derivative_root}/") else root
                if anchors.setdefault(path, anchor) != anchor:
                    raise ValueError(f"Conflicting remote pattern roots for {label}: {path}. Use a single root.")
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
    path, exact = next(iter(candidates.items()), (None, set()))
    if anchors is not None and path is not None and path not in anchors:
        raise ValueError(f"Remote {label} for {image.base} resolves only through a symlink. Match the file directly.")
    return path, exact


def _require_confounds(validation: Mapping[str, Any]) -> bool:
    if not isinstance(validation, Mapping) or not isinstance(validation.get("require_confounds", False), bool):
        raise ValueError("validation.require_confounds must be true or false.")
    return validation.get("require_confounds", False)


def validate_input_patterns(inputs: Mapping[str, Any], validation: Mapping[str, Any]) -> None:
    required = _require_confounds(validation)
    for name in ("bold", "evs", "confounds"):
        config = inputs.get(name, {})
        patterns = _input_patterns(name, config)
        if not patterns and (name != "confounds" or config.get("required") or required):
            raise ValueError(f"Provide analysis.inputs.{name}.patterns for this required input.")


def _input_patterns(name: str, config: Mapping[str, Any], resolved_root: Path | None = None) -> list[str]:
    label = f"analysis.inputs.{name}"
    if not isinstance(config, Mapping):
        raise ValueError(f"{label} must be a mapping.")
    if not isinstance(config.get("required", False), bool):
        raise ValueError(f"{label}.required must be true or false.")
    for key in ("root", "root_ref"):
        value = config.get(key)
        if key in config and (not isinstance(value, str) or not value or value != value.strip()):
            raise ValueError(f"{label}.{key} must be a nonempty string without outer whitespace.")
    if "root_ref" in config and ("root" in config or "remote_root" in config):
        raise ValueError(f"Use only {label}.root_ref and remove inline root and remote_root.")

    root = str(resolved_root) if resolved_root is not None else config.get("root")
    anchored = bool(root or config.get("root_ref"))
    if name == "bold" and anchored:
        raise ValueError(f"Remove {label}.root or root_ref. BOLD uses the derivative root.")
    if config.get("remote_root") and not anchored:
        raise ValueError(f"Define {label}.root before setting remote_root.")

    tokens = {"derivative_root", "subject_dir", "session_dir", "bids_base"}
    if name == "evs":
        tokens.add("ev_name")
    alias = "ev_root" if name == "evs" else "confounds_root"
    if anchored:
        tokens.update(("input_root", alias))
    patterns = _string_list(config.get("patterns"), label)
    for pattern in patterns:
        unknown = set(re.findall(r"{([a-zA-Z0-9_]+)}", pattern)) - tokens
        if unknown:
            raise ValueError(f"Check {label}.patterns and its root. Unknown placeholders: {sorted(unknown)}.")
        if name == "bold":
            continue
        # Inspect the components without normalizing the actual glob passed to selection.
        parts = Path(pattern).parts
        if ".." in parts:
            raise ValueError(f"Keep {label}.patterns inside the input root. Remove '..' or declare a separate root.")
        if not anchored:
            if "{derivative_root}" in pattern and parts[0] != "{derivative_root}":
                raise ValueError(f"Start {label}.patterns with {{derivative_root}}/ or declare an input root.")
            continue
        absolute = root and Path(root).is_absolute() and pattern.startswith(root.rstrip("/") + "/")
        symbolic = parts and parts[0] in ("{input_root}", "{" + alias + "}")
        if not (absolute or symbolic) or "{derivative_root}" in pattern:
            raise ValueError(
                f"Conflicting {label}.patterns and root. Start each pattern with {{input_root}}/ "
                "and use a relative file path within that root."
            )
    return patterns


def _string_list(value: Any, label: str = "FEAT input") -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item or item != item.strip() for item in value
    ):
        raise ValueError(f"{label}.patterns must contain nonempty strings without outer whitespace.")
    return value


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

    root_ref = str(input_config.get("root_ref") or "").strip()
    if root_ref:
        root_spec = input_roots.get(root_ref) if isinstance(input_roots, dict) else None
        if isinstance(root_spec, dict):
            root_value = str(root_spec.get("path") or "").strip()
            if root_value:
                return resolve_reference_path(workspace_root, root_value)
        raise ValueError(f"Unknown or missing {input_name} input root_ref: {root_ref}.")

    direct_root = str(input_config.get("root") or "").strip()
    if direct_root:
        return resolve_reference_path(workspace_root, direct_root)

    # Backward-compatible manifest/runtime support when direct roots are rendered separately.
    if isinstance(input_roots, dict):
        root_spec = input_roots.get(input_name)
        if isinstance(root_spec, dict):
            root_value = str(root_spec.get("path") or "").strip()
            if root_value:
                return resolve_reference_path(workspace_root, root_value)
    return None
