"""The scopes representable by one pinned DeepPrep invocation."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence

from research_platform.core.bids_batches import COLUMNS, preprocessing_selection
from research_platform.core.runtime_plan import runtime_plan_unit_ids
from research_platform.utils.text import optional_text as _optional_text


_BOOLEAN_OPTIONS = {
    "anat_only", "bold_only", "bold_sdc", "bold_confounds", "bold_cifti", "ignore_error", "resume",
    "skip_bids_validation",
}
_ALLOWED_TOOL_OPTIONS = _BOOLEAN_OPTIONS | {
    "bold_skip_frame", "bold_skip_frames", "bold_surface_spaces", "bold_task_type", "bold_volume_res",
    "bold_volume_space", "device",
}
_ALLOWED_SURFACE_SPACES = frozenset({"None", "fsnative", "fsaverage", "fsaverage3", "fsaverage4", "fsaverage5", "fsaverage6"})
_ALLOWED_VOLUME_SPACES = frozenset({"None", "MNI152NLin6Asym", "MNI152NLin2009cAsym"})


def option_enabled(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def validate_tool_options(tool_options: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    unknown = sorted(set(tool_options) - _ALLOWED_TOOL_OPTIONS, key=str)
    if unknown:
        errors.append(f"Unsupported preprocessing.tool_options for deepprep: {', '.join(str(name) for name in unknown)}.")
    surface_spaces = _optional_text(tool_options.get("bold_surface_spaces"))
    if surface_spaces and surface_spaces not in _ALLOWED_SURFACE_SPACES:
        allowed = ", ".join(sorted(_ALLOWED_SURFACE_SPACES))
        errors.append(f"preprocessing.tool_options.bold_surface_spaces must be one of: {allowed}.")
    volume_space = _optional_text(tool_options.get("bold_volume_space"))
    if volume_space and volume_space not in _ALLOWED_VOLUME_SPACES:
        allowed = ", ".join(sorted(_ALLOWED_VOLUME_SPACES))
        errors.append(f"preprocessing.tool_options.bold_volume_space must be one of: {allowed}.")
    if "device" in tool_options:
        value = tool_options["device"]
        if type(value) not in (str, int, float) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:,\-]*", str(value)):
            errors.append("DeepPrep device must be a single value.")
    # Nextflow may convert larger digit strings to floating point.
    raw_resolution = tool_options.get("bold_volume_res", 2)
    resolution = str(raw_resolution).lstrip("0") if type(raw_resolution) in (str, int) else ""
    if not re.fullmatch("[1-9][0-9]{0,18}", resolution) or int(resolution) >= 2**63:
        errors.append("DeepPrep bold_volume_res must be a positive decimal index below 2^63.")
    if option_enabled(tool_options.get("bold_cifti")) and not option_enabled(tool_options.get("anat_only")):
        if (surface_spaces not in (None, "fsaverage6") or volume_space not in (None, "MNI152NLin6Asym")
                or resolution != "2"):
            errors.append(
                "DeepPrep bold_cifti requires bold_surface_spaces fsaverage6, bold_volume_space MNI152NLin6Asym "
                "and bold_volume_res 2. Set those values or disable bold_cifti."
            )
    counts = set()
    for name in ("bold_skip_frame", "bold_skip_frames"):
        if name in tool_options:
            value = str(tool_options[name])
            if not re.fullmatch("[0-9]+", value):
                errors.append(f"DeepPrep {name} must be a nonnegative integer.")
            counts.add(value.lstrip("0") or "0")
    if len(counts) > 1:
        errors.append("Conflicting DeepPrep bold_skip_frame and bold_skip_frames. Use one frame count.")
    for name in sorted(_BOOLEAN_OPTIONS.intersection(tool_options)):
        if str(tool_options[name]).lower() not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
            errors.append(f"preprocessing.tool_options.{name} must be a boolean-like value.")
    if option_enabled(tool_options.get("anat_only")) and option_enabled(tool_options.get("bold_only")):
        errors.append("preprocessing.tool_options.anat_only and bold_only cannot both be true.")
    if option_enabled(tool_options.get("ignore_error")):
        errors.append("Set DeepPrep ignore_error to false so processing failures are visible.")
    return errors


_QUALIFIERS = {
    "participant", "sub", "subject", "ses", "session", "task",
    "run", "acq", "acquisition", "echo", "dir", "direction", "rec", "reconstruction", "ce",
    "part", "space", "res", "desc", "split", "chunk", "mod", "inv", "flip",
}
_SCOPE = "DeepPrep processes all eligible sessions and runs in the execution dataset"
_REDISCOVER = "Regenerate the batch without session, run or other narrowing fields."


@dataclass(frozen=True)
class Scope:
    subjects: tuple[str, ...]
    task: str | None
    anat_only: bool
    bold_only: bool

    @property
    def description(self) -> str:
        unit = "participant (anatomy only)" if self.anat_only else "participant and task"
        return f"{_SCOPE} per {unit}."


def check_task(label: str) -> None:
    if label.isdecimal() or label.lower() in {"true", "false"}:
        raise ValueError(
            f"DeepPrep task {label!r} may change identity through Nextflow type detection. "
            "Choose another supported task or use a separately validated external workflow."
        )


def _selectors(source: Mapping) -> dict:
    if not isinstance(source, Mapping) or set(source) - set(COLUMNS):
        raise ValueError(f"Unsupported DeepPrep selectors {source!r}. {_SCOPE}. {_REDISCOVER}")
    result = {}
    for key, value in source.items():
        if value is None:
            continue
        if isinstance(value, (tuple, list)) and (not value or any(item is None for item in value)):
            raise ValueError(f"DeepPrep requires explicit {key} labels.")
        if key in ("session_id", "run_id"):
            raise ValueError(f"DeepPrep selector {key}={value!r} is unsupported. {_SCOPE}. {_REDISCOVER}")
        if isinstance(value, (tuple, list)) and len(value) == 1:
            value = value[0]
        result[key] = value
    return preprocessing_selection(result, {}, {})


def resolve_scope(options: Mapping, selectors: Mapping, *, filters: Mapping | None = None) -> Scope:
    if not isinstance(options, Mapping):
        raise ValueError("DeepPrep tool_options must be a mapping.")
    errors = validate_tool_options(options)
    if errors:
        raise ValueError(" ".join(errors))
    selected = _selectors(selectors)
    if filters is not None:
        for key, value in _selectors(filters).items():
            if key in selected and set(_labels(selected[key])) != set(_labels(value)):
                raise ValueError(f"DeepPrep {key} selection and saved batch filters disagree. Replan.")
            selected[key] = value
    task = selected.get("task_id")
    configured = options.get("bold_task_type")
    if configured not in (None, ""):
        if isinstance(configured, (bool, int)):
            check_task(str(configured))
        configured = preprocessing_selection({"task_id": configured}, {}, {})["task_id"]
        if task and task != configured:
            raise ValueError(f"DeepPrep task {task!r} conflicts with bold_task_type={configured!r}. Use one task.")
        task = configured
    anat_only = option_enabled(options.get("anat_only"))
    if not anat_only and "bold_sdc" in options and not option_enabled(options["bold_sdc"]):
        raise ValueError(
            "DeepPrep 25.1.0 cannot guarantee that bold_sdc=false disables per-series correction. "
            "Request bold_sdc=true or use a separately validated external workflow."
        )
    if task:
        if anat_only:
            raise ValueError("DeepPrep anat_only requires removing task selectors and bold_task_type.")
        check_task(task)
    return Scope(_labels(selected.get("subject_id")), task, anat_only, option_enabled(options.get("bold_only")))


def _labels(value) -> tuple[str, ...]:
    if isinstance(value, list):
        return tuple(value)
    return (value,) if value else ()


def _unit_template(output: Mapping, anatomical: bool) -> str:
    if not isinstance(output, Mapping):
        raise ValueError("DeepPrep output must be a mapping.")
    template = output.get("unit_dir_template", "{subject_id}-{task_id}")
    if not isinstance(template, str) or not re.fullmatch(r"(?:[A-Za-z0-9_.+\-]|\{(?:subject_id|task_id|task_label)\})+", template):
        raise ValueError("DeepPrep unit_dir_template must be a simple name using {subject_id}, {task_id} or {task_label}.")
    if anatomical and template in {"{subject_id}-{task_id}", "{subject_id}-{task_label}"}:
        return "{subject_id}"
    return template


def runtime_units(
    rows: Sequence[Mapping[str, str]], *, scope: Scope, output: Mapping,
) -> list[dict[str, Any]]:
    template = _unit_template(output, scope.anat_only)
    subjects = set(scope.subjects)
    seen = set()
    units = []
    for index, row in enumerate(rows, start=1):
        extra = {
            key: value for key, value in row.items()
            if value and key not in {"subject_id", "task_id"}
            and key.strip().lower().removesuffix("_id").removesuffix("_label") in _QUALIFIERS
        }
        if extra:
            raise ValueError(f"DeepPrep batch row {index} has unsupported scope {extra}. {_SCOPE}. {_REDISCOVER}")
        if not isinstance(row.get("subject_id"), str) or not row["subject_id"]:
            raise ValueError(f"DeepPrep batch row {index} requires subject_id.")
        labels = preprocessing_selection({k: row[k] for k in ("subject_id", "task_id") if row.get(k)}, {}, {})
        subject = labels["subject_id"]
        if scope.bold_only and "fsaverage" in subject:
            raise ValueError(
                f"DeepPrep 25.1.0 bold_only skips Recon participants containing 'fsaverage': sub-{subject}. "
                "Use a separately validated workflow for this participant."
            )
        task = labels.get("task_id", scope.task)
        if (subjects and subject not in subjects) or (scope.task and task != scope.task):
            raise ValueError(f"DeepPrep batch row {index} {labels} conflicts with the participant/task selection or bold_task_type.")
        if scope.anat_only and task:
            raise ValueError(f"Remove task {task!r} from DeepPrep anat_only batch row {index}.")
        if not scope.anat_only and not task:
            raise ValueError(f"DeepPrep functional batch row {index} needs a task_id. Rediscover or select one task.")
        if task:
            check_task(task)
        if (subject, task) in seen:
            raise ValueError(f"Duplicate DeepPrep participant/task in row {index}: {subject}, {task}.")
        seen.add((subject, task))
        name = template.format(subject_id=f"sub-{subject}", task_id=task or "", task_label=task or "")
        units.append({"unit_id": name, "subject_label": subject, "task_label": task, "rows": [dict(row)]})
    missing = subjects.difference(subject for subject, _ in seen)
    if missing:
        raise ValueError(f"Missing requested DeepPrep subjects: {sorted(missing)}. Rediscover the batch.")
    runtime_plan_unit_ids({"units": units})
    return units
