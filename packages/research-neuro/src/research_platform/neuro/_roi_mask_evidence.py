"""Optional runtime and published evidence about a managed featquery source mask."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
from pathlib import Path
import re
import stat
from typing import TYPE_CHECKING, Any

from ._roi_runtime_outputs import _reject_symlink_ancestors
from .roi import ROI_FALLBACK_STATUSES
from .roi_loso import _labels

if TYPE_CHECKING:
    from .roi_execution import RoiBuildAction


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key {key!r}.")
        result[key] = value
    return result


def _invalid_constant(token: str) -> None:
    raise ValueError(f"Invalid JSON number {token}.")


def _json_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("JSON number exceeds the finite floating-point range.")
    if value == 0 and any(c in "123456789" for c in token.lower().partition("e")[0]):
        raise ValueError("Nonzero JSON number would round to zero.")
    return value


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _checked(key: str, value: Any) -> Any:
    if key == "voxel_count":
        if isinstance(value, str) and re.fullmatch("0|[1-9][0-9]*", value):
            value = int(value)
        valid = type(value) is int and value >= 0
    elif key == "shape":
        valid = isinstance(value, list) and len(value) == 3 and all(type(n) is int and n > 0 for n in value)
    elif key in ("held_out_subject", "subject"):
        if not isinstance(value, str):
            raise ValueError(f"{key} must be a subject label.")
        return _labels(value, key, "sub-")[0]
    elif key == "training_subjects":
        if not isinstance(value, list):
            raise ValueError("training_subjects must be a nonempty list.")
        return list(_labels(value, key, "sub-"))
    elif key == "cope_number":
        if type(value) not in (str, int) or not re.fullmatch("[0-9]+", str(value)):
            raise ValueError("Expected a positive integer defining COPE number.")
        value = str(value).lstrip("0")
        valid = bool(value)
    elif key == "qc_flags":
        valid = isinstance(value, list) and bool(value) and all(
            isinstance(flag, str) and re.fullmatch("[A-Za-z0-9_.-]+", flag) for flag in value
        )
        if valid:
            value = [flag.casefold() for flag in value]
            if "pass" in value and any(flag.startswith("fail") for flag in value):
                raise ValueError("Conflicting pass and fail QC flags.")
    elif key == "warnings":
        valid = isinstance(value, list) and all(isinstance(item, str) and item.strip() for item in value)
    elif key in ("loso_peak_coordinate", "seed_coordinate"):
        valid = isinstance(value, list) and len(value) == 3 and all(_finite(n) for n in value)
    elif key == "selected_peak_z":
        valid = _finite(value)
    elif key in ("sphere_radius_mm", "search_radius_mm"):
        valid = _finite(value) and value > 0
    elif key == "fallback_status":
        valid = isinstance(value, str) and value in ROI_FALLBACK_STATUSES
    else:
        valid = isinstance(value, str) and bool(value.strip())
    if not valid:
        raise ValueError(f"Invalid {key} in mask metadata.")
    return value


# Match the runtime snake_case names and their published CamelCase equivalents.
_FIELDS = {
    key.replace("_", ""): key for key in (
        "voxel_count", "shape", "qc_flags", "warnings", "fallback_status", "held_out_subject",
        "subject", "training_subjects", "analysis_level", "loso_peak_coordinate", "selected_peak_z",
        "sphere_radius_mm", "search_radius_mm", "seed_coordinate", "roi_label", "roi_family",
    )
}
_FIELDS.update(
    peakcoordinate="loso_peak_coordinate", selectedpeakcoordinate="loso_peak_coordinate",
    peakzstatistic="selected_peak_z", selectedpeakstat="selected_peak_z", roi="roi_label", subjectid="subject",
)
_LOSO_FIELDS = {
    "sourcecontrast": "source_contrast", "contrastname": "source_contrast",
    "contrastalias": "contrast_alias", "copenumber": "cope_number", "fslcope": "cope_number",
}


def _field(key: str) -> str:
    return key.strip().casefold().replace("_", "")


def _normalize(payload: Any, subject: str, *, loso: bool) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")
    wrappers = [key for key in payload if _field(key) == "runtimesidecar"]
    runtime = payload.pop(wrappers[0]) if wrappers else {}
    if len(wrappers) > 1 or not isinstance(runtime, dict) or any(_field(k) == "runtimesidecar" for k in runtime):
        raise ValueError("RuntimeSidecar must be one JSON object.")
    aliases = {**_FIELDS, **_LOSO_FIELDS} if loso else _FIELDS
    fields = [
        (aliases.get(_field(key)), value)
        for section in (runtime, payload) for key, value in section.items()
    ]
    held_out = loso or any(key == "held_out_subject" for key, _ in fields)
    participant = held_out or any(
        key == "analysis_level" and str(value).strip().casefold() == "participant" for key, value in fields
    )
    checked = {}
    for key, raw in fields:
        if not key or (key == "subject" and not participant) or (key == "training_subjects" and not held_out):
            continue
        value = _checked(key, raw)
        if key in checked and checked[key] != value:
            if key == "training_subjects" and set(checked[key]) == set(value):
                continue
            raise ValueError(f"Conflicting {key} declarations.")
        checked[key] = value
    for key in ("subject", "held_out_subject"):
        if key in checked and checked[key] != subject:
            raise ValueError(f"{key} does not match requested participant sub-{subject}.")
    if subject in checked.get("training_subjects", ()):
        raise ValueError(f"Held-out participant sub-{subject} appears in training_subjects.")

    normalized = {**runtime, **payload, **checked}
    for key, alias in (("desc", "Description"), ("source_contrast", "ContrastName"), ("cope_number", "FSLCOPE")):
        if alias in normalized:
            normalized.setdefault(key, normalized[alias])
    return normalized


def _check_loso(
    sidecar: Mapping[str, Any], job: Mapping[str, Any], *,
    contrast_alias: str | None, publication: Mapping[str, Any] | None,
) -> None:
    if "training_subjects" in sidecar and set(sidecar["training_subjects"]) != set(job["training_subjects"]):
        raise ValueError("Training subjects do not match the selected LOSO build job.")
    contrast = job["contrast"]
    expected = {
        "source_contrast": contrast["contrast_id"],
        "cope_number": contrast["cope_number"].lstrip("0"),
    }
    if "contrast_alias" in sidecar:
        from .roi_publication import contrast_alias_for

        expected["contrast_alias"] = contrast_alias or contrast_alias_for(
            contrast["contrast_id"], contrast_desc=contrast["desc"],
            contrast_fields=contrast, settings=publication,
        )
    for key, value in expected.items():
        if key in sidecar and sidecar[key] != value:
            raise ValueError(f"{key} does not match the defining LOSO build contrast.")


def load_mask_sidecar(
    mask: Path, *, subject: str, action: RoiBuildAction | None = None, contrast_alias: str | None = None,
    publication: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]:
    from research_platform.bids.roi import build_roi_sidecar_path

    path = build_roi_sidecar_path(mask)
    _reject_symlink_ancestors(path)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return {}
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Use a single regular ROI mask sidecar without links at {path}.")
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys, parse_constant=_invalid_constant,
            parse_float=_json_float,
        )
        job = action.metadata.get("loso_group_job") if action is not None else None
        sidecar = _normalize(payload, subject, loso=job is not None)
        if action is not None and sidecar.get("roi_label", action.roi_label) != action.roi_label:
            raise ValueError(f"ROI label does not match build action {action.roi_label}.")
        if job is not None:
            _check_loso(sidecar, job, contrast_alias=contrast_alias, publication=publication)
        return sidecar
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        raise ValueError(f"Invalid ROI mask sidecar {path}: {exc}") from exc
