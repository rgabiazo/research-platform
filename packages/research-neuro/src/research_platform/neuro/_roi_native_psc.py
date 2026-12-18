"""Configuration and table fields for a single managed PSC measurement."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import re
from string import Formatter
from typing import Any

_PREFIXES = {"subject": "sub-", "session": "ses-", "run": "run-"}
_ENTITIES = {"subject", "session", "task", "run"}
_SHARED = _ENTITIES | {f"{key}_id" for key in _ENTITIES} | {"space", "model", "outputs", "name"}
_FACTORS = {"scaling", "height", "mean_run_height", "invalid_voxels"}
_TARGET = _SHARED | _FACTORS | {
    "backend", "desc", "contrast_id", "level", "inputs", "cope", "local_cope", "roi_masks", "metrics",
}
_OUTPUT = {"root_ref", "path", "format", "extension", "pipeline_name"}
QC_ONLY = {"estimate", "baseline", "mask", "feat_dir", "design_con", "design_lcon", "shape", "affine",
           "usable", "qc_flags"}


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip() and value.isprintable()


def _path(spec: Any, *, mask: bool = False) -> bool:
    if not isinstance(spec, Mapping):
        if mask:
            return False
        spec = {"path": spec}
    keys = {"root_ref", "path", "pattern"} | ({"label"} if mask else set())
    if set(spec) - keys or ("path" in spec) == ("pattern" in spec):
        return False
    if "root_ref" in spec and not _text(spec["root_ref"]):
        return False
    path = spec.get("path", spec.get("pattern"))
    if not isinstance(path, (str, Path)) or not _text(str(path)):
        return False
    try:
        return all(
            name is None or (name.isidentifier() and not fmt and not conversion)
            for _, name, fmt, conversion in Formatter().parse(str(path))
        )
    except ValueError:
        return False


def validate_targets(
    common: Mapping[str, Any], targets: Sequence[Mapping[str, Any]], errors: list[str],
) -> None:
    shared = str(common.get("backend") or "").strip()
    methods = [str(t.get("backend") or "").strip() or shared for t in targets]
    native = [t for t, method in zip(targets, methods) if method == "native_psc"]
    if native or shared == "native_psc":
        if "backend" in common and (not _text(common["backend"]) or shared not in methods):
            errors.append("Remove the unused shared backend or assign it to a target.")
    for scope, method in zip((common, *targets), (None, *methods)):
        if method == "native_psc":
            continue
        inputs = scope.get("inputs")
        for block in (scope, *(inputs if isinstance(inputs, list) else [inputs])):
            if isinstance(block, Mapping) and (
                ({"estimate", "baseline"} | _FACTORS).intersection(block)
                or block.get("implementation") == "native_psc"
            ):
                errors.append("Supply native PSC measurements and scaling only on a native_psc target.")
                break
    if not native:
        return

    allowed = _SHARED | {"targets", "runtime", "provenance", "backend"}
    if len(native) < len(targets):
        allowed |= {"roi_set", "roi_set_ref"}
    if set(common) - allowed:
        errors.append("For native_psc share only entity, provenance and output settings at extraction_set level.")
    runtime = common.get("runtime", {})
    if isinstance(runtime, Mapping) and set(runtime) - {"existing_output"}:
        errors.append("Only runtime.existing_output applies to native_psc. Remove cleanup settings.")
    names = [str(t.get("name")).strip().casefold() for t in targets]
    if len(set(names)) != len(names):
        errors.append("Use a distinct name for each extraction target.")
    for scope in (common, *native):
        outputs = scope.get("outputs", {})
        if isinstance(outputs, Mapping):
            if set(outputs) - _OUTPUT:
                errors.append("Use native_psc outputs.root_ref, path, format or extension and pipeline_name only.")
            if re.search(r"[{}]", str(outputs.get("path", ""))):
                errors.append("Use a literal native_psc outputs.path without template placeholders.")

    for i, target in enumerate(targets):
        if methods[i] != "native_psc":
            continue
        try:
            _validate_target(common, target)
        except ValueError as exc:
            errors.append(f"extraction_set.targets[{i}] native_psc: {exc}")


def _validate_target(common: Mapping[str, Any], target: Mapping[str, Any]) -> None:
    if target.get("backend", "native_psc") != "native_psc" or set(target) - _TARGET:
        raise ValueError("Remove unsupported settings. Specify one measurement with explicit roi_masks.")
    for field in ("subject", "task", "space", "session", "run", "model"):
        names = (field, field + "_id") if field in _ENTITIES else (field,)
        supplied = [scope[k] for scope in (common, target) for k in names if k in scope]
        if not supplied and field in ("subject", "task", "space"):
            raise ValueError(f"Specify {field}.")
        if supplied and (len(supplied) != 1 or not _text(supplied[0])):
            raise ValueError(f"Declare one {field} as text at one level.")
        if supplied and field in _PREFIXES:
            prefix = _PREFIXES[field]
            if not re.fullmatch("[A-Za-z0-9]+", supplied[0].removeprefix(prefix)):
                raise ValueError(f"Use an alphanumeric {field} label with at most one {prefix} prefix.")
    if not _text(target.get("name")) or not _text(target.get("contrast_id")):
        raise ValueError("Supply a target name and printable contrast_id.")
    if target.get("level") not in ("run", "fixed_effects"):
        raise ValueError("Choose level run or fixed_effects.")
    if target["level"] == "fixed_effects" and any({"run", "run_id"}.intersection(s) for s in (common, target)):
        raise ValueError("Remove run from fixed_effects. Use a distinct target name and optional session or model.")
    if target.get("invalid_voxels", "fail") not in ("fail", "omit"):
        raise ValueError("Choose invalid_voxels fail or omit.")
    if target.get("metrics", ["mean_psc"]) != ["mean_psc"]:
        raise ValueError("Only mean_psc is measured.")
    inputs = target.get("inputs")
    if not isinstance(inputs, Mapping) or not all(_path(path) for path in inputs.values()):
        raise ValueError("Supply a single path or pattern per input.")
    if set(inputs) == {"feat_dir"}:
        if (_FACTORS - {"invalid_voxels"}).intersection(target):
            raise ValueError("Remove explicit scaling and heights when using FEAT.")
        for key in ("cope", "local_cope"):
            if key == "cope" or key in target:
                if type(target.get(key)) is not int or target[key] <= 0:
                    raise ValueError(f"Supply a positive integer {key}.")
        if target["level"] == "run" and target.get("local_cope", target["cope"]) != target["cope"]:
            raise ValueError("For a run, local_cope must equal cope.")
    elif set(inputs) == {"estimate", "baseline"}:
        scaling = target.get("scaling")
        if scaling not in ("signal", "height", "fixed_heights") or {"cope", "local_cope"}.intersection(target):
            raise ValueError("Specify scaling without FEAT selectors.")
        if scaling == "fixed_heights" and target["level"] != "fixed_effects":
            raise ValueError("fixed_heights requires fixed_effects.")
        for key, needed in (("height", scaling != "signal"), ("mean_run_height", scaling == "fixed_heights")):
            value = target.get(key)
            if not needed and key in target:
                raise ValueError(f"Remove {key} for this scaling.")
            if needed and not (
                type(value) is int and 0 < value <= 2**53
                or type(value) is float and math.isfinite(value) and value > 0
            ):
                raise ValueError(f"Supply a positive finite numeric {key}.")
    else:
        raise ValueError("Choose inputs.estimate and inputs.baseline or inputs.feat_dir.")

    masks = target.get("roi_masks")
    if not isinstance(masks, list) or not masks:
        raise ValueError("Supply a nonempty roi_masks list.")
    labels = set()
    for mask in masks:
        if not _path(mask, mask=True) or not _text(mask.get("label")) or not re.fullmatch("[A-Za-z0-9]+", mask["label"]):
            raise ValueError("Each ROI mask requires an alphanumeric label and one path or pattern.")
        label = mask["label"].casefold()
        if label in labels:
            raise ValueError("Choose distinct ROI mask labels.")
        labels.add(label)


class MissingInput(ValueError):
    """An absent, explicitly named operand encountered during planning."""

    def __init__(self, role: str, path: Path, target: str, label: str):
        super().__init__(f"Native PSC {target}/{label}: missing {role} at {path}. Check the input path.")
        self.role, self.path = role, path
        self.target, self.label = target, label


def input_paths(action: Any) -> dict[str, Path]:
    plan = action.metadata["psc"]
    roles = ("estimate", "baseline", "mask", "feat_dir", "design_con", "design_lcon")
    return {name: Path(plan[name]) for name in roles if plan.get(name)}


def row(action: Any) -> dict[str, Any]:
    """Keep paths and serialized grid metadata in the local QC table."""
    summary = action.result
    return {
        "target_name": action.target_name, "backend": action.backend, "roi_label": action.roi_label,
        **{key: value for key, value in action.metadata.items() if key != "psc"},
        **summary, "shape": json.dumps(summary["shape"]), "affine": json.dumps(summary["affine"]),
        "usable": summary["mean_psc"] is not None,
        "qc_flags": "omitted_invalid_voxels" if summary["status"] == "partial" else "pass",
    }
