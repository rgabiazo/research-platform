"""User-friendly FEAT model authoring helpers."""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
from typing import Any, Mapping

from .settings import finite_decimal


FSF_TEXT_RULE = "Use printable text without double quotes, backslashes, dollar signs or square brackets."


def run_patterns(root: str, suffix: str) -> list[str]:
    return [
        root + "/{subject_dir}/" + session + "func/{bids_base}_" + suffix
        for session in ("{session_dir}/", "")
    ]


def _bind_input_root(
    analysis: dict[str, Any], key: str, local: str | None, remote: str | None, changed: list[str],
) -> None:
    inputs = analysis["inputs"]
    config = inputs[key]
    ref = config.get("root_ref")
    if ref is not None and (not isinstance(ref, str) or not ref or ref.strip() != ref):
        raise ValueError(f"Check analysis.inputs.{key}.root_ref.")
    if ref and local is None and ("root" in config or "remote_root" in config):
        raise ValueError(
            f"Conflicting analysis.inputs.{key}.root_ref and inline root settings. "
            "Choose a local root explicitly before changing the remote directory."
        )
    if not ref and local is None:
        if not config.get("root"):
            flag = "events" if key == "evs" else "confounds"
            raise ValueError(f"Supply --{flag}-root before setting --remote-{flag}-root.")
        config["remote_root"] = remote
        return

    roots = analysis.setdefault("external_input_roots", {})
    if not isinstance(roots, dict):
        raise ValueError("Define analysis.external_input_roots as a mapping.")
    old = roots.get(ref, {}) if ref else {"local_root": config.get("root"), "remote_root": config.get("remote_root")}
    if not isinstance(old, dict) or (local is None and not old.get("local_root")):
        raise ValueError(f"Define analysis.external_input_roots.{ref}.local_root.")
    shared = ref and any(
        name != key and isinstance(item, dict) and item.get("root_ref") == ref
        for name, item in inputs.items()
    )
    if shared or not ref:
        preferred = "evs" if key == "evs" else "feat_confounds"
        ref = preferred if preferred not in roots else f"{key}_root"
        if ref in roots:
            raise ValueError(f"Choose a separate analysis.inputs.{key}.root_ref before changing this root.")

    # A destination belongs to the previous local path. Do not transfer it to another directory.
    if remote is None and local == old.get("local_root"):
        remote = old.get("remote_root")
    roots[ref] = {
        "sync_enabled": True, **old,
        "local_root": local if local is not None else old["local_root"],
        "remote_root": remote or "",
    }
    config.pop("root", None)
    config.pop("remote_root", None)
    config["root_ref"] = ref
    changed.append(f"analysis.external_input_roots.{ref}")


def configure_first_level_inputs(
    analysis: dict[str, Any], *, events_root: str | None = None, remote_events_root: str | None = None,
    confounds_root: str | None = None, remote_confounds_root: str | None = None,
    confounds_pattern: str | None = None,
) -> list[str]:
    """Keep each file pattern anchored to the input it describes."""
    # Editing uses the unexpanded document, including references shared by other inputs.
    roots = analysis.get("external_input_roots")
    names = list(roots) if isinstance(roots, dict) else []
    names.extend(item.get("root_ref") for item in analysis["inputs"].values() if isinstance(item, dict))
    if any(isinstance(name, str) and "${" in name for name in names):
        raise ValueError(
            "Use literal names for external_input_roots keys and all root_ref values before editing inputs. "
            "Place environment placeholders in local_root or remote_root instead."
        )
    changed = []
    for key, local, remote in (
        ("evs", events_root, remote_events_root),
        ("confounds", confounds_root, remote_confounds_root),
    ):
        pattern = confounds_pattern if key == "confounds" else None
        if local is None and remote is None and pattern is None:
            continue
        config = analysis["inputs"].setdefault(key, {})
        if not isinstance(config, dict):
            raise ValueError(f"Define analysis.inputs.{key} as a mapping.")
        if local is not None or remote is not None:
            _bind_input_root(analysis, key, local, remote, changed)
        anchor = "{input_root}" if config.get("root_ref") or config.get("root") else "{derivative_root}"
        if pattern is not None:
            config["patterns"] = (
                [pattern] if "{" in pattern or "/" in pattern else run_patterns(anchor, pattern.lstrip("_"))
            )
        elif local is not None:
            patterns = config.get("patterns")
            if patterns is None:
                suffix = "desc-{ev_name}_events.txt" if key == "evs" else "desc-confounds_noGSR.txt"
                patterns = run_patterns(anchor, suffix)
            if isinstance(patterns, str):
                patterns = [patterns]
            if not isinstance(patterns, list) or any(not isinstance(item, str) for item in patterns):
                raise ValueError(f"Check analysis.inputs.{key}.patterns.")
            alias = "{ev_root}/" if key == "evs" else "{confounds_root}/"
            config["patterns"] = [
                anchor + "/" + item.partition("/")[2] if item.startswith(("{derivative_root}/", alias)) else item
                for item in patterns
            ]
        if local is not None or pattern is not None:
            config["required"] = True
        changed.append(f"analysis.inputs.{key}")
    return changed


def init_model_document(
    *,
    name: str,
    options: Mapping[str, Any],
    template: str | None = None,
) -> dict[str, Any]:
    if template is not None:
        if any(options.values()):
            raise ValueError("Choose a model template or supply explicit EV and contrast options separately.")
        document = _template_document(name=name, template=template)
        if template == "blank":
            return document
    else:
        contrasts = options.get("contrasts", [])
        if not isinstance(contrasts, (list, tuple)):
            raise ValueError("model.contrasts requires a list of name:w1,w2,... specifications.")
        model = {
            "name": name,
            "ev_order": _cli_names("ev_order", options.get("ev_order")),
            "derivative_on": _cli_names("derivative_on", options.get("derivative_on")),
            "nonconvolved": _cli_names("nonconvolved", options.get("nonconvolved")),
            "contrasts": [_parse_contrast_spec(raw) for raw in contrasts],
        }
        document = {"model": model}
    require_valid_model(name, document["model"])
    return document


def interactive_init_model_document(
    *,
    name: str,
    template: str | None = None,
) -> dict[str, Any]:
    if template is not None:
        return init_model_document(name=name, options={}, template=template)

    try:
        ev_order = input("EV order (space- or comma-separated): ")
        derivative_on = input("Derivative-on EVs (optional): ").strip()
        nonconvolved = input("Nonconvolved EVs (optional): ").strip()
        contrasts = []
        print("Add one or more contrasts in the form name:w1,w2,...")
        while value := input("Contrast (leave blank when done): ").strip():
            contrasts.append(value)
    except EOFError as exc:
        raise ValueError("FEAT model input interrupted. Complete the prompts before saving.") from exc

    return init_model_document(
        name=name,
        options={
            "ev_order": ev_order,
            "derivative_on": derivative_on or [],
            "nonconvolved": nonconvolved or [],
            "contrasts": contrasts,
        },
    )


def is_fsf_literal(value: str) -> bool:
    # Double-quoted FSF fields still allow Tcl substitution.
    return bool(value) and value.isprintable() and not any(symbol in value for symbol in '"\\$[]')


def _valid_title(value: object) -> bool:
    return isinstance(value, str) and value == value.strip() and is_fsf_literal(value)


def _ev_names(model: Mapping[str, Any], field: str, errors: list[str]) -> list[str]:
    names = model.get(field, [])
    if not isinstance(names, list) or any(
        not _valid_title(name) or "," in name or " " in name for name in names
    ):
        errors.append(
            f"model.{field} must be a YAML list of individual EV names without spaces or commas. {FSF_TEXT_RULE}"
        )
        return []
    duplicates = _find_duplicates(names)
    if duplicates:
        errors.append(f"model.{field} contains duplicate EV names: {', '.join(duplicates)}.")
    return names


def validate_model_document(
    *,
    model_name: str,
    document: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    model = document.get("model") if isinstance(document, Mapping) else None
    if not isinstance(model, Mapping):
        return ["Model document must contain a top-level 'model' mapping."]

    declared_name = model.get("name")
    if (
        not isinstance(declared_name, str) or not declared_name or not declared_name.isprintable()
        or declared_name != declared_name.strip()
    ):
        errors.append("model.name must be a nonempty printable string without surrounding whitespace.")
    elif not isinstance(model_name, str) or not model_name:
        errors.append("model.name requires a matching nonempty string model_ref.")
    elif declared_name != model_name:
        errors.append(f"model.name {declared_name!r} must match the file name {model_name!r}.")

    ev_order = _ev_names(model, "ev_order", errors)
    if not ev_order:
        errors.append("model.ev_order must define at least one EV.")
    derivative_on = _ev_names(model, "derivative_on", errors)
    nonconvolved = _ev_names(model, "nonconvolved", errors)
    for field, names in (("derivative_on", derivative_on), ("nonconvolved", nonconvolved)):
        unknown = sorted(set(names).difference(ev_order))
        if unknown:
            errors.append(f"model.{field} contains EV names not present in model.ev_order: {', '.join(unknown)}.")

    overlap = sorted(set(derivative_on) & set(nonconvolved))
    if overlap:
        errors.append(
            "model.derivative_on and model.nonconvolved must not overlap: " + ", ".join(overlap) + "."
        )

    contrasts_payload = model.get("contrasts")
    if not isinstance(contrasts_payload, list) or not contrasts_payload:
        errors.append("model.contrasts must define at least one contrast.")
        return errors

    contrast_names: list[str] = []
    for index, contrast_payload in enumerate(contrasts_payload):
        label = f"model.contrasts[{index}]"
        if not isinstance(contrast_payload, Mapping):
            errors.append(f"{label} must contain a mapping.")
            continue
        contrast_name = contrast_payload.get("name")
        if not _valid_title(contrast_name):
            errors.append(f"{label}.name must be a nonempty string without outer spaces. {FSF_TEXT_RULE}")
        else:
            contrast_names.append(contrast_name)

        weights = contrast_payload.get("weights")
        if not isinstance(weights, list):
            errors.append(f"{label}.weights must contain a list of numeric values.")
            continue
        if ev_order and len(weights) != len(ev_order):
            errors.append(f"{label}.weights must contain exactly {len(ev_order)} values to match model.ev_order.")
        try:
            values = [_weight(f"{label}.weights[{i}]", raw) for i, raw in enumerate(weights)]
        except ValueError as exc:
            errors.append(str(exc))
        else:
            if not any(values):
                errors.append(f"{label}.weights must contain at least one nonzero value.")

    duplicate_contrasts = _find_duplicates(contrast_names)
    if duplicate_contrasts:
        errors.append(
            "model.contrasts contains duplicate contrast names: " + ", ".join(duplicate_contrasts) + "."
        )

    return errors


def require_valid_model(model_name: str, model: Mapping[str, Any]) -> None:
    errors = validate_model_document(model_name=model_name, document={"model": model})
    if errors:
        raise ValueError(" ".join(errors))


def summarize_model_document(
    *,
    model_name: str,
    document: Mapping[str, Any],
) -> str:
    model = document.get("model")
    if not isinstance(model, Mapping):
        return f"FEAT first-level model: {model_name}\nInvalid document: missing top-level model mapping."

    errors = validate_model_document(model_name=model_name, document=document)
    ev_order = _ev_names(model, "ev_order", [])
    derivative_on = _ev_names(model, "derivative_on", [])
    nonconvolved = _ev_names(model, "nonconvolved", [])
    contrasts = model.get("contrasts")
    contrast_names = [
        item["name"] for item in contrasts if isinstance(item, Mapping) and _valid_title(item.get("name"))
    ] if isinstance(contrasts, list) else []

    lines = [
        f"FEAT first-level model: {model_name}",
        f"EV order ({len(ev_order)}): {', '.join(ev_order) if ev_order else '<none>'}",
        f"Derivative-on ({len(derivative_on)}): {', '.join(derivative_on) if derivative_on else '<none>'}",
        f"Nonconvolved ({len(nonconvolved)}): {', '.join(nonconvolved) if nonconvolved else '<none>'}",
        f"Contrasts ({len(contrast_names)}): {', '.join(contrast_names) if contrast_names else '<none>'}",
    ]
    if errors:
        lines.append(f"Validation issues: {len(errors)}")
    return "\n".join(lines)


def rename_model_document(
    *,
    new_name: str,
    document: Mapping[str, Any],
) -> dict[str, Any]:
    updated = deepcopy(dict(document))
    model = updated.get("model")
    if not isinstance(model, dict):
        model = {}
        updated["model"] = model
    model["name"] = new_name
    return updated


def _template_document(*, name: str, template: str) -> dict[str, Any]:
    if template == "blank":
        return {
            "model": {
                "name": name,
                "ev_order": [],
                "derivative_on": [],
                "nonconvolved": [],
                "contrasts": [],
            }
        }
    if template == "basic":
        return {
            "model": {
                "name": name,
                "ev_order": ["condition_a", "condition_b"],
                "derivative_on": ["condition_a", "condition_b"],
                "nonconvolved": [],
                "contrasts": [
                    {
                        "name": "condition_a_gt_condition_b",
                        "weights": [1, -1],
                    }
                ],
            }
        }
    raise ValueError(f"Unsupported FEAT model template: {template!r}.")


def _weight(field: str, value: object) -> float:
    number = finite_decimal(field, value)
    if isinstance(value, int) or (isinstance(value, str) and value.lstrip("+-").isdigit()):
        if Decimal(value) != number:
            raise ValueError(f"{field} is an integer that cannot be represented exactly as a FEAT weight.")
    return number


def _parse_contrast_spec(value: str) -> dict[str, Any]:
    if not isinstance(value, str) or ":" not in value:
        raise ValueError("Contrast values must use the form name:w1,w2,...")
    name, _, weights = value.partition(":")
    return {
        "name": name.strip(" "),
        "weights": [
            _weight(f"contrast {name!r} weight {i}", token.strip()) for i, token in enumerate(weights.split(","), 1)
        ],
    }


def _cli_names(field: str, value: Any) -> list[str]:
    if value is None:
        return []
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, (list, tuple)) or any(not isinstance(item, str) or not item.strip() for item in items):
        raise ValueError(f"model.{field} requires nonempty EV names.")
    if any(not item.isprintable() for item in items):
        raise ValueError(f"model.{field} contains nonprintable text. {FSF_TEXT_RULE}")
    if not items:
        return []
    groups = " ".join(items).split(",")
    if any(not group.strip() for group in groups):
        raise ValueError(f"model.{field} contains an empty EV name.")
    return [name for group in groups for name in group.split()]


def _find_duplicates(values: list[str]) -> list[str]:
    duplicates: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)
    return duplicates
