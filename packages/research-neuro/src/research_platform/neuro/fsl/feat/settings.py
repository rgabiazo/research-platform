"""First-level FEAT design settings shared by authoring and rendering."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping


_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def nonzero_significand(token: str) -> bool:
    return token not in ("0", "0.0") and bool(re.search("[1-9]", token.lower().partition("e")[0]))


def finite_decimal(key: str, value: object) -> float:
    message = f"FEAT {key} must be a finite decimal number."
    if isinstance(value, str):
        if not _DECIMAL.fullmatch(value):
            raise ValueError(message)
    elif not isinstance(value, (float, int)) or isinstance(value, bool):
        raise ValueError(message)
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if number == 0 and isinstance(value, str) and nonzero_significand(value):
        raise ValueError(f"FEAT {key} is too small to represent without rounding to zero.")
    if not math.isfinite(number):
        raise ValueError(message)
    return number


def _number(key: str, value: object, *, zero: bool = False) -> float:
    number = finite_decimal(key, value)
    if number < 0 or (not zero and number == 0):
        domain = "nonnegative" if zero else "positive"
        raise ValueError(f"FEAT {key} must be a finite {domain} decimal number.")
    return number


def _integer(key: str, value: object) -> int:
    if isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+", value):
        value = int(value)
    if type(value) is not int or value < 0:
        raise ValueError(f"FEAT {key} must be a nonnegative integer.")
    return value


def empty_ev_policy(validation: Mapping[str, Any]) -> str:
    if not isinstance(validation, Mapping):
        raise ValueError("FEAT first_level.validation must be a mapping.")
    policy = validation.get("empty_ev_policy", "fail")
    if policy not in ("as_zero", "fail"):
        raise ValueError("FEAT validation.empty_ev_policy must be 'as_zero' or 'fail'.")
    return policy


def design_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(settings, Mapping):
        raise ValueError("FEAT first_level.settings must be a mapping.")
    tr = settings.get("tr")
    if isinstance(tr, str):
        raise ValueError("FEAT tr must be an unquoted number of seconds or null for inference.")
    widths = {_number(key, settings[key], zero=True) for key in ("smooth_mm", "smooth") if key in settings}
    if len(widths) > 1:
        raise ValueError("Conflicting FEAT smooth and smooth_mm. Specify one smoothing width in mm.")
    mode = _integer("slice_timing", settings.get("slice_timing", 0))
    if mode not in (0, 1, 2, 5):
        raise ValueError("FEAT slice_timing must be 0, 1, 2 or 5. Modes 3 and 4 require an unsupported file.")
    result = {
        "tr": None if tr is None else _number("tr", tr),
        "hpf": _number("hpf", settings.get("hpf", 100.0)),
        "smooth_mm": next(iter(widths), 5.0),
        "delete_vols": _integer("delete_vols", settings.get("delete_vols", 0)),
        "slice_timing": mode,
    }
    for key, default in (("norm", 1), ("prewhiten", 1), ("bet", 0), ("mc", 0)):
        value = settings.get(key, default)
        flag = int(value) if isinstance(value, bool) else _integer(key, value)
        if flag not in (0, 1):
            raise ValueError(f"FEAT {key} requires 0 or 1.")
        result[key] = flag
    return result


def validate_volume_count(npts: int, delete_vols: int) -> None:
    if type(npts) is not int or npts - delete_vols < 2:
        raise ValueError(f"FEAT delete_vols={delete_vols} must leave at least two of {npts} volumes.")


def validate_design_tr(tr: float, override: float | None) -> None:
    if isinstance(tr, str):
        raise ValueError("FEAT requires a numeric TR in seconds.")
    seconds = _number("tr", tr)
    if override is not None and seconds != override:
        raise ValueError("The design TR disagrees with the configured FEAT tr override.")


def update_design_settings(settings: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """Validate the final document while keeping unrelated values and absent defaults intact."""
    merged = settings | changes
    if "smooth_mm" in changes:
        merged.pop("smooth", None)
    if "tr" in changes:
        merged["tr"] = _number("tr", changes["tr"])
    parsed = design_settings(merged)
    return merged | {key: parsed[key] for key in changes}
