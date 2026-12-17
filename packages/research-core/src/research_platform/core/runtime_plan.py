"""Shared helpers for runtime-plan unit fan-out and execution."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping, Sequence


def load_runtime_plan(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _is_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _validate_unit_id(value: object, field: str = "unit_id") -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.+][A-Za-z0-9_.+-]*", value):
        raise ValueError(
            f"Runtime plan {field} must contain only ASCII letters, digits, '.', '_', '+' and '-' "
            "and cannot start with '-'."
        )
    if value.casefold() in {".", "..", "_container-ready"}:
        raise ValueError(f"Runtime plan {field} uses a reserved name.")
    return value


def _units_by_id(plan: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    units = plan.get("units", [])
    if not _is_sequence(units):
        raise ValueError("Runtime plan units must be a sequence of objects.")
    indexed = {}
    marker_indices = {}
    for index, unit in enumerate(units):
        if not isinstance(unit, dict):
            raise ValueError(f"Runtime plan units[{index}] must be an object.")
        field = f"units[{index}].unit_id"
        unit_id = _validate_unit_id(unit.get("unit_id"), field)
        marker = unit_id.casefold()
        if marker in marker_indices:
            raise ValueError(
                f"Runtime plan {field} duplicates units[{marker_indices[marker]}].unit_id "
                "when comparing marker names without regard to case."
            )
        marker_indices[marker] = index
        indexed[unit_id] = unit
    return indexed


def runtime_plan_units(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    return list(_units_by_id(plan).values())


def runtime_plan_unit_ids(plan: Mapping[str, Any]) -> list[str]:
    return list(_units_by_id(plan))


def find_runtime_plan_unit(plan: Mapping[str, Any], unit_id: str) -> dict[str, Any]:
    _validate_unit_id(unit_id)
    units = _units_by_id(plan)
    if unit_id not in units:
        raise KeyError(f"Runtime plan does not define unit_id={unit_id!r}.")
    return units[unit_id]


def _process_text(value: object) -> bool:
    if not isinstance(value, str) or "\0" in value:
        return False
    try:
        os.fsencode(value)
    except UnicodeError:
        return False
    return True


def _checked_step(step: object, field: str) -> tuple[str, tuple[str, ...], dict[str, str] | None]:
    if not isinstance(step, Mapping):
        raise ValueError(f"Runtime plan {field} must be an object.")
    raw = step.get("command")
    command = tuple(raw) if _is_sequence(raw) else ()
    if not command or not all(map(_process_text, command)) or not command[0].strip():
        raise ValueError(
            f"Runtime plan {field}.command needs system-encodable strings without null bytes, "
            "starting with a nonblank executable."
        )
    if "env" not in step:
        return field, command, None
    environment = step["env"]
    if not isinstance(environment, Mapping):
        raise ValueError(f"Runtime plan {field}.env must map environment names to strings.")
    overrides = dict(environment)
    for key, value in overrides.items():
        if not _process_text(key) or not key or "=" in key:
            raise ValueError(f"Runtime plan {field}.env needs encodable, nonempty names without '=' or null bytes.")
        if not _process_text(value):
            raise ValueError(f"Runtime plan {field}.env values must be encodable strings without null bytes.")
    return field, command, overrides


def _matches_text(actual: object, expected: str) -> bool:
    return type(actual) is type(expected) and actual == expected


def _matches_command(actual: object, expected: tuple[str, ...]) -> bool:
    return (
        isinstance(actual, (list, tuple))
        and len(actual) == len(expected)
        and all(map(_matches_text, actual, expected))
    )


def execute_runtime_plan_steps(
    steps: Sequence[Mapping[str, Any]], *, cwd: str | Path, container_prep: Mapping[str, Any] | None = None,
) -> int:
    if not _is_sequence(steps):
        raise ValueError("Runtime plan steps must be a sequence of objects.")
    if not steps:
        return 1

    # Snapshot only explicit overrides. Inherit the process environment at each launch.
    checked = []
    if container_prep is not None:
        checked.append(_checked_step(container_prep, "container_prep"))
    for index, step in enumerate(steps):
        checked.append(_checked_step(step, f"steps[{index}]"))

    directory = Path(cwd)
    for field, command, overrides in checked:
        env = {**os.environ, **overrides} if overrides is not None else None
        issued = list(command)
        try:
            completed = subprocess.run(issued, cwd=directory, check=False, env=env)
        except (OSError, ValueError, OverflowError) as exc:
            print(
                f"Runtime plan {field} failed to launch ({type(exc).__name__}). "
                "Check the executable, working directory and permissions.", file=sys.stderr,
            )
            return 1
        args = getattr(completed, "args", None)
        code = getattr(completed, "returncode", None)
        if not _matches_command(issued, command) or (args is not issued and not _matches_command(args, command)):
            print(f"Runtime plan {field} has missing or mismatched process arguments.", file=sys.stderr)
            return 1
        if overrides and any(not _matches_text(env.get(key), value) for key, value in overrides.items()):
            print(f"Runtime plan {field} has missing or mismatched environment overrides.", file=sys.stderr)
            return 1
        if type(code) is not int:
            print(f"Runtime plan {field} has no integer process status.", file=sys.stderr)
            return 1
        if not -255 <= code <= 255:
            print(f"Runtime plan {field} returned status {code} outside the shell exit range.", file=sys.stderr)
            return 1
        if code:
            return code
    return 0


def execute_runtime_plan_unit(plan: Mapping[str, Any], unit_id: str, *, cwd: str | Path) -> int:
    unit = find_runtime_plan_unit(plan, unit_id)
    return execute_runtime_plan_steps(unit.get("steps", []), cwd=cwd)


def write_runtime_plan_marker(
    path: str | Path,
    *,
    unit_id: str | None = None,
    step_count: int | None = None,
    unit_count: int | None = None,
) -> Path:
    marker_path = Path(path)
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if unit_id is not None:
        lines.append(f"unit_id={unit_id}")
    if step_count is not None:
        lines.append(f"steps={step_count}")
    if unit_count is not None:
        lines.append(f"units={unit_count}")
    marker_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return marker_path


def _prepare_runtime_container(plan: Mapping[str, Any], *, cwd: Path) -> int:
    """Keep the pipeline runners' prep-marker convention separate from direct execution."""
    prep = plan.get("container_prep")
    if prep is None:
        return 0
    if not isinstance(prep, Mapping):
        raise ValueError("Runtime plan container_prep must be an object.")
    path = prep.get("marker_path")
    marker = str(path).strip() if path is not None else ""
    if marker and Path(marker).exists():
        return 0
    code = execute_runtime_plan_steps([prep], cwd=cwd)
    if code == 0 and marker:
        write_runtime_plan_marker(marker, step_count=1)
    return code
