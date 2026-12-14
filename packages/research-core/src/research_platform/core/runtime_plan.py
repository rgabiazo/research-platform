"""Shared helpers for runtime-plan unit fan-out and execution."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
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


def execute_runtime_plan_steps(steps: Sequence[Mapping[str, Any]], *, cwd: str | Path) -> int:
    if not _is_sequence(steps):
        raise ValueError("Runtime plan steps must be a sequence of objects.")
    for index, step in enumerate(steps):
        command = step.get("command") if isinstance(step, Mapping) else None
        if (
            not _is_sequence(command)
            or not command
            or any(not isinstance(arg, str) or "\0" in arg for arg in command)
            or not command[0].strip()
        ):
            raise ValueError(
                f"Runtime plan steps[{index}].command must be a sequence of strings "
                "without null bytes, starting with a nonblank executable."
            )
        if "env" in step:
            _validate_step_environment(step["env"], index)

    for step in steps:
        env = {**os.environ, **step["env"]} if "env" in step else None
        completed = subprocess.run(step["command"], cwd=Path(cwd), check=False, env=env)
        if completed.returncode != 0:
            return completed.returncode
    return 0 if steps else 1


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


def _validate_step_environment(environment: object, index: int) -> None:
    field = f"Runtime plan steps[{index}].env"
    if not isinstance(environment, Mapping):
        raise ValueError(f"{field} must be a mapping of environment names to strings.")
    for key, value in environment.items():
        if not isinstance(key, str) or not key or "=" in key or "\0" in key:
            raise ValueError(f"{field} names must be nonempty strings without '=' or null bytes.")
        if not isinstance(value, str) or "\0" in value:
            raise ValueError(f"{field} values must be strings without null bytes.")
