"""Shared helpers for runtime-plan unit fan-out and execution."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Iterator, Mapping, Sequence
import unicodedata

from .config_values import _configuration_float, _unique_json_mapping


def managed_workflow_paths(workspace: Path, config: Mapping[str, Any]) -> tuple[Path, Path]:
    """Check Snakemake's parsed config against its independent --directory argument."""
    work = Path.cwd()
    manifest, output = work.parent / "run-manifest.yaml", work.parent / "outputs"
    for name, expected in (("run_manifest", manifest), ("run_output_root", output)):
        value = config.get(name)
        if work.name != "work" or not isinstance(value, str) or (workspace / value).resolve() != expected:
            raise ValueError(f"Check {name} and --directory. Use the paths from the same managed run.")
    return manifest, output


def load_runtime_plan(path: str | Path) -> dict[str, Any]:
    return _parse_runtime_plan(Path(path).read_bytes())


def runtime_plan_bytes(plan: Mapping[str, Any]) -> bytes:
    """Encode plan JSON as UTF-8 with ASCII escapes, input key order and a final newline.

    Use two-space indentation and reject nonfinite values. Full plan validation
    is the responsibility of the loader and execution entry points.
    """
    return (json.dumps(plan, indent=2, allow_nan=False) + "\n").encode()


_runtime_plan_bytes = runtime_plan_bytes


def _parse_runtime_plan(raw: bytes) -> dict[str, Any]:
    try:
        plan = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_json_mapping,
            parse_float=_configuration_float,
            parse_constant=_configuration_float,
        )
        _units_by_id(plan, require_generated=True)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid runtime plan. Rebuild the plan before running. {exc}") from exc
    return plan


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


def _process_only_steps(value: object) -> bool:
    return _is_sequence(value) and all(
        isinstance(step, Mapping) and not step.keys() - {"command", "env", "success_markers"}
        for step in value
    )


def _units_by_id(plan: Mapping[str, Any], *, require_generated: bool = False) -> dict[str, dict[str, Any]]:
    if not isinstance(plan, Mapping):
        raise ValueError("Runtime plan must be an object.")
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
    # In-memory selection also uses unmarked units before a plan has been built.
    if require_generated or plan.keys() - {"units"} or any(
        "marker_path" in unit or "step_count" in unit for unit in units
    ):
        _check_generated_plan(plan, indexed)
    elif any("steps" in unit for unit in units):
        for index, unit in enumerate(units):
            if unit.keys() - {"unit_id", "steps"} or not _process_only_steps(unit.get("steps")):
                raise ValueError(f"Runtime plan units[{index}] needs a complete plan or simple unmarked steps.")
            for position, step in enumerate(unit["steps"]):
                _checked_step(step, f"units[{index}].steps[{position}]")
    return indexed


def runtime_plan_units(plan: Mapping[str, Any], *, require_generated: bool = False) -> list[dict[str, Any]]:
    return list(_units_by_id(plan, require_generated=require_generated).values())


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


def iter_runtime_preview_steps(
    plan: Mapping[str, Any],
) -> Iterator[tuple[str, tuple[str, ...], dict[str, str] | None]]:
    """Yield checked field names, commands and explicit environment overrides.

    Check command and environment fields as each entry is requested, starting
    with optional preparation and then the top-level step sequence. Missing
    overrides yield None; explicit overrides are copied. Shell rendering and
    complete execution-plan validation belong to their respective callers.
    """
    prep = plan.get("container_prep")
    if prep is not None:
        yield _checked_step(prep, "container_prep")
    steps = plan.get("steps", ())
    if not _is_sequence(steps):
        raise ValueError("Runtime plan steps must be a sequence of objects.")
    for index, step in enumerate(steps):
        yield _checked_step(step, f"steps[{index}]")


def _same_value(left: Any, right: Any) -> bool:
    # Plain equality treats True, 1 and 1.0 as interchangeable, even inside lists.
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            isinstance(key, str) and _same_value(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(map(_same_value, left, right))
    if isinstance(left, float):
        return math.isfinite(left) and left == right
    return (left is None or isinstance(left, (str, int))) and left == right


def _plan_path(plan: Mapping[str, Any], field: str) -> Path:
    value = plan.get(field)
    if _process_text(value):
        path = Path(value)
        if path.is_absolute() and ".." not in path.parts and str(path) == value and not value.startswith("//"):
            return path
    raise ValueError(f"Runtime plan {field} needs an absolute path without aliases.")


def runtime_path_key(path: Path) -> Path:
    """Return a canonical caseless comparison key using filesystem spelling.

    Callers handle absolute path validation, platform aliases and filesystem
    identity separately from this lexical Unicode comparison.
    """
    # Unicode canonical caseless matching orders combining marks before case folding.
    spelling = os.fsdecode(os.fsencode(path))
    decomposed = unicodedata.normalize("NFD", spelling)
    return Path(unicodedata.normalize("NFD", decomposed.casefold()))


_comparison_path = runtime_path_key


def _check_plan_files(plan: Mapping[str, Any], marker_root: Path, units: Mapping[str, Any]) -> None:
    path, script = (_comparison_path(_plan_path(plan, field)) for field in ("plan_path", "command_script"))
    if path.is_relative_to(script) or script.is_relative_to(path):
        raise ValueError("Choose separate files for plan_path and command_script. Neither can contain the other.")

    root = _comparison_path(marker_root)
    for file in (path, script):
        if root.is_relative_to(file):
            raise ValueError("Runtime plan and command script cannot replace a marker directory.")
        if file.is_relative_to(root):
            # All markers are siblings. Only the first component can occupy a marker.
            name = file.relative_to(root).parts[0]
            if name == "_container-ready.txt" or any(name == f"{unit.casefold()}.txt" for unit in units):
                raise ValueError("Runtime plan and command script cannot use a marker as a file or directory.")


def _check_generated_plan(plan: Mapping[str, Any], units: dict[str, dict[str, Any]]) -> None:
    steps = plan.get("steps")
    if "units" not in plan or not isinstance(steps, list):
        raise ValueError("Runtime plan needs both steps and units.")
    tool = _validate_unit_id(plan.get("tool"), "tool")
    root = _plan_path(plan, "output_root") / "runtime-plan-markers" / tool
    if plan.get("unit_marker_root", str(root)) != str(root):
        raise ValueError("Runtime plan unit_marker_root must match output_root and tool.")
    _check_plan_files(plan, root, units)
    ready = str(root / "_container-ready.txt")
    prep = plan.get("container_prep")
    if prep is not None:
        _checked_step(prep, "container_prep")
        if prep.get("marker_path") != ready:
            raise ValueError("Runtime plan container_prep.marker_path must identify the preparation marker.")

    grouped = {name: [] for name in units}
    for index, step in enumerate(steps):
        field = f"steps[{index}]"
        _checked_step(step, field)
        name = _validate_unit_id(step.get("unit_id"), f"{field}.unit_id")
        if name not in grouped:
            raise ValueError(f"Runtime plan {field}.unit_id has no matching unit.")
        grouped[name].append(step)
    for index, (name, unit) in enumerate(units.items()):
        marker = str(root / f"{name}.txt")
        if unit.get("marker_path") != marker:
            raise ValueError(f"Runtime plan units[{index}].marker_path must be the dedicated marker for its unit.")
        expected = grouped[name]
        count = unit.get("step_count")
        if type(count) is not int or not expected or count != len(expected):
            raise ValueError(f"Runtime plan units[{index}].step_count must match its positive number of steps.")
        if not _same_value(expected, unit.get("steps")):
            raise ValueError(f"Runtime plan units[{index}].steps must match its top-level steps in order.")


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
    return _execute_steps(steps, cwd=cwd, container_prep=container_prep)


def _execute_steps(
    steps: Sequence[Mapping[str, Any]], *, cwd: str | Path, container_prep: Mapping[str, Any] | None = None,
    before_later_step: Callable[[Mapping[str, Any]], None] | None = None,
    after_step: Callable[[Mapping[str, Any]], None] | None = None,
) -> int:
    if not _is_sequence(steps):
        raise ValueError("Runtime plan steps must be a sequence of objects.")
    if not steps:
        return 1

    # Snapshot only explicit overrides. Inherit the process environment at each launch.
    checked = []
    if container_prep is not None:
        checked.append((container_prep, *_checked_step(container_prep, "container_prep")))
    for index, step in enumerate(steps):
        checked.append((step, *_checked_step(step, f"steps[{index}]")))

    directory = Path(cwd)
    for index, (step, field, command, overrides) in enumerate(checked):
        if index and before_later_step is not None:
            before_later_step(step)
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
        if after_step is not None:
            after_step(step)
    return 0


def execute_runtime_plan(plan: Mapping[str, Any], *, cwd: str | Path) -> int:
    """Run a generated plan or an in-memory sequence with optional preparation."""
    if not isinstance(plan, Mapping):
        raise ValueError("Runtime plan must be an object.")
    steps = plan.get("steps", [])
    if plan.keys() - {"steps", "container_prep"} or not _process_only_steps(steps):
        _units_by_id(plan, require_generated=True)
    return execute_runtime_plan_steps(steps, cwd=cwd, container_prep=plan.get("container_prep"))


def execute_runtime_plan_unit(plan: Mapping[str, Any], unit_id: str, *, cwd: str | Path) -> int:
    unit = find_runtime_plan_unit(plan, unit_id)
    return execute_runtime_plan_steps(unit.get("steps", []), cwd=cwd)


def write_runtime_plan_marker(
    path: str | Path,
    *,
    unit_id: str | None = None,
    step_count: int | None = None,
    unit_count: int | None = None,
    exclusive: bool = False,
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
    with marker_path.open("x" if exclusive else "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + ("\n" if lines else ""))
    return marker_path


def _prepare_runtime_container(plan: Mapping[str, Any], *, cwd: Path) -> int:
    """Keep the pipeline runners' prep-marker convention separate from direct execution."""
    prep = plan.get("container_prep")
    if prep is None:
        return 0
    if not _units_by_id(plan, require_generated=True):
        return 1
    marker = Path(prep["marker_path"])
    if marker.exists():
        return 0
    code = execute_runtime_plan_steps([prep], cwd=cwd)
    if code == 0:
        write_runtime_plan_marker(marker, step_count=1)
    return code
