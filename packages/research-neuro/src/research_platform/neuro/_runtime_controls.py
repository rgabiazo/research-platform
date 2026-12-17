"""Write reviewed runtime controls without replacing existing files."""

from __future__ import annotations

from contextlib import ExitStack, suppress
import json
import os
from pathlib import Path
import re
import shlex
import stat
import tempfile
from typing import Any, Iterable, Mapping

from research_platform.core.runtime_plan import _checked_step, _is_sequence

from ._runtime_files import output_path, reserve_targets, runtime_directory


def _preview(plan: Mapping[str, Any], tool: str) -> bytes:
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    prep = plan.get("container_prep")
    if isinstance(prep, Mapping) and prep.get("command"):
        lines.append(shlex.join(map(str, prep["command"])))
    for step in plan.get("steps", ()):
        prefix = ""
        if tool == "feat" and step.get("env"):
            prefix = "env " + " ".join(
                f"{name}={shlex.quote(str(value))}" for name, value in sorted(step["env"].items())
            ) + " "
        lines.append(prefix + shlex.join(map(str, step["command"])))
    if len(lines) == 3:
        label = {"feat": "FEAT runs", "deepprep": "DeepPrep units", "fmripost_aroma": "derivative-backed runs"}
        lines.extend([f"printf 'No {label[tool]} were selected.\\n' >&2", "exit 1"])
    return ("\n".join(lines) + "\n").encode()


def _json(plan: Mapping[str, Any]) -> bytes:
    return (json.dumps(plan, indent=2) + "\n").encode()


def _matches(path: Path, data: bytes, mode: int) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    required = mode & 0o500
    if (
        not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & required != required
        or info.st_size != len(data) or path.read_bytes() != data
    ):
        raise ValueError(
            f"Choose a fresh runtime control path: {path}. Reuse requires identical readable files "
            "and an owner-executable command script."
        )
    return True


def pending_controls(plan: Mapping[str, Any]) -> dict[Path, tuple[bytes, int]]:
    """Called after the builder has reserved both paths against every input and output."""
    script = Path(plan["command_script"])
    path = Path(plan["plan_path"])
    controls = {script: (_preview(plan, plan["tool"]), 0o700), path: (_json(plan), 0o600)}
    present = [_matches(dest, *content) for dest, content in controls.items()]
    if all(present):
        return {}
    if any(present):
        raise ValueError("Incomplete runtime controls. Choose a fresh plan and command script together.")
    return controls


def publish_files(pending: Mapping[Path, tuple[bytes, int]]) -> None:
    """Stage beside each destination and link in order, JSON plan last."""
    with ExitStack() as stack:
        scratch = {}
        staged = {}
        for path, (data, mode) in pending.items():
            if path.parent not in scratch:
                parent = runtime_directory(path.parent)
                parent.mkdir(parents=True, exist_ok=True)
                scratch[path.parent] = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=parent)))
            source = scratch[path.parent] / path.name
            source.write_bytes(data)
            source.chmod(mode)
            staged[path] = source
        try:
            for path, source in staged.items():
                os.link(source, path)
            for path, source in staged.items():
                if not os.path.samestat(source.lstat(), path.lstat()):
                    raise ValueError(f"File changed during publication: {path}. Use a fresh run.")
        except BaseException:
            # An interruption may happen just after link(), before it returns.
            for path, source in reversed(staged.items()):
                with suppress(FileNotFoundError):
                    if os.path.samestat(source.lstat(), path.lstat()):
                        path.unlink()
            raise


def _check_direct_paths(plan: Mapping[str, Any], controls: Iterable[Path]) -> None:
    """Direct calls can protect only the roles present in the supplied plan."""
    roots = ("output_root", "output_data_root", "work_root", "templateflow_home", "raw_bids_root", "derivative_root")
    directories = {plan[k] for k in roots if plan.get(k)}
    protected = {
        plan.get("fs_license_file"), plan.get("batch_path"), (plan.get("container_prep") or {}).get("marker_path"),
    }
    if plan.get("unit_marker_root"):
        protected.add(Path(plan["unit_marker_root"]) / "_container-ready.txt")
    steps = list(plan.get("steps", ()))
    for unit in plan.get("units", ()):
        steps.extend(unit.get("steps", ()))
        if unit.get("marker_path"):
            marker = Path(unit["marker_path"])
            protected.update((marker, marker.with_name("_container-ready.txt")))
    for step in steps:
        protected.update(step.get(k) for k in ("bold_path", "confounds_path", "fsf_path", "bids_filter_file"))
        protected.update(step.get("ev_paths_by_name", {}).values())
        for paths in step.get("inputs", {}).values():
            protected.update(paths if isinstance(paths, (list, tuple)) else [paths])
        protected.update(meta["path"] for meta in step.get("timing", {}).get("metadata", ()))
        protected.update(run["source_file"] for run in step.get("matched_runs", ()))
        if step.get("work_dir"):
            directories.add(step["work_dir"])
        if step.get("output_dir"):
            root = Path(step["output_dir"])
            if "fsf_path" in step or plan.get("tool") == "feat":
                protected.add(root)
            else:
                directories.add(root)
                protected.update(root / name for name in step.get("expected_products", ()))
    reserved = reserve_targets(files=controls, results=[], roots=directories)
    reserved.check_inputs(Path(path) for path in protected if path)


def _write_one(plan: Mapping[str, Any], field: str, destination: str | Path, data: bytes, mode: int) -> Path:
    target = output_path(destination)
    paths = {name: output_path(plan[name]) for name in ("plan_path", "command_script") if name in plan}
    if paths.setdefault(field, target) != target:
        raise ValueError(f"Use the declared {field} destination: {paths[field]}.")
    _check_direct_paths(plan, paths.values())
    if not _matches(target, data, mode):
        publish_files({target: (data, mode)})
    return Path(destination)


def write_runtime_plan(plan: Mapping[str, Any], plan_path: str | Path) -> Path:
    return _write_one(plan, "plan_path", plan_path, _json(plan), 0o600)


def write_preview(plan: Mapping[str, Any], command_script_path: str | Path, tool: str) -> Path:
    # Direct calls can omit generated unit IDs but still need valid process arguments.
    if plan.get("container_prep") is not None:
        _checked_step(plan["container_prep"], "container_prep")
    steps = plan.get("steps", ())
    if not _is_sequence(steps):
        raise ValueError("Runtime plan steps must be a sequence of objects.")
    for index, step in enumerate(steps):
        _, _, env = _checked_step(step, f"steps[{index}]")
        if tool == "feat" and env and any(not re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*", key) for key in env):
            raise ValueError(f"Use shell variable names for FEAT steps[{index}].env.")
    return _write_one(plan, "command_script", command_script_path, _preview(plan, tool), 0o700)
