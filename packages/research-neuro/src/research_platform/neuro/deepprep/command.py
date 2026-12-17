"""Runtime-plan assembly helpers for DeepPrep."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shlex
import stat
import sys
from typing import Any, Mapping, Sequence

from research_platform.core.bids_batches import read_runtime_table
from research_platform.core.config import resolve_env_value

from .scope import option_enabled, resolve_scope, runtime_units as _runtime_units_from_rows
from .selection import inventory

DEFAULT_IMAGE = "docker://pbfslab/deepprep:25.1.0"
DEFAULT_LOCAL_BACKEND = "docker"
DEFAULT_HPC_BACKEND = "apptainer"
DEFAULT_APPTAINER_PULL_MODE = "if_missing"
DEFAULT_APPTAINER_IMAGE_ROOT = "${RP_REMOTE_CONTAINER_ROOT:-$SCRATCH/containers/deepprep}"
DEFAULT_APPTAINER_IMAGE_NAME = "deepprep_25.1.0.sif"
DEFAULT_NEXTFLOW_VERSION = "24.10.3"
DEFAULT_NEXTFLOW_HOST_HOME = "${RP_DEEPPREP_NEXTFLOW_HOME:-$SCRATCH/deepprep/nextflow}"
DEFAULT_NEXTFLOW_CONTAINER_HOME = "/output/WorkDir/nextflow"
_SUPPORTED_BACKENDS = {"docker", "apptainer", "singularity"}
_BOOLEAN_FLAGS = (
    "anat_only",
    "bold_only",
    "bold_sdc",
    "bold_confounds",
    "bold_cifti",
    "ignore_error",
    "resume",
)
_THREAD_ENVIRONMENT = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "1",
}


def build_runtime_plan(
    *,
    manifest: Mapping[str, Any],
    workspace_root: str | Path,
    plan_path: str | Path,
    command_script_path: str | Path,
) -> dict[str, Any]:
    workspace_root_path = Path(workspace_root).resolve()
    tool = manifest.get("tool", {})
    if not isinstance(tool, Mapping):
        raise ValueError("DeepPrep tool must be a mapping.")
    options = tool.get("options", {})
    batch_path = Path(workspace_root) / manifest["batch"]["path"]
    batch = read_runtime_table(batch_path, manifest["batch"], compact=compact_batch_columns(options))
    scope = resolve_scope(options, manifest.get("selection", {}), filters=manifest["batch"].get("filters"))
    if "scope" in tool and tool["scope"] != scope.description:
        raise ValueError("The requested DeepPrep scope changed. Regenerate the plan.")
    units = _runtime_units_from_rows(list(batch.rows), scope=scope, output=tool.get("output", {}))
    resolved_tool_options = _normalize_tool_options(options)
    execution = manifest["execution"]
    output_root = _directory(workspace_root_path / execution["output_dir"])
    work_root = _directory(workspace_root_path / execution["work_dir"])
    raw_bids_root = _resolve_manifest_path(workspace_root_path, manifest["dataset"]["root"])
    data_name = output_data_name(tool.get("runtime_metadata", {}))
    output_data_root = _directory(output_root / data_name)
    unit_marker_root = _directory(output_root / "runtime-plan-markers" / "deepprep")
    plan_path_obj = Path(plan_path).resolve()
    command_script_path_obj = Path(command_script_path).resolve()
    _check_roles(raw_bids_root, output_root, work_root)
    inputs = inventory(raw_bids_root, scope, units=units)
    fs_license_file = _resolve_fs_license_file(manifest=manifest, workspace_root=workspace_root_path)
    runtime_resources = _resolve_runtime_resources(manifest.get("resources"))
    runtime_backend = _resolve_runtime_backend(manifest)
    container_prep = _build_container_prep_step(
        backend=runtime_backend["backend"],
        image_reference=runtime_backend["image"],
        pull_mode=runtime_backend["pull_mode"],
        image_root=runtime_backend["image_root"],
        image_name=runtime_backend["image_name"],
        marker_root=unit_marker_root,
    )
    execution_image = runtime_backend["image"]
    execution_pull_mode = runtime_backend["pull_mode"]
    execution_image_root = runtime_backend["image_root"]
    execution_image_name = runtime_backend["image_name"]
    if container_prep is not None:
        execution_image = str(container_prep["runtime_image"])
        execution_pull_mode = "never"

    steps: list[dict[str, Any]] = []
    directories = [unit_marker_root]
    for unit in units:
        unit_id = unit["unit_id"]
        unit_output_root = _directory(output_data_root / unit_id)
        unit_work_root = _directory(work_root / unit_id)
        key = (unit["subject_label"], unit["task_label"] or "")
        files = inputs.get(key)
        if not files:
            required = "T1w" if scope.anat_only else "BOLD"
            raise ValueError(f"Missing DeepPrep {required} .nii.gz inputs for {key} under {raw_bids_root}. Rediscover.")
        if scope.bold_only:
            files["recon"] = _recon_files(unit_output_root, key[0])
        directories.append(unit_work_root)
        scratch = _directory(unit_output_root / "WorkDir")
        for child in ("home", "nextflow", "nextflow-work", "tmp"):
            directories.append(_directory(scratch / child))
        env = _build_deepprep_environment(
            threads=runtime_resources["cpus"],
            runtime_environment=runtime_backend["environment"],
            set_home_env=runtime_backend["backend"] == "docker",
            nextflow=runtime_backend["nextflow"],
        )
        command = _build_container_command(
            backend=runtime_backend["backend"],
            image_reference=execution_image,
            env=env,
            raw_bids_root=raw_bids_root,
            output_root=unit_output_root,
            fs_license_file=fs_license_file,
            subject_label=unit["subject_label"],
            task_label=unit["task_label"],
            tool_options=resolved_tool_options,
            resources=runtime_resources,
            pull_mode=execution_pull_mode,
            image_root=execution_image_root,
            image_name=execution_image_name,
            nextflow=runtime_backend["nextflow"],
        )
        steps.append(
            {
                "unit_id": unit_id,
                "inputs": {role: [str(p) for p in paths] for role, paths in files.items() if paths},
                "subject_id": f"sub-{unit['subject_label']}",
                "session_id": "",
                "task_id": f"task-{unit['task_label']}" if unit.get("task_label") else "",
                "run_id": "",
                "row_count": len(unit["rows"]),
                "rows": unit["rows"],
                "output_dir": str(unit_output_root),
                "work_dir": str(unit_work_root),
                "env": env,
                "command": command,
            }
        )

    units = _build_plan_units(steps, marker_root=unit_marker_root)
    markers = [unit["marker_path"] for unit in units]
    if container_prep:
        markers.append(container_prep["marker_path"])
    for path in map(Path, markers):
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
            raise ValueError(f"Use a regular, unlinked DeepPrep marker: {path}")
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    plan = {
        "tool": "deepprep",
        "scope": scope.description,
        "backend": runtime_backend["backend"],
        "image": {
            "reference": runtime_backend["image"],
            "runtime_image": str(container_prep["runtime_image"]) if container_prep else runtime_backend["image"],
            "pull_mode": runtime_backend["pull_mode"],
            "image_root": runtime_backend["image_root"],
            "image_name": runtime_backend["image_name"],
        },
        "container_prep": container_prep,
        "raw_bids_root": str(raw_bids_root),
        "fs_license_file": str(fs_license_file),
        "output_root": str(output_root),
        "output_data_root": str(output_data_root),
        "work_root": str(work_root),
        "plan_path": str(plan_path_obj),
        "command_script": str(command_script_path_obj),
        "unit_marker_root": str(unit_marker_root),
        "resources": runtime_resources,
        "nextflow": runtime_backend["nextflow"],
        "tool_options": resolved_tool_options,
        "steps": steps,
        "units": units,
        "skipped_rows": [],
    }
    write_runtime_plan(plan, plan_path_obj)
    write_command_script(plan, command_script_path_obj)
    return plan


def write_runtime_plan(plan: Mapping[str, Any], plan_path: str | Path) -> Path:
    path = Path(plan_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return path


def write_command_script(plan: Mapping[str, Any], command_script_path: str | Path) -> Path:
    path = Path(command_script_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    container_prep = plan.get("container_prep")
    if isinstance(container_prep, Mapping):
        prep_command = container_prep.get("command")
        if isinstance(prep_command, Sequence) and not isinstance(prep_command, (str, bytes)):
            lines.append(" ".join(shlex.quote(str(part)) for part in prep_command))
    for step in plan.get("steps", []):
        command = step.get("command", []) if isinstance(step, Mapping) else []
        if isinstance(command, Sequence) and not isinstance(command, (str, bytes)):
            lines.append(" ".join(shlex.quote(str(part)) for part in command))
    if len(lines) == 3:
        lines.append("printf 'No DeepPrep units were selected.\\n' >&2")
        lines.append("exit 1")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _resolve_manifest_path(workspace_root: Path, value: Any) -> Path:
    candidate = Path(str(value))
    if candidate.is_absolute():
        return candidate.resolve()
    return (workspace_root / candidate).resolve()


def compact_batch_columns(tool_options: Mapping[str, Any]) -> tuple[str, ...]:
    if not isinstance(tool_options, Mapping):
        raise ValueError("DeepPrep tool_options must be a mapping.")
    if option_enabled(tool_options.get("anat_only")):
        if option_enabled(tool_options.get("bold_only")):
            raise ValueError("DeepPrep anat_only and bold_only cannot both be true.")
        return ("subject_id",)
    return ("subject_id", "task_id")


def _resolve_fs_license_file(*, manifest: Mapping[str, Any], workspace_root: Path) -> Path:
    tool_inputs = manifest.get("tool", {}).get("inputs", {})
    if not isinstance(tool_inputs, Mapping):
        raise ValueError("DeepPrep requires tool.inputs.fs_license_file.")
    mode = str(manifest.get("execution", {}).get("mode", "local")).strip()
    raw_value = tool_inputs.get("remote_fs_license_file") if mode == "slurm" else tool_inputs.get("fs_license_file")
    value = resolve_env_value(raw_value)
    if value is None and mode == "slurm":
        value = resolve_env_value(tool_inputs.get("fs_license_file"))
    if value is None:
        raise ValueError("DeepPrep requires preprocessing.inputs.fs_license_file.")
    return _resolve_manifest_path(workspace_root, value)


def _resolve_runtime_resources(resources: Any) -> dict[str, int]:
    payload = resources if isinstance(resources, Mapping) else {}
    cpus = max(1, int(payload.get("cpus", 4)))
    ram_gb = max(1, int(float(payload.get("ram_gb", 32))))
    return {"cpus": cpus, "memory_gb": ram_gb}


def _resolve_runtime_backend(manifest: Mapping[str, Any]) -> dict[str, Any]:
    mode = str(manifest.get("execution", {}).get("mode", "local")).strip()
    runtime_profile = manifest.get("tool", {}).get("runtime_profile", {})
    config = runtime_profile.get("config", {}) if isinstance(runtime_profile, Mapping) else {}
    profile_block = config.get("slurm" if mode == "slurm" else "local", {}) if isinstance(config, Mapping) else {}
    if not isinstance(profile_block, Mapping):
        profile_block = {}
    backend = _optional_value(profile_block.get("execution_backend"))
    if backend is None:
        backend = DEFAULT_HPC_BACKEND if mode == "slurm" else DEFAULT_LOCAL_BACKEND
    if backend not in _SUPPORTED_BACKENDS:
        supported = ", ".join(sorted(_SUPPORTED_BACKENDS))
        raise ValueError(f"Unsupported DeepPrep execution backend {backend!r}. Expected one of: {supported}.")

    container_block = profile_block.get("container", {}) if isinstance(profile_block.get("container", {}), Mapping) else {}
    image = _resolve_config_text(container_block.get("image")) or _resolve_config_text(profile_block.get("image")) or DEFAULT_IMAGE
    pull_mode = _resolve_config_text(container_block.get("pull_mode")) or DEFAULT_APPTAINER_PULL_MODE
    image_root = _resolve_config_text(container_block.get("image_root")) or DEFAULT_APPTAINER_IMAGE_ROOT
    image_name = _normalize_image_name(_resolve_config_text(container_block.get("image_name")) or DEFAULT_APPTAINER_IMAGE_NAME)
    environment = _resolve_environment(profile_block.get("environment"))
    nextflow = _resolve_nextflow_config(profile_block.get("nextflow"), backend=backend)
    return {
        "backend": backend,
        "image": image,
        "pull_mode": pull_mode,
        "image_root": image_root,
        "image_name": image_name,
        "environment": environment,
        "nextflow": nextflow,
    }


def _resolve_nextflow_config(value: Any, *, backend: str) -> dict[str, str]:
    payload = value if isinstance(value, Mapping) else {}
    enabled = option_enabled(payload.get("enabled"), default=backend in {"apptainer", "singularity"})
    version = _resolve_config_text(payload.get("version")) or DEFAULT_NEXTFLOW_VERSION
    jar_name = _resolve_config_text(payload.get("jar_name")) or f"nextflow-{version}-one.jar"
    return {
        "enabled": "true" if enabled else "false",
        "version": version,
        "host_home": _resolve_config_text(payload.get("host_home") or payload.get("home")) or DEFAULT_NEXTFLOW_HOST_HOME,
        "container_home": _resolve_config_text(payload.get("container_home")) or DEFAULT_NEXTFLOW_CONTAINER_HOME,
        "jar_name": jar_name,
        "jar_url": _resolve_config_text(payload.get("jar_url")) or f"https://www.nextflow.io/releases/v{version}/{jar_name}",
    }


def _resolve_environment(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping):
        return {}
    environment: dict[str, str] = {}
    for raw_name, raw_value in value.items():
        name = str(raw_name).strip()
        resolved = _resolve_config_text(raw_value)
        if name and resolved:
            environment[name] = resolved
    return environment


def _resolve_config_text(value: Any) -> str | None:
    return resolve_env_value(value)


def _normalize_tool_options(value: Any) -> dict[str, Any]:
    payload = value if isinstance(value, Mapping) else {}
    return {
        "bold_task_type": _optional_value(payload.get("bold_task_type")),
        "anat_only": option_enabled(payload.get("anat_only")),
        "bold_only": option_enabled(payload.get("bold_only")),
        "bold_sdc": option_enabled(payload.get("bold_sdc"), default=True),
        "bold_confounds": option_enabled(payload.get("bold_confounds"), default=True),
        "bold_skip_frame": str(payload.get("bold_skip_frame", payload.get("bold_skip_frames", 0))).lstrip("0") or "0",
        "bold_cifti": option_enabled(payload.get("bold_cifti")),
        "bold_surface_spaces": _optional_value(payload.get("bold_surface_spaces")) or "fsaverage6",
        "bold_volume_space": _optional_value(payload.get("bold_volume_space")) or "MNI152NLin6Asym",
        "bold_volume_res": _optional_value(payload.get("bold_volume_res")) or "02",
        "skip_bids_validation": option_enabled(payload.get("skip_bids_validation"), default=True),
        "ignore_error": option_enabled(payload.get("ignore_error")),
        "resume": option_enabled(payload.get("resume"), default=True),
        "device": _optional_value(payload.get("device")) or "cpu",
    }


def output_data_name(metadata: Mapping) -> str:
    if not isinstance(metadata, Mapping):
        raise ValueError("DeepPrep runtime_metadata must be a mapping.")
    name = metadata.get("output_data_dirname", "deepprep_units")
    if (not isinstance(name, str) or not re.fullmatch("[A-Za-z0-9_+.-]+", name)
            or name.casefold() in {".", "..", "runtime-plan-markers"}):
        raise ValueError("Choose a simple output_data_dirname separate from runtime-plan-markers.")
    return name


def _directory(path: Path) -> Path:
    resolved = path.resolve()
    # macOS exposes its system temporary trees through top-level links.
    system_alias = (
        sys.platform == "darwin" and len(path.parts) > 2 and path.parts[1] in {"tmp", "var"}
        and resolved == Path(path.anchor, "private", *path.parts[1:])
    )
    if ".." in path.parts or (resolved != path and not system_alias):
        raise ValueError(f"Choose DeepPrep directories without symlinks or '..': {path}")
    if any(p.exists() and not p.is_dir() for p in (path, *path.parents)):
        raise ValueError(f"DeepPrep needs a directory: {path}")
    return resolved


def _check_roles(*roots: Path) -> None:
    for i, path in enumerate(roots):
        for other in roots[:i]:
            left, right = Path(str(path).casefold()), Path(str(other).casefold())
            if left.is_relative_to(right) or right.is_relative_to(left):
                raise ValueError(f"Keep DeepPrep input, output and work directories separate: {path}, {other}")


def _recon_files(output: Path, subject: str) -> list[Path]:
    root = output / "Recon" / f"sub-{subject}"
    files = []
    for folder, names in {
        "mri": [f"{name}.mgz" for name in ("T1", "brainmask", "norm", "aseg.presurf", "aseg", "aparc+aseg")],
        "surf": [f"{side}.{name}" for side in ("lh", "rh") for name in ("pial", "white")],
        "label": [f"{side}.{name}" for side in ("lh", "rh") for name in ("cortex.label", "aparc.annot")],
    }.items():
        path = _directory(root / folder)
        for name in names:
            file = path / name
            try:
                info = file.lstat()
            except OSError as exc:
                raise ValueError(f"DeepPrep bold_only needs pre-staged Recon inputs: {file}") from exc
            if not stat.S_ISREG(info.st_mode) or info.st_size == 0 or info.st_nlink != 1:
                raise ValueError(f"DeepPrep bold_only requires a nonempty unlinked Recon file: {file}")
            files.append(file)
    return files


def _build_deepprep_environment(
    *,
    threads: int,
    runtime_environment: Mapping[str, str],
    set_home_env: bool,
    nextflow: Mapping[str, str],
) -> dict[str, str]:
    thread_value = str(max(1, int(threads)))
    env = {key: thread_value for key in _THREAD_ENVIRONMENT}
    env.update(
        {
            "NXF_HOME": str(nextflow.get("container_home") or DEFAULT_NEXTFLOW_CONTAINER_HOME),
            "NXF_WORK": "/output/WorkDir/nextflow-work",
            "TMPDIR": "/output/WorkDir/tmp",
            "TEMP": "/output/WorkDir/tmp",
            "TMP": "/output/WorkDir/tmp",
        }
    )
    if set_home_env:
        env["HOME"] = "/output/WorkDir/home"
    env.update({str(key): str(value) for key, value in runtime_environment.items() if str(key).strip()})
    return env


def _build_container_command(
    *,
    backend: str,
    image_reference: str,
    env: Mapping[str, str],
    raw_bids_root: Path,
    output_root: Path,
    fs_license_file: Path,
    subject_label: str,
    task_label: str | None,
    tool_options: Mapping[str, Any],
    resources: Mapping[str, int],
    pull_mode: str,
    image_root: str,
    image_name: str,
    nextflow: Mapping[str, str],
) -> list[str]:
    container_args = _deepprep_args(
        subject_label=subject_label,
        task_label=task_label,
        tool_options=tool_options,
        resources=resources,
    )
    mounts = [
        (raw_bids_root, "/input", True),
        (output_root, "/output", False),
        (fs_license_file, "/fs_license.txt", True),
    ]
    if backend == "docker":
        return _docker_command(image_reference=_docker_image_reference(image_reference), env=env, mounts=mounts, container_args=container_args)
    if backend in {"apptainer", "singularity"}:
        return _apptainer_command(
            backend=backend,
            image_reference=image_reference,
            env=env,
            mounts=mounts,
            container_args=container_args,
            pull_mode=pull_mode,
            image_root=image_root,
            image_name=image_name,
            home_host=output_root / "WorkDir" / "home",
            nextflow=_nextflow_runtime_paths(nextflow=nextflow, unit_output_root=output_root),
        )
    raise ValueError(f"Unsupported DeepPrep backend: {backend}")


def _deepprep_args(
    *,
    subject_label: str,
    task_label: str | None,
    tool_options: Mapping[str, Any],
    resources: Mapping[str, int],
) -> list[str]:
    args = [
        "/input",
        "/output",
        "participant",
        "--fs_license_file",
        "/fs_license.txt",
        "--participant_label",
        f"sub-{subject_label}",
        "--device",
        str(tool_options["device"]),
        "--cpus",
        str(resources["cpus"]),
        "--memory",
        str(resources["memory_gb"]),
    ]
    if task_label:
        args.extend(["--bold_task_type", task_label])
    if tool_options.get("skip_bids_validation"):
        args.append("--skip_bids_validation")
    for name in _BOOLEAN_FLAGS:
        if tool_options.get(name):
            args.append(f"--{name}")
        elif name in {"bold_sdc", "bold_confounds"}:
            args.extend([f"--{name}", "false"])
    if tool_options.get("bold_skip_frame") not in (None, ""):
        args.extend(["--bold_skip_frame", str(tool_options["bold_skip_frame"])])
    for name in ("bold_surface_spaces", "bold_volume_space", "bold_volume_res"):
        value = _optional_value(tool_options.get(name))
        if value is not None:
            args.extend([f"--{name}", value])
    return args


def _docker_command(
    *,
    image_reference: str,
    env: Mapping[str, str],
    mounts: Sequence[tuple[Path, str, bool]],
    container_args: Sequence[str],
) -> list[str]:
    command = ["docker", "run", "--rm"]
    for key, value in env.items():
        command.extend(["-e", f"{key}={value}"])
    for host_path, container_path, read_only in mounts:
        suffix = ":ro" if read_only else ""
        command.extend(["-v", f"{host_path}:{container_path}{suffix}"])
    command.append(image_reference)
    command.extend(container_args)
    return command


def _apptainer_command(
    *,
    backend: str,
    image_reference: str,
    env: Mapping[str, str],
    mounts: Sequence[tuple[Path, str, bool]],
    container_args: Sequence[str],
    pull_mode: str,
    image_root: str,
    image_name: str,
    home_host: Path,
    nextflow: Mapping[str, str],
) -> list[str]:
    image_details = _resolve_apptainer_runtime_image(
        image_reference=image_reference,
        pull_mode=pull_mode,
        image_root=image_root,
        image_name=image_name,
    )
    shell = _build_apptainer_run_shell(
        backend=backend,
        env=env,
        mounts=mounts,
        container_args=container_args,
        runtime_image=str(image_details["runtime_image"]),
        home_host=home_host,
        nextflow_jar_source=nextflow.get("jar_source", ""),
        nextflow_jar_target=nextflow.get("jar_target", ""),
    )
    return ["bash", "-lc", shell]


def _nextflow_runtime_paths(*, nextflow: Mapping[str, str], unit_output_root: Path) -> dict[str, str]:
    if str(nextflow.get("enabled", "")).lower() != "true":
        return {}
    version = nextflow.get("version") or DEFAULT_NEXTFLOW_VERSION
    jar_name = nextflow.get("jar_name") or f"nextflow-{version}-one.jar"
    host_home = nextflow.get("host_home") or DEFAULT_NEXTFLOW_HOST_HOME
    return {
        "jar_source": _join_runtime_path(_join_runtime_path(host_home, f"framework/{version}"), jar_name),
        "jar_target": str(unit_output_root / "WorkDir" / "nextflow" / "framework" / version / jar_name),
    }


def _build_container_prep_step(
    *,
    backend: str,
    image_reference: str,
    pull_mode: str,
    image_root: str,
    image_name: str,
    marker_root: Path,
) -> dict[str, Any] | None:
    if backend not in {"apptainer", "singularity"}:
        return None
    image_details = _resolve_apptainer_runtime_image(
        image_reference=image_reference,
        pull_mode=pull_mode,
        image_root=image_root,
        image_name=image_name,
    )
    if not image_details["requires_pull"]:
        return None
    marker_path = marker_root / "_container-ready.txt"
    return {
        "marker_path": str(marker_path),
        "runtime_image": str(image_details["runtime_image"]),
        "image_source": str(image_details["image_source"]),
        "image_root": str(image_details["image_root"]),
        "command": [
            "bash",
            "-lc",
            _build_apptainer_prep_shell(
                backend=backend,
                runtime_image=str(image_details["runtime_image"]),
                image_source=str(image_details["image_source"]),
                image_root=str(image_details["image_root"]),
            ),
        ],
    }


def _resolve_apptainer_runtime_image(
    *,
    image_reference: str,
    pull_mode: str,
    image_root: str,
    image_name: str,
) -> dict[str, Any]:
    image_source = _normalize_apptainer_image_reference(image_reference)
    normalized_pull_mode = _normalize_pull_mode(pull_mode)
    normalized_image_name = _normalize_image_name(image_name) or _derive_container_image_name(image_source)
    runtime_image = image_source
    requires_pull = False
    if image_source.startswith("docker://") and normalized_pull_mode == "if_missing":
        runtime_image = _join_runtime_path(image_root, normalized_image_name)
        requires_pull = True
    return {
        "image_source": image_source,
        "runtime_image": runtime_image,
        "image_root": image_root,
        "requires_pull": requires_pull,
    }


def _build_apptainer_run_shell(
    *,
    backend: str,
    env: Mapping[str, str],
    mounts: Sequence[tuple[Path, str, bool]],
    container_args: Sequence[str],
    runtime_image: str,
    home_host: Path | None = None,
    nextflow_jar_source: str = "",
    nextflow_jar_target: str = "",
) -> str:
    env_part = ""
    if env:
        env_part = " --env " + shlex.quote(",".join(f"{key}={env[key]}" for key in sorted(env)))
    bind_part = "".join(f" --bind {_double_quoted_shell_value(f'{host_path}:{container_path}')}" for host_path, container_path, _ in mounts)
    args_part = " ".join(shlex.quote(str(part)) for part in container_args)
    setup_lines: list[str] = []
    home_part = ""
    if home_host is not None:
        setup_lines.extend(
            [
                f"DEEPPREP_HOME_HOST={_double_quoted_shell_value(str(home_host))}",
                'DEEPPREP_HOME_DEST="/home/${USER:-deepprep}"',
                'mkdir -p "$DEEPPREP_HOME_HOST"',
            ]
        )
        home_part = ' --home "$DEEPPREP_HOME_HOST:$DEEPPREP_HOME_DEST"'
    if nextflow_jar_source and nextflow_jar_target:
        setup_lines.extend(
            [
                f"NEXTFLOW_JAR_SOURCE={_double_quoted_shell_value(nextflow_jar_source)}",
                f"NEXTFLOW_JAR_TARGET={_double_quoted_shell_value(nextflow_jar_target)}",
                'if [ ! -s "$NEXTFLOW_JAR_SOURCE" ]; then',
                '  echo "ERROR: Missing pre-staged Nextflow jar: $NEXTFLOW_JAR_SOURCE" >&2',
                "  exit 66",
                "fi",
                'mkdir -p "$(dirname "$NEXTFLOW_JAR_TARGET")"',
                'if [ ! -s "$NEXTFLOW_JAR_TARGET" ]; then',
                '  cp "$NEXTFLOW_JAR_SOURCE" "$NEXTFLOW_JAR_TARGET"',
                "fi",
            ]
        )
    return "\n".join(
        [
            "set -euo pipefail",
            f"RUNTIME_IMAGE={_double_quoted_shell_value(runtime_image)}",
            *setup_lines,
            f"exec {shlex.quote(backend)} run --cleanenv{home_part}{env_part}{bind_part} \"$RUNTIME_IMAGE\" {args_part}",
        ]
    )


def _build_apptainer_prep_shell(
    *,
    backend: str,
    runtime_image: str,
    image_source: str,
    image_root: str,
) -> str:
    return "\n".join(
        [
            "set -euo pipefail",
            f"RUNTIME_IMAGE={_double_quoted_shell_value(runtime_image)}",
            f"IMAGE_SOURCE={_double_quoted_shell_value(image_source)}",
            f"IMAGE_ROOT={_double_quoted_shell_value(image_root)}",
            'LOCK_DIR="${RUNTIME_IMAGE}.lock.d"',
            'TMP_IMAGE="${RUNTIME_IMAGE}.tmp.$$"',
            'cleanup(){ rmdir "$LOCK_DIR" 2>/dev/null || true; rm -f "$TMP_IMAGE" 2>/dev/null || true; }',
            "trap cleanup EXIT INT TERM",
            'mkdir -p "$IMAGE_ROOT"',
            'while ! mkdir "$LOCK_DIR" 2>/dev/null; do sleep 5; done',
            'if [ ! -s "$RUNTIME_IMAGE" ]; then',
            f"  {shlex.quote(backend)} pull \"$TMP_IMAGE\" \"$IMAGE_SOURCE\"",
            '  mv "$TMP_IMAGE" "$RUNTIME_IMAGE"',
            "fi",
        ]
    )


def _build_plan_units(steps: Sequence[Mapping[str, Any]], *, marker_root: Path) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    for step in sorted(steps, key=lambda item: str(item["unit_id"])):
        unit_id = str(step["unit_id"])
        units.append(
            {
                "unit_id": unit_id,
                "marker_path": str(marker_root / f"{unit_id}.txt"),
                "step_count": 1,
                "steps": [dict(step)],
            }
        )
    return units


def _optional_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_pull_mode(value: str) -> str:
    normalized = _optional_value(value) or DEFAULT_APPTAINER_PULL_MODE
    if normalized not in {"never", "if_missing"}:
        supported = ", ".join(sorted({"never", "if_missing"}))
        raise ValueError(f"Unsupported DeepPrep pull_mode {normalized!r}. Expected one of: {supported}.")
    return normalized


def _normalize_apptainer_image_reference(value: str) -> str:
    text = str(value).strip()
    if "://" in text:
        return text
    if text.endswith(".sif") or text.startswith(("/", "./", "../", "$", "${")):
        return text
    return f"docker://{text}"


def _docker_image_reference(value: str) -> str:
    return value.removeprefix("docker://")


def _normalize_image_name(value: str | None) -> str | None:
    if value is None:
        return None
    return value if value.endswith(".sif") else f"{value}.sif"


def _derive_container_image_name(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "-", value.removeprefix("docker://")).strip("-")
    return f"{sanitized or 'deepprep'}.sif"


def _join_runtime_path(root: str, leaf: str) -> str:
    return f"{root.rstrip('/')}/{leaf}" if root.rstrip("/") else leaf


def _double_quoted_shell_value(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
