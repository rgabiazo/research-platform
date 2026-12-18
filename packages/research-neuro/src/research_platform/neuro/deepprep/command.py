"""Runtime-plan assembly helpers for DeepPrep."""

from __future__ import annotations

from pathlib import Path
import re
import shlex
import stat
from typing import Any, Mapping, Sequence

from research_platform.core import container_runtime as cache
from research_platform.core.bids_batches import read_runtime_table
from research_platform.core.config_values import resolve_env_value
from research_platform.core.runtime_plan import runtime_plan_units

from .._container import (
    apptainer_options, check_apptainer_environment, docker_command, manifest_profile, mount_arguments,
    profile_environment, profile_key, selected_profile,
)
from .._runtime_controls import pending_controls, publish_files, write_preview, write_runtime_plan as write_runtime_plan
from .._runtime_files import check_preprocessing_outputs, completion_markers, output_path, runtime_directory
from .._runtime_inputs import input_sha256, verify_input_sha256
from .scope import option_enabled, resolve_scope, runtime_units as _runtime_units_from_rows
from .selection import runtime_inventory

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
    managed: bool = False,
) -> dict[str, Any]:
    workspace_root_path = Path(workspace_root).absolute()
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
    output_root = runtime_directory(workspace_root_path / execution["output_dir"])
    work_root = runtime_directory(workspace_root_path / execution["work_dir"])
    raw_bids_root = _resolve_manifest_path(workspace_root_path, manifest["dataset"]["root"])
    data_name = output_data_name(tool.get("runtime_metadata", {}))
    output_data_root = output_root / data_name
    unit_marker_root = output_root / "runtime-plan-markers" / "deepprep"
    plan_path_obj = output_path(plan_path)
    command_script_path_obj = output_path(command_script_path)
    _check_roles(raw_bids_root, output_root, work_root)
    if managed:
        _check_initial_outputs(output_data_root, units if scope.bold_only else [])
    inputs = runtime_inventory(raw_bids_root, scope, units=units, managed=managed)
    runtime_resources = _resolve_runtime_resources(manifest.get("resources"))
    runtime_backend = _resolve_runtime_backend(manifest)
    fs_license_file = _resolve_fs_license_file(manifest=manifest, workspace_root=workspace_root_path)
    container_prep = _build_container_prep_step(
        backend=runtime_backend["backend"],
        image_reference=runtime_backend["image"],
        pull_mode=runtime_backend["pull_mode"],
        image_root=runtime_backend["image_root"],
        image_name=runtime_backend["image_name"],
        marker_root=unit_marker_root,
        nextflow=runtime_backend["nextflow"],
        output_data_root=output_data_root,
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
    protected = {batch_path, fs_license_file}
    for unit in units:
        unit_id = unit["unit_id"]
        unit_output_root = runtime_directory(output_data_root / unit_id)
        unit_work_root = work_root / unit_id
        key = (unit["subject_label"], unit["task_label"] or "")
        files = inputs.get(key)
        if not files:
            required = "T1w" if scope.anat_only else "BOLD"
            raise ValueError(f"Missing DeepPrep {required} .nii.gz inputs for {key} under {raw_bids_root}. Rediscover.")
        if scope.bold_only:
            files["recon"] = _recon_files(unit_output_root, key[0])
        selected = [path for paths in files.values() for path in paths]
        protected.update(selected)
        directories.append(unit_work_root)
        for child in ("home", "nextflow", "nextflow-work", "tmp"):
            directories.append(unit_output_root / "WorkDir" / child)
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
                "expected_products": _products(key[0], files["bold"], resolved_tool_options),
                "work_dir": str(unit_work_root),
                "container_env": env,
                "command": command,
            }
        )
        if managed:
            steps[-1]["input_sha256"] = _input_digest(files)

    units = _build_plan_units(steps, marker_root=unit_marker_root)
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
    runtime_plan_units(plan, require_generated=True)
    check_preprocessing_outputs(
        plan, files=completion_markers(manifest, workspace_root), roots=directories, inputs=protected,
    )
    controls = pending_controls(plan)
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    publish_files(controls)
    return plan


def _check_initial_outputs(data: Path, units: list[dict]) -> None:
    """Only bold_only may start with the selected units' Recon trees."""
    def expect(directory: Path, names: set[str]) -> None:
        for entry in directory.iterdir():
            if entry.name not in names or not stat.S_ISDIR(entry.lstat().st_mode):
                raise ValueError(
                    f"Unexpected path {entry}. Start with empty outputs except for the selected bold_only Recon trees."
                )
            names.remove(entry.name)
        if names:
            raise ValueError(f"Missing pre-staged DeepPrep bold_only Recon input directory: {directory / min(names)}")

    if not data.parent.exists():
        return  # Required files are checked separately by _recon_files.
    expect(data.parent, {data.name} if units else set())
    if units:
        expect(data, {unit["unit_id"] for unit in units})
        for unit in units:
            output = data / unit["unit_id"]
            expect(output, {"Recon"})
            expect(output / "Recon", {f"sub-{unit['subject_label']}"})


def _input_digest(files: Mapping[str, list[Path]]) -> str:
    images = (path for role, paths in files.items() if role != "sidecars" for path in paths)
    return input_sha256(images, text=files.get("sidecars", ()))


def verify_runtime_inputs(*, manifest: Mapping, workspace_root: Path, plan: dict, unit: dict | None) -> None:
    scope = resolve_scope(
        manifest["tool"].get("options", {}), manifest.get("selection", {}), filters=manifest["batch"].get("filters"),
    )
    steps = (unit or plan)["steps"]
    units = [
        {"subject_label": step["subject_id"].removeprefix("sub-"), "task_label": step["task_id"].removeprefix("task-")}
        for step in steps
    ]
    inputs = runtime_inventory(runtime_directory(plan["raw_bids_root"]), scope, units=units, managed=True)
    for step, labels in zip(steps, units, strict=True):
        subject = labels["subject_label"]
        files = inputs.get((subject, labels["task_label"]), {})
        if scope.bold_only:
            files["recon"] = _recon_files(Path(step["output_dir"]), subject)
        verify_input_sha256(step, _input_digest(files))


def _products(subject: str, bold: Sequence[Path], options: Mapping[str, Any]) -> list[str]:
    products = []
    if not options["bold_only"]:
        for name in ("mri/T1.mgz", "mri/aparc+aseg.mgz", "surf/lh.white", "surf/rh.white"):
            products.append(f"Recon/sub-{subject}/{name}")
    space = options["bold_volume_space"]
    for image in bold:
        stem = f"BOLD/sub-{subject}/func/{image.name.removesuffix('_bold.nii.gz')}"
        products.append(f"{stem}_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt")
        if space == "None":
            products.append(f"{stem}_from-orig_to-boldref_mode-image_desc-hmc_xfm.txt")
        else:
            products.append(f"{stem}_space-{space}_res-{options['bold_volume_res']}_desc-preproc_bold.nii.gz")
    return products


def write_command_script(plan: Mapping[str, Any], command_script_path: str | Path) -> Path:
    return write_preview(plan, command_script_path, "deepprep")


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
    config, mode = manifest_profile(manifest)
    profile, environment = _resolve_profile(selected_profile(config, mode), mode=mode)
    if profile["image"].startswith("docker://") and profile["source_image"] not in (None, profile["image"]):
        raise ValueError("Use the same DeepPrep registry URI for container.image and container.source_image.")
    profile["environment"] = environment
    return profile


def resolve_container_profile(profile_block: Mapping[str, Any], *, mode: str) -> dict[str, Any]:
    """Validate the full profile but omit container assignments from preparation metadata."""
    profile, _ = _resolve_profile(profile_block, mode=profile_key(mode))
    return profile


def _profile_backend(profile_block: Mapping[str, Any], *, mode: str) -> str:
    if not isinstance(profile_block, Mapping):
        raise ValueError("DeepPrep runtime profile must be a mapping.")
    container_block = profile_block.get("container", {})
    if not isinstance(container_block, Mapping):
        raise ValueError("DeepPrep container must be a mapping.")
    if container_block.get("enabled", True) is not True:
        raise ValueError("DeepPrep requires a container. Omit container.enabled or set it to unquoted true.")
    backend = _optional_value(profile_block.get("execution_backend"))
    if "execution_backend" in profile_block and not backend:
        raise ValueError("Set DeepPrep execution_backend to a runtime name or omit it for the default.")
    declared = _optional_value(container_block.get("backend"))
    if "backend" in container_block and not declared:
        raise ValueError("Set DeepPrep container.backend to a runtime name or omit it.")
    if backend and declared and declared != backend:
        raise ValueError("DeepPrep container.backend and execution_backend must agree.")
    backend = backend or declared or (DEFAULT_HPC_BACKEND if mode == "slurm" else DEFAULT_LOCAL_BACKEND)
    if backend not in _SUPPORTED_BACKENDS:
        supported = ", ".join(sorted(_SUPPORTED_BACKENDS))
        raise ValueError(f"Unsupported DeepPrep execution backend {backend!r}. Expected one of: {supported}.")
    return backend


def validate_runtime_profile(profile_block: Mapping[str, Any], *, mode: str) -> None:
    backend = _profile_backend(profile_block, mode=mode)
    environment = profile_environment(profile_block.get("environment", {}), tool="DeepPrep")
    nextflow = _resolve_nextflow_config(profile_block.get("nextflow", {}), backend=backend)
    if backend != "docker":
        _check_nextflow_environment(nextflow, environment, defer_expansion=True)


def _check_nextflow_environment(
    nextflow: Mapping[str, str], environment: Mapping[str, str], *, defer_expansion: bool = False,
) -> None:
    home = nextflow["container_home"]
    check_apptainer_environment({"NXF_HOME": home, **environment})
    override = environment.get("NXF_HOME", home).strip()
    if defer_expansion and "${" in override:
        override = home  # Recheck after resolution on the execution host.
    if nextflow["enabled"] == "true" and (home != DEFAULT_NEXTFLOW_CONTAINER_HOME or override != home):
        raise ValueError(
            f"Nextflow staging requires NXF_HOME and nextflow.container_home to use {DEFAULT_NEXTFLOW_CONTAINER_HOME}."
        )


def _resolve_profile(profile_block: Mapping[str, Any], *, mode: str) -> tuple[dict[str, Any], dict[str, str]]:
    backend = _profile_backend(profile_block, mode=mode)
    container_block = profile_block.get("container", {})
    image_setting = _resolve_config_text if backend == "docker" else cache.cache_setting
    image = image_setting(container_block.get("image")) or image_setting(profile_block.get("image")) or DEFAULT_IMAGE
    source = cache.cache_setting(container_block.get("source_image"))
    if backend != "docker":
        image = _normalize_apptainer_image_reference(image)
    name = cache.image_name(container_block.get("image_name"))
    if name is None:
        name = DEFAULT_APPTAINER_IMAGE_NAME if image == DEFAULT_IMAGE else _derive_container_image_name(image)
    nextflow = _resolve_nextflow_config(profile_block.get("nextflow", {}), backend=backend)
    environment = _resolve_environment(profile_block.get("environment", {}))
    if backend != "docker":
        _check_nextflow_environment(nextflow, environment)
    return {
        "backend": backend,
        "image": image,
        "source_image": source,
        "pull_mode": _normalize_pull_mode(container_block.get("pull_mode") or DEFAULT_APPTAINER_PULL_MODE),
        "image_root": cache.cache_setting(container_block.get("image_root")) or DEFAULT_APPTAINER_IMAGE_ROOT,
        "image_name": name,
        "nextflow": nextflow,
    }, environment


def _resolve_nextflow_config(payload: Any, *, backend: str) -> dict[str, str]:
    if not isinstance(payload, Mapping):
        raise ValueError("DeepPrep nextflow must be a mapping.")
    setting = payload.get("enabled")
    if setting is not None and str(setting).strip().lower() not in {"true", "1", "on", "yes", "false", "0", "off", "no"}:
        raise ValueError("Set nextflow.enabled to true or false.")
    enabled = option_enabled(setting, default=backend in {"apptainer", "singularity"})
    version = cache.cache_setting(payload.get("version")) or DEFAULT_NEXTFLOW_VERSION
    jar_name = cache.cache_setting(payload.get("jar_name")) or f"nextflow-{version}-one.jar"
    return {
        "enabled": "true" if enabled else "false",
        "version": version,
        "host_home": cache.cache_setting(payload.get("host_home", payload.get("home"))) or DEFAULT_NEXTFLOW_HOST_HOME,
        "container_home": cache.cache_setting(payload.get("container_home")) or DEFAULT_NEXTFLOW_CONTAINER_HOME,
        "jar_name": jar_name,
        "jar_url": cache.cache_setting(payload.get("jar_url")) or f"https://www.nextflow.io/releases/v{version}/{jar_name}",
    }


def _resolve_environment(value: Any) -> dict[str, str]:
    environment: dict[str, str] = {}
    for name, raw_value in profile_environment(value, tool="DeepPrep").items():
        resolved = _resolve_config_text(raw_value)
        if not resolved:
            raise ValueError(f"DeepPrep environment {name} resolved to an empty value.")
        environment[name] = resolved
    return environment


def _resolve_config_text(value: Any) -> str | None:
    return resolve_env_value(value)


def _normalize_tool_options(value: Any) -> dict[str, Any]:
    payload = value if isinstance(value, Mapping) else {}
    cifti = option_enabled(payload.get("bold_cifti"))
    resolution = str(payload.get("bold_volume_res", 2)).lstrip("0")
    return {
        "bold_task_type": _optional_value(payload.get("bold_task_type")),
        "anat_only": option_enabled(payload.get("anat_only")),
        "bold_only": option_enabled(payload.get("bold_only")),
        "bold_sdc": option_enabled(payload.get("bold_sdc"), default=True),
        "bold_confounds": option_enabled(payload.get("bold_confounds"), default=True),
        "bold_skip_frame": str(payload.get("bold_skip_frame", payload.get("bold_skip_frames", 0))).lstrip("0") or "0",
        "bold_cifti": cifti,
        "bold_surface_spaces": _optional_value(payload.get("bold_surface_spaces")) or "fsaverage6",
        "bold_volume_space": _optional_value(payload.get("bold_volume_space")) or "MNI152NLin6Asym",
        "bold_volume_res": "02" if cifti and not option_enabled(payload.get("anat_only")) else resolution,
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
        path = runtime_directory(root / folder)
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
    env.update(runtime_environment)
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
    mounts = mount_arguments([
        (raw_bids_root, "/input", True),
        (output_root, "/output", False),
        (fs_license_file, "/fs_license.txt", True),
    ], backend=backend)
    if backend == "docker":
        return docker_command(
            image_reference=_docker_image_reference(image_reference), env=env, mounts=mounts, container_args=container_args,
        )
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
            unit_output_root=output_root,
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


def _apptainer_command(
    *,
    backend: str,
    image_reference: str,
    env: Mapping[str, str],
    mounts: Sequence[str],
    container_args: Sequence[str],
    pull_mode: str,
    image_root: str,
    image_name: str,
    unit_output_root: Path,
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
        require_file=pull_mode == "never",
        unit_output_root=unit_output_root,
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
    source = cache.nextflow_jar(host_home, version, jar_name)
    target_dir = runtime_directory(unit_output_root / "WorkDir" / "nextflow" / "framework" / version)
    return {"jar_source": source, "jar_target": str(target_dir / jar_name)}


def _build_container_prep_step(
    *,
    backend: str,
    image_reference: str,
    pull_mode: str,
    image_root: str,
    image_name: str,
    marker_root: Path,
    nextflow: Mapping[str, str],
    output_data_root: Path,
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
    jar = None
    if nextflow["enabled"] == "true":
        jar = cache.nextflow_jar(nextflow["host_home"], nextflow["version"], nextflow["jar_name"])
    marker_path = marker_root / "_container-ready.txt"
    return {
        "marker_path": str(marker_path),
        "runtime_image": str(image_details["runtime_image"]),
        "image_source": str(image_details["image_source"]),
        "image_root": str(image_details["image_root"]),
        "command": [
            "bash",
            "-lc",
            "\n".join([
                "set -euo pipefail",
                *cache.prepare_image(
                    backend, image_details["runtime_image"], image_details["image_source"],
                    jar=jar, output_tree=output_data_root,
                ),
            ]),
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
    normalized_image_name = cache.image_name(image_name) or _derive_container_image_name(image_source)
    runtime_image = image_source
    requires_pull = False
    if normalized_pull_mode == "never" and "://" in image_source:
        raise ValueError("For DeepPrep with pull_mode: never, set container.image to the prepared .sif path.")
    if image_source.startswith("docker://"):
        runtime_image = cache.cache_path(image_root, normalized_image_name)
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
    mounts: Sequence[str],
    container_args: Sequence[str],
    runtime_image: str,
    require_file: bool,
    unit_output_root: Path,
    nextflow_jar_source: str = "",
    nextflow_jar_target: str = "",
) -> str:
    options = apptainer_options(env, mounts)
    files = {"RUNTIME_IMAGE": runtime_image}
    lines = ["set -euo pipefail", f"RUNTIME_IMAGE={cache.shell_setting(runtime_image)}"]
    if require_file:
        lines.extend([
            'if [[ -z "$RUNTIME_IMAGE" || "$RUNTIME_IMAGE" == *://* ]]; then',
            '  echo "For pull_mode: never, set container.image to the prepared .sif path." >&2',
            "  exit 1",
            "fi",
        ])
    if nextflow_jar_source:
        files["NEXTFLOW_JAR_SOURCE"] = nextflow_jar_source
        lines.extend([
            f"NEXTFLOW_JAR_SOURCE={cache.shell_setting(nextflow_jar_source)}",
            f"NEXTFLOW_JAR_TARGET={shlex.quote(nextflow_jar_target)}",
        ])
    lines.append(cache.distinct_cache_files(
        output_tree=unit_output_root.parent, job_target=nextflow_jar_target or None, **files,
    ))
    if nextflow_jar_source:
        lines.extend([
            'if [[ -L "$NEXTFLOW_JAR_SOURCE" || ! -f "$NEXTFLOW_JAR_SOURCE" || ! -s "$NEXTFLOW_JAR_SOURCE" ]]; then',
            '  echo "ERROR: Missing pre-staged Nextflow jar or unsafe file: $NEXTFLOW_JAR_SOURCE" >&2',
            "  exit 66",
            "fi",
            *cache.prepare_file("NEXTFLOW_JAR_TARGET", "TMP_JAR", ['cp -- "$NEXTFLOW_JAR_SOURCE" "$TMP_JAR"']),
        ])
    home_host = unit_output_root / "WorkDir" / "home"
    lines.extend([
        f"DEEPPREP_HOME_HOST={shlex.quote(str(home_host))}",
        'DEEPPREP_HOME_DEST="/home/${USER:-deepprep}"',
        'mkdir -p "$DEEPPREP_HOME_HOST"',
        f'exec {shlex.quote(backend)} run --cleanenv --home "$DEEPPREP_HOME_HOST:$DEEPPREP_HOME_DEST" '
        f'{options} "$RUNTIME_IMAGE" {shlex.join(container_args)}',
    ])
    return "\n".join(lines)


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


def _derive_container_image_name(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "-", value.removeprefix("docker://")).strip("-")
    return f"{sanitized or 'deepprep'}.sif"
