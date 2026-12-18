"""Runtime-plan helpers for first-level FEAT."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Any, Mapping

from research_platform.utils.text import optional_text as _optional_text

from ....core.bids_batches import read_runtime_table
from ....core.manifests import filter_manifest_rows, normalize_filter_values
from ....core.runtime_plan import execute_runtime_plan as execute_runtime_plan, runtime_plan_units
from ..._bold import RUN_FIELDS
from ..._container import manifest_profile
from ..._runtime_controls import pending_controls, publish_files, write_preview, write_runtime_plan as write_runtime_plan
from ..._runtime_files import completion_markers, output_path, reserve_targets
from ..._runtime_inputs import input_sha256, verify_input_sha256
from .models import (
    FeatFirstLevelModel,
    FeatFirstLevelPlan,
    inspect_ev_files,
    load_model_spec,
    preflight_feat_model,
    render_first_level_fsf,
    validated_confound_width,
)
from .selection import resolve_first_level_inputs
from .settings import design_settings, empty_ev_policy, validate_volume_count
from ..timing import Timing, resolve_timing
from ..common import (
    FslRuntimeBackendSpec,
    build_fsl_container_prepare_shell,
    build_fsl_container_prepare_and_exec_shell,
    build_fsl_headless_env,
    collect_fsl_bind_roots,
    normalize_entity_label,
    resolve_fsl_container_runtime_image,
    resolve_fsl_runtime_backend,
    unique_nifti_path,
)


def build_runtime_plan(
    *,
    manifest: Mapping[str, Any],
    workspace_root: str,
    plan_path: str,
    command_script_path: str,
    managed: bool = False,
) -> dict[str, Any]:
    analysis_block = manifest.get("analysis", {})
    stage_name = str(analysis_block.get("stage", "")).strip()
    if stage_name != "first_level":
        raise ValueError("FEAT runtime planning supports only analysis stage first_level.")

    stage_config = dict(analysis_block.get("stage_config", {}))
    policy = empty_ev_policy(stage_config.get("validation", {}))
    settings = design_settings(stage_config.get("settings", {}))
    model = load_model_spec(analysis_block.get("model_ref"), analysis_block.get("model"))
    output_config = dict(stage_config.get("outputs", {}))
    output_desc = _resolve_output_desc(output_config.get("desc"))
    overwrite = stage_config.get("overwrite", {})
    if not isinstance(overwrite, Mapping) or any(
        not isinstance(overwrite.get(key, False), bool) for key in ("design", "results")
    ):
        raise ValueError("FEAT overwrite.design and overwrite.results must be booleans.")
    if overwrite.get("results"):
        raise ValueError("Set overwrite.results to false and choose a fresh .feat destination.")

    batch_path = Path(workspace_root) / manifest["batch"]["path"]
    batch_rows = _read_batch_rows(batch_path, manifest, stage_config)
    dataset_root = _resolve_manifest_path(workspace_root, manifest["dataset"]["root"])
    derivative_root = _resolve_manifest_path(workspace_root, manifest["dataset"]["derivative_root"])
    resolution_context = dict(analysis_block)
    resolution_context["analysis_inputs"] = analysis_block.get("inputs", {})
    resolution_context["analysis_model"] = analysis_block.get("model", {})
    resolution_context["analysis_input_roots"] = analysis_block.get("input_roots", {})
    resolved_inputs, skipped_rows = resolve_first_level_inputs(
        derivative_root=derivative_root,
        batch_rows=batch_rows,
        context=resolution_context,
        workspace_root=workspace_root,
    )

    output_root = output_path(Path(workspace_root) / manifest["execution"]["output_dir"])
    metadata = manifest.get("tool", {}).get("runtime_metadata", {})
    output_data_dirname = metadata.get("output_data_dirname") or "fsl_feat"
    if Path(output_data_dirname).is_absolute():
        raise ValueError("Use a relative FEAT output_data_dirname.")
    output_data_root = output_root / output_data_dirname
    fsf_root = output_root / "fsf"
    unit_marker_root = output_root / "runtime-plan-markers" / "feat"
    targets = []
    inputs = {batch_path}
    for resolved in resolved_inputs:
        inputs.add(resolved["bold_path"])
        inputs.update(resolved["ev_paths_by_name"].values())
        if resolved["confounds_path"] is not None:
            inputs.add(resolved["confounds_path"])
        stem = _feat_output_stem(resolved["bids_base"], output_desc=output_desc)
        parent = _feat_output_parent(row=resolved["row"], entities=resolved["entities"])
        out_dir = output_data_root / parent / f"{stem}.feat"
        fsf_path = fsf_root / parent / f"{stem}.fsf"
        targets.append((_sanitize_unit_id(stem), out_dir, fsf_path))

    # The workflow writes its preparation marker even when no image pull is needed.
    files = [Path(plan_path), Path(command_script_path), unit_marker_root / "_container-ready.txt"]
    files.extend(completion_markers(manifest, workspace_root))
    for label, _, fsf_path in targets:
        files.extend((fsf_path, unit_marker_root / f"{label}.txt"))
    outputs = reserve_targets(
        files=files,
        results=[out_dir for _, out_dir, _ in targets],
        roots=[output_data_root, fsf_root, unit_marker_root],
    )

    outputs.check_inputs(inputs)
    prior_designs = {path: _design_stat(path) for _, _, path in targets}
    timings = [
        _input_timing(resolved, settings, derivative_root, dataset_root, managed=managed)
        for resolved in resolved_inputs
    ]
    for timing, _ in timings:
        validate_volume_count(timing.nvols, settings["delete_vols"])
    sidecars = {path for timing, _ in timings for path, _ in timing.metadata}
    outputs.check_inputs(sidecars | {path.resolve() for path in sidecars})

    backend_spec = _resolve_feat_runtime_backend(manifest)
    bind_roots = collect_fsl_bind_roots(
        manifest=manifest,
        output_root=output_root,
        workspace_root=workspace_root,
    )
    container_prep = _build_feat_container_prep_step(
        backend_spec=backend_spec,
        marker_root=unit_marker_root,
    )
    execution_backend_spec = _execution_backend_spec(backend_spec, container_prep=container_prep)
    steps: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []
    runtime_environment = backend_spec.environment
    environment_key = "container_env" if backend_spec.container else "env"
    designs: list[tuple[Path, str]] = []

    for resolved, (timing, digest), (unit_label, out_dir, fsf_path) in zip(resolved_inputs, timings, targets, strict=True):
        nvols, tr = timing.nvols, timing.tr_seconds
        ev_paths_by_name = {name: Path(path).resolve() for name, path in resolved["ev_paths_by_name"].items()}
        empty_evs, ev_problems = inspect_ev_files(
            ev_paths_by_name=ev_paths_by_name,
            ev_order=model.ev_order,
            allow_empty=policy == "as_zero",
        )
        plan = FeatFirstLevelPlan(
            row=dict(resolved["row"]),
            entities=dict(resolved["entities"]),
            bids_base=str(resolved["bids_base"]),
            bold_path=Path(resolved["bold_path"]).resolve(),
            confounds_path=Path(resolved["confounds_path"]).resolve() if resolved.get("confounds_path") else None,
            ev_paths_by_name=ev_paths_by_name,
            missing_evs=list(resolved["missing_evs"]),
            out_dir=out_dir,
            fsf_path=fsf_path,
            empty_evs=empty_evs,
            nvols=nvols,
            tr=tr,
        )

        if ev_problems:
            raise ValueError(f"Invalid EV files for {plan.bids_base}: {'; '.join(ev_problems)}")

        retained = nvols - settings["delete_vols"]
        try:
            confound_columns = validated_confound_width(plan.confounds_path, npts=retained)
        except ValueError as exc:
            raise ValueError(f"Invalid confounds for {plan.bids_base}: {exc}") from exc

        waves = model.real_ev_count(empty_evs)
        fsf_text = render_first_level_fsf(
            model=model,
            plan=plan,
            tr=tr,
            npts=nvols,
            settings=settings,
        )
        preflight_ok, preflight_message = preflight_feat_model(
            fsf_path, fsf_text=fsf_text, confounds_path=plan.confounds_path, expected_points=retained,
            expected_waves=waves + confound_columns,
        )
        if not preflight_ok:
            raise ValueError(f"FEAT preflight failed for {plan.bids_base}: {preflight_message}")
        designs.append((fsf_path, fsf_text))

        marker_path = unit_marker_root / f"{unit_label}.txt"
        command = _build_feat_runtime_command(
            backend_spec=execution_backend_spec,
            bind_roots=bind_roots,
            fsf_path=fsf_path,
            runtime_environment=runtime_environment,
        )
        empty_names = set(empty_evs)
        empty_columns = [index for index, name in enumerate(model.ev_order) if name in empty_names]
        step = {
            "unit_id": unit_label,
            "row": plan.row,
            "bids_base": plan.bids_base,
            "bold_path": str(plan.bold_path),
            "timing": timing.as_dict(),
            "settings": settings | {"tr": tr},
            "confounds_path": str(plan.confounds_path) if plan.confounds_path else None,
            "ev_paths_by_name": {name: str(path) for name, path in plan.ev_paths_by_name.items()},
            "empty_evs": empty_evs,
            "affected_contrasts": [
                contrast.name for contrast in model.contrasts
                if any(contrast.weights[index] for index in empty_columns)
            ],
            "output_dir": str(out_dir),
            "expected_products": _products(model, waves, runtime_environment["FSLOUTPUTTYPE"]),
            "fsf_path": str(fsf_path),
            "unit_control": {"path": str(fsf_path), "sha256": sha256(fsf_text.encode()).hexdigest()},
            "command": command,
            environment_key: runtime_environment,
            "preflight": preflight_message,
            "backend": backend_spec.execution_backend,
            "bind_roots": bind_roots,
        }
        if backend_spec.container is not None:
            image_details = {
                "enabled": backend_spec.container.enabled,
                "backend": backend_spec.container.backend,
                "image": backend_spec.container.image,
                "pull_mode": backend_spec.container.pull_mode,
                "image_name": backend_spec.container.image_name,
                "image_root": backend_spec.container.image_root,
            }
            step["container"] = image_details
        if managed:
            step["input_sha256"] = digest
        steps.append(step)
        units.append(
            {
                "unit_id": unit_label,
                "step_count": 1,
                "marker_path": str(marker_path),
                "steps": [step],
            }
        )

    if not steps:
        container_prep = None
    plan = {
        "tool": "feat",
        "stage": stage_name,
        "plan_path": str(output_path(plan_path)),
        "command_script": str(output_path(command_script_path)),
        "output_root": str(output_root),
        "output_data_root": str(output_data_root),
        "container_prep": container_prep,
        "steps": steps,
        "units": units,
        "skipped_rows": skipped_rows,
    }
    runtime_plan_units(plan, require_generated=True)
    pending = _pending_designs(designs, prior_designs, overwrite=overwrite.get("design", False))
    controls = pending_controls(plan)
    if pending and not controls:
        raise ValueError("Existing controls require unchanged FEAT designs. Use fresh plan and command script paths.")
    output_data_root.mkdir(parents=True, exist_ok=True)
    fsf_root.mkdir(parents=True, exist_ok=True)
    unit_marker_root.mkdir(parents=True, exist_ok=True)
    for _, out_dir, _ in targets:
        out_dir.parent.mkdir(parents=True, exist_ok=True)
    for path, data, prior in pending:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
            staged = Path(scratch) / path.name
            staged.write_bytes(data)
            if prior is None:
                if not staged.stat().st_mode & stat.S_IRUSR:
                    raise ValueError(f"New FEAT design needs owner read permission: {path}. Check your umask.")
                os.link(staged, path)
            else:
                staged.chmod(prior.st_mode & 0o600)
                _check_design(path, prior)
                staged.replace(path)
    publish_files(controls)
    return plan


def _input_timing(
    inputs: Mapping, settings: Mapping, derivative: Path, dataset: Path, *, managed: bool,
) -> tuple[Timing, str]:
    bold = Path(inputs["bold_path"])
    digest = ""
    if managed:
        text = [Path(path) for path in inputs["ev_paths_by_name"].values()]
        if inputs.get("confounds_path"):
            text.append(Path(inputs["confounds_path"]))
        digest = input_sha256([bold], text=text)
        unique_nifti_path(bold, tool="FEAT")
    timing = resolve_timing(
        bold, override_tr=settings.get("tr"), metadata_search_roots=[derivative], raw_root=dataset,
    )
    if managed and timing.metadata:
        digest = input_sha256(text=(path for path, _ in timing.metadata), prior=digest)
    return timing, digest


def verify_runtime_inputs(*, manifest: Mapping, workspace_root: Path, plan: dict, unit: dict | None) -> None:
    settings = design_settings(manifest["analysis"]["stage_config"].get("settings", {}))
    derivative = _resolve_manifest_path(workspace_root, manifest["dataset"]["derivative_root"])
    dataset = _resolve_manifest_path(workspace_root, manifest["dataset"]["root"])
    for step in (unit or plan)["steps"]:
        timing, digest = _input_timing(step, settings, derivative, dataset, managed=True)
        if timing.as_dict() != step["timing"]:
            raise ValueError(f"FEAT timing changed for {step['bold_path']}. Check the header and sidecars.")
        verify_input_sha256(step, digest)


def _products(model: FeatFirstLevelModel, waves: int, output_type: str) -> list[str]:
    suffix = ".nii.gz" if output_type == "NIFTI_GZ" else ".nii"
    design = ["design.fsf", "design.mat"]
    images = ["mask", "filtered_func_data", "stats/sigmasquareds"]
    images.extend(f"stats/pe{i}" for i in range(1, waves + 1))
    if model.contrasts:
        design.append("design.con")
        for i in range(1, len(model.contrasts) + 1):
            images.extend((f"stats/cope{i}", f"stats/varcope{i}"))
    return design + [name + suffix for name in images]


def _design_stat(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _check_design(path: Path, prior: os.stat_result | None) -> None:
    # Reading an unchanged FSF can update its access time.
    def revision(info: os.stat_result | None) -> tuple[int, ...] | None:
        if info is None:
            return None
        return (
            info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid, info.st_nlink,
            info.st_size, info.st_mtime_ns, info.st_ctime_ns,
        )

    if revision(_design_stat(path)) != revision(prior):
        raise ValueError(f"FEAT design changed during planning: {path}. Replan.")


def _pending_designs(
    designs: list[tuple[Path, str]], prior: Mapping[Path, os.stat_result | None], *, overwrite: bool,
):
    pending = []
    for path, text in designs:
        data = text.encode()
        info = prior[path]
        _check_design(path, info)
        if info is None:
            pending.append((path, data, None))
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"FEAT design collision: use a regular, unlinked file at {path}.")
        owned = info.st_uid == os.geteuid()
        if owned and not info.st_mode & stat.S_IRUSR:
            raise ValueError(f"FEAT design needs owner read permission: {path}. Use a fresh directory.")
        try:
            if info.st_size == len(data) and path.read_bytes() == data:
                continue
        except PermissionError as exc:
            raise ValueError(f"Cannot read FEAT design: {path}. Check its permissions.") from exc
        if not overwrite:
            raise ValueError(f"Design differs at {path}. Use a fresh directory or set overwrite.design to true.")
        if not owned:
            raise ValueError(f"Cannot replace another owner's FEAT design: {path}. Use a fresh directory.")
        pending.append((path, data, info))
    return pending


def write_command_script(plan: Mapping[str, Any], command_script_path: str | Path) -> Path:
    return write_preview(plan, command_script_path, "feat")


def _resolve_manifest_path(workspace_root: str | Path, value: Any) -> Path:
    candidate = Path(str(value))
    if candidate.is_absolute():
        return candidate.resolve()
    return (Path(workspace_root).resolve() / candidate).resolve()


def _read_batch_rows(
    path: Path, manifest: Mapping[str, Any], stage: Mapping[str, Any]
) -> list[dict[str, str]]:
    batch = manifest["batch"]
    table = read_runtime_table(path, batch)

    selection = manifest.get("selection", {})
    filters = batch.get("filters", {})
    for label, block in (("selection", selection), ("batch.filters", filters)):
        if not isinstance(block, Mapping) or not set(block).issubset(RUN_FIELDS.values()):
            raise ValueError(f"Invalid FEAT {label}. Expected subject_id, session_id, task_id or run_id selectors.")

    selectors = {}
    normalizers = {}
    for prefix, key in RUN_FIELDS.items():
        normalize = lambda value, prefix=prefix: normalize_entity_label(value, prefix=prefix) or ""
        requested = {normalize(value) for value in normalize_filter_values(selection.get(key))}
        filtered = {normalize(value) for value in normalize_filter_values(filters.get(key))}
        if requested and filtered and requested != filtered:
            raise ValueError(f"Conflicting FEAT {key} in selection and batch.filters. Replan with matching selectors.")
        selectors[key] = sorted(requested or filtered) or normalize_filter_values(stage.get(key))
        normalizers[key] = normalize

    rows = filter_manifest_rows(table.rows, selectors, normalizers=normalizers, require_all_values=True)
    if ("source_sha256" in batch or filters) and len(rows) != len(table.rows):
        raise ValueError("FEAT batch contains rows outside the saved selection. Review the batch and replan.")
    return rows


def _resolve_feat_runtime_backend(manifest: Mapping[str, Any]) -> FslRuntimeBackendSpec:
    config, mode = manifest_profile(manifest)
    backend = resolve_fsl_runtime_backend(config, mode=mode)
    environment = build_fsl_headless_env(backend.environment, container=backend.container is not None)
    environment.setdefault("FSLOUTPUTTYPE", "NIFTI_GZ")
    if environment["FSLOUTPUTTYPE"] not in ("NIFTI", "NIFTI_GZ"):
        raise ValueError("Set FSLOUTPUTTYPE to NIFTI or NIFTI_GZ.")
    return replace(backend, environment=environment)


def _build_feat_runtime_command(
    *,
    backend_spec,
    bind_roots: list[str],
    fsf_path: Path,
    runtime_environment: Mapping[str, str],
) -> list[str]:
    if backend_spec.execution_backend == "native":
        return ["feat", str(fsf_path)]
    if backend_spec.container is None:
        raise ValueError(f"FSL backend {backend_spec.execution_backend!r} requires a container specification.")
    shell_command = build_fsl_container_prepare_and_exec_shell(
        backend=backend_spec.execution_backend,
        container=backend_spec.container,
        bind_roots=bind_roots,
        env=runtime_environment,
        command=["feat", str(fsf_path)],
    )
    return ["bash", "-lc", shell_command]


def _build_feat_container_prep_step(
    *,
    backend_spec: FslRuntimeBackendSpec,
    marker_root: Path,
) -> dict[str, Any] | None:
    if backend_spec.execution_backend == "native" or backend_spec.container is None:
        return None
    image_details = resolve_fsl_container_runtime_image(backend_spec.container)
    if not image_details["requires_pull"]:
        return None

    marker_path = marker_root / "_container-ready.txt"
    return {
        "marker_path": str(marker_path),
        "runtime_image": str(image_details["runtime_image"]),
        "image_source": str(image_details["image_reference"]),
        "image_root": str(backend_spec.container.image_root or ""),
        "command": [
            "bash",
            "-lc",
            build_fsl_container_prepare_shell(
                backend=backend_spec.execution_backend,
                container=backend_spec.container,
            ),
        ],
    }


def _execution_backend_spec(
    backend_spec: FslRuntimeBackendSpec,
    *,
    container_prep: Mapping[str, Any] | None,
) -> FslRuntimeBackendSpec:
    if container_prep is None or backend_spec.container is None:
        return backend_spec

    runtime_image = str(container_prep["runtime_image"])
    prepared_container = replace(
        backend_spec.container,
        image=runtime_image,
        pull_mode="never",
    )
    return replace(backend_spec, container=prepared_container)


def _sanitize_unit_id(value: str) -> str:
    sanitized = "".join(character if character.isalnum() or character in {"-", "_"} else "_" for character in value)
    return sanitized or "feat"


def _feat_output_parent(*, row: Mapping[str, Any], entities: Mapping[str, str]) -> Path:
    parts: list[str] = []
    for key in ("subject_id", "session_id"):
        value = _optional_text(row.get(key)) or _optional_text(entities.get(key))
        if value is not None:
            parts.append(value)
    return Path(*parts) if parts else Path()


def _feat_output_stem(bids_base: str, *, output_desc: str | None) -> str:
    if output_desc is None:
        return bids_base
    return f"{bids_base}_desc-{output_desc}"


def _resolve_output_desc(value: Any) -> str | None:
    if value in (None, ""):
        return None
    desc = str(value).strip()
    if not re.fullmatch(r"[A-Za-z0-9]+", desc):
        raise ValueError(f"Unsupported output desc {desc!r}; use only letters and numbers.")
    return desc
