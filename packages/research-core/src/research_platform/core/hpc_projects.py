"""Project-aware HPC resolution helpers for CLI wrappers."""

from __future__ import annotations

from inspect import signature
import os
import stat
from pathlib import Path, PurePosixPath
from typing import Any

from . import bids_batches
from .config import (
    apply_hpc_target_defaults,
    build_data_root_spec,
    default_project_name,
    merge_hpc_target_compute_defaults,
    load_yaml,
    load_project_bundle,
    load_project_record,
    load_workspace_config,
    merge_declared_data_roots,
    merge_workspace_hpc_runtime_compute_defaults,
    project_has_structured_config,
    project_slice,
    resolve_analysis_external_input_root_declarations,
    resolve_bids_dataset_root,
    resolve_bids_input_derivative_root,
    resolve_bids_remote_dataset_root,
    resolve_bids_remote_input_derivative_root,
    resolve_env_value,
    resolve_project_hpc_data_root_declarations,
    resolve_project_notebook_path,
    resolve_project_overlay_data_roots,
    resolve_workspace_hpc_runtime_default,
    validate_project_bundle,
    workspace_root,
)
from .paths import dataset_path, pipeline_path, to_workspace_relative, workspace_paths
from .tool_adapters import (
    input_root_specs,
    load_bids_analysis_tool_adapter,
    load_bids_tool_adapter,
    mapped_input_path,
    remote_input_path,
    remote_input_roots,
)


def build_workspace_hpc_context(project_name: str | None = None) -> dict[str, Any]:
    resolved_root = workspace_root()
    hpc_target = apply_hpc_target_defaults(project_name=None, root=resolved_root)
    workspace = load_workspace_config(resolved_root)
    resolved_project_name = project_name or default_project_name(workspace)
    hpc_target = apply_hpc_target_defaults(project_name=resolved_project_name, root=resolved_root) or hpc_target
    remote_workspace_root = _env_value("RP_REMOTE_WORKSPACE_ROOT")
    if remote_workspace_root is None:
        project_context = build_project_hpc_context(resolved_project_name)
        remote_workspace_root = project_context.get("remote_workspace_root")
    return {
        "workspace_root": resolved_root,
        "workspace": workspace,
        "paths": workspace_paths(resolved_root, workspace),
        "project_name": resolved_project_name,
        "remote_workspace_root": remote_workspace_root,
        "hpc_target": hpc_target,
    }


def _batch_workflow(bundle: dict[str, Any], requested: str, batch: str | None) -> str | None:
    """Resolve a BIDS workflow by declaration, without inferring it from file contents."""
    if batch is not None:
        bids_batches.validate_name(batch)
    preprocessing = bundle.get("preprocessing", {}).get("preprocessing", {})
    analysis = bundle.get("analysis", {}).get("analysis", {})
    defaults = {}
    if preprocessing:
        batch_name = preprocessing.get("default_batch")
        if batch_name is not None and (not isinstance(batch_name, str) or not batch_name.strip()):
            raise ValueError("Set preprocessing.default_batch to a batch name in config/preprocessing.yaml.")
        defaults["preprocess"] = bids_batches.validate_name(batch_name) if batch_name is not None else None
        if requested == "preprocess" and batch in (None, defaults["preprocess"]):
            return "preprocess"
    if analysis:
        settings = analysis.get("defaults")
        stages = analysis.get("stages")
        if not isinstance(settings, dict) or not isinstance(settings.get("stage"), str):
            raise ValueError("Set analysis.defaults.stage in config/analysis.yaml.")
        name = settings["stage"].strip()
        stage = stages.get(name) if isinstance(stages, dict) else None
        batch_name = stage.get("default_batch") if isinstance(stage, dict) else None
        if not isinstance(batch_name, str) or not batch_name.strip():
            raise ValueError(f"Define analysis.stages.{name}.default_batch in config/analysis.yaml.")
        defaults["analysis"] = bids_batches.validate_name(batch_name)

    matches = [name for name, default in defaults.items() if batch and batch == default]
    if requested != "auto":
        if requested not in defaults:
            raise ValueError(f"This project does not define workflow {requested!r}.")
        if matches and requested not in matches:
            raise ValueError(f"Batch {batch!r} belongs to workflow {matches[0]!r}. Check --workflow.")
        return requested
    if len(defaults) <= 1:
        return next(iter(defaults), None)
    if len(matches) == 1:
        return matches[0]
    if batch is None and defaults["preprocess"] and defaults["preprocess"] != defaults["analysis"]:
        return "preprocess"
    raise ValueError("Ambiguous BIDS batch. Choose --workflow preprocess or --workflow analysis.")


def _validate_selected_analysis(context: dict[str, Any], tool: str, adapter: Any) -> None:
    if context["analysis_stage_name"] != "first_level":
        raise ValueError("Set analysis.defaults.stage to first_level for BIDS analysis.")
    if not isinstance(context["analysis_stage"].get("validation", {}), dict):
        raise ValueError("Define analysis.stages.first_level.validation as a mapping in config/analysis.yaml.")
    analysis = context["analysis"]
    defaults = analysis["defaults"]
    if adapter is None:
        raise ValueError(f"Unknown analysis tool {tool!r}. Check analysis.tools in config/analysis.yaml.")
    if not isinstance(analysis["tools"].get(str(defaults.get("tool", ""))), dict):
        raise ValueError("Select an existing analysis.defaults.tool in config/analysis.yaml.")
    if not isinstance(context["analysis_models"].get(str(defaults.get("model_ref", ""))), dict):
        raise ValueError("Select an existing analysis.defaults.model_ref in config/analysis.yaml.")
    inputs = context["analysis_inputs"]
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError("Define analysis.inputs in config/analysis.yaml.")
    for key, config in inputs.items():
        if not isinstance(config, dict):
            raise ValueError(f"Define analysis.inputs.{key} as a mapping in config/analysis.yaml.")
    if adapter.tool_name() != tool:
        raise ValueError(f"Check analysis.tools.{tool}.adapter. It declares tool {adapter.tool_name()!r}.")
    # Preprocessing adapters have the same method names without analysis context.
    try:
        signature(adapter.discover_batch_rows).bind_partial(context=context)
        signature(adapter.expected_remote_input_files).bind_partial(context=context)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Set analysis.tools.{tool}.adapter to a BIDS analysis adapter.") from exc
    model_ref = context["analysis_model_ref"]
    model = context["analysis_model"]
    if not isinstance(model, dict) or not model:
        raise ValueError(f"Check analysis model_ref {model_ref!r} and the model in config/analysis/models.")
    validate_model = getattr(adapter, "validate_model_document", None)
    if callable(validate_model):
        errors = validate_model(model_name=model_ref, document={"model": model})
        if errors:
            raise ValueError(f"Invalid analysis model {model_ref!r}: " + " ".join(errors))


def build_project_hpc_context(
    project_name: str, *, workflow: str | None = None, batch_name: str | None = None
) -> dict[str, Any]:
    """Use workflow="auto" for batch operations. Unscoped calls retain all project roots."""
    hpc_target = apply_hpc_target_defaults(project_name=project_name)
    record = load_project_record(project_name)
    hpc_target = record.get("hpc_target") or hpc_target
    workspace_root = Path(record["workspace_root"]).resolve()
    workspace = record["workspace"]
    project_root = Path(record["project_root"]).resolve()
    project_config = record["project"]
    runtime_default = resolve_workspace_hpc_runtime_default(workspace)
    notebook_path = resolve_project_notebook_path(project_config, workspace_root=workspace_root, project_root=project_root)
    context: dict[str, Any] = {
        "workspace_root": workspace_root,
        "workspace": workspace,
        "paths": workspace_paths(workspace_root, workspace),
        "project_root": project_root,
        "project": project_config,
        "project_kind": "overlay",
        "slice": "overlay",
        "compute": merge_hpc_target_compute_defaults(
            merge_workspace_hpc_runtime_compute_defaults({}, runtime_default),
            hpc_target,
        ),
        "hpc_target": hpc_target,
        "project_roots": [{"label": "project-root", "path": project_root}],
        "data_roots": _build_overlay_data_roots(
            project_config=project_config,
            workspace_root=workspace_root,
            workspace=workspace,
            project_root=project_root,
        ),
        "notebook_path": notebook_path,
        "validation_errors": [],
    }

    if project_has_structured_config(project_root):
        bundle = load_project_bundle(project_name, workspace_root)
        for key in ("preprocessing", "analysis"):
            document = bundle.get(key, {})
            if not isinstance(document, dict) or not isinstance(document.get(key, {}), dict):
                raise ValueError(f"config/{key}.yaml must define a {key} mapping.")
        slice_name = project_slice(bundle)
        if (workflow is not None or batch_name is not None) and slice_name == "bids":
            selected = _batch_workflow(bundle, workflow or "auto", batch_name)
            context["bids_workflow"] = selected
            if selected == "preprocess":
                bundle = bundle | {"analysis": {}, "analysis_models": {}}
            elif selected == "analysis":
                bundle = bundle | {"preprocessing": {}}
        compute_config = bundle["compute"].get("compute", {})
        context.update(
            {
                "project_kind": "bundle",
                "slice": slice_name,
                "compute": compute_config,
                "dataset": bundle["dataset"].get("dataset", {}),
                "preprocessing": bundle["preprocessing"].get("preprocessing", {}),
                "analysis": bundle.get("analysis", {}).get("analysis", {}),
                "analysis_models": bundle.get("analysis_models", {}).get("models", {}),
                "models": bundle.get("models", {}).get("models", {}),
                "hpc_target": bundle.get("hpc_target") or hpc_target,
            }
        )
        if slice_name == "bids":
            validation_errors = list(context.get("validation_errors", []))
            pipeline_value = context["preprocessing"].get("pipeline") or context["analysis"].get("pipeline")
            pipeline_root = pipeline_path(workspace_root, workspace, str(pipeline_value)) if pipeline_value else None
            dataset_root = _safe_resolve_bids_path(resolve_bids_dataset_root, bundle, workspace_root)
            dataset_config = bundle["dataset"].get("dataset", {})
            remote_dataset_root = resolve_bids_remote_dataset_root(bundle)
            pipeline_defaults: dict[str, Any] = {}
            if pipeline_root is not None:
                pipeline_defaults_path = pipeline_root / "config" / "defaults.yaml"
                if pipeline_defaults_path.exists():
                    try:
                        pipeline_defaults = load_yaml(pipeline_defaults_path)
                    except Exception as exc:  # pragma: no cover - defensive
                        validation_errors.append(f"Unable to load pipeline defaults: {pipeline_defaults_path} ({exc})")
            tool_adapter = None
            requires_input_derivative = True
            if context["preprocessing"].get("tool_adapter") is not None:
                try:
                    tool_adapter = load_bids_tool_adapter(context["preprocessing"])
                except ValueError as exc:
                    if workflow == "preprocess" or batch_name:
                        raise
                    validation_errors.append(str(exc))
                else:
                    requires_input_derivative = tool_adapter.requires_input_derivative()
            elif context["analysis"]:
                requires_input_derivative = True
                analysis_defaults = context["analysis"].get("defaults", {})
                analysis_stage_name = str(analysis_defaults.get("stage", "")).strip()
                analysis_stage = context["analysis"].get("stages", {}).get(analysis_stage_name, {})
                analysis_model_ref = str(
                    analysis_stage.get("model_ref") or analysis_defaults.get("model_ref") or ""
                ).strip()
                context["analysis_inputs"] = context["analysis"].get("inputs", {})
                context["analysis_stage_name"] = analysis_stage_name
                context["analysis_stage"] = analysis_stage if isinstance(analysis_stage, dict) else {}
                context["analysis_model_ref"] = analysis_model_ref
                context["analysis_model"] = (
                    context.get("analysis_models", {}).get(analysis_model_ref, {})
                    if analysis_model_ref
                    else {}
                )
                tools = context["analysis"].get("tools", {})
                default_tool_name = str(analysis_stage.get("tool") or analysis_defaults.get("tool", "")).strip()
                tool_entry = tools.get(default_tool_name) if isinstance(tools, dict) else None
                if isinstance(tool_entry, dict):
                    try:
                        tool_adapter = load_bids_analysis_tool_adapter(tool_entry)
                    except ValueError as exc:
                        if context.get("bids_workflow") == "analysis":
                            raise
                        validation_errors.append(str(exc))
                if context.get("bids_workflow") == "analysis":
                    _validate_selected_analysis(context, default_tool_name, tool_adapter)
            if context["analysis"]:
                requires_input_derivative = True
            if requires_input_derivative:
                input_derivative_root = _safe_resolve_bids_path(resolve_bids_input_derivative_root, bundle, workspace_root)
                remote_input_derivative_root = resolve_bids_remote_input_derivative_root(bundle)
            else:
                input_derivative_root = dataset_root
                remote_input_derivative_root = remote_dataset_root
            project_roots = [{"label": "project-root", "path": project_root}]
            if pipeline_root is not None:
                project_roots.append({"label": "pipeline-root", "path": pipeline_root})
            data_roots: list[dict[str, Any]] = []
            if dataset_root is not None:
                data_roots.append(
                    _root_spec(
                        "raw-dataset-root",
                        dataset_root,
                        remote_root=remote_dataset_root,
                        preserve_nested_sync_target=bool(resolve_env_value(dataset_config.get("remote_bids_root"))),
                    )
                )
            if requires_input_derivative and input_derivative_root is not None:
                data_roots.append(
                    _root_spec(
                        "input-derivative-root",
                        input_derivative_root,
                        remote_root=remote_input_derivative_root,
                        preserve_nested_sync_target=bool(
                            resolve_env_value(dataset_config.get("remote_input_derivative_root"))
                        ),
                    )
                )
            context.update(
                {
                    "pipeline_root": pipeline_root,
                    "pipeline_defaults": pipeline_defaults,
                    "tool_adapter": tool_adapter,
                    "dataset_root": dataset_root,
                    "input_derivative_root": input_derivative_root,
                    "remote_dataset_root": remote_dataset_root,
                    "remote_input_derivative_root": remote_input_derivative_root,
                    "requires_input_derivative": requires_input_derivative,
                    "project_roots": project_roots,
                    "data_roots": data_roots,
                    "validation_errors": _dedupe_validation_errors(validation_errors),
                }
            )
        elif slice_name == "tabular":
            tabular_context: dict[str, Any] = {"data_roots": []}
            primary_dataset = context["dataset"].get("primary")
            if primary_dataset is not None:
                dataset_root = dataset_path(workspace_root, workspace, str(primary_dataset))
                tabular_context["dataset_root"] = dataset_root
                tabular_context["data_roots"].append(_root_spec("dataset-root", dataset_root))

            canonical_dataset = context["dataset"].get("canonical_dataset")
            canonical_features_root_value = context["dataset"].get("canonical_features_root")
            if canonical_dataset is not None:
                canonical_dataset_root = dataset_path(workspace_root, workspace, str(canonical_dataset))
                tabular_context["canonical_dataset_root"] = canonical_dataset_root
                if canonical_features_root_value is not None:
                    canonical_features_root = canonical_dataset_root / str(canonical_features_root_value)
                    tabular_context["canonical_features_root"] = canonical_features_root
                    tabular_context["data_roots"].append(_root_spec("canonical-features-root", canonical_features_root))

            context.update(tabular_context)

        # Check the selected adapter before project validation invokes its hooks.
        context["validation_errors"] = [
            *validate_project_bundle(bundle, root=workspace_root),
            *context["validation_errors"],
        ]

    if workflow not in (None, "auto") and context.get("slice") != "bids":
        raise ValueError("--workflow is available only for BIDS projects.")

    declared_data_roots, declaration_errors = resolve_project_hpc_data_root_declarations(
        project_config,
        workspace_root=workspace_root,
        project_root=project_root,
        require_remote_root=False,
    )
    analysis_external_roots: list[dict[str, Any]] = []
    analysis_external_root_errors: list[str] = []
    if isinstance(context.get("analysis"), dict) and context.get("slice") == "bids":
        analysis_external_roots, analysis_external_root_errors = resolve_analysis_external_input_root_declarations(
            context["analysis"],
            workspace_root=workspace_root,
            project_root=project_root,
            require_remote_root=False,
        )
        context["analysis_input_roots"] = {
            str(root_spec["name"]): dict(root_spec)
            for root_spec in analysis_external_roots
            if root_spec.get("name")
        }
    else:
        context["analysis_input_roots"] = {}

    merged_data_roots, merge_errors = merge_declared_data_roots(
        context.get("data_roots", []),
        [*declared_data_roots, *analysis_external_roots],
        conflict_label="Project data roots",
    )
    adapter_data_roots = adapter_data_root_declarations(context=context)
    merged_data_roots, adapter_merge_errors = merge_declared_data_roots(
        merged_data_roots,
        adapter_data_roots,
        conflict_label="Adapter data roots",
    )
    if workflow and context.get("tool_adapter") is not None:
        root_errors = [*declaration_errors, *merge_errors, *analysis_external_root_errors, *adapter_merge_errors]
        if root_errors:
            raise ValueError("Invalid data root mapping: " + " ".join(root_errors))
    context["data_roots"] = merged_data_roots
    context["analysis_adapter_data_roots"] = adapter_data_roots
    context["validation_errors"] = _dedupe_validation_errors(
        [
            *context.get("validation_errors", []),
            *declaration_errors,
            *merge_errors,
            *analysis_external_root_errors,
            *adapter_merge_errors,
        ]
    )

    remote_workspace_root = _resolve_remote_setting(context.get("compute", {}), "remote_workspace_root") or _env_value(
        "RP_REMOTE_WORKSPACE_ROOT"
    )
    remote_artifacts_root = _resolve_remote_setting(context.get("compute", {}), "remote_artifacts_root") or _env_value(
        "RP_REMOTE_ARTIFACTS_ROOT"
    )
    context["remote_workspace_root"] = remote_workspace_root
    context["remote_artifacts_root"] = remote_artifacts_root
    context["notebook_remote_path"] = _resolve_remote_path(
        notebook_path,
        workspace_root=workspace_root,
        remote_workspace_root=remote_workspace_root,
    )
    return context


def adapter_input_paths(
    context: dict[str, Any], rows: list[dict[str, str]], *, sources: list[tuple[Path, str]] | None
) -> list[list[str]]:
    """Only an explicit batch hook can supply the local sources for selected sync."""
    adapter = context["tool_adapter"]
    kwargs: dict[str, Any] = {
        "derivative_root": str(context["input_derivative_root"]),
        "remote_derivative_root": str(context["remote_input_derivative_root"]),
    }
    if not callable(getattr(type(adapter), "expected_remote_input_pairs", None)):
        if sources is not None:
            raise ValueError(
                "--selected-only requires an adapter that supplies exact local and remote input pairs. "
                "Use hpc verify data to check destinations only."
            )
        if context.get("analysis"):
            kwargs["context"] = context
        return [adapter.expected_remote_input_files(**kwargs, row=row) for row in rows]

    groups = adapter.expected_remote_input_pairs(**kwargs, rows=rows, context=context)
    if not isinstance(groups, list) or len(groups) != len(rows):
        raise ValueError("The adapter must return one ordered input group for each selected batch row.")
    for group in groups:
        if not isinstance(group, list) or any(
            not isinstance(pair, tuple) or len(pair) != 2 or not isinstance(pair[0], Path)
            or not isinstance(pair[1], str) for pair in group
        ):
            raise ValueError("Each adapter input group must list exact (local Path, remote path string) pairs.")
        if sources is not None:
            sources.extend(group)
    return [[remote for _, remote in group] for group in groups]


def selected_source_identity(path: Path) -> tuple[int, ...]:
    try:
        info = path.lstat()
        if stat.S_ISREG(info.st_mode) and path == path.resolve(strict=True):
            return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    except (OSError, RuntimeError):
        pass
    raise ValueError(f"Selected source changed or is not a regular file: {path}")


def selected_sync_entries(
    context: dict[str, Any], pairs: list[tuple[Path, str]], auxiliary_paths: list[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    entries: list[dict[str, Any]] = []
    omissions = [f"{path} (auxiliary)" for path in auxiliary_paths]
    local_root = Path(context["input_derivative_root"]).resolve()
    remote_root = remote_input_path(context["remote_input_derivative_root"])
    roots = remote_input_roots(context)
    disabled = {
        Path(spec["path"]).resolve() for spec in input_root_specs(context)
        if spec.get("sync_enabled", True) is not True
    }
    for source, destination in dict.fromkeys(pairs):
        remote = remote_input_path(destination)
        if not source.is_relative_to(local_root):
            omissions.append(f"{remote} (outside selected input root)")
        elif any(source.is_relative_to(root) for root in disabled):
            omissions.append(f"{remote} (sync disabled)")
        elif (
            remote != remote_root.joinpath(*source.relative_to(local_root).parts)
            or remote != mapped_input_path(source, roots)
        ):
            omissions.append(f"{remote} (separate destination)")
        elif source.is_dir():
            omissions.append(f"{remote} (directory)")
        else:
            entries.append({
                "label": "selected-input", "kind": "file", "source": str(source),
                "source_identity": selected_source_identity(source),
                "destination": str(remote), "exclude_files": [], "sync_scope": "data",
            })
    return entries, omissions


def default_notebook_launch_path(context: dict[str, Any]) -> Path:
    notebook_path = context.get("notebook_path")
    if notebook_path is not None:
        return Path(notebook_path)
    return Path(context["project_root"])


def notebook_launch_target(context: dict[str, Any]) -> str:
    path = default_notebook_launch_path(context)
    remote_path = _resolve_remote_path(
        path,
        workspace_root=Path(context["workspace_root"]),
        remote_workspace_root=context.get("remote_workspace_root"),
    )
    if remote_path:
        return remote_path
    return to_workspace_relative(path, context["workspace_root"])


def _build_overlay_data_roots(
    *,
    project_config: dict[str, Any],
    workspace_root: Path,
    workspace: dict[str, Any],
    project_root: Path,
) -> list[dict[str, Any]]:
    roots = resolve_project_overlay_data_roots(
        project_config,
        workspace_root=workspace_root,
        project_root=project_root,
        workspace_config=workspace,
    )
    labels = _overlay_labels(project_config, workspace_root=workspace_root, project_root=project_root)
    return [_root_spec(labels.get(path, "data-root"), path) for path in roots]


def _overlay_labels(
    project_config: dict[str, Any],
    *,
    workspace_root: Path,
    project_root: Path,
) -> dict[Path, str]:
    labels: dict[Path, str] = {}
    overlay = project_config.get("overlay")
    if not isinstance(overlay, dict):
        return labels
    private_data_root = overlay.get("private_data_root")
    if private_data_root:
        labels[_resolve_overlay_path(private_data_root, workspace_root=workspace_root, project_root=project_root)] = (
            "private-data-root"
        )
    raw_inputs = overlay.get("raw_inputs")
    if isinstance(raw_inputs, dict):
        for key, value in raw_inputs.items():
            if value:
                labels[_resolve_overlay_path(value, workspace_root=workspace_root, project_root=project_root)] = (
                    _overlay_root_label(key)
                )
    return labels


def _overlay_root_label(value: object) -> str:
    label = str(value).replace("_", "-")
    if label.endswith("-root"):
        return label
    return f"{label}-root"


def _resolve_overlay_path(value: str | Path, *, workspace_root: Path, project_root: Path) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    workspace_candidate = (workspace_root / candidate).resolve()
    if workspace_candidate.exists():
        return workspace_candidate
    return (project_root / candidate).resolve()


def _root_spec(
    label: str,
    path: Path,
    *,
    remote_root: str | None = None,
    sync_enabled: bool = True,
    preserve_nested_sync_target: bool = False,
) -> dict[str, Any]:
    return build_data_root_spec(
        label,
        path,
        remote_root=remote_root,
        sync_enabled=sync_enabled,
        preserve_nested_sync_target=preserve_nested_sync_target,
    )


def _apply_declared_hpc_data_roots(
    existing_roots: list[dict[str, Any]],
    declared_roots: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    return merge_declared_data_roots(
        existing_roots,
        declared_roots,
        conflict_label="Project data roots",
    )


def _resolve_remote_setting(compute_config: dict[str, Any], key: str) -> str | None:
    slurm_config = compute_config.get("slurm")
    if not isinstance(slurm_config, dict):
        return None
    return resolve_env_value(slurm_config.get(key))


def _env_value(name: str) -> str | None:
    return resolve_env_value(os.environ.get(name))


def _resolve_remote_path(
    path: Path | None,
    *,
    workspace_root: Path,
    remote_workspace_root: str | None,
) -> str | None:
    if path is None or not remote_workspace_root:
        return None
    try:
        relative = Path(path).resolve().relative_to(workspace_root)
    except ValueError:
        return None
    return str(PurePosixPath(remote_workspace_root) / relative.as_posix())


def _safe_resolve_bids_path(
    resolver: Any,
    bundle: dict[str, Any],
    workspace_root: Path,
) -> Path | None:
    try:
        resolved = resolver(bundle, root=workspace_root)
    except Exception:  # pragma: no cover - defensive
        return None
    return Path(resolved).resolve()


def _dedupe_validation_errors(errors: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for error in errors:
        normalized = str(error).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return deduped


def adapter_data_root_declarations(*, context: dict[str, Any]) -> list[dict[str, Any]]:
    adapter = context.get("tool_adapter")
    if adapter is None:
        return []

    try:
        sync_entries = adapter.sync_entries(
            workspace_root=str(Path(context["workspace_root"]).resolve()),
            context=context,
        )
    except Exception:  # pragma: no cover - defensive
        return []

    workspace_root = Path(context["workspace_root"]).resolve()
    resolved: list[dict[str, Any]] = []
    for entry in sync_entries:
        if str(entry.get("sync_scope", "project")) != "data":
            continue
        kind = str(entry.get("kind", "directory")).strip() or "directory"
        if kind != "directory":
            continue
        source = entry.get("source")
        if source is None:
            continue
        source_path = _resolve_sync_entry_source_path(workspace_root, source)
        if source_path is None:
            continue
        resolved.append(
            build_data_root_spec(
                str(entry.get("label", "data-root")),
                source_path,
                remote_root=_optional_sync_entry_destination(entry.get("destination")),
                sync_enabled=bool(entry.get("sync_enabled", True)),
                preserve_nested_sync_target=bool(entry.get("preserve_nested_sync_target", False)),
                source="adapter.sync_entries",
            )
        )
    return resolved


def _resolve_sync_entry_source_path(workspace_root: Path, value: Any) -> Path | None:
    text = str(value).strip()
    if not text:
        return None
    candidate = Path(text)
    if candidate.is_absolute():
        return candidate.resolve()
    return (workspace_root / candidate).resolve()


def _optional_sync_entry_destination(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
