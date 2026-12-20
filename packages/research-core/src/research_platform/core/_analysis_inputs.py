"""Shared project, configuration and root resolution for managed analysis."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

from . import manifests
from .config import ConfigurationParseError, load_yaml, resolve_env_value
from .config_values import _local_config_path
from .paths import to_workspace_relative


class AnalysisInputError(ValueError):
    """A managed analysis selection error with a structured diagnostic."""

    def __init__(self, payload: dict[str, Any]):
        self.payload = payload
        super().__init__(payload["error"])


def _analysis_roi_project_context(record: dict[str, Any], *, project_name: str) -> dict[str, Any]:
    resolved_root = Path(record["workspace_root"])
    workspace = record["workspace"]
    project_root_path = Path(record["project_root"])
    analysis_config_dir = project_root_path / "config" / "analysis"
    return {
        "workspace_root": resolved_root,
        "workspace": workspace,
        "project_name": project_name,
        "project_root": project_root_path,
        "analysis_config_dir": analysis_config_dir,
        "roi_sets_dir": analysis_config_dir / "roi_sets",
        "transform_sets_dir": analysis_config_dir / "roi_transforms",
        "extraction_sets_dir": analysis_config_dir / "extraction_sets",
    }


def _analysis_mvpa_project_context(context: dict[str, Any]) -> dict[str, Any]:
    project_root = Path(context["project_root"])
    context["mvpa_sets_dir"] = Path(context["analysis_config_dir"]) / "mvpa"
    context["mvpa_tables_dir"] = Path(context["analysis_config_dir"]) / "mvpa_tables"
    context["mvpa_figures_dir"] = Path(context["analysis_config_dir"]) / "mvpa_figures"
    context["mvpa_rdms_dir"] = Path(context["analysis_config_dir"]) / "mvpa_rdms"
    context["mvpa_publication_dir"] = Path(context["analysis_config_dir"]) / "mvpa_publication"
    context["mvpa_derivatives_dir"] = Path(context["analysis_config_dir"]) / "mvpa_derivatives"
    context["bundles_dir"] = Path(context["analysis_config_dir"]) / "bundles"
    context["cohorts_path"] = project_root / "config" / "cohorts.yaml"
    context["batches_dir"] = project_root / "manifests" / "batches"
    return context


def _analysis_roi_root_refs(context: dict[str, Any]) -> dict[str, Path]:
    workspace_root_path = Path(context["workspace_root"])
    project_root_path = Path(context["project_root"])
    workspace_config = context["workspace"]
    configured_paths = _analysis_roi_workspace_paths(workspace_root_path, workspace_config)
    root_refs: dict[str, Path] = {
        "workspace_root": workspace_root_path,
        "project_root": project_root_path,
        "project_config_root": project_root_path / "config",
        "analysis_config_root": project_root_path / "config" / "analysis",
        "roi_config_root": project_root_path / "config" / "analysis",
        "project_roi_root": project_root_path / "config" / "analysis",
        "artifacts_root": configured_paths.get("artifacts_root", workspace_root_path / "artifacts"),
        "artifact_root": configured_paths.get("artifacts_root", workspace_root_path / "artifacts"),
        "datasets_root": configured_paths.get("datasets_root", workspace_root_path / "datasets"),
        "project_derivatives_root": project_root_path / "derivatives",
        "dataset_derivatives_root": project_root_path / "derivatives",
        "bids_derivatives_root": project_root_path / "derivatives",
    }
    for name, path in configured_paths.items():
        root_refs[str(name)] = Path(path)

    dataset_config_path = project_root_path / "config" / "dataset.yaml"
    if dataset_config_path.exists():
        dataset_document = load_yaml(dataset_config_path)
        dataset_config = dataset_document.get("dataset", dataset_document) if isinstance(dataset_document, dict) else {}
        if isinstance(dataset_config, dict):
            _add_analysis_roi_dataset_roots(root_refs, dataset_config, workspace_root=workspace_root_path, workspace=workspace_config)

    analysis_path = project_root_path / "config" / "analysis.yaml"
    if analysis_path.exists():
        analysis_document = load_yaml(analysis_path)
        analysis_config = analysis_document.get("analysis", analysis_document) if isinstance(analysis_document, dict) else {}
        if isinstance(analysis_config, dict):
            _add_analysis_roi_external_roots(root_refs, analysis_config, workspace_root=workspace_root_path, project_root=project_root_path)

    return {name: _analysis_roi_lexical_absolute_path(path) for name, path in root_refs.items()}


def _analysis_roi_workspace_paths(workspace_root: Path, workspace: dict[str, Any]) -> dict[str, Path]:
    """Resolve ROI named roots lexically so output preflight can see symlinks."""

    raw_paths = workspace.get("paths", {})
    if not isinstance(raw_paths, dict):
        return {}
    paths: dict[str, Path] = {}
    for name, raw_value in raw_paths.items():
        value = resolve_env_value(raw_value)
        if value is not None:
            paths[str(name)] = _resolve_analysis_roi_declared_path(
                value,
                setting="paths.artifacts_root" if name == "artifacts_root" else "workspace paths",
                workspace_root=workspace_root,
                project_root=workspace_root,
            )
    return paths


def _add_analysis_roi_dataset_roots(
    root_refs: dict[str, Path],
    dataset_config: dict[str, Any],
    *,
    workspace_root: Path,
    workspace: dict[str, Any],
) -> None:
    primary = _normalize_optional_value(dataset_config.get("primary"))
    dataset_root_path: Path | None = None
    if primary is not None:
        configured_dataset = workspace.get("datasets", {}).get(primary)
        if configured_dataset is not None:
            configured_value = resolve_env_value(configured_dataset)
            dataset_root_path = (
                _resolve_analysis_roi_declared_path(
                    configured_value,
                    setting="workspace dataset path",
                    workspace_root=workspace_root,
                    project_root=workspace_root,
                )
                if configured_value is not None
                else None
            )
        if dataset_root_path is None:
            dataset_root_path = root_refs.get("datasets_root", workspace_root / "datasets") / primary
        root_refs["dataset_root"] = dataset_root_path
    bids_root = resolve_env_value(dataset_config.get("bids_root"))
    if bids_root:
        root_refs["bids_root"] = _resolve_analysis_roi_declared_path(
            bids_root, setting="dataset.bids_root", workspace_root=workspace_root, project_root=workspace_root,
        )
    elif dataset_root_path is not None:
        root_refs["bids_root"] = dataset_root_path
    bids_root_path = root_refs.get("bids_root")

    derivatives_root = resolve_env_value(
        dataset_config.get("derivatives_root")
        or dataset_config.get("bids_derivatives_root")
        or dataset_config.get("dataset_derivatives_root")
    )
    if derivatives_root:
        resolved_derivatives_root = _resolve_analysis_roi_declared_path(
            derivatives_root,
            setting="dataset derivatives root",
            workspace_root=workspace_root,
            project_root=workspace_root,
        )
    elif bids_root_path is not None:
        resolved_derivatives_root = Path(bids_root_path) / "derivatives"
    else:
        resolved_derivatives_root = None
    if resolved_derivatives_root is not None:
        root_refs["dataset_derivatives_root"] = resolved_derivatives_root
        root_refs["bids_derivatives_root"] = resolved_derivatives_root
        root_refs["project_derivatives_root"] = resolved_derivatives_root

    derivative_root = resolve_env_value(dataset_config.get("input_derivative_root"))
    if derivative_root:
        resolved_derivative_root = _resolve_analysis_roi_declared_path(
            derivative_root,
            setting="dataset.input_derivative_root",
            workspace_root=workspace_root,
            project_root=workspace_root,
        )
    elif dataset_root_path is not None and _normalize_optional_value(dataset_config.get("input_derivative")) is not None:
        resolved_derivative_root = dataset_root_path / "derivatives" / str(dataset_config["input_derivative"])
    else:
        resolved_derivative_root = None
    if resolved_derivative_root is not None:
        root_refs["derivative_root"] = resolved_derivative_root
        root_refs["input_derivative_root"] = resolved_derivative_root


def _add_analysis_roi_external_roots(
    root_refs: dict[str, Path],
    analysis_config: dict[str, Any],
    *,
    workspace_root: Path,
    project_root: Path,
) -> None:
    external_roots = analysis_config.get("external_input_roots")
    if isinstance(external_roots, dict):
        for name, declaration in external_roots.items():
            if not isinstance(declaration, dict):
                continue
            local_root = resolve_env_value(declaration.get("local_root"))
            if local_root:
                root_refs[str(name)] = _resolve_analysis_roi_declared_path(
                    local_root,
                    setting="external_input_roots local_root",
                    workspace_root=workspace_root,
                    project_root=project_root,
                )


def _resolve_analysis_roi_declared_path(
    value: str, *, workspace_root: Path, project_root: Path, setting: str = "analysis root",
) -> Path:
    candidate = _local_config_path(value, setting)
    if candidate.is_absolute():
        return _analysis_roi_lexical_absolute_path(candidate)
    workspace_candidate = _analysis_roi_lexical_absolute_path(workspace_root / candidate)
    if workspace_candidate.exists():
        return workspace_candidate
    return _analysis_roi_lexical_absolute_path(project_root / candidate)


def _analysis_roi_lexical_absolute_path(value: str | Path) -> Path:
    return Path(os.path.abspath(str(Path(value).expanduser())))


def _analysis_bundle_functions() -> tuple[Any, Any]:
    from .analysis_workflow import resolve_analysis_bundle, validate_analysis_bundle_document

    return validate_analysis_bundle_document, resolve_analysis_bundle


def _normalize_analysis_bundle_name(name: str) -> str:
    normalized = _normalize_roi_config_name(name, label="analysis bundle")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", normalized):
        raise AnalysisInputError(
            {
                "error": (
                    f"Invalid analysis bundle name {name!r}. Start with a letter or number and use only "
                    "letters, numbers, dots, underscores, and hyphens."
                )
            },
        )
    return normalized


def _analysis_bundle_config_path(*, context: dict[str, Any], name: str) -> Path:
    return Path(context["bundles_dir"]) / f"{name}.yaml"


def _analysis_bundle_path(*, context: dict[str, Any], name: str) -> Path:
    path = _analysis_bundle_config_path(context=context, name=name)
    if path.is_file():
        return path
    expected_path = to_workspace_relative(path, context["workspace_root"])
    next_step = f"rp analysis bundle init {name} --project {context['project_name']}"
    raise AnalysisInputError(
        {
            "error": (
                f"Analysis bundle {name!r} was not found at {expected_path}. "
                f"Initialize it with: {next_step}"
            ),
            "name": name,
            "expected_path": expected_path,
            "next_step": next_step,
        },
    )


def _analysis_bundle_selected_batch_name(
    document: dict[str, Any],
    cohorts_document: dict[str, Any],
) -> str | None:
    payload = document.get("analysis_bundle")
    if not isinstance(payload, dict):
        payload = document
    selection = payload.get("selection") if isinstance(payload, dict) else None
    if not isinstance(selection, dict):
        return None
    batch_name = _normalize_optional_value(selection.get("batch"))
    if batch_name is not None:
        return batch_name
    cohort_name = _normalize_optional_value(selection.get("cohort"))
    cohorts = cohorts_document.get("cohorts")
    cohort = cohorts.get(cohort_name) if isinstance(cohorts, dict) and cohort_name is not None else None
    return _normalize_optional_value(cohort.get("batch")) if isinstance(cohort, dict) else None


def _analysis_bundle_selected_cohort_name(document: dict[str, Any]) -> str | None:
    payload = document.get("analysis_bundle")
    if not isinstance(payload, dict):
        payload = document
    selection = payload.get("selection") if isinstance(payload, dict) else None
    return _normalize_optional_value(selection.get("cohort")) if isinstance(selection, dict) else None


def _resolve_analysis_bundle(
    *,
    context: dict[str, Any],
    bundle_name: str,
    document: dict[str, Any],
) -> Any:
    cohorts_document: dict[str, Any] = {"cohorts": {}}
    cohorts_path = Path(context["cohorts_path"])
    if _analysis_bundle_selected_cohort_name(document) is not None and cohorts_path.exists():
        cohorts_document = load_yaml(cohorts_path, resolve_env=False)
    if not isinstance(cohorts_document, dict):
        raise AnalysisInputError({"error": "config/cohorts.yaml must contain a mapping."})

    batch_tables: dict[str, Any] = {}
    selected_batch_name = _analysis_bundle_selected_batch_name(document, cohorts_document)
    if selected_batch_name is not None and re.fullmatch(r"[A-Za-z0-9_.-]+", selected_batch_name):
        batch_path = Path(context["batches_dir"]) / f"{selected_batch_name}.tsv"
        if batch_path.exists():
            try:
                batch_tables[selected_batch_name] = manifests.read_manifest_table(batch_path)
            except (OSError, ValueError):
                expected_path = to_workspace_relative(batch_path, context["workspace_root"])
                raise AnalysisInputError(
                    {
                        "error": (
                            f"Selected batch {selected_batch_name!r} is not a valid TSV manifest "
                            f"at {expected_path}."
                        ),
                        "batch": selected_batch_name,
                        "expected_path": expected_path,
                    },
                ) from None
    available_components = {
        "roi_set": tuple(
            sorted(
                path.stem
                for path in Path(context["roi_sets_dir"]).glob("*.yaml")
                if path.is_file()
            )
        ),
        "extraction_set": tuple(
            sorted(
                path.stem
                for path in Path(context["extraction_sets_dir"]).glob("*.yaml")
                if path.is_file()
            )
        ),
        "mvpa_set": tuple(
            sorted(
                path.stem
                for path in Path(context["mvpa_sets_dir"]).glob("*.yaml")
                if path.is_file()
            )
        ),
    }
    _validate_document, resolve_bundle = _analysis_bundle_functions()
    return resolve_bundle(
        document,
        cohorts_document=cohorts_document,
        batch_tables=batch_tables,
        available_components=available_components,
        expected_name=bundle_name,
    )


def _normalize_roi_config_name(name: str, *, label: str) -> str:
    normalized = _normalize_optional_value(name)
    if normalized is None:
        raise AnalysisInputError({"error": f"{label} name must be a non-empty string."})
    if normalized != Path(normalized).name or normalized.endswith(".yaml") or "/" in normalized or "\\" in normalized:
        raise AnalysisInputError({"error": f"Invalid {label} name {name!r}."})
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", normalized):
        raise AnalysisInputError(
            {
                "error": (
                    f"Invalid {label} name {name!r}. Use only letters, numbers, dots, underscores, and hyphens."
                )
            },
        )
    return normalized


def _analysis_roi_set_config_path(*, context: dict[str, Any], name: str) -> Path:
    return Path(context["roi_sets_dir"]) / f"{name}.yaml"


def _raise_missing_analysis_roi_config(
    *,
    context: dict[str, Any],
    name: str,
    path: Path,
    label: str,
    next_step: str | None = None,
) -> None:
    expected_path = to_workspace_relative(path, context["workspace_root"])
    message = f"{label} {name!r} was not found at {expected_path}."
    if next_step is not None:
        message = f"{message} Initialize it with: {next_step}"
    payload = {
        "error": message,
        "name": name,
        "expected_path": expected_path,
    }
    if next_step is not None:
        payload["next_step"] = next_step
    raise AnalysisInputError(payload)


def _analysis_mvpa_set_config_path(*, context: dict[str, Any], name: str) -> Path:
    return Path(context["mvpa_sets_dir"]) / f"{name}.yaml"


def _analysis_mvpa_set_path(*, context: dict[str, Any], name: str) -> Path:
    path = _analysis_mvpa_set_config_path(context=context, name=name)
    if not path.exists():
        _raise_missing_analysis_roi_config(
            context=context,
            name=name,
            path=path,
            label="MVPA set",
            next_step=(
                f"rp analysis mvpa init {name} --project {context['project_name']} "
                "--template materialized-crossnobis"
            ),
        )
    return path


def _analysis_mvpa_root_refs(context: dict[str, Any]) -> dict[str, Path]:
    root_refs = _analysis_roi_root_refs(context)
    mvpa_config_root = Path(context["mvpa_sets_dir"])
    root_refs["mvpa_config_root"] = mvpa_config_root
    root_refs["project_mvpa_root"] = mvpa_config_root
    return {name: _analysis_roi_lexical_absolute_path(path) for name, path in root_refs.items()}


def _unique_messages(values: list[Any]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        text = str(value)
        if text not in seen:
            unique.append(text)
            seen.add(text)
    return unique


def _json_path_mapping(paths: dict[str, Path]) -> dict[str, str]:
    return {name: str(path) for name, path in sorted(paths.items())}


def _load_analysis_roi_document(path: Path, *, config_label: str, resolve_env: bool = True) -> dict[str, Any]:
    label = f"{config_label} file {path.name}"
    try:
        document = load_yaml(path, resolve_env=resolve_env)
    except ConfigurationParseError as exc:
        raise ConfigurationParseError(f"{label}. {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ConfigurationParseError(f"Save {label} as UTF-8 text.") from exc
    except OSError as exc:
        raise ConfigurationParseError(f"Cannot read {label}. Check the file and permissions.") from exc
    except json.JSONDecodeError as exc:
        raise ConfigurationParseError(
            f"Invalid JSON in {label} at line {exc.lineno}. Check quotes, commas and brackets."
        ) from exc
    except (ValueError, RecursionError) as exc:
        line = re.search(r" at line [0-9]+\.$", str(exc))
        location = line[0] if line else "."
        raise ConfigurationParseError(
            f"Invalid configuration in {label}{location} Check mapping separators and two-space indentation. "
            "For a list of mappings, put the dash on its own line."
        ) from exc
    if not isinstance(document, dict):
        raise AnalysisInputError({"error": f"{config_label} file {path.name} must contain a mapping."})
    return document


def _normalize_optional_value(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    return normalized or None
