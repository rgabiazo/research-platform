"""Slice-aware HPC provision planning helpers."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from research_platform.hpc.exclusions import capture_exclusions, exclusion_path, exclusion_values, read_exclusion

from .paths import path_exists_within_workspace, to_workspace_relative
from .tool_adapters import load_bids_tool_adapter

_GLOBAL_EXCLUDE = "ops/sync/rsync/exclude.txt"
_COMMON_EXCLUDE = "ops/sync/rsync/exclude.common.txt"
_PROJECT_OVERLAY_EXCLUDE = "ops/sync/rsync/exclude.project-overlay.txt"
_NEURO_BIDS_EXCLUDE = "ops/sync/rsync/exclude.neuro-bids.txt"
_TABULAR_ML_EXCLUDE = "ops/sync/rsync/exclude.tabular-ml.txt"
_WORKSPACE_EXCLUDE = "ops/sync/rsync/exclude.workspace.txt"
_OPTIONAL_EXCLUDES = {_COMMON_EXCLUDE, _PROJECT_OVERLAY_EXCLUDE, _TABULAR_ML_EXCLUDE}


def require_provision_exclusions(provision: dict) -> None:
    """Refuse reuse of Core bulk transfers that omitted required rules."""
    if provision.get("kind") != "workspace-sync-plan":
        return
    for scope in provision["scopes"]:
        for entry in scope["entries"]:
            candidates = exclusion_values(entry.get("exclude_candidates"))
            active = exclusion_values(entry.get("exclude_files"))
            required = [_GLOBAL_EXCLUDE]
            if entry["label"] == "raw-dataset-root":
                required.append(_NEURO_BIDS_EXCLUDE)
            optional = set()
            if scope["name"] == "common":
                if entry["label"] == "project-overlay":
                    optional.add(_PROJECT_OVERLAY_EXCLUDE)
                if entry["label"] in {"ops-root", "research-core", "research-hpc", "research-utils"}:
                    optional.add(_COMMON_EXCLUDE)
            if scope["name"] == "tabular-ml" and entry["label"] in {"research-analysis", "research-ml"}:
                optional.add(_TABULAR_ML_EXCLUDE)
            required.extend(name for name in candidates if name not in optional)
            for name in required:
                if name not in candidates or name not in active:
                    raise ValueError(
                        f"Missing required transfer exclusion file {name} for {entry['label']}. Review and replan."
                    )


def build_provision_plan(
    *, context: dict[str, Any], manifest: dict[str, Any], review_exclusions: bool = False,
) -> dict[str, Any]:
    scopes = [build_common_sync_scope(context=context, manifest=manifest, review_exclusions=review_exclusions)]
    if manifest["slice"] == "bids":
        scopes.append(build_bids_tool_sync_scope(context=context, manifest=manifest, review_exclusions=review_exclusions))
    elif manifest["slice"] == "tabular":
        scopes.append(build_tabular_ml_sync_scope(context=context, manifest=manifest, review_exclusions=review_exclusions))
    else:
        raise ValueError(f"Unsupported provision slice: {manifest['slice']}")
    selected_scopes = [scope for scope in scopes if scope["entries"]]
    return {
        "phase": "2A",
        "kind": "workspace-sync-plan",
        "remote_workspace_root": manifest.get("hpc", {}).get("remote_workspace_root", ""),
        "selected_scopes": [scope["name"] for scope in selected_scopes],
        "scopes": selected_scopes,
    }


def build_project_sync_plan(*, context: dict[str, Any]) -> dict[str, Any]:
    manifest = {"slice": context.get("slice", "overlay")}
    entries = list(build_common_sync_scope(context=context, manifest=manifest)["entries"])
    slice_name = context.get("slice")
    if slice_name == "bids":
        entries.extend(build_bids_tool_sync_scope(context=context, manifest=manifest, include_data=False)["entries"])
    elif slice_name == "tabular":
        workspace = Path(context["workspace_root"]).resolve()
        entries.extend(_scope_entries(workspace, _build_tabular_package_entries(workspace), review_exclusions=False))
    return {
        "kind": "project-sync-plan",
        "entries": entries,
    }


def build_project_data_sync_plan(*, context: dict[str, Any]) -> dict[str, Any]:
    workspace_root = Path(context["workspace_root"]).resolve()
    entries: list[dict[str, Any]] = []
    for root_spec in _dedupe_nested_root_specs(context.get("data_roots", [])):
        if not root_spec.get("sync_enabled", True):
            continue
        entry = build_data_sync_entry(
            workspace_root=workspace_root,
            source=root_spec["path"],
            remote_root=root_spec.get("remote_root"),
            exclude_files=_data_exclusions(str(root_spec["label"])),
            label=str(root_spec["label"]),
        )
        if entry:
            entries.append(entry)
    return {
        "kind": "data-sync-plan",
        "entries": _scope_entries(workspace_root, entries, review_exclusions=False),
    }


def build_workspace_sync_plan(
    *,
    workspace_root: str | Path,
    remote_workspace_root: str,
    extra_exclude_file: str | Path | None = None,
    extra_exclude_files: list[str | Path] | None = None,
) -> dict[str, Any]:
    workspace_root_path = Path(workspace_root).resolve()
    files = resolve_workspace_sync_exclude_files(
        workspace_root_path, extra_exclude_file=extra_exclude_file, extra_exclude_files=extra_exclude_files,
    )
    return {
        "kind": "workspace-sync-plan",
        "source": workspace_root_path,
        "destination": str(remote_workspace_root),
        "exclude_files": files,
        "exclude_evidence": capture_exclusions(files),
    }


def _scope_entries(
    workspace: Path, entries: Iterable[dict | None], *, review_exclusions: bool, explicit: bool = False,
) -> list[dict]:
    """Keep each managed transfer's declared rules even when a file is absent at planning."""
    selected = []
    for entry in entries:
        if entry is None:
            continue
        names = entry["exclude_files"]
        if review_exclusions:
            entry["exclude_candidates"] = names
        if explicit:
            if _GLOBAL_EXCLUDE not in names:
                raise ValueError(f"Missing required transfer exclusion file {_GLOBAL_EXCLUDE} for {entry['label']}.")
            evidence = capture_exclusions([workspace / name for name in names])
        else:
            entry["exclude_files"] = exclude_file_paths(workspace, *names)
            evidence = [] if review_exclusions else capture_exclusions(
                [workspace / name for name in entry["exclude_files"]]
            )
        if not review_exclusions and evidence:
            entry["exclude_evidence"] = evidence
        selected.append(entry)
    return selected


def build_common_sync_scope(
    *, context: dict[str, Any], manifest: dict[str, Any], review_exclusions: bool = False,
) -> dict[str, Any]:
    workspace_root = Path(context["workspace_root"]).resolve()
    common_excludes = [_GLOBAL_EXCLUDE, _COMMON_EXCLUDE]
    project_overlay_excludes = [_GLOBAL_EXCLUDE, _PROJECT_OVERLAY_EXCLUDE]
    entries = [
        build_scope_entry(
            workspace_root=workspace_root,
            source=workspace_root / "WORKSPACE.yaml",
            kind="file",
            exclude_files=[_GLOBAL_EXCLUDE],
            label="workspace-config",
        ),
        build_scope_entry(
            workspace_root=workspace_root,
            source=context["project_root"],
            exclude_files=project_overlay_excludes,
            label="project-overlay",
        ),
        build_scope_entry(
            workspace_root=workspace_root,
            source=workspace_root / "ops",
            exclude_files=common_excludes,
            label="ops-root",
        ),
        build_scope_entry(
            workspace_root=workspace_root,
            source=workspace_root / "packages" / "research-core",
            exclude_files=common_excludes,
            label="research-core",
        ),
        build_scope_entry(
            workspace_root=workspace_root,
            source=workspace_root / "packages" / "research-hpc",
            exclude_files=common_excludes,
            label="research-hpc",
        ),
        build_scope_entry(
            workspace_root=workspace_root,
            source=workspace_root / "packages" / "research-utils",
            exclude_files=common_excludes,
            label="research-utils",
        ),
    ]
    return {
        "name": "common",
        "description": "Shared workspace configuration and reusable core package payload.",
        "entries": _scope_entries(workspace_root, entries, review_exclusions=review_exclusions),
    }


def build_bids_tool_sync_scope(
    *, context: dict[str, Any], manifest: dict[str, Any], review_exclusions: bool = False, include_data: bool = True,
) -> dict[str, Any]:
    workspace_root = Path(context["workspace_root"]).resolve()
    remote_dataset_root = context.get("remote_dataset_root")
    remote_input_derivative_root = context.get("remote_input_derivative_root")
    declared_entries = [
        _build_declared_scope_entry(workspace_root=workspace_root, entry=entry)
        for entry in _bids_tool_sync_entries(context=context)
        if str(entry.get("sync_scope", "project")) != "data"
        and (include_data or str(entry.get("sync_scope", "project")) == "project")
    ]
    declared = _scope_entries(workspace_root, declared_entries, review_exclusions=review_exclusions, explicit=True)
    entries = []
    if include_data and not remote_dataset_root:
        entries.append(
            build_scope_entry(
                workspace_root=workspace_root,
                source=context["dataset_root"],
                exclude_files=_data_exclusions("raw-dataset-root"),
                label="raw-dataset-root",
                sync_scope="data",
            )
        )
    if include_data and context.get("requires_input_derivative", True) and not remote_input_derivative_root:
        entries.append(
            build_scope_entry(
                workspace_root=workspace_root,
                source=context["input_derivative_root"],
                exclude_files=[_GLOBAL_EXCLUDE],
                label="input-derivative-root",
                sync_scope="data",
            )
        )
    if include_data and context.get("analysis"):
        entries.extend(_analysis_data_root_entries(context=context, workspace_root=workspace_root))
    return {
        "name": "neuro-bids",
        "description": "Configured BIDS tool code plus dataset and derivative payload.",
        "entries": [*declared, *_scope_entries(workspace_root, entries, review_exclusions=review_exclusions)],
    }


def build_tabular_ml_sync_scope(
    *, context: dict[str, Any], manifest: dict[str, Any], review_exclusions: bool = False,
) -> dict[str, Any]:
    workspace_root = Path(context["workspace_root"]).resolve()
    entries = _build_tabular_package_entries(workspace_root)
    feature_table = build_scope_entry(
        workspace_root=workspace_root,
        source=context["feature_table_path"],
        kind="file",
        exclude_files=[_GLOBAL_EXCLUDE],
        label="feature-table",
        sync_scope="data",
    )
    if feature_table is not None:
        entries.append(feature_table)
    return {
        "name": "tabular-ml",
        "description": "Slice-selected tabular feature table plus analysis and ML package payload.",
        "entries": _scope_entries(workspace_root, entries, review_exclusions=review_exclusions),
    }


def _build_tabular_package_entries(workspace_root: Path) -> list[dict[str, Any]]:
    package_excludes = [_GLOBAL_EXCLUDE, _TABULAR_ML_EXCLUDE]
    entries = [
        build_scope_entry(
            workspace_root=workspace_root,
            source=workspace_root / "packages" / package_name,
            exclude_files=package_excludes,
            label=package_name,
        )
        for package_name in ("research-analysis", "research-ml")
    ]
    return [entry for entry in entries if entry is not None]


def build_scope_entry(
    *,
    workspace_root: str | Path,
    source: str | Path,
    kind: str = "directory",
    exclude_files: list[str] | None = None,
    label: str,
    destination: str | None = None,
    sync_scope: str = "project",
) -> dict[str, Any] | None:
    workspace_root_path = Path(workspace_root).resolve()
    source_path = Path(source).resolve()
    if not path_exists_within_workspace(source_path, workspace_root_path):
        return None
    if kind not in {"directory", "file"}:
        raise ValueError(f"Unsupported sync entry kind: {kind}")
    relative_source = to_workspace_relative(source_path, workspace_root_path)
    return {
        "label": label,
        "kind": kind,
        "source": relative_source,
        "destination": destination or relative_source,
        "exclude_files": list(exclude_files or []),
        "sync_scope": sync_scope,
    }


def build_data_sync_entry(
    *,
    workspace_root: str | Path,
    source: str | Path,
    remote_root: str | None,
    exclude_files: list[str] | None,
    label: str,
) -> dict[str, Any] | None:
    workspace_root_path = Path(workspace_root).resolve()
    source_path = Path(source).resolve()
    if not source_path.exists():
        return None

    destination = remote_root
    if path_exists_within_workspace(source_path, workspace_root_path):
        return build_scope_entry(
            workspace_root=workspace_root_path,
            source=source_path,
            exclude_files=exclude_files,
            label=label,
            destination=destination,
            sync_scope="data",
        )

    if not destination:
        return None

    return {
        "label": label,
        "kind": "directory",
        "source": str(source_path),
        "destination": str(destination),
        "exclude_files": list(exclude_files or []),
        "sync_scope": "data",
    }


def _bids_tool_sync_entries(*, context: dict[str, Any]) -> list[dict[str, Any]]:
    adapter = context.get("tool_adapter")
    if adapter is None:
        adapter = load_bids_tool_adapter(context["preprocessing"])
    return adapter.sync_entries(
        workspace_root=str(Path(context["workspace_root"]).resolve()),
        context=context,
    )


def _build_declared_scope_entry(*, workspace_root: Path, entry: dict[str, Any]) -> dict[str, Any] | None:
    source = _resolve_workspace_path(workspace_root, entry["source"])
    kind = str(entry.get("kind", "directory"))
    selected = build_scope_entry(
        workspace_root=workspace_root,
        source=source,
        kind=kind,
        label=str(entry["label"]),
        destination=entry.get("destination"),
        sync_scope=str(entry.get("sync_scope", "project")),
    )
    if selected is not None:
        for value in exclusion_values(entry.get("exclude_files")):
            path = exclusion_path(value)
            relative = path.relative_to(workspace_root) if path.is_relative_to(workspace_root) else path
            selected["exclude_files"].append(str(relative))
    return selected


def _resolve_workspace_path(workspace_root: Path, value: str | Path) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate.resolve()
    return (workspace_root / candidate).resolve()


def _analysis_data_root_entries(*, context: dict[str, Any], workspace_root: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    seen_paths = {
        Path(context["dataset_root"]).resolve(),
        Path(context["input_derivative_root"]).resolve(),
    }
    for root_spec in _dedupe_nested_root_specs(context.get("data_roots", [])):
        resolved_path = Path(root_spec["path"]).resolve()
        if resolved_path in seen_paths:
            continue
        if not root_spec.get("sync_enabled", True):
            continue
        entry = build_data_sync_entry(
            workspace_root=workspace_root,
            source=resolved_path,
            remote_root=root_spec.get("remote_root"),
            exclude_files=_data_exclusions(str(root_spec["label"])),
            label=str(root_spec["label"]),
        )
        if entry is not None:
            entries.append(entry)
    return entries


def exclude_file_paths(workspace_root: str | Path, *relative_paths: str) -> list[str]:
    workspace_root_path = Path(workspace_root).resolve()
    resolved: list[str] = []
    for relative_path in relative_paths:
        candidate = workspace_root_path / exclusion_path(relative_path)
        if read_exclusion(candidate, optional=relative_path in _OPTIONAL_EXCLUDES) is not None:
            relative = candidate.relative_to(workspace_root_path) if candidate.is_relative_to(workspace_root_path) else candidate
            resolved.append(str(relative))
    return resolved


def _data_exclusions(label: str) -> list[str]:
    return [_GLOBAL_EXCLUDE, _NEURO_BIDS_EXCLUDE] if label == "raw-dataset-root" else [_GLOBAL_EXCLUDE]


def resolve_workspace_sync_exclude_files(
    workspace_root: str | Path,
    *,
    extra_exclude_file: str | Path | None = None,
    extra_exclude_files: list[str | Path] | None = None,
) -> list[Path]:
    workspace_root_path = Path(workspace_root).resolve()
    default_exclude_file = workspace_root_path / _WORKSPACE_EXCLUDE
    resolved = [default_exclude_file]
    extras = ([] if extra_exclude_file is None else [extra_exclude_file]) + exclusion_values(extra_exclude_files)
    for value in extras:
        extra_path = exclusion_path(value).expanduser()
        resolved.append(workspace_root_path / extra_path)
    capture_exclusions(resolved)
    return resolved


def _dedupe_nested_root_specs(root_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for root_spec in root_specs:
        normalized_root_spec = dict(root_spec, path=Path(root_spec["path"]).resolve())
        if any(_same_root_sync_target(normalized_root_spec, selected_root_spec) for selected_root_spec in selected):
            continue
        if not _preserve_nested_root_spec(normalized_root_spec) and any(
            _is_relative_to(Path(normalized_root_spec["path"]), Path(selected_root_spec["path"]))
            for selected_root_spec in selected
        ):
            continue
        selected.append(normalized_root_spec)
    return selected


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _preserve_nested_root_spec(root_spec: dict[str, Any]) -> bool:
    return bool(root_spec.get("preserve_nested_sync_target"))


def _same_root_sync_target(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return Path(left["path"]) == Path(right["path"]) and str(left.get("remote_root") or "") == str(right.get("remote_root") or "")
