"""Build BIDS workflow commands and review SLURM run inputs."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
import re
from typing import Any

from research_platform.hpc.remote import resolve_remote_run_root

from . import bids_batches
from .paths import project_path
from .remote_run import _check_directory
from .run_lifecycle import RunLifecycleError
from .tool_adapters import load_registered_bids_tool_adapter, registered_bids_tools


def workflow_command(
    *, pipeline: str, profile: str, metadata: dict, work: str, output: str, manifest: str, batch: str,
    dataset: str, derivative: str, tool: str, resources: dict, dry: bool, slurm_time: Any = None,
) -> list[str]:
    """Build the Snakemake argv shared by planning and runtime verification."""
    rule = metadata.get("execution_rule_name", metadata["rule_name"])
    return [
        "snakemake", "--snakefile", f"{pipeline}/workflow/Snakefile",
        "--directory", work, "--configfile", f"{pipeline}/config/defaults.yaml",
        "--profile", f"{pipeline}/profiles/{profile}", "--config",
        f"run_manifest={manifest}", f"batch_manifest={batch}", f"dataset_root={dataset}",
        f"input_derivative_root={derivative}", f"run_output_root={output}", f"tool={tool}",
        *_snakemake_core_args(resources=resources),
        *_snakemake_resource_args(rule_name=rule, resources=resources, slurm_time=slurm_time),
        *(["--dry-run"] if dry else []), "--", metadata["workflow_target"],
    ]


def _snakemake_resource_args(*, rule_name: str, resources: dict[str, Any], slurm_time: Any = None) -> list[str]:
    mem_mb = int(resources["ram_gb"]) * 1024
    threads = int(resources.get("threads", resources["cpus"]))
    cpus_per_task = int(resources["cpus"])
    resource_args = [
        "--set-threads",
        f"{rule_name}={threads}",
        "--set-resources",
        f"{rule_name}:mem_mb={mem_mb}",
        f"{rule_name}:cpus_per_task={cpus_per_task}",
    ]
    runtime_value = _slurm_time_to_snakemake_runtime(slurm_time)
    if runtime_value is not None:
        resource_args.append(f"{rule_name}:runtime={runtime_value}")
    return resource_args


def _snakemake_core_args(*, resources: dict[str, Any]) -> list[str]:
    threads = int(resources.get("threads", resources["cpus"]))
    n_jobs = int(resources.get("n_jobs", 1))
    return ["--cores", str(max(1, threads * n_jobs))]


def _slurm_time_to_snakemake_runtime(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None

    days = 0
    time_text = text
    if "-" in time_text:
        day_text, time_text = time_text.split("-", 1)
        if not re.fullmatch(r"\d+", day_text):
            return None
        days = int(day_text)

    hours = 0
    minutes = 0
    seconds = 0
    parts = time_text.split(":")
    if len(parts) == 3 and all(re.fullmatch(r"\d+", part) for part in parts):
        hours, minutes, seconds = (int(part) for part in parts)
    elif len(parts) == 2 and all(re.fullmatch(r"\d+", part) for part in parts):
        hours, minutes = (int(part) for part in parts)
    elif len(parts) == 1 and re.fullmatch(r"\d+", parts[0]):
        minutes = int(parts[0])
    else:
        return None

    duration_parts: list[str] = []
    if days:
        duration_parts.append(f"{days}d")
    if hours:
        duration_parts.append(f"{hours}h")
    if minutes:
        duration_parts.append(f"{minutes}m")
    if seconds:
        duration_parts.append(f"{seconds}s")
    if not duration_parts:
        duration_parts.append("1m")
    return "".join(duration_parts)



def check_scope(adapter, rows, selectors, tool, *, filters=None) -> str | None:
    """Let a preprocessing adapter check what its commands can actually select."""
    if not callable(getattr(type(adapter), "validate_batch_scope", None)):
        return None
    try:
        return adapter.validate_batch_scope(rows=rows, selectors=selectors, tool=tool, filters=filters)
    except ValueError as exc:
        raise bids_batches.BatchError(str(exc)) from exc


def check_request(manifest: dict, *, action: str, options: dict, filters: dict) -> None:
    run_id = manifest["run_id"]
    if manifest.get("slice") != "bids" or manifest.get("workflow") != {"action": action, "target": "bids"}:
        raise RunLifecycleError.for_reuse(run_id, "the run belongs to a different workflow")
    analysis = manifest.get("analysis", {})
    stage = analysis.get("stage_config", {})
    connection = manifest["hpc"].get("connection", {})
    reviewed = {
        "project": manifest["project"]["name"], "batch": manifest["batch"]["name"],
        "stage": analysis.get("stage"), "model": analysis.get("model_ref"),
        "output_desc": stage.get("outputs", {}).get("desc"),
        "empty_ev_policy": stage.get("validation", {}).get("empty_ev_policy"),
        **{key: connection.get(key) for key in ("profile", "role", "config")},
    }
    for key, value in reviewed.items():
        if options.get(key) is not None and options[key] != value:
            flag = key.replace("_", "-")
            raise RunLifecycleError.for_reuse(run_id, f"--{flag} differs from the reviewed plan")
    saved = manifest["batch"].get("filters", {})
    for key, labels in filters.items():
        if set(saved.get(key, ())) != set(labels):
            raise RunLifecycleError.for_reuse(run_id, f"the reviewed {key} selection differs")


def check_inputs(
    context: dict, root: Path, manifest: dict, *, reviewed_batch: tuple[Path, str, int] | None,
) -> tuple[Path, str, int]:
    workspace = context["workspace_root"]
    project = manifest["project"]
    project_root = project_path(workspace, context["workspace"], project["name"])
    if (
        Path(project["name"]).name != project["name"] or ".." in project_root.parts
        or not project_root.is_relative_to(workspace) or project["root"] != str(project_root.relative_to(workspace))
    ):
        raise RunLifecycleError.for_reuse(root.name, "the project path changed")
    batch = manifest["batch"]
    filtered = "filters" in batch
    hpc = manifest["hpc"]
    remote_root = resolve_remote_run_root(
        run_id=root.name, remote_workspace_root=hpc["remote_workspace_root"],
        remote_artifacts_root=hpc.get("remote_artifacts_root"),
    )
    source = bids_batches.batch_path(project_root, batch["name"])
    expected = str(source.relative_to(workspace))
    if filtered:
        local = bids_batches.batch_path(root, batch["name"], filtered=True)
        _check_directory(local.parent, files={local.name}, directories=set())
        local_name = local.relative_to(workspace) if local.is_relative_to(workspace) else local
        if batch.get("source_path") != expected or batch.get("local_path") != str(local_name) or not batch["filters"]:
            raise RunLifecycleError.for_reuse(root.name, "the filtered batch paths or selectors changed")
        expected = str(PurePosixPath(remote_root) / "inputs" / local.name)
    else:
        if {"source_path", "local_path"} & batch.keys():
            raise RunLifecycleError.for_reuse(root.name, "unexpected batch source or local path")
        local = source
    command = manifest["execution"]["command"]
    if (
        remote_root != hpc["remote_run_root"]
        or manifest["provision"]["remote_workspace_root"] != hpc["remote_workspace_root"]
        or workspace / manifest["slurm"]["script_path"] != root / "submit.sbatch"
        or batch["path"] != expected
        or [item for item in command if item.startswith("batch_manifest=")] != [f"batch_manifest={expected}"]
        or not {"source_sha256", "row_count"} <= batch.keys()
    ):
        raise RunLifecycleError.for_reuse(root.name, "the reviewed SLURM or batch details are inconsistent")
    evidence = (local, batch["source_sha256"], batch["row_count"])
    if reviewed_batch is None:
        tool = manifest.get("tool", {})
        adapter = compact = None
        if manifest["workflow"]["action"] == "preprocess" and tool.get("name") in registered_bids_tools():
            adapter = load_registered_bids_tool_adapter(tool["name"])
            schema = getattr(adapter, "compact_batch_columns", None)
            if callable(schema) and callable(getattr(adapter, "validate_batch_scope", None)):
                compact = schema(tool.get("options", {}))
        table = bids_batches.read_runtime_table(local, batch, compact=compact)
        scope = check_scope(adapter, table.rows, manifest.get("selection", {}), tool, filters=batch.get("filters"))
        if scope and tool.get("scope") != scope:
            raise RunLifecycleError.for_reuse(root.name, "the execution scope changed. Regenerate the plan")
    elif reviewed_batch != evidence:
        raise RunLifecycleError.for_reuse(root.name, "the reviewed batch details changed")
    else:
        bids_batches.verify_digest(local, batch["source_sha256"])
    return evidence
