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
    dataset: str, derivative: str, tool: str, resources: dict, dry: bool, runtime: str | None = None,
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
        *_snakemake_resource_args(rule_name=rule, resources=resources, runtime=runtime),
        *(["--dry-run"] if dry else []), "--", metadata["workflow_target"],
    ]


def _snakemake_resource_args(*, rule_name: str, resources: dict[str, Any], runtime: str | None = None) -> list[str]:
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
    if runtime is not None:
        resource_args.append(f"{rule_name}:runtime={runtime}")
    return resource_args


def _snakemake_core_args(*, resources: dict[str, Any]) -> list[str]:
    threads = int(resources.get("threads", resources["cpus"]))
    n_jobs = int(resources.get("n_jobs", 1))
    return ["--cores", str(max(1, threads * n_jobs))]


_MAX_SLURM_SECONDS = 2**31 - 1


def _slurm_time_to_snakemake_runtime(value: Any) -> str | None:
    """Translate finite SLURM time to a single span, rounding partial minutes up."""
    if type(value) is int and 0 < value <= _MAX_SLURM_SECONDS // 60:
        return f"{value}m"
    if not isinstance(value, str) or not re.fullmatch(r"(?:[0-9]+-)?[0-9]+(?::[0-9]+){0,2}", value):
        return None
    day, _, clock = value.rpartition("-")
    try:
        days = int(day or 0)
        parts = [int(field) for field in clock.split(":")]
    except ValueError:  # Python limits integer conversion for very long strings.
        return None

    # Without a day prefix the short forms are minutes and minutes:seconds.
    if not day and len(parts) < 3:
        parts.insert(0, 0)
    hours, minutes, seconds = (parts + [0, 0])[:3]
    total = ((days * 24 + hours) * 60 + minutes) * 60 + seconds
    if not 0 < total <= _MAX_SLURM_SECONDS:
        return None
    if days and total % 86400 == 0:
        return f"{total // 86400}d"
    if (days or hours) and total % 3600 == 0:
        return f"{total // 3600}h"
    return f"{(total + 59) // 60}m"


def rule_runtime(compute: dict, *, mode: str) -> str | None:
    slurm = compute.get("slurm", {})
    if "time" not in slurm:
        return None
    runtime = _slurm_time_to_snakemake_runtime(slurm["time"])
    if runtime is None and mode in {"submit", "slurm"}:
        raise RunLifecycleError(
            "Set compute.slurm.time to a positive, finite SLURM duration such as 90 or 01:30:00 "
            "(at most 2147483647 seconds), or omit it. Zero means unlimited."
        )
    return runtime


def reviewed_runtime(manifest: dict) -> str | None:
    """Check the saved unit override before submission and on the execution host."""
    metadata = manifest["tool"]["runtime_metadata"]
    rule = metadata.get("execution_rule_name", metadata["rule_name"])
    prefix = f"{rule}:runtime="
    values = [arg[len(prefix):] for arg in manifest["execution"]["command"] if arg.startswith(prefix)]
    slurm = manifest.get("slurm", {})
    if "jobspec" in slurm:
        time = slurm["jobspec"]["time"]
        if not values and time == "02:00:00":  # Controller default when no unit override was requested.
            return None
        expected = _slurm_time_to_snakemake_runtime(time)
        if values == [expected]:
            return expected
    elif not values:
        return None
    elif len(values) == 1 and "slurm" not in manifest:
        # Local plans preserve a site override, but have no controller request to compare.
        match = re.fullmatch(r"([1-9][0-9]{0,7})([dhm])", values[0])
        if match:
            minutes = int(match[1]) * {"d": 1440, "h": 60, "m": 1}[match[2]]
            if minutes <= (_MAX_SLURM_SECONDS + 59) // 60:
                return values[0]
    raise RunLifecycleError("Inconsistent BIDS runtime. Review compute.slurm.time and plan with a fresh run ID.")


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
        reviewed_runtime(manifest)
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
