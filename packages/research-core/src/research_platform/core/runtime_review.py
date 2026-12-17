"""Bind the managed BIDS runner to one generated run on the execution host."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import sys
from typing import Mapping

from research_platform.hpc import attempts
from research_platform.hpc.remote import resolve_remote_run_root
from research_platform.hpc.slurm import verify_slurm_time

from . import bids_batches, bids_run, tool_adapters
from .config import dump_yaml, parse_yaml
from .run_lifecycle import path_entry_exists, validate_run_id, verify_plan_identity
from .runtime_plan import _comparison_path, _parse_runtime_plan, _plan_path, _runtime_plan_bytes


def _path(value: str, base: Path) -> Path:
    raw = Path(value)
    if not value or str(raw) != value or ".." in raw.parts or raw.anchor == "//" or not value.isprintable():
        raise ValueError(f"Expected a direct path without aliases: {value!r}")
    path = base / raw
    if sys.platform == "darwin" and len(path.parts) > 1 and path.parts[1] in {"tmp", "var"}:
        path = Path("/private", *path.parts[1:])
    return path


def _check_directory(path: Path) -> None:
    for parent in reversed((path, *path.parents)):
        try:
            info = parent.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"Use real directories without links: {parent}")


def _read(path: Path, *, executable: bool = False) -> bytes:
    _check_directory(path.parent)
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("Managed BIDS runs require POSIX no-follow file access.")
    parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info, data = bids_batches._read_file(parent, path.name, label=f"runtime control ({path})")
    finally:
        os.close(parent)
    if not info.st_mode & stat.S_IRUSR or (executable and not info.st_mode & stat.S_IXUSR):
        raise ValueError(f"Check runtime control permissions: {path}")
    return data


def _same(actual, expected, label: str) -> None:
    if actual != expected:
        raise ValueError(f"Inconsistent {label} in the BIDS run.")


def _adapter(tool: dict, action: str, required_tool: str | None):
    name = tool["name"]
    if required_tool is not None:
        _same(name, required_tool, "runner tool")
    if action == "analysis":
        reference = tool_adapters.resolve_bids_analysis_tool_adapter_ref
        load = tool_adapters.load_registered_bids_analysis_tool_adapter
    else:
        reference = tool_adapters.resolve_bids_tool_adapter_ref
        load = tool_adapters.load_registered_bids_tool_adapter
    _same(tool["adapter"], reference(name), "registered tool adapter")
    adapter = load(name)
    _same(name, adapter.tool_name(), "tool name")
    return adapter


def _check_command(manifest: dict, manifest_path: Path, workspace: Path) -> None:
    execution, pipeline = manifest["execution"], manifest["pipeline"]
    metadata = manifest["tool"]["runtime_metadata"]
    dataset = manifest["dataset"]
    args = execution["command"]
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError("Expected a Snakemake command list.")
    run_manifest = str(Path(execution["output_dir"]).with_name("run-manifest.yaml"))
    _same(_path(run_manifest, workspace), manifest_path, "run manifest")
    expected = bids_run.workflow_command(
        pipeline=pipeline["root"], profile=pipeline["profile"], metadata=metadata,
        work=execution["work_dir"], output=execution["output_dir"], manifest=run_manifest,
        batch=manifest["batch"]["path"], dataset=dataset["root"], derivative=dataset["derivative_root"],
        tool=manifest["tool"]["name"], resources=manifest["resources"], dry=execution["dry_run"],
        runtime=bids_run.reviewed_runtime(manifest),
    )
    _same(args, expected, "Snakemake command")


def _batch_path(workspace: Path, root: Path, manifest: dict, remote: bool) -> Path:
    project = manifest["project"]
    project_root = _path(project["root"], workspace)
    _same(project_root.name, project["name"], "project root")
    batch = manifest["batch"]
    source = bids_batches.batch_path(project_root, batch["name"])
    expected = source
    if "filters" in batch:
        if not isinstance(batch["filters"], dict) or not batch["filters"]:
            raise ValueError("Expected nonempty filters for the run-local batch.")
        count = batch.get("source_row_count")
        if type(count) is not int or type(batch.get("row_count")) is not int or count < batch["row_count"]:
            raise ValueError("Expected source_row_count to cover the filtered batch.")
        _same(_path(batch["source_path"], workspace), source, "project batch source")
        expected = bids_batches.batch_path(root, batch["name"], filtered=True)
        if remote:
            local = _path(batch["local_path"], workspace)
            _same(local.parts[-4:], expected.parts[-4:], "planning batch path")
        elif "local_path" in batch:
            raise ValueError("Unexpected local batch transfer path.")
    elif {"source_path", "local_path", "source_row_count"} & batch.keys():
        raise ValueError("Unexpected batch source on an unfiltered run.")
    _same(_path(batch["path"], workspace), expected, "batch path")
    _check_directory(expected.parent)
    if not {"source_sha256", "row_count"} <= batch.keys():
        raise ValueError("The batch requires a row count and SHA-256 digest.")
    return expected


@dataclass(frozen=True)
class Run:
    workspace: Path
    root: Path
    manifest: dict
    adapter: tool_adapters.BidsToolAdapter | tool_adapters.BidsAnalysisToolAdapter
    builder_options: dict
    batch: Path
    plan: Path
    preview: Path
    completion: Path
    inputs: dict[Path, str]
    local_state: str | None

    @property
    def markers(self) -> Path:
        return self.root / "outputs/runtime-plan-markers" / self.manifest["tool"]["name"]

    @property
    def review(self) -> Path:
        return self.root / "runtime-review.json"

    def marker(self, supplied: str, unit: str | None, prepare: bool) -> Path:
        expected = self.completion
        if prepare or unit:
            expected = self.markers / ("_container-ready.txt" if prepare else f"{unit}.txt")
        _same(_path(supplied, Path.cwd()), expected, "requested marker")
        _check_directory(expected.parent)
        return expected

    def verify_inputs(self) -> None:
        if self.local_state is not None:
            attempts.require_unused(self.root)
            require_absent(self.root.with_name(f".{self.root.name}.claim"))
        for path, digest in self.inputs.items():
            _same(sha256(_read(path)).hexdigest(), digest, str(path))
        _check_directory(self.batch.parent)
        bids_batches.verify_digest(self.batch, self.manifest["batch"]["source_sha256"])
        for directory in (self.root / "work", self.root / "logs", self.markers):
            _check_directory(directory)


def require_absent(path: Path) -> None:
    _check_directory(path.parent)
    if path_entry_exists(path):
        raise ValueError(f"Refusing to overwrite existing run evidence: {path}")


def _execution_paths(workspace: Path, root: Path, manifest: dict, *, explicit_plan_required: bool) -> dict[Path, str]:
    execution = manifest["execution"]
    run_id = root.name
    mode = execution["mode"]
    inputs = {}
    if mode == "slurm":
        hpc = manifest["hpc"]
        if not Path(hpc["remote_workspace_root"]).is_absolute():
            raise ValueError("Expected an absolute SLURM workspace root.")
        _same(_path(hpc["remote_workspace_root"], workspace), workspace, "SLURM workspace")
        _same(manifest["provision"]["remote_workspace_root"], hpc["remote_workspace_root"], "provision workspace")
        expected = resolve_remote_run_root(
            run_id=run_id, remote_workspace_root=hpc["remote_workspace_root"],
            remote_artifacts_root=hpc.get("remote_artifacts_root"),
        )
        _same(hpc["remote_run_root"], expected, "SLURM root")
        _same(_path(expected, workspace), root, "SLURM execution directory")
        if explicit_plan_required and not root.is_relative_to(workspace):
            raise ValueError("Supply --plan-path on the execution host for remote/SLURM execution.")
        script = root / "submit.sbatch"
        local_script = _path(manifest["slurm"]["script_path"], workspace)
        _same(local_script.parts[-3:], script.parts[-3:], "planning script path")
        script_bytes = _read(script)
        verify_plan_identity(manifest, execute_script=None, slurm_script=script_bytes)
        verify_slurm_time(script_bytes.decode(), manifest["slurm"]["jobspec"]["time"])
        inputs[script] = sha256(script_bytes).hexdigest()
    elif {"hpc", "slurm", "plan_identity", "submission_identity"} & manifest.keys():
        raise ValueError("Unexpected SLURM settings on a local run.")
    for field, leaf in (("output_dir", "outputs"), ("work_dir", "work"), ("log_dir", "logs"), ("status_path", "status.yaml")):
        _same(_path(execution[field], workspace), root / leaf, field)
        if field != "status_path":
            _check_directory(root / leaf)
    return inputs


def inspect_run(
    workspace: Path, action: str, required_tool: str | None, manifest_arg: str, plan_arg: str | None, plan_only: bool,
) -> Run:
    workspace = _path(str(workspace), Path.cwd())
    path = _path(manifest_arg, Path.cwd())
    root = path.parent
    raw = _read(path)
    manifest = parse_yaml(raw.decode(), resolve_env=False)
    execution = manifest["execution"]
    mode = execution["mode"]
    dry = execution["dry_run"]
    if mode not in ("plan", "local", "slurm") or type(dry) is not bool or (mode == "plan" and not dry):
        raise ValueError("Check execution.mode and the dry_run boolean.")
    if dry and not plan_only:
        raise ValueError("Dry runs permit only --plan-only.")
    run_id = validate_run_id(manifest["run_id"])
    _same(path.parts[-3:], ("runs", run_id, "run-manifest.yaml"), "run ID or manifest path")
    _same(manifest["slice"], "bids", "slice")
    _same(manifest["workflow"], {"action": action, "target": "bids"}, "workflow")
    _same(execution["cwd"], ".", "working directory")
    remote = mode == "slurm"
    inputs = _execution_paths(workspace, root, manifest, explicit_plan_required=plan_only and not plan_arg)
    local_state = None
    if not remote:
        status_path = root / "status.yaml"
        data = _read(status_path)
        status = parse_yaml(data.decode(), resolve_env=False)
        local_state = status["state"]
        allowed = ("planned",) if dry else ("planned", "running", "succeeded")
        if local_state not in allowed or datetime.fromisoformat(status["last_updated"]).tzinfo is None:
            raise ValueError("Expected an active local status or a completed run for verification.")
        expected = {"run_id": run_id, "state": local_state, "last_updated": status["last_updated"],
                    "job_id": "", "mode": mode}
        _same(data, dump_yaml(expected).encode(), "local run status")
        inputs[status_path] = sha256(data).hexdigest()
    inputs[path] = sha256(raw).hexdigest()
    pipeline = manifest["pipeline"]
    _same(pipeline["name"], f"{action}-bids", "pipeline")
    _same(_path(pipeline["root"], workspace), workspace / "pipelines" / pipeline["name"], "pipeline root")
    _same(_path(pipeline["profile"], workspace).name, pipeline["profile"], "pipeline profile")
    defaults = parse_yaml(_read(workspace / pipeline["root"] / "config/defaults.yaml").decode(), resolve_env=bool(required_tool))
    builder_options = {}
    if required_tool is not None:
        if not isinstance(defaults.get("tool"), dict):
            raise ValueError("Set tool in the pipeline defaults to a mapping.")
        builder_options["legacy_defaults"] = defaults["tool"]
    tool = manifest["tool"]
    adapter = _adapter(tool, action, required_tool)
    if callable(getattr(adapter, "verify_runtime_inputs", None)):
        builder_options["managed"] = True
    output = root / "outputs"
    metadata = adapter.runtime_metadata(pipeline_defaults=defaults, output_dir=str(output))
    declared = tool["runtime_metadata"]
    if remote:
        _same(_path(declared["output_dir"], workspace).parts[-3:], output.parts[-3:], "planning output")
        metadata["output_dir"] = declared["output_dir"]
    _same(declared, metadata, "tool runtime metadata")
    dataset = manifest["dataset"]
    for key in ("root", "derivative_root"):
        location = _path(dataset[key], workspace)
        if not remote:
            _same(location, _path(dataset["local_" + key], workspace), f"dataset {key}")
    if action == "analysis":
        _same(manifest["analysis"]["tool"], tool["name"], "analysis tool")
    elif not adapter.requires_input_derivative():
        _same(dataset["root"], dataset["derivative_root"], "raw BIDS input")
    outputs = manifest["outputs"]
    if action == "preprocess":
        _same(_path(outputs["bids_filter_root"], workspace), output / "bids-filters", "BIDS filters")
    paths = []
    for field in ("runtime_plan", "command_script", "completion_marker"):
        filename = metadata[field + "_filename"]
        _same(Path(filename).name, filename, field)
        target = _path(outputs[field], workspace)
        _same(target, output / filename, field)
        paths.append(target)
    if plan_arg is not None:
        _same(_path(plan_arg, Path.cwd()), paths[0], "--plan-path")
    _check_command(manifest, path, workspace)
    batch = _batch_path(workspace, root, manifest, remote)
    return Run(workspace, root, manifest, adapter, builder_options, batch, *paths, inputs, local_state)


@dataclass(frozen=True)
class Review:
    run: Run
    plan: dict
    plan_sha256: str
    unit: dict | None

    def image(self) -> Path | None:
        """Only concrete execution-host file paths can be observed without a shell."""
        prep = self.plan.get("container_prep")
        container = self.plan["steps"][0].get("container") or {}
        if prep:
            image = prep.get("runtime_image")
        elif self.plan.get("backend", container.get("backend")) in {"apptainer", "singularity"}:
            image = self.plan.get("image", {}).get("runtime_image", container.get("image"))
        else:
            return None
        if not image or "$" in image or "://" in image:
            return None
        # A bare repository:tag becomes a registry URI in the container launcher.
        if not prep and ":" in image and not image.startswith(("/", "./")) and not image.endswith(".sif"):
            return None
        return _path(str(Path(image)), self.run.workspace)

    def record(self) -> bytes:
        path = self.run.root / "run-manifest.yaml"
        record = {
            "schema": "bids-runtime-review-v2",
            "workspace": str(self.run.workspace), "manifest_sha256": self.run.inputs[path],
            "plan_sha256": self.plan_sha256,
        }
        state = self.run.local_state
        if state is not None:
            record["active_state"] = "running" if state == "succeeded" else state
        return (json.dumps(record, sort_keys=True) + "\n").encode()

    def check(self, upcoming: Mapping | None = None, *, first: bool = False) -> None:
        run = self.run
        run.verify_inputs()
        if not first:
            _same(_read(run.review), self.record(), "runtime review")
            _same(sha256(_read(run.plan)).hexdigest(), self.plan_sha256, "runtime plan")
        preview = _read(run.preview, executable=True)
        _same(sha256(preview).hexdigest(), self.plan["command_script_sha256"], "command preview")
        unit = None if first else self.unit
        if upcoming is not None:
            unit = {"unit_id": upcoming["unit_id"], "steps": [upcoming]}
        for step in (unit or self.plan)["steps"]:
            if "unit_control" in step:
                control = step["unit_control"]
                path = _path(control["path"], run.workspace)
                if not path.is_relative_to(run.root / "outputs"):
                    raise ValueError("Expected a unit control under the run outputs.")
                _same(sha256(_read(path)).hexdigest(), control["sha256"], str(path))
        if run.builder_options.get("managed"):
            run.adapter.verify_runtime_inputs(
                manifest=run.manifest, workspace_root=run.workspace, plan=self.plan, unit=unit,
            )


def product_paths(step: Mapping) -> list[Path]:
    output = _plan_path(step, "output_dir")
    names = step.get("expected_products")
    if not isinstance(names, list) or not names:
        raise ValueError("Each managed runtime step must declare its expected products.")
    paths = []
    for name in names:
        relative = Path(name)
        if relative.is_absolute() or not relative.parts or str(relative) != name or ".." in relative.parts:
            raise ValueError("Expected a relative product filename without aliases.")
        paths.append(output / relative)
    return paths


def _check_targets(review: Review) -> None:
    """Check the full layout once, before binding the generated plan bytes."""
    run = review.run
    files = {run.completion, run.plan, run.preview}
    for step in review.plan["steps"]:
        if "unit_control" in step:
            files.add(_path(step["unit_control"]["path"], run.workspace))
    occupied = {_comparison_path(path) for path in files}
    markers = _comparison_path(run.markers)
    image = review.image()
    if image:
        key = _comparison_path(image)
        if key in occupied or key.is_relative_to(markers) or key in markers.parents:
            raise ValueError("Keep the runtime image separate from plan controls and receipts.")
        occupied.add(key)
    directories = {parent for path in occupied for parent in path.parents}
    for step in review.plan["steps"]:
        for path in product_paths(step):
            key = _comparison_path(path)
            if (
                not path.is_relative_to(run.root / "outputs") or key.is_relative_to(markers)
                or key in markers.parents or key in directories or key in occupied
                or any(parent in occupied for parent in key.parents)
            ):
                raise ValueError(f"Use distinct product files under the run outputs: {path}")
            occupied.add(key)
            directories.update(key.parents)
            require_absent(path)


def _check_selection(run: Run) -> None:
    manifest = run.manifest
    filters = manifest["batch"].get("filters", {})
    # Both pipelines save prefixed lists. Analysis collapses singleton lists in selection.
    selection = bids_batches.analysis_selection(filters, {}, {})
    canonical = {key: value if isinstance(value, list) else [value] for key, value in selection.items()}
    _same(filters, canonical, "batch filters")
    if manifest["workflow"]["action"] == "preprocess":
        selectors = bids_batches.preprocessing_selection(selection, {}, {})
        selection = {key: value for key, value in selectors.items() if isinstance(value, str)}
        tool = manifest["tool"]
        scope = bids_run.check_scope(run.adapter, None, selection, tool, filters=filters)
        _same(tool.get("scope"), scope, "tool scope")
    _same(manifest.get("selection", {}), selection, "batch selection")


def load_plan_for_review(run: Run, unit_id: str | None = None, *, generated: dict | None = None) -> Review:
    """Read controls without building or publishing. Review.check verifies their binding."""
    raw = _read(run.plan)
    if generated is None:
        plan = _parse_runtime_plan(raw)
    else:
        _same(raw, _runtime_plan_bytes(generated), "newly written plan")
        plan = generated
    _same(plan["tool"], run.manifest["tool"]["name"], "planned tool")
    _same(plan["output_root"], str(run.root / "outputs"), "planned output root")
    _same(plan["plan_path"], str(run.plan), "plan path")
    _same(plan["command_script"], str(run.preview), "command preview path")
    if not plan["steps"]:
        raise ValueError("No runtime units selected.")
    unit = None
    if unit_id is not None:
        unit = next((item for item in plan["units"] if item["unit_id"] == unit_id), None)
    return Review(run, plan, sha256(raw).hexdigest(), unit)


def review_plan(run: Run, unit_id: str | None) -> Review:
    if path_entry_exists(run.review):
        review = load_plan_for_review(run, unit_id)
    else:
        if run.local_state == "succeeded":
            raise ValueError("Missing runtime review. Existing evidence cannot be reconstructed.")
        output = run.root / "outputs"
        # A managed builder accepting staged prerequisites must check the
        # entire initial output boundary against its own selected units.
        staged = run.builder_options.get("managed") and getattr(run.adapter, "checks_staged_inputs", False) is True
        if not staged and output.exists() and any(output.iterdir()):
            raise ValueError("Expected empty outputs before the first runtime plan.")
        _check_selection(run)
        run.verify_inputs()
        plan = run.adapter.build_runtime_plan(
            manifest=run.manifest, workspace_root=str(run.workspace), plan_path=str(run.plan),
            command_script_path=str(run.preview), **run.builder_options,
        )
        if not isinstance(plan, dict):
            raise ValueError("Expected a generated runtime plan object.")
        review = load_plan_for_review(run, unit_id, generated=plan)
        _check_targets(review)
        review.check(first=True)
        with run.review.open("xb") as stream:
            stream.write(review.record())
    review.check()
    return review
