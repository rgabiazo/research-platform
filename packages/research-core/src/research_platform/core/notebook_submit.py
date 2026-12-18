"""Local review and submission of an unattended project notebook."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import stat

from research_platform.hpc import attempts, notebook
from research_platform.hpc.manifest import payload_digest, write_status

from .config import dump_yaml
from .run_lifecycle import ExecutionClaim, path_entry_exists


def _directory(path: Path) -> tuple[int, int]:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"Expected a real directory without links at {path}.")
    return info.st_dev, info.st_ino


def _source(context: dict, override: str | None) -> tuple[Path, str | None]:
    workspace, project = Path(context["workspace_root"]), Path(context["project_root"])
    config = context["project"]
    value = override or (config.get("overlay") or {}).get("notebook") or config.get("notebook") or context.get("notebook_path")
    path = Path(value or "")
    if (
        path.suffix != ".ipynb" or ".." in path.parts
        or any(c in "*?[]\\" or not c.isprintable() for c in str(path))
    ):
        raise ValueError("Select a single .ipynb file inside the workspace without patterns or traversal.")
    options = [workspace / path] if path.is_absolute() else [workspace / path, project / path]
    found = []
    for option in options:
        if not option.is_relative_to(workspace):
            raise ValueError("Select a notebook inside the workspace.")
        for parent in reversed(option.parents):
            if path_entry_exists(parent):
                _directory(parent)
        if path_entry_exists(option):
            if not stat.S_ISREG(option.lstat().st_mode):
                raise ValueError(f"Expected a regular notebook without links at {option}.")
            found.append(option)
    if len(found) > 1 and not found[0].samefile(found[1]):
        raise ValueError("Ambiguous notebook. Supply an absolute path inside the workspace.")
    default = options[0] if path.is_relative_to(project.relative_to(workspace)) else options[-1]
    selected = found[0] if found else default
    return selected.relative_to(workspace), payload_digest(selected) if found else None


def _remote(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not path.name or ".." in path.parts or str(path) != value or value.startswith(("-", "//"))
        or any(not char.isalnum() and char not in "/._-+@" for char in value)
    ):
        raise ValueError("Use a named, canonical remote directory without spaces, traversal or shell syntax.")
    return path


def plan(args, context: dict, *, profile, config, role: str, settings: dict, setup: list[str]) -> tuple[Path, dict, bytes]:
    local_workspace = Path(context["workspace_root"])
    declared = local_workspace / Path(context["workspace"]["paths"]["artifacts_root"]).expanduser()
    if ".." in declared.parts or declared != context["paths"]["artifacts_root"]:
        raise ValueError("Use a canonical local artifacts directory without links or traversal.")
    workspace = _remote(context["remote_workspace_root"])
    artifacts = _remote(context.get("remote_artifacts_root") or str(workspace / "artifacts"))
    executable = workspace.is_absolute() and artifacts.is_absolute()
    if args.execute and not executable:
        raise ValueError("Configure absolute remote workspace and artifacts roots and plan a fresh run ID.")
    local, digest = _source(context, args.notebook)
    source = workspace / local
    output = args.output_notebook or f"{local.stem}.executed.ipynb"
    if (
        Path(output).name != output or Path(output).suffix != ".ipynb" or output.startswith("-")
        or any(c in "*?[]{}\\" or not c.isprintable() for c in output)
    ):
        raise ValueError("--output-notebook must name one .ipynb file without path or format patterns.")
    scope = Path("notebook-runs") / args.project / args.run_id
    root = declared / scope
    remote = artifacts / scope
    if source.is_relative_to(remote) or (local_workspace / local).is_relative_to(root):
        raise ValueError("Select a source notebook outside the run directory.")
    script, command = notebook.render(
        template=context["paths"]["ops_root"] / "slurm/job_templates/sbatch.job.sh",
        profile=profile, role=role, remote_root=str(remote), source=str(source), output=output,
        job_name=args.job_name or f"rp-notebook-{args.project}", settings=settings, setup=setup,
    )
    return root, {
        "project": args.project, "run_id": args.run_id, "root": str(root), "dry_run": bool(args.dry_run),
        "profile": profile.name, "role": role, "config": str(config), "target": profile.target(),
        "remote_run_root": str(remote), "source": str(source), "local_source_sha256": digest,
        "output": str(remote / output), "executable": executable, "submit_command": command,
        "script_sha256": hashlib.sha256(script).hexdigest(),
    }, script


def submit(build, *, execute: bool) -> tuple[dict, dict | None]:
    root, review, script = build()
    for directory in reversed(root.parents):
        if not path_entry_exists(directory):
            directory.mkdir()
        _directory(directory)
    attempts.require_unused(root)
    path = root.with_name(f".{root.name}.claim")
    path.mkdir()
    device, inode = _directory(path)
    claim = ExecutionClaim(path, device=device, inode=inode)
    result = None
    try:
        fresh = not path_entry_exists(root)
        if fresh:
            root.mkdir()
        elif not execute:
            raise ValueError("Notebook run already exists. Inspect the plan or choose a fresh run ID.")
        identity = _directory(root)
        record = review | {"run_identity": list(identity)}
        status = {"run_id": root.name, "mode": "slurm", "state": "planned", "job_id": ""}
        files = {
            "submit.sbatch": script, "notebook-plan.json": (json.dumps(record, sort_keys=True) + "\n").encode(),
            "status.yaml": dump_yaml(status).encode(),
        }

        def controls():
            claim.verify_ownership()
            for parent in reversed(root.parents):
                _directory(parent)
            if any(path.iterdir()) or _directory(root) != identity:
                raise ValueError("Notebook run or its claim changed.")

        def verify():
            controls()
            if build() != (root, review, script):
                raise ValueError("Notebook settings, source or target changed during review.")
            controls()
            if {entry.name for entry in root.iterdir()} != files.keys():
                raise ValueError("Unexpected notebook run contents. Reconcile the run before choosing a new ID.")
            for name, expected in files.items():
                if payload_digest(root / name) != hashlib.sha256(expected).hexdigest():
                    raise ValueError(f"Notebook review changed at {name}. Use a fresh run ID.")
            controls()

        if fresh:
            for name, data in files.items():
                controls()
                with (root / name).open("xb") as stream:
                    stream.write(data)
        verify()
        if execute:
            def save_status(state, job, cluster):
                updated = status | {"state": state, "job_id": job, "cluster": cluster}
                write_status(root, updated)
                files["status.yaml"] = dump_yaml(updated).encode()

            stage = {"connection": {"target": review["target"]}, "remote_roots": {"remote_run_root": review["remote_run_root"]}}
            result = attempts.submit_once(
                root, {"run_id": root.name, "submit_command": review["submit_command"]}, stage=stage,
                verify=verify, dispatch=notebook.stream_script, save_status=save_status, stream=script,
            )
    finally:
        try:
            claim.release()
        except ValueError:
            if result is None:
                raise
            result = attempts.incomplete(root, result)
    return review, result
