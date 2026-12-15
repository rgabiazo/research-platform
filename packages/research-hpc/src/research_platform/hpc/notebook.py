"""Render and stream one reviewed SLURM notebook script."""

from pathlib import PurePosixPath
import re
import shlex
import subprocess

from .slurm import build_slurm_command_script, normalize_slurm_batch_script, render_slurm_script
from .ssh import build_ssh_command
from .submission import render_stream_command


def _directive(value, field: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not re.fullmatch(r"[A-Za-z0-9_.:+-]+", str(value)):
        raise ValueError(f"Use one plain SLURM value without spaces or shell syntax for {field}.")
    return str(value)


def render(*, template, profile, role, remote_root, source, output, job_name, settings, setup):
    cpus = settings["cpus"]
    if not re.fullmatch("[0-9]+", str(cpus)) or int(cpus) < 1:
        raise ValueError("Notebook cpus must be a positive integer.")
    workflow = shlex.join([
        "jupyter", "nbconvert", "--to", "notebook", "--execute", source, "--output", output,
        "--output-dir", remote_root, "--ExecutePreprocessor.timeout=-1",
    ])
    script = render_slurm_script(template_path=template, jobspec={
        "job_name": _directive(job_name, "job name"), "cpus": int(cpus),
        "mem": _directive(settings["mem"], "memory"), "time": _directive(settings["time"], "time"),
        "log_out": str(PurePosixPath(remote_root) / "slurm-%j.out"),
        "log_err": str(PurePosixPath(remote_root) / "slurm-%j.err"),
        "command": build_slurm_command_script(setup_commands=setup, workflow_command=workflow),
    })
    payload = normalize_slurm_batch_script(script).encode()
    command = build_ssh_command(
        profile, mode="batch" if role == "robot" else "interactive",
        remote_command=render_stream_command(remote_root, len(payload)),
    )
    return payload, command


def stream_script(plan: dict) -> dict:
    argv = plan["submit_command"].copy()
    child = subprocess.run(argv, input=plan["stdin"], capture_output=True, check=False)
    return {
        "command": argv if child.args == argv else [],
        "returncode": child.returncode,
        "stdout": child.stdout.decode() if isinstance(child.stdout, bytes) else child.stdout,
        "stderr": child.stderr.decode() if isinstance(child.stderr, bytes) else child.stderr,
    }
