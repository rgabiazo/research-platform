"""Inspect one recorded scheduler allocation and prepare local cancellation requests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from . import attempts, remote
from ._yaml import parse_yaml
from .connection import resolve_hpc_connection
from .manifest import _directory, _read, _regular, _run_claim, write_status

_STATES = frozenset("""
    BOOT_FAIL CANCELLED COMPLETED DEADLINE FAILED NODE_FAIL OUT_OF_MEMORY PENDING PREEMPTED
    RUNNING SUSPENDED TIMEOUT COMPLETING CONFIGURING EXPEDITING LAUNCH_FAILED POWER_UP_NODE
    RECONFIG_FAIL REQUEUED REQUEUE_FED REQUEUE_HOLD RESIZING RESV_DEL_HOLD REVOKED SIGNALING
    SPECIAL_EXIT STAGE_OUT STOPPED UPDATE_DB
""".split())
_RECOVER = "Check the local run, submission records and scheduler manually before taking further action."


def _query(connection, job: str, cluster: str) -> dict:
    selection = f" -M {cluster}" if cluster else ""
    command = remote._build_remote_command(connection, f"squeue{selection} -h -j {job} -o '%i\t%T\t%j\t%u\t%M\t%R'")
    result = subprocess.run(command.copy(), capture_output=True, text=True, check=False)
    if (
        result.args != command or type(result.returncode) is not int or result.returncode != 0
        or not isinstance(result.stdout, str) or not isinstance(result.stderr, str) or result.stderr.strip()
    ):
        raise ValueError("The SSH/squeue query failed or returned unexpected diagnostics.")
    report = {"checked": True, "ok": True, "command": command}
    if result.stdout == "":
        return report | {"state": "not-found-or-completed"}
    fields = result.stdout.removesuffix("\n").split("\t")
    if (
        len(fields) != 6 or fields[0] != job or fields[1] not in _STATES
        or not re.fullmatch(r"INVALID|(?:[0-9]+-)?(?:[0-9]{1,2}:)?[0-5]?[0-9]:[0-5][0-9]", fields[4])
        or any(not field.strip() or not field.isprintable() for field in fields)
    ):
        raise ValueError("Expected one squeue row for the requested job with a supported SLURM state.")
    return report | dict(zip(("job_id", "state", "name", "user", "elapsed", "reason_or_node"), fields))


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _confirmed(root, identity, manifest, status, job, cluster, read) -> dict | None:
    """Match the allocation to the intent and original script before using any target."""
    evidence = attempts.evidence_path(root)
    hpc = root / "hpc"
    stage_path = hpc / "stage-plan.yaml"
    if not os.path.lexists(evidence):
        if status.get("state") == "submit-uncertain" or (status.get("state") == "submitted" and not job):
            raise ValueError("Unresolved scheduler submission.")
        if job and (
            "submission_identity" in manifest or "stage_sha256" in status or "transfer_sha256" in status
            or (os.path.lexists(stage_path) and "submission_record" in parse_yaml(read(stage_path).decode()))
        ):
            raise ValueError("Missing scheduler acknowledgement.")
        return None

    intent_data = read(evidence / "intent.json")
    ack_data = read(evidence / "acknowledgement.json")
    if (
        not job or status.get("job_id") != job or status.get("cluster") != cluster
        or status.get("run_id") != root.name or status.get("mode") != "slurm"
    ):
        raise ValueError("Local status does not identify a submitted SLURM job.")

    stage_data = read(stage_path)
    stage = parse_yaml(stage_data.decode())
    if ack_data != attempts._encode({
        "intent_sha256": _digest(intent_data), "command": stage["submit_command"], "job_id": job, "cluster": cluster,
    }):
        raise ValueError("The recorded job, cluster or submission command disagrees with the acknowledgement.")

    intent = json.loads(intent_data)
    script = read(root / "submit.sbatch")
    staged_manifest = parse_yaml(read(hpc / "stage/run-manifest.yaml").decode())
    expected = manifest.copy()
    expected.pop("submission_identity", None)
    if (
        intent["run_id"] != root.name or intent["root"] != str(root) or intent["run_identity"] != list(identity)
        or intent["target"] != stage["connection"]["target"] or intent["command"] != stage["submit_command"]
        or intent["remote_run_root"] != manifest["hpc"]["remote_run_root"] or intent["stage_plan_sha256"] != _digest(stage_data)
        or staged_manifest != expected or intent["script_sha256"] != _digest(script)
        or read(hpc / "stage/submit.sbatch") != script
        or ("manifest_sha256" in intent and intent["manifest_sha256"] != _digest(read(root / "run-manifest.yaml")))
    ):
        raise ValueError("The run, reviewed submission and recorded allocation disagree.")
    return stage


def _connection(manifest, stage, workspace, options):
    saved = stage["connection"] if stage else {}
    connection = resolve_hpc_connection(
        manifest=manifest, workspace_root=workspace, for_stage=True,
        profile_name=options.get("profile_name") or saved.get("profile"),
        role=options.get("role") or saved.get("role"), config_path=options.get("config_path") or saved.get("config"),
    )
    if connection.profile is None and (options.get("role") or options.get("config_path")):
        raise ValueError("--role and --config require a named SSH profile.")
    if stage:
        root = manifest["hpc"]["remote_run_root"]
        command = remote._build_remote_command(connection, remote.submission_command(manifest))
        historical = remote._build_remote_command(connection, f"cd {shlex.quote(root)} && sbatch --parsable submit.sbatch")
        if (
            stage["submit_command"] not in (command, historical) or connection.ssh_target != saved["target"]
            or connection.profile_name != saved.get("profile") or connection.role != saved.get("role")
        ):
            raise ValueError("The effective SSH target changed since submission.")
    return connection


def job_report(root: Path, *, live=False, cancel=False, record=False, workspace=None, **options) -> dict:
    """Keep offline inspection available even when no scheduler action can be verified."""
    root = root.absolute()
    report = {}
    files = {}
    checked = False

    def read(path):
        if path not in files:
            files[path] = _regular(path), _read(path)
        return files[path][1]

    def directories():
        for parent in reversed(root.parents):
            _directory(parent)
        result = {root: _directory(root)}
        for path in (attempts.evidence_path(root), root / "hpc", root / "hpc/stage"):
            if os.path.lexists(path):
                result[path] = _directory(path)
        return result

    def check(check_claim=None):
        if directories() != original:
            raise ValueError("A run or submission directory changed during review.")
        if check_claim:
            check_claim()
        elif os.path.lexists(root.with_name(f".{root.name}.claim")):
            raise ValueError("The run changed or has an active execution claim.")
        if any(_regular(path) != revision for path, (revision, _) in files.items()):
            raise ValueError("Local job records changed during review.")

    try:
        if ".." in root.parts or not root.name:
            raise ValueError("Use a canonical run path.")
        original = directories()
        manifest = parse_yaml(read(root / "run-manifest.yaml").decode())
        status = parse_yaml(read(root / "status.yaml").decode())
        if manifest["run_id"] != root.name:
            raise ValueError("The run directory and manifest must identify the same run.")
        report = {
            "run_id": root.name, "state": status.get("state"), "last_updated": status.get("last_updated"),
            "mode": status.get("mode", manifest.get("execution", {}).get("mode")),
        }
        check()
        job, cluster = remote.recorded_job(manifest, status, for_action=live or cancel)
        stage = _confirmed(root, original[root], manifest, status, job, cluster, read)
        connection = None
        if job and (live or (cancel and stage)):
            connection = _connection(manifest, stage, workspace, options)
        check()
        if cancel:
            plan = remote.build_cancel_plan(manifest=manifest, status=status, connection=connection, workspace_root=workspace)
            check()
            report = plan["report"]
            if record:
                with _run_claim(root) as check_claim:
                    def before_replace():
                        if connection and _connection(manifest, stage, workspace, options) != connection:
                            raise ValueError("The SSH connection changed during review.")
                        check(check_claim)

                    check(check_claim)
                    path = write_status(root, plan["status"], before_replace=before_replace)
                report["local_files_written"] = [str(path)]
        else:
            report.update(job_id=job, cluster=cluster)
            if live and job:
                checked = True
                scheduler = _query(connection, job, cluster)
                if _connection(manifest, stage, workspace, options) != connection:
                    raise ValueError("The SSH connection changed during the query.")
                check()
                report["scheduler"] = scheduler
            elif live:
                report["scheduler"] = {"checked": False, "reason": "no job id recorded"}
        if job and not stage:
            report["warning"] = "Legacy job record. Verify the target and job manually. No submission receipt is available."
        return report
    except (OSError, ValueError, AttributeError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        message = f"{exc} {_RECOVER}"
        if live:
            report["scheduler"] = {"checked": checked, "ok": False, "error": message}
        if not live and not cancel and report:
            return report | {"warning": message, "recorded_job_id": status.get("job_id"), "recorded_cluster": status.get("cluster")}
        return {"error": message, "returncode": 1} | ({} if cancel else report)
