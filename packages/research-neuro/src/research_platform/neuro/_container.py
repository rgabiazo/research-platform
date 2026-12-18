"""Runtime profiles and container arguments for managed commands."""

from collections.abc import Mapping, Sequence
from pathlib import Path
import re
import shlex
from typing import Any

Mount = tuple[Path, str, bool]
ENV_NAME = re.compile("[a-zA-Z_][a-zA-Z_0-9]*")


def manifest_profile(manifest: Mapping[str, Any]) -> tuple[Mapping[str, Any], str]:
    runtime = manifest.get("tool", {}).get("runtime_profile", {})
    if not isinstance(runtime, Mapping):
        raise ValueError("tool.runtime_profile must be a mapping.")
    return runtime.get("config", {}), manifest.get("execution", {}).get("mode", "local")


def profile_key(mode: str) -> str:
    if mode not in ("plan", "local", "slurm"):
        raise ValueError("Set execution.mode to plan, local or slurm.")
    return "slurm" if mode == "slurm" else "local"


def selected_profile(config: Mapping[str, Any], mode: str) -> Mapping[str, Any]:
    key = profile_key(mode)
    profile = config.get(key, {}) if isinstance(config, Mapping) else None
    if not isinstance(profile, Mapping):
        raise ValueError(f"runtime_profile.config and its {key} profile must be mappings.")
    return profile


def profile_environment(value: Any, *, tool: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{tool} runtime profile environment must be a mapping.")
    result = {}
    for key, raw in value.items():
        name = key.strip() if isinstance(key, str) else ""
        if not ENV_NAME.fullmatch(name) or name in result:
            raise ValueError(f"Use distinct {tool} environment variable names: {key!r}.")
        text = str(raw) if isinstance(raw, (str, int, float)) else ""
        if not text.strip() or "\0" in text:
            raise ValueError(f"Set {tool} environment {name} to a nonempty scalar without null bytes.")
        result[name] = text
    return result


def check_apptainer_environment(env: Mapping[str, str]) -> None:
    if any("," in value for value in env.values()):
        raise ValueError("Avoid commas in Apptainer and Singularity environment values. They separate assignments.")


def mount_arguments(mounts: Sequence[Mount], *, backend: str) -> list[str]:
    docker = backend == "docker"
    protected = [path.resolve() for path, _, read_only in mounts if read_only]
    result = []
    for host, destination, read_only in mounts:
        if not read_only:
            writable = host.resolve()
            for source in protected:
                if (source.is_relative_to(writable) or writable.is_relative_to(source)
                        or (source.exists() and writable.exists() and source.samefile(writable))):
                    raise ValueError(f"Keep writable mount {host} separate from read-only mount {source}.")
        for path in (str(host), destination):
            if ":" in path or (not docker and "," in path):
                forbidden = "':'" if docker else "':' or ','"
                raise ValueError(f"Choose bind paths without {forbidden} to avoid ambiguous mount fields: {path!r}.")
        suffix = ":ro" if read_only else ""
        result.extend(["-v" if docker else "--bind", f"{host}:{destination}{suffix}"])
    return result


def docker_command(
    *, image_reference: str, env: Mapping[str, str], mounts: Sequence[str], container_args: Sequence[str],
) -> list[str]:
    command = ["docker", "run", "--rm"]
    for key, value in env.items():
        command.extend(["-e", f"{key}={value}"])
    return [*command, *mounts, image_reference, *container_args]


def apptainer_options(env: Mapping[str, str], mounts: Sequence[str]) -> str:
    options = []
    if env:
        check_apptainer_environment(env)
        options.extend(["--env", ",".join(f"{key}={env[key]}" for key in sorted(env))])
    return shlex.join([*options, *mounts])
