"""Container mounts for preprocessing commands."""

from collections.abc import Mapping, Sequence
from pathlib import Path
import shlex

Mount = tuple[Path, str, bool]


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
        options.extend(["--env", ",".join(f"{key}={env[key]}" for key in sorted(env))])
    return shlex.join([*options, *mounts])
