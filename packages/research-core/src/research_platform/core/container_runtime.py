"""Render cache preparation for Bash on the execution host."""

from __future__ import annotations

from pathlib import PurePosixPath
import re
import shlex


# Site variables and simple path defaults, without shell expressions.
_NAME = r"[A-Za-z_][A-Za-z_0-9]*"
_VAR = rf"\$(?:{_NAME}|\{{{_NAME}\}})"
_PLACEHOLDER = re.compile(rf'{_VAR}|\$\{{{_NAME}:-(?:{_VAR}|[^$\\\"`{{}}])+\}}')
# Bash assigns these before expanding later image and Nextflow settings.
_STAGING_NAMES = {"RUNTIME_IMAGE", "CONFIGURED_IMAGE", "NEXTFLOW_JAR", "IMAGE_SOURCE"}


def cache_setting(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value or value.strip() != value or not value.isprintable():
        raise ValueError("Use nonempty container settings without control characters or outer whitespace.")
    return value


def cache_component(value: str, field: str) -> str:
    cache_setting(value)
    if not value or value in {".", ".."} or any(char in value for char in "/\\$`"):
        raise ValueError(f"Use one literal filename component for {field}, without directories or variables.")
    return value


def image_name(value: str | None) -> str | None:
    if value is None:
        return None
    cache_component(value, "container.image_name")
    return value if value.endswith(".sif") else f"{value}.sif"


def shell_setting(value: str) -> str:
    cache_setting(value)
    if not value or "`" in value or "$" in _PLACEHOLDER.sub("", value):
        raise ValueError("Use plain paths, $NAME, ${NAME} or ${NAME:-$SCRATCH/path} in container settings.")
    for name in re.findall(rf"\$\{{?({_NAME})", value):
        if name in _STAGING_NAMES:
            raise ValueError(f"{name} is reserved for container staging. Choose a different site variable.")
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def cache_path(root: str, *parts: str) -> str:
    shell_setting(root)
    path = "/".join([root.rstrip("/"), *parts]) if parts else root
    if "://" in root or ".." in re.split(r"/|:-|}", path) or path.split("/")[-1] in {"", "."}:
        raise ValueError(f"Use a cache file path without a URI or '..': {path!r}.")
    return path


def nextflow_jar(home: str, version: str, name: str) -> str:
    return cache_path(
        home, "framework", cache_component(version, "nextflow.version"), cache_component(name, "nextflow.jar_name"),
    )


def _destination(name: str, path: str) -> list[str]:
    # An empty site variable could silently turn "$CACHE/name" into "/name".
    value = shell_setting(cache_path(path))
    required = re.sub(_VAR, lambda m: "${" + m[0].strip("${}") + ":?Empty cache variable}", value)
    checks = [f": {required}"] if required != value else []
    return [*checks, f"{name}={value}"]


def distinct_cache_files(
    *, output_tree: PurePosixPath | None = None, job_target: str | None = None, **files: str,
) -> str:
    """Check concrete paths on the execution host after site variable expansion."""
    shared_count = len(files)
    if output_tree is not None and any(PurePosixPath(p).is_relative_to(output_tree) for p in files.values()):
        raise ValueError(f"Keep shared caches outside the unit output tree: {output_tree}")
    if job_target is not None:
        files["NEXTFLOW_JAR_TARGET"] = job_target
    paths = set(map(PurePosixPath, files.values()))
    if len(paths) != len(files):
        raise ValueError("Choose distinct cache files for the image and Nextflow jars.")
    arguments = " ".join(f'"${name}"' for name in files)
    check = ["import os, sys"]
    if output_tree is not None:
        arguments += " " + shlex.quote(str(output_tree))
        check.append("tree = os.path.realpath(sys.argv.pop())")
    check.append("paths = list(map(os.path.realpath, sys.argv[1:]))")
    if output_tree is not None:
        check.extend([
            f"if any(os.path.commonpath([tree, p]) == tree for p in paths[:{shared_count}]):",
            '    sys.exit("Keep shared caches outside the unit output tree: " + tree)',
        ])
    if job_target is not None:
        check.extend([
            "if paths[-1] != os.path.abspath(sys.argv[-1]):",
            '    sys.exit("Choose a Nextflow jar target without symlinks: " + sys.argv[-1])',
        ])
    check.extend([
        "files = [os.stat(p) for p in paths if os.path.exists(p)]",
        "ids = {(s.st_dev, s.st_ino) for s in files}",
        "if len(ids) != len(files) or len(paths) != len(set(paths)):",
        '    sys.exit("Choose distinct cache files: " + str(paths))',
    ])
    return "python3 -IB -c " + shlex.quote("\n".join(check)) + " " + arguments


def prepare_file(target: str, temporary: str, producer: list[str]) -> list[str]:
    """Link only a completed private file. Scope cleanup and reuse to the subshell."""
    return [
        "(",
        f'  destination="${target}"',
        '  case "/$destination/" in',
        '    */../*|*://*|*//|*/./|*[[:cntrl:]]*) echo "Invalid cache path: $destination" >&2; exit 1;;',
        '  esac',
        '  if [[ -L "$destination" || -e "$destination" ]]; then',
        '    if [[ ! -L "$destination" && -f "$destination" && -s "$destination" ]]; then exit 0; fi',
        '    echo "Inspect the cache: expected a nonempty regular file at $destination" >&2',
        "    exit 1",
        "  fi",
        '  trap \'echo "Preparation failed. Inspect the cache at $destination" >&2\' ERR',
        '  parent=$(dirname -- "$destination")',
        '  mkdir -p -- "$parent"',
        '  stage=$(mktemp -d -- "$parent/.rp-prepare.XXXXXXXX")',
        f'  {temporary}="$stage/${{destination##*/}}"',
        f'  trap \'rm -f -- "${temporary}"; rmdir -- "$stage"\' EXIT',
        *("  " + line for line in producer),
        f'  if [[ -L "${temporary}" || ! -f "${temporary}" || ! -s "${temporary}" ]]; then',
        '    echo "Preparation produced no regular nonempty file for $destination" >&2',
        "    exit 1",
        "  fi",
        f'  python3 -IB -c \'import os, sys; os.link(sys.argv[1], sys.argv[2], follow_symlinks=False)\' "${temporary}" "$destination"',
        ")",
    ]


def prepare_image(
    backend: str, runtime_image: str, source: str, *,
    jar: str | None = None, output_tree: PurePosixPath | None = None,
    configured_image: str | None = None, source_changed: bool = False,
) -> list[str]:
    lines = _destination("RUNTIME_IMAGE", runtime_image)
    files = {"RUNTIME_IMAGE": runtime_image}
    if configured_image and (source_changed or jar):
        lines.extend(_destination("CONFIGURED_IMAGE", configured_image))
        if source_changed:
            files["CONFIGURED_IMAGE"] = configured_image
    if jar is not None:
        lines.extend(_destination("NEXTFLOW_JAR", jar))
        files["NEXTFLOW_JAR"] = jar
        # With the same source, image aliases are fine. A jar must still be separate from both.
        if configured_image and not source_changed:
            lines.append(distinct_cache_files(CONFIGURED_IMAGE=configured_image, NEXTFLOW_JAR=jar))
    if len(files) > 1 or output_tree is not None:
        lines.append(distinct_cache_files(output_tree=output_tree, **files))
    return [
        *lines,
        f"IMAGE_SOURCE={shell_setting(source)}",
        *prepare_file("RUNTIME_IMAGE", "TMP_IMAGE", [f'{shlex.quote(backend)} pull "$TMP_IMAGE" "$IMAGE_SOURCE"']),
    ]
