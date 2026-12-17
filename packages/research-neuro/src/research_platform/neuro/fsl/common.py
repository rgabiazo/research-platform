"""Shared helpers for FSL-oriented neuro adapters."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
import shlex
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_platform.utils.text import optional_text as _optional_text

from .._container import check_apptainer_environment, profile_environment, selected_profile
from .timing import resolve_timing

_FSL_SUFFIXES = tuple(
    image + compression
    for image in (".nii", ".hdr", ".img")
    for compression in ("", ".gz", ".bz2", ".zst")
)


def _image_stem(path: Path) -> Path:
    return path.with_name(re.sub(r"\.nii(?:\.gz)?$", "", path.name))


def unique_nifti_path(path: Path, *, tool: str) -> Path:
    """Reject competing FSL lookup names, including dangling links."""
    stem = _image_stem(path)
    if stem == path and path.name.lower().endswith(_FSL_SUFFIXES):
        raise ValueError(f"Unsupported {tool} input {path}. Select a .nii or .nii.gz image.")
    found = []
    for suffix in ("", *_FSL_SUFFIXES):
        candidate = Path(f"{stem}{suffix}")
        try:
            candidate.lstat()
        except FileNotFoundError:
            continue
        if not suffix:
            raise ValueError(f"Ambiguous {tool} input. Move the competing extensionless path {stem}.")
        found.append(candidate)
    if len(found) != 1 or path not in (stem, found[0]) or not found[0].name.endswith((".nii", ".nii.gz")):
        raise ValueError(f"Keep one matching .nii or .nii.gz image for {path}. Check for missing or competing files.")
    return found[0]


_PLACEHOLDER_PATTERN = re.compile(r"{([A-Za-z0-9_]+)}")
_ENTITY_PATTERNS = (
    ("subject_id", "sub"),
    ("session_id", "ses"),
    ("task_id", "task"),
    ("acq", "acq"),
    ("rec", "rec"),
    ("dir", "dir"),
    ("run_id", "run"),
    ("echo", "echo"),
)
_BIDS_ENTITY_ORDER = ("subject_id", "session_id", "task_id", "acq", "rec", "dir", "run_id", "echo")
_SUPPORTED_FSL_EXECUTION_BACKENDS = frozenset({"native", "apptainer", "singularity"})
_SUPPORTED_FSL_PULL_MODES = frozenset({"never", "if_missing"})
_HEADLESS_FEAT_ENVIRONMENT = {
    "BROWSER": "false",
    "FSL_FEAT_WATCH": "0",
}
_FSL_REQUIRED_CLEANENV_VARIABLES = ("USER",)
DEFAULT_FSL_APPTAINER_CACHE_DIR = "${SCRATCH}/apptainer-cache"
DEFAULT_FSL_APPTAINER_TMPDIR = '${SLURM_TMPDIR:-$SCRATCH/apptainer-tmp}'


@dataclass(frozen=True)
class FslContainerSpec:
    enabled: bool
    backend: str
    image: str
    pull_mode: str
    image_name: str | None = None
    image_root: str | None = None


@dataclass(frozen=True)
class FslRuntimeBackendSpec:
    execution_backend: str
    environment: dict[str, str]
    container: FslContainerSpec | None = None


def strip_nii_suffix(path: str | Path) -> str:
    name = Path(path).name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return name


def normalize_entity_label(value: Any, *, prefix: str) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.startswith(f"{prefix}-"):
        return text
    return f"{prefix}-{text}"


def parse_bidsish_entities(path: str | Path) -> dict[str, str]:
    name = strip_nii_suffix(path)
    if "_desc-" in name:
        name = name.split("_desc-", 1)[0]
    if "_space-" in name:
        name = name.split("_space-", 1)[0]

    entities: dict[str, str] = {}
    for key, prefix in _ENTITY_PATTERNS:
        match = re.search(rf"(?:(?<=_)|^){prefix}-([A-Za-z0-9]+)(?=_|$)", name)
        if match:
            entities[key] = f"{prefix}-{match.group(1)}"
    return entities


def build_bids_base(entities: dict[str, str]) -> str:
    return "_".join(value for key in _BIDS_ENTITY_ORDER if (value := entities.get(key)))


def render_path_pattern(pattern: str, values: dict[str, str], *, default: str = "*") -> str:
    return _PLACEHOLDER_PATTERN.sub(lambda match: str(values.get(match.group(1), default)), pattern)


def resolve_reference_path(workspace_root: str | Path, value: str | Path) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate.resolve()
    return (Path(workspace_root).resolve() / candidate).resolve()


def infer_nvols_and_tr(
    nifti: str | Path,
    *,
    override_tr: float | None = None,
    metadata_paths: Sequence[str | Path] | None = None,
    metadata_search_roots: Sequence[str | Path] | None = None,
) -> tuple[int, float]:
    """Return the number of volumes and constant TR in seconds, or raise ValueError."""
    timing = resolve_timing(
        nifti,
        override_tr=override_tr,
        metadata_paths=metadata_paths,
        metadata_search_roots=metadata_search_roots,
    )
    return timing.nvols, timing.tr_seconds


def resolve_fsl_runtime_settings(profile_block: Mapping[str, Any], *, mode: str) -> tuple[str, dict[str, str]]:
    execution_backend = _optional_text(profile_block.get("execution_backend", "native"))
    if execution_backend not in _SUPPORTED_FSL_EXECUTION_BACKENDS:
        supported = ", ".join(sorted(_SUPPORTED_FSL_EXECUTION_BACKENDS))
        raise ValueError(f"Unsupported FSL execution_backend {execution_backend!r}. Expected one of: {supported}.")

    environment = _normalize_environment(profile_block.get("environment", {}))
    container_block = profile_block.get("container", {})
    if not isinstance(container_block, Mapping):
        raise ValueError(f"FSL {mode} runtime backend {execution_backend!r} requires a container mapping.")

    if execution_backend == "native":
        if container_block.get("enabled", False) is not False:
            raise ValueError("For native FSL, omit container.enabled or set it to unquoted false.")
        return execution_backend, environment

    check_apptainer_environment(environment)
    if container_block.get("enabled") is not True:
        raise ValueError(
            f"FSL {mode} runtime backend {execution_backend!r} requires container.enabled=true as an unquoted boolean."
        )

    container_backend = _optional_text(container_block.get("backend", execution_backend))
    if container_backend not in _SUPPORTED_FSL_EXECUTION_BACKENDS - {"native"}:
        raise ValueError(
            f"FSL {mode} container.backend {container_backend!r} must be 'apptainer' or 'singularity'."
        )
    if container_backend != execution_backend:
        raise ValueError(
            f"FSL {mode} execution_backend {execution_backend!r} must match container.backend {container_backend!r}."
        )
    image = container_block.get("image")
    if not isinstance(image, str) or not image.strip():
        raise ValueError(f"FSL {mode} runtime backend {execution_backend!r} requires container.image.")
    return execution_backend, environment


def resolve_fsl_runtime_backend(profile_config: Mapping[str, Any], *, mode: str) -> FslRuntimeBackendSpec:
    profile_block = selected_profile(profile_config, mode)
    execution_backend, environment = resolve_fsl_runtime_settings(profile_block, mode=mode)
    if execution_backend == "native":
        return FslRuntimeBackendSpec(execution_backend=execution_backend, environment=environment)

    container_block = profile_block["container"]
    image = container_block["image"].strip()

    pull_mode = _optional_text(container_block.get("pull_mode")) or "never"
    if pull_mode not in _SUPPORTED_FSL_PULL_MODES:
        supported = ", ".join(sorted(_SUPPORTED_FSL_PULL_MODES))
        raise ValueError(f"Unsupported FSL container pull_mode {pull_mode!r}. Expected one of: {supported}.")

    from research_platform.core import container_runtime as cache

    image_name = cache.image_name(container_block.get("image_name"))
    if image.startswith("docker://") and pull_mode == "if_missing" and image_name is None:
        image_name = _derive_container_image_name(image)
    image_root = cache.cache_setting(container_block.get("image_root"))
    if image.startswith("docker://") and pull_mode == "if_missing" and image_root is None:
        raise ValueError(
            f"FSL {mode} container.image_root is required when container.image is a docker URI and pull_mode=if_missing."
        )

    container = FslContainerSpec(
        enabled=True,
        backend=execution_backend,
        image=image,
        pull_mode=pull_mode,
        image_name=image_name,
        image_root=image_root,
    )
    return FslRuntimeBackendSpec(execution_backend=execution_backend, environment=environment, container=container)


def build_fsl_headless_env(
    base_env: Mapping[str, Any] | None = None, *, container: bool = False,
) -> dict[str, str]:
    environment = _normalize_environment({} if base_env is None else base_env)
    for name in _FSL_REQUIRED_CLEANENV_VARIABLES:
        if name in environment:
            continue
        value = _current_process_env(name)
        if value is not None:
            environment[name] = value
    if container:
        check_apptainer_environment(environment)
    environment.update(_HEADLESS_FEAT_ENVIRONMENT)
    return environment


def collect_fsl_bind_roots(
    *,
    manifest: Mapping[str, Any],
    output_root: str | Path,
    workspace_root: str | Path,
) -> list[str]:
    workspace_root_path = Path(workspace_root).resolve()
    candidates: list[Path] = [workspace_root_path]

    for value in (
        manifest.get("dataset", {}).get("root"),
        manifest.get("dataset", {}).get("derivative_root"),
        output_root,
    ):
        resolved = _resolve_optional_manifest_path(workspace_root_path, value)
        if resolved is not None:
            candidates.append(resolved)

    analysis = manifest.get("analysis", {})
    selected_input_root_refs: set[str] = set()
    inputs = analysis.get("inputs", {})
    if isinstance(inputs, Mapping):
        for input_config in inputs.values():
            if not isinstance(input_config, Mapping):
                continue
            root_ref = _optional_text(input_config.get("root_ref"))
            if root_ref is not None:
                selected_input_root_refs.add(root_ref)

    input_roots = analysis.get("input_roots", {})
    if isinstance(input_roots, Mapping):
        for name, root_spec in input_roots.items():
            if not isinstance(root_spec, Mapping):
                continue
            if selected_input_root_refs and str(name) not in selected_input_root_refs:
                continue
            resolved = _resolve_optional_manifest_path(workspace_root_path, root_spec.get("path"))
            if resolved is not None:
                candidates.append(resolved)

    if isinstance(inputs, Mapping):
        for input_config in inputs.values():
            if not isinstance(input_config, Mapping):
                continue
            if _optional_text(input_config.get("root_ref")) is not None:
                continue
            resolved = _resolve_optional_manifest_path(workspace_root_path, input_config.get("root"))
            if resolved is not None:
                candidates.append(resolved)

    return [str(path) for path in _dedupe_bind_roots(candidates)]


def resolve_fsl_container_runtime_image(container: FslContainerSpec) -> dict[str, Any]:
    image_reference = container.image
    runtime_image = image_reference
    requires_pull = False

    if image_reference.startswith("docker://") and container.pull_mode == "if_missing":
        from research_platform.core import container_runtime as cache

        image_name = cache.image_name(container.image_name) or _derive_container_image_name(image_reference)
        image_root = container.image_root
        if image_root is None:
            raise ValueError("container.image_root is required when materializing a docker:// FSL image.")
        runtime_image = cache.cache_path(image_root, image_name)
        requires_pull = True

    return {
        "image_reference": image_reference,
        "runtime_image": runtime_image,
        "requires_pull": requires_pull,
    }


def build_fsl_container_exec_command(
    *,
    backend: str,
    image_reference: str,
    bind_roots: Sequence[str],
    env: Mapping[str, Any] | None,
    command: Sequence[str],
) -> list[str]:
    if backend not in _SUPPORTED_FSL_EXECUTION_BACKENDS - {"native"}:
        raise ValueError(f"Unsupported FSL container backend {backend!r}.")

    exec_command = [backend, "exec", "--cleanenv", "--env", _container_assignments(env)]
    for root in bind_roots:
        exec_command.extend(["--bind", f"{root}:{root}"])
    exec_command.append(image_reference)
    exec_command.extend(str(part) for part in command)
    return exec_command


def build_fsl_container_prepare_and_exec_shell(
    *,
    backend: str,
    container: FslContainerSpec,
    bind_roots: Sequence[str],
    env: Mapping[str, Any] | None,
    command: Sequence[str],
) -> str:
    from research_platform.core import container_runtime as cache

    image_details = resolve_fsl_container_runtime_image(container)
    exec_shell = _build_fsl_container_exec_shell(
        backend=backend,
        runtime_image_variable='"$RUNTIME_IMAGE"',
        bind_roots=bind_roots,
        env=env,
        command=command,
    )

    image_path = image_details["runtime_image"]
    lines = ["set -euo pipefail"]
    if image_details["requires_pull"]:
        lines.extend(cache.prepare_image(backend, image_path, image_details["image_reference"]))
    else:
        lines.append(f"RUNTIME_IMAGE={cache.shell_setting(image_path)}")
    return "\n".join([*lines, exec_shell])


def build_fsl_container_prepare_shell(
    *,
    backend: str,
    container: FslContainerSpec,
) -> str:
    if backend not in _SUPPORTED_FSL_EXECUTION_BACKENDS - {"native"}:
        raise ValueError(f"Unsupported FSL container backend {backend!r}.")

    image_details = resolve_fsl_container_runtime_image(container)
    if not image_details["requires_pull"]:
        return "set -euo pipefail\nexit 0"

    from research_platform.core import container_runtime as cache

    return "\n".join([
        "set -euo pipefail",
        f'export APPTAINER_CACHEDIR="${{APPTAINER_CACHEDIR:-{DEFAULT_FSL_APPTAINER_CACHE_DIR}}}"',
        f'export APPTAINER_TMPDIR="${{APPTAINER_TMPDIR:-{DEFAULT_FSL_APPTAINER_TMPDIR}}}"',
        'export TMPDIR="${TMPDIR:-$APPTAINER_TMPDIR}"',
        'mkdir -p -- "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"',
        *cache.prepare_image(backend, image_details["runtime_image"], image_details["image_reference"]),
    ])


def _resolve_optional_manifest_path(workspace_root: Path, value: Any) -> Path | None:
    text = _optional_text(value)
    if text is None:
        return None
    return resolve_reference_path(workspace_root, text)


def _normalize_environment(value: Any) -> dict[str, str]:
    environment = profile_environment(value, tool="FSL")
    output_type = environment.get("FSLOUTPUTTYPE", "")
    if output_type != output_type.strip():
        raise ValueError("Set FSLOUTPUTTYPE without outer whitespace.")
    return {name: text.strip() for name, text in environment.items()}


def _container_assignments(env: Mapping[str, Any] | None) -> str:
    environment = build_fsl_headless_env(env, container=True)
    return ",".join(f"{name}={value}" for name, value in sorted(environment.items()))


def _derive_container_image_name(image_reference: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "-", image_reference.removeprefix("docker://")).strip("-")
    if not sanitized:
        sanitized = "fsl-image"
    if not sanitized.endswith(".sif"):
        sanitized += ".sif"
    return sanitized


def _current_process_env(name: str) -> str | None:
    value = os.environ.get(name)
    if value is None:
        return None
    normalized = value.strip()
    return normalized or None


def _build_fsl_container_exec_shell(
    *,
    backend: str,
    runtime_image_variable: str,
    bind_roots: Sequence[str],
    env: Mapping[str, Any] | None,
    command: Sequence[str],
) -> str:
    env_part = " --env " + shlex.quote(_container_assignments(env))
    bind_part = "".join(f" --bind {shlex.quote(f'{root}:{root}')}" for root in bind_roots)
    command_part = " ".join(shlex.quote(str(part)) for part in command)
    return f"exec {shlex.quote(backend)} exec --cleanenv{env_part}{bind_part} {runtime_image_variable} {command_part}"


def _dedupe_bind_roots(paths: Sequence[Path]) -> list[Path]:
    selected: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if any(_is_relative_to(resolved, existing) for existing in selected):
            continue
        selected = [existing for existing in selected if not _is_relative_to(existing, resolved)]
        if resolved not in selected:
            selected.append(resolved)
    return selected


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True
