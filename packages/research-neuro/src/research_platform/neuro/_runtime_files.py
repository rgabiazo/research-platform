"""Preflight the files and directories owned by one imaging plan."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import stat
import sys
from typing import Any, Iterable, Mapping

from research_platform.core.runtime_plan import _comparison_path


def output_path(value: str | Path) -> Path:
    path = Path(value).absolute()
    if ".." in path.parts or path.anchor != "/":
        raise ValueError(f"Choose an output path without '..' or leading '//': {path}")
    # Keep other links visible to the component checks below.
    if sys.platform == "darwin" and len(path.parts) > 1 and path.parts[1] in {"var", "tmp"}:
        path = Path("/private", *path.parts[1:])
    return path


def _check_directory(path: Path) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"Directory collision: {path}. Use real directories without symlinks.")


def runtime_directory(value: str | Path) -> Path:
    """Check a directory needed before the complete output inventory is available."""
    path = output_path(value)
    for parent in reversed(path.parents):
        _check_directory(parent)
    _check_directory(path)
    return path


def completion_markers(manifest: Mapping[str, Any], workspace: str | Path) -> set[Path]:
    markers = set()
    name = manifest.get("tool", {}).get("runtime_metadata", {}).get("completion_marker_filename")
    if name:
        markers.add(output_path(Path(workspace) / manifest["execution"]["output_dir"] / name))
    completion = manifest.get("outputs", {}).get("completion_marker")
    if completion:
        markers.add(output_path(Path(workspace) / completion))
    return markers


@dataclass(frozen=True)
class _Targets:
    occupied: set[Path]
    directories: set[Path]
    identities: set[tuple[int, int]]

    def check_inputs(self, paths: Iterable[Path]) -> None:
        for path in paths:
            key = _comparison_path(output_path(path))
            if key in self.directories or key in self.occupied or any(p in self.occupied for p in key.parents):
                raise ValueError(f"Input collision: {path}. Keep inputs separate from runtime outputs.")
            if self.identities and path.exists():
                info = path.stat()
                if (info.st_dev, info.st_ino) in self.identities:
                    raise ValueError(f"Input collision: {path} aliases a runtime output.")


def reserve_targets(*, files: Iterable[Path], results: Iterable[Path], roots: Iterable[Path]) -> _Targets:
    """Results must be absent, including entire FEAT trees. Controls may be regular single-link files."""
    directories = set()
    targets = {}

    def parents(path: Path) -> None:
        while path not in directories:
            directories.add(path)
            path = path.parent

    for root in roots:
        parents(output_path(root))
    for paths, fresh in ((files, False), (results, True)):
        for target in paths:
            path = output_path(target)
            key = _comparison_path(path)
            if key in targets:
                raise ValueError(f"Output collision: {path} and {targets[key][0]}. Choose distinct targets.")
            targets[key] = (path, fresh)
            parents(path.parent)

    keys = set()
    for directory in sorted(directories, key=lambda p: len(p.parts)):
        key = _comparison_path(directory)
        if key in targets:
            raise ValueError(f"Directory collision: {directory}. Choose separate files and output directories.")
        keys.add(key)
        _check_directory(directory)
    identities = set()
    for path, fresh in targets.values():
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if fresh:
            raise ValueError(f"Result collision: {path} already exists. Choose a fresh output location.")
        identity = (info.st_dev, info.st_ino)
        if identity in identities or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"Output collision: {path}. Use regular files without symlinks or extra hard links.")
        identities.add(identity)
    return _Targets(set(targets), keys, identities)


def check_preprocessing_outputs(
    plan: Mapping[str, Any], *, files: Iterable[Path], roots: Iterable[Path], inputs: Iterable[Path],
) -> None:
    controls = [
        Path(plan["plan_path"]), Path(plan["command_script"]),
        Path(plan["unit_marker_root"]) / "_container-ready.txt", *files,
    ]
    controls.extend(Path(unit["marker_path"]) for unit in plan["units"])
    products = []
    for step in plan["steps"]:
        for name in step["expected_products"]:
            path = Path(name)
            if path.is_absolute() or not path.parts or str(path) != name or ".." in path.parts:
                raise ValueError(f"Expected a relative product filename under {step['output_dir']}: {name}")
            products.append(Path(step["output_dir"]) / path)
    reserve_targets(files=controls, results=products, roots=roots).check_inputs(inputs)
