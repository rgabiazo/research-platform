"""Stage experimental MVPA outputs and publish complete files without replacement."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
import json
import math
import os
from pathlib import Path
import stat
import tempfile
from typing import Any

from research_platform.utils.hashing import file_sha256


class ExportError(RuntimeError):
    """A staging failure safe to report without disclosing local paths."""


def _verify(path: Path) -> None:
    try:
        info = path.lstat()
        if stat.S_ISREG(info.st_mode) and info.st_size > 0:
            return
    except OSError:
        pass
    raise ExportError(f"Expected a nonempty regular output file for {path.name}.")


def output_hashes(targets: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    hashes = {}
    for key, record in targets.items():
        if key != "manifest_json":
            path = Path(record["path"])
            _verify(path)
            hashes[key] = file_sha256(path)
    return hashes


def _rollback(linked: list[tuple[Path, Path]], errors: list[str]) -> None:
    for staged, destination in reversed(linked):
        try:
            if not os.path.samestat(staged.lstat(), destination.lstat()):
                errors.append(f"Export destination changed. Check {destination.name} before retrying.")
                continue
            destination.unlink()
        except OSError:
            errors.append(f"Could not verify cleanup of {destination.name}.")


def publish_outputs(
    root: Path, groups: Sequence[Mapping[str, dict[str, Any]]], write: Callable[[], None],
    errors: list[str], warnings: list[str],
) -> None:
    """Redirect private output records during staging. Keep relative names unchanged."""
    records = [(key, target, target["path"]) for group in groups for key, target in group.items()]
    if errors or not records:
        return
    records.sort(key=lambda item: item[0] in ("manifest", "manifest_json"))
    linked: list[tuple[Path, Path]] = []
    action = "create a temporary export directory"
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix=".mvpa-") as directory:
            try:
                for _, target, original in records:
                    staged = Path(directory) / Path(original).relative_to(root)
                    staged.parent.mkdir(parents=True, exist_ok=True)
                    target["path"] = staged if isinstance(original, Path) else staged.as_posix()
                action = "render and write the staged export"
                write()
                if errors:
                    return
                for _, target, original in records:
                    action = f"verify nonempty output {Path(original).name}"
                    _verify(Path(target["path"]))
                for _, target, original in records:
                    staged, destination = Path(target["path"]), Path(original)
                    action = f"publish {destination.name} without overwriting an existing file"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    os.link(staged, destination)
                    linked.append((staged, destination))
            except Exception as exc:
                errors.append(str(exc) if isinstance(exc, ExportError) else f"Could not {action} ({type(exc).__name__}).")
                _rollback(linked, errors)
            finally:
                for _, target, original in records:
                    target["path"] = original
                action = "verify temporary export cleanup"
    except OSError as exc:
        if len(linked) == len(records) and not errors:
            warnings.append("All export files were published. Check the staging directory for incomplete cleanup.")
        else:
            errors.append(f"Could not {action} ({type(exc).__name__}). Check the output directory before retrying.")


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        path.chmod(0o600)
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _format_cell(row.get(column)) for column in columns})


def write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        path.chmod(0o600)
        json.dump(manifest, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        if value.is_integer():
            return f"{value:.1f}"
        return format(value, ".17g")
    return str(value)
