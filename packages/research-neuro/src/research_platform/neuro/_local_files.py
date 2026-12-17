"""Local no-clobber JSON publication for standalone analyses."""

from collections.abc import Iterable, Mapping
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import unicodedata


def _require_fresh_output(target: Path) -> None:
    if ".." in target.parts or target.is_symlink() or target.exists() or target.resolve() != target:
        raise ValueError(f"Choose a new output file with no symlink or '..' components: {target}")
    if any(parent.exists() and not parent.is_dir() for parent in target.parents):
        raise ValueError(f"Choose a directory for the output parent: {target.parent}")


def _require_separate_output(target: Path, inputs: Iterable[Path]) -> None:
    def key(value: Path) -> Path:
        # Reserve missing paths even on case- or normalization-insensitive volumes.
        return Path(unicodedata.normalize("NFC", str(value).casefold()))

    output_key = key(target)
    for source in inputs:
        # Protect absent inputs too. Creating output parents can occupy an input path.
        reserved = key(source.resolve())
        if output_key.is_relative_to(reserved) or reserved.is_relative_to(output_key):
            raise ValueError(f"Choose an output path separate from input {source}: {target}")


def _write_optional_output(payload: Mapping[str, Any], output_path: Path | None) -> None:
    if output_path is None:
        return
    _require_fresh_output(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete file without replacing a target created during computation.
    with tempfile.NamedTemporaryFile(dir=output_path.parent, mode="w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.link(stream.name, output_path)
