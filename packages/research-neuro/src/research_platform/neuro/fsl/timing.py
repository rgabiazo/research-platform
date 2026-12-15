"""Constant-interval volume timing for FEAT."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import gzip
import json
import math
from pathlib import Path
import struct
import sys
from typing import Iterator, Sequence
import zlib

from .._bold import IMAGE_ENTITIES, RUN_FIELDS, validate_run_identity


# NIfTI datatype codes for real integer and floating-point scalars, by storage width.
_SCALAR_BITS = {
    2: 8, 4: 16, 8: 32, 16: 32, 64: 64, 256: 8, 512: 16, 768: 32, 1024: 64, 1280: 64, 1536: 128,
}


@dataclass(frozen=True)
class Timing:
    nvols: int
    tr_seconds: float
    source: str
    pixdim4: float
    units: str
    metadata: tuple[tuple[Path, float | None], ...] = ()

    def as_dict(self) -> dict:
        return {
            "nvols": self.nvols,
            "tr_seconds": self.tr_seconds,
            "source": self.source,
            "pixdim4": self.pixdim4,
            "units": self.units,
            "metadata": [{"path": str(path), "RepetitionTime": tr} for path, tr in self.metadata],
        }


def _header(path: Path) -> tuple[int, float, str, float]:
    opener = gzip.open if path.name.endswith(".gz") else open
    try:
        with opener(path, "rb") as stream:
            prefix = stream.read(4)
            endian = "<" if int.from_bytes(prefix, "little") in (348, 540) else ">"
            size = int.from_bytes(prefix, "little" if endian == "<" else "big")
            if size not in (348, 540):
                raise ValueError(f"Invalid NIfTI header size: {path}")
            block = prefix + stream.read(size - 4)
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"Cannot read NIfTI header: {path}") from exc
    magic = block[344:348] == b"n+1\0" if size == 348 else block[4:12] == b"n+2\0\r\n\x1a\n"
    if len(block) != size or not magic:
        raise ValueError(f"Truncated or invalid single-file NIfTI header: {path}")

    try:
        import nibabel as nib
    except ImportError as exc:
        if size != 348:
            raise ValueError(f"Install NiBabel to read NIfTI-2 timing: {path}") from exc
        dimensions = struct.unpack_from(endian + "8h", block, 40)
        interval = struct.unpack_from(endian + "f", block, 92)[0]
        datatype, bitpix = struct.unpack_from(endian + "2h", block, 70)
        code = block[123]
    else:
        # Inspect original values without image loading or automatic header fixes.
        reader = nib.Nifti1Header if size == 348 else nib.Nifti2Header
        header = reader(block, endianness=endian, check=False)
        dimensions = tuple(map(int, header["dim"]))
        interval = float(header["pixdim"][4])
        datatype, bitpix = int(header["datatype"]), int(header["bitpix"])
        code = int(header["xyzt_units"])

    if _SCALAR_BITS.get(datatype) != bitpix:
        raise ValueError(f"Expected a real scalar NIfTI datatype with matching bitpix: {path}")
    ndim, x, y, z, nvols, *extra = dimensions
    if not 4 <= ndim <= 7 or min(x, y, z) < 1 or nvols < 2 or any(n != 1 for n in extra[:ndim - 4]):
        raise ValueError(f"Expected a scalar 4D BOLD series with at least two volumes: {path}")
    # Only the low three bits encode spatial units. Refuse frequency and reserved codes.
    units = {0: "unknown", 8: "s", 16: "ms", 24: "us"}.get(code & ~7)
    if units is None or not math.isfinite(interval) or interval < 0:
        raise ValueError(f"Invalid NIfTI pixdim4={interval} or xyzt_units={code}: {path}")
    # Relative spacing at one for pixdim storage (float32 or float64).
    return nvols, interval, units, 2**-23 if size == 348 else 2**-52


def _seconds(value: object, label: str) -> float:
    if isinstance(value, (float, int)) and not isinstance(value, bool) and 0 < value <= sys.float_info.max:
        return float(value)
    raise ValueError(f"{label} requires a finite positive number of seconds.")


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON value {value}")


def _repetition_time(path: Path) -> float | None:
    if not path.is_file():
        raise ValueError(f"Missing or unreadable timing metadata: {path}")
    try:
        data = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys, parse_constant=_invalid_constant
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read timing metadata {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in timing metadata: {path}")
    if "VolumeTiming" in data:
        raise ValueError(f"FEAT requires a constant TR and cannot use VolumeTiming: {path}")
    if "RepetitionTime" in data:
        return _seconds(data["RepetitionTime"], f"RepetitionTime in {path}")
    return None


def _entities(stem: str) -> list[tuple[str, str]] | None:
    tokens = stem.split("_")
    if tokens[-1] != "bold":
        return None
    entities = []
    for token in tokens[:-1]:
        key, _, label = token.partition("-")
        if not key or not label:
            return None
        entities.append((key, label))
    return entities


def _comparison(key: str, label: str) -> str:
    if key in {"run", "echo"} and label.isdigit():
        return label.lstrip("0") or "0"
    return label.casefold()


def _matches(path: Path, selected: dict[str, str], *, related: bool = False) -> dict[str, str] | None:
    pairs = _entities(path.stem)
    if pairs is None:
        return None
    # Filter other acquisitions before reporting ambiguous aliases on this one.
    labels = {}
    for key, value in pairs:
        if not related or key not in IMAGE_ENTITIES:
            labels.setdefault(key, set()).add(_comparison(key, value))
    if related and labels.keys() != selected.keys() - IMAGE_ENTITIES:
        return None
    if any(k not in selected or _comparison(k, selected[k]) not in values for k, values in labels.items()):
        return None
    entities = dict(pairs)
    if len(entities) != len(pairs) or any(selected[k] != entities[k] for k in labels):
        raise ValueError(f"Ambiguous BOLD metadata label in {path}. Match case and zero padding exactly, once per label.")
    return entities


def _run_directories(root: Path, entities: dict[str, str]) -> list[Path]:
    levels = [root, root / f"sub-{entities['sub']}"]
    if "ses" in entities:
        levels.append(levels[-1] / f"ses-{entities['ses']}")
    return [*levels, levels[-1] / "func"]


def _chains(image: Path, entities: dict[str, str], roots: set[Path]) -> Iterator[list[Path]]:
    """Walk local levels, then the corresponding raw run under a separate declared root."""
    local = []
    containing = next((p for p in image.parents if p in roots), image.parent)
    for directory in image.parents:
        local.append(directory)
        if directory == containing or directory.parent.name == "derivatives":
            break
        if (directory / "dataset_description.json").is_file():
            break
    yield local[::-1]
    if "sub" in entities:
        for root in sorted(roots - set(local)):
            yield _run_directories(root, entities)


def _entries(directory: Path) -> Iterator[Path]:
    # The caller walks parent first, so never enumerate a redirected subtree.
    if directory.is_symlink():
        raise ValueError(f"Unexpected metadata directory link: {directory}. Use a direct dataset path.")
    try:
        yield from directory.iterdir()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ValueError(f"Cannot inspect BOLD metadata in {directory}") from exc


def _pipelines(image: Path, roots: set[Path], raw_root: Path | None) -> Iterator[Path]:
    if raw_root is not None:
        derivatives = raw_root / "derivatives"
    else:
        # The tuple API accepts unordered roots without explicit dataset roles.
        nearest = next((p for p in image.parents if p in roots), None)
        candidates = roots - {nearest} if len(roots) > 1 and nearest is not None else roots
        if len(candidates) != 1:
            return
        (root,) = candidates
        if root.parent.name == "derivatives":
            return
        derivatives = root if root.name == "derivatives" else root / "derivatives"
    for pipeline in sorted(_entries(derivatives)):
        if pipeline not in roots and (pipeline.is_symlink() or pipeline.is_dir()):
            yield pipeline


def _metadata(
    image: Path,
    paths: Sequence[str | Path],
    roots: set[Path],
    *,
    raw_root: Path | None,
    allow_related: bool,
) -> tuple[float | None, dict[Path, float | None]]:
    observed: dict[Path, float | None] = {}
    stem = image.name.removesuffix(".gz").removesuffix(".nii")
    pairs = _entities(stem)
    entities = dict(pairs or ())
    labels = {RUN_FIELDS.get(k, k): f"{k}-{v}" for k, v in entities.items()}

    def read(path: Path, *, explicit: bool = False) -> float | None:
        if not explicit and path.is_symlink():
            raise ValueError(f"Unexpected BOLD metadata link: {path}. Use a direct sidecar.")
        if path not in observed:
            if entities:
                for candidate in {path, path.resolve()}:
                    base = next((p for p in candidate.parents if p in roots), Path(candidate.anchor))
                    validate_run_identity(candidate, labels, root=base, auxiliary=True)
            observed[path] = _repetition_time(path)
        return observed[path]

    @cache
    def sidecars(directory: Path) -> list[Path]:
        return sorted(p for p in _entries(directory) if p.name.endswith("bold.json"))

    def inherit(levels: list[Path], selected: dict[str, str]) -> float | None:
        inherited = None
        for directory in levels:
            matches = [p for p in sidecars(directory) if _matches(p, selected) is not None]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous BOLD timing metadata for {image} in {directory}")
            if matches and (interval := read(matches[0])) is not None:
                inherited = interval
        return inherited

    def related_intervals(levels: list[Path]) -> Iterator[float | None]:
        for index, directory in enumerate(levels):
            for path in sidecars(directory):
                related = _matches(path, entities, related=True)
                if related is not None:
                    yield inherit(levels[:index + 1], related)

    effective = {read(Path(path).absolute(), explicit=True) for path in paths}
    if pairs is None:
        exact = image.with_name(stem + ".json")
        if exact.exists() or exact.is_symlink():
            effective.add(read(exact))
    else:
        chains = list(_chains(image, entities, roots))
        effective.update(inherit(levels, entities) for levels in chains)
        if allow_related and not any(effective) and {"sub", "task"} <= entities.keys():
            # Each fallback file identifies a derivative and its own inheritance chain.
            chains.extend(_run_directories(p, entities) for p in _pipelines(image, roots, raw_root))
            for levels in chains:
                effective.update(related_intervals(levels))

    effective.discard(None)
    if len(effective) > 1:
        raise ValueError(f"Conflicting RepetitionTime metadata for {image}. Check the selected sidecars.")
    return next(iter(effective), None), observed


def resolve_timing(
    nifti: str | Path,
    *,
    override_tr: float | None = None,
    metadata_paths: Sequence[str | Path] | None = None,
    metadata_search_roots: Sequence[str | Path] | None = None,
    raw_root: Path | None = None,
) -> Timing:
    image = Path(nifti).absolute()
    override = None if override_tr is None else _seconds(override_tr, "TR override")
    nvols, interval, units, tolerance = _header(image)
    header_tr = None
    if units != "unknown" and interval > 0:
        header_tr = _seconds(interval / {"s": 1, "ms": 1000, "us": 1000000}[units], f"TR in {image}")

    roots = {Path(root).resolve() for root in metadata_search_roots or ()}
    if raw_root is not None:
        roots.add(raw_root)
    metadata_tr, observed = _metadata(
        image, metadata_paths or (), roots, raw_root=raw_root, allow_related=header_tr is None
    )
    if override is not None:
        tr, source = override, "override"
    elif metadata_tr is not None:
        if header_tr is not None and not math.isclose(header_tr, metadata_tr, rel_tol=tolerance):
            raise ValueError(f"RepetitionTime {metadata_tr}s disagrees with header TR {header_tr}s: {image}")
        tr, source = metadata_tr, "metadata"
    elif header_tr is not None:
        tr, source = header_tr, "header"
    else:
        raise ValueError(f"Missing TR or time units for {image}. Supply RepetitionTime or a TR override in seconds.")
    return Timing(nvols, tr, source, interval, units, tuple(observed.items()))
