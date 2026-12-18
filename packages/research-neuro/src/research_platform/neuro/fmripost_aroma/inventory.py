"""Scoped raw and derivative BOLD filename inventories for fMRIPost-AROMA."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
from typing import Iterator, Mapping, Sequence

from .._bold import RUN_FIELDS, parse_bold_entities


_FIELDS = {**RUN_FIELDS, "acq": "acquisition", "dir": "direction"}
_SUFFIX = "_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"
_OTHER_DATATYPES = {
    "anat", "dwi", "fmap", "perf", "pet", "eeg", "ieeg", "meg", "beh", "micr", "nirs", "mrs", "motion",
}
_EXCLUDED_ROOTS = ("code", "stimuli", "models", "sourcedata")


@dataclass(frozen=True)
class DerivativeRun:
    subject_id: str
    session_id: str | None
    task_id: str | None
    run_id: str | None
    acquisition: str | None
    direction: str | None
    source_file: str

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)

    @property
    def identity(self) -> tuple[str, ...]:
        return tuple(getattr(self, name) or "" for name in _FIELDS.values())


def _key(name: str, value: str) -> str:
    return (value.lstrip("0") or "0") if name == "run_id" and value else value.casefold()


def _candidates(root: Path, derivative_root: Path | None, subjects: set[str], *, unit_only: bool) -> Iterator[Path]:
    raw = derivative_root is not None
    excluded = (*_EXCLUDED_ROOTS, "derivatives")

    def include_root_name(name: str) -> bool:
        if "" in subjects or not re.fullmatch(r"sub-[a-zA-Z0-9+]+", name):
            return True
        return name[4:].casefold() in subjects

    def in_scope(directory: Path) -> bool:
        parts = directory.relative_to(root).parts
        return not parts or include_root_name(parts[0])

    def scan_error(exc: OSError) -> None:
        directory = Path(exc.filename) if exc.filename else root
        if isinstance(exc, FileNotFoundError) and exc.filename and directory == root:
            return  # A missing mirror yields zero matches, never a partial inventory.
        if in_scope(directory):
            raise ValueError(f"Cannot complete the BOLD inventory. Check access to {directory}: {exc}") from exc

    for parent, dirs, files in os.walk(root, onerror=scan_error):
        folder = Path(parent)
        dirs[:] = [
            name for name in dirs
            if not (folder == root and name in excluded) and folder / name != derivative_root
            and (not unit_only or folder != root or include_root_name(name))
        ]
        for name in dirs:
            child = folder / name
            if child.is_symlink() and in_scope(child):
                raise ValueError(f"Cannot inventory a linked directory. Use a real BIDS directory: {child}")
        if raw and ("func" not in folder.relative_to(root).parts or folder.is_relative_to(derivative_root)):
            continue
        for name in files:
            if not name.endswith(("_bold.nii", "_bold.nii.gz")):
                continue
            if raw:
                # The raw BOLD query in 0.0.12 excludes echoes and non-magnitude parts.
                if "_echo-" in name or ("_part-" in name and "_part-mag_" not in name):
                    continue
            elif not (
                "_desc-preproc_" in name and "_space-MNI152NLin6Asym_" in name and re.search(r"_res-0*2_", name)
            ):
                continue
            yield folder / name


def check_filter_label(value: str) -> None:
    if "Query" in value:
        raise ValueError(
            f"fMRIPost-AROMA 0.0.12 interprets 'Query' in a filter value as an enum. "
            f"Use a different label for {value!r}."
        )


def _read_run(path: Path, root: Path, *, raw: bool, require_func: bool) -> DerivativeRun:
    parts = path.parent.relative_to(root).parts
    # PyBIDS indexing of hidden and prefix-matched paths can differ from this inventory.
    if (
        path.name.startswith(".") or any(p.startswith(".") or p.endswith(".zarr") for p in parts)
        or (parts and parts[0].startswith(_EXCLUDED_ROOTS))
    ):
        raise ValueError(f"Move the selected BOLD file outside hidden, .zarr or reserved-prefix paths: {path}")
    entities = parse_bold_entities(path, root=root)
    values = {}
    for key, name in _FIELDS.items():
        token = entities.pop(RUN_FIELDS.get(key, key), None)
        values[name] = token.split("-", 1)[1] if token else None
        if token is not None and key != "sub":
            check_filter_label(token)
    if not raw:
        if not path.name.endswith(_SUFFIX):
            raise ValueError(f"Use a unique derivative ending in {_SUFFIX}: {path}")
        for key in ("space", "res", "desc"):
            entities.pop(key)
    if entities:
        raise ValueError(f"Unsupported fMRIPost-AROMA BOLD entities {list(entities.values())}: {path}")
    if _OTHER_DATATYPES.intersection(parts) or (require_func and "func" not in parts):
        raise ValueError(f"Place BOLD files under func within {root} without conflicting datatypes: {path}")
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Choose a regular BOLD file without a symlink: {path}")
    return DerivativeRun(**values, source_file=str(path.absolute()))


def inventory(
    root: Path, requests: Sequence[Mapping[str, Sequence[str]]], *,
    derivative_root: Path | None = None, require_func: bool = False,
    unit_only: bool = False,
) -> list[list[DerivativeRun]]:
    """Read the tree once. A supplied derivative_root selects the raw query."""
    groups: list[list[DerivativeRun]] = [[] for _ in requests]
    by_subject: dict[str, list[int]] = defaultdict(list)
    queries = []
    for index, request in enumerate(requests):
        query = {name: {_key(name, value) for value in values} for name, values in request.items()}
        queries.append(query)
        for subject in query.get("subject_id", {""}):
            by_subject[subject].append(index)

    seen: dict[tuple[int, int], Path] = {}
    related = defaultdict(dict)
    for path in _candidates(root, derivative_root, set(by_subject), unit_only=unit_only):
        # Scope before strict parsing, preserving repeated labels for diagnostics.
        labels: dict[str, set[str]] = defaultdict(set)
        for token in path.name.lstrip(".").split("_")[:-1]:
            prefix, _, value = token.partition("-")
            if prefix in _FIELDS:
                name = _FIELDS[prefix]
                labels[name].add(_key(name, value))
        indices = list(by_subject.get("", ()))
        for subject in labels.get("subject_id", ()):
            indices.extend(by_subject.get(subject, ()))
        matches = [i for i in indices if all(labels[k] & values for k, values in queries[i].items())]
        if not matches:
            continue
        run = _read_run(path, root, raw=derivative_root is not None, require_func=require_func)
        for i in matches:
            if any(getattr(run, name) not in values for name, values in requests[i].items()):
                raise ValueError(f"Case or run index spelling conflicts with {requests[i]}: {path}")
            groups[i].append(run)
        info = path.stat()
        original = seen.setdefault((info.st_dev, info.st_ino), path)
        if original != path:
            raise ValueError(f"One BOLD file represents multiple acquisitions: {original} and {path}")
        # If one run's named fields are a subset of another's, its flat filter matches both.
        fields = frozenset(
            (name, _key(name, value)) for name, value in zip(_FIELDS.values(), run.identity) if value
        )
        peers = related[run.subject_id.casefold(), run.task_id.casefold()]
        for other, source in peers.items():
            if fields <= other or other <= fields:
                raise ValueError(f"Ambiguous BOLD acquisitions. Narrow or separate {source} and {path}.")
        peers[fields] = path
    return groups
