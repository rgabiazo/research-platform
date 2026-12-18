"""Local BIDS batch selection and publication."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
import hashlib
from itertools import combinations
import os
from pathlib import Path
import stat
import unicodedata

from . import manifests


COLUMNS = ("subject_id", "session_id", "task_id", "run_id")
PREFIXES = dict(zip(COLUMNS, ("sub", "ses", "task", "run")))
_EMPTY_BATCH = ("\t".join(COLUMNS) + "\n").encode()


class BatchError(ValueError):
    """A BIDS batch name, file or publication is unsafe."""


def selector_label(key: str, value: str) -> str:
    return value.removeprefix(PREFIXES[key] + "-")


def _checked_label(key: str, value: object, *, row: int | None = None) -> str:
    label = selector_label(key, value) if isinstance(value, str) else ""
    if key == "run_id":
        valid = label.isascii() and label.isdecimal()
    else:
        valid = label.isalnum() or ("+" in label and all(c == "+" or c.isalnum() for c in label))
    if not valid:
        location = f" in batch row {row}" if row is not None else ""
        expected = "decimal digits" if key == "run_id" else "letters, digits or +"
        raise BatchError(
            f"Invalid {key}{location}. Use {expected} with at most one optional {PREFIXES[key]}- prefix."
        )
    return label


def preprocessing_selection(overrides: Mapping, preprocessing: Mapping, dataset: Mapping) -> dict[str, object]:
    """Resolve each field independently. Only subjects have multiple alternatives."""
    return _selection(overrides, preprocessing, dataset, analysis=False)


def analysis_selection(overrides: Mapping, stage: Mapping, dataset: Mapping) -> dict[str, object]:
    """Preserve prefixed analysis selectors and alternatives in the run manifest."""
    return _selection(overrides, stage, dataset, analysis=True)


def _selection(overrides: Mapping, settings: Mapping, dataset: Mapping, *, analysis: bool) -> dict[str, object]:
    selected = {}
    for key in COLUMNS:
        names = ("task_id", "task", "task_label") if key == "task_id" else (key,)
        for source in (overrides, settings, dataset):
            labels = []
            for name in names:
                value = source.get(name)
                if value is None or (source is overrides and value == ()):
                    continue
                multiple = analysis or key == "subject_id"
                values = value if multiple and isinstance(value, (tuple, list)) else [value]
                if not values:
                    raise BatchError(f"Provide at least one {name} or omit the selector.")
                if analysis and key == "run_id":
                    values = [str(item) if type(item) is int else item for item in values]
                alternatives = list(dict.fromkeys(_checked_label(key, item) for item in values))
                if labels and set(labels) != set(alternatives):
                    raise BatchError(f"Conflicting {key} selectors. Use matching labels for {', '.join(names)}.")
                if not labels:
                    labels = alternatives
            if labels:
                if analysis:
                    labels = [f"{PREFIXES[key]}-{label}" for label in labels]
                selected[key] = labels[0] if len(labels) == 1 else labels
                break
    return selected


def _fill_blank_fields(
    rows: list[dict[str, str]], selectors: Mapping[str, object], fields: tuple[str, ...]
) -> list[dict[str, str]]:
    """Materialize supported singleton defaults only in a wholly blank field."""
    wanted = {key: set(manifests.normalize_filter_values(values)) for key, values in selectors.items()}
    replacements = {}
    for key in fields:
        if key not in wanted or not any(not row.get(key) for row in rows):
            continue
        # An explicit row competes even if this particular label would exclude it.
        present = {
            bool(row.get(key)) for row in rows
            if all(
                other == key or not row.get(other) or selector_label(other, row[other]) in labels
                for other, labels in wanted.items()
            )
        }
        if len(present) > 1:
            raise BatchError(f"Mixed blank and explicit {key} for {selectors}. Rediscover with explicit labels.")
        if present == {False} and len(wanted[key]) == 1:
            replacements[key] = PREFIXES[key] + "-" + next(iter(wanted[key]))
    if not replacements:
        return rows
    return [row | {k: v for k, v in replacements.items() if not row.get(k)} for row in rows]


def _validate_preprocessing_rows(rows: Sequence[Mapping[str, str]]) -> None:
    for index, row in enumerate(rows, start=2):
        for key in COLUMNS:
            value = row.get(key, "")
            if value != "" or key == "subject_id":
                _checked_label(key, value, row=index)


def _check_disjoint(rows: list[dict[str, str]]) -> None:
    # There are only eight possible sets of named fields once subject is required.
    groups: dict[tuple[int, ...], set[tuple[str, ...]]] = {}
    for row in rows:
        labels = tuple(selector_label(key, row.get(key, "")) for key in COLUMNS)
        fields = tuple(i for i, label in enumerate(labels) if label)
        seen = groups.setdefault(fields, set())
        if labels in seen:
            raise BatchError(f"Duplicate preprocessing batch row {labels}. Remove duplicates.")
        seen.add(labels)
    for (left, first), (right, second) in combinations(groups.items(), 2):
        shared = set(left).intersection(right)
        keys = {tuple(row[i] for i in shared) for row in first}
        for row in second:
            if tuple(row[i] for i in shared) in keys:
                raise BatchError(f"Overlapping preprocessing batch rows for {row}. Rediscover with explicit labels.")


def select_preprocessing_rows(
    rows: list[dict[str, str]], selectors: Mapping[str, object], *,
    fill_fields: tuple[str, ...] = (),
) -> list[dict[str, str]]:
    _validate_preprocessing_rows(rows)
    if selectors and fill_fields:
        rows = _fill_blank_fields(rows, selectors, fill_fields)
    try:
        result = manifests.filter_manifest_rows(
            rows, selectors, require_all_values=True,
            normalizers={key: (lambda value, key=key: selector_label(key, value)) for key in selectors},
        )
    except ValueError as exc:
        raise BatchError(f"{exc} Effective preprocessing selectors: {selectors}.") from exc
    _check_disjoint(result)
    return result


def validate_name(name: object) -> str:
    if (
        not isinstance(name, str) or not name or name.strip() != name
        or name in {".", "..", "{}"} or "${" in name or "/" in name or "\\" in name
        or any(unicodedata.category(char) in {"Cc", "Cs", "Zl", "Zp"} for char in name)
    ):
        raise BatchError(
            "Use a literal batch name without path separators, outer whitespace, control characters, "
            "line breaks or environment references. The names '.', '..' and '{}' are reserved."
        )
    return name


def validate_defaults(bundle: Mapping) -> None:
    """Check configured names before project validation tests their paths."""
    preprocessing = bundle.get("preprocessing", {}).get("preprocessing", {})
    analysis = bundle.get("analysis", {}).get("analysis", {})
    if isinstance(preprocessing, dict) and "default_batch" in preprocessing:
        validate_name(preprocessing["default_batch"])
    stages = analysis.get("stages") if isinstance(analysis, dict) else None
    if isinstance(stages, dict):
        for stage in stages.values():
            if isinstance(stage, dict) and "default_batch" in stage:
                validate_name(stage["default_batch"])


def batch_path(root: Path, name: str, *, filtered: bool = False) -> Path:
    name = validate_name(name)
    if filtered:
        return root / "inputs" / f"{name}-filtered.tsv"
    return root / "manifests" / "batches" / f"{name}.tsv"


@contextmanager
def _directory(path: Path, *, create: bool, allow_legacy: bool = False) -> Iterator[int]:
    # The project or run and every output directory below it must be real directories.
    if os.name != "posix" or not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise BatchError("Safe BIDS batches require POSIX directory descriptors and no-follow file access.")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if ".." in path.parts or not path.name:
        raise BatchError("Expected a BIDS batch path without '..'.")
    if path.parent.name == "inputs":
        parts = ("inputs",)
    elif path.parent.parts[-2:] == ("manifests", "batches"):
        parts = ("manifests", "batches")
    elif allow_legacy and not create:
        # Older manifests can point directly to a TSV under a real directory.
        parts = ("batches",) if path.parent.name == "batches" else ()
    else:
        raise BatchError("Expected a BIDS batch directory.")
    directory = os.open(path.parents[len(parts)], flags)
    try:
        for part in parts:
            if create:
                with suppress(FileExistsError):
                    os.mkdir(part, dir_fd=directory)
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        yield directory
    finally:
        os.close(directory)


def _read_file(directory: int, name: str, *, label: str = "BIDS batch") -> tuple[os.stat_result, bytes]:
    entry = os.stat(name, dir_fd=directory, follow_symlinks=False)
    if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
        raise BatchError(f"Expected a regular {label} file with no symbolic or extra hard links.")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as handle:
        if not os.path.samestat(entry, os.fstat(fd)):
            raise BatchError(f"{label} changed while opening.")
        data = handle.read()
        current = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if not os.path.samestat(entry, current) or entry.st_ctime_ns != current.st_ctime_ns or current.st_nlink != 1:
            raise BatchError(f"{label} changed while reading.")
        return current, data


def _validate_table(table: manifests.ManifestTable, compact: Sequence[str] | None) -> None:
    if compact is not None and not set(COLUMNS).issubset(table.columns) and set(table.columns) != set(compact):
        alternative = f" or exactly {', '.join(compact)}" if compact else ""
        raise BatchError(f"Use batch columns {', '.join(COLUMNS)}{alternative}. Regenerate the batch if needed.")
    if compact:
        # Preprocessing adapters opt into stricter labels along with their compact schema.
        _validate_preprocessing_rows(table.rows)
        return
    fields = [field for field in COLUMNS if field in table.columns]
    for index, row in enumerate(table.rows, start=2):
        for field in fields:
            value = row[field]
            if "$" in value or '"' in value or not value.isprintable() or value != value.strip():
                raise BatchError(
                    f"Use a literal {field} without outer whitespace, quotes, environment references "
                    f"or control characters in batch row {index}."
                )


def read_table(
    path: Path, *, strict: bool = False, compact: Sequence[str] | None = None, allow_legacy: bool = False
) -> manifests.ManifestTable:
    with _directory(path, create=False, allow_legacy=allow_legacy) as directory:
        _, raw = _read_file(directory, path.name)
    table = manifests.parse_manifest_table(
        raw, file_path=path, strict_rows=True, required_values=("subject_id",),
    )
    _validate_table(table, () if strict else compact)
    return table


def read_optional_table(
    path: Path, *, expected: manifests.ManifestTable | None = None, compact: Sequence[str] | None = None
) -> manifests.ManifestTable | None:
    try:
        table = read_table(path, strict=expected is not None and not compact, compact=compact)
    except FileNotFoundError:
        if expected is not None:
            raise BatchError(f"BIDS batch disappeared while planning. Review {path}.")
        return None
    except (OSError, ValueError) as exc:
        raise BatchError(f"Invalid BIDS batch {path}. {exc}") from exc
    if expected is not None and (table.columns != expected.columns or table.rows != expected.rows):
        raise BatchError(f"BIDS batch changed while planning. Review {path}.")
    return table


def read_rows(path: Path, *, expected: manifests.ManifestTable | None = None) -> list[dict[str, str]]:
    table = read_optional_table(path, expected=expected)
    return list(table.rows) if table else []


def verify_digest(path: Path, expected: str) -> None:
    """Recheck an already parsed batch without materializing its rows again."""
    with _directory(path, create=False) as directory:
        _, raw = _read_file(directory, path.name)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise BatchError(f"BIDS batch SHA-256 digest changed: {path}. Review the batch and replan.")


def read_runtime_table(
    path: Path, batch: Mapping, *, compact: Sequence[str] | None = ()
) -> manifests.ManifestTable:
    """Check a staged table against any evidence recorded by its planner."""
    try:
        table = read_table(path, compact=compact, allow_legacy=True)
    except (OSError, ValueError) as exc:
        raise BatchError(f"Cannot read BIDS batch {path}. Check the staged inputs and replan. {exc}") from exc
    if "source_sha256" in batch and table.source_sha256 != batch["source_sha256"]:
        raise BatchError(f"BIDS batch SHA-256 digest changed: {path}. Review the batch and replan.")
    if not table.rows:
        raise BatchError(f"BIDS batch is empty: {path}")
    if "row_count" in batch and (type(batch["row_count"]) is not int or batch["row_count"] != len(table.rows)):
        raise BatchError(f"BIDS batch row_count does not match {path}. Review the batch and replan.")
    return table


@contextmanager
def _staged(directory: int, name: str, data: bytes) -> Iterator[tuple[str, os.stat_result]]:
    scratch = f".{name}.pending"
    try:
        fd = os.open(scratch, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
    except FileExistsError as exc:
        raise BatchError(f"Batch publication is busy. Inspect {scratch} before retrying.") from exc
    with os.fdopen(fd, "w+b") as handle:
        try:
            handle.write(data)
            handle.flush()
            entry, staged = _read_file(directory, scratch)
            if not os.path.samestat(entry, os.fstat(fd)) or staged != data:
                raise BatchError("Staged batch changed before publication.")
            yield scratch, entry
        finally:
            with suppress(FileNotFoundError):
                entry = os.stat(scratch, dir_fd=directory, follow_symlinks=False)
                if os.path.samestat(entry, os.fstat(fd)):
                    os.unlink(scratch, dir_fd=directory)


def _verify_table(
    path: Path, raw: bytes, data: bytes, expected: manifests.ManifestTable
) -> manifests.ManifestTable:
    if raw == data:
        return expected
    actual = manifests.parse_manifest_table(raw, file_path=path, strict_rows=True)
    if actual.columns != expected.columns or actual.rows != expected.rows:
        raise BatchError("Batch columns or ordered rows differ from the selection or changed while planning.")
    return actual


def publish(
    path: Path,
    rows: Sequence[Mapping[str, str]],
    *,
    columns: Sequence[str] = (),
    discovery: bool = False,
) -> manifests.ManifestTable:
    """Publish a complete TSV or reuse an identical table without rewriting it."""

    filtered = path.parent.name == "inputs"
    option = "--run-id" if filtered else "--batch"
    try:
        validate_name(path.stem.removesuffix("-filtered") if filtered else path.stem)
        data = manifests.render_manifest_table(rows, columns=columns, preferred_columns=COLUMNS)
        expected = manifests.parse_manifest_table(
            data, file_path=path, strict_rows=True, required_values=("subject_id",),
        )
        _validate_table(expected, ())
        if len(expected.rows) != len(rows) or any(
            actual != dict.fromkeys(expected.columns, "") | dict(row)
            for actual, row in zip(expected.rows, rows)
        ):
            raise BatchError("Batch rows changed during serialization.")
        with _directory(path, create=True) as directory:
            with _staged(directory, path.name, data) as (scratch, expected_entry):
                try:
                    entry, raw = _read_file(directory, path.name)
                except FileNotFoundError:
                    os.link(scratch, path.name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
                else:
                    if discovery and rows and not filtered and raw == _EMPTY_BATCH:
                        current, raw = _read_file(directory, path.name)
                        if not os.path.samestat(entry, current) or raw != _EMPTY_BATCH:
                            raise BatchError("Empty batch changed before publication.")
                        os.replace(scratch, path.name, src_dir_fd=directory, dst_dir_fd=directory)
                    else:
                        _verify_table(path, raw, data, expected)
                        expected_entry = entry
            with _directory(path, create=False) as visible:
                if not os.path.samestat(os.fstat(directory), os.fstat(visible)):
                    raise BatchError("Batch directory changed during publication. Inspect the original directory.")
                current, published = _read_file(visible, path.name)
                if not os.path.samestat(current, expected_entry):
                    raise BatchError("Batch file changed during publication.")
                return _verify_table(path, published, data, expected)
    except (OSError, ValueError) as exc:
        raise BatchError(f"Cannot publish BIDS batch {path}. {exc} Choose a fresh {option}.") from exc
