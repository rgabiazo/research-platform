"""Path checks for MVPA exports and publication outputs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
import re
from typing import Any
import unicodedata


_DRIVE_ABSOLUTE_PATTERN = re.compile(r"^[A-Za-z]:[\\/]")
_NON_FILE_URI_PATTERN = re.compile(
    r"\b(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*):/{2}[^\s\"'<>;,]*",
    flags=re.IGNORECASE,
)
_FILE_URI_PATTERN = re.compile(
    r"(?<![A-Za-z0-9+.-])file:(?:/{1,3}|\\+)",
    flags=re.IGNORECASE,
)
_EMBEDDED_LOCAL_PATH_PATTERNS = (
    re.compile(r"(?<![A-Za-z0-9_$}.])[A-Za-z]:(?:\\+|/)"),
    re.compile(r"(?<![A-Za-z0-9_$}.])(?:\\{2,}|/{2,})(?=[^\\/\s])"),
    re.compile(r"(?<![A-Za-z0-9_$}.])~(?:\\+|/)"),
    re.compile(r"(?:^|[=\s\"'(\[,;:])/(?!/)(?=[^/\s])"),
)


def configured_path_is_unsafe(value: str) -> bool:
    """Return whether a configured path is not safely relative to its root.

    The check is lexical: it does not resolve the path, inspect the filesystem,
    expand a user or environment reference, or use host-specific path rules.
    """

    text = str(value).strip()
    if not text:
        return False
    if text == "~" or text.startswith(("/", "\\", "~/", "~\\")):
        return True
    if _DRIVE_ABSOLUTE_PATTERN.match(text) or text.casefold().startswith("file:"):
        return True
    return any(component == ".." for component in re.split(r"[\\/]", text))


def safe_stem(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = unicodedata.normalize("NFKC", value)
    return bool(re.fullmatch(r"\w[\w.-]*", text)) and not text.endswith(".")


def _relative(value: Any) -> bool:
    if not isinstance(value, str) or not value or value != value.strip():
        return False
    normalized = unicodedata.normalize("NFKC", value)
    return not (
        configured_path_is_unsafe(normalized) or "\\" in normalized or ":" in normalized
        or any(ord(c) < 32 for c in normalized)
    )


def validate_path_settings(
    config: Mapping[str, Any], label: str, errors: list[str], *, required: bool = False, source: bool = False,
) -> None:
    keys = ("path", "relative_path", "distances_path") if source else ("path", "relative_path")
    paths = [config[key] for key in keys if key in config]
    if required and not paths:
        errors.append(f"{label}.path must be defined.")
    if any(not _relative(value) or value != paths[0] for value in paths):
        errors.append(f"{label} needs one consistent nonempty relative path under root_ref.")
    for key in ("filename", "filename_prefix", "table_set", "root_ref"):
        if key in config and not safe_stem(config[key]):
            errors.append(f"{label}.{key} must be a safe filename or label.")


def validate_input_settings(config: Mapping[str, Any], label: str, errors: list[str]) -> None:
    inputs = []
    for key in ("input", "input_table"):
        if key not in config:
            continue
        if not isinstance(config[key], Mapping):
            errors.append(f"{label}.{key} must be a mapping.")
            continue
        item = dict(config[key])
        validate_path_settings(item, f"{label}.{key}", errors)
        if "relative_path" in item:
            item["path"] = item.pop("relative_path")
        inputs.append(item)
    if len(inputs) == 2 and inputs[0] != inputs[1]:
        errors.append(f"{label}.input and input_table must agree.")


def export_roots(root_refs: Mapping[str, str | Path], execute: bool, errors: list[str]) -> dict[str, Path]:
    if not isinstance(execute, bool):
        errors.append("execute must be true or false, without quotes.")
    roots = {}
    for key, value in root_refs.items():
        try:
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError
            root = Path(value).expanduser().resolve()
            if root.exists() and not root.is_dir():
                raise ValueError
            roots[str(key)] = root
        except (OSError, RuntimeError, ValueError):
            errors.append(f"Cannot resolve root_ref {key!r}. Supply a valid directory.")
    return roots


def export_path(
    root: Path | None, relative: str, errors: list[str], *, output: bool = False,
) -> Path:
    """Check the expanded path before any table access or destination creation."""
    if root is None:
        errors.append("Unknown export root_ref. Supply the named root.")
        return Path(".")
    try:
        if "{" in relative or "}" in relative:
            errors.append("Unresolved export path template. Check the placeholder names.")
            return root
        if not _relative(relative):
            raise ValueError
        path = root / relative
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError
        if output and (resolved != path or (path.exists() and not path.is_dir())):
            raise ValueError
        if not output and resolved.exists() and not resolved.is_file():
            raise ValueError
        return resolved
    except (OSError, RuntimeError, ValueError):
        errors.append("Check the export path. Stay under root_ref and avoid broken links and linked destinations.")
        return root


def validate_targets(
    records: Iterable[Mapping[str, Any]], root: Path, errors: list[str], *, execute: bool,
) -> None:
    """Check destinations together before writes, including aliases on portable filesystems."""
    seen = set()
    parents = set()
    for record in records:
        path = Path(record["path"])
        try:
            relative = path.relative_to(root)
            if (not _relative(relative.as_posix()) or not relative.parts or path.name != record.get("filename", path.name)
                    or path.parent.resolve() != path.parent or path.is_symlink()
                    or (path.exists() and not path.is_file())):
                raise ValueError
            for parent in path.parents:
                if parent.exists():
                    if not parent.is_dir():
                        raise ValueError
                    break
            key = tuple(unicodedata.normalize("NFKC", part).casefold() for part in relative.parts)
            ancestors = {key[:i] for i in range(1, len(key))}
            if key in seen or key in parents or ancestors & seen:
                errors.append(f"Duplicate export target {path.name}. Choose distinct filenames or output_basename values.")
                return
            seen.add(key)
            parents.update(ancestors)
            if execute and path.exists():
                errors.append(f"MVPA export refuses to overwrite existing output(s): {path.name}.")
                return
        except (OSError, RuntimeError, ValueError):
            errors.append("Cannot validate the export destination. Check names, parent directories and symbolic links.")
            return


def published_text_contains_local_path_reference(text: str) -> bool:
    """Return whether publishable text embeds a local absolute or user path."""

    candidate = str(text)
    if _FILE_URI_PATTERN.search(candidate):
        return True
    candidate = _NON_FILE_URI_PATTERN.sub(_mask_non_file_uri, candidate)
    return any(pattern.search(candidate) for pattern in _EMBEDDED_LOCAL_PATH_PATTERNS)


def published_value_contains_local_path_reference(value: Any) -> bool:
    """Recursively inspect publishable values, including table keys and cells."""

    if isinstance(value, str):
        return published_text_contains_local_path_reference(value)
    if isinstance(value, Mapping):
        return any(
            published_value_contains_local_path_reference(key)
            or published_value_contains_local_path_reference(child)
            for key, child in value.items()
        )
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return any(published_value_contains_local_path_reference(child) for child in value)
    return False


def _mask_non_file_uri(match: re.Match[str]) -> str:
    if match.group("scheme").casefold() == "file":
        return match.group(0)
    return " " * len(match.group(0))
