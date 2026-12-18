"""Ordered logical table and split identities, independent of file locations."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from itertools import chain
from typing import Any


SCHEMA_VERSION = 1
SPLIT_VERSION = 2
_CANONICAL = json.JSONEncoder(ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
_DIGEST = re.compile(r"[0-9a-f]{64}")
_BINDING = {"schema_version", "table_sha256", "split_sha256"}


def validate_header(names: list[str]) -> None:
    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("The table requires nonblank text column names.")
    if len(set(names)) != len(names):
        raise ValueError("The table contains duplicate column names.")


def table_sha256(rows: Iterable[dict[str, str]], *, prepared: bool = False) -> str:
    """Hash a header and ordered rows as newline-terminated UTF-8 JSON arrays."""

    remaining = iter(rows)
    first = next(remaining, None)
    if not isinstance(first, dict):
        raise ValueError("A source table requires at least one named row.")
    names = list(first)
    validate_header(names)
    if prepared and names[-1] != "split_set":
        raise ValueError("Prepared tables require a final split_set column. Regenerate the features.")
    if not prepared and "split_set" in names:
        raise ValueError("Use the original table without split_set or supply --plan when training on prepared data.")
    digest = hashlib.sha256(b"research-platform:tabular-table:v1\n")
    digest.update(_CANONICAL.encode(names).encode("utf-8") + b"\n")
    for number, row in enumerate(chain((first,), remaining), 1):
        if not isinstance(row, dict) or list(row) != names:
            raise ValueError(f"Source table column names or order differ at row {number}.")
        values = list(row.values())
        if not all(isinstance(value, str) for value in values):
            raise ValueError(f"Source table row {number} must contain only text cells.")
        if not any(value.strip() for value in values):
            raise ValueError(f"Source table row {number} is blank.")
        digest.update(_CANONICAL.encode(values).encode("utf-8") + b"\n")
    return digest.hexdigest()


def _document_sha256(manifest: dict[str, Any], *, domain: bytes, digest_key: str) -> str:
    fields = {k: v for k, v in manifest.items() if k not in ("table_path", digest_key)}
    digest = hashlib.sha256(domain)
    for chunk in _CANONICAL.iterencode(fields):
        digest.update(chunk.encode("utf-8"))
    digest.update(b"\n")
    return digest.hexdigest()


def split_sha256(manifest: dict[str, Any]) -> str:
    version = manifest.get("schema_version")
    domain = f"research-platform:tabular-split:v{version}\n".encode()
    return _document_sha256(manifest, domain=domain, digest_key="split_sha256")


def plan_sha256(plan: dict[str, Any]) -> str:
    return _document_sha256(plan, domain=b"research-platform:tabular-plan:v1\n", digest_key="plan_sha256")


def model_sha256(model: dict[str, Any]) -> str:
    return _document_sha256(model, domain=b"research-platform:tabular-model:v1\n", digest_key="model_sha256")


def valid_digest(value: object) -> bool:
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def validate_binding(manifest: dict[str, Any], *, allow_legacy: bool) -> None:
    if not _BINDING.intersection(manifest):
        if allow_legacy and not {"unit_column", "objective", "counts"}.intersection(manifest):
            return
        raise ValueError("Legacy split has no table identity. Recreate the split from the original table.")
    version = manifest.get("schema_version")
    supported = (1, SPLIT_VERSION) if allow_legacy else (SPLIT_VERSION,)
    if type(version) is not int or version not in supported:
        raise ValueError("Unsupported split schema_version. Recreate the split with an objective and unit, then refit.")
    required = _BINDING | {
        "kind", "table_path", "row_count", "target_column", "seed", "test_fraction",
        "split_strategy", "train_rows", "test_rows",
    }
    if version == SPLIT_VERSION:
        required.update(("objective", "unit_column", "counts"))
    if manifest.get("split_strategy") == "stratified_binned":
        required.add("stratify_bin_count")
    if manifest.keys() != required or not isinstance(manifest["table_path"], str):
        raise ValueError("Missing or unexpected split fields. Recreate the split.")
    for name in ("table_sha256", "split_sha256"):
        if not valid_digest(manifest[name]):
            raise ValueError(f"Invalid split {name}. Recreate the split.")
    if split_sha256(manifest) != manifest["split_sha256"]:
        raise ValueError("Split contents do not match split_sha256. Recreate the split.")
