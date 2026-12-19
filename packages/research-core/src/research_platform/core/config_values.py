"""Environment substitution and numeric and mapping checks for configuration values."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import math
import os
from pathlib import Path
import re
from typing import Any


class _ScalarScope:
    def __init__(self, values: Mapping[str, str], reject_home_paths: bool):
        self.reject_home_paths = reject_home_paths
        self.values: Mapping[str, str] | None = values


_SCALARS: ContextVar[_ScalarScope | None] = ContextVar("project_scalars", default=None)


@contextmanager
def scalar_environment(values: Mapping[str, str], *, reject_home_paths: bool = False) -> Iterator[None]:
    scope = _ScalarScope(values, reject_home_paths)
    token = _SCALARS.set(scope)
    try:
        yield
    finally:
        # Copied contexts may outlive the synchronous load.
        scope.values = None
        _SCALARS.reset(token)


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(:-([^}]*))?\}")


class ConfigurationParseError(ValueError):
    """A configuration error that can be reported without exposing source text."""


def _reject_home_paths() -> bool:
    scope = _SCALARS.get()
    return scope is not None and scope.values is not None and scope.reject_home_paths


def _local_config_path(value: str | Path, setting: str, *, reject_home_paths: bool | None = None) -> Path:
    path = Path(value)
    if reject_home_paths is None:
        reject_home_paths = _reject_home_paths()
    if reject_home_paths and path.parts and path.parts[0].startswith("~"):
        raise ValueError(f"Use an absolute path for {setting} instead of a home-relative path.")
    return path.expanduser()


def _resolve_env(value: str) -> str:
    scope = _SCALARS.get()
    environment = os.environ if scope is None or scope.values is None else scope.values

    def replace(match: re.Match[str]) -> str:
        variable = match.group(1)
        default = match.group(3) or ""
        return environment.get(variable, default)

    return _ENV_PATTERN.sub(replace, value)


def resolve_env_value(value: Any) -> str | None:
    if value is None:
        return None
    text = _resolve_env(str(value)).strip()
    return text or None


def _unique_json_mapping(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    mapping = {}
    for index, (key, value) in enumerate(pairs, start=1):
        if key in mapping:
            raise ConfigurationParseError(
                f"Duplicate key at entry {index} of a JSON object. Define each key only once per object."
            )
        mapping[key] = value
    return mapping


def _configuration_float(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        raise ConfigurationParseError("Configuration number is outside the finite floating-point range.")
    if number == 0.0:
        mantissa = token.lower().partition("e")[0]
        if any(char.isdecimal() and int(char) != 0 for char in mantissa):
            raise ConfigurationParseError("Configuration number is too small to represent without rounding to zero.")
    return number
