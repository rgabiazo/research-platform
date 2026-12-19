"""Environment substitution and numeric and mapping checks for configuration values."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import math
import os
import re
from typing import Any


class _ScalarScope:
    def __init__(self, values: Mapping[str, str]):
        self.values: Mapping[str, str] | None = values


_SCALARS: ContextVar[_ScalarScope | None] = ContextVar("project_scalars", default=None)


@contextmanager
def scalar_environment(values: Mapping[str, str]) -> Iterator[None]:
    scope = _ScalarScope(values)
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
